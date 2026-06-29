use anyhow::{Context, Result, anyhow};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{UdpSocket, lookup_host};
use tokio::sync::mpsc;
use tracing::warn;

/// Fire-and-forget HTTP POST with no body. Hand-rolled (mirrors the
/// `--calibrate-url` pathway in nemotron-speech) to avoid pulling in an
/// HTTP-client crate for one request. Currently unused — auto-flush moved
/// to an in-band UDP "[FLUSH]" sentinel to dodge a drain-race in the HTTP
/// handler. Kept for future external/panic-button hookup of `--tts-flush-url`.
#[allow(dead_code)]
pub fn flush_post(url: &str) -> Result<()> {
    use std::io::{BufRead, BufReader, Write as _};
    use std::net::{TcpStream, ToSocketAddrs};

    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("--tts-flush-url must start with http://"))?;
    let (host_port, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let addr = host_port
        .to_socket_addrs()
        .with_context(|| format!("resolving {host_port}"))?
        .next()
        .ok_or_else(|| anyhow!("no addresses for {host_port}"))?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .with_context(|| format!("connecting to {addr}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).context("writing POST")?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .context("reading status line")?;
    let trimmed = status_line.trim_end();
    let code: u16 = trimmed
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    if !(200..300).contains(&code) {
        anyhow::bail!("HTTP {code}: {trimmed}");
    }
    Ok(())
}

pub async fn spawn_udp_sender(target: &str) -> Result<mpsc::Sender<String>> {
    let socket = UdpSocket::bind("0.0.0.0:0")
        .await
        .context("binding local UDP socket for TTS sender")?;
    let peer = lookup_host(target)
        .await
        .with_context(|| format!("resolving TTS target {target}"))?
        .next()
        .ok_or_else(|| anyhow!("TTS target {target} resolved to no addresses"))?;
    eprintln!("nabu-agent: TTS UDP target {target} ({peer})");

    let (tx, mut rx) = mpsc::channel::<String>(32);
    tokio::spawn(async move {
        while let Some(text) = rx.recv().await {
            let mut bytes = text.into_bytes();
            bytes.push(b'\n');
            if let Err(e) = socket.send_to(&bytes, peer).await {
                warn!("tts send error: {e}");
            }
        }
    });
    Ok(tx)
}

/// Message to the TTS pacer.
pub enum PacerMsg {
    /// A sentence to speak (queued, then released paced to playout).
    Speak(String),
    /// Drop everything not yet spoken (barge-in / new turn) and tell
    /// speak-server to flush its queue.
    Flush,
}

/// Handle to the TTS pacer task.
pub struct Pacer {
    /// The LLM-stream callback + barge-in path send here.
    pub tx: mpsc::Sender<PacerMsg>,
    /// The status listener pushes each utterance's `dur_ms` here so the pacer
    /// can release the next sentence paced to actual playout.
    pub dur_tx: mpsc::Sender<u64>,
}

/// Spawn the TTS pacer between the LLM-sentence stream and the UDP sender.
///
/// The LLM emits sentences far faster than they can be spoken. Sending them all
/// at once made speak-server synthesize a deep queue: a barge-in flush left
/// seconds of audio still playing, and — because the reference RTP is emitted
/// at *synthesis* time — the rtp-aec echo filter saw the reference arrive in a
/// burst ahead of playout, smearing its delay alignment.
///
/// So we pace: keep at most ~`lead_ms` of audio queued downstream, estimated
/// from the `dur_ms` the status listener feeds back, releasing the next
/// sentence only once the previous one's duration is known and the queued lead
/// has drained to the target. speak-server's queue stays shallow → crisp
/// barge-in AND synthesis tracks playout (stable reference timing for rtp-aec).
///
/// `paced=false` (no `--tts-status-addr` feedback) forwards immediately =
/// the legacy behaviour.
pub fn spawn_tts_pacer(udp_tx: mpsc::Sender<String>, lead_ms: u64, paced: bool) -> Pacer {
    let (tx, mut rx) = mpsc::channel::<PacerMsg>(256);
    let (dur_tx, mut dur_rx) = mpsc::channel::<u64>(64);
    tokio::spawn(async move {
        let mut pending: VecDeque<String> = VecDeque::new();
        // When the audio queued downstream is estimated to finish.
        let mut queued_until: Option<Instant> = None;
        // A sentence was sent and we're waiting for its dur_ms (keeps at most
        // one un-synthesized sentence outstanding → tight reference timing).
        let mut awaiting = false;
        let mut last_send = Instant::now();
        let lead = Duration::from_millis(lead_ms);
        let mut tick = tokio::time::interval(Duration::from_millis(50));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                msg = rx.recv() => {
                    match msg {
                        None => break,
                        Some(PacerMsg::Flush) => {
                            pending.clear();
                            queued_until = None;
                            awaiting = false;
                            let _ = udp_tx.try_send("[FLUSH]".to_string());
                        }
                        Some(PacerMsg::Speak(s)) => {
                            if paced {
                                pending.push_back(s);
                            } else {
                                let _ = udp_tx.try_send(s);
                            }
                        }
                    }
                }
                Some(d) = dur_rx.recv() => {
                    let base = queued_until
                        .map(|q| q.max(Instant::now()))
                        .unwrap_or_else(Instant::now);
                    queued_until = Some(base + Duration::from_millis(d));
                    awaiting = false;
                }
                _ = tick.tick() => {
                    // Watchdog: never wedge if a dur_ms event was lost.
                    if awaiting && last_send.elapsed() > Duration::from_secs(3) {
                        awaiting = false;
                    }
                }
            }
            if paced {
                while !awaiting && !pending.is_empty() {
                    let remaining = queued_until
                        .map(|q| q.saturating_duration_since(Instant::now()))
                        .unwrap_or(Duration::ZERO);
                    if remaining <= lead {
                        let s = pending.pop_front().unwrap();
                        let _ = udp_tx.try_send(s);
                        awaiting = true;
                        last_send = Instant::now();
                    } else {
                        break;
                    }
                }
            }
        }
    });
    Pacer { tx, dur_tx }
}

/// Abbreviations whose trailing dot does NOT end a sentence.
/// Matched case-insensitively against the alphanumeric+internal-dot token
/// preceding the candidate dot.
const ABBREVIATIONS: &[&str] = &[
    "Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Jr", "Sr", "e.g", "i.e", "etc", "vs", "cf",
];

/// Streaming sentence splitter. Feed deltas as they arrive from the LLM;
/// completed sentences are returned from `push`, the trailing partial
/// (if any) from `flush` at end-of-stream.
pub struct SentenceSplitter {
    buf: String,
}

impl SentenceSplitter {
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while let Some(end) = self.find_boundary() {
            let sentence = self.buf[..end].trim().to_string();
            self.buf.drain(..end);
            if !sentence.is_empty() {
                out.push(sentence);
            }
        }
        out
    }

    pub fn flush(&mut self) -> Option<String> {
        let s = self.buf.trim().to_string();
        self.buf.clear();
        if s.is_empty() { None } else { Some(s) }
    }

    /// Byte index one-past-end of the next completed sentence's terminal
    /// punctuation, or None if the buffer needs more input. Sentence-final
    /// punctuation must be followed by a whitespace character — at end-of-
    /// buffer we defer so abbreviations and decimals can be disambiguated.
    fn find_boundary(&self) -> Option<usize> {
        let bytes = self.buf.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if !matches!(bytes[i], b'.' | b'!' | b'?') {
                i += 1;
                continue;
            }
            // Consume run of .!? (handles "?!", "...", "!!!").
            let run_start = i;
            let mut end = i;
            while end < bytes.len() && matches!(bytes[end], b'.' | b'!' | b'?') {
                end += 1;
            }
            if end >= bytes.len() {
                // Punctuation at end-of-buffer — wait for next delta to
                // see what follows.
                return None;
            }
            let next = bytes[end];
            let next_is_ws = matches!(next, b' ' | b'\t' | b'\n' | b'\r');
            if !next_is_ws {
                // e.g. "3.14" (digit) or "Mr.Smith" (letter) — not a boundary.
                i = end;
                continue;
            }
            // Single-dot abbreviation guard. Multi-char runs like "..." or
            // "?!" don't get the abbreviation pass: ellipsis ends a sentence.
            if end - run_start == 1
                && bytes[run_start] == b'.'
                && self.is_abbreviation_dot(run_start)
            {
                i = end;
                continue;
            }
            return Some(end);
        }
        None
    }

    fn is_abbreviation_dot(&self, dot_pos: usize) -> bool {
        // Walk backward from the char before the dot, picking up a maximal
        // [alnum]+(\.[alnum]+)* suffix. That suffix is the "preceding token"
        // we compare against ABBREVIATIONS.
        let prefix = &self.buf[..dot_pos];
        let chars: Vec<char> = prefix.chars().collect();
        let n = chars.len();
        if n == 0 || !chars[n - 1].is_alphanumeric() {
            return false;
        }
        let mut start = n;
        loop {
            while start > 0 && chars[start - 1].is_alphanumeric() {
                start -= 1;
            }
            if start >= 2 && chars[start - 1] == '.' && chars[start - 2].is_alphanumeric() {
                start -= 1;
            } else {
                break;
            }
        }
        let token: String = chars[start..n].iter().collect();
        ABBREVIATIONS.iter().any(|a| token.eq_ignore_ascii_case(a))
    }
}

/// Sliding window of recently emitted assistant sentences, used by the
/// echo filter to drop incoming ASR text that's just the speaker output
/// echoing back through the mic.
pub struct EchoWindow {
    entries: VecDeque<(Instant, String)>,
    ttl: Duration,
}

impl EchoWindow {
    pub fn new(ttl: Duration) -> Self {
        Self {
            entries: VecDeque::new(),
            ttl,
        }
    }

    pub fn record(&mut self, text: String) {
        self.prune();
        self.entries.push_back((Instant::now(), text));
    }

    /// Returns Some((similarity, age)) of the best match above `threshold`,
    /// or None. (Symmetric Jaccard — kept for reference/tests; the live filter
    /// uses `check_containment`.)
    #[allow(dead_code)]
    pub fn check(&mut self, text: &str, threshold: f64) -> Option<(f64, Duration)> {
        self.best(text, threshold, jaccard)
    }

    /// Like `check`, but scores with asymmetric *containment* (what fraction of
    /// the incoming fragment is covered by a recorded turn). Robust to the echo
    /// being a short or partly-garbled fragment of a long spoken sentence, which
    /// symmetric Jaccard misses (the long turn's extra tokens swell the union).
    pub fn check_containment(&mut self, text: &str, threshold: f64) -> Option<(f64, Duration)> {
        self.best(text, threshold, containment)
    }

    fn best(
        &mut self,
        text: &str,
        threshold: f64,
        score: fn(&HashSet<String>, &HashSet<String>) -> f64,
    ) -> Option<(f64, Duration)> {
        self.prune();
        let toks_a = tokenize(text);
        if toks_a.is_empty() {
            return None;
        }
        let mut best: Option<(f64, Instant)> = None;
        for (t, s) in &self.entries {
            let toks_b = tokenize(s);
            let sim = score(&toks_a, &toks_b);
            if sim >= threshold && best.map_or(true, |(b, _)| sim > b) {
                best = Some((sim, *t));
            }
        }
        best.map(|(sim, t)| (sim, t.elapsed()))
    }

    fn prune(&mut self) {
        let now = Instant::now();
        while let Some((t, _)) = self.entries.front() {
            if now.duration_since(*t) > self.ttl {
                self.entries.pop_front();
            } else {
                break;
            }
        }
    }
}

fn tokenize(text: &str) -> HashSet<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[allow(dead_code)]
fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    inter as f64 / union as f64
}

/// Asymmetric containment: fraction of the *first* set's tokens also present in
/// the second. Not penalised when `b` (a whole TTS turn) dwarfs `a` (a short
/// ASR fragment), so fragmented/garbled echo of a long sentence still scores
/// high — the failure mode symmetric Jaccard had against streaming echo.
fn containment(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    a.intersection(b).count() as f64 / a.len() as f64
}

fn tokenize_vec(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

struct SpokenTok {
    word: String,
    play_at: Instant,
}

/// Echo detector (driven by speak-server `--status-out`). Holds the recently
/// spoken tokens (within a TTL); an ASR fragment is echo iff a high fraction of
/// its tokens appear among them — the echo is always a near-verbatim fragment of
/// recent speech. Genuine speech that doesn't reuse the assistant's recent words
/// passes.
///
/// We deliberately do NOT (a) time-localize the match to a per-token "due"
/// window — the ASR coalesces/idle-flushes echo at wildly variable delays (5-9s,
/// split oddly), so tight timing prunes tokens before their echo arrives — nor
/// (b) consume matched tokens: with repeated words ("what's", "the") consuming
/// advances past not-yet-echoed tokens and they leak. Plain content match
/// against a recent token window is what proved robust. (`dur` is unused now.)
pub struct EchoTracker {
    pending: VecDeque<SpokenTok>,
    ttl: Duration,
}

impl EchoTracker {
    pub fn new(ttl: Duration) -> Self {
        Self {
            pending: VecDeque::new(),
            ttl,
        }
    }

    /// Record a spoken utterance's tokens (timestamped now for TTL pruning).
    pub fn record(&mut self, text: &str, _dur: Duration) {
        let now = Instant::now();
        for w in tokenize_vec(text) {
            self.pending.push_back(SpokenTok { word: w, play_at: now });
        }
    }

    /// Is `frag` echo (≥ threshold of its tokens among the recent spoken set)?
    pub fn is_echo(&mut self, frag: &str, threshold: f64) -> Option<f64> {
        let now = Instant::now();
        while let Some(t) = self.pending.front() {
            if now.duration_since(t.play_at) > self.ttl {
                self.pending.pop_front();
            } else {
                break;
            }
        }
        let ftoks = tokenize_vec(frag);
        if ftoks.is_empty() {
            return None;
        }
        let spoken: HashSet<&str> = self.pending.iter().map(|t| t.word.as_str()).collect();
        let hit = ftoks.iter().filter(|w| spoken.contains(w.as_str())).count();
        let cov = hit as f64 / ftoks.len() as f64;
        if cov >= threshold {
            Some(cov)
        } else {
            None
        }
    }
}

/// Listen for speak-server `--status-out` events (one JSON datagram each) and
/// feed the echo cursor: each `utterance` (text + dur_ms) is laid on the
/// playout timeline. (speaking/idle are ignored — the per-token play times +
/// the never-before-now clock already place echo precisely.)
pub async fn spawn_tts_status_listener(
    addr: &str,
    tracker: Option<Arc<Mutex<EchoTracker>>>,
    dur_tx: Option<mpsc::Sender<u64>>,
) -> Result<()> {
    let socket = UdpSocket::bind(addr)
        .await
        .with_context(|| format!("binding --tts-status-addr {addr}"))?;
    eprintln!(
        "nabu-agent: TTS status listening on {}",
        socket.local_addr()?
    );
    tokio::spawn(async move {
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            let n = match socket.recv_from(&mut buf).await {
                Ok((n, _)) => n,
                Err(e) => {
                    warn!("tts-status recv error: {e}");
                    continue;
                }
            };
            let val: serde_json::Value = match serde_json::from_slice(&buf[..n]) {
                Ok(v) => v,
                Err(e) => {
                    warn!("tts-status bad json: {e}");
                    continue;
                }
            };
            if val.get("event").and_then(|v| v.as_str()) == Some("utterance") {
                if let Some(text) = val.get("text").and_then(|v| v.as_str()) {
                    let dur_ms = val.get("dur_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                    eprintln!("tts: utterance '{text}' ({dur_ms}ms)");
                    if let Some(t) = &tracker {
                        t.lock()
                            .expect("echo tracker poisoned")
                            .record(text, Duration::from_millis(dur_ms));
                    }
                    // Feed the pacer so it can release the next sentence paced
                    // to playout.
                    if let Some(d) = &dur_tx {
                        let _ = d.try_send(dur_ms);
                    }
                }
            }
        }
    });
    Ok(())
}

/// Wrap a raw utterance receiver with an echo filter.
/// - With a `tracker` (speak-server `--status-out` wired up): the word-level
///   cursor decides — a fragment matching the currently-due spoken tokens
///   (≥ `threshold` coverage) is echo and advances the cursor; everything else
///   passes (incl. genuine barge-in that diverges from the script).
/// - Without a tracker (no status feed): fall back to asymmetric containment vs
///   the recent `window`, multi-word only. `threshold == 0` disables.
pub fn spawn_echo_filter(
    mut raw_rx: mpsc::Receiver<String>,
    window: Arc<Mutex<EchoWindow>>,
    threshold: f64,
    tracker: Option<Arc<Mutex<EchoTracker>>>,
) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel::<String>(32);
    tokio::spawn(async move {
        while let Some(utt) = raw_rx.recv().await {
            if threshold > 0.0 {
                let echo = if let Some(tr) = &tracker {
                    tr.lock()
                        .expect("echo tracker poisoned")
                        .is_echo(&utt, threshold)
                } else if tokenize(&utt).len() > 2 {
                    window
                        .lock()
                        .expect("echo window poisoned")
                        .check_containment(&utt, threshold)
                        .map(|(sim, _)| sim)
                } else {
                    None
                };
                if let Some(cov) = echo {
                    eprintln!("echo dropped: '{utt}' (coverage={cov:.2})");
                    continue;
                }
            }
            if tx.send(utt).await.is_err() {
                break;
            }
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive the splitter with the entire input as one delta, then flush.
    /// Returns the full ordered list of strings the TTS would receive over
    /// the wire — push-emitted sentences first, then any flush remainder.
    fn emit_all(input: &str) -> Vec<String> {
        let mut s = SentenceSplitter::new();
        let mut out = s.push(input);
        if let Some(tail) = s.flush() {
            out.push(tail);
        }
        out
    }

    #[test]
    fn two_sentences_with_period_and_question() {
        assert_eq!(
            emit_all("Hi. How are you? "),
            vec!["Hi.".to_string(), "How are you?".to_string()]
        );
    }

    #[test]
    fn tail_without_terminal_punctuation_emitted_on_flush() {
        assert_eq!(emit_all("OK"), vec!["OK".to_string()]);
    }

    #[test]
    fn abbreviation_does_not_split() {
        assert_eq!(
            emit_all("Mr. Smith said hi. Then left."),
            vec!["Mr. Smith said hi.".to_string(), "Then left.".to_string()]
        );
    }

    #[test]
    fn dotted_abbreviations_eg_ie() {
        assert_eq!(
            emit_all("Use it, e.g. like this. Also i.e. that."),
            vec![
                "Use it, e.g. like this.".to_string(),
                "Also i.e. that.".to_string(),
            ]
        );
    }

    #[test]
    fn decimal_does_not_split() {
        assert_eq!(
            emit_all("Pi is 3.14 roughly. Done."),
            vec!["Pi is 3.14 roughly.".to_string(), "Done.".to_string()]
        );
    }

    #[test]
    fn ellipsis_ends_sentence() {
        assert_eq!(
            emit_all("Hmm... Then yes."),
            vec!["Hmm...".to_string(), "Then yes.".to_string()]
        );
    }

    #[test]
    fn interrobang_run_treated_as_one_boundary() {
        assert_eq!(
            emit_all("Really?! No way. Fine."),
            vec![
                "Really?!".to_string(),
                "No way.".to_string(),
                "Fine.".to_string(),
            ]
        );
    }

    #[test]
    fn streaming_chunks_split_mid_word() {
        let mut s = SentenceSplitter::new();
        let mut got: Vec<String> = Vec::new();
        for delta in ["What's ", "two plus ", "two? ", "Then count to f", "ive."] {
            got.extend(s.push(delta));
        }
        if let Some(tail) = s.flush() {
            got.push(tail);
        }
        assert_eq!(
            got,
            vec![
                "What's two plus two?".to_string(),
                "Then count to five.".to_string(),
            ]
        );
    }

    #[test]
    fn punctuation_at_buffer_end_defers_until_next_delta() {
        let mut s = SentenceSplitter::new();
        // Dot at end — must wait to see if it's "Mr." or end-of-sentence.
        assert!(s.push("Hello.").is_empty());
        // After space arrives, boundary fires.
        let out = s.push(" World!");
        assert_eq!(out, vec!["Hello.".to_string()]);
        // "World!" still pending until something follows.
        let tail = s.flush();
        assert_eq!(tail.as_deref(), Some("World!"));
    }

    #[test]
    fn ellipsis_prefix_then_word_then_period_not_abbrev() {
        // "...Dr" still parses as the abbreviation "Dr" despite leading dots.
        assert_eq!(
            emit_all("...Dr. Smith arrived. End."),
            vec!["...Dr. Smith arrived.".to_string(), "End.".to_string()]
        );
    }

    #[test]
    fn tokenize_lowercases_and_strips_punctuation() {
        let toks = tokenize("Hello, World! It's fine.");
        // "it's" loses both apostrophe and dot; result is alnum-only.
        assert!(toks.contains("hello"));
        assert!(toks.contains("world"));
        assert!(toks.contains("fine"));
    }

    #[test]
    fn jaccard_identical_is_one_disjoint_is_zero() {
        let a = tokenize("two plus two equals four");
        let b = tokenize("two plus two equals four");
        assert!((jaccard(&a, &b) - 1.0).abs() < 1e-9);

        let c = tokenize("totally different words here");
        assert!((jaccard(&a, &c) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn jaccard_partial_overlap() {
        let a = tokenize("two plus two equals four");
        let b = tokenize("two plus two is four");
        // a = {two, plus, equals, four}, b = {two, plus, is, four}
        // intersection = {two, plus, four} = 3, union = 5 → 0.6
        let s = jaccard(&a, &b);
        assert!((s - 0.6).abs() < 1e-9, "expected ~0.6, got {s}");
    }

    #[test]
    fn echo_window_records_and_matches_repeat() {
        let mut w = EchoWindow::new(Duration::from_secs(30));
        w.record("Two plus two equals four.".into());
        let hit = w.check("two plus two equals four", 0.6);
        assert!(hit.is_some(), "exact repeat should flag");
        let (sim, _) = hit.unwrap();
        assert!(
            sim >= 0.99,
            "exact repeat similarity should be ~1.0, got {sim}"
        );
    }

    #[test]
    fn containment_catches_garbled_fragment_jaccard_misses() {
        // The assistant said a long sentence; the mic echo is transcribed as a
        // short, partly-garbled fragment ("seals"->"salves","breath"->"bread").
        let mut w = EchoWindow::new(Duration::from_secs(30));
        w.record("Seals can slow their heart rate and hold their breath for forty minutes.".into());
        let frag = "salves can hold their bread";
        // Jaccard is dragged down by the long turn's extra tokens -> misses at 0.6.
        assert!(
            w.check(frag, 0.6).is_none(),
            "jaccard should miss the garbled fragment"
        );
        // Containment scores the fragment's own coverage: {can,hold,their} of
        // {salves,can,hold,their,bread} = 3/5 = 0.6 -> caught.
        let hit = w.check_containment(frag, 0.6);
        assert!(hit.is_some(), "containment should catch the echo fragment");
    }

    #[test]
    fn cursor_drops_echo_passes_barge_in() {
        let mut t = EchoTracker::new(Duration::from_secs(15));
        t.record("The capital of France is Paris", Duration::from_millis(500));
        // Garbled echo fragment of the spoken line -> echo (advances cursor).
        assert!(t.is_echo("the capital of france", 0.6).is_some());
        // A genuine barge-in that isn't the spoken words -> passes.
        assert!(t.is_echo("what time is it", 0.6).is_none());
    }

    #[test]
    fn cursor_catches_split_echo_halves() {
        // The failure the time-window had: echo arrives in two late chunks; both
        // must drop (content match, no timing dependence).
        let mut t = EchoTracker::new(Duration::from_secs(15));
        t.record(
            "The Great Barrier Reef is the largest living structure on Earth visible from space",
            Duration::from_millis(6000),
        );
        assert!(t.is_echo("the largest living", 0.6).is_some());
        assert!(t.is_echo("structure on earth visible from space", 0.6).is_some());
    }

    #[test]
    fn cursor_ttl_expires() {
        let mut t = EchoTracker::new(Duration::from_millis(10));
        t.record("alpha bravo charlie delta echo", Duration::from_millis(100));
        std::thread::sleep(Duration::from_millis(20));
        // tokens aged out -> a later genuine utterance reusing them still passes.
        assert!(t.is_echo("alpha bravo charlie delta echo", 0.6).is_none());
    }

    #[test]
    fn echo_window_below_threshold_passes() {
        let mut w = EchoWindow::new(Duration::from_secs(30));
        w.record("The quick brown fox jumps over the lazy dog.".into());
        // Disjoint user input — well below 0.6.
        assert!(w.check("what is the weather today", 0.6).is_none());
    }

    #[test]
    fn echo_window_prunes_expired() {
        let mut w = EchoWindow::new(Duration::from_millis(10));
        w.record("ephemeral phrase here".into());
        std::thread::sleep(Duration::from_millis(20));
        // After TTL, prune drops the entry.
        assert!(w.check("ephemeral phrase here", 0.6).is_none());
    }
}
