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

/// Tracks the TTS playout window reported by speak-server's `--status-out`, so
/// the agent only treats ASR input as possible echo while audio is (recently)
/// in the air. Outside the window the assistant is silent → input can't be echo
/// → genuine user speech (incl. barge-in that diverges from the script) passes.
pub struct PlayoutGate {
    active: bool,
    last_active: Instant,
}

impl Default for PlayoutGate {
    fn default() -> Self {
        Self {
            active: false,
            last_active: Instant::now(),
        }
    }
}

impl PlayoutGate {
    pub fn set_active(&mut self, on: bool) {
        self.active = on;
        self.last_active = Instant::now();
    }

    /// Echo-possible if speaking now, or within `hangover` of the last activity.
    /// The hangover must cover the device's jitter-buffer + ring playout tail
    /// (~340ms) plus acoustic decay, since speak-server reports its *local* queue
    /// draining — the Nabu keeps playing for a bit after `idle`.
    pub fn open(&self, hangover: Duration) -> bool {
        self.active || self.last_active.elapsed() < hangover
    }
}

/// Listen for speak-server `--status-out` events (one JSON datagram each):
/// `speaking`/`idle` drive the playout gate; `utterance` records the text that
/// actually played into the echo window (ground truth vs what the agent sent,
/// since flushes can drop queued phrases).
pub async fn spawn_tts_status_listener(
    addr: &str,
    window: Arc<Mutex<EchoWindow>>,
    gate: Arc<Mutex<PlayoutGate>>,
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
            match val.get("event").and_then(|v| v.as_str()) {
                Some("speaking") => {
                    eprintln!("tts: speaking");
                    gate.lock().expect("gate poisoned").set_active(true);
                }
                Some("idle") => {
                    eprintln!("tts: idle");
                    gate.lock().expect("gate poisoned").set_active(false);
                }
                Some("utterance") => {
                    if let Some(text) = val.get("text").and_then(|v| v.as_str()) {
                        eprintln!("tts: utterance '{text}'");
                        window
                            .lock()
                            .expect("echo window poisoned")
                            .record(text.to_string());
                    }
                }
                _ => {}
            }
        }
    });
    Ok(())
}

/// Wrap a raw utterance receiver with an echo filter. When `threshold > 0`,
/// each incoming utterance with more than 2 tokens is checked (by asymmetric
/// containment) against the shared window; matches at or above `threshold` are
/// dropped (logged). `threshold == 0.0` disables the filter entirely.
/// Short utterances (≤ 2 tokens) always pass through so users can interrupt
/// with "ok"/"stop"/"no" even when those words appear in assistant output.
///
/// When a `gate` is provided (speak-server `--status-out` is wired up), dedup is
/// applied ONLY while TTS is recently playing (`open(hangover)`) — outside that
/// window the assistant is silent, so input can't be echo and passes untouched
/// (this is what preserves genuine barge-in). With no gate, dedup applies
/// always (legacy behaviour, just with the better containment metric).
pub fn spawn_echo_filter(
    mut raw_rx: mpsc::Receiver<String>,
    window: Arc<Mutex<EchoWindow>>,
    threshold: f64,
    gate: Option<Arc<Mutex<PlayoutGate>>>,
    hangover: Duration,
) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel::<String>(32);
    tokio::spawn(async move {
        while let Some(utt) = raw_rx.recv().await {
            let gate_open = gate
                .as_ref()
                .map_or(true, |g| g.lock().expect("gate poisoned").open(hangover));
            // The ≤2-token passthrough lets the user interrupt with "ok"/"stop"
            // when the assistant is silent. But while TTS is actually playing (a
            // real gate is open), short fragments that MATCH the spoken words are
            // echo — and a genuine short interjection that ISN'T in the script
            // still scores containment 0 and passes. So with an active gate,
            // check all lengths; without a gate, keep the short-input passthrough.
            let check_all_lengths = gate.is_some() && gate_open;
            if threshold > 0.0 && gate_open && (check_all_lengths || tokenize(&utt).len() > 2) {
                let hit = {
                    let mut w = window.lock().expect("echo window poisoned");
                    w.check_containment(&utt, threshold)
                };
                if let Some((sim, age)) = hit {
                    eprintln!(
                        "echo dropped: '{utt}' (containment={sim:.2} vs assistant turn {:.1}s ago)",
                        age.as_secs_f64()
                    );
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
    fn playout_gate_open_closes_after_hangover() {
        let mut g = PlayoutGate::default();
        g.set_active(true);
        assert!(g.open(Duration::from_millis(100)));
        g.set_active(false);
        assert!(g.open(Duration::from_millis(100)), "within hangover -> open");
        std::thread::sleep(Duration::from_millis(120));
        assert!(!g.open(Duration::from_millis(100)), "past hangover -> closed");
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
