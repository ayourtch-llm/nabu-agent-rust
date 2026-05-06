use anyhow::{Context, Result, anyhow};
use tokio::net::{UdpSocket, lookup_host};
use tokio::sync::mpsc;
use tracing::warn;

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
}
