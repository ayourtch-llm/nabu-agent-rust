//! Spoken control commands intercepted from the ASR stream before the LLM.
//!
//! Currently one: the *capture* command. Saying the trigger phrase (default
//! "capture nabu buffer") dumps the recent rtp-aec ring-buffer window to a file
//! — a hands-free way to grab the audio around a mishap for offline debugging.
//! The matching utterance is consumed (never reaches the LLM).

use std::path::{Path, PathBuf};

use tokio::sync::mpsc;

/// Config for the spoken capture command. `None` everywhere disables it.
#[derive(Clone)]
pub struct CaptureCfg {
    /// rtp-aec control base URL, e.g. `http://127.0.0.1:9988`.
    pub ctl: String,
    /// Directory rtp-aec writes dumps to (same host as rtp-aec).
    pub dir: String,
    /// Seconds of recent ring buffer to dump.
    pub secs: u64,
    /// Normalized trigger phrase (consecutive words).
    pub phrase: String,
    /// Optional device control base + LED index for a visual ack flash.
    pub led: Option<(String, u8)>,
}

/// LED index used for the capture-ack flash (avoid 6=wake, 11=recording, and
/// the agent's default in-flight indicator at 0).
const CAPTURE_LED: u8 = 9;

/// Lowercase, keep alphanumerics, collapse runs to single spaces.
fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.extend(c.to_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// True if `phrase` appears as consecutive words in `utterance`, tolerant to
/// how the ASR renders the *middle* word(s): a window the length of the phrase
/// matches when its first and last words equal the phrase's first and last
/// words. So "capture nabu buffer" also fires on "capture naboo buffer". A
/// single-word phrase requires an exact word match.
pub fn phrase_matches(utterance: &str, phrase: &str) -> bool {
    let un = normalize(utterance);
    let pn = normalize(phrase);
    let u: Vec<&str> = un.split(' ').filter(|s| !s.is_empty()).collect();
    let p: Vec<&str> = pn.split(' ').filter(|s| !s.is_empty()).collect();
    if p.is_empty() || u.len() < p.len() {
        return false;
    }
    let (pf, pl) = (p[0], p[p.len() - 1]);
    u.windows(p.len())
        .any(|w| w[0] == pf && w[w.len() - 1] == pl)
}

/// Pick the next non-overwriting `nabu-cap-NNNN.bin` path in `dir` (creating
/// the dir if needed). Scans existing files for the max index and increments.
fn next_capture_path(dir: &str) -> PathBuf {
    let _ = std::fs::create_dir_all(dir);
    let mut max_n = 0u32;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str() {
                if let Some(rest) = name.strip_prefix("nabu-cap-") {
                    if let Some(num) = rest.strip_suffix(".bin") {
                        if let Ok(n) = num.parse::<u32>() {
                            max_n = max_n.max(n);
                        }
                    }
                }
            }
        }
    }
    let mut n = max_n + 1;
    // Belt-and-suspenders: never overwrite even if scan missed something.
    loop {
        let p = Path::new(dir).join(format!("nabu-cap-{n:04}.bin"));
        if !p.exists() {
            return p;
        }
        n += 1;
    }
}

/// Trigger one capture: ask rtp-aec to dump the recent window to the next file.
async fn do_capture(client: &reqwest::Client, cfg: &CaptureCfg) {
    let path = next_capture_path(&cfg.dir);
    let path_str = path.to_string_lossy().to_string();
    // Build the query manually (NOT reqwest .query(), which percent-encodes the
    // path's slashes; rtp-aec's naive parser wants the raw path). Our paths are
    // generated (no spaces/&/=), so this is safe.
    let url = format!(
        "{}/dump?last={}&path={}",
        cfg.ctl.trim_end_matches('/'),
        cfg.secs,
        path_str
    );
    let resp = client.get(&url).send().await;
    match resp {
        Ok(r) => {
            let body = r.text().await.unwrap_or_default();
            eprintln!("[capture] dumped last {}s -> {} ({})", cfg.secs, path_str, body.trim());
            flash_led(client, cfg).await;
        }
        Err(e) => eprintln!("[capture] FAILED ({url}): {e}"),
    }
}

/// Brief green ack flash on the device (best-effort).
async fn flash_led(client: &reqwest::Client, cfg: &CaptureCfg) {
    let Some((base, idx)) = &cfg.led else { return };
    let set = format!("{}/cmd", base.trim_end_matches('/'));
    let on = format!("led {idx} 0 255 0");
    let _ = client.get(&set).query(&[("c", on.as_str())]).send().await;
    tokio::time::sleep(std::time::Duration::from_millis(900)).await;
    let off = format!("led {idx} 0 0 0");
    let _ = client.get(&set).query(&[("c", off.as_str())]).send().await;
}

/// Wrap an utterance stream: intercept the capture phrase (fire the dump and
/// swallow the utterance), pass everything else through unchanged.
pub fn spawn_command_filter(
    mut rx: mpsc::Receiver<String>,
    client: reqwest::Client,
    cfg: Option<CaptureCfg>,
) -> mpsc::Receiver<String> {
    let (tx, out_rx) = mpsc::channel::<String>(64);
    tokio::spawn(async move {
        while let Some(line) = rx.recv().await {
            if let Some(cfg) = &cfg {
                if phrase_matches(&line, &cfg.phrase) {
                    eprintln!("[capture] heard '{}' -> capturing", line.trim());
                    let client = client.clone();
                    let cfg = cfg.clone();
                    tokio::spawn(async move { do_capture(&client, &cfg).await });
                    continue; // consume the command; do not forward to the LLM
                }
            }
            if tx.send(line).await.is_err() {
                break;
            }
        }
    });
    out_rx
}

#[cfg(test)]
mod tests {
    use super::phrase_matches;
    #[test]
    fn matches_phrase_variants() {
        let p = "capture nabu buffer";
        assert!(phrase_matches("capture nabu buffer", p));
        assert!(phrase_matches("Capture Naboo buffer.", p)); // middle word rendered differently
        assert!(phrase_matches("um, capture nabu buffer please", p)); // embedded
        assert!(!phrase_matches("capture buffer", p)); // wrong length
        assert!(!phrase_matches("what's the weather", p));
        assert!(!phrase_matches("capture the moment in a buffer", p)); // first/last too far
    }
}

/// Build the capture LED target from the agent's `--led-addr` form (host or
/// host:port, with or without scheme).
pub fn led_target(led_addr: &Option<String>) -> Option<(String, u8)> {
    led_addr.as_ref().map(|addr| {
        let base = if addr.starts_with("http://") || addr.starts_with("https://") {
            addr.trim_end_matches('/').to_string()
        } else {
            format!("http://{}", addr.trim_end_matches('/'))
        };
        (base, CAPTURE_LED)
    })
}
