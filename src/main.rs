use anyhow::Result;
use clap::Parser;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;

mod asr;
mod command;
mod conv;
mod llm;
mod mcp;
mod tts;

use conv::Conversation;

#[derive(Parser, Debug)]
#[command(name = "nabu-agent")]
struct Args {
    #[arg(long, default_value = "http://localhost:8080")]
    llm_url: String,

    #[arg(long, default_value = "local")]
    model: String,

    #[arg(long)]
    system: Option<String>,

    #[arg(long, default_value_t = 1024)]
    max_tokens: u32,

    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    #[arg(long)]
    enable_thinking: bool,

    /// Top-level `reasoning_effort` field for OpenAI-compatible backends
    /// (e.g. DeepSeek V4 Flash on 192.168.0.192:8000). One of
    /// `low`, `medium`, `high`, or `none` to omit the field.
    #[arg(long, default_value = "low")]
    reasoning_effort: String,

    /// Bind a UDP socket here for ASR utterances. If unset, read from stdin.
    #[arg(long)]
    asr_addr: Option<String>,

    /// Send each completed assistant turn as a UDP datagram to host:port (e.g. a kokoro-tts speak-server).
    #[arg(long)]
    tts_out: Option<String>,

    /// Pace sentences to speak-server so at most ~this many ms of audio is
    /// queued downstream (needs --tts-status-addr for the dur_ms feedback).
    /// Keeps the queue shallow → crisp barge-in flush + stable reference timing
    /// for a software echo filter. Larger = smoother playout, slower flush.
    #[arg(long, default_value_t = 1000)]
    tts_lead_ms: u64,

    /// Best-effort HTTP POST (no body) to this URL when the user interrupts
    /// mid-reply, telling speak-server to drop its queued TTS audio so the
    /// speakers actually go quiet within ~200ms. Off by default; opt-in.
    /// Example: --tts-flush-url http://host:port/flush
    #[arg(long)]
    tts_flush_url: Option<String>,

    /// Drop incoming ASR utterances whose token *containment* in a recent
    /// assistant sentence (last 30s) is at or above this threshold. 0.0
    /// disables. Short inputs (≤2 tokens) always pass through so the user can
    /// still interrupt with "ok"/"stop"/"no".
    #[arg(long, default_value_t = 0.6)]
    echo_dedup_threshold: f64,

    /// Listen for speak-server --status-out playout events (utterance text +
    /// dur_ms). When set, echo dedup uses the word-level cursor: a fragment
    /// matching the currently-due spoken tokens is echo; everything else (incl.
    /// barge-in) passes. Example: --tts-status-addr 0.0.0.0:9879
    #[arg(long)]
    tts_status_addr: Option<String>,

    /// Echo cursor: how long a spoken token stays matchable (the ASR can deliver
    /// echo many seconds late after coalescing, so keep this generous).
    #[arg(long, default_value_t = 15000)]
    echo_ttl_ms: u64,

    /// Coalesce ASR fragments at turn start: after the first fragment of a new
    /// turn, keep appending any that arrive within this many ms of the previous
    /// one before firing the LLM, so an utterance the ASR split across datagrams
    /// is reunited. Applies ONLY when idle/starting a turn — a barge-in during a
    /// reply stays an immediate interrupt. 0 = disabled. Costs up to this much
    /// added latency from "user stops" to "LLM fires". Tune to the real
    /// inter-fragment gap (watch the [user] logs with the live mic).
    #[arg(long, default_value_t = 450)]
    input_debounce_ms: u64,

    /// Treat a new utterance arriving within this many ms of a turn starting as
    /// a *continuation* (the ASR split one utterance across datagrams) rather
    /// than a barge-in, even if the reply has already started streaming. 0 =
    /// only merge while still waiting for the first token (the safe default that
    /// never swallows a genuine quick interrupt). Try ~700 if fast-LLM splits
    /// still slip through.
    #[arg(long, default_value_t = 0)]
    continuation_grace_ms: u64,

    /// Light one LED on the Nabu device blue (over its HTTP control endpoint)
    /// while a request is in flight to the LLM, then turn it off when the
    /// response starts coming back. Non-blocking; failures are ignored. Value
    /// is the device host or host:port (e.g. 192.168.0.183). Unset = disabled.
    #[arg(long)]
    led_addr: Option<String>,

    /// Which LED index (0..11) the in-flight indicator uses. Avoid 6 (wake) and
    /// 11 (recording). Only used with --led-addr.
    #[arg(long, default_value_t = 0)]
    led_index: u8,

    /// Spawn an MCP server subprocess. Repeatable. Each value is a shell-tokenised command.
    /// Example: --mcp "npx -y @modelcontextprotocol/server-everything"
    #[arg(long)]
    mcp: Vec<String>,

    /// Diagnostic: pretty-print the JSON payload sent to the LLM
    /// (`[llm-request]`) and the assembled response text
    /// (`[llm-response]`, plus `[llm-tool-calls]` on tool-call turns) on
    /// stderr each turn. Useful for reasoning about prompt assembly.
    #[arg(long)]
    log_llm: bool,

    /// rtp-aec HTTP control base URL (e.g. http://127.0.0.1:9988). Enables the
    /// spoken "capture" command: saying the capture phrase dumps the recent
    /// ring-buffer window to a file via rtp-aec's /dump. Unset = disabled.
    #[arg(long)]
    aec_ctl: Option<String>,

    /// Directory rtp-aec writes capture dumps to (same host as rtp-aec — it does
    /// the write). Auto-created. Files are nabu-cap-NNNN.bin, auto-incrementing.
    #[arg(long, default_value = "nabu-captures")]
    capture_dir: String,

    /// How many recent seconds the spoken capture command dumps from the ring.
    #[arg(long, default_value_t = 30)]
    capture_secs: u64,

    /// Spoken trigger phrase (matched as normalized consecutive words in an ASR
    /// utterance). The utterance is consumed — it never reaches the LLM.
    #[arg(long, default_value = "capture nabu buffer")]
    capture_phrase: String,
}

/// First-emit-per-turn gate. Flips `pending` to false whether or not the
/// sentinel actually goes out (the bool tracks "have we emitted any audio
/// for this turn yet?", which is independent of TTS plumbing succeeding).
///
/// Sends "[FLUSH]" in-band on the same UDP channel as regular sentences.
/// Going in-band — instead of an out-of-band HTTP POST to /flush — avoids
/// a race where speak-server's HTTP handler drains the UDP socket and
/// inadvertently swallows the just-arrived first sentence of the new turn.
/// UDP from a single sender preserves order, so the sentinel is processed
/// strictly before the first sentence that follows it.
/// Control token the model emits (per ECHO_INSTRUCTION) when it judges an
/// incoming utterance to be an echo of its own recent speech. The model won't
/// reliably emit an *empty* reply when told to stay silent, so we have it emit
/// this sentinel and enforce the silence here in code.
const ECHO_SENTINEL: &str = "[ECHO]";

/// Appended to the user-supplied system prompt so the [ECHO] protocol stays in
/// sync with is_echo_sentinel() regardless of the persona prompt.
const ECHO_INSTRUCTION: &str = "\n\nThe microphone sometimes transcribes your own spoken replies back to you as garbled, partial, or repeated fragments of what you just said. If an incoming message looks like an echo of your own recent words rather than a genuine new request from the user, reply with exactly [ECHO] and nothing else. The [ECHO] marker is the one exception to any no-symbols rule: output it verbatim, including the square brackets, with no other text.";

/// True if the model's reply is the echo sentinel (tolerating leading
/// whitespace and any trailing punctuation the model may tack on).
fn is_echo_sentinel(text: &str) -> bool {
    text.trim_start()
        .to_ascii_uppercase()
        .starts_with(ECHO_SENTINEL)
}

/// Wait for the next utterance, then coalesce any follow-on fragments that
/// arrive within `debounce_ms` of the previous one (space-joined), reuniting an
/// utterance the ASR split across datagrams before we fire the LLM. The first
/// recv blocks indefinitely (idle, waiting for the user); only the follow-ons
/// are time-boxed. Returns None when the channel closes. Used only at turn-start
/// recv points, so a barge-in mid-reply is unaffected.
async fn coalesce_utterance(
    rx: &mut mpsc::Receiver<String>,
    debounce_ms: u64,
) -> Option<String> {
    let mut acc = rx.recv().await?;
    if debounce_ms == 0 {
        return Some(acc);
    }
    loop {
        match tokio::time::timeout(Duration::from_millis(debounce_ms), rx.recv()).await {
            Ok(Some(next)) => {
                if !acc.is_empty() {
                    acc.push(' ');
                }
                acc.push_str(&next);
            }
            Ok(None) => break, // channel closed; return what we have
            Err(_) => break,   // quiet for debounce_ms; the utterance is complete
        }
    }
    Some(acc)
}

/// Non-blocking "request in flight" indicator: drives one LED on the Nabu
/// device over its HTTP control endpoint (`/cmd?c=led <idx> <r> <g> <b>`).
/// on()/off() each fire-and-forget a GET on a spawned task, so the agent's
/// request path never blocks on (or fails because of) the device.
#[derive(Clone)]
struct LedNotifier {
    client: reqwest::Client,
    url: String,
    index: u8,
}

impl LedNotifier {
    fn new(client: reqwest::Client, addr: &str, index: u8) -> Self {
        let base = if addr.starts_with("http://") || addr.starts_with("https://") {
            addr.trim_end_matches('/').to_string()
        } else {
            format!("http://{}", addr.trim_end_matches('/'))
        };
        Self { client, url: format!("{base}/cmd"), index }
    }

    fn send(&self, cmd: String) {
        let client = self.client.clone();
        let url = self.url.clone();
        tokio::spawn(async move {
            let _ = client
                .get(&url)
                .query(&[("c", cmd)])
                .timeout(Duration::from_secs(2))
                .send()
                .await;
        });
    }

    /// Blue: request sent, waiting for the model to respond. Full brightness.
    fn thinking(&self) {
        self.send(format!("led {} 0 0 255", self.index));
    }

    /// Yellow: the response has started streaming back. Full brightness.
    fn streaming(&self) {
        self.send(format!("led {} 255 255 0", self.index));
    }

    /// Turn just that LED off (not the global `off`, which would also clear the
    /// wake/recording indicators).
    fn off(&self) {
        self.send(format!("led {} 0 0 0", self.index));
    }
}

fn flush_speak_queue_if_pending(pending: &mut bool, tx: &mpsc::Sender<tts::PacerMsg>) {
    if !std::mem::replace(pending, false) {
        return;
    }
    match tx.try_send(tts::PacerMsg::Flush) {
        Ok(()) => eprint!("🫸"),
        Err(e) => tracing::warn!("tts flush sentinel send failed: {e}"),
    }
}

fn spawn_stdin_reader() -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel(8);
    tokio::spawn(async move {
        let stdin = tokio::io::stdin();
        let mut lines = BufReader::new(stdin).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim().to_string();
            if line.is_empty() { continue; }
            if tx.send(line).await.is_err() { break; }
        }
    });
    rx
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("nabu_agent_rust=info,warn")),
        )
        .init();

    let args = Args::parse();
    let client = reqwest::Client::new();
    let led = args.led_addr.as_deref().map(|addr| {
        eprintln!("nabu-agent: LED in-flight indicator -> {addr} (led {})", args.led_index);
        LedNotifier::new(client.clone(), addr, args.led_index)
    });

    // Spawn MCP servers
    let mut registry = mcp::ToolRegistry::new();
    for (i, spec) in args.mcp.iter().enumerate() {
        let parts: Vec<String> = spec.split_whitespace().map(|s| s.to_string()).collect();
        if parts.is_empty() { continue; }
        let name = format!("mcp{}", i);
        eprintln!("nabu-agent: spawning MCP server {name}: {:?}", parts);
        let mc = mcp::McpClient::spawn(name.clone(), parts).await?;
        eprintln!("nabu-agent: {name} exposed tools: {:?}", mc.tool_names());
        registry.add(mc);
    }
    let tool_defs: Vec<serde_json::Value> = registry.openai_tool_defs();

    // Bake the [ECHO] echo-suppression protocol into the system prompt so it
    // stays in sync with is_echo_sentinel() regardless of the persona prompt.
    let system_prompt = match args.system.as_deref() {
        Some(s) => format!("{s}{ECHO_INSTRUCTION}"),
        None => ECHO_INSTRUCTION.trim_start().to_string(),
    };
    let mut conv = Conversation::with_system(&system_prompt);
    let reasoning_effort_opt: Option<&str> = match args.reasoning_effort.as_str() {
        "none" => None,
        other => Some(other),
    };
    let opts = llm::ChatOpts {
        base_url: &args.llm_url,
        model: &args.model,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        enable_thinking: args.enable_thinking,
        reasoning_effort: reasoning_effort_opt,
        tools: if tool_defs.is_empty() { None } else { Some(&tool_defs) },
    };

    eprintln!(
        "nabu-agent: {} (model: {}, thinking: {}, reasoning_effort: {}, tools: {})",
        args.llm_url,
        args.model,
        args.enable_thinking,
        args.reasoning_effort,
        tool_defs.len()
    );

    let tts = match &args.tts_out {
        Some(target) => {
            let udp_tx = tts::spawn_udp_sender(target).await?;
            let paced = args.tts_status_addr.is_some();
            if paced {
                eprintln!("nabu-agent: TTS pacing on (lead {}ms)", args.tts_lead_ms);
            }
            Some(tts::spawn_tts_pacer(udp_tx, args.tts_lead_ms, paced))
        }
        None => None,
    };

    if let Some(url) = &args.tts_flush_url {
        eprintln!("nabu-agent: TTS flush URL {url}");
    }

    let echo_window = Arc::new(Mutex::new(tts::EchoWindow::new(Duration::from_secs(30))));
    if args.echo_dedup_threshold > 0.0 {
        eprintln!(
            "nabu-agent: echo dedup threshold {:.2} (30s window)",
            args.echo_dedup_threshold
        );
    }

    // Optional word-level echo cursor fed by speak-server --status-out.
    let echo_tracker = match &args.tts_status_addr {
        Some(addr) => {
            let tracker = Arc::new(Mutex::new(tts::EchoTracker::new(
                Duration::from_millis(args.echo_ttl_ms),
            )));
            let dur_tx = tts.as_ref().map(|p| p.dur_tx.clone());
            tts::spawn_tts_status_listener(addr, Some(tracker.clone()), dur_tx).await?;
            eprintln!("nabu-agent: echo cursor (ttl {}ms)", args.echo_ttl_ms);
            Some(tracker)
        }
        None => None,
    };

    let raw_input_rx = match &args.asr_addr {
        Some(addr) => asr::spawn_udp_listener(addr).await?,
        None => {
            eprintln!("nabu-agent: reading utterances from stdin (Ctrl-D to quit)");
            spawn_stdin_reader()
        }
    };
    let filtered_rx = tts::spawn_echo_filter(
        raw_input_rx,
        echo_window.clone(),
        args.echo_dedup_threshold,
        echo_tracker,
    );

    // Spoken control commands (e.g. "capture nabu buffer") are intercepted here,
    // after echo filtering and before the LLM. Disabled unless --aec-ctl is set.
    let capture_cfg = args.aec_ctl.as_ref().map(|ctl| command::CaptureCfg {
        ctl: ctl.clone(),
        dir: args.capture_dir.clone(),
        secs: args.capture_secs,
        phrase: args.capture_phrase.clone(),
        led: command::led_target(&args.led_addr),
    });
    if let Some(cfg) = &capture_cfg {
        eprintln!(
            "nabu-agent: spoken capture enabled — phrase '{}' -> {}/dump (last {}s) into {}/",
            cfg.phrase, cfg.ctl, cfg.secs, cfg.dir
        );
    }
    let mut input_rx = command::spawn_command_filter(filtered_rx, client.clone(), capture_cfg);

    enum Outcome {
        Done(anyhow::Result<llm::StreamOutcome>),
        Interrupt(Option<String>),
    }

    let Some(first) = coalesce_utterance(&mut input_rx, args.input_debounce_ms).await else {
        return Ok(());
    };
    eprintln!("[user] {first}");
    conv.push_user(first);

    let mut asr_open = true;
    // True at the start of each user-driven turn; flips false on the first
    // sentence emitted to tts_tx for that turn. Drives the speak-server
    // /flush POST so every new turn starts with a clean playback queue.
    // Stays false across tool-call iterations within the same turn.
    let mut pending_flush = true;
    loop {
        let mut full = String::new();
        let mut splitter = tts::SentenceSplitter::new();
        // Request in flight: blue while waiting, yellow once the response
        // starts streaming (below), off when the turn is done (after select).
        if let Some(l) = &led {
            l.thinking();
        }
        let mut led_streaming = false;
        let req_start = std::time::Instant::now();
        if args.log_llm {
            match serde_json::to_string_pretty(&conv.messages) {
                Ok(s) => eprintln!("[llm-request] {s}"),
                Err(e) => eprintln!("[llm-request] (serialize error: {e})"),
            }
        }
        let outcome = tokio::select! {
            res = llm::stream_chat(&client, &opts, &conv.messages, |d| {
                // Response is streaming back: switch the LED blue -> yellow on
                // the first token.
                if !led_streaming {
                    if let Some(l) = &led {
                        l.streaming();
                    }
                    led_streaming = true;
                }
                full.push_str(d);
                print!("{d}");
                let _ = std::io::stdout().flush();
                if let Some(p) = &tts {
                    // Suppress all speech for a turn the model has flagged as an
                    // echo of itself. [ECHO] has no sentence punctuation, so the
                    // splitter buffers it until flush — nothing leaks mid-stream.
                    if !is_echo_sentinel(&full) {
                        for sentence in splitter.push(d) {
                            echo_window.lock().expect("echo window poisoned").record(sentence.clone());
                            flush_speak_queue_if_pending(&mut pending_flush, &p.tx);
                            let _ = p.tx.try_send(tts::PacerMsg::Speak(sentence));
                        }
                    }
                }
            }) => Outcome::Done(res),
            new_utt = input_rx.recv(), if asr_open => Outcome::Interrupt(new_utt),
        };
        // Turn done (or interrupted / errored / empty): clear the LED.
        if let Some(l) = &led {
            l.off();
        }
        println!();

        match outcome {
            Outcome::Done(Ok(stream_out)) => {
                if args.log_llm {
                    eprintln!("[llm-response] {}", stream_out.text);
                }
                if let Some(p) = &tts {
                    if !is_echo_sentinel(&full) {
                        if let Some(tail) = splitter.flush() {
                            echo_window
                                .lock()
                                .expect("echo window poisoned")
                                .record(tail.clone());
                            flush_speak_queue_if_pending(&mut pending_flush, &p.tx);
                            let _ = p.tx.try_send(tts::PacerMsg::Speak(tail));
                        }
                    }
                }
                if stream_out.tool_calls.is_empty() {
                    // Plain text turn complete.
                    if is_echo_sentinel(&stream_out.text) {
                        // Echo: speech was already suppressed above. Drop the
                        // echo user turn so it doesn't pollute the context, and
                        // don't record the sentinel as an assistant reply.
                        eprintln!("🔇 echo suppressed");
                        conv.messages.pop();
                    } else {
                        conv.push_assistant(stream_out.text);
                    }
                    if !asr_open { return Ok(()); }
                    match coalesce_utterance(&mut input_rx, args.input_debounce_ms).await {
                        Some(utt) => {
                            eprintln!("[user] {utt}");
                            conv.push_user(utt);
                            pending_flush = true;
                        }
                        None => return Ok(()),
                    }
                } else {
                    // Model wants to call tools. Push assistant message + invoke each.
                    let tc_json = serde_json::Value::Array(
                        stream_out.tool_calls.iter().map(|tc| {
                            serde_json::json!({
                                "id": tc.id,
                                "type": "function",
                                "function": { "name": tc.name, "arguments": tc.arguments },
                            })
                        }).collect()
                    );
                    if args.log_llm {
                        match serde_json::to_string_pretty(&tc_json) {
                            Ok(s) => eprintln!("[llm-tool-calls] {s}"),
                            Err(e) => eprintln!("[llm-tool-calls] (serialize error: {e})"),
                        }
                    }
                    let assistant_text = if stream_out.text.is_empty() { None } else { Some(stream_out.text.clone()) };
                    conv.push_assistant_with_tool_calls(assistant_text, tc_json);

                    for tc in &stream_out.tool_calls {
                        eprintln!("[tool_call] {}({})", tc.name, tc.arguments);
                        let args: serde_json::Value = if tc.arguments.is_empty() {
                            serde_json::Value::Null
                        } else {
                            match serde_json::from_str(&tc.arguments) {
                                Ok(v) => v,
                                Err(e) => {
                                    let err = format!("(args parse error: {e})");
                                    eprintln!("[tool_result {}] {err}", tc.name);
                                    conv.push_tool_result(&tc.id, &tc.name, err);
                                    continue;
                                }
                            }
                        };
                        let result = match registry.find_owner(&tc.name) {
                            Some(mc) => match mc.call(&tc.name, args).await {
                                Ok(s) => s,
                                Err(e) => format!("(error: {e})"),
                            },
                            None => format!("(no MCP server exposes tool {})", tc.name),
                        };
                        eprintln!("[tool_result {}] {}", tc.name, result);
                        conv.push_tool_result(&tc.id, &tc.name, result);
                    }
                    // Loop back into stream_chat without consuming a new user message.
                }
            }
            Outcome::Done(Err(e)) => {
                eprintln!("[llm error] {e:#}");
                for cause in e.chain().skip(1) {
                    eprintln!("  caused by: {cause}");
                }
                conv.messages.pop();
                if !asr_open { return Ok(()); }
                match coalesce_utterance(&mut input_rx, args.input_debounce_ms).await {
                    Some(utt) => {
                        eprintln!("[user] {utt}");
                        conv.push_user(utt);
                        pending_flush = true;
                    }
                    None => return Ok(()),
                }
            }
            Outcome::Interrupt(Some(new_utt)) => {
                // Continuation vs barge-in: if the assistant hasn't said
                // anything yet (still waiting for the first token), the ASR
                // almost certainly split one utterance across datagrams — merge
                // it into the pending user turn and re-ask the whole thing
                // rather than killing the first half. The optional grace window
                // extends this a bit past first-token for fast-LLM splits.
                let continuation = full.is_empty()
                    || (args.continuation_grace_ms > 0
                        && req_start.elapsed() < Duration::from_millis(args.continuation_grace_ms));
                if continuation {
                    eprintln!("[continuation] +{new_utt}");
                    if !conv.append_to_last_user(&new_utt) {
                        conv.push_user(new_utt);
                    }
                    pending_flush = true;
                } else {
                    eprintln!("[interrupted]");
                    if !is_echo_sentinel(&full) {
                        conv.push_assistant(full);
                    }
                    eprintln!("[user] {new_utt}");
                    conv.push_user(new_utt);
                    pending_flush = true;
                }
            }
            Outcome::Interrupt(None) => {
                asr_open = false;
                if !full.is_empty() && !is_echo_sentinel(&full) {
                    conv.push_assistant(full);
                }
            }
        }
    }
}
