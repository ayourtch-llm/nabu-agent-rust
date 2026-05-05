use anyhow::Result;
use clap::Parser;
use std::io::Write;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;

mod asr;
mod conv;
mod llm;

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

    /// Bind a UDP socket here for ASR utterances. If unset, read from stdin.
    #[arg(long)]
    asr_addr: Option<String>,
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
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let client = reqwest::Client::new();
    let mut conv = match args.system.as_deref() {
        Some(s) => Conversation::with_system(s),
        None => Conversation::new(),
    };
    let opts = llm::ChatOpts {
        base_url: &args.llm_url,
        model: &args.model,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        enable_thinking: args.enable_thinking,
    };

    eprintln!(
        "nabu-agent: {} (model: {}, thinking: {})",
        args.llm_url, args.model, args.enable_thinking
    );

    let mut input_rx = match &args.asr_addr {
        Some(addr) => asr::spawn_udp_listener(addr).await?,
        None => {
            eprintln!("nabu-agent: reading utterances from stdin (Ctrl-D to quit)");
            spawn_stdin_reader()
        }
    };

    enum Outcome {
        Done(anyhow::Result<String>),
        Interrupt(Option<String>),
    }

    let Some(first) = input_rx.recv().await else { return Ok(()) };
    eprintln!("[user] {first}");
    conv.push_user(first);

    loop {
        let mut full = String::new();
        let outcome = tokio::select! {
            res = llm::stream_chat(&client, &opts, &conv.messages, |d| {
                full.push_str(d);
                print!("{d}");
                let _ = std::io::stdout().flush();
            }) => Outcome::Done(res),
            new_utt = input_rx.recv() => Outcome::Interrupt(new_utt),
        };
        println!();

        match outcome {
            Outcome::Done(Ok(_)) => {
                conv.push_assistant(full);
                match input_rx.recv().await {
                    Some(utt) => {
                        eprintln!("[user] {utt}");
                        conv.push_user(utt);
                    }
                    None => return Ok(()),
                }
            }
            Outcome::Done(Err(e)) => {
                eprintln!("[llm error] {e:#}");
                for cause in e.chain().skip(1) {
                    eprintln!("  caused by: {cause}");
                }
                conv.messages.pop();
                match input_rx.recv().await {
                    Some(utt) => {
                        eprintln!("[user] {utt}");
                        conv.push_user(utt);
                    }
                    None => return Ok(()),
                }
            }
            Outcome::Interrupt(Some(new_utt)) => {
                eprintln!("[interrupted]");
                if !full.is_empty() {
                    conv.push_assistant(full);
                }
                eprintln!("[user] {new_utt}");
                conv.push_user(new_utt);
            }
            Outcome::Interrupt(None) => {
                if !full.is_empty() {
                    conv.push_assistant(full);
                }
                return Ok(());
            }
        }
    }
}
