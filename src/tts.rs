use anyhow::{Context, Result};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::warn;

pub async fn spawn_udp_sender(target: &str) -> Result<mpsc::Sender<String>> {
    let socket = UdpSocket::bind("0.0.0.0:0")
        .await
        .context("binding local UDP socket for TTS sender")?;
    socket
        .connect(target)
        .await
        .with_context(|| format!("connecting TTS UDP socket to {target}"))?;
    eprintln!("nabu-agent: TTS UDP target {target}");

    let (tx, mut rx) = mpsc::channel::<String>(32);
    tokio::spawn(async move {
        while let Some(text) = rx.recv().await {
            let mut bytes = text.into_bytes();
            bytes.push(b'\n');
            if let Err(e) = socket.send(&bytes).await {
                warn!("tts send error: {e}");
            }
        }
    });
    Ok(tx)
}
