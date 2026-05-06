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
