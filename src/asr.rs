use anyhow::Result;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::{debug, warn};

pub async fn spawn_udp_listener(addr: &str) -> Result<mpsc::Receiver<String>> {
    let socket = UdpSocket::bind(addr).await?;
    let local = socket.local_addr()?;
    eprintln!("nabu-agent: ASR UDP listening on {local}");
    let (tx, rx) = mpsc::channel(32);

    tokio::spawn(async move {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let (n, peer) = match socket.recv_from(&mut buf).await {
                Ok(x) => x,
                Err(e) => {
                    warn!("asr recv error: {e}");
                    continue;
                }
            };
            let text = String::from_utf8_lossy(&buf[..n]);
            let utt = text
                .trim_start_matches(|c: char| {
                    c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '-')
                })
                .trim_end()
                .to_string();
            if utt.is_empty() {
                debug!("asr: dropping empty datagram from {peer}");
                continue;
            }
            if tx.send(utt).await.is_err() {
                break;
            }
        }
    });

    Ok(rx)
}
