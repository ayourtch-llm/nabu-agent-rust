use anyhow::{Result, anyhow};
use futures::StreamExt;
use serde_json::json;

use crate::conv::Message;

pub struct ChatOpts<'a> {
    pub base_url: &'a str,
    pub model: &'a str,
    pub max_tokens: u32,
    pub temperature: f32,
    pub enable_thinking: bool,
}

pub async fn stream_chat<F>(
    client: &reqwest::Client,
    opts: &ChatOpts<'_>,
    messages: &[Message],
    mut on_delta: F,
) -> Result<String>
where
    F: FnMut(&str),
{
    let url = format!("{}/v1/chat/completions", opts.base_url.trim_end_matches('/'));
    let body = json!({
        "model": opts.model,
        "messages": messages,
        "stream": true,
        "max_tokens": opts.max_tokens,
        "temperature": opts.temperature,
        "chat_template_kwargs": { "enable_thinking": opts.enable_thinking },
    });

    let resp = client.post(&url).json(&body).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("LLM HTTP {}: {}", status, text));
    }

    let mut stream = resp.bytes_stream();
    let mut full = String::new();
    let mut buf: Vec<u8> = Vec::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buf.extend_from_slice(&chunk);
        loop {
            let Some(pos) = buf.iter().position(|&b| b == b'\n') else { break };
            let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            if line.is_empty() { continue; }
            let Some(payload) = line.strip_prefix("data: ") else { continue; };
            if payload == "[DONE]" { return Ok(full); }
            let v: serde_json::Value = match serde_json::from_str(payload) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if let Some(content) = v["choices"][0]["delta"]["content"].as_str() {
                if !content.is_empty() {
                    on_delta(content);
                    full.push_str(content);
                }
            }
        }
    }

    Ok(full)
}
