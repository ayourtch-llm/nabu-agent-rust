use anyhow::{Result, anyhow};
use futures::StreamExt;
use serde_json::json;
use std::collections::BTreeMap;

use crate::conv::Message;

pub struct ChatOpts<'a> {
    pub base_url: &'a str,
    pub model: &'a str,
    pub max_tokens: u32,
    pub temperature: f32,
    pub enable_thinking: bool,
    /// `Some("minimal" | "low" | "medium" | "high")` adds a top-level
    /// `reasoning_effort` field to the request body (OpenAI o-series style,
    /// honoured by the DeepSeek V4 Flash backend at 192.168.0.192:8000).
    /// `None` omits the field entirely.
    pub reasoning_effort: Option<&'a str>,
    pub tools: Option<&'a [serde_json::Value]>,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

pub struct StreamOutcome {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
}

pub async fn stream_chat<F>(
    client: &reqwest::Client,
    opts: &ChatOpts<'_>,
    messages: &[Message],
    mut on_delta: F,
) -> Result<StreamOutcome>
where
    F: FnMut(&str),
{
    let url = format!("{}/v1/chat/completions", opts.base_url.trim_end_matches('/'));
    let mut body = json!({
        "model": opts.model,
        "messages": messages,
        "stream": true,
        "max_tokens": opts.max_tokens,
        "temperature": opts.temperature,
        "chat_template_kwargs": { "enable_thinking": opts.enable_thinking },
    });
    if let Some(level) = opts.reasoning_effort {
        body["reasoning_effort"] = serde_json::Value::String(level.to_string());
    }
    if let Some(tools) = opts.tools {
        if !tools.is_empty() {
            body["tools"] = serde_json::Value::Array(tools.to_vec());
        }
    }

    let resp = client.post(&url).json(&body).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("LLM HTTP {}: {}", status, text));
    }

    let mut stream = resp.bytes_stream();
    let mut full = String::new();
    let mut buf: Vec<u8> = Vec::new();
    // index -> (id, name, args)
    let mut tc_acc: BTreeMap<u64, (String, String, String)> = BTreeMap::new();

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
            if payload == "[DONE]" {
                return Ok(finish(full, tc_acc));
            }
            let v: serde_json::Value = match serde_json::from_str(payload) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let delta = &v["choices"][0]["delta"];
            if let Some(content) = delta["content"].as_str() {
                if !content.is_empty() {
                    on_delta(content);
                    full.push_str(content);
                }
            }
            if let Some(tcs) = delta["tool_calls"].as_array() {
                for tc in tcs {
                    let Some(idx) = tc["index"].as_u64() else { continue };
                    let entry = tc_acc.entry(idx).or_default();
                    if let Some(id) = tc["id"].as_str() { entry.0.push_str(id); }
                    if let Some(name) = tc["function"]["name"].as_str() { entry.1.push_str(name); }
                    if let Some(args) = tc["function"]["arguments"].as_str() { entry.2.push_str(args); }
                }
            }
        }
    }

    Ok(finish(full, tc_acc))
}

fn finish(text: String, acc: BTreeMap<u64, (String, String, String)>) -> StreamOutcome {
    let tool_calls = acc
        .into_iter()
        .map(|(_idx, (id, name, args))| ToolCall { id, name, arguments: args })
        .collect();
    StreamOutcome { text, tool_calls }
}
