use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self {
        Self { role: "system".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Self { role: "user".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None }
    }
    pub fn assistant(s: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Conversation {
    pub messages: Vec<Message>,
}

impl Conversation {
    pub fn new() -> Self { Self::default() }

    pub fn with_system(s: impl Into<String>) -> Self {
        Self { messages: vec![Message::system(s)] }
    }

    pub fn push_user(&mut self, s: impl Into<String>) {
        self.messages.push(Message::user(s));
    }

    pub fn push_assistant(&mut self, s: impl Into<String>) {
        self.messages.push(Message::assistant(s));
    }
}
