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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self {
        Self { role: "system".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Self { role: "user".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn assistant(s: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: Some(s.into()), tool_calls: None, tool_call_id: None, name: None }
    }
    pub fn assistant_with_tool_calls(content: Option<String>, tool_calls: serde_json::Value) -> Self {
        Self { role: "assistant".into(), content, tool_calls: Some(tool_calls), tool_call_id: None, name: None }
    }
    pub fn tool_result(call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(call_id.into()),
            name: Some(name.into()),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Conversation {
    pub messages: Vec<Message>,
}

impl Conversation {
    #[allow(dead_code)] // kept as a public constructor; agent always uses with_system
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

    pub fn push_assistant_with_tool_calls(&mut self, content: Option<String>, tool_calls: serde_json::Value) {
        self.messages.push(Message::assistant_with_tool_calls(content, tool_calls));
    }

    pub fn push_tool_result(&mut self, call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) {
        self.messages.push(Message::tool_result(call_id, name, content));
    }
}
