use anyhow::{Result, anyhow};
use rmcp::{
    ClientHandler, RoleClient,
    model::{CallToolRequestParams, RawContent, Tool},
    transport::TokioChildProcess,
};
use std::process::Stdio;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

#[derive(Clone)]
struct ClientH;
impl ClientHandler for ClientH {}

pub struct McpClient {
    #[allow(dead_code)]
    name: String,
    peer: Arc<Mutex<rmcp::Peer<RoleClient>>>,
    tools: Vec<Tool>,
    _service: JoinHandle<()>,
}

impl McpClient {
    pub async fn spawn(name: String, command: Vec<String>) -> Result<Self> {
        if command.is_empty() {
            return Err(anyhow!("empty MCP command"));
        }
        let mut cmd = tokio::process::Command::new(&command[0]);
        cmd.args(&command[1..]);
        let (transport, _stderr) = TokioChildProcess::builder(cmd)
            .stderr(Stdio::null())
            .spawn()?;
        let running = rmcp::serve_client(ClientH, transport).await?;
        let peer = running.peer().clone();
        let tools = peer.list_all_tools().await?;
        let service = tokio::spawn(async move {
            let _ = running.waiting().await;
        });
        Ok(Self {
            name,
            peer: Arc::new(Mutex::new(peer)),
            tools,
            _service: service,
        })
    }

    pub fn tool_names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name.as_ref().to_string()).collect()
    }

    pub fn openai_tool_defs(&self) -> Vec<serde_json::Value> {
        self.tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name.as_ref(),
                        "description": t.description.as_ref().map(|s| s.as_ref()).unwrap_or(""),
                        "parameters": serde_json::Value::Object(t.input_schema.as_ref().clone()),
                    }
                })
            })
            .collect()
    }

    pub async fn call(&self, tool_name: &str, args: serde_json::Value) -> Result<String> {
        let args_map = match args {
            serde_json::Value::Object(m) => m,
            serde_json::Value::Null => serde_json::Map::new(),
            other => return Err(anyhow!("tool arguments must be a JSON object, got: {other}")),
        };
        let peer = self.peer.lock().await;
        let result = peer
            .call_tool(CallToolRequestParams {
                name: tool_name.to_string().into(),
                arguments: Some(args_map),
                meta: None,
                task: None,
            })
            .await?;
        let text = result
            .content
            .iter()
            .filter_map(|c| match &c.raw {
                RawContent::Text(t) => Some(t.text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        if result.is_error.unwrap_or(false) {
            return Err(anyhow!("MCP tool error: {text}"));
        }
        Ok(text)
    }
}

pub struct ToolRegistry {
    pub clients: Vec<McpClient>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { clients: Vec::new() }
    }

    pub fn add(&mut self, client: McpClient) {
        self.clients.push(client);
    }

    pub fn openai_tool_defs(&self) -> Vec<serde_json::Value> {
        self.clients
            .iter()
            .flat_map(|c| c.openai_tool_defs())
            .collect()
    }

    pub fn find_owner(&self, tool_name: &str) -> Option<&McpClient> {
        self.clients
            .iter()
            .find(|c| c.tool_names().iter().any(|n| n == tool_name))
    }
}
