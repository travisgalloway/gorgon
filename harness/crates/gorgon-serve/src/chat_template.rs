//! Shared canonical request model and ChatML + `<think>` + `<tool_call>` + `<tool_response>`
//! formatter matching `src/data/chat_template.py`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::scheduler::SamplingParams;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
pub const TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallTurn {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
    /// Optional opaque Google GenAI `thoughtSignature` preserved across turns.
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: ChatRole,
    pub content: String,
    #[serde(default)]
    pub thought: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallTurn>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
}

impl ChatTurn {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            thought: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            thought: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            thought: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }
}

/// Tool declaration normalized across Google GenAI, Anthropic, and OpenAI protocols.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Value,
}

/// Shared internal request representation consumed by all protocol adapters.
#[derive(Debug, Clone)]
pub struct CanonicalRequest {
    pub requested_model: String,
    pub turns: Vec<ChatTurn>,
    pub tools: Vec<ToolSpec>,
    pub sampling: SamplingParams,
    pub stream: bool,
    /// Optional opaque `thoughtSignature` to echo on Google GenAI responses.
    pub echo_thought_signature: Option<String>,
}

fn render_tools_block(tools: &[ToolSpec]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let serialized = serde_json::to_string(tools).unwrap_or_else(|_| "[]".to_string());
    format!(
        "You may call one or more functions using <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>.\nAvailable tools: {serialized}"
    )
}

/// Render a conversation and optional tool declarations into ChatML matching
/// `src/data/chat_template.py::render`.
pub fn render_chatml(
    turns: &[ChatTurn],
    tools: &[ToolSpec],
    add_generation_prompt: bool,
) -> String {
    let mut rendered: Vec<String> = Vec::with_capacity(turns.len() + 1);
    let tools_block = render_tools_block(tools);
    let has_system = turns.iter().any(|t| t.role == ChatRole::System);

    if !has_system && !tools_block.is_empty() {
        rendered.push(format!("{IM_START}system\n{tools_block}{IM_END}"));
    }

    let mut tools_injected = has_system && tools_block.is_empty();
    for turn in turns {
        match turn.role {
            ChatRole::System => {
                let mut body = turn.content.trim().to_string();
                if !tools_injected && !tools_block.is_empty() {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(&tools_block);
                    tools_injected = true;
                }
                rendered.push(format!("{IM_START}system\n{body}{IM_END}"));
            }
            ChatRole::User => {
                rendered.push(format!("{IM_START}user\n{}{IM_END}", turn.content.trim()));
            }
            ChatRole::Assistant => {
                let mut body = String::new();
                if let Some(ref th) = turn.thought {
                    if !th.trim().is_empty() {
                        body.push_str(THINK_START);
                        body.push_str(th.trim());
                        body.push_str(THINK_END);
                        body.push('\n');
                    }
                }
                if !turn.content.trim().is_empty() {
                    body.push_str(turn.content.trim());
                }
                for tc in &turn.tool_calls {
                    if !body.is_empty() && !body.ends_with('\n') {
                        body.push('\n');
                    }
                    let payload = serde_json::json!({
                        "name": tc.name,
                        "arguments": tc.arguments,
                    });
                    body.push_str(TOOL_CALL_START);
                    body.push_str(&payload.to_string());
                    body.push_str(TOOL_CALL_END);
                }
                rendered.push(format!("{IM_START}assistant\n{body}{IM_END}"));
            }
            ChatRole::Tool => {
                let name = turn.tool_name.as_deref().unwrap_or("tool");
                let payload = serde_json::json!({
                    "name": name,
                    "content": turn.content.trim(),
                });
                rendered.push(format!(
                    "{IM_START}user\n{TOOL_RESPONSE_START}\n{payload}\n{TOOL_RESPONSE_END}{IM_END}"
                ));
            }
        }
    }

    let mut out = rendered.join("\n");
    if add_generation_prompt {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(IM_START);
        out.push_str("assistant\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_matches_python_render_contract() {
        let turns = vec![
            ChatTurn::system("You are helpful."),
            ChatTurn::user("Write hello world."),
            ChatTurn::assistant("print('hello')"),
            ChatTurn::user("Add a comment."),
        ];
        let rendered = render_chatml(&turns, &[], true);
        let expected = concat!(
            "<|im_start|>system\nYou are helpful.<|im_end|>\n",
            "<|im_start|>user\nWrite hello world.<|im_end|>\n",
            "<|im_start|>assistant\nprint('hello')<|im_end|>\n",
            "<|im_start|>user\nAdd a comment.<|im_end|>\n",
            "<|im_start|>assistant\n"
        );
        assert_eq!(rendered, expected);
    }

    #[test]
    fn chatml_injects_tools_and_tool_response() {
        let tools = vec![ToolSpec {
            name: "read_file".to_string(),
            description: Some("Read a file".to_string()),
            parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }];
        let turns = vec![
            ChatTurn::user("Read main.rs"),
            ChatTurn {
                role: ChatRole::Tool,
                content: "fn main() {}".to_string(),
                thought: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".to_string()),
                tool_name: Some("read_file".to_string()),
            },
        ];
        let rendered = render_chatml(&turns, &tools, true);
        assert!(rendered.contains("Available tools:"));
        assert!(rendered.contains("read_file"));
        assert!(rendered.contains("<tool_response>"));
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }
}
