//! Multi-protocol `axum` HTTP/SSE router for `gorgon-serve`.
//!
//! - Phase 1 (Primary): Google GenAI native protocol (`/v1beta/models/...`)
//! - Phase 2: Anthropic Messages API (`/v1/messages`)
//! - Phase 3: OpenAI Chat Completions API (`/v1/chat/completions`, `/v1/models`, `/healthz`)

pub mod anthropic;
pub mod genai;
pub mod openai;
pub mod rlvr;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

use crate::chat_template::{ChatRole, ChatTurn, ToolSpec};
use crate::http::rlvr::RlvrState;
use crate::scheduler::SchedulerHandle;

/// Default UTF-8 slice size for streaming tool-call argument deltas.
pub(crate) const TOOL_ARG_CHUNK_BYTES: usize = 128;

/// Deserialize an optional field where explicit JSON `null` falls back to `T::default()`.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Current Unix timestamp in whole seconds.
pub(crate) fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Split a UTF-8 string into non-empty slices of at most `max_bytes` bytes on char boundaries.
pub(crate) fn chunk_utf8_str(s: &str, max_bytes: usize) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let cap = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < s.len() {
        let mut end = (start + cap).min(s.len());
        while end > start && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            // Single multi-byte char wider than `cap`: advance by one full char.
            let ch = s[start..].chars().next().expect("non-empty slice");
            end = start + ch.len_utf8();
        }
        chunks.push(&s[start..end]);
        start = end;
    }
    chunks
}

/// Normalized tool-selection policy across OpenAI, Anthropic, and Google GenAI adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolPolicy {
    Auto,
    None,
    Required,
    Allowed { names: Vec<String>, required: bool },
}

impl ToolPolicy {
    /// Maximum number of tool calls permitted in a single model response, if constrained by policy.
    pub(crate) fn max_tool_calls(&self, allow_parallel: bool) -> Option<usize> {
        if matches!(self, Self::None) {
            Some(0)
        } else if !allow_parallel {
            Some(1)
        } else {
            None
        }
    }

    /// Whether the policy permits emitting a tool call with the given function/tool `name`.
    pub(crate) fn allows_tool(&self, name: &str) -> bool {
        match self {
            Self::None => false,
            Self::Allowed { names, .. } => names.iter().any(|n| n == name),
            Self::Auto | Self::Required => true,
        }
    }
}

/// Apply normalized tool-choice and parallel-tool-call policy to ChatML turns and tool specs.
pub(crate) fn apply_tool_policy(
    turns: &mut Vec<ChatTurn>,
    tools: Vec<ToolSpec>,
    policy: &ToolPolicy,
    allow_parallel: bool,
) -> Vec<ToolSpec> {
    let mut instructions: Vec<String> = Vec::new();
    let filtered_tools = match policy {
        ToolPolicy::None => return Vec::new(),
        ToolPolicy::Auto => tools,
        ToolPolicy::Required => {
            if !tools.is_empty() {
                instructions
                    .push("You must respond by calling one of the available tools.".to_string());
            }
            tools
        }
        ToolPolicy::Allowed { names, required } => {
            let subset: Vec<ToolSpec> = tools
                .into_iter()
                .filter(|t| names.iter().any(|allowed| allowed == &t.name))
                .collect();
            if *required && !subset.is_empty() {
                if subset.len() == 1 {
                    instructions.push(format!("You must call the `{}` tool.", subset[0].name));
                } else {
                    let list = subset
                        .iter()
                        .map(|t| t.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    instructions.push(format!("You must call one of these tools: {list}."));
                }
            }
            subset
        }
    };

    if !allow_parallel && !filtered_tools.is_empty() {
        instructions.push("Call at most one tool in this turn.".to_string());
    }

    if !instructions.is_empty() {
        let joined = instructions.join("\n");
        if let Some(sys) = turns.iter_mut().find(|t| t.role == ChatRole::System) {
            if !sys.content.trim().is_empty() {
                sys.content.push('\n');
            }
            sys.content.push_str(&joined);
        } else {
            turns.insert(0, ChatTurn::system(joined));
        }
    }

    filtered_tools
}

#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
}

/// Build the complete multi-protocol `axum` router.
pub fn build_router(scheduler: SchedulerHandle) -> Router {
    build_router_with_rlvr(scheduler, None)
}

/// Build the multi-protocol `axum` router with optional RLVR rollout & admin endpoints (#608).
pub fn build_router_with_rlvr(scheduler: SchedulerHandle, rlvr: Option<Arc<RlvrState>>) -> Router {
    let state = AppState { scheduler };
    let base = Router::new()
        .route("/healthz", get(healthz))
        // Phase 1: Google GenAI v1beta
        .route("/v1beta/models", get(genai::list_models))
        .route("/v1beta/models/{model_action}", post(genai::model_action))
        // Phase 2: Anthropic Messages
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        // Phase 3: OpenAI Chat Completions
        .route("/v1/models", get(openai::list_models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .with_state(state);

    if let Some(rlvr_state) = rlvr {
        let rlvr_routes = Router::new()
            .route("/v1/rlvr/rollout_group", post(rlvr::rollout_group))
            .route("/v1/admin/reload_weights", post(rlvr::reload_weights))
            .route("/v1/admin/sleep", post(rlvr::sleep_engine))
            .route("/v1/admin/wake", post(rlvr::wake_engine))
            .with_state(rlvr_state);
        base.merge(rlvr_routes)
    } else {
        base
    }
}

async fn healthz(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.scheduler.model_id(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_utf8_str_preserves_multibyte_boundaries_across_128_byte_frames() {
        assert!(chunk_utf8_str("", 128).is_empty());

        // Place 3-byte CJK and 4-byte emoji right across byte 128.
        let prefix = "a".repeat(126);
        let payload = format!("{prefix}日本語🚀🦀tail");
        let chunks = chunk_utf8_str(&payload, TOOL_ARG_CHUNK_BYTES);
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            assert!(!chunk.is_empty());
            assert!(chunk.len() <= TOOL_ARG_CHUNK_BYTES);
        }
        assert_eq!(chunks.concat(), payload);

        // Single 4-byte char wider than max_bytes=1 still advances cleanly without panicking.
        let emoji_chunks = chunk_utf8_str("🚀🦀", 1);
        assert_eq!(emoji_chunks, vec!["🚀", "🦀"]);
    }

    #[test]
    fn tool_policy_max_tool_calls_enforces_none_and_non_parallel() {
        assert_eq!(ToolPolicy::None.max_tool_calls(true), Some(0));
        assert_eq!(ToolPolicy::None.max_tool_calls(false), Some(0));
        assert_eq!(ToolPolicy::Auto.max_tool_calls(false), Some(1));
        assert_eq!(ToolPolicy::Required.max_tool_calls(false), Some(1));
        assert_eq!(ToolPolicy::Auto.max_tool_calls(true), None);
    }

    #[test]
    fn tool_policy_allows_tool_enforces_allowed_and_none() {
        assert!(!ToolPolicy::None.allows_tool("read_file"));
        assert!(ToolPolicy::Auto.allows_tool("read_file"));
        assert!(ToolPolicy::Required.allows_tool("read_file"));
        let allowed = ToolPolicy::Allowed {
            names: vec!["edit_file".to_string()],
            required: true,
        };
        assert!(allowed.allows_tool("edit_file"));
        assert!(!allowed.allows_tool("read_file"));
    }
}
