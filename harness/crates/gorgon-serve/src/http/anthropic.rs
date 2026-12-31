//! Phase 2: Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`)
//! adapter compatible with Claude Code.

use std::collections::HashMap;
use std::convert::Infallible;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

use crate::chat_template::{render_chatml, ChatRole, ChatTurn, ToolCallTurn, ToolSpec};
use crate::error::ServeError;
use crate::http::{
    apply_tool_policy, chunk_utf8_str, deserialize_null_default, AppState, ToolPolicy,
    TOOL_ARG_CHUNK_BYTES,
};
use crate::scheduler::{FinishReason, GenerationEvent, GenerationRequest, SamplingParams};
use crate::stream_fsm::{StreamFsmEvent, StreamTagFsm};
use crate::think_guard::ReasoningEffort;

#[derive(Debug, Deserialize)]
struct AnthropicThinking {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AnthropicRequest {
    #[serde(default = "default_model")]
    model: String,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    messages: Vec<AnthropicMessage>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    stop_sequences: Vec<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking: Option<AnthropicThinking>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    stream: bool,
}

fn default_model() -> String {
    "gorgon-0.1.0".to_string()
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Value,
}

fn anthropic_error(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg.into(),
            }
        })),
    )
        .into_response()
}

fn parse_tool_choice(val: Option<&Value>) -> Result<(ToolPolicy, bool), String> {
    match val {
        None | Some(Value::Null) => Ok((ToolPolicy::Auto, true)),
        Some(Value::Object(map)) => {
            let disable_parallel = map
                .get("disable_parallel_tool_use")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let allow_parallel = !disable_parallel;
            let kind = map
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            match kind.as_str() {
                "auto" => Ok((ToolPolicy::Auto, allow_parallel)),
                "none" => Ok((ToolPolicy::None, false)),
                "any" => Ok((ToolPolicy::Required, allow_parallel)),
                "tool" => {
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|n| !n.trim().is_empty())
                        .ok_or_else(|| {
                            "invalid tool_choice: type 'tool' requires non-empty 'name'".to_string()
                        })?;
                    Ok((
                        ToolPolicy::Allowed {
                            names: vec![name.to_string()],
                            required: true,
                        },
                        allow_parallel,
                    ))
                }
                other => Err(format!(
                    "invalid tool_choice.type '{other}': expected 'auto', 'any', 'none', or 'tool'"
                )),
            }
        }
        Some(_) => Err("invalid tool_choice: expected object".to_string()),
    }
}

fn extract_tool_result_content(block: &Value) -> String {
    let raw = match block.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|item| {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    t.to_string()
                } else {
                    item.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    let is_error = block.get("is_error").and_then(Value::as_bool) == Some(true);
    if is_error {
        if raw.is_empty() {
            "[error]".to_string()
        } else {
            format!("[error] {raw}")
        }
    } else {
        raw
    }
}

fn build_turns(
    req: &AnthropicRequest,
    tool_policy: &ToolPolicy,
    allow_parallel: bool,
) -> (Vec<ChatTurn>, Vec<ToolSpec>) {
    let mut turns = Vec::new();
    let mut tool_use_names: HashMap<String, String> = HashMap::new();

    if let Some(ref sys) = req.system {
        let sys_text = match sys {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !sys_text.trim().is_empty() {
            turns.push(ChatTurn::system(sys_text));
        }
    }

    for msg in &req.messages {
        match &msg.content {
            Value::String(s) => {
                let role = if msg.role == "assistant" {
                    ChatRole::Assistant
                } else {
                    ChatRole::User
                };
                turns.push(ChatTurn {
                    role,
                    content: s.clone(),
                    thought: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                });
            }
            Value::Array(blocks) => {
                let mut text_parts = Vec::new();
                let mut thought_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "thinking" => {
                            if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                                thought_parts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("tool")
                                .to_string();
                            let id = block.get("id").and_then(Value::as_str).map(str::to_string);
                            if let Some(ref tool_id) = id {
                                tool_use_names.insert(tool_id.clone(), name.clone());
                            }
                            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                            tool_calls.push(ToolCallTurn {
                                id,
                                name,
                                arguments: input,
                                thought_signature: None,
                            });
                        }
                        "tool_result" => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let content_str = extract_tool_result_content(block);
                            let resolved_name = id
                                .as_ref()
                                .and_then(|tool_id| tool_use_names.get(tool_id).cloned());
                            tool_results.push((id, resolved_name, content_str));
                        }
                        _ => {}
                    }
                }

                let had_tool_results = !tool_results.is_empty();
                for (id, tool_name, content) in tool_results {
                    turns.push(ChatTurn {
                        role: ChatRole::Tool,
                        content,
                        thought: None,
                        tool_calls: Vec::new(),
                        tool_call_id: id,
                        tool_name,
                    });
                }
                if !had_tool_results
                    || !text_parts.is_empty()
                    || !thought_parts.is_empty()
                    || !tool_calls.is_empty()
                {
                    let role = if msg.role == "assistant" {
                        ChatRole::Assistant
                    } else {
                        ChatRole::User
                    };
                    turns.push(ChatTurn {
                        role,
                        content: text_parts.join("\n"),
                        thought: if thought_parts.is_empty() {
                            None
                        } else {
                            Some(thought_parts.join("\n"))
                        },
                        tool_calls,
                        tool_call_id: None,
                        tool_name: None,
                    });
                }
            }
            _ => {}
        }
    }

    let raw_tools: Vec<ToolSpec> = req
        .tools
        .iter()
        .map(|t| ToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: t.input_schema.clone(),
        })
        .collect();
    let tools = apply_tool_policy(&mut turns, raw_tools, tool_policy, allow_parallel);

    (turns, tools)
}

/// `POST /v1/messages/count_tokens`
pub async fn count_tokens(State(state): State<AppState>, body: Bytes) -> Response {
    let req: AnthropicRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("malformed JSON payload: {e}"),
            );
        }
    };
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be non-empty",
        );
    }
    let (tool_policy, allow_parallel) = match parse_tool_choice(req.tool_choice.as_ref()) {
        Ok(p) => p,
        Err(msg) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (turns, tools) = build_turns(&req, &tool_policy, allow_parallel);
    let rendered = render_chatml(&turns, &tools, true);
    match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => Json(json!({ "input_tokens": ids.len() })).into_response(),
        Err(e) => anthropic_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            e.to_string(),
        ),
    }
}

/// `POST /v1/messages`
pub async fn messages(State(state): State<AppState>, body: Bytes) -> Response {
    let req: AnthropicRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("malformed JSON payload: {e}"),
            );
        }
    };
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be non-empty",
        );
    }
    let (tool_policy, allow_parallel) = match parse_tool_choice(req.tool_choice.as_ref()) {
        Ok(p) => p,
        Err(msg) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let max_tool_calls = tool_policy.max_tool_calls(allow_parallel);

    let (turns, tools) = build_turns(&req, &tool_policy, allow_parallel);
    let rendered = render_chatml(&turns, &tools, true);
    let prompt_tokens = match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => ids,
        Err(e) => {
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                e.to_string(),
            )
        }
    };
    let prompt_len = prompt_tokens.len();
    let reasoning_effort = match req.reasoning_effort.as_deref() {
        Some(raw) => match ReasoningEffort::parse(raw) {
            Some(e) => Some(e),
            None => {
                return anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!(
                        "invalid reasoning_effort '{raw}': expected one of none, low, medium, high, xhigh"
                    ),
                );
            }
        },
        None => None,
    };
    let thinking_budget = match req.thinking.as_ref() {
        Some(t) if t.kind.eq_ignore_ascii_case("disabled") => Some(0),
        Some(t)
            if t.kind.eq_ignore_ascii_case("enabled")
                || t.kind.eq_ignore_ascii_case("adaptive") =>
        {
            t.budget_tokens
        }
        Some(t) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "invalid thinking.type '{}': expected 'enabled', 'disabled', or 'adaptive'",
                    t.kind
                ),
            );
        }
        None => None,
    };

    let sampling = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(256),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        stop_sequences: req.stop_sequences.clone(),
        reasoning_effort,
        thinking_budget,
        ..Default::default()
    };

    let rx = match state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(ServeError::SchedulerClosed) => {
            return anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "inference scheduler is unavailable",
            );
        }
        Err(ServeError::BadRequest(msg)) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(e) => {
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                e.to_string(),
            );
        }
    };

    let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    let model_name = req.model;

    if !req.stream {
        return collect_non_streaming(rx, msg_id, model_name, &tool_policy, max_tool_calls).await;
    }

    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut rx = rx;
        let mut fsm = StreamTagFsm::new();
        let mut block_index = 0usize;
        #[derive(PartialEq, Eq)]
        enum OpenBlock {
            None,
            Thinking,
            Text,
        }
        let mut open_block = OpenBlock::None;
        let mut tool_call_count = 0usize;

        let start_ev = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model_name,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": { "input_tokens": prompt_len, "output_tokens": 0 }
            }
        });
        if sse_tx
            .send(Ok(Event::default()
                .event("message_start")
                .data(start_ev.to_string())))
            .await
            .is_err()
        {
            return;
        }

        let close_open = |open: &mut OpenBlock, idx: &mut usize| -> Option<Event> {
            if *open != OpenBlock::None {
                let ev = Event::default().event("content_block_stop").data(
                    json!({
                        "type": "content_block_stop",
                        "index": *idx,
                    })
                    .to_string(),
                );
                *idx += 1;
                *open = OpenBlock::None;
                Some(ev)
            } else {
                None
            }
        };

        let handle_fsm_ev = |fev: StreamFsmEvent,
                             open: &mut OpenBlock,
                             idx: &mut usize,
                             tool_count: &mut usize|
         -> Vec<Event> {
            let mut out = Vec::new();
            match fev {
                StreamFsmEvent::ThoughtDelta(d) if !d.is_empty() => {
                    if *open != OpenBlock::Thinking {
                        if let Some(ev) = close_open(open, idx) {
                            out.push(ev);
                        }
                        out.push(
                            Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": *idx,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                })
                                .to_string(),
                            ),
                        );
                        *open = OpenBlock::Thinking;
                    }
                    out.push(
                        Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": *idx,
                                "delta": { "type": "thinking_delta", "thinking": d }
                            })
                            .to_string(),
                        ),
                    );
                }
                StreamFsmEvent::TextDelta(d) if !d.is_empty() => {
                    if *open != OpenBlock::Text {
                        if let Some(ev) = close_open(open, idx) {
                            out.push(ev);
                        }
                        out.push(
                            Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": *idx,
                                    "content_block": { "type": "text", "text": "" }
                                })
                                .to_string(),
                            ),
                        );
                        *open = OpenBlock::Text;
                    }
                    out.push(
                        Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": *idx,
                                "delta": { "type": "text_delta", "text": d }
                            })
                            .to_string(),
                        ),
                    );
                }
                StreamFsmEvent::ToolCall(tc) => {
                    if !tool_policy.allows_tool(&tc.name)
                        || max_tool_calls.is_some_and(|cap| *tool_count >= cap)
                    {
                        return out;
                    }
                    *tool_count += 1;
                    if let Some(ev) = close_open(open, idx) {
                        out.push(ev);
                    }
                    let tool_id = format!("toolu_{}", uuid::Uuid::new_v4().simple());
                    out.push(
                        Event::default().event("content_block_start").data(
                            json!({
                                "type": "content_block_start",
                                "index": *idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tool_id,
                                    "name": tc.name,
                                    "input": {}
                                }
                            })
                            .to_string(),
                        ),
                    );
                    let args_str = tc.arguments.to_string();
                    for slice in chunk_utf8_str(&args_str, TOOL_ARG_CHUNK_BYTES) {
                        out.push(
                            Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": *idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": slice
                                    }
                                })
                                .to_string(),
                            ),
                        );
                    }
                    out.push(
                        Event::default().event("content_block_stop").data(
                            json!({
                                "type": "content_block_stop",
                                "index": *idx,
                            })
                            .to_string(),
                        ),
                    );
                    *idx += 1;
                }
                _ => {}
            }
            out
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text, .. } => {
                    for fev in fsm.push(&text) {
                        for sse_ev in handle_fsm_ev(
                            fev,
                            &mut open_block,
                            &mut block_index,
                            &mut tool_call_count,
                        ) {
                            if sse_tx.send(Ok(sse_ev)).await.is_err() {
                                return;
                            }
                        }
                    }
                }
                GenerationEvent::Finished {
                    finish_reason,
                    completion_tokens,
                    ..
                } => {
                    for fev in fsm.finish() {
                        for sse_ev in handle_fsm_ev(
                            fev,
                            &mut open_block,
                            &mut block_index,
                            &mut tool_call_count,
                        ) {
                            if sse_tx.send(Ok(sse_ev)).await.is_err() {
                                return;
                            }
                        }
                    }
                    if let Some(ev) = close_open(&mut open_block, &mut block_index) {
                        if sse_tx.send(Ok(ev)).await.is_err() {
                            return;
                        }
                    }
                    let stop_reason = if tool_call_count > 0 {
                        "tool_use"
                    } else {
                        match finish_reason {
                            FinishReason::Stop => "end_turn",
                            FinishReason::Length => "max_tokens",
                        }
                    };
                    let _ = sse_tx
                        .send(Ok(Event::default().event("message_delta").data(
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                                "usage": { "output_tokens": completion_tokens }
                            })
                            .to_string(),
                        )))
                        .await;
                    let _ = sse_tx
                        .send(Ok(Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string())))
                        .await;
                }
                GenerationEvent::Telemetry(_) => {}
                GenerationEvent::Error(e) => {
                    let _ = sse_tx
                        .send(Ok(Event::default().event("error").data(
                            json!({ "type": "error", "error": { "type": "api_error", "message": e } })
                                .to_string(),
                        )))
                        .await;
                }
            }
        }
    });

    Sse::new(ReceiverStream::new(sse_rx)).into_response()
}

async fn collect_non_streaming(
    mut rx: tokio::sync::mpsc::Receiver<GenerationEvent>,
    msg_id: String,
    model_name: String,
    tool_policy: &ToolPolicy,
    max_tool_calls: Option<usize>,
) -> Response {
    let mut fsm = StreamTagFsm::new();
    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut fr = FinishReason::Stop;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text: piece, .. } => {
                for fev in fsm.push(&piece) {
                    match fev {
                        StreamFsmEvent::ThoughtDelta(d) => thinking.push_str(&d),
                        StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                        StreamFsmEvent::ToolCall(tc) => {
                            if tool_policy.allows_tool(&tc.name)
                                && max_tool_calls.is_none_or(|cap| tool_calls.len() < cap)
                            {
                                tool_calls.push(tc);
                            }
                        }
                    }
                }
            }
            GenerationEvent::Finished {
                finish_reason,
                prompt_tokens: pt,
                completion_tokens: ct,
            } => {
                fr = finish_reason;
                prompt_tokens = pt;
                completion_tokens = ct;
            }
            GenerationEvent::Telemetry(_) => {}
            GenerationEvent::Error(e) => {
                return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e);
            }
        }
    }
    for fev in fsm.finish() {
        match fev {
            StreamFsmEvent::ThoughtDelta(d) => thinking.push_str(&d),
            StreamFsmEvent::TextDelta(d) => text.push_str(&d),
            StreamFsmEvent::ToolCall(tc) => {
                if tool_policy.allows_tool(&tc.name)
                    && max_tool_calls.is_none_or(|cap| tool_calls.len() < cap)
                {
                    tool_calls.push(tc);
                }
            }
        }
    }

    let mut content = Vec::new();
    if !thinking.is_empty() {
        content.push(json!({ "type": "thinking", "thinking": thinking }));
    }
    if !text.is_empty() || tool_calls.is_empty() {
        content.push(json!({ "type": "text", "text": text }));
    }
    let saw_tool = !tool_calls.is_empty();
    for tc in tool_calls {
        content.push(json!({
            "type": "tool_use",
            "id": format!("toolu_{}", uuid::Uuid::new_v4().simple()),
            "name": tc.name,
            "input": tc.arguments,
        }));
    }

    let stop_reason = if saw_tool {
        "tool_use"
    } else {
        match fr {
            FinishReason::Stop => "end_turn",
            FinishReason::Length => "max_tokens",
        }
    };

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model_name,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_tool_result_and_text_preserves_both_turns() {
        let req: AnthropicRequest = serde_json::from_value(json!({
            "model": "gorgon-0.1.0",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_123",
                        "content": "42"
                    },
                    {
                        "type": "text",
                        "text": "Now summarize the tool output."
                    }
                ]
            }]
        }))
        .unwrap();

        let (turns, _) = build_turns(&req, &ToolPolicy::Auto, true);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, ChatRole::Tool);
        assert_eq!(turns[0].tool_call_id.as_deref(), Some("toolu_123"));
        assert_eq!(turns[0].content, "42");
        assert_eq!(turns[1].role, ChatRole::User);
        assert_eq!(turns[1].content, "Now summarize the tool output.");
    }

    #[test]
    fn array_tool_result_resolves_name_and_preserves_is_error() {
        let req: AnthropicRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "tools": null,
            "stop_sequences": null,
            "thinking": { "type": "adaptive" },
            "tool_choice": { "type": "auto", "disable_parallel_tool_use": true },
            "messages": [
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_read_1",
                        "name": "read_file",
                        "input": { "path": "src/main.rs" }
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_read_1",
                        "is_error": true,
                        "content": [
                            { "type": "text", "text": "Permission denied" },
                            { "type": "text", "text": "Check file mode" }
                        ]
                    }]
                }
            ]
        }))
        .unwrap();

        let (policy, allow_parallel) = parse_tool_choice(req.tool_choice.as_ref()).unwrap();
        assert_eq!(policy, ToolPolicy::Auto);
        assert!(!allow_parallel);
        let (turns, _) = build_turns(&req, &policy, allow_parallel);
        assert_eq!(turns[1].role, ChatRole::Tool);
        assert_eq!(turns[1].tool_name.as_deref(), Some("read_file"));
        assert_eq!(
            turns[1].content,
            "[error] Permission denied\nCheck file mode"
        );
    }
}
