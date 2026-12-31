//! Phase 3: OpenAI Chat Completions API (`POST /v1/chat/completions`, `GET /v1/models`).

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
    apply_tool_policy, chunk_utf8_str, deserialize_null_default, unix_timestamp_secs, AppState,
    ToolPolicy, TOOL_ARG_CHUNK_BYTES,
};
use crate::scheduler::{FinishReason, GenerationEvent, GenerationRequest, SamplingParams};
use crate::stream_fsm::{StreamFsmEvent, StreamTagFsm};
use crate::think_guard::ReasoningEffort;

#[derive(Debug, Deserialize, Default)]
struct OpenAiStreamOptions {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct OpenAiRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    messages: Vec<OpenAiMessage>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    tools: Vec<OpenAiTool>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    tool_calls: Vec<OpenAiToolCall>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiFunctionRef,
}

#[derive(Debug, Deserialize)]
struct OpenAiFunctionRef {
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiTool {
    function: OpenAiToolFunc,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunc {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Value,
}

fn openai_error(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    let err_type = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": err_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

/// `GET /v1/models`
pub async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let model_id = state.scheduler.model_id();
    Json(json!({
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": unix_timestamp_secs(),
            "owned_by": "gorgon",
        }]
    }))
}

fn parse_tool_choice(val: Option<&Value>) -> Result<ToolPolicy, String> {
    match val {
        None | Some(Value::Null) => Ok(ToolPolicy::Auto),
        Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolPolicy::Auto),
            "none" => Ok(ToolPolicy::None),
            "required" => Ok(ToolPolicy::Required),
            other => Err(format!(
                "invalid tool_choice '{other}': expected 'none', 'auto', 'required', or function object"
            )),
        },
        Some(Value::Object(map)) => {
            let is_function_type = map.get("type").and_then(Value::as_str) == Some("function");
            if let Some(name) = is_function_type
                .then(|| {
                    map.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .filter(|n| !n.trim().is_empty())
                })
                .flatten()
            {
                Ok(ToolPolicy::Allowed {
                    names: vec![name.to_string()],
                    required: true,
                })
            } else {
                Err(
                    "invalid tool_choice object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}"
                        .to_string(),
                )
            }
        }
        Some(_) => Err("invalid tool_choice: expected string or object".to_string()),
    }
}

fn parse_function_arguments(raw: Option<&Value>) -> Value {
    match raw {
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(s).unwrap_or_else(|_| json!({}))
            }
        }
        Some(Value::Object(obj)) => Value::Object(obj.clone()),
        Some(Value::Null) | None => json!({}),
        Some(other) => other.clone(),
    }
}

fn build_turns(req: &OpenAiRequest, tool_policy: &ToolPolicy) -> (Vec<ChatTurn>, Vec<ToolSpec>) {
    let mut turns = Vec::new();
    let mut tool_call_names: HashMap<String, String> = HashMap::new();

    for msg in &req.messages {
        let content_str = match &msg.content {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let role = match msg.role.as_str() {
            "system" | "developer" => ChatRole::System,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            _ => ChatRole::User,
        };
        let tool_calls: Vec<ToolCallTurn> = msg
            .tool_calls
            .iter()
            .map(|tc| {
                if let Some(ref id) = tc.id {
                    tool_call_names.insert(id.clone(), tc.function.name.clone());
                }
                ToolCallTurn {
                    id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments: parse_function_arguments(tc.function.arguments.as_ref()),
                    thought_signature: None,
                }
            })
            .collect();
        let tool_name = msg.name.clone().or_else(|| {
            if role == ChatRole::Tool {
                msg.tool_call_id
                    .as_ref()
                    .and_then(|id| tool_call_names.get(id).cloned())
            } else {
                None
            }
        });
        turns.push(ChatTurn {
            role,
            content: content_str,
            thought: None,
            tool_calls,
            tool_call_id: msg.tool_call_id.clone(),
            tool_name,
        });
    }

    let raw_tools: Vec<ToolSpec> = req
        .tools
        .iter()
        .map(|t| ToolSpec {
            name: t.function.name.clone(),
            description: t.function.description.clone(),
            parameters: t.function.parameters.clone(),
        })
        .collect();
    let allow_parallel = req.parallel_tool_calls.unwrap_or(true);
    let tools = apply_tool_policy(&mut turns, raw_tools, tool_policy, allow_parallel);
    (turns, tools)
}

/// `POST /v1/chat/completions`
pub async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    let req: OpenAiRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                format!("malformed JSON payload: {e}"),
            );
        }
    };
    if req.messages.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "empty_messages",
            "messages must be non-empty",
        );
    }

    let tool_policy = match parse_tool_choice(req.tool_choice.as_ref()) {
        Ok(p) => p,
        Err(msg) => return openai_error(StatusCode::BAD_REQUEST, "invalid_tool_choice", msg),
    };
    let allow_parallel = req.parallel_tool_calls.unwrap_or(true);
    let max_tool_calls = tool_policy.max_tool_calls(allow_parallel);

    let (turns, tools) = build_turns(&req, &tool_policy);
    let rendered = render_chatml(&turns, &tools, true);
    let prompt_tokens = match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => ids,
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "tokenizer_error",
                e.to_string(),
            )
        }
    };

    let mut stop_sequences = Vec::new();
    if let Some(ref stop) = req.stop {
        match stop {
            Value::String(s) => stop_sequences.push(s.clone()),
            Value::Array(arr) => {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        stop_sequences.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    let mut json_mode = false;
    let mut json_schema = None;
    if let Some(ref rf) = req.response_format {
        if let Some(t) = rf.get("type").and_then(Value::as_str) {
            if t == "json_object" || t == "json_schema" {
                json_mode = true;
                json_schema = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .cloned();
            }
        }
    }

    let reasoning_effort = match req.reasoning_effort.as_deref() {
        Some(raw) => match ReasoningEffort::parse(raw) {
            Some(e) => Some(e),
            None => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_reasoning_effort",
                    format!(
                        "invalid reasoning_effort '{raw}': expected one of none, low, medium, high, xhigh"
                    ),
                );
            }
        },
        None => None,
    };

    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(256);

    let sampling = SamplingParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        stop_sequences,
        json_mode,
        json_schema,
        reasoning_effort,
        thinking_budget: req.thinking_budget,
        ..Default::default()
    };

    let rx = match state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(ServeError::SchedulerClosed) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "inference scheduler is unavailable",
            );
        }
        Err(ServeError::BadRequest(msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request", msg);
        }
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                e.to_string(),
            );
        }
    };

    let comp_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_timestamp_secs();
    let model_name = req
        .model
        .unwrap_or_else(|| state.scheduler.model_id().to_string());
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|opts| opts.include_usage);

    if !req.stream {
        return collect_non_streaming(
            rx,
            comp_id,
            created,
            model_name,
            &tool_policy,
            max_tool_calls,
        )
        .await;
    }

    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut rx = rx;
        let mut fsm = StreamTagFsm::new();
        let mut tool_idx = 0usize;

        let role_chunk = json!({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": Value::Null,
            }]
        });
        if sse_tx
            .send(Ok(Event::default().data(role_chunk.to_string())))
            .await
            .is_err()
        {
            return;
        }

        let make_chunks = |fev: StreamFsmEvent, tidx: &mut usize| -> Vec<Value> {
            let wrap = |delta: Value| {
                json!({
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": Value::Null,
                    }]
                })
            };
            match fev {
                StreamFsmEvent::ThoughtDelta(d) if !d.is_empty() => {
                    vec![wrap(json!({ "reasoning_content": d }))]
                }
                StreamFsmEvent::TextDelta(d) if !d.is_empty() => {
                    vec![wrap(json!({ "content": d }))]
                }
                StreamFsmEvent::ToolCall(tc) => {
                    if !tool_policy.allows_tool(&tc.name)
                        || max_tool_calls.is_some_and(|cap| *tidx >= cap)
                    {
                        return Vec::new();
                    }
                    let idx = *tidx;
                    *tidx += 1;
                    let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
                    let args_str = tc.arguments.to_string();
                    let mut out = Vec::new();
                    // Opening frame with stable id, index, type, name, and empty arguments.
                    out.push(wrap(json!({
                        "tool_calls": [{
                            "index": idx,
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": "",
                            }
                        }]
                    })));
                    // One or more argument delta frames carrying matching index.
                    for slice in chunk_utf8_str(&args_str, TOOL_ARG_CHUNK_BYTES) {
                        out.push(wrap(json!({
                            "tool_calls": [{
                                "index": idx,
                                "function": {
                                    "arguments": slice,
                                }
                            }]
                        })));
                    }
                    out
                }
                _ => Vec::new(),
            }
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text, .. } => {
                    for fev in fsm.push(&text) {
                        for chunk in make_chunks(fev, &mut tool_idx) {
                            if sse_tx
                                .send(Ok(Event::default().data(chunk.to_string())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                }
                GenerationEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    for fev in fsm.finish() {
                        for chunk in make_chunks(fev, &mut tool_idx) {
                            if sse_tx
                                .send(Ok(Event::default().data(chunk.to_string())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    let fr = if tool_idx > 0 {
                        "tool_calls"
                    } else {
                        match finish_reason {
                            FinishReason::Stop => "stop",
                            FinishReason::Length => "length",
                        }
                    };
                    let usage_obj = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    });
                    if include_usage {
                        let end_chunk = json!({
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": fr,
                            }],
                            "usage": Value::Null,
                        });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(end_chunk.to_string())))
                            .await;
                        let usage_chunk = json!({
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_obj,
                        });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(usage_chunk.to_string())))
                            .await;
                    } else {
                        let end_chunk = json!({
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": fr,
                            }],
                            "usage": usage_obj,
                        });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(end_chunk.to_string())))
                            .await;
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                GenerationEvent::Telemetry(_) => {}
                GenerationEvent::Error(msg) => {
                    let err_chunk = json!({ "error": { "message": msg } });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err_chunk.to_string())))
                        .await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
            }
        }
    });

    Sse::new(ReceiverStream::new(sse_rx)).into_response()
}

async fn collect_non_streaming(
    mut rx: tokio::sync::mpsc::Receiver<GenerationEvent>,
    comp_id: String,
    created: u64,
    model_name: String,
    tool_policy: &ToolPolicy,
    max_tool_calls: Option<usize>,
) -> Response {
    let mut fsm = StreamTagFsm::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut fr = FinishReason::Stop;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => {
                for fev in fsm.push(&text) {
                    match fev {
                        StreamFsmEvent::ThoughtDelta(d) => reasoning.push_str(&d),
                        StreamFsmEvent::TextDelta(d) => content.push_str(&d),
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
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
            }
        }
    }
    for fev in fsm.finish() {
        match fev {
            StreamFsmEvent::ThoughtDelta(d) => reasoning.push_str(&d),
            StreamFsmEvent::TextDelta(d) => content.push_str(&d),
            StreamFsmEvent::ToolCall(tc) => {
                if tool_policy.allows_tool(&tc.name)
                    && max_tool_calls.is_none_or(|cap| tool_calls.len() < cap)
                {
                    tool_calls.push(tc);
                }
            }
        }
    }

    let mut msg = json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) },
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    let saw_tools = !tool_calls.is_empty();
    if saw_tools {
        let tc_json: Vec<Value> = tool_calls
            .into_iter()
            .map(|tc| {
                json!({
                    "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments.to_string(),
                    }
                })
            })
            .collect();
        msg["tool_calls"] = Value::Array(tc_json);
    }

    let finish_reason = if saw_tools {
        "tool_calls"
    } else {
        match fr {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    };

    Json(json!({
        "id": comp_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn openai_error_sets_server_error_type_for_5xx() {
        let resp = openai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", "boom");
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["error"]["type"], "server_error");

        let bad = openai_error(StatusCode::BAD_REQUEST, "invalid_json", "bad");
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        let bad_bytes = to_bytes(bad.into_body(), 4096).await.unwrap();
        let bad_val: Value = serde_json::from_slice(&bad_bytes).unwrap();
        assert_eq!(bad_val["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn openai_resolves_tool_call_id_and_tolerates_null_fields() {
        let req: OpenAiRequest = serde_json::from_value(json!({
            "model": "gorgon-0.1.0",
            "max_completion_tokens": 512,
            "max_tokens": 64,
            "tools": null,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stop": null,
            "stream_options": { "include_usage": true },
            "messages": [
                { "role": "developer", "content": "Be concise." },
                { "role": "user", "content": "Read Cargo.toml" },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": { "path": "Cargo.toml" }
                            }
                        }
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_abc",
                    "content": "[package]"
                }
            ]
        }))
        .unwrap();

        assert_eq!(req.max_completion_tokens, Some(512));
        let policy = parse_tool_choice(req.tool_choice.as_ref()).unwrap();
        let (turns, tools) = build_turns(&req, &policy);
        assert!(tools.is_empty());
        assert_eq!(turns[0].role, ChatRole::System);
        assert_eq!(turns[2].tool_calls[0].arguments["path"], "Cargo.toml");
        assert_eq!(turns[3].role, ChatRole::Tool);
        assert_eq!(turns[3].tool_name.as_deref(), Some("read_file"));
    }

    #[test]
    fn openai_tool_choice_none_and_named_function_filter_tools() {
        let req: OpenAiRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [
                { "type": "function", "function": { "name": "read_file", "parameters": {} } },
                { "type": "function", "function": { "name": "edit_file", "parameters": {} } }
            ],
            "tool_choice": "none"
        }))
        .unwrap();
        let policy = parse_tool_choice(req.tool_choice.as_ref()).unwrap();
        let (_, tools) = build_turns(&req, &policy);
        assert!(tools.is_empty());

        let named_policy = parse_tool_choice(Some(&json!({
            "type": "function",
            "function": { "name": "edit_file" }
        })))
        .unwrap();
        let (turns, filtered) = build_turns(&req, &named_policy);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "edit_file");
        assert!(turns[0].content.contains("edit_file"));

        // Object form requires explicit `"type": "function"`.
        assert!(parse_tool_choice(Some(&json!({
            "function": { "name": "edit_file" }
        })))
        .is_err());
        assert!(parse_tool_choice(Some(&json!({
            "type": "tool",
            "function": { "name": "edit_file" }
        })))
        .is_err());
    }
}
