//! Phase 3: OpenAI Chat Completions API (`POST /v1/chat/completions`, `GET /v1/models`).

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
use crate::http::AppState;
use crate::scheduler::{FinishReason, GenerationEvent, GenerationRequest, SamplingParams};
use crate::stream_fsm::{StreamFsmEvent, StreamTagFsm};
use crate::think_guard::ReasoningEffort;

#[derive(Debug, Deserialize)]
struct OpenAiRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<OpenAiTool>,
    #[serde(default)]
    max_tokens: Option<usize>,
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
    #[serde(default)]
    stream: bool,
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
    #[serde(default)]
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
    arguments: String,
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
            "created": 0,
            "owned_by": "gorgon",
        }]
    }))
}

fn build_turns(req: &OpenAiRequest) -> (Vec<ChatTurn>, Vec<ToolSpec>) {
    let mut turns = Vec::new();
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
        let tool_calls = msg
            .tool_calls
            .iter()
            .map(|tc| ToolCallTurn {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| json!({})),
                thought_signature: None,
            })
            .collect();
        turns.push(ChatTurn {
            role,
            content: content_str,
            thought: None,
            tool_calls,
            tool_call_id: msg.tool_call_id.clone(),
            tool_name: msg.name.clone(),
        });
    }

    let tools = req
        .tools
        .iter()
        .map(|t| ToolSpec {
            name: t.function.name.clone(),
            description: t.function.description.clone(),
            parameters: t.function.parameters.clone(),
        })
        .collect();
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

    let (turns, tools) = build_turns(&req);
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

    let sampling = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(256),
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
    let model_name = req
        .model
        .unwrap_or_else(|| state.scheduler.model_id().to_string());

    if !req.stream {
        return collect_non_streaming(rx, comp_id, model_name).await;
    }

    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut rx = rx;
        let mut fsm = StreamTagFsm::new();
        let mut tool_idx = 0usize;

        let role_chunk = json!({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": 0,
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

        let make_chunk = |fev: StreamFsmEvent, tidx: &mut usize| -> Option<Value> {
            let delta = match fev {
                StreamFsmEvent::ThoughtDelta(d) if !d.is_empty() => {
                    json!({ "reasoning_content": d })
                }
                StreamFsmEvent::TextDelta(d) if !d.is_empty() => {
                    json!({ "content": d })
                }
                StreamFsmEvent::ToolCall(tc) => {
                    let idx = *tidx;
                    *tidx += 1;
                    json!({
                        "tool_calls": [{
                            "index": idx,
                            "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments.to_string(),
                            }
                        }]
                    })
                }
                _ => return None,
            };
            Some(json!({
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": Value::Null,
                }]
            }))
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text, .. } => {
                    for fev in fsm.push(&text) {
                        if let Some(chunk) = make_chunk(fev, &mut tool_idx) {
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
                        if let Some(chunk) = make_chunk(fev, &mut tool_idx) {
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
                    let end_chunk = json!({
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": fr,
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(end_chunk.to_string())))
                        .await;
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
    model_name: String,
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
                        StreamFsmEvent::ToolCall(tc) => tool_calls.push(tc),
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
            StreamFsmEvent::ToolCall(tc) => tool_calls.push(tc),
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
        "created": 0,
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
}
