//! Phase 1 (Primary): Google GenAI native `v1beta` protocol adapter.
//!
//! Supports:
//! - `GET /v1beta/models`
//! - `POST /v1beta/models/{model}:generateContent`
//! - `POST /v1beta/models/{model}:streamGenerateContent` (`?alt=sse` or omitted `alt`)
//! - `POST /v1beta/models/{model}:countTokens`
//! - Model-name aliasing (`gemini-*` -> loaded checkpoint)
//! - Opaque `thoughtSignature` preservation/echo
//! - `responseMimeType = "application/json"` + `responseSchema` logit masking

use std::collections::HashMap;
use std::convert::Infallible;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use crate::chat_template::{render_chatml, ChatRole, ChatTurn, ToolCallTurn, ToolSpec};
use crate::error::ServeError;
use crate::http::{apply_tool_policy, deserialize_null_default, AppState, ToolPolicy};
use crate::scheduler::{FinishReason, GenerationEvent, GenerationRequest, SamplingParams};
use crate::stream_fsm::{StreamFsmEvent, StreamTagFsm};
use crate::think_guard::ReasoningEffort;

#[derive(Debug, Deserialize, Default)]
pub struct StreamQuery {
    #[serde(default)]
    pub alt: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenAiRequest {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    contents: Vec<GenAiContent>,
    #[serde(default)]
    system_instruction: Option<GenAiContent>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    tools: Vec<GenAiToolWrapper>,
    #[serde(default)]
    tool_config: Option<GenAiToolConfig>,
    #[serde(default)]
    generation_config: Option<GenAiGenerationConfig>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiToolConfig {
    #[serde(default)]
    function_calling_config: Option<GenAiFunctionCallingConfig>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiFunctionCallingConfig {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    allowed_function_names: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct GenAiContent {
    #[serde(default)]
    role: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    parts: Vec<GenAiPart>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiPart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default)]
    thought_signature: Option<String>,
    #[serde(default)]
    function_call: Option<GenAiFunctionCall>,
    #[serde(default)]
    function_response: Option<GenAiFunctionResponse>,
}

#[derive(Debug, Deserialize)]
struct GenAiFunctionCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Value,
}

#[derive(Debug, Deserialize)]
struct GenAiFunctionResponse {
    #[serde(default)]
    id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    name: String,
    #[serde(default)]
    response: Value,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiToolWrapper {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    function_declarations: Vec<GenAiFunctionDecl>,
}

#[derive(Debug, Deserialize)]
struct GenAiFunctionDecl {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Value,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiThinkingConfig {
    #[serde(default)]
    thinking_budget: Option<i64>,
    #[serde(default)]
    thinking_level: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenAiGenerationConfig {
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    stop_sequences: Vec<String>,
    #[serde(default)]
    response_mime_type: Option<String>,
    #[serde(default)]
    response_schema: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_config: Option<GenAiThinkingConfig>,
}

fn genai_error(status: StatusCode, status_str: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": status.as_u16(),
                "message": message.into(),
                "status": status_str,
            }
        })),
    )
        .into_response()
}

/// `GET /v1beta/models`
pub async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let model_id = state.scheduler.model_id();
    Json(json!({
        "models": [
            {
                "name": format!("models/{model_id}"),
                "version": env!("CARGO_PKG_VERSION"),
                "displayName": model_id,
                "description": "Gorgon 0.1.0 local Burn inference server",
                "supportedGenerationMethods": [
                    "generateContent",
                    "streamGenerateContent",
                    "countTokens"
                ]
            }
        ]
    }))
}

/// `POST /v1beta/models/{model}:{action}`
pub async fn model_action(
    State(state): State<AppState>,
    Path(model_action): Path<String>,
    Query(query): Query<StreamQuery>,
    body: Bytes,
) -> Response {
    let Some((_model_slug, action)) = model_action.rsplit_once(':') else {
        return genai_error(
            StatusCode::BAD_REQUEST,
            "INVALID_ARGUMENT",
            format!("expected '{{model}}:{{action}}' path segment, got '{model_action}'"),
        );
    };

    let req: GenAiRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return genai_error(
                StatusCode::BAD_REQUEST,
                "INVALID_ARGUMENT",
                format!("malformed JSON payload: {e}"),
            );
        }
    };

    match action {
        "countTokens" => handle_count_tokens(&state, req),
        "generateContent" => handle_generate_content(&state, req).await,
        "streamGenerateContent" => match query.alt.as_deref() {
            None | Some("sse") => handle_stream_generate_content(&state, req).await,
            Some(other) => genai_error(
                StatusCode::BAD_REQUEST,
                "INVALID_ARGUMENT",
                format!("unsupported alt='{other}' for streamGenerateContent; expected 'sse'"),
            ),
        },
        other => genai_error(
            StatusCode::NOT_FOUND,
            "NOT_FOUND",
            format!("unsupported action '{other}'"),
        ),
    }
}

fn parse_tool_config(cfg: Option<&GenAiToolConfig>) -> Result<ToolPolicy, String> {
    let Some(fcc) = cfg.and_then(|c| c.function_calling_config.as_ref()) else {
        return Ok(ToolPolicy::Auto);
    };
    let mode = fcc.mode.as_deref().unwrap_or("AUTO").to_ascii_uppercase();
    match mode.as_str() {
        "AUTO" | "MODE_UNSPECIFIED" => {
            if fcc.allowed_function_names.is_empty() {
                Ok(ToolPolicy::Auto)
            } else {
                Ok(ToolPolicy::Allowed {
                    names: fcc.allowed_function_names.clone(),
                    required: false,
                })
            }
        }
        "NONE" => Ok(ToolPolicy::None),
        "ANY" => {
            if fcc.allowed_function_names.is_empty() {
                Ok(ToolPolicy::Required)
            } else {
                Ok(ToolPolicy::Allowed {
                    names: fcc.allowed_function_names.clone(),
                    required: true,
                })
            }
        }
        other => Err(format!(
            "invalid toolConfig.functionCallingConfig.mode '{other}': expected AUTO, ANY, NONE, or MODE_UNSPECIFIED"
        )),
    }
}

fn build_turns_and_tools(
    req: &GenAiRequest,
    tool_policy: &ToolPolicy,
) -> (Vec<ChatTurn>, Vec<ToolSpec>, Option<String>) {
    let mut turns = Vec::new();
    let mut last_thought_sig: Option<String> = None;
    let mut tool_call_names: HashMap<String, String> = HashMap::new();

    if let Some(ref sys) = req.system_instruction {
        let sys_text: String = sys
            .parts
            .iter()
            .filter_map(|p| p.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        if !sys_text.trim().is_empty() {
            turns.push(ChatTurn::system(sys_text));
        }
    }

    for content in &req.contents {
        let role_str = content.role.as_deref().unwrap_or("user");
        let mut text_parts = Vec::new();
        let mut thought_parts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut tool_responses = Vec::new();

        for part in &content.parts {
            if let Some(ref sig) = part.thought_signature {
                last_thought_sig = Some(sig.clone());
            }
            if let Some(ref fc) = part.function_call {
                if let Some(ref id) = fc.id {
                    tool_call_names.insert(id.clone(), fc.name.clone());
                }
                tool_calls.push(ToolCallTurn {
                    id: fc.id.clone(),
                    name: fc.name.clone(),
                    arguments: fc.args.clone(),
                    thought_signature: part.thought_signature.clone(),
                });
            } else if let Some(ref fr) = part.function_response {
                let resolved_name = if !fr.name.trim().is_empty() {
                    Some(fr.name.clone())
                } else {
                    fr.id
                        .as_ref()
                        .and_then(|id| tool_call_names.get(id).cloned())
                };
                tool_responses.push((fr.id.clone(), resolved_name, fr.response.to_string()));
            } else if let Some(ref txt) = part.text {
                if part.thought == Some(true) {
                    thought_parts.push(txt.as_str());
                } else {
                    text_parts.push(txt.as_str());
                }
            }
        }

        let had_tool_responses = !tool_responses.is_empty();
        for (id, name, resp) in tool_responses {
            turns.push(ChatTurn {
                role: ChatRole::Tool,
                content: resp,
                thought: None,
                tool_calls: Vec::new(),
                tool_call_id: id,
                tool_name: name,
            });
        }

        if !had_tool_responses
            || !text_parts.is_empty()
            || !thought_parts.is_empty()
            || !tool_calls.is_empty()
        {
            let role = match role_str {
                "model" | "assistant" => ChatRole::Assistant,
                "system" => ChatRole::System,
                _ => ChatRole::User,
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

    let mut raw_tools = Vec::new();
    for wrapper in &req.tools {
        for decl in &wrapper.function_declarations {
            raw_tools.push(ToolSpec {
                name: decl.name.clone(),
                description: decl.description.clone(),
                parameters: decl.parameters.clone(),
            });
        }
    }
    let tools = apply_tool_policy(&mut turns, raw_tools, tool_policy, true);

    (turns, tools, last_thought_sig)
}

fn sampling_from_genai(cfg: Option<&GenAiGenerationConfig>) -> Result<SamplingParams, String> {
    let mut sp = SamplingParams::default();
    if let Some(c) = cfg {
        if let Some(m) = c.max_output_tokens {
            sp.max_tokens = m;
        }
        if let Some(t) = c.temperature {
            sp.temperature = t;
        }
        if let Some(p) = c.top_p {
            sp.top_p = p;
        }
        if !c.stop_sequences.is_empty() {
            sp.stop_sequences = c.stop_sequences.clone();
        }
        if c.response_mime_type
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("application/json"))
        {
            sp.json_mode = true;
            sp.json_schema = c.response_schema.clone();
        }
        let parsed_level = match c
            .thinking_config
            .as_ref()
            .and_then(|tc| tc.thinking_level.as_deref())
        {
            Some(raw) => Some(ReasoningEffort::parse(raw).ok_or_else(|| {
                format!(
                    "invalid thinkingLevel '{raw}': expected one of none, low, medium, high, xhigh"
                )
            })?),
            None => None,
        };
        let parsed_effort = match c.reasoning_effort.as_deref() {
            Some(raw) => Some(ReasoningEffort::parse(raw).ok_or_else(|| {
                format!(
                    "invalid reasoningEffort '{raw}': expected one of none, low, medium, high, xhigh"
                )
            })?),
            None => None,
        };
        sp.reasoning_effort = parsed_effort.or(parsed_level);
        if let Some(ref tc) = c.thinking_config {
            if let Some(budget) = tc.thinking_budget {
                if budget < -1 {
                    return Err(format!(
                        "invalid thinkingBudget {budget}: expected >= 0 or -1 for unbounded"
                    ));
                }
                if budget == -1 {
                    // Explicit unbounded thinkingBudget overrides any reasoning_effort default.
                    sp.thinking_budget = None;
                    sp.reasoning_effort = None;
                } else {
                    sp.thinking_budget = Some(budget as usize);
                }
            }
        }
    }
    Ok(sp)
}

fn handle_count_tokens(state: &AppState, req: GenAiRequest) -> Response {
    if req.contents.is_empty() {
        return genai_error(
            StatusCode::BAD_REQUEST,
            "INVALID_ARGUMENT",
            "contents must be non-empty",
        );
    }
    let tool_policy = match parse_tool_config(req.tool_config.as_ref()) {
        Ok(p) => p,
        Err(msg) => return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg),
    };
    let (turns, tools, _) = build_turns_and_tools(&req, &tool_policy);
    let rendered = render_chatml(&turns, &tools, true);
    match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => Json(json!({ "totalTokens": ids.len() })).into_response(),
        Err(e) => genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string()),
    }
}

async fn handle_generate_content(state: &AppState, req: GenAiRequest) -> Response {
    if req.contents.is_empty() {
        return genai_error(
            StatusCode::BAD_REQUEST,
            "INVALID_ARGUMENT",
            "contents must be non-empty",
        );
    }
    let tool_policy = match parse_tool_config(req.tool_config.as_ref()) {
        Ok(p) => p,
        Err(msg) => return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg),
    };
    let max_tool_calls = tool_policy.max_tool_calls(true);
    let (turns, tools, thought_sig) = build_turns_and_tools(&req, &tool_policy);
    let rendered = render_chatml(&turns, &tools, true);
    let prompt_tokens = match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => ids,
        Err(e) => {
            return genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string());
        }
    };
    let sampling = match sampling_from_genai(req.generation_config.as_ref()) {
        Ok(sp) => sp,
        Err(msg) => return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg),
    };

    let mut rx = match state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(ServeError::SchedulerClosed) => {
            return genai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "UNAVAILABLE",
                "inference scheduler is unavailable",
            );
        }
        Err(ServeError::BadRequest(msg)) => {
            return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg);
        }
        Err(e) => {
            return genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string());
        }
    };

    let mut fsm = StreamTagFsm::new();
    let mut thought_acc = String::new();
    let mut text_acc = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = "STOP";
    let mut prompt_cnt = 0usize;
    let mut completion_cnt = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => {
                for fev in fsm.push(&text) {
                    match fev {
                        StreamFsmEvent::ThoughtDelta(d) => thought_acc.push_str(&d),
                        StreamFsmEvent::TextDelta(d) => text_acc.push_str(&d),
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
                finish_reason: fr,
                prompt_tokens: pt,
                completion_tokens: ct,
            } => {
                finish_reason = match fr {
                    FinishReason::Stop => "STOP",
                    FinishReason::Length => "MAX_TOKENS",
                };
                prompt_cnt = pt;
                completion_cnt = ct;
            }
            GenerationEvent::Telemetry(_) => {}
            GenerationEvent::Error(e) => {
                return genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e);
            }
        }
    }
    for fev in fsm.finish() {
        match fev {
            StreamFsmEvent::ThoughtDelta(d) => thought_acc.push_str(&d),
            StreamFsmEvent::TextDelta(d) => text_acc.push_str(&d),
            StreamFsmEvent::ToolCall(tc) => {
                if tool_policy.allows_tool(&tc.name)
                    && max_tool_calls.is_none_or(|cap| tool_calls.len() < cap)
                {
                    tool_calls.push(tc);
                }
            }
        }
    }

    let mut parts: Vec<Value> = Vec::new();
    if !thought_acc.is_empty() {
        parts.push(json!({ "text": thought_acc, "thought": true }));
    }
    if !text_acc.is_empty() || tool_calls.is_empty() {
        let mut p = json!({ "text": text_acc });
        if let Some(ref sig) = thought_sig {
            p["thoughtSignature"] = json!(sig);
        }
        parts.push(p);
    }
    for tc in tool_calls {
        let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
        let mut p = json!({
            "functionCall": {
                "id": call_id,
                "name": tc.name,
                "args": tc.arguments,
            }
        });
        let sig = thought_sig
            .clone()
            .unwrap_or_else(|| format!("gorgon-sig-{}", uuid::Uuid::new_v4()));
        p["thoughtSignature"] = json!(sig);
        parts.push(p);
    }

    Json(json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": parts,
            },
            "finishReason": finish_reason,
            "index": 0,
        }],
        "usageMetadata": {
            "promptTokenCount": prompt_cnt,
            "candidatesTokenCount": completion_cnt,
            "totalTokenCount": prompt_cnt + completion_cnt,
        }
    }))
    .into_response()
}

async fn handle_stream_generate_content(state: &AppState, req: GenAiRequest) -> Response {
    if req.contents.is_empty() {
        return genai_error(
            StatusCode::BAD_REQUEST,
            "INVALID_ARGUMENT",
            "contents must be non-empty",
        );
    }
    let tool_policy = match parse_tool_config(req.tool_config.as_ref()) {
        Ok(p) => p,
        Err(msg) => return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg),
    };
    let max_tool_calls = tool_policy.max_tool_calls(true);
    let (turns, tools, thought_sig) = build_turns_and_tools(&req, &tool_policy);
    let rendered = render_chatml(&turns, &tools, true);
    let prompt_tokens = match state.scheduler.tokenizer().encode(&rendered) {
        Ok(ids) => ids,
        Err(e) => {
            return genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string());
        }
    };
    let sampling = match sampling_from_genai(req.generation_config.as_ref()) {
        Ok(sp) => sp,
        Err(msg) => return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg),
    };

    let rx = match state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(ServeError::SchedulerClosed) => {
            return genai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "UNAVAILABLE",
                "inference scheduler is unavailable",
            );
        }
        Err(ServeError::BadRequest(msg)) => {
            return genai_error(StatusCode::BAD_REQUEST, "INVALID_ARGUMENT", msg);
        }
        Err(e) => {
            return genai_error(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string());
        }
    };

    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut rx = rx;
        let mut fsm = StreamTagFsm::new();
        let mut tool_call_count = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text, .. } => {
                    for fev in fsm.push(&text) {
                        if let StreamFsmEvent::ToolCall(ref tc) = fev {
                            if !tool_policy.allows_tool(&tc.name)
                                || max_tool_calls.is_some_and(|cap| tool_call_count >= cap)
                            {
                                continue;
                            }
                            tool_call_count += 1;
                        }
                        if let Some(chunk) = format_genai_chunk(fev, thought_sig.as_deref()) {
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
                        if let StreamFsmEvent::ToolCall(ref tc) = fev {
                            if !tool_policy.allows_tool(&tc.name)
                                || max_tool_calls.is_some_and(|cap| tool_call_count >= cap)
                            {
                                continue;
                            }
                            tool_call_count += 1;
                        }
                        if let Some(chunk) = format_genai_chunk(fev, thought_sig.as_deref()) {
                            if sse_tx
                                .send(Ok(Event::default().data(chunk.to_string())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    let fr = match finish_reason {
                        FinishReason::Stop => "STOP",
                        FinishReason::Length => "MAX_TOKENS",
                    };
                    let final_chunk = json!({
                        "candidates": [{
                            "content": { "role": "model", "parts": [] },
                            "finishReason": fr,
                            "index": 0,
                        }],
                        "usageMetadata": {
                            "promptTokenCount": prompt_tokens,
                            "candidatesTokenCount": completion_tokens,
                            "totalTokenCount": prompt_tokens + completion_tokens,
                        }
                    });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(final_chunk.to_string())))
                        .await;
                }
                GenerationEvent::Telemetry(_) => {}
                GenerationEvent::Error(msg) => {
                    let err_chunk = json!({ "error": { "code": 500, "message": msg } });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err_chunk.to_string())))
                        .await;
                }
            }
        }
    });

    let stream = ReceiverStream::new(sse_rx).map(|item| item);
    Sse::new(stream).into_response()
}

fn format_genai_chunk(ev: StreamFsmEvent, thought_sig: Option<&str>) -> Option<Value> {
    let part = match ev {
        StreamFsmEvent::ThoughtDelta(d) if !d.is_empty() => {
            json!({ "text": d, "thought": true })
        }
        StreamFsmEvent::TextDelta(d) if !d.is_empty() => {
            let mut p = json!({ "text": d });
            if let Some(sig) = thought_sig {
                p["thoughtSignature"] = json!(sig);
            }
            p
        }
        StreamFsmEvent::ToolCall(tc) => {
            let sig = thought_sig
                .map(str::to_string)
                .unwrap_or_else(|| format!("gorgon-sig-{}", uuid::Uuid::new_v4()));
            let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
            json!({
                "functionCall": {
                    "id": call_id,
                    "name": tc.name,
                    "args": tc.arguments,
                },
                "thoughtSignature": sig,
            })
        }
        _ => return None,
    };

    Some(json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [part],
            },
            "index": 0,
        }]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_function_response_and_text_preserves_both_turns() {
        let req: GenAiRequest = serde_json::from_value(json!({
            "contents": [{
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "read_file",
                            "response": { "ok": true }
                        }
                    },
                    {
                        "text": "Explain what you found."
                    }
                ]
            }]
        }))
        .unwrap();

        let (turns, _, _) = build_turns_and_tools(&req, &ToolPolicy::Auto);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, ChatRole::Tool);
        assert_eq!(turns[0].tool_name.as_deref(), Some("read_file"));
        assert_eq!(turns[1].role, ChatRole::User);
        assert_eq!(turns[1].content, "Explain what you found.");
    }

    #[test]
    fn genai_tool_config_none_and_id_resolution_work_with_null_arrays() {
        let req: GenAiRequest = serde_json::from_value(json!({
            "tools": [{
                "functionDeclarations": [
                    { "name": "read_file", "parameters": {} },
                    { "name": "edit_file", "parameters": {} }
                ]
            }],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "NONE",
                    "allowedFunctionNames": null
                }
            },
            "generationConfig": { "stopSequences": null },
            "contents": [
                {
                    "role": "model",
                    "parts": [{
                        "functionCall": { "id": "fc_1", "name": "read_file", "args": { "path": "a.rs" } }
                    }]
                },
                {
                    "role": "user",
                    "parts": [{
                        "functionResponse": { "id": "fc_1", "name": null, "response": { "content": "fn main(){}" } }
                    }]
                }
            ]
        }))
        .unwrap();

        let policy = parse_tool_config(req.tool_config.as_ref()).unwrap();
        assert_eq!(policy, ToolPolicy::None);
        let (turns, tools, _) = build_turns_and_tools(&req, &policy);
        assert!(tools.is_empty());
        assert_eq!(turns[1].role, ChatRole::Tool);
        assert_eq!(turns[1].tool_call_id.as_deref(), Some("fc_1"));
        assert_eq!(turns[1].tool_name.as_deref(), Some("read_file"));
    }

    #[test]
    fn genai_tool_config_accepts_mode_unspecified_as_auto() {
        let cfg: GenAiToolConfig = serde_json::from_value(json!({
            "functionCallingConfig": {
                "mode": "MODE_UNSPECIFIED"
            }
        }))
        .unwrap();
        assert_eq!(parse_tool_config(Some(&cfg)).unwrap(), ToolPolicy::Auto);

        let restricted: GenAiToolConfig = serde_json::from_value(json!({
            "functionCallingConfig": {
                "mode": "MODE_UNSPECIFIED",
                "allowedFunctionNames": ["read_file"]
            }
        }))
        .unwrap();
        assert_eq!(
            parse_tool_config(Some(&restricted)).unwrap(),
            ToolPolicy::Allowed {
                names: vec!["read_file".to_string()],
                required: false,
            }
        );
    }
}
