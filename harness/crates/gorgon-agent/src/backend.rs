//! Pluggable model backend seam (`AgentModelBackend`) over `StatefulModelClient`,
//! `OpenAiCompatClient`, and deterministic scripted backends.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

use futures_util::StreamExt;
use gorgon_client::{
    ChatMessage, ClientTimeouts, CreateSessionRequest, IncrementalToolCallParser,
    OpenAiCompatClient, ReasoningEffort, RewindTarget, RewindTree, StatefulModelClient,
    StreamEvent, StreamRequest, ToolCall, ToolStreamEvent,
};

use crate::compaction::estimate_text_tokens;
use crate::error::AgentError;

/// Boxed `Send` future alias used by [`AgentModelBackend`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Per-turn generation parameters passed to an [`AgentModelBackend`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationOptions {
    pub max_new_tokens: usize,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            temperature: Some(0.0),
            reasoning_effort: None,
        }
    }
}

/// Completed assistant turn output returned by [`AgentModelBackend::generate_turn`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelTurnOutput {
    /// Complete raw assistant text including any `<tool_call>...</tool_call>` blocks.
    pub raw_text: String,
    /// Assistant prose outside `<tool_call>` blocks.
    pub plain_text: String,
    /// Parsed `<tool_call>` invocations extracted incrementally during streaming.
    pub tool_calls: Vec<ToolCall>,
    /// Prompt tokens reported by the server (or estimated locally).
    pub prompt_tokens: usize,
    /// Completion tokens reported by the server (or estimated locally).
    pub completion_tokens: usize,
    /// Terminal finish reason reported by the backend, if any.
    pub finish_reason: Option<String>,
}

/// Async trait abstracting stateful HTTP/SSE, OpenAI-compatible, and scripted model backends.
pub trait AgentModelBackend: Send {
    /// Generates one assistant turn given the full conditioned conversation `messages`
    /// and the incremental `delta_prompt` since the previous turn.
    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        delta_prompt: &'a str,
        opts: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>>;

    /// Captures a turn-boundary snapshot and returns its `snapshot_id`.
    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>>;

    /// Rewinds the backend to a previously captured `snapshot_id`.
    fn rewind<'a>(&'a mut self, snapshot_id: u64) -> BoxFuture<'a, Result<(), AgentError>>;

    /// Returns `true` if the backend supports snapshot/rewind.
    fn supports_rewind(&self) -> bool;

    /// Human-readable backend identifier (e.g. `"stateful"`, `"openai"`, `"scripted"`).
    fn backend_name(&self) -> &str;

    /// Releases any remote or local session resources held by the backend (no-op by default).
    fn close<'a>(&'a mut self) -> BoxFuture<'a, Result<(), AgentError>> {
        Box::pin(async move { Ok(()) })
    }
}

/// Renders a full message slice into a plain chat prompt for initial stateful prefill.
pub fn format_messages_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn validate_http_url(raw: &str, label: &str) -> Result<String, AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidConfig(format!(
            "{label} must not be empty"
        )));
    }
    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return Err(AgentError::InvalidConfig(format!(
            "invalid {label} `{trimmed}`: must start with http:// or https://"
        )));
    }
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or("");
    if after_scheme.is_empty() || after_scheme.starts_with('/') {
        return Err(AgentError::InvalidConfig(format!(
            "invalid {label} `{trimmed}`: missing host"
        )));
    }
    Ok(trimmed.to_string())
}

/// Model backend targeting Gorgon's stateful HTTP/SSE model server (`src/serve/server.py`).
#[derive(Debug)]
pub struct StatefulBackend {
    client: StatefulModelClient,
    session_id: Option<String>,
    rewind_depth: usize,
    supports_rewind: bool,
    has_streamed: bool,
    snapshot_has_streamed: HashMap<u64, bool>,
}

impl StatefulBackend {
    /// Creates a new [`StatefulBackend`] targeting `base_url` with default timeouts.
    pub fn new(base_url: impl Into<String>, rewind_depth: usize) -> Result<Self, AgentError> {
        Self::with_timeouts(base_url, rewind_depth, ClientTimeouts::default())
    }

    /// Creates a new [`StatefulBackend`] targeting `base_url` with explicit client timeouts.
    pub fn with_timeouts(
        base_url: impl Into<String>,
        rewind_depth: usize,
        timeouts: ClientTimeouts,
    ) -> Result<Self, AgentError> {
        let validated = validate_http_url(&base_url.into(), "server URL")?;
        let client = StatefulModelClient::with_timeouts(validated, timeouts)?;
        Ok(Self {
            client,
            session_id: None,
            rewind_depth: rewind_depth.max(1),
            supports_rewind: true,
            has_streamed: false,
            snapshot_has_streamed: HashMap::new(),
        })
    }

    /// Creates a new [`StatefulBackend`] from an existing [`StatefulModelClient`].
    pub fn from_client(client: StatefulModelClient, rewind_depth: usize) -> Self {
        Self {
            client,
            session_id: None,
            rewind_depth: rewind_depth.max(1),
            supports_rewind: true,
            has_streamed: false,
            snapshot_has_streamed: HashMap::new(),
        }
    }

    /// Returns the active server session ID, if allocated.
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Ensures a server session has been allocated via `POST /v1/sessions`.
    pub async fn ensure_session(&mut self) -> Result<String, AgentError> {
        if let Some(id) = &self.session_id {
            return Ok(id.clone());
        }
        let resp = self
            .client
            .create_session(&CreateSessionRequest {
                session_id: None,
                rewind_depth: Some(self.rewind_depth),
            })
            .await?;
        self.supports_rewind = resp.supports_rewind;
        self.session_id = Some(resp.session_id.clone());
        Ok(resp.session_id)
    }

    /// Explicitly deletes the active server session via `DELETE /v1/sessions/{id}`.
    pub async fn close(&mut self) -> Result<(), AgentError> {
        if let Some(sid) = self.session_id.take() {
            let _ = self.client.delete_session(&sid).await?;
            self.has_streamed = false;
            self.snapshot_has_streamed.clear();
        }
        Ok(())
    }
}

impl AgentModelBackend for StatefulBackend {
    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        delta_prompt: &'a str,
        opts: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
        Box::pin(async move {
            let sid = self.ensure_session().await?;
            let prompt_text = if !self.has_streamed || delta_prompt.trim().is_empty() {
                format_messages_prompt(messages)
            } else {
                format!("<|im_start|>user\n{delta_prompt}<|im_end|>\n<|im_start|>assistant\n")
            };

            let mut req = StreamRequest::from_prompt(prompt_text.clone());
            req.max_new_tokens = Some(opts.max_new_tokens);
            req.temperature = opts.temperature;

            let mut stream = self.client.stream_session(&sid, &req).await?;
            self.has_streamed = true;
            let mut parser = IncrementalToolCallParser::new();
            let mut raw_text = String::new();
            let mut plain_text = String::new();
            let mut tool_calls = Vec::new();
            let mut prompt_tokens = estimate_text_tokens(&prompt_text);
            let mut completion_tokens = 0usize;
            let mut finish_reason = None;

            while let Some(item) = stream.next().await {
                match item? {
                    StreamEvent::Token { text, .. } => {
                        raw_text.push_str(&text);
                        completion_tokens += 1;
                        for ev in parser.push(&text)? {
                            match ev {
                                ToolStreamEvent::TextDelta(s) => plain_text.push_str(&s),
                                ToolStreamEvent::ToolCall(call) => tool_calls.push(call),
                            }
                        }
                    }
                    StreamEvent::Done {
                        generated_tokens,
                        finish_reason: reason,
                        prompt_tokens: server_prompt_tokens,
                        ..
                    } => {
                        completion_tokens = generated_tokens;
                        prompt_tokens = server_prompt_tokens;
                        finish_reason = Some(reason);
                    }
                    StreamEvent::Error { code, message } => {
                        return Err(AgentError::Client(
                            gorgon_client::ClientError::StreamError { code, message },
                        ));
                    }
                }
            }

            for ev in parser.finish()? {
                match ev {
                    ToolStreamEvent::TextDelta(s) => plain_text.push_str(&s),
                    ToolStreamEvent::ToolCall(call) => tool_calls.push(call),
                }
            }

            Ok(ModelTurnOutput {
                raw_text,
                plain_text,
                tool_calls,
                prompt_tokens,
                completion_tokens,
                finish_reason,
            })
        })
    }

    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
        Box::pin(async move {
            let sid = self.ensure_session().await?;
            if !self.supports_rewind {
                return Err(AgentError::InvalidConfig(
                    "stateful server session does not support rewind".to_string(),
                ));
            }
            let resp = self.client.snapshot_session(&sid).await?;
            self.snapshot_has_streamed
                .insert(resp.snapshot_id, self.has_streamed);
            Ok(resp.snapshot_id)
        })
    }

    fn rewind<'a>(&'a mut self, snapshot_id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
        Box::pin(async move {
            let sid = self.ensure_session().await?;
            self.client
                .rewind_session(&sid, RewindTarget::SnapshotId(snapshot_id))
                .await?;
            if let Some(&was_streamed) = self.snapshot_has_streamed.get(&snapshot_id) {
                self.has_streamed = was_streamed;
            }
            Ok(())
        })
    }

    fn supports_rewind(&self) -> bool {
        self.supports_rewind
    }

    fn backend_name(&self) -> &str {
        "stateful"
    }

    fn close<'a>(&'a mut self) -> BoxFuture<'a, Result<(), AgentError>> {
        Box::pin(async move { StatefulBackend::close(self).await })
    }
}

/// Stateless OpenAI-compatible fallback backend with client-side `RewindTree` truncation.
#[derive(Debug)]
pub struct OpenAiBackend {
    client: OpenAiCompatClient,
}

impl OpenAiBackend {
    /// Creates a new [`OpenAiBackend`] targeting an OpenAI-compatible `/v1/chat/completions` endpoint.
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_rewind_depth: usize,
    ) -> Result<Self, AgentError> {
        Self::with_timeouts(
            base_url,
            model,
            api_key,
            max_rewind_depth,
            ClientTimeouts::default(),
        )
    }

    /// Creates a new [`OpenAiBackend`] with explicit connect, request, and stream-idle timeouts.
    pub fn with_timeouts(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_rewind_depth: usize,
        timeouts: ClientTimeouts,
    ) -> Result<Self, AgentError> {
        let validated = validate_http_url(&base_url.into(), "OpenAI base URL")?;
        let client = OpenAiCompatClient::with_timeouts(
            validated,
            model,
            api_key,
            max_rewind_depth.max(1),
            timeouts,
        )?;
        Ok(Self { client })
    }

    /// Sets OpenAI `tools` declarations transmitted on each `/v1/chat/completions` request.
    pub fn set_tools(&mut self, tools: Vec<serde_json::Value>) {
        self.client.set_tools(tools);
    }

    /// Returns a slice of the client's local conversation history.
    pub fn history(&self) -> &[ChatMessage] {
        self.client.history()
    }
}

impl AgentModelBackend for OpenAiBackend {
    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        delta_prompt: &'a str,
        opts: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
        Box::pin(async move {
            let user_turn = if let Some((last, prefix)) = messages.split_last() {
                self.client.replace_history(prefix.to_vec());
                last.content.clone()
            } else {
                delta_prompt.to_string()
            };

            let estimated_prompt = crate::compaction::estimate_tokens(messages);
            self.client.set_reasoning_effort(opts.reasoning_effort);
            let turn = self
                .client
                .send_user_message(
                    user_turn,
                    Some(opts.max_new_tokens),
                    opts.temperature,
                    |_| {},
                )
                .await?;

            // Merge structured OpenAI `delta.tool_calls` (as emitted by `gorgon-serve`)
            // with any inline `<tool_call>` blocks in `turn.content`.
            let (plain_text, inline_calls) = gorgon_client::parse_tool_calls(&turn.content)?;
            let mut tool_calls = turn.tool_calls;
            for call in inline_calls {
                if !tool_calls.contains(&call) {
                    tool_calls.push(call);
                }
            }

            let raw_text = if !turn.content.is_empty() {
                turn.content
            } else if !tool_calls.is_empty() {
                tool_calls
                    .iter()
                    .map(|c| {
                        format!(
                            "<tool_call>{}</tool_call>",
                            serde_json::json!({"name": c.name, "arguments": c.arguments})
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                String::new()
            };

            let (prompt_tokens, completion_tokens) = match turn.usage {
                Some(u) => (u.prompt_tokens, u.completion_tokens),
                None => (estimated_prompt, estimate_text_tokens(&raw_text)),
            };

            Ok(ModelTurnOutput {
                raw_text,
                plain_text,
                tool_calls,
                prompt_tokens,
                completion_tokens,
                finish_reason: turn.finish_reason,
            })
        })
    }

    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
        Box::pin(async move { Ok(self.client.snapshot()) })
    }

    fn rewind<'a>(&'a mut self, snapshot_id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
        Box::pin(async move {
            self.client.rewind_to(snapshot_id)?;
            Ok(())
        })
    }

    fn supports_rewind(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &str {
        "openai"
    }
}

/// Deterministic scripted backend for hermetic unit tests and offline `--dry-run` benchmarks.
#[derive(Debug)]
pub struct ScriptedBackend {
    responses: Vec<String>,
    cursor: usize,
    rewind_tree: RewindTree<usize>,
    rewind_events: Vec<u64>,
}

impl ScriptedBackend {
    /// Creates a scripted backend that emits `responses` in order.
    pub fn new(responses: Vec<String>) -> Self {
        Self {
            responses,
            cursor: 0,
            rewind_tree: RewindTree::new(32).expect("valid rewind depth"),
            rewind_events: Vec::new(),
        }
    }

    /// Returns all snapshot IDs rewound to during execution.
    pub fn rewind_events(&self) -> &[u64] {
        &self.rewind_events
    }
}

impl AgentModelBackend for ScriptedBackend {
    fn generate_turn<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
        _delta_prompt: &'a str,
        _opts: GenerationOptions,
    ) -> BoxFuture<'a, Result<ModelTurnOutput, AgentError>> {
        Box::pin(async move {
            let raw_text = if self.cursor < self.responses.len() {
                let text = self.responses[self.cursor].clone();
                self.cursor += 1;
                text
            } else {
                "Task completed.".to_string()
            };
            let (plain_text, tool_calls) = gorgon_client::parse_tool_calls(&raw_text)?;
            let prompt_tokens = crate::compaction::estimate_tokens(messages);
            let completion_tokens = estimate_text_tokens(&raw_text);
            Ok(ModelTurnOutput {
                raw_text,
                plain_text,
                tool_calls,
                prompt_tokens,
                completion_tokens,
                finish_reason: Some("stop".to_string()),
            })
        })
    }

    fn snapshot<'a>(&'a mut self) -> BoxFuture<'a, Result<u64, AgentError>> {
        Box::pin(async move { Ok(self.rewind_tree.commit(self.cursor)) })
    }

    fn rewind<'a>(&'a mut self, snapshot_id: u64) -> BoxFuture<'a, Result<(), AgentError>> {
        Box::pin(async move {
            let saved_cursor = *self.rewind_tree.rewind(snapshot_id)?;
            self.cursor = saved_cursor;
            self.rewind_events.push(snapshot_id);
            Ok(())
        })
    }

    fn supports_rewind(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &str {
        "scripted"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn scripted_backend_supports_snapshot_and_rewind() {
        let mut backend = ScriptedBackend::new(vec![
            "turn 0".to_string(),
            "turn 1".to_string(),
            "turn 2".to_string(),
        ]);
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
        }];

        let snap0 = backend.snapshot().await.unwrap();
        let out0 = backend
            .generate_turn(&msgs, "hello", GenerationOptions::default())
            .await
            .unwrap();
        assert_eq!(out0.raw_text, "turn 0");

        let out1 = backend
            .generate_turn(&msgs, "next", GenerationOptions::default())
            .await
            .unwrap();
        assert_eq!(out1.raw_text, "turn 1");

        backend.rewind(snap0).await.unwrap();
        assert_eq!(backend.rewind_events(), &[snap0]);

        let replayed = backend
            .generate_turn(&msgs, "retry", GenerationOptions::default())
            .await
            .unwrap();
        assert_eq!(replayed.raw_text, "turn 0");
    }
}
