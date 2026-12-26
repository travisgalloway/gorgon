//! Stateless OpenAI-compatible `/v1/chat/completions` (`stream: true`) fallback client
//! with local message-history management, structured `delta.tool_calls` assembly,
//! bounded timeouts, and `RewindTree` history-truncation rewind.

use std::collections::BTreeMap;

use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{map_reqwest_error, ClientError, ClientTimeouts};
use crate::rewind::RewindTree;
use crate::sse::SseDecoder;
use crate::tool_call::ToolCall;

/// Standardized reasoning effort tier forwarded to `gorgon-serve` / OpenAI-compatible servers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    /// Parse a case-insensitive reasoning effort string (`none | low | medium | high | xhigh`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Standard OpenAI chat message stored in local conversation history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Incremental OpenAI tool-call delta inside `choices[0].delta.tool_calls`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiToolCallDelta {
    pub index: usize,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub function: Option<OpenAiFunctionDelta>,
}

/// Function name / arguments fragment inside [`OpenAiToolCallDelta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiFunctionDelta {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

/// Token usage reported by an OpenAI-compatible server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiUsage {
    #[serde(default)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub completion_tokens: usize,
    #[serde(default)]
    pub total_tokens: usize,
}

/// Single decoded chunk from an OpenAI SSE stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiStreamChunk {
    pub content_delta: Option<String>,
    pub reasoning_delta: Option<String>,
    pub tool_call_deltas: Vec<OpenAiToolCallDelta>,
    pub finish_reason: Option<String>,
}

/// Completed turn summary returned by [`OpenAiCompatClient::send_user_message`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiTurnResult {
    /// Incremental chunks received in order.
    pub chunks: Vec<OpenAiStreamChunk>,
    /// Assembled assistant text content.
    pub content: String,
    /// Assembled assistant reasoning content (`delta.reasoning_content`), if any.
    pub reasoning_content: String,
    /// Structured tool calls assembled from indexed `delta.tool_calls` fragments.
    pub tool_calls: Vec<ToolCall>,
    /// Terminal finish reason reported by the upstream server.
    pub finish_reason: Option<String>,
    /// Optional token usage reported by the upstream server.
    pub usage: Option<OpenAiUsage>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunkWire {
    #[serde(default)]
    choices: Vec<ChatChoiceDeltaWire>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceDeltaWire {
    #[serde(default)]
    delta: ChatDeltaWire,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatDeltaWire {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

#[derive(Debug, Default)]
struct PartialToolCall {
    name: String,
    arguments: String,
}

/// Stateless OpenAI-compatible fallback client with local history + `RewindTree` truncation.
#[derive(Debug)]
pub struct OpenAiCompatClient {
    base_url: String,
    model: String,
    api_key: Option<String>,
    http: Client,
    timeouts: ClientTimeouts,
    tools: Vec<Value>,
    reasoning_effort: Option<ReasoningEffort>,
    history: Vec<ChatMessage>,
    rewind_tree: RewindTree<Vec<ChatMessage>>,
}

impl OpenAiCompatClient {
    /// Creates a new OpenAI-compatible fallback client with default timeouts.
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_rewind_depth: usize,
    ) -> Result<Self, ClientError> {
        Self::with_timeouts(
            base_url,
            model,
            api_key,
            max_rewind_depth,
            ClientTimeouts::default(),
        )
    }

    /// Creates a new OpenAI-compatible fallback client with explicit timeouts.
    pub fn with_timeouts(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_rewind_depth: usize,
        timeouts: ClientTimeouts,
    ) -> Result<Self, ClientError> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        if trimmed.is_empty() {
            return Err(ClientError::InvalidRequest(
                "base_url must not be empty".to_string(),
            ));
        }
        let rewind_tree = RewindTree::new(max_rewind_depth)?;
        let http = Client::builder()
            .connect_timeout(timeouts.connect)
            .build()?;
        Ok(Self {
            base_url: trimmed,
            model: model.into(),
            api_key,
            http,
            timeouts,
            tools: Vec::new(),
            reasoning_effort: None,
            history: Vec::new(),
            rewind_tree,
        })
    }

    /// Sets optional `reasoning_effort` forwarded on subsequent `/v1/chat/completions` requests.
    pub fn set_reasoning_effort(&mut self, effort: Option<ReasoningEffort>) {
        self.reasoning_effort = effort;
    }

    /// Returns currently configured `reasoning_effort`.
    pub fn reasoning_effort(&self) -> Option<ReasoningEffort> {
        self.reasoning_effort
    }

    /// Returns the configured timeouts.
    pub fn timeouts(&self) -> ClientTimeouts {
        self.timeouts
    }

    /// Sets OpenAI `tools` declarations sent with subsequent `/v1/chat/completions` requests.
    pub fn set_tools(&mut self, tools: Vec<Value>) {
        self.tools = tools;
    }

    /// Returns currently configured OpenAI `tools` declarations.
    pub fn tools(&self) -> &[Value] {
        &self.tools
    }

    /// Appends a system or seed message directly to local history.
    pub fn push_message(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.history.push(ChatMessage {
            role: role.into(),
            content: content.into(),
        });
    }

    /// Replaces the local conversation history with `history`.
    pub fn replace_history(&mut self, history: Vec<ChatMessage>) {
        self.history = history;
    }

    /// Returns a slice of the current local conversation history.
    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    /// Commits a snapshot of the current local message history into the rewind tree.
    pub fn snapshot(&mut self) -> u64 {
        self.rewind_tree.commit(self.history.clone())
    }

    /// Rewinds local message history to a retained `snapshot_id`.
    pub fn rewind_to(&mut self, snapshot_id: u64) -> Result<(), ClientError> {
        let restored = self.rewind_tree.rewind(snapshot_id)?.clone();
        self.history = restored;
        Ok(())
    }

    /// Rewinds local message history `turns` snapshots back.
    pub fn rewind_turns(&mut self, turns: usize) -> Result<u64, ClientError> {
        let (id, restored) = self.rewind_tree.rewind_turns(turns)?;
        self.history = restored.clone();
        Ok(id)
    }

    /// Appends `user_content`, streams `/v1/chat/completions` (`stream: true`), invokes
    /// `on_chunk` for each decoded delta, assembles indexed `delta.tool_calls` into typed
    /// [`ToolCall`]s, and appends the completed assistant turn to history.
    pub async fn send_user_message<F>(
        &mut self,
        user_content: impl Into<String>,
        max_tokens: Option<usize>,
        temperature: Option<f64>,
        mut on_chunk: F,
    ) -> Result<OpenAiTurnResult, ClientError>
    where
        F: FnMut(&OpenAiStreamChunk),
    {
        let user_msg = ChatMessage {
            role: "user".to_string(),
            content: user_content.into(),
        };
        let mut request_messages = self.history.clone();
        request_messages.push(user_msg.clone());

        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = ChatCompletionsRequest {
            model: &self.model,
            messages: &request_messages,
            stream: true,
            max_tokens,
            temperature,
            reasoning_effort: self.reasoning_effort,
            tools: if self.tools.is_empty() {
                None
            } else {
                Some(&self.tools)
            },
        };

        let mut req_builder = self
            .http
            .post(url)
            .header("Accept", "text/event-stream")
            .json(&payload);
        if let Some(key) = &self.api_key {
            req_builder = req_builder.bearer_auth(key);
        }

        let resp = match tokio::time::timeout(self.timeouts.request, req_builder.send()).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => return Err(map_reqwest_error(err)),
            Err(_) => {
                return Err(ClientError::RequestTimeout(format!(
                    "OpenAI chat completion request exceeded {:?}",
                    self.timeouts.request
                )))
            }
        };

        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = match tokio::time::timeout(self.timeouts.request, resp.bytes()).await {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => return Err(map_reqwest_error(err)),
                Err(_) => {
                    return Err(ClientError::RequestTimeout(format!(
                        "OpenAI error response body exceeded {:?}",
                        self.timeouts.request
                    )))
                }
            };
            return Err(ClientError::ServerError {
                status,
                code: "openai_http_error".to_string(),
                message: String::from_utf8_lossy(&body).trim().to_string(),
            });
        }

        let mut byte_stream = resp.bytes_stream();
        let mut decoder = SseDecoder::new();
        let mut state = StreamAccumulator::default();
        let mut saw_done = false;
        let idle_limit = self.timeouts.stream_idle;

        loop {
            let next_item = tokio::time::timeout(idle_limit, byte_stream.next()).await;
            let item = match next_item {
                Ok(Some(res)) => res,
                Ok(None) => break,
                Err(_) => {
                    return Err(ClientError::StreamTimeout(format!(
                        "OpenAI SSE stream idle for more than {idle_limit:?}"
                    )))
                }
            };
            let bytes = item.map_err(map_reqwest_error)?;
            for frame in decoder.push(&bytes)? {
                if handle_openai_frame(&frame.data, &mut state, &mut on_chunk)? {
                    saw_done = true;
                    break;
                }
            }
            if saw_done {
                break;
            }
        }
        if !saw_done {
            for frame in decoder.finish()? {
                if handle_openai_frame(&frame.data, &mut state, &mut on_chunk)? {
                    break;
                }
            }
        }

        let tool_calls = assemble_tool_calls(state.partial_tool_calls)?;

        let serialized_tool_calls = if !tool_calls.is_empty() {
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

        // Preserve assistant text and any structured `delta.tool_calls` in local history.
        let history_content = if !state.assembled.is_empty() {
            if !serialized_tool_calls.is_empty() && !state.assembled.contains("<tool_call>") {
                format!("{}\n{}", state.assembled, serialized_tool_calls)
            } else {
                state.assembled.clone()
            }
        } else if !serialized_tool_calls.is_empty() {
            serialized_tool_calls
        } else {
            String::new()
        };

        self.history.push(user_msg);
        self.history.push(ChatMessage {
            role: "assistant".to_string(),
            content: history_content,
        });

        Ok(OpenAiTurnResult {
            chunks: state.chunks,
            content: state.assembled,
            reasoning_content: state.reasoning,
            tool_calls,
            finish_reason: state.finish_reason,
            usage: state.usage,
        })
    }
}

#[derive(Default)]
struct StreamAccumulator {
    chunks: Vec<OpenAiStreamChunk>,
    assembled: String,
    reasoning: String,
    partial_tool_calls: BTreeMap<usize, PartialToolCall>,
    finish_reason: Option<String>,
    usage: Option<OpenAiUsage>,
}

fn assemble_tool_calls(
    partials: BTreeMap<usize, PartialToolCall>,
) -> Result<Vec<ToolCall>, ClientError> {
    let mut out = Vec::with_capacity(partials.len());
    for (idx, partial) in partials {
        let name = partial.name.trim().to_string();
        if name.is_empty() {
            return Err(ClientError::ToolCallParse(format!(
                "OpenAI delta.tool_calls[{idx}] missing function name"
            )));
        }
        let args_str = partial.arguments.trim();
        let arguments = if args_str.is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str::<Value>(args_str).map_err(|err| {
                ClientError::ToolCallParse(format!(
                    "OpenAI delta.tool_calls[{idx}] (`{name}`) has malformed JSON arguments: {err}"
                ))
            })?
        };
        out.push(ToolCall { name, arguments });
    }
    Ok(out)
}

fn handle_openai_frame<F>(
    data: &str,
    state: &mut StreamAccumulator,
    on_chunk: &mut F,
) -> Result<bool, ClientError>
where
    F: FnMut(&OpenAiStreamChunk),
{
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }

    let wire: ChatCompletionChunkWire = serde_json::from_str(trimmed)?;
    if let Some(usage) = wire.usage {
        state.usage = Some(usage);
    }
    if let Some(choice) = wire.choices.into_iter().next() {
        if let Some(delta_text) = &choice.delta.content {
            state.assembled.push_str(delta_text);
        }
        if let Some(reasoning_text) = &choice.delta.reasoning_content {
            state.reasoning.push_str(reasoning_text);
        }
        let tool_call_deltas = choice.delta.tool_calls.unwrap_or_default();
        for delta in &tool_call_deltas {
            let entry = state.partial_tool_calls.entry(delta.index).or_default();
            if let Some(func) = &delta.function {
                if let Some(name) = &func.name {
                    entry.name.push_str(name);
                }
                if let Some(args) = &func.arguments {
                    entry.arguments.push_str(args);
                }
            }
        }
        if choice.finish_reason.is_some() {
            state.finish_reason = choice.finish_reason.clone();
        }
        let chunk = OpenAiStreamChunk {
            content_delta: choice.delta.content,
            reasoning_delta: choice.delta.reasoning_content,
            tool_call_deltas,
            finish_reason: choice.finish_reason,
        };
        on_chunk(&chunk);
        state.chunks.push(chunk);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use http::{Request, Response as HttpResponse, StatusCode};
    use http_body_util::{BodyExt, Full};
    use hyper::body::Incoming;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    #[tokio::test]
    async fn openai_fallback_streams_and_rewinds_history() {
        let captured_requests: Arc<Mutex<Vec<serde_json::Value>>> =
            Arc::new(Mutex::new(Vec::new()));
        let captured_srv = Arc::clone(&captured_requests);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let cap = Arc::clone(&captured_srv);
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |req: Request<Incoming>| {
                                let cap_inner = Arc::clone(&cap);
                                async move {
                                    let body = req
                                        .into_body()
                                        .collect()
                                        .await
                                        .map(|b| b.to_bytes())
                                        .unwrap_or_default();
                                    let json_val: serde_json::Value =
                                        serde_json::from_slice(&body).unwrap();
                                    let turn_idx = {
                                        let mut guard = cap_inner.lock().unwrap();
                                        guard.push(json_val);
                                        guard.len()
                                    };

                                    let reply = format!("reply-{turn_idx}");
                                    let sse = format!(
                                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{reply}\"}}}}]}}\n\n\
                                         data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                                         data: [DONE]\n\n"
                                    );
                                    Ok::<_, Infallible>(
                                        HttpResponse::builder()
                                            .status(StatusCode::OK)
                                            .header("Content-Type", "text/event-stream")
                                            .body(Full::new(Bytes::from(sse)))
                                            .unwrap(),
                                    )
                                }
                            }),
                        )
                        .await;
                });
            }
        });

        let mut client = OpenAiCompatClient::new(
            format!("http://{addr}"),
            "gorgon-fallback",
            Some("test-key".to_string()),
            16,
        )
        .unwrap();

        // Turn 1
        let mut streamed_deltas = Vec::new();
        let t1 = client
            .send_user_message("turn-1", Some(64), Some(0.0), |c| {
                if let Some(d) = &c.content_delta {
                    streamed_deltas.push(d.clone());
                }
            })
            .await
            .unwrap();
        assert_eq!(t1.content, "reply-1");
        assert_eq!(t1.finish_reason.as_deref(), Some("stop"));
        assert_eq!(streamed_deltas, vec!["reply-1"]);

        // Snapshot after Turn 1
        let snap1 = client.snapshot();

        // Turn 2
        let t2 = client
            .send_user_message("turn-2", None, None, |_| {})
            .await
            .unwrap();
        assert_eq!(t2.content, "reply-2");
        assert_eq!(client.history().len(), 4);

        // Rewind to Turn 1 snapshot and execute Turn 2b
        client.rewind_to(snap1).unwrap();
        assert_eq!(client.history().len(), 2);

        let t2b = client
            .send_user_message("turn-2b", None, None, |_| {})
            .await
            .unwrap();
        assert_eq!(t2b.content, "reply-3");

        // Verify the 3rd HTTP request contained Turn 1 + Turn 2b, excluding Turn 2!
        let reqs = captured_requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let third_msgs = reqs[2]["messages"].as_array().unwrap();
        assert_eq!(third_msgs.len(), 3);
        assert_eq!(third_msgs[0]["content"], "turn-1");
        assert_eq!(third_msgs[1]["content"], "reply-1");
        assert_eq!(third_msgs[2]["content"], "turn-2b");

        server.abort();
    }

    #[tokio::test]
    async fn openai_assembles_split_delta_tool_calls_reasoning_and_usage() {
        let captured_payload: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let captured_srv = Arc::clone(&captured_payload);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let cap = Arc::clone(&captured_srv);
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(move |req: Request<Incoming>| {
                            let cap_inner = Arc::clone(&cap);
                            async move {
                                let body = req
                                    .into_body()
                                    .collect()
                                    .await
                                    .map(|b| b.to_bytes())
                                    .unwrap_or_default();
                                *cap_inner.lock().unwrap() =
                                    Some(serde_json::from_slice(&body).unwrap());

                                let sse = concat!(
                                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan step 1\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"Calling tools.\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"function\":{\"name\":\"re\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"ad\",\"arguments\":\"th\\\":\\\"src/lib.rs\\\"}\"}}]}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"pattern\\\":\\\"**/*.rs\\\"}\"}}]}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":9,\"total_tokens\":21}}\n\n",
                                    "data: [DONE]\n\n"
                                );
                                Ok::<_, Infallible>(
                                    HttpResponse::builder()
                                        .status(StatusCode::OK)
                                        .header("Content-Type", "text/event-stream")
                                        .body(Full::new(Bytes::from_static(sse.as_bytes())))
                                        .unwrap(),
                                )
                            }
                        }),
                    )
                    .await;
            }
        });

        let mut client =
            OpenAiCompatClient::new(format!("http://{addr}"), "gorgon-v2", None, 8).unwrap();
        client.set_tools(vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }
        })]);

        let turn = client
            .send_user_message("inspect repo", Some(64), Some(0.0), |_| {})
            .await
            .unwrap();

        assert_eq!(turn.content, "Calling tools.");
        assert_eq!(turn.reasoning_content, "plan step 1");
        assert_eq!(turn.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            turn.usage,
            Some(OpenAiUsage {
                prompt_tokens: 12,
                completion_tokens: 9,
                total_tokens: 21,
            })
        );
        assert_eq!(turn.tool_calls.len(), 2);
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].arguments["path"], "src/lib.rs");
        assert_eq!(turn.tool_calls[1].name, "glob");
        assert_eq!(turn.tool_calls[1].arguments["pattern"], "**/*.rs");

        let sent = captured_payload.lock().unwrap().clone().unwrap();
        assert_eq!(sent["tools"].as_array().unwrap().len(), 1);
        assert_eq!(sent["tools"][0]["function"]["name"], "read");

        server.abort();
    }

    #[tokio::test]
    async fn openai_stalled_stream_triggers_stream_timeout() {
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let first_event = "data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
                    first_event.len(),
                    first_event
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        });

        let timeouts = ClientTimeouts {
            connect: Duration::from_secs(2),
            request: Duration::from_secs(2),
            stream_idle: Duration::from_millis(120),
        };
        let mut client = OpenAiCompatClient::with_timeouts(
            format!("http://{addr}"),
            "gorgon-v2",
            None,
            8,
            timeouts,
        )
        .unwrap();
        let err = client
            .send_user_message("hello", None, None, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, ClientError::StreamTimeout(_)));
        server.abort();
    }

    #[test]
    fn openai_interleaved_empty_and_malformed_tool_call_deltas() {
        // Interleaved indices (0 -> 1 -> 0 -> 1), missing `id` on continuations, and empty arguments on index 1.
        let mut state = StreamAccumulator::default();
        let frames = [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"ed","arguments":"{\"path\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","function":{"name":"status","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"it","arguments":"\"a.rs\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"   "}}]}}]}"#,
            "[DONE]",
        ];
        for frame in frames {
            handle_openai_frame(frame, &mut state, &mut |_| {}).unwrap();
        }
        let calls = assemble_tool_calls(state.partial_tool_calls).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "edit");
        assert_eq!(calls[0].arguments, serde_json::json!({"path": "a.rs"}));
        assert_eq!(calls[1].name, "status");
        assert_eq!(calls[1].arguments, serde_json::json!({}));

        // Malformed JSON arguments must return typed ClientError::ToolCallParse.
        let mut bad_state = StreamAccumulator::default();
        handle_openai_frame(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{\"path\":unclosed"}}]}}]}"#,
            &mut bad_state,
            &mut |_| {},
        )
        .unwrap();
        let err = assemble_tool_calls(bad_state.partial_tool_calls).unwrap_err();
        assert!(matches!(err, ClientError::ToolCallParse(_)));
    }

    #[tokio::test]
    async fn openai_local_history_preserves_text_and_structured_tool_calls_together() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0u8; 2048];
                let _ = sock.read(&mut req_buf).await;
                let sse_body = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Inspecting src/lib.rs\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}}]}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse_body.len(),
                    sse_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });

        let mut client =
            OpenAiCompatClient::new(format!("http://{addr}"), "gorgon-v2", None, 8).unwrap();
        let turn = client
            .send_user_message("Read src/lib.rs", None, None, |_| {})
            .await
            .unwrap();
        assert_eq!(turn.content, "Inspecting src/lib.rs");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].name, "read");

        let last_msg = client.history().last().unwrap();
        assert_eq!(last_msg.role, "assistant");
        assert!(last_msg.content.contains("Inspecting src/lib.rs"));
        assert!(last_msg.content.contains("<tool_call>"));
        assert!(last_msg.content.contains("\"name\":\"read\""));
        assert!(last_msg.content.contains("\"path\":\"src/lib.rs\""));

        server.abort();
    }

    #[test]
    fn reasoning_effort_serializes_in_chat_completions_request() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let with_effort = ChatCompletionsRequest {
            model: "gorgon-local",
            messages: &msgs,
            stream: true,
            max_tokens: Some(64),
            temperature: Some(0.0),
            reasoning_effort: Some(ReasoningEffort::Low),
            tools: None,
        };
        let v = serde_json::to_value(&with_effort).unwrap();
        assert_eq!(v["reasoning_effort"], "low");

        let without_effort = ChatCompletionsRequest {
            model: "gorgon-local",
            messages: &msgs,
            stream: true,
            max_tokens: Some(64),
            temperature: Some(0.0),
            reasoning_effort: None,
            tools: None,
        };
        let v2 = serde_json::to_value(&without_effort).unwrap();
        assert!(v2.get("reasoning_effort").is_none());
    }
}
