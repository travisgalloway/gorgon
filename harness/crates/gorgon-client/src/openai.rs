//! Stateless OpenAI-compatible `/v1/chat/completions` (`stream: true`) fallback client
//! with local message-history management and `RewindTree` history-truncation rewind.

use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::error::ClientError;
use crate::rewind::RewindTree;
use crate::sse::SseDecoder;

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

/// Single decoded chunk from an OpenAI SSE stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiStreamChunk {
    pub content_delta: Option<String>,
    pub tool_call_deltas: Vec<OpenAiToolCallDelta>,
    pub finish_reason: Option<String>,
}

/// Completed turn summary returned by [`OpenAiCompatClient::send_user_message`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiTurnResult {
    /// Incremental chunks received in order.
    pub chunks: Vec<OpenAiStreamChunk>,
    /// Assembled assistant text content.
    pub content: String,
    /// Terminal finish reason reported by the upstream server.
    pub finish_reason: Option<String>,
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
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunkWire {
    #[serde(default)]
    choices: Vec<ChatChoiceDeltaWire>,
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
    tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

/// Stateless OpenAI-compatible fallback client with local history + `RewindTree` truncation.
#[derive(Debug)]
pub struct OpenAiCompatClient {
    base_url: String,
    model: String,
    api_key: Option<String>,
    http: Client,
    history: Vec<ChatMessage>,
    rewind_tree: RewindTree<Vec<ChatMessage>>,
}

impl OpenAiCompatClient {
    /// Creates a new OpenAI-compatible fallback client.
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        max_rewind_depth: usize,
    ) -> Result<Self, ClientError> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        if trimmed.is_empty() {
            return Err(ClientError::InvalidRequest(
                "base_url must not be empty".to_string(),
            ));
        }
        let rewind_tree = RewindTree::new(max_rewind_depth)?;
        let http = Client::builder().build()?;
        Ok(Self {
            base_url: trimmed,
            model: model.into(),
            api_key,
            http,
            history: Vec::new(),
            rewind_tree,
        })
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
    /// `on_chunk` for each decoded delta, and appends the completed assistant turn to history.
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
        };

        let mut req_builder = self
            .http
            .post(url)
            .header("Accept", "text/event-stream")
            .json(&payload);
        if let Some(key) = &self.api_key {
            req_builder = req_builder.bearer_auth(key);
        }

        let resp = req_builder.send().await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.bytes().await.unwrap_or_default();
            return Err(ClientError::ServerError {
                status,
                code: "openai_http_error".to_string(),
                message: String::from_utf8_lossy(&body).trim().to_string(),
            });
        }

        let mut byte_stream = resp.bytes_stream();
        let mut decoder = SseDecoder::new();
        let mut chunks = Vec::new();
        let mut assembled = String::new();
        let mut finish_reason = None;
        let mut saw_done = false;

        while let Some(item) = byte_stream.next().await {
            let bytes = item?;
            for frame in decoder.push(&bytes)? {
                if handle_openai_frame(
                    &frame.data,
                    &mut chunks,
                    &mut assembled,
                    &mut finish_reason,
                    &mut on_chunk,
                )? {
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
                if handle_openai_frame(
                    &frame.data,
                    &mut chunks,
                    &mut assembled,
                    &mut finish_reason,
                    &mut on_chunk,
                )? {
                    break;
                }
            }
        }

        self.history.push(user_msg);
        self.history.push(ChatMessage {
            role: "assistant".to_string(),
            content: assembled.clone(),
        });

        Ok(OpenAiTurnResult {
            chunks,
            content: assembled,
            finish_reason,
        })
    }
}

fn handle_openai_frame<F>(
    data: &str,
    chunks: &mut Vec<OpenAiStreamChunk>,
    assembled: &mut String,
    finish_reason: &mut Option<String>,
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
    if let Some(choice) = wire.choices.into_iter().next() {
        if let Some(delta_text) = &choice.delta.content {
            assembled.push_str(delta_text);
        }
        if choice.finish_reason.is_some() {
            *finish_reason = choice.finish_reason.clone();
        }
        let chunk = OpenAiStreamChunk {
            content_delta: choice.delta.content,
            tool_call_deltas: choice.delta.tool_calls.unwrap_or_default(),
            finish_reason: choice.finish_reason,
        };
        on_chunk(&chunk);
        chunks.push(chunk);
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
}
