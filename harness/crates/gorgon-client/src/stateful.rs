//! Stateful HTTP/SSE client wire-compatible with Gorgon's `src/serve/server.py`.

use std::pin::Pin;

use futures_util::{Stream, StreamExt};
use reqwest::{Client, Response};

use crate::error::{map_reqwest_error, ClientError, ClientTimeouts};
use crate::protocol::{
    CreateSessionRequest, CreateSessionResponse, DeleteSessionResponse, DoneEventPayload,
    ModelInfo, RewindTarget, ServerErrorEnvelope, SnapshotResponse, StreamEvent, StreamRequest,
    TokenEventPayload,
};
use crate::sse::{SseDecoder, SseFrame};

/// Boxed stream of decoded [`StreamEvent`] items from `POST /v1/sessions/{id}/stream`.
pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ClientError>> + Send>>;

/// HTTP/SSE client targeting Gorgon's stateful model server seam (`src/serve/server.py`).
#[derive(Debug, Clone)]
pub struct StatefulModelClient {
    base_url: String,
    http: Client,
    timeouts: ClientTimeouts,
}

impl StatefulModelClient {
    /// Creates a new client targeting `base_url` (e.g. `"http://127.0.0.1:8080"`) with default timeouts.
    pub fn new(base_url: impl Into<String>) -> Result<Self, ClientError> {
        Self::with_timeouts(base_url, ClientTimeouts::default())
    }

    /// Creates a new client targeting `base_url` with explicit connect, request, and stream-idle timeouts.
    pub fn with_timeouts(
        base_url: impl Into<String>,
        timeouts: ClientTimeouts,
    ) -> Result<Self, ClientError> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        if trimmed.is_empty() {
            return Err(ClientError::InvalidRequest(
                "base_url must not be empty".to_string(),
            ));
        }
        let http = Client::builder()
            .connect_timeout(timeouts.connect)
            .build()?;
        Ok(Self {
            base_url: trimmed,
            http,
            timeouts,
        })
    }

    /// Creates a new client with a caller-supplied [`reqwest::Client`].
    pub fn with_http_client(
        base_url: impl Into<String>,
        http: Client,
    ) -> Result<Self, ClientError> {
        let trimmed = base_url.into().trim_end_matches('/').to_string();
        if trimmed.is_empty() {
            return Err(ClientError::InvalidRequest(
                "base_url must not be empty".to_string(),
            ));
        }
        Ok(Self {
            base_url: trimmed,
            http,
            timeouts: ClientTimeouts::default(),
        })
    }

    /// Returns the configured timeouts.
    pub fn timeouts(&self) -> ClientTimeouts {
        self.timeouts
    }

    /// Returns the normalized base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Queries `GET /v1/model/info`.
    pub async fn model_info(&self) -> Result<ModelInfo, ClientError> {
        let url = format!("{}/v1/model/info", self.base_url);
        let resp = self.send_with_timeout(self.http.get(url)).await?;
        Self::parse_json_response(resp, self.timeouts.request).await
    }

    /// Allocates a persistent session via `POST /v1/sessions`.
    pub async fn create_session(
        &self,
        req: &CreateSessionRequest,
    ) -> Result<CreateSessionResponse, ClientError> {
        if let Some(id) = &req.session_id {
            if id.trim().is_empty() || id.contains('/') {
                return Err(ClientError::InvalidRequest(
                    "session_id must be a non-empty string without '/'".to_string(),
                ));
            }
        }
        let url = format!("{}/v1/sessions", self.base_url);
        let resp = self
            .send_with_timeout(self.http.post(url).json(req))
            .await?;
        Self::parse_json_response(resp, self.timeouts.request).await
    }

    /// Releases a session via `DELETE /v1/sessions/{id}`.
    pub async fn delete_session(
        &self,
        session_id: &str,
    ) -> Result<DeleteSessionResponse, ClientError> {
        let encoded = encode_session_id(session_id)?;
        let url = format!("{}/v1/sessions/{encoded}", self.base_url);
        let resp = self.send_with_timeout(self.http.delete(url)).await?;
        Self::parse_json_response(resp, self.timeouts.request).await
    }

    /// Streams generated tokens via `POST /v1/sessions/{id}/stream` (SSE).
    pub async fn stream_session(
        &self,
        session_id: &str,
        req: &StreamRequest,
    ) -> Result<EventStream, ClientError> {
        let encoded = encode_session_id(session_id)?;
        req.validate()?;

        let url = format!("{}/v1/sessions/{encoded}/stream", self.base_url);
        let resp = self
            .send_with_timeout(
                self.http
                    .post(url)
                    .header("Accept", "text/event-stream")
                    .json(req),
            )
            .await?;

        if !resp.status().is_success() {
            return Err(Self::parse_error_response(resp, self.timeouts.request).await);
        }

        let stream_idle = self.timeouts.stream_idle;
        let byte_stream = resp.bytes_stream();
        let event_stream = futures_util::stream::unfold(
            (
                byte_stream,
                SseDecoder::new(),
                std::collections::VecDeque::new(),
                false,
                stream_idle,
            ),
            |(mut bytes, mut decoder, mut pending, mut finished, idle_limit)| async move {
                loop {
                    if let Some(item) = pending.pop_front() {
                        return Some((item, (bytes, decoder, pending, finished, idle_limit)));
                    }
                    if finished {
                        return None;
                    }
                    let next_chunk = tokio::time::timeout(idle_limit, bytes.next()).await;
                    match next_chunk {
                        Err(_) => {
                            finished = true;
                            return Some((
                                Err(ClientError::StreamTimeout(format!(
                                    "stateful SSE stream idle for more than {idle_limit:?}"
                                ))),
                                (bytes, decoder, pending, finished, idle_limit),
                            ));
                        }
                        Ok(Some(Ok(chunk))) => match decoder.push(&chunk) {
                            Ok(frames) => {
                                for frame in frames {
                                    pending.push_back(decode_sse_frame(frame));
                                }
                            }
                            Err(err) => {
                                finished = true;
                                return Some((
                                    Err(err),
                                    (bytes, decoder, pending, finished, idle_limit),
                                ));
                            }
                        },
                        Ok(Some(Err(err))) => {
                            finished = true;
                            return Some((
                                Err(map_reqwest_error(err)),
                                (bytes, decoder, pending, finished, idle_limit),
                            ));
                        }
                        Ok(None) => {
                            finished = true;
                            match decoder.finish() {
                                Ok(frames) => {
                                    for frame in frames {
                                        pending.push_back(decode_sse_frame(frame));
                                    }
                                }
                                Err(err) => {
                                    return Some((
                                        Err(err),
                                        (bytes, decoder, pending, finished, idle_limit),
                                    ));
                                }
                            }
                        }
                    }
                }
            },
        );

        Ok(Box::pin(event_stream))
    }

    /// Captures an O(1) turn-boundary snapshot via `POST /v1/sessions/{id}/snapshot`.
    pub async fn snapshot_session(
        &self,
        session_id: &str,
    ) -> Result<SnapshotResponse, ClientError> {
        let encoded = encode_session_id(session_id)?;
        let url = format!("{}/v1/sessions/{encoded}/snapshot", self.base_url);
        let resp = self
            .send_with_timeout(self.http.post(url).json(&serde_json::json!({})))
            .await?;
        Self::parse_json_response(resp, self.timeouts.request).await
    }

    /// Restores a prior snapshot via `POST /v1/sessions/{id}/rewind`.
    pub async fn rewind_session(
        &self,
        session_id: &str,
        target: RewindTarget,
    ) -> Result<SnapshotResponse, ClientError> {
        let encoded = encode_session_id(session_id)?;
        target.validate()?;

        let url = format!("{}/v1/sessions/{encoded}/rewind", self.base_url);
        let resp = self
            .send_with_timeout(self.http.post(url).json(&target))
            .await?;
        Self::parse_json_response(resp, self.timeouts.request).await
    }

    async fn send_with_timeout(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> Result<Response, ClientError> {
        let limit = self.timeouts.request;
        match tokio::time::timeout(limit, builder.send()).await {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(err)) => Err(map_reqwest_error(err)),
            Err(_) => Err(ClientError::RequestTimeout(format!(
                "stateful HTTP request exceeded {limit:?}"
            ))),
        }
    }

    async fn parse_json_response<T: serde::de::DeserializeOwned>(
        resp: Response,
        body_timeout: std::time::Duration,
    ) -> Result<T, ClientError> {
        if !resp.status().is_success() {
            return Err(Self::parse_error_response(resp, body_timeout).await);
        }
        let body = match tokio::time::timeout(body_timeout, resp.bytes()).await {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => return Err(map_reqwest_error(err)),
            Err(_) => {
                return Err(ClientError::RequestTimeout(format!(
                    "stateful HTTP response body exceeded {body_timeout:?}"
                )))
            }
        };
        Ok(serde_json::from_slice(&body)?)
    }

    async fn parse_error_response(
        resp: Response,
        body_timeout: std::time::Duration,
    ) -> ClientError {
        let status = resp.status().as_u16();
        let body = match tokio::time::timeout(body_timeout, resp.bytes()).await {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => return map_reqwest_error(err),
            Err(_) => {
                return ClientError::RequestTimeout(format!(
                    "stateful HTTP error response body exceeded {body_timeout:?}"
                ))
            }
        };
        if let Ok(env) = serde_json::from_slice::<ServerErrorEnvelope>(&body) {
            return ClientError::ServerError {
                status,
                code: env.error.code,
                message: env.error.message,
            };
        }
        ClientError::ServerError {
            status,
            code: "http_error".to_string(),
            message: String::from_utf8_lossy(&body).trim().to_string(),
        }
    }
}

fn encode_session_id(session_id: &str) -> Result<String, ClientError> {
    if session_id.trim().is_empty() || session_id.contains('/') {
        return Err(ClientError::InvalidRequest(
            "session_id must be a non-empty string without '/'".to_string(),
        ));
    }
    let mut encoded = String::with_capacity(session_id.len());
    for byte in session_id.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut encoded, "%{byte:02X}");
        }
    }
    Ok(encoded)
}

fn decode_sse_frame(frame: SseFrame) -> Result<StreamEvent, ClientError> {
    match frame.event.as_deref() {
        Some("token") => {
            let p: TokenEventPayload = serde_json::from_str(&frame.data)?;
            Ok(StreamEvent::Token {
                token_id: p.token_id,
                text: p.text,
                index: p.index,
            })
        }
        Some("done") => {
            let p: DoneEventPayload = serde_json::from_str(&frame.data)?;
            Ok(StreamEvent::Done {
                session_id: p.session_id,
                generated_tokens: p.generated_tokens,
                finish_reason: p.finish_reason,
                prompt_tokens: p.prompt_tokens,
                prefill_used: p.prefill_used,
            })
        }
        Some("error") => {
            let env: ServerErrorEnvelope = serde_json::from_str(&frame.data)?;
            Ok(StreamEvent::Error {
                code: env.error.code,
                message: env.error.message,
            })
        }
        other => Err(ClientError::SseProtocol(format!(
            "unexpected SSE event type: {other:?}"
        ))),
    }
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

    async fn mock_server(req: Request<Incoming>) -> Result<HttpResponse<Full<Bytes>>, Infallible> {
        let method = req.method().as_str().to_string();
        let path = req.uri().path().to_string();
        let body_bytes = req
            .into_body()
            .collect()
            .await
            .map(|b| b.to_bytes())
            .unwrap_or_default();
        let body_str = String::from_utf8_lossy(&body_bytes);

        let resp = match (method.as_str(), path.as_str()) {
            ("GET", "/v1/model/info") => HttpResponse::builder()
                .status(StatusCode::OK)
                .header("Content-Type", "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"vocab_size":49152,"max_ctx":8192,"supports_rewind":true,"backend":"portable","per_session_state_bytes":1048576,"max_concurrent":4,"active_sessions":0,"lsp_masking":false}"#,
                )))
                .unwrap(),
            ("POST", "/v1/sessions") => {
                if body_str.contains("dup") {
                    HttpResponse::builder()
                        .status(StatusCode::CONFLICT)
                        .header("Content-Type", "application/json")
                        .body(Full::new(Bytes::from_static(
                            br#"{"error":{"code":"session_already_exists","message":"session 'dup' already exists"}}"#,
                        )))
                        .unwrap()
                } else {
                    HttpResponse::builder()
                        .status(StatusCode::CREATED)
                        .header("Content-Type", "application/json")
                        .body(Full::new(Bytes::from_static(
                            br#"{"session_id":"s1","supports_rewind":true,"rewind_depth":32,"evicted_session_ids":[]}"#,
                        )))
                        .unwrap()
                }
            }
            ("POST", "/v1/sessions/s1/stream") => {
                let sse = concat!(
                    "event: token\ndata: {\"token_id\":10,\"text\":\"hi\",\"index\":0}\n\n",
                    "event: token\ndata: {\"token_id\":11,\"text\":\"!\",\"index\":1}\n\n",
                    "event: done\ndata: {\"session_id\":\"s1\",\"generated_tokens\":2,\"finish_reason\":\"length\",\"prompt_tokens\":3,\"prefill_used\":true}\n\n"
                );
                HttpResponse::builder()
                    .status(StatusCode::OK)
                    .header("Content-Type", "text/event-stream")
                    .body(Full::new(Bytes::from_static(sse.as_bytes())))
                    .unwrap()
            }
            ("POST", "/v1/sessions/s1/snapshot") => HttpResponse::builder()
                .status(StatusCode::OK)
                .header("Content-Type", "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"session_id":"s1","snapshot_id":0,"depth":1,"retained_snapshots":[0]}"#,
                )))
                .unwrap(),
            ("POST", "/v1/sessions/s1/rewind") => {
                if body_str.contains("\"snapshot_id\":99") {
                    HttpResponse::builder()
                        .status(StatusCode::NOT_FOUND)
                        .header("Content-Type", "application/json")
                        .body(Full::new(Bytes::from_static(
                            br#"{"error":{"code":"snapshot_not_found","message":"unknown snapshot 99"}}"#,
                        )))
                        .unwrap()
                } else {
                    HttpResponse::builder()
                        .status(StatusCode::OK)
                        .header("Content-Type", "application/json")
                        .body(Full::new(Bytes::from_static(
                            br#"{"session_id":"s1","snapshot_id":0,"depth":1,"retained_snapshots":[0]}"#,
                        )))
                        .unwrap()
                }
            }
            ("DELETE", "/v1/sessions/s1") => HttpResponse::builder()
                .status(StatusCode::OK)
                .header("Content-Type", "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"session_id":"s1","deleted":true}"#,
                )))
                .unwrap(),
            _ => HttpResponse::builder()
                .status(StatusCode::NOT_FOUND)
                .header("Content-Type", "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"error":{"code":"session_not_found","message":"not found"}}"#,
                )))
                .unwrap(),
        };
        Ok(resp)
    }

    async fn spawn_mock_server() -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service_fn(mock_server))
                        .await;
                });
            }
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn full_lifecycle_stream_snapshot_rewind_and_errors() {
        let (base_url, handle) = spawn_mock_server().await;
        let client = StatefulModelClient::new(base_url).unwrap();

        let info = client.model_info().await.unwrap();
        assert_eq!(info.vocab_size, 49152);
        assert!(info.supports_rewind);
        assert!(!info.lsp_masking);

        let created = client
            .create_session(&CreateSessionRequest {
                session_id: Some("s1".to_string()),
                rewind_depth: Some(32),
            })
            .await
            .unwrap();
        assert_eq!(created.session_id, "s1");

        // Conflict error envelope.
        let dup_err = client
            .create_session(&CreateSessionRequest {
                session_id: Some("dup".to_string()),
                rewind_depth: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(
            dup_err,
            ClientError::ServerError { status: 409, ref code, .. } if code == "session_already_exists"
        ));

        // Stream SSE tokens + done.
        let mut req = StreamRequest::from_token_ids(vec![1, 2, 3]);
        req.max_new_tokens = Some(2);
        req.temperature = Some(0.0);
        let mut stream = client.stream_session("s1", &req).await.unwrap();
        let mut events = Vec::new();
        while let Some(ev) = stream.next().await {
            events.push(ev.unwrap());
        }
        assert_eq!(events.len(), 3);
        assert_eq!(
            events[0],
            StreamEvent::Token {
                token_id: 10,
                text: "hi".to_string(),
                index: 0,
            }
        );
        assert!(matches!(
            events[2],
            StreamEvent::Done {
                generated_tokens: 2,
                prefill_used: true,
                ..
            }
        ));

        // Snapshot & rewind.
        let snap = client.snapshot_session("s1").await.unwrap();
        assert_eq!(snap.snapshot_id, 0);

        let rw = client
            .rewind_session("s1", RewindTarget::SnapshotId(0))
            .await
            .unwrap();
        assert_eq!(rw.snapshot_id, 0);

        // 404 snapshot_not_found error envelope.
        let not_found = client
            .rewind_session("s1", RewindTarget::SnapshotId(99))
            .await
            .unwrap_err();
        assert!(matches!(
            not_found,
            ClientError::ServerError { status: 404, ref code, .. } if code == "snapshot_not_found"
        ));

        // Client-side validation rejects invalid inputs before network I/O.
        assert!(matches!(
            client
                .stream_session("s1", &StreamRequest::from_token_ids(vec![]))
                .await,
            Err(ClientError::InvalidRequest(_))
        ));
        assert!(matches!(
            client.rewind_session("s1", RewindTarget::Turns(0)).await,
            Err(ClientError::InvalidRequest(_))
        ));

        let deleted = client.delete_session("s1").await.unwrap();
        assert!(deleted.deleted);

        handle.abort();
    }

    #[tokio::test]
    async fn wire_schema_parity_percent_encoded_session_id_and_sse_error_event() {
        // Verify exact JSON field names expected by src/serve/server.py.
        let mut req = StreamRequest::from_prompt("hello");
        req.max_new_tokens = Some(16);
        req.temperature = Some(0.5);
        req.top_k = Some(40);
        req.top_p = Some(0.95);
        req.repetition_penalty = Some(1.1);
        req.no_repeat_ngram_size = Some(3);
        req.seed = Some(7);
        req.eos_ids = Some(vec![2, 3]);
        let val = serde_json::to_value(&req).unwrap();
        assert_eq!(val["prompt"], "hello");
        assert!(val.get("token_ids").is_none());
        assert_eq!(val["max_new_tokens"], 16);
        assert_eq!(val["temperature"], 0.5);
        assert_eq!(val["top_k"], 40);
        assert_eq!(val["top_p"], 0.95);
        assert_eq!(val["repetition_penalty"], 1.1);
        assert_eq!(val["no_repeat_ngram_size"], 3);
        assert_eq!(val["seed"], 7);
        assert_eq!(val["eos_ids"], serde_json::json!([2, 3]));

        assert_eq!(
            serde_json::to_value(RewindTarget::SnapshotId(5)).unwrap(),
            serde_json::json!({"snapshot_id": 5})
        );
        assert_eq!(
            serde_json::to_value(RewindTarget::Turns(2)).unwrap(),
            serde_json::json!({"turns": 2})
        );

        // Verify percent-encoded session_id and mid-stream SSE `event: error`.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(|req: Request<Incoming>| async move {
                                let path = req.uri().path().to_string();
                                let resp = if path == "/v1/sessions/sess%20%231%3Fx%3D2/stream" {
                                    let sse = concat!(
                                        "event: token\ndata: {\"token_id\":1,\"text\":\"a\",\"index\":0}\n\n",
                                        "event: error\ndata: {\"error\":{\"code\":\"internal_error\",\"message\":\"boom\"}}\n\n"
                                    );
                                    HttpResponse::builder()
                                        .status(StatusCode::OK)
                                        .header("Content-Type", "text/event-stream")
                                        .body(Full::new(Bytes::from_static(sse.as_bytes())))
                                        .unwrap()
                                } else {
                                    HttpResponse::builder()
                                        .status(StatusCode::NOT_FOUND)
                                        .body(Full::new(Bytes::from_static(
                                            br#"{"error":{"code":"not_found","message":"bad path"}}"#,
                                        )))
                                        .unwrap()
                                };
                                Ok::<_, Infallible>(resp)
                            }),
                        )
                        .await;
                });
            }
        });

        let client = StatefulModelClient::new(format!("http://{addr}")).unwrap();
        let mut stream = client
            .stream_session("sess #1?x=2", &StreamRequest::from_token_ids(vec![1]))
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(ev) = stream.next().await {
            events.push(ev.unwrap());
        }
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[1],
            StreamEvent::Error {
                code: "internal_error".to_string(),
                message: "boom".to_string(),
            }
        );

        server.abort();
    }

    #[tokio::test]
    async fn stalled_stream_and_request_timeout_return_typed_errors() {
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // 1. Stalled SSE stream: sends HTTP 200 + 1 token frame, then goes silent.
        let sse_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sse_addr = sse_listener.local_addr().unwrap();
        let sse_server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = sse_listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let first_event =
                    "event: token\ndata: {\"token_id\":1,\"text\":\"hi\",\"index\":0}\n\n";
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
            request: Duration::from_millis(200),
            stream_idle: Duration::from_millis(120),
        };
        let client =
            StatefulModelClient::with_timeouts(format!("http://{sse_addr}"), timeouts).unwrap();
        let mut stream = client
            .stream_session("s1", &StreamRequest::from_token_ids(vec![1]))
            .await
            .unwrap();
        // First token arrives cleanly.
        let first = stream.next().await.unwrap().unwrap();
        assert!(matches!(first, StreamEvent::Token { token_id: 1, .. }));
        // Subsequent read stalls and yields typed StreamTimeout.
        let second = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(second, ClientError::StreamTimeout(_)));
        sse_server.abort();

        // 2. Unresponsive server accepting TCP but never replying -> RequestTimeout.
        let hang_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hang_addr = hang_listener.local_addr().unwrap();
        let hang_server = tokio::spawn(async move {
            if let Ok((_sock, _)) = hang_listener.accept().await {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        });

        let hang_client =
            StatefulModelClient::with_timeouts(format!("http://{hang_addr}"), timeouts).unwrap();
        let err = hang_client.model_info().await.unwrap_err();
        assert!(matches!(err, ClientError::RequestTimeout(_)));
        hang_server.abort();
    }
}
