//! Typed error definitions and timeout configuration for `gorgon-client`.

use std::time::Duration;

use thiserror::Error;

/// Configurable HTTP connect, request, and SSE stream-idle timeouts for model clients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientTimeouts {
    /// Maximum duration to establish a TCP/TLS connection.
    pub connect: Duration,
    /// Maximum duration to receive HTTP response headers (or complete a non-streaming request).
    pub request: Duration,
    /// Maximum idle gap between consecutive SSE stream byte chunks before aborting.
    pub stream_idle: Duration,
}

impl Default for ClientTimeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            request: Duration::from_secs(120),
            stream_idle: Duration::from_secs(30),
        }
    }
}

/// Errors returned by `gorgon-client` HTTP/SSE operations, parsers, and rewind trees.
#[derive(Debug, Error)]
pub enum ClientError {
    /// Underlying HTTP transport error.
    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    /// Timed out establishing a connection to the model server.
    #[error("connection timeout: {0}")]
    ConnectTimeout(String),

    /// Timed out waiting for an HTTP response from the model server.
    #[error("request timeout: {0}")]
    RequestTimeout(String),

    /// SSE stream remained idle longer than the configured `stream_idle` timeout.
    #[error("stream idle timeout: {0}")]
    StreamTimeout(String),

    /// Structured HTTP error envelope returned by the model server (`{"error":{"code","message"}}`).
    #[error("server error HTTP {status} ({code}): {message}")]
    ServerError {
        status: u16,
        code: String,
        message: String,
    },

    /// Mid-stream SSE `event: error` frame emitted by the server.
    #[error("stream error ({code}): {message}")]
    StreamError { code: String, message: String },

    /// Caller supplied invalid or mutually-exclusive request parameters before network I/O.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Malformed SSE framing or unexpected UTF-8 boundary.
    #[error("SSE protocol error: {0}")]
    SseProtocol(String),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Malformed or unclosed `<tool_call>` block or invalid MCP tool name.
    #[error("tool call parse error: {0}")]
    ToolCallParse(String),

    /// Requested snapshot ID does not exist or was evicted by LRU.
    #[error("snapshot {0} not found or evicted")]
    SnapshotNotFound(u64),

    /// Invalid rewind operation (e.g. `turns == 0`, empty tree, or depth exceeded).
    #[error("invalid rewind: {0}")]
    InvalidRewind(String),
}

pub(crate) fn map_reqwest_error(err: reqwest::Error) -> ClientError {
    if err.is_timeout() {
        if err.is_connect() {
            ClientError::ConnectTimeout(err.to_string())
        } else {
            ClientError::RequestTimeout(err.to_string())
        }
    } else {
        ClientError::Http(err)
    }
}
