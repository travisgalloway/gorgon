//! Typed error definitions for `gorgon-client`.

use thiserror::Error;

/// Errors returned by `gorgon-client` HTTP/SSE operations, parsers, and rewind trees.
#[derive(Debug, Error)]
pub enum ClientError {
    /// Underlying HTTP transport error.
    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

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
