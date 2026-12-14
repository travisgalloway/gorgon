//! Error types for the `monica-agent` coding-agent runtime.

use monica_client::ClientError;
use monica_tools::ToolError;
use thiserror::Error;

/// Unified error type returned by `monica-agent` subsystems.
#[derive(Debug, Error)]
pub enum AgentError {
    /// Upstream model client or SSE streaming failure.
    #[error("model client error: {0}")]
    Client(#[from] ClientError),

    /// Native workspace tool or sandbox error.
    #[error("tool error: {0}")]
    Tool(#[from] ToolError),

    /// Deterministic safety-gate violation (read-before-write or path containment).
    #[error("safety gate violation: {0}")]
    Safety(String),

    /// Anti-spin circuit breaker terminated execution early.
    #[error("circuit breaker triggered: {0}")]
    CircuitBreaker(String),

    /// Context compaction configuration or execution error.
    #[error("compaction error: {0}")]
    Compaction(String),

    /// Planning / checklist update error.
    #[error("planning error: {0}")]
    Planning(String),

    /// Benchmark runner error.
    #[error("benchmark error: {0}")]
    Benchmark(String),

    /// Filesystem or transcript I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid runtime or CLI configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}
