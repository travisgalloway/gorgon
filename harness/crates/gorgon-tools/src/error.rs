//! Typed error definitions for `gorgon-tools`.

use thiserror::Error;

/// Errors returned by native workspace tools and sandbox drivers.
#[derive(Debug, Error)]
pub enum ToolError {
    /// A requested path escaped the configured workspace root.
    #[error("path escapes workspace root ({path}): {reason}")]
    PathContainment { path: String, reason: String },

    /// A path is syntactically invalid (e.g. contains NUL bytes or invalid root).
    #[error("invalid path ({path}): {reason}")]
    InvalidPath { path: String, reason: String },

    /// The requested file or directory does not exist.
    #[error("path not found: {0}")]
    NotFound(String),

    /// A file could not be decoded as UTF-8 text (e.g. binary file).
    #[error("file is not valid UTF-8 text: {path}")]
    InvalidUtf8 { path: String },

    /// `old_text` was not found in the target file.
    #[error("edit target text not found in {path}")]
    EditNotFound {
        path: String,
        /// Closest Hashline-anchored window from the file when non-empty.
        window: Option<String>,
    },

    /// A Hashline anchor failed validation (hash mismatch or out-of-bounds line number).
    #[error(
        "hashline anchor mismatch in {path} at line {line_number}: expected `{expected_hash}`, actual `{actual_hash}`"
    )]
    EditHashMismatch {
        path: String,
        line_number: usize,
        expected_hash: String,
        actual_hash: String,
        /// Fresh compact anchored window around the mismatched target region.
        window: String,
    },

    /// `old_text` matched multiple times when `replace_all` was `false`.
    #[error("edit target text matched {count} times in {path}; set replace_all=true or provide more context")]
    EditAmbiguous { path: String, count: usize },

    /// A regex or glob pattern failed to compile.
    #[error("invalid pattern ({pattern}): {reason}")]
    InvalidPattern { pattern: String, reason: String },

    /// A caller passed an invalid argument value.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// The configured container daemon endpoint is missing or unreachable.
    #[error("sandbox transport unavailable ({endpoint}): {reason}")]
    SandboxUnavailable { endpoint: String, reason: String },

    /// The sandbox engine returned an error response or execution failure.
    #[error("sandbox error: {0}")]
    SandboxError(String),

    /// Sandbox execution exceeded its timeout or fuel budget.
    #[error("sandbox execution timed out or exhausted budget: {0}")]
    SandboxTimeout(String),

    /// An optional Cargo feature (such as `wasi`) is not enabled in this build.
    #[error("optional feature `{0}` is not enabled in this build")]
    FeatureDisabled(&'static str),

    /// A provider or tool is missing required configuration or credentials.
    #[error("configuration error: {0}")]
    Configuration(String),

    /// A URL failed scheme or SSRF safety validation.
    #[error("URL blocked by SSRF policy ({url}): {reason}")]
    SsrfBlocked { url: String, reason: String },

    /// An upstream HTTP provider returned an error or transport failure.
    #[error("{provider} HTTP error{}: {message}", status.map(|s| format!(" (HTTP {s})")).unwrap_or_default())]
    HttpError {
        provider: String,
        status: Option<u16>,
        message: String,
    },

    /// An upstream network request exceeded its timeout.
    #[error("request timed out: {0}")]
    Timeout(String),

    /// Failed to decode an upstream provider response.
    #[error("{provider} response decode error: {reason}")]
    DecodeError { provider: String, reason: String },

    /// Underlying filesystem or transport I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
