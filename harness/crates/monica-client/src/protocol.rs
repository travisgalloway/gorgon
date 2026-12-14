//! Wire protocol types matching `src/serve/server.py` verbatim.

use serde::{Deserialize, Serialize};

use crate::error::ClientError;

/// Response from `GET /v1/model/info`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub supports_rewind: bool,
    pub backend: String,
    pub per_session_state_bytes: u64,
    pub max_concurrent: usize,
    pub active_sessions: usize,
    pub lsp_masking: bool,
}

/// Request body for `POST /v1/sessions`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateSessionRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewind_depth: Option<usize>,
}

/// Response from `POST /v1/sessions` (HTTP `201`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateSessionResponse {
    pub session_id: String,
    pub supports_rewind: bool,
    pub rewind_depth: usize,
    #[serde(default)]
    pub evicted_session_ids: Vec<String>,
}

/// Response from `DELETE /v1/sessions/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteSessionResponse {
    pub session_id: String,
    pub deleted: bool,
}

/// Mutually-exclusive input for `POST /v1/sessions/{id}/stream`.
///
/// Enforces at compile time that callers provide exactly one of `token_ids` or `prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamInput {
    /// Pre-tokenized delta token IDs.
    TokenIds(Vec<u32>),
    /// Raw text prompt (requires server-side tokenizer).
    Prompt(String),
}

/// Request body for `POST /v1/sessions/{id}/stream`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamRequest {
    #[serde(flatten)]
    pub input: StreamInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_repeat_ngram_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eos_ids: Option<Vec<u32>>,
}

impl StreamRequest {
    /// Creates a `StreamRequest` from pre-tokenized `token_ids` with default sampling options.
    pub fn from_token_ids(token_ids: Vec<u32>) -> Self {
        Self {
            input: StreamInput::TokenIds(token_ids),
            max_new_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            no_repeat_ngram_size: None,
            seed: None,
            eos_ids: None,
        }
    }

    /// Creates a `StreamRequest` from a text `prompt` with default sampling options.
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            input: StreamInput::Prompt(prompt.into()),
            max_new_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            no_repeat_ngram_size: None,
            seed: None,
            eos_ids: None,
        }
    }

    /// Validates request invariants before performing network I/O.
    pub fn validate(&self) -> Result<(), ClientError> {
        match &self.input {
            StreamInput::TokenIds(ids) if ids.is_empty() => {
                return Err(ClientError::InvalidRequest(
                    "`token_ids` must be non-empty".to_string(),
                ));
            }
            StreamInput::Prompt(text) if text.is_empty() => {
                return Err(ClientError::InvalidRequest(
                    "`prompt` must be non-empty".to_string(),
                ));
            }
            _ => {}
        }
        if let Some(temp) = self.temperature {
            if !temp.is_finite() || temp < 0.0 {
                return Err(ClientError::InvalidRequest(format!(
                    "`temperature` must be finite and >= 0.0 (got {temp})"
                )));
            }
        }
        if let Some(0) = self.top_k {
            return Err(ClientError::InvalidRequest(
                "`top_k` must be >= 1".to_string(),
            ));
        }
        if let Some(top_p) = self.top_p {
            if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
                return Err(ClientError::InvalidRequest(format!(
                    "`top_p` must be in (0.0, 1.0] (got {top_p})"
                )));
            }
        }
        if let Some(rp) = self.repetition_penalty {
            if !rp.is_finite() || rp < 1.0 {
                return Err(ClientError::InvalidRequest(format!(
                    "`repetition_penalty` must be finite and >= 1.0 (got {rp})"
                )));
            }
        }
        if let Some(0) = self.no_repeat_ngram_size {
            return Err(ClientError::InvalidRequest(
                "`no_repeat_ngram_size` must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Typed SSE event emitted by `POST /v1/sessions/{id}/stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Emitted per generated token (`event: token`).
    Token {
        token_id: u32,
        text: String,
        index: usize,
    },
    /// Terminal completion summary (`event: done`).
    Done {
        session_id: String,
        generated_tokens: usize,
        finish_reason: String,
        prompt_tokens: usize,
        prefill_used: bool,
    },
    /// Server-side stream error (`event: error`).
    Error { code: String, message: String },
}

#[derive(Debug, Deserialize)]
pub(crate) struct TokenEventPayload {
    pub token_id: u32,
    pub text: String,
    pub index: usize,
}

#[derive(Debug, Deserialize)]
pub(crate) struct DoneEventPayload {
    pub session_id: String,
    pub generated_tokens: usize,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub prefill_used: bool,
}

/// Response from `POST /v1/sessions/{id}/snapshot` and `POST /v1/sessions/{id}/rewind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotResponse {
    pub session_id: String,
    pub snapshot_id: u64,
    pub depth: usize,
    pub retained_snapshots: Vec<u64>,
}

/// Mutually-exclusive target for `POST /v1/sessions/{id}/rewind`.
///
/// Enforces at compile time that callers provide exactly one of `snapshot_id` or `turns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindTarget {
    /// Rewind to a specific retained snapshot ID.
    SnapshotId(u64),
    /// Rewind `turns` ancestors back from the current snapshot (`>= 1`).
    Turns(usize),
}

impl RewindTarget {
    /// Validates target invariants before performing network I/O.
    pub fn validate(&self) -> Result<(), ClientError> {
        if let Self::Turns(0) = self {
            return Err(ClientError::InvalidRequest(
                "`turns` must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Structured error envelope returned by `src/serve/server.py` on `4xx`/`5xx` and SSE `error`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerErrorEnvelope {
    pub error: ServerErrorDetail,
}

/// Inner error object of [`ServerErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerErrorDetail {
    pub code: String,
    pub message: String,
}
