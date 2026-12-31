//! Error types for `gorgon-serve`.

use thiserror::Error;

/// Top-level error type for the `gorgon-serve` crate.
#[derive(Debug, Error)]
pub enum ServeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),

    #[error("candle tensor error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("invalid model config: {0}")]
    Config(String),

    #[error("missing weight tensor: {0}")]
    MissingWeight(String),

    #[error("invalid weight shape or dtype for {name}: {detail}")]
    InvalidWeight { name: String, detail: String },

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid request: {0}")]
    BadRequest(String),

    #[error("engine state error: {0}")]
    State(String),

    #[error("scheduler closed")]
    SchedulerClosed,
}

impl From<gorgon_config::ConfigError> for ServeError {
    fn from(err: gorgon_config::ConfigError) -> Self {
        match err {
            gorgon_config::ConfigError::Io(e) => Self::Io(e),
            gorgon_config::ConfigError::Json(e) => Self::Json(e),
            gorgon_config::ConfigError::Yaml(e) => Self::Config(e.to_string()),
            gorgon_config::ConfigError::Invalid(msg) => Self::Config(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, ServeError>;
