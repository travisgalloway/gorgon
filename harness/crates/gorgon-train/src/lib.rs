//! Local-first Rust training harness for Gorgon built on Burn + CubeCL.
//!
//! Shares `ModelConfig` with `gorgon-serve` via `gorgon-config` and zero-copy
//! shard/R2 I/O via `gorgon-io-core` while remaining strictly `unsafe_code = "forbid"`.

pub mod bench;
pub mod checkpoint;
pub mod conformance;
pub mod critics;
pub mod data;
pub mod dist;
pub mod engram;
pub mod hybrid;
pub mod kernels;
pub mod metrics;
pub mod model;
pub mod mtp;
pub mod muon;
pub mod optim;
pub mod posttrain;
pub mod smoke;

use thiserror::Error;

pub use gorgon_config::ModelConfig;

/// Top-level error type for `gorgon-train`.
#[derive(Debug, Error)]
pub enum TrainError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("config error: {0}")]
    Config(#[from] gorgon_config::ConfigError),

    #[error("shard/R2 I/O error: {0}")]
    Storage(#[from] gorgon_io_core::r2::IoError),

    #[error("invalid training configuration: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TrainError>;
