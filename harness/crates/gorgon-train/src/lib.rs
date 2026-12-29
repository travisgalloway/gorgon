//! Local-first Rust training harness for Gorgon built on Burn + CubeCL.
//!
//! Shares `ModelConfig` with `gorgon-serve` via `gorgon-config` and zero-copy
//! shard/R2 I/O via `gorgon-io-core` while remaining strictly `unsafe_code = "forbid"`.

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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[cfg(feature = "cpu")]
    #[test]
    fn burn_autodiff_cpu_smoke() {
        use burn::backend::{Autodiff, NdArray};
        use burn::tensor::Tensor;

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let x = Tensor::<B, 1>::from_floats([2.0, -3.0, 4.0], &device).require_grad();
        let loss = (x.clone() * x.clone()).sum();
        let grads = loss.backward();
        let grad_x = x
            .grad(&grads)
            .expect("grad present")
            .into_data()
            .to_vec::<f32>()
            .expect("f32 grad");
        assert_eq!(grad_x, vec![4.0, -6.0, 8.0]);
    }

    #[test]
    fn loads_toy_config() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("repo root");
        let cfg = ModelConfig::from_file(&repo_root.join("config/toy.yaml")).unwrap();
        assert_eq!(cfg.d_model, 64);
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.vocab_size, 256);
    }
}
