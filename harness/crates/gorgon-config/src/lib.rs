//! Shared Gorgon model architecture configuration (`config/*.yaml` and `<weights>.config.json`).
//!
//! Mirrors `src/model/blocks.py::MambaConfig` plus the `quant` and `engram_int8`
//! sidecar blocks emitted by `src/train/checkpoint.py::save_weights`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned when loading or validating a Gorgon `ModelConfig`.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("YAML error: {0}")]
    Yaml(#[from] yaml_serde::Error),

    #[error("invalid model config: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, ConfigError>;

/// `dt_rank` field in `MambaConfig`: either `"auto"` or a positive integer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DtRank {
    Auto(String),
    Fixed(usize),
}

impl Default for DtRank {
    fn default() -> Self {
        Self::Auto("auto".to_string())
    }
}

/// Per-row symmetric INT8 Engram table quantization metadata (`quant.engram_int8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EngramInt8Config {
    #[serde(default = "default_engram_int8_mode")]
    pub mode: String,
    #[serde(default = "default_scale_dtype")]
    pub scale_dtype: String,
    #[serde(default)]
    pub targets: Vec<String>,
}

fn default_engram_int8_mode() -> String {
    "rowwise_symmetric_int8".to_string()
}

fn default_scale_dtype() -> String {
    "float16".to_string()
}

/// Configuration for one auxiliary Decision Critic Head (`critic_heads.<name>`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CriticConfig {
    #[serde(default = "default_critic_primitive")]
    pub primitive: String,
    pub d_model: usize,
    #[serde(default = "default_critic_hidden_dim")]
    pub hidden_dim: usize,
    #[serde(default = "default_one_usize")]
    pub n_classes: usize,
    #[serde(default = "default_one")]
    pub temperature: f64,
    #[serde(default = "default_critic_loss_weight")]
    pub loss_weight: f64,
}

fn default_critic_primitive() -> String {
    "noul".to_string()
}
fn default_critic_hidden_dim() -> usize {
    128
}
fn default_one_usize() -> usize {
    1
}
fn default_critic_loss_weight() -> f64 {
    0.1
}

/// Optional `quant` block in `<weights>.config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct QuantConfig {
    #[serde(default = "default_quant_mode")]
    pub mode: String,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    /// Map of module path (e.g. `"layers.0.mixer.in_proj"`) to bit width (`2`, `4`, `8`).
    #[serde(default)]
    pub targets: BTreeMap<String, u8>,
    /// Optional per-row symmetric INT8 Engram table quantization metadata.
    #[serde(default)]
    pub engram_int8: Option<EngramInt8Config>,
}

fn default_quant_mode() -> String {
    "affine".to_string()
}

fn default_group_size() -> usize {
    64
}

/// Portable Gorgon architecture configuration loaded from `config/*.yaml` or `<weights>.config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub d_model: usize,
    pub n_layers: usize,
    #[serde(default = "default_d_state")]
    pub d_state: usize,
    #[serde(default = "default_expand")]
    pub expand: usize,
    #[serde(default = "default_d_conv")]
    pub d_conv: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default)]
    pub dt_rank: DtRank,

    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_seq_len")]
    pub seq_len: usize,
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
    #[serde(default = "default_precision")]
    pub precision: String,

    #[serde(default)]
    pub chunk_size: Option<usize>,

    // --- SSM dt_bias initialization (load-bearing) ---
    #[serde(default = "default_dt_min")]
    pub dt_min: f64,
    #[serde(default = "default_dt_max")]
    pub dt_max: f64,
    #[serde(default = "default_dt_init_floor")]
    pub dt_init_floor: f64,

    // --- Training / checkpointing flags ---
    #[serde(default)]
    pub grad_checkpoint: bool,

    // --- Hybrid attention ---
    #[serde(default)]
    pub attn_every: Option<usize>,
    #[serde(default)]
    pub attn_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub n_attn_heads: Option<usize>,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    #[serde(default)]
    pub attn_qk_norm: bool,
    #[serde(default)]
    pub attn_output_gate: bool,
    #[serde(default)]
    pub kv_cache_bits: Option<u8>,
    #[serde(default = "default_rope_base")]
    pub rope_base: f64,

    // --- Block composition & Block AttnRes ---
    #[serde(default = "default_block_mode")]
    pub block_mode: String,
    #[serde(default)]
    pub use_block_attn_res: bool,
    #[serde(default = "default_attn_res_block_size")]
    pub attn_res_block_size: usize,
    #[serde(default = "default_attn_res_granularity")]
    pub attn_res_granularity: String,

    // --- Sparse MoE + Stable LatentMoE ---
    #[serde(default)]
    pub moe_every: Option<usize>,
    #[serde(default)]
    pub n_experts: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub moe_d_ff: Option<usize>,
    #[serde(default)]
    pub moe_latent_dim: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: usize,

    // --- Long-context extension ---
    #[serde(default = "default_one")]
    pub long_ctx_factor: f64,

    // --- Multi-Token Prediction (Soft-MTP) ---
    #[serde(default)]
    pub mtp_depth: usize,
    #[serde(default = "default_mtp_loss_weight")]
    pub mtp_loss_weight: f64,
    #[serde(default)]
    pub mtp_soft_kl_weight: f64,

    // --- Auxiliary Decision Critic Heads ---
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub critic_heads: BTreeMap<String, CriticConfig>,

    // --- Engram conditional N-gram memory ---
    #[serde(default)]
    pub use_engram: bool,
    #[serde(default)]
    pub engram_layers: Option<Vec<usize>>,
    #[serde(default = "default_engram_orders")]
    pub engram_orders: Vec<usize>,
    #[serde(default = "default_engram_n_heads")]
    pub engram_n_heads: usize,
    #[serde(default = "default_engram_head_dim")]
    pub engram_head_dim: usize,
    #[serde(default = "default_engram_table_size")]
    pub engram_table_size: usize,
    #[serde(default = "default_engram_conv_width")]
    pub engram_conv_width: usize,

    // --- GDN-2 recurrent mixer ---
    #[serde(default = "default_recurrent_mixer")]
    pub recurrent_mixer: String,
    #[serde(default)]
    pub gdn_n_heads: Option<usize>,
    #[serde(default = "default_gdn_head_dim")]
    pub gdn_head_dim: usize,
    #[serde(default = "default_true")]
    pub gdn_use_rope_phase: bool,
    #[serde(default = "default_true")]
    pub gdn_use_trapezoidal: bool,
    #[serde(default = "default_gdn_conv_width")]
    pub gdn_conv_width: usize,

    // --- Quantization sidecar ---
    #[serde(default)]
    pub quant: Option<QuantConfig>,
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn default_d_state() -> usize {
    16
}
fn default_expand() -> usize {
    2
}
fn default_d_conv() -> usize {
    4
}
fn default_head_dim() -> usize {
    64
}
fn default_vocab_size() -> usize {
    49152
}
fn default_seq_len() -> usize {
    1024
}
fn default_true() -> bool {
    true
}
fn default_precision() -> String {
    "fp32".to_string()
}
fn default_dt_min() -> f64 {
    0.001
}
fn default_dt_max() -> f64 {
    0.1
}
fn default_dt_init_floor() -> f64 {
    0.0001
}
fn default_rope_base() -> f64 {
    10000.0
}
fn default_block_mode() -> String {
    "sequential".to_string()
}
fn default_attn_res_block_size() -> usize {
    4
}
fn default_attn_res_granularity() -> String {
    "layer".to_string()
}
fn default_top_k() -> usize {
    2
}
fn default_one() -> f64 {
    1.0
}
fn default_mtp_loss_weight() -> f64 {
    0.3
}
fn default_engram_orders() -> Vec<usize> {
    vec![2, 3]
}
fn default_engram_n_heads() -> usize {
    8
}
fn default_engram_head_dim() -> usize {
    32
}
fn default_engram_table_size() -> usize {
    262139
}
fn default_engram_conv_width() -> usize {
    4
}
fn default_recurrent_mixer() -> String {
    "mamba2".to_string()
}
fn default_gdn_head_dim() -> usize {
    64
}
fn default_gdn_conv_width() -> usize {
    4
}

impl ModelConfig {
    /// Load and validate a `.yaml`/`.yml` or `.json` model configuration file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("yaml" | "yml") => Self::from_yaml_file(path),
            _ => Self::from_json_file(path),
        }
    }

    /// Load and validate a `<weights>.config.json` file from disk.
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load and validate a `config/*.yaml` file from disk.
    pub fn from_yaml_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Self = yaml_serde::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolve the default sidecar path `<weights_path>.config.json`.
    pub fn sidecar_path_for(weights_path: &Path) -> PathBuf {
        let mut s = weights_path.as_os_str().to_os_string();
        s.push(".config.json");
        PathBuf::from(s)
    }

    pub fn d_inner(&self) -> usize {
        self.expand * self.d_model
    }

    pub fn n_heads(&self) -> usize {
        self.d_inner() / self.head_dim
    }

    pub fn dt_rank_resolved(&self) -> usize {
        match &self.dt_rank {
            DtRank::Auto(_) => self.d_model.div_ceil(16),
            DtRank::Fixed(v) => *v,
        }
    }

    pub fn chunk_size_resolved(&self) -> usize {
        self.chunk_size.unwrap_or(64)
    }

    pub fn n_attn_heads_resolved(&self) -> usize {
        self.n_attn_heads
            .unwrap_or_else(|| (self.d_model / 64).max(1))
    }

    pub fn n_kv_heads_resolved(&self) -> usize {
        self.n_kv_heads
            .unwrap_or_else(|| self.n_attn_heads_resolved())
    }

    pub fn attn_head_dim(&self) -> usize {
        self.d_model / self.n_attn_heads_resolved()
    }

    pub fn is_attention_layer(&self, i: usize) -> bool {
        if let Some(ref layers) = self.attn_layers {
            layers.contains(&i)
        } else if let Some(every) = self.attn_every {
            every > 0 && (i + 1).is_multiple_of(every)
        } else {
            false
        }
    }

    pub fn is_moe_layer(&self, i: usize) -> bool {
        if self.block_mode == "paired" {
            return i < self.n_layers;
        }
        if let Some(every) = self.moe_every {
            every > 0 && (i + 1).is_multiple_of(every) && !self.is_attention_layer(i)
        } else {
            false
        }
    }

    pub fn moe_d_ff_resolved(&self) -> usize {
        self.moe_d_ff.unwrap_or_else(|| self.d_inner())
    }

    pub fn moe_expert_dim(&self) -> usize {
        self.moe_latent_dim.unwrap_or(self.d_model)
    }

    pub fn is_engram_layer(&self, i: usize) -> bool {
        self.use_engram
            && self
                .engram_layers
                .as_ref()
                .is_some_and(|layers| layers.contains(&i))
    }

    pub fn engram_max_order(&self) -> usize {
        self.engram_orders.iter().copied().max().unwrap_or(0)
    }

    pub fn engram_n_tables(&self) -> usize {
        self.engram_orders.len() * self.engram_n_heads
    }

    pub fn engram_d_engram(&self) -> usize {
        self.engram_n_tables() * self.engram_head_dim
    }

    pub fn gdn_n_heads_resolved(&self) -> usize {
        self.gdn_n_heads
            .unwrap_or_else(|| (self.d_model / self.gdn_head_dim).max(1))
    }

    pub fn gdn_d_inner(&self) -> usize {
        self.gdn_n_heads_resolved() * self.gdn_head_dim
    }

    pub fn attn_res_n_reads(&self) -> usize {
        if !self.use_block_attn_res {
            return 0;
        }
        if self.attn_res_granularity == "sublayer" {
            2 * self.n_layers + 1
        } else {
            self.n_layers + 1
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_layers == 0 || self.vocab_size == 0 {
            return Err(ConfigError::Invalid(
                "d_model, n_layers, and vocab_size must be > 0".to_string(),
            ));
        }
        if self.expand == 0 || self.head_dim == 0 || !self.d_inner().is_multiple_of(self.head_dim) {
            return Err(ConfigError::Invalid(format!(
                "head_dim={} must divide d_inner={}",
                self.head_dim,
                self.d_inner()
            )));
        }
        if self.d_conv == 0 || self.d_state == 0 {
            return Err(ConfigError::Invalid(
                "d_conv and d_state must be > 0".to_string(),
            ));
        }
        if self.block_mode != "sequential" && self.block_mode != "paired" {
            return Err(ConfigError::Invalid(format!(
                "unsupported block_mode: {}",
                self.block_mode
            )));
        }
        if self.recurrent_mixer != "mamba2" && self.recurrent_mixer != "gdn2" {
            return Err(ConfigError::Invalid(format!(
                "unsupported recurrent_mixer: {}",
                self.recurrent_mixer
            )));
        }
        if self.dt_min <= 0.0 || self.dt_max < self.dt_min || self.dt_init_floor <= 0.0 {
            return Err(ConfigError::Invalid(format!(
                "dt_min ({}) > 0, dt_max ({}) >= dt_min, and dt_init_floor ({}) > 0 are required",
                self.dt_min, self.dt_max, self.dt_init_floor
            )));
        }
        if self.chunk_size == Some(0) {
            return Err(ConfigError::Invalid(
                "chunk_size must be > 0 when specified".to_string(),
            ));
        }
        match &self.dt_rank {
            DtRank::Auto(s) if s != "auto" => {
                return Err(ConfigError::Invalid(format!(
                    "unsupported dt_rank string '{s}' (expected \"auto\" or positive integer)"
                )));
            }
            DtRank::Fixed(0) => {
                return Err(ConfigError::Invalid(
                    "dt_rank must be > 0 when specified as an integer".to_string(),
                ));
            }
            _ => {}
        }
        if self.rope_base <= 0.0 || !self.rope_base.is_finite() {
            return Err(ConfigError::Invalid(format!(
                "rope_base must be finite and > 0, got {}",
                self.rope_base
            )));
        }
        if self.long_ctx_factor <= 0.0 || !self.long_ctx_factor.is_finite() {
            return Err(ConfigError::Invalid(format!(
                "long_ctx_factor must be finite and > 0, got {}",
                self.long_ctx_factor
            )));
        }
        let has_attn = (0..self.n_layers).any(|i| self.is_attention_layer(i));
        if has_attn {
            let nh = self.n_attn_heads_resolved();
            let nkv = self.n_kv_heads_resolved();
            if nh == 0 || !self.d_model.is_multiple_of(nh) {
                return Err(ConfigError::Invalid(format!(
                    "n_attn_heads={nh} must divide d_model={}",
                    self.d_model
                )));
            }
            if nkv == 0 || !nh.is_multiple_of(nkv) {
                return Err(ConfigError::Invalid(format!(
                    "n_kv_heads={nkv} must divide n_attn_heads={nh}"
                )));
            }
        }
        let has_moe = (0..self.n_layers).any(|i| self.is_moe_layer(i));
        if has_moe && (self.n_experts == 0 || self.top_k == 0 || self.top_k > self.n_experts) {
            return Err(ConfigError::Invalid(format!(
                "invalid MoE config: n_experts={}, top_k={}",
                self.n_experts, self.top_k
            )));
        }
        if self.use_engram {
            if self.engram_orders.is_empty() || self.engram_orders.iter().any(|&o| o < 2) {
                return Err(ConfigError::Invalid(
                    "engram_orders must be non-empty with all orders >= 2".to_string(),
                ));
            }
            if self.engram_table_size == 0 || self.engram_n_heads == 0 || self.engram_head_dim == 0
            {
                return Err(ConfigError::Invalid(
                    "engram_table_size, engram_n_heads, and engram_head_dim must be > 0"
                        .to_string(),
                ));
            }
            if let Some(ref elayers) = self.engram_layers {
                if let Some(&bad) = elayers.iter().find(|&&idx| idx >= self.n_layers) {
                    return Err(ConfigError::Invalid(format!(
                        "engram_layers index {bad} out of bounds for n_layers={}",
                        self.n_layers
                    )));
                }
            }
        }
        for (name, ccfg) in &self.critic_heads {
            if ccfg.d_model != self.d_model {
                return Err(ConfigError::Invalid(format!(
                    "critic head '{name}' d_model ({}) must match model d_model ({})",
                    ccfg.d_model, self.d_model
                )));
            }
            if ccfg.hidden_dim == 0 || ccfg.n_classes == 0 || ccfg.temperature <= 0.0 {
                return Err(ConfigError::Invalid(format!(
                    "critic head '{name}' requires hidden_dim > 0, n_classes > 0, temperature > 0"
                )));
            }
        }
        if self.use_block_attn_res {
            if self.attn_res_block_size == 0 {
                return Err(ConfigError::Invalid(
                    "attn_res_block_size must be > 0".to_string(),
                ));
            }
            if self.attn_res_granularity != "layer" && self.attn_res_granularity != "sublayer" {
                return Err(ConfigError::Invalid(format!(
                    "unsupported attn_res_granularity: {}",
                    self.attn_res_granularity
                )));
            }
        }
        if let Some(ref quant) = self.quant {
            if quant.group_size == 0 {
                return Err(ConfigError::Invalid(
                    "quant.group_size must be > 0".to_string(),
                ));
            }
            for (target, &bits) in &quant.targets {
                if !matches!(bits, 2 | 4 | 8) {
                    return Err(ConfigError::Invalid(format!(
                        "unsupported quant bit width {bits} for target '{target}' (expected 2, 4, or 8)"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trip_with_v2_and_quant_fields() {
        let raw = r#"{
            "d_model": 64,
            "n_layers": 4,
            "d_state": 16,
            "expand": 2,
            "d_conv": 4,
            "head_dim": 16,
            "dt_rank": "auto",
            "vocab_size": 256,
            "tie_embeddings": true,
            "block_mode": "paired",
            "attn_layers": [3],
            "n_attn_heads": 4,
            "n_kv_heads": 2,
            "attn_qk_norm": true,
            "attn_output_gate": true,
            "rope_base": 1000000.0,
            "n_experts": 4,
            "top_k": 2,
            "n_shared_experts": 1,
            "moe_latent_dim": 32,
            "use_engram": true,
            "engram_layers": [1],
            "engram_orders": [2, 3],
            "engram_n_heads": 4,
            "engram_head_dim": 8,
            "engram_table_size": 127,
            "use_block_attn_res": true,
            "attn_res_block_size": 2,
            "attn_res_granularity": "sublayer",
            "mtp_depth": 2,
            "recurrent_mixer": "gdn2",
            "gdn_head_dim": 16,
            "quant": {
                "mode": "affine",
                "group_size": 32,
                "targets": {"layers.0.mixer.in_proj": 4, "embedding": 8},
                "engram_int8": {
                    "mode": "rowwise_symmetric_int8",
                    "scale_dtype": "float16",
                    "targets": ["engram_blocks.0.engram_tables.0"]
                }
            },
            "stage_meta": {"stage": "sft", "sft_completed": true}
        }"#;
        let cfg: ModelConfig = serde_json::from_str(raw).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.d_inner(), 128);
        assert_eq!(cfg.n_heads(), 8);
        assert_eq!(cfg.dt_rank_resolved(), 4);
        assert!(cfg.is_attention_layer(3));
        assert!(!cfg.is_attention_layer(0));
        assert!(cfg.is_moe_layer(0));
        assert!(cfg.is_engram_layer(1));
        assert_eq!(cfg.moe_expert_dim(), 32);
        assert_eq!(cfg.attn_res_n_reads(), 9);
        assert_eq!(cfg.mtp_depth, 2);
        let q = cfg.quant.as_ref().unwrap();
        assert_eq!(q.group_size, 32);
        assert_eq!(q.targets.get("layers.0.mixer.in_proj"), Some(&4));
        assert_eq!(
            q.engram_int8.as_ref().unwrap().targets,
            vec!["engram_blocks.0.engram_tables.0".to_string()]
        );
    }

    #[test]
    fn loads_repo_yaml_configs() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("repo root");
        let toy = ModelConfig::from_file(&repo_root.join("config/toy.yaml")).unwrap();
        assert_eq!(toy.d_model, 64);
        assert_eq!(toy.n_layers, 2);
        assert_eq!(toy.vocab_size, 256);
        assert_eq!(toy.precision, "fp32");

        let v010 = ModelConfig::from_file(&repo_root.join("config/gorgon-0.1.0.yaml")).unwrap();
        assert_eq!(v010.d_model, 1536);
        assert_eq!(v010.n_layers, 28);
        assert_eq!(v010.block_mode, "paired");
        assert_eq!(v010.chunk_size_resolved(), 128);
        assert!(v010.use_engram);
        assert!(v010.use_block_attn_res);
    }

    #[test]
    fn config_rejects_invalid_head_dim() {
        let raw = r#"{"d_model": 32, "n_layers": 2, "head_dim": 48, "vocab_size": 64}"#;
        let cfg: ModelConfig = serde_json::from_str(raw).unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_rejects_malformed_quant_block() {
        let zero_gs = r#"{
            "d_model": 32, "n_layers": 2, "head_dim": 16, "vocab_size": 64,
            "quant": {"mode": "affine", "group_size": 0, "targets": {"layers.0.mixer.in_proj": 4}}
        }"#;
        let cfg_gs: ModelConfig = serde_json::from_str(zero_gs).unwrap();
        assert!(cfg_gs.validate().is_err());

        let zero_bits = r#"{
            "d_model": 32, "n_layers": 2, "head_dim": 16, "vocab_size": 64,
            "quant": {"mode": "affine", "group_size": 32, "targets": {"layers.0.mixer.in_proj": 0}}
        }"#;
        let cfg_bits: ModelConfig = serde_json::from_str(zero_bits).unwrap();
        assert!(cfg_bits.validate().is_err());

        let bad_bits = r#"{
            "d_model": 32, "n_layers": 2, "head_dim": 16, "vocab_size": 64,
            "quant": {"mode": "affine", "group_size": 32, "targets": {"layers.0.mixer.in_proj": 3}}
        }"#;
        let cfg_bad: ModelConfig = serde_json::from_str(bad_bits).unwrap();
        assert!(cfg_bad.validate().is_err());
    }

    #[test]
    fn config_deserializes_null_critic_heads_as_empty() {
        let raw = r#"{"d_model": 32, "n_layers": 2, "head_dim": 16, "vocab_size": 64, "critic_heads": null}"#;
        let cfg: ModelConfig = serde_json::from_str(raw).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.critic_heads.is_empty());
    }
}
