//! Pure-Rust Candle Gorgon 0.1.0 inference engine and minimal `Engine` trait.

pub mod attention;
pub mod burn_engine;
pub mod config;
pub mod engram;
pub mod gdn2;
pub mod mamba2;
pub mod model;
pub mod moe;
pub mod ops;
pub mod parity;
pub mod quant;

use candle_core::{DType, Tensor};

use crate::engine::attention::AttentionState;
use crate::engine::config::ModelConfig;
use crate::engine::engram::{EngramBlockState, EngramReplay};
use crate::engine::gdn2::{Gdn2Replay, Gdn2State};
use crate::engine::mamba2::{MambaReplay, MambaState};
use crate::error::{Result, ServeError};

pub use burn_engine::{BurnDevice, BurnEngineState, BurnGorgonEngine, BurnReplayBuffer};
pub use model::CandleGorgonEngine;
pub use quant::WeightPrecision;

/// Backend-agnostic fp32 logits buffer of logical shape `(1, seq_len, vocab_size)`
/// stored in row-major order.
#[derive(Debug, Clone)]
pub struct EngineLogits {
    pub data: Vec<f32>,
    pub seq_len: usize,
    pub vocab_size: usize,
}

impl EngineLogits {
    pub fn new(data: Vec<f32>, seq_len: usize, vocab_size: usize) -> Self {
        debug_assert_eq!(data.len(), seq_len * vocab_size);
        Self {
            data,
            seq_len,
            vocab_size,
        }
    }

    pub fn from_step_vec(data: Vec<f32>) -> Self {
        let vocab_size = data.len();
        Self {
            data,
            seq_len: 1,
            vocab_size,
        }
    }

    pub fn from_candle_2d(t: &Tensor) -> Result<Self> {
        let (b, v) = t.dims2()?;
        if b != 1 {
            return Err(ServeError::State(format!(
                "expected (1, V) step logits, got ({b}, {v})"
            )));
        }
        let data = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(Self {
            data,
            seq_len: 1,
            vocab_size: v,
        })
    }

    pub fn from_candle_3d(t: &Tensor) -> Result<Self> {
        let (b, l, v) = t.dims3()?;
        if b != 1 {
            return Err(ServeError::State(format!(
                "expected (1, L, V) sequence logits, got ({b}, {l}, {v})"
            )));
        }
        let data = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(Self {
            data,
            seq_len: l,
            vocab_size: v,
        })
    }

    pub fn row(&self, idx: usize) -> &[f32] {
        let start = idx * self.vocab_size;
        &self.data[start..start + self.vocab_size]
    }

    pub fn last_row(&self) -> &[f32] {
        if self.seq_len == 0 {
            &[]
        } else {
            self.row(self.seq_len - 1)
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

/// Per-layer recurrent/KV inference state.
#[derive(Debug, Clone)]
pub enum LayerState {
    Mamba2(MambaState),
    Gdn2(Gdn2State),
    Attention(AttentionState),
    Stateless,
}

/// Per-layer lightweight ReplaySSM buffer captured during `verify_block`.
#[derive(Debug, Clone)]
pub enum LayerReplay {
    Mamba2(MambaReplay),
    Gdn2(Gdn2Replay),
    Attention { pre_len: usize },
}

/// Complete mutable Candle inference state for one session.
#[derive(Debug, Clone)]
pub struct CandleEngineState {
    pub layer_states: Vec<LayerState>,
    pub engram_states: Vec<EngramBlockState>,
    pub engram_token_history: Vec<u32>,
    pub position: usize,
    pub last_trunk_hidden: Option<Tensor>,
}

/// Backend-agnostic mutable inference state for one session.
#[derive(Debug, Clone)]
pub enum EngineState {
    Candle(CandleEngineState),
    Burn(BurnEngineState),
}

impl EngineState {
    pub fn empty_candle() -> Self {
        Self::Candle(CandleEngineState {
            layer_states: Vec::new(),
            engram_states: Vec::new(),
            engram_token_history: Vec::new(),
            position: 0,
            last_trunk_hidden: None,
        })
    }

    pub fn as_candle(&self) -> Result<&CandleEngineState> {
        match self {
            Self::Candle(st) => Ok(st),
            Self::Burn(_) => Err(ServeError::State(
                "expected Candle EngineState, got Burn".to_string(),
            )),
        }
    }

    pub fn as_candle_mut(&mut self) -> Result<&mut CandleEngineState> {
        match self {
            Self::Candle(st) => Ok(st),
            Self::Burn(_) => Err(ServeError::State(
                "expected Candle EngineState, got Burn".to_string(),
            )),
        }
    }

    pub fn as_burn(&self) -> Result<&BurnEngineState> {
        match self {
            Self::Burn(st) => Ok(st),
            Self::Candle(_) => Err(ServeError::State(
                "expected Burn EngineState, got Candle".to_string(),
            )),
        }
    }

    pub fn as_burn_mut(&mut self) -> Result<&mut BurnEngineState> {
        match self {
            Self::Burn(st) => Ok(st),
            Self::Candle(_) => Err(ServeError::State(
                "expected Burn EngineState, got Candle".to_string(),
            )),
        }
    }

    pub fn position(&self) -> usize {
        match self {
            Self::Candle(st) => st.position,
            Self::Burn(st) => st.position,
        }
    }
}

/// Immutable turn-boundary snapshot stored in `PrefixStateCache`.
#[derive(Debug, Clone)]
pub struct StateSnapshot {
    pub state: EngineState,
}

/// Batched (`B = G`) inference state broadcast from a single `B = 1` prompt `StateSnapshot`.
#[derive(Debug, Clone)]
pub struct BatchedEngineState {
    pub batch_size: usize,
    pub layer_states: Vec<LayerState>,
    pub engram_states: Vec<EngramBlockState>,
    pub engram_token_histories: Vec<Vec<u32>>,
    pub position: usize,
}

impl BatchedEngineState {
    /// Broadcast/clone a single-sequence (`B = 1`) `EngineState` into `batch_size = G`
    /// independent decoding lanes.
    pub fn from_single(state: &EngineState, batch_size: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(ServeError::BadRequest(
                "batch_size must be >= 1".to_string(),
            ));
        }
        let state = state.as_candle()?;
        let mut layer_states = Vec::with_capacity(state.layer_states.len());
        for ls in &state.layer_states {
            let batched = match ls {
                LayerState::Mamba2(m) => LayerState::Mamba2(MambaState {
                    conv_state: m.conv_state.repeat((batch_size, 1, 1))?,
                    ssm_state: m.ssm_state.repeat((batch_size, 1, 1, 1))?,
                }),
                LayerState::Gdn2(g) => LayerState::Gdn2(Gdn2State {
                    conv_state: g.conv_state.repeat((batch_size, 1, 1))?,
                    s_state: g.s_state.repeat((batch_size, 1, 1, 1))?,
                    prev_v: g.prev_v.repeat((batch_size, 1, 1))?,
                    pos_offset: g.pos_offset,
                }),
                LayerState::Attention(a) => LayerState::Attention(AttentionState {
                    k_cache: match &a.k_cache {
                        Some(k) => Some(k.repeat((batch_size, 1, 1, 1))?),
                        None => None,
                    },
                    v_cache: match &a.v_cache {
                        Some(v) => Some(v.repeat((batch_size, 1, 1, 1))?),
                        None => None,
                    },
                }),
                LayerState::Stateless => LayerState::Stateless,
            };
            layer_states.push(batched);
        }

        let mut engram_states = Vec::with_capacity(state.engram_states.len());
        for es in &state.engram_states {
            let conv_state = match &es.conv_state {
                Some(c) => Some(c.repeat((batch_size, 1, 1))?),
                None => None,
            };
            engram_states.push(EngramBlockState { conv_state });
        }

        Ok(Self {
            batch_size,
            layer_states,
            engram_states,
            engram_token_histories: vec![state.engram_token_history.clone(); batch_size],
            position: state.position,
        })
    }
}

/// Request parameters for grouped RLVR rollout decoding (`B = G` from a single `B = 1` prefill).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RolloutGroupRequest {
    pub prompt_ids: Vec<u32>,
    pub group_size: usize,
    pub max_new_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub top_k: usize,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub eos_ids: Vec<u32>,
    #[serde(default)]
    pub seeds: Vec<u64>,
    #[serde(default = "default_true")]
    pub return_logprobs: bool,
    #[serde(default)]
    pub return_routing: bool,
}

fn default_temperature() -> f32 {
    1.0
}

fn default_top_p() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Per-lane completion and log-probability telemetry from `rollout_group`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RolloutLaneOutput {
    pub token_ids: Vec<u32>,
    pub token_logps: Vec<f32>,
    pub seq_logp: f64,
    pub finish_reason: String,
}

/// Packed row-major `(n_layers, group_size, seq_len, top_k)` `u16` MoE routing telemetry for R3.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RolloutRoutingCapture {
    pub n_layers: usize,
    pub group_size: usize,
    pub seq_len: usize,
    pub top_k: usize,
    pub data: Vec<u16>,
}

/// Full output of a grouped RLVR rollout decoding pass.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RolloutGroupOutput {
    pub lanes: Vec<RolloutLaneOutput>,
    pub prompt_prefill_count: usize,
    pub routing: Option<RolloutRoutingCapture>,
}

/// Candle ReplaySSM buffer captured across all layers during a `verify_block` call.
#[derive(Debug, Clone)]
pub struct CandleReplayBuffer {
    pub pre_position: usize,
    pub tokens: Vec<u32>,
    pub pre_engram_history: Vec<u32>,
    pub layer_replays: Vec<Option<LayerReplay>>,
    pub engram_replays: Vec<Option<EngramReplay>>,
    pub pre_last_trunk_hidden: Option<Tensor>,
    pub trunk_hiddens: Option<Tensor>,
}

/// Backend-agnostic ReplaySSM buffer captured during a `verify_block` call.
#[derive(Debug, Clone)]
pub enum ReplayBuffer {
    Candle(CandleReplayBuffer),
    Burn(BurnReplayBuffer),
}

impl ReplayBuffer {
    pub fn as_candle(&self) -> Result<&CandleReplayBuffer> {
        match self {
            Self::Candle(buf) => Ok(buf),
            Self::Burn(_) => Err(ServeError::State(
                "expected Candle ReplayBuffer, got Burn".to_string(),
            )),
        }
    }

    pub fn as_burn(&self) -> Result<&BurnReplayBuffer> {
        match self {
            Self::Burn(buf) => Ok(buf),
            Self::Candle(_) => Err(ServeError::State(
                "expected Burn ReplayBuffer, got Candle".to_string(),
            )),
        }
    }
}

/// Result of a batched `verify_block` forward pass.
#[derive(Debug, Clone)]
pub struct VerifyBlockOutput {
    /// Logits of logical shape `(1, M, vocab_size)` for the `M = K + 1` input tokens.
    pub logits: EngineLogits,
    /// ReplaySSM rollback buffer.
    pub replay: ReplayBuffer,
    /// Maximum unique routed experts activated across any MoE layer in this block.
    pub max_active_experts: usize,
}

/// Result of a fast-path greedy batched `verify_block_greedy` forward pass.
#[derive(Debug, Clone)]
pub struct VerifyBlockGreedyOutput {
    /// Winning greedy argmax token ID for each of the `M = K + 1` input tokens.
    pub argmax_tokens: Vec<u32>,
    /// ReplaySSM rollback buffer.
    pub replay: ReplayBuffer,
    /// Maximum unique routed experts activated across any MoE layer in this block.
    pub max_active_experts: usize,
}

/// Deterministic greedy argmax matching GPU `argmax_f32_kernel`:
/// ignores NaN entries, breaks ties to the smallest index, and falls back to `0`
/// if the slice is empty or all-NaN.
pub(crate) fn greedy_argmax_f32(logits: &[f32]) -> u32 {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best_idx.is_none() || v > best_val {
            best_val = v;
            best_idx = Some(idx);
        }
    }
    best_idx.unwrap_or(0) as u32
}

/// Minimal `Engine` trait isolating tensor execution from HTTP, prefix cache, and scheduler layers.
pub trait Engine: Send {
    fn init_state(&self) -> Result<EngineState>;

    /// Full prompt prefill from zero state; returns `(EngineLogits (1, L, V), EngineState)`.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)>;

    /// Stateful suffix prefill from an existing `EngineState`; returns `EngineLogits (1, L, V)`.
    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> Result<EngineLogits>;

    /// Single-token incremental decode step; returns `EngineLogits (1, 1, V)`.
    fn step(&mut self, token: u32, state: &mut EngineState) -> Result<EngineLogits>;

    /// Fast-path greedy single-token decode step returning the argmax token ID directly
    /// (allowing GPU engines to run argmax on-device and read back 4 bytes instead of full logits).
    fn step_greedy(&mut self, token: u32, state: &mut EngineState) -> Result<u32> {
        let logits = self.step(token, state)?;
        Ok(greedy_argmax_f32(logits.last_row()))
    }

    /// Batched speculative verification (`M = K + 1` tokens) with optional `MoE-Spec` expert budget.
    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput>;

    /// Fast-path greedy batched speculative verification (`M = K + 1` tokens) returning the
    /// `M` argmax token IDs directly (allowing GPU engines to run batched argmax on-device
    /// and read back `4 * M` bytes instead of full `(M, vocab_size)` logits).
    fn verify_block_greedy(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockGreedyOutput> {
        let vout = self.verify_block(tokens, state, moe_budget)?;
        let m = tokens.len();
        let mut argmax_tokens = Vec::with_capacity(m);
        for i in 0..m {
            argmax_tokens.push(greedy_argmax_f32(vout.logits.row(i)));
        }
        Ok(VerifyBlockGreedyOutput {
            argmax_tokens,
            replay: vout.replay,
            max_active_experts: vout.max_active_experts,
        })
    }

    /// Commit strictly the first `accepted` tokens (`0 <= accepted <= M`) using ReplaySSM rollback.
    fn commit_verify_block(
        &self,
        state: &mut EngineState,
        replay: &ReplayBuffer,
        accepted: usize,
    ) -> Result<()>;

    /// Optional Soft-MTP sequential draft proposal (returns empty vec when `mtp_depth == 0`).
    fn draft_mtp(&self, state: &EngineState, last_token: u32, max_k: usize) -> Result<Vec<u32>>;

    /// Capture an immutable `StateSnapshot` at a turn boundary.
    fn snapshot(&self, state: &EngineState) -> StateSnapshot;

    /// Restore a mutable `EngineState` from a `StateSnapshot`.
    fn restore(&self, snapshot: &StateSnapshot) -> EngineState;

    fn config(&self) -> &ModelConfig;

    fn vocab_size(&self) -> usize;
}
