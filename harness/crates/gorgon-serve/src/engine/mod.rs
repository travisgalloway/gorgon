//! Pure-Rust Candle Gorgon v2 inference engine and minimal `Engine` trait.

pub mod attention;
pub mod config;
pub mod engram;
pub mod gdn2;
pub mod mamba2;
pub mod model;
pub mod moe;
pub mod ops;
pub mod parity;
pub mod quant;

use candle_core::Tensor;

use crate::engine::attention::AttentionState;
use crate::engine::config::ModelConfig;
use crate::engine::engram::{EngramBlockState, EngramReplay};
use crate::engine::gdn2::{Gdn2Replay, Gdn2State};
use crate::engine::mamba2::{MambaReplay, MambaState};
use crate::error::Result;

pub use model::CandleGorgonEngine;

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

/// Complete mutable inference state for one session.
#[derive(Debug, Clone)]
pub struct EngineState {
    pub layer_states: Vec<LayerState>,
    pub engram_states: Vec<EngramBlockState>,
    pub engram_token_history: Vec<u32>,
    pub position: usize,
    pub last_trunk_hidden: Option<Tensor>,
}

/// Immutable turn-boundary snapshot stored in `PrefixStateCache`.
#[derive(Debug, Clone)]
pub struct StateSnapshot {
    pub state: EngineState,
}

/// ReplaySSM buffer captured across all layers during a `verify_block` call.
#[derive(Debug, Clone)]
pub struct ReplayBuffer {
    pub pre_position: usize,
    pub tokens: Vec<u32>,
    pub pre_engram_history: Vec<u32>,
    pub layer_replays: Vec<Option<LayerReplay>>,
    pub engram_replays: Vec<Option<EngramReplay>>,
    pub pre_last_trunk_hidden: Option<Tensor>,
    pub trunk_hiddens: Option<Tensor>,
}

/// Result of a batched `verify_block` forward pass.
#[derive(Debug, Clone)]
pub struct VerifyBlockOutput {
    /// Logits of shape `(1, M, vocab_size)` for the `M = K + 1` input tokens.
    pub logits: Tensor,
    /// ReplaySSM rollback buffer.
    pub replay: ReplayBuffer,
    /// Maximum unique routed experts activated across any MoE layer in this block.
    pub max_active_experts: usize,
}

/// Minimal `Engine` trait isolating tensor execution from HTTP, prefix cache, and scheduler layers.
pub trait Engine: Send {
    fn init_state(&self) -> Result<EngineState>;

    /// Full prompt prefill from zero state; returns `(logits (1, L, V), EngineState)`.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(Tensor, EngineState)>;

    /// Stateful suffix prefill from an existing `EngineState`; returns `logits (1, L, V)`.
    fn prefill_with_state(&mut self, tokens: &[u32], state: &mut EngineState) -> Result<Tensor>;

    /// Single-token incremental decode step; returns `logits (1, V)`.
    fn step(&mut self, token: u32, state: &mut EngineState) -> Result<Tensor>;

    /// Batched speculative verification (`M = K + 1` tokens) with optional `MoE-Spec` expert budget.
    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput>;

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
