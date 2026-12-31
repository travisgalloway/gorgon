//! Full `BurnGorgonEngine` implementing the backend-agnostic `Engine` trait for CPU, Metal, and CUDA.

use std::collections::HashMap;
use std::path::Path;

use gorgon_kernels::common::rms_norm_cpu;

use crate::engine::burn_engine::attention::{BurnAttentionState, CpuAttentionBlock};
use crate::engine::burn_engine::engram::{
    compute_engram_indices, BurnEngramReplay, BurnEngramState, CpuEngramBlock,
};
use crate::engine::burn_engine::gdn2::{BurnGdn2Replay, BurnGdn2State, CpuGdn2Block};
use crate::engine::burn_engine::mamba2::{BurnMambaReplay, CpuMambaBlock, HostMambaState};
use crate::engine::burn_engine::moe::CpuMoEBlock;
use crate::engine::burn_engine::quant::{
    BurnDevice, BurnEmbedding, BurnWeightStore, CpuLinear, WeightPrecision,
};
use crate::engine::config::ModelConfig;
use crate::engine::{
    Engine, EngineLogits, EngineState, ReplayBuffer, RolloutGroupOutput, RolloutGroupRequest,
    RolloutLaneOutput, RolloutRoutingCapture, StateSnapshot, VerifyBlockGreedyOutput,
    VerifyBlockOutput,
};
use crate::error::{Result, ServeError};
use crate::prefix_cache::PrefixStateCache;

type RoutingStep = Vec<Vec<u16>>;
type SeqRunOutput = (
    EngineLogits,
    Option<BurnReplayBuffer>,
    usize,
    Vec<RoutingStep>,
);

/// Per-layer mutable state for `BurnGorgonEngine`.
pub enum BurnLayerState {
    Mamba2Host(HostMambaState),
    #[cfg(feature = "burn-metal")]
    Mamba2Metal(
        Box<
            crate::engine::burn_engine::mamba2::gpu::GpuMambaState<
                burn::backend::wgpu::WgpuRuntime,
            >,
        >,
    ),
    #[cfg(feature = "burn-cuda")]
    Mamba2Cuda(
        Box<
            crate::engine::burn_engine::mamba2::gpu::GpuMambaState<
                burn::backend::cuda::CudaRuntime,
            >,
        >,
    ),
    Gdn2(BurnGdn2State),
    Attention(BurnAttentionState),
    #[cfg(feature = "burn-metal")]
    AttentionMetal(
        Box<
            crate::engine::burn_engine::attention::gpu::GpuAttentionState<
                burn::backend::wgpu::WgpuRuntime,
            >,
        >,
    ),
    #[cfg(feature = "burn-cuda")]
    AttentionCuda(
        Box<
            crate::engine::burn_engine::attention::gpu::GpuAttentionState<
                burn::backend::cuda::CudaRuntime,
            >,
        >,
    ),
    Stateless,
}

impl std::fmt::Debug for BurnLayerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mamba2Host(_) => f.write_str("BurnLayerState::Mamba2Host(..)"),
            #[cfg(feature = "burn-metal")]
            Self::Mamba2Metal(_) => f.write_str("BurnLayerState::Mamba2Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Mamba2Cuda(_) => f.write_str("BurnLayerState::Mamba2Cuda(..)"),
            Self::Gdn2(s) => f
                .debug_tuple("BurnLayerState::Gdn2")
                .field(&s.pos_offset)
                .finish(),
            Self::Attention(s) => f
                .debug_tuple("BurnLayerState::Attention")
                .field(&s.seq_len)
                .finish(),
            #[cfg(feature = "burn-metal")]
            Self::AttentionMetal(s) => f
                .debug_tuple("BurnLayerState::AttentionMetal")
                .field(&s.seq_len)
                .finish(),
            #[cfg(feature = "burn-cuda")]
            Self::AttentionCuda(s) => f
                .debug_tuple("BurnLayerState::AttentionCuda")
                .field(&s.seq_len)
                .finish(),
            Self::Stateless => f.write_str("BurnLayerState::Stateless"),
        }
    }
}

impl Clone for BurnLayerState {
    fn clone(&self) -> Self {
        match self {
            Self::Mamba2Host(s) => Self::Mamba2Host(s.clone()),
            #[cfg(feature = "burn-metal")]
            Self::Mamba2Metal(s) => Self::Mamba2Metal(Box::new(s.deep_clone())),
            #[cfg(feature = "burn-cuda")]
            Self::Mamba2Cuda(s) => Self::Mamba2Cuda(Box::new(s.deep_clone())),
            Self::Gdn2(s) => Self::Gdn2(s.clone()),
            Self::Attention(s) => Self::Attention(s.clone()),
            #[cfg(feature = "burn-metal")]
            Self::AttentionMetal(s) => Self::AttentionMetal(Box::new(s.deep_clone())),
            #[cfg(feature = "burn-cuda")]
            Self::AttentionCuda(s) => Self::AttentionCuda(Box::new(s.deep_clone())),
            Self::Stateless => Self::Stateless,
        }
    }
}

impl BurnLayerState {
    /// Convert any GPU-resident Mamba-2 or Attention state to host `Vec<f32>` for lightweight immutable snapshots.
    pub fn to_host_snapshot(&self) -> Result<Self> {
        match self {
            #[cfg(feature = "burn-metal")]
            Self::Mamba2Metal(s) => Ok(Self::Mamba2Host(s.to_host()?)),
            #[cfg(feature = "burn-cuda")]
            Self::Mamba2Cuda(s) => Ok(Self::Mamba2Host(s.to_host()?)),
            #[cfg(feature = "burn-metal")]
            Self::AttentionMetal(s) => Ok(Self::Attention(s.to_host()?)),
            #[cfg(feature = "burn-cuda")]
            Self::AttentionCuda(s) => Ok(Self::Attention(s.to_host()?)),
            other => Ok(other.clone()),
        }
    }
}

/// Per-Engram-block mutable state (host `Vec<f32>` or GPU-resident CubeTensor).
pub enum BurnEngramSlotState {
    Host(BurnEngramState),
    #[cfg(feature = "burn-metal")]
    Metal(
        Box<
            crate::engine::burn_engine::engram::gpu::GpuEngramState<
                burn::backend::wgpu::WgpuRuntime,
            >,
        >,
    ),
    #[cfg(feature = "burn-cuda")]
    Cuda(
        Box<
            crate::engine::burn_engine::engram::gpu::GpuEngramState<
                burn::backend::cuda::CudaRuntime,
            >,
        >,
    ),
}

impl std::fmt::Debug for BurnEngramSlotState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(s) => f.debug_tuple("BurnEngramSlotState::Host").field(s).finish(),
            #[cfg(feature = "burn-metal")]
            Self::Metal(_) => f.write_str("BurnEngramSlotState::Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(_) => f.write_str("BurnEngramSlotState::Cuda(..)"),
        }
    }
}

impl Clone for BurnEngramSlotState {
    fn clone(&self) -> Self {
        match self {
            Self::Host(s) => Self::Host(s.clone()),
            #[cfg(feature = "burn-metal")]
            Self::Metal(s) => Self::Metal(Box::new(s.deep_clone())),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(s) => Self::Cuda(Box::new(s.deep_clone())),
        }
    }
}

impl BurnEngramSlotState {
    pub fn to_host_snapshot(&self) -> Result<Self> {
        match self {
            #[cfg(feature = "burn-metal")]
            Self::Metal(s) => Ok(Self::Host(s.to_host()?)),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(s) => Ok(Self::Host(s.to_host()?)),
            other => Ok(other.clone()),
        }
    }

    pub fn as_host_mut(&mut self) -> Result<&mut BurnEngramState> {
        match self {
            Self::Host(s) => Ok(s),
            #[allow(unreachable_patterns)]
            _ => Err(ServeError::State(
                "expected host BurnEngramSlotState for CPU model".to_string(),
            )),
        }
    }
}

/// Trunk hidden state `[d_model]` kept on host (CPU) or GPU (Metal / CUDA) for Soft-MTP drafting.
pub enum BurnLastTrunkHidden {
    Host(Vec<f32>),
    #[cfg(feature = "burn-metal")]
    Metal(Box<burn_cubecl::tensor::CubeTensor<burn::backend::wgpu::WgpuRuntime>>),
    #[cfg(feature = "burn-cuda")]
    Cuda(Box<burn_cubecl::tensor::CubeTensor<burn::backend::cuda::CudaRuntime>>),
}

impl std::fmt::Debug for BurnLastTrunkHidden {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(v) => f
                .debug_tuple("BurnLastTrunkHidden::Host")
                .field(&v.len())
                .finish(),
            #[cfg(feature = "burn-metal")]
            Self::Metal(_) => f.write_str("BurnLastTrunkHidden::Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(_) => f.write_str("BurnLastTrunkHidden::Cuda(..)"),
        }
    }
}

impl Clone for BurnLastTrunkHidden {
    fn clone(&self) -> Self {
        match self {
            Self::Host(v) => Self::Host(v.clone()),
            #[cfg(feature = "burn-metal")]
            Self::Metal(ct) => Self::Metal(ct.clone()),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(ct) => Self::Cuda(ct.clone()),
        }
    }
}

impl BurnLastTrunkHidden {
    /// Convert any GPU-resident trunk hidden state to a host `Vec<f32>` for immutable snapshots.
    pub fn to_host_snapshot(&self, #[allow(unused_variables)] d_model: usize) -> Result<Self> {
        match self {
            Self::Host(v) => Ok(Self::Host(v.clone())),
            #[cfg(feature = "burn-metal")]
            Self::Metal(ct) => Ok(Self::Host(
                crate::engine::burn_engine::quant::gpu::read_f32(ct, d_model)?,
            )),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(ct) => Ok(Self::Host(
                crate::engine::burn_engine::quant::gpu::read_f32(ct, d_model)?,
            )),
        }
    }

    pub fn as_host(&self) -> Option<&[f32]> {
        match self {
            Self::Host(v) => Some(v.as_slice()),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

/// Captured per-token trunk hidden states `[M, d_model]` for ReplaySSM rollback with Soft-MTP.
pub enum BurnTrunkHiddensReplay {
    Host(Vec<Vec<f32>>),
    #[cfg(feature = "burn-metal")]
    Metal(Box<burn_cubecl::tensor::CubeTensor<burn::backend::wgpu::WgpuRuntime>>),
    #[cfg(feature = "burn-cuda")]
    Cuda(Box<burn_cubecl::tensor::CubeTensor<burn::backend::cuda::CudaRuntime>>),
}

impl std::fmt::Debug for BurnTrunkHiddensReplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(v) => f
                .debug_tuple("BurnTrunkHiddensReplay::Host")
                .field(&v.len())
                .finish(),
            #[cfg(feature = "burn-metal")]
            Self::Metal(_) => f.write_str("BurnTrunkHiddensReplay::Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(_) => f.write_str("BurnTrunkHiddensReplay::Cuda(..)"),
        }
    }
}

impl Clone for BurnTrunkHiddensReplay {
    fn clone(&self) -> Self {
        match self {
            Self::Host(v) => Self::Host(v.clone()),
            #[cfg(feature = "burn-metal")]
            Self::Metal(ct) => Self::Metal(ct.clone()),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(ct) => Self::Cuda(ct.clone()),
        }
    }
}

/// Complete mutable Burn inference state for one session.
#[derive(Debug, Clone)]
pub struct BurnEngineState {
    pub layer_states: Vec<BurnLayerState>,
    pub engram_states: Vec<BurnEngramSlotState>,
    pub engram_token_history: Vec<u32>,
    pub position: usize,
    pub last_trunk_hidden: Option<BurnLastTrunkHidden>,
}

/// Per-layer ReplaySSM buffer for `BurnGorgonEngine`.
pub enum BurnLayerReplay {
    Mamba2(BurnMambaReplay),
    #[cfg(feature = "burn-metal")]
    Mamba2Metal(
        Box<
            crate::engine::burn_engine::mamba2::gpu::GpuMambaReplay<
                burn::backend::wgpu::WgpuRuntime,
            >,
        >,
    ),
    #[cfg(feature = "burn-cuda")]
    Mamba2Cuda(
        Box<
            crate::engine::burn_engine::mamba2::gpu::GpuMambaReplay<
                burn::backend::cuda::CudaRuntime,
            >,
        >,
    ),
    Gdn2(BurnGdn2Replay),
    Attention {
        pre_len: usize,
    },
}

impl std::fmt::Debug for BurnLayerReplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mamba2(_) => f.write_str("BurnLayerReplay::Mamba2(..)"),
            #[cfg(feature = "burn-metal")]
            Self::Mamba2Metal(_) => f.write_str("BurnLayerReplay::Mamba2Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Mamba2Cuda(_) => f.write_str("BurnLayerReplay::Mamba2Cuda(..)"),
            Self::Gdn2(_) => f.write_str("BurnLayerReplay::Gdn2(..)"),
            Self::Attention { pre_len } => f
                .debug_struct("BurnLayerReplay::Attention")
                .field("pre_len", pre_len)
                .finish(),
        }
    }
}

impl Clone for BurnLayerReplay {
    fn clone(&self) -> Self {
        match self {
            Self::Mamba2(r) => Self::Mamba2(r.clone()),
            #[cfg(feature = "burn-metal")]
            Self::Mamba2Metal(r) => Self::Mamba2Metal(r.clone()),
            #[cfg(feature = "burn-cuda")]
            Self::Mamba2Cuda(r) => Self::Mamba2Cuda(r.clone()),
            Self::Gdn2(r) => Self::Gdn2(r.clone()),
            Self::Attention { pre_len } => Self::Attention { pre_len: *pre_len },
        }
    }
}

/// GPU-resident Engram ReplaySSM slot for `BurnGorgonEngine`.
pub enum BurnEngramReplaySlot {
    #[cfg(feature = "burn-metal")]
    Metal(
        Box<
            crate::engine::burn_engine::engram::gpu::GpuEngramReplay<
                burn::backend::wgpu::WgpuRuntime,
            >,
        >,
    ),
    #[cfg(feature = "burn-cuda")]
    Cuda(
        Box<
            crate::engine::burn_engine::engram::gpu::GpuEngramReplay<
                burn::backend::cuda::CudaRuntime,
            >,
        >,
    ),
}

impl std::fmt::Debug for BurnEngramReplaySlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(feature = "burn-metal")]
            Self::Metal(_) => f.write_str("BurnEngramReplaySlot::Metal(..)"),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(_) => f.write_str("BurnEngramReplaySlot::Cuda(..)"),
            #[allow(unreachable_patterns)]
            _ => f.write_str("BurnEngramReplaySlot"),
        }
    }
}

impl Clone for BurnEngramReplaySlot {
    fn clone(&self) -> Self {
        match self {
            #[cfg(feature = "burn-metal")]
            Self::Metal(r) => Self::Metal(r.clone()),
            #[cfg(feature = "burn-cuda")]
            Self::Cuda(r) => Self::Cuda(r.clone()),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }
}

/// ReplaySSM buffer captured across all layers during `BurnGorgonEngine::verify_block`.
#[derive(Debug, Clone)]
pub struct BurnReplayBuffer {
    pub pre_position: usize,
    pub tokens: Vec<u32>,
    pub pre_engram_history: Vec<u32>,
    pub layer_replays: Vec<Option<BurnLayerReplay>>,
    pub engram_replays: Vec<Option<BurnEngramReplay>>,
    pub gpu_engram_replays: Vec<Option<BurnEngramReplaySlot>>,
    pub pre_last_trunk_hidden: Option<BurnLastTrunkHidden>,
    pub trunk_hiddens: BurnTrunkHiddensReplay,
}

/// Block Attention Residuals (#547) in pure fp32.
#[derive(Debug, Clone)]
pub struct BurnBlockAttnRes {
    pub key_norm_w: Vec<f32>,
    pub queries: Vec<Vec<f32>>,
    pub block_size: usize,
    pub sublayer_granularity: bool,
    pub d_model: usize,
}

impl BurnBlockAttnRes {
    pub fn load(store: &BurnWeightStore, config: &ModelConfig) -> Result<Self> {
        let key_norm_w = store.get_f32_vec("attn_res.key_norm.weight")?.0;
        let n_reads = config.attn_res_n_reads();
        let mut queries = Vec::with_capacity(n_reads);
        for i in 0..n_reads {
            queries.push(
                store
                    .get_f32_vec(&format!("attn_res.queries.{i}.weight"))?
                    .0,
            );
        }
        Ok(Self {
            key_norm_w,
            queries,
            block_size: config.attn_res_block_size,
            sublayer_granularity: config.attn_res_granularity == "sublayer",
            d_model: config.d_model,
        })
    }

    pub fn read(&self, read_idx: usize, bank: &[Vec<f32>], partial: Option<&[f32]>) -> Vec<f32> {
        let mut entries: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
        if let Some(p) = partial {
            entries.push(p);
        }
        let m = entries.len();
        let w = &self.queries[read_idx];
        let mut logits = Vec::with_capacity(m);
        let mut max_l = f32::NEG_INFINITY;
        for &v in &entries {
            let k = rms_norm_cpu(v, &self.key_norm_w, 1, self.d_model, 1e-5);
            let mut dot = 0.0_f32;
            for d in 0..self.d_model {
                dot += k[d] * w[d];
            }
            if dot > max_l {
                max_l = dot;
            }
            logits.push(dot);
        }
        let mut sum_e = 0.0_f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_e += *l;
        }
        let mut out = vec![0.0_f32; self.d_model];
        for (i, &v) in entries.iter().enumerate() {
            let a = logits[i] / sum_e;
            for d in 0..self.d_model {
                out[d] += a * v[d];
            }
        }
        out
    }
}

/// Optional Soft-MTP sequential draft head (`mtp_depth > 0`).
#[derive(Debug, Clone)]
pub struct BurnMtpBlock {
    pub norm_h_w: Vec<f32>,
    pub norm_e_w: Vec<f32>,
    pub proj: CpuLinear,
    pub layer: CpuMambaBlock,
    pub norm_f_w: Vec<f32>,
    pub d_model: usize,
}

impl BurnMtpBlock {
    pub fn load(store: &BurnWeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        Ok(Self {
            norm_h_w: store.get_f32_vec(&format!("{prefix}.norm_h.weight"))?.0,
            norm_e_w: store.get_f32_vec(&format!("{prefix}.norm_e.weight"))?.0,
            proj: store.get_linear_cpu(&format!("{prefix}.proj"), false)?,
            layer: CpuMambaBlock::load(store, &format!("{prefix}.layer"), config)?,
            norm_f_w: store.get_f32_vec(&format!("{prefix}.norm_f.weight"))?.0,
            d_model: config.d_model,
        })
    }

    pub fn step_draft(
        &self,
        h: &[f32],
        embed: &[f32],
        state: &mut HostMambaState,
        head: &CpuLinear,
    ) -> (Vec<f32>, Vec<f32>) {
        let hn = rms_norm_cpu(h, &self.norm_h_w, 1, self.d_model, 1e-5);
        let en = rms_norm_cpu(embed, &self.norm_e_w, 1, self.d_model, 1e-5);
        let mut he = Vec::with_capacity(2 * self.d_model);
        he.extend_from_slice(&hn);
        he.extend_from_slice(&en);
        let x = self.proj.gemv(&he);
        let out = self.layer.step(&x, state, false);
        let h_out = rms_norm_cpu(&out, &self.norm_f_w, 1, self.d_model, 1e-5);
        let logits = head.gemv(&h_out);
        (logits, h_out)
    }
}

#[derive(Debug, Clone)]
enum CpuMixerLayer {
    Mamba2(Box<CpuMambaBlock>),
    Gdn2(Box<CpuGdn2Block>),
    Attention(Box<CpuAttentionBlock>),
}

#[derive(Debug, Clone)]
enum CpuLayerBlock {
    Paired {
        mixer: Box<CpuMixerLayer>,
        moe: Box<CpuMoEBlock>,
    },
    Mixer(Box<CpuMixerLayer>),
    MoE(Box<CpuMoEBlock>),
}

/// Portable CPU Gorgon model using `gorgon-kernels` CPU primitives.
#[derive(Debug, Clone)]
struct CpuGorgonModel {
    config: ModelConfig,
    embedding: BurnEmbedding,
    layers: Vec<CpuLayerBlock>,
    engram_blocks: Vec<CpuEngramBlock>,
    engram_layer_map: HashMap<usize, usize>,
    attn_res: Option<BurnBlockAttnRes>,
    norm_f_w: Vec<f32>,
    lm_head: CpuLinear,
    mtp_blocks: Vec<BurnMtpBlock>,
}

impl CpuGorgonModel {
    fn load(config: ModelConfig, store: &BurnWeightStore) -> Result<Self> {
        config.validate()?;
        let embedding = store.get_embedding("embedding")?;
        let route_biases = store.get_route_biases()?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let prefix = format!("layers.{i}");
            let layer = if config.block_mode == "paired" {
                let mp = format!("{prefix}.mixer");
                let mixer = if config.is_attention_layer(i) {
                    CpuMixerLayer::Attention(Box::new(CpuAttentionBlock::load(
                        store, &mp, &config,
                    )?))
                } else if config.recurrent_mixer == "gdn2" {
                    CpuMixerLayer::Gdn2(Box::new(CpuGdn2Block::load(store, &mp, &config)?))
                } else {
                    CpuMixerLayer::Mamba2(Box::new(CpuMambaBlock::load(store, &mp, &config)?))
                };
                let moe = CpuMoEBlock::load(
                    store,
                    &format!("{prefix}.moe"),
                    &config,
                    route_biases.get(&i).cloned(),
                )?;
                CpuLayerBlock::Paired {
                    mixer: Box::new(mixer),
                    moe: Box::new(moe),
                }
            } else if config.is_attention_layer(i) {
                CpuLayerBlock::Mixer(Box::new(CpuMixerLayer::Attention(Box::new(
                    CpuAttentionBlock::load(store, &prefix, &config)?,
                ))))
            } else if config.is_moe_layer(i) {
                CpuLayerBlock::MoE(Box::new(CpuMoEBlock::load(
                    store,
                    &prefix,
                    &config,
                    route_biases.get(&i).cloned(),
                )?))
            } else if config.recurrent_mixer == "gdn2" {
                CpuLayerBlock::Mixer(Box::new(CpuMixerLayer::Gdn2(Box::new(CpuGdn2Block::load(
                    store, &prefix, &config,
                )?))))
            } else {
                CpuLayerBlock::Mixer(Box::new(CpuMixerLayer::Mamba2(Box::new(
                    CpuMambaBlock::load(store, &prefix, &config)?,
                ))))
            };
            layers.push(layer);
        }

        let mut engram_blocks = Vec::new();
        let mut engram_layer_map = HashMap::new();
        if config.use_engram {
            if let Some(ref elayers) = config.engram_layers {
                for (e_idx, &layer_idx) in elayers.iter().enumerate() {
                    engram_blocks.push(CpuEngramBlock::load(
                        store,
                        &format!("engram_blocks.{e_idx}"),
                        &config,
                    )?);
                    engram_layer_map.insert(layer_idx, e_idx);
                }
            }
        }

        let attn_res = if config.use_block_attn_res {
            Some(BurnBlockAttnRes::load(store, &config)?)
        } else {
            None
        };

        let norm_f_w = store.get_f32_vec("norm_f.weight")?.0;
        let lm_head = if config.tie_embeddings {
            embedding.to_cpu_linear()
        } else {
            store.get_linear_cpu("lm_head", false)?
        };

        let mut mtp_blocks = Vec::new();
        for k in 0..config.mtp_depth {
            let prefix = format!("mtp_blocks.{k}");
            if store.contains(&format!("{prefix}.norm_h.weight"))? {
                mtp_blocks.push(BurnMtpBlock::load(store, &prefix, &config)?);
            }
        }

        Ok(Self {
            config,
            embedding,
            layers,
            engram_blocks,
            engram_layer_map,
            attn_res,
            norm_f_w,
            lm_head,
            mtp_blocks,
        })
    }

    fn init_state(&self) -> BurnEngineState {
        let mut layer_states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ls = match layer {
                CpuLayerBlock::Paired { mixer, .. } | CpuLayerBlock::Mixer(mixer) => {
                    match mixer.as_ref() {
                        CpuMixerLayer::Mamba2(m) => BurnLayerState::Mamba2Host(m.init_state()),
                        CpuMixerLayer::Gdn2(g) => BurnLayerState::Gdn2(g.init_state()),
                        CpuMixerLayer::Attention(a) => BurnLayerState::Attention(a.init_state()),
                    }
                }
                CpuLayerBlock::MoE(_) => BurnLayerState::Stateless,
            };
            layer_states.push(ls);
        }
        let engram_states = self
            .engram_blocks
            .iter()
            .map(|eb| BurnEngramSlotState::Host(eb.init_state()))
            .collect();
        let hist_len = if self.config.use_engram {
            self.config.engram_max_order().saturating_sub(1)
        } else {
            0
        };
        BurnEngineState {
            layer_states,
            engram_states,
            engram_token_history: vec![0u32; hist_len],
            position: 0,
            last_trunk_hidden: None,
        }
    }

    fn step_mixer(
        mixer: &CpuMixerLayer,
        x: &[f32],
        ls: &mut BurnLayerState,
        return_delta: bool,
        replay_slot: Option<&mut Option<BurnLayerReplay>>,
    ) -> Result<Vec<f32>> {
        match (mixer, ls) {
            (CpuMixerLayer::Mamba2(m), BurnLayerState::Mamba2Host(st)) => {
                if let Some(slot) = replay_slot {
                    if slot.is_none() {
                        *slot = Some(BurnLayerReplay::Mamba2(BurnMambaReplay {
                            pre_state: st.clone(),
                            x_main_seq: Vec::new(),
                            xc_seq: Vec::new(),
                        }));
                    }
                    let (out, xm, xc) = m.step_with_trace(x, st, return_delta);
                    if let Some(BurnLayerReplay::Mamba2(rep)) = slot.as_mut() {
                        rep.x_main_seq.push(xm);
                        rep.xc_seq.push(xc);
                    }
                    Ok(out)
                } else {
                    Ok(m.step(x, st, return_delta))
                }
            }
            (CpuMixerLayer::Gdn2(g), BurnLayerState::Gdn2(st)) => {
                if let Some(slot) = replay_slot {
                    if slot.is_none() {
                        *slot = Some(BurnLayerReplay::Gdn2(BurnGdn2Replay {
                            pre_state: st.clone(),
                            x_seq: Vec::new(),
                        }));
                    }
                    if let Some(BurnLayerReplay::Gdn2(rep)) = slot.as_mut() {
                        rep.x_seq.push(x.to_vec());
                    }
                }
                Ok(g.step(x, st, return_delta))
            }
            (CpuMixerLayer::Attention(a), BurnLayerState::Attention(st)) => {
                if let Some(slot) = replay_slot {
                    if slot.is_none() {
                        *slot = Some(BurnLayerReplay::Attention {
                            pre_len: st.seq_len,
                        });
                    }
                }
                Ok(a.step(x, st, return_delta))
            }
            _ => Err(ServeError::State(
                "BurnLayerState variant mismatch in CpuGorgonModel::step_mixer".to_string(),
            )),
        }
    }

    fn step_one(
        &self,
        token: u32,
        state: &mut BurnEngineState,
        capture_routing: bool,
        mut layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
        mut engram_replays: Option<&mut Vec<Option<BurnEngramReplay>>>,
    ) -> Result<(Vec<f32>, Vec<f32>, RoutingStep)> {
        let h0 = self.embedding.lookup_row(token)?;
        let engram_indices = if self.config.use_engram && !self.engram_blocks.is_empty() {
            let (idx, new_hist) = compute_engram_indices(
                &[token],
                &state.engram_token_history,
                &self.config.engram_orders,
                self.config.engram_n_heads,
                self.config.engram_table_size,
            );
            state.engram_token_history = new_hist;
            Some(idx.into_iter().map(|v| v[0]).collect::<Vec<usize>>())
        } else {
            None
        };

        let mut captured_routing = Vec::new();
        let h_final = if let Some(ref ar) = self.attn_res {
            let mut bank: Vec<Vec<f32>> = vec![h0];
            let mut partial: Option<Vec<f32>> = None;
            if ar.sublayer_granularity {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_mix = ar.read(2 * i, &bank, partial.as_deref());
                    let mut e_delta: Option<Vec<f32>> = None;
                    if let (Some(ref indices), Some(&e_idx)) =
                        (&engram_indices, self.engram_layer_map.get(&i))
                    {
                        let es = state.engram_states[e_idx].as_host_mut()?;
                        if let Some(ref mut ereps) = engram_replays {
                            if ereps[e_idx].is_none() {
                                ereps[e_idx] = Some(BurnEngramReplay {
                                    pre_conv_state: es.conv_state.clone(),
                                    un_seq: Vec::new(),
                                });
                            }
                        }
                        let (ed, un_tr) =
                            self.engram_blocks[e_idx].step_with_trace(&h_mix, indices, es, true)?;
                        if let (Some(ref mut ereps), Some(un)) = (engram_replays.as_mut(), un_tr) {
                            if let Some(rep) = ereps[e_idx].as_mut() {
                                rep.un_seq.push(un);
                            }
                        }
                        for (hm, &ev) in h_mix.iter_mut().zip(ed.iter()) {
                            *hm += ev;
                        }
                        e_delta = Some(ed);
                    }
                    let CpuLayerBlock::Paired { mixer, moe } = layer else {
                        return Err(ServeError::Config(
                            "sublayer BlockAttnRes requires paired block_mode".to_string(),
                        ));
                    };
                    let mut d_mix = Self::step_mixer(
                        mixer,
                        &h_mix,
                        &mut state.layer_states[i],
                        true,
                        layer_replays.as_mut().map(|r| &mut r[i]),
                    )?;
                    if let Some(ed) = e_delta {
                        for (dm, &ev) in d_mix.iter_mut().zip(ed.iter()) {
                            *dm += ev;
                        }
                    }
                    partial = Some(match partial {
                        Some(mut p) => {
                            for (pv, &dv) in p.iter_mut().zip(d_mix.iter()) {
                                *pv += dv;
                            }
                            p
                        }
                        None => d_mix,
                    });

                    let h_moe = ar.read(2 * i + 1, &bank, partial.as_deref());
                    let (d_moe, route) = moe.step(&h_moe, true);
                    if capture_routing {
                        captured_routing.push(route);
                    }
                    let p = partial.as_mut().expect("partial");
                    for (pv, &dv) in p.iter_mut().zip(d_moe.iter()) {
                        *pv += dv;
                    }
                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(2 * self.layers.len(), &bank, partial.as_deref())
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_in = ar.read(i, &bank, partial.as_deref());
                    let mut e_delta: Option<Vec<f32>> = None;
                    if let (Some(ref indices), Some(&e_idx)) =
                        (&engram_indices, self.engram_layer_map.get(&i))
                    {
                        let es = state.engram_states[e_idx].as_host_mut()?;
                        if let Some(ref mut ereps) = engram_replays {
                            if ereps[e_idx].is_none() {
                                ereps[e_idx] = Some(BurnEngramReplay {
                                    pre_conv_state: es.conv_state.clone(),
                                    un_seq: Vec::new(),
                                });
                            }
                        }
                        let (ed, un_tr) =
                            self.engram_blocks[e_idx].step_with_trace(&h_in, indices, es, true)?;
                        if let (Some(ref mut ereps), Some(un)) = (engram_replays.as_mut(), un_tr) {
                            if let Some(rep) = ereps[e_idx].as_mut() {
                                rep.un_seq.push(un);
                            }
                        }
                        for (hi, &ev) in h_in.iter_mut().zip(ed.iter()) {
                            *hi += ev;
                        }
                        e_delta = Some(ed);
                    }
                    let mut delta = match layer {
                        CpuLayerBlock::Paired { mixer, moe } => {
                            let d_mix = Self::step_mixer(
                                mixer,
                                &h_in,
                                &mut state.layer_states[i],
                                true,
                                layer_replays.as_mut().map(|r| &mut r[i]),
                            )?;
                            let h_mid: Vec<f32> = h_in
                                .iter()
                                .zip(d_mix.iter())
                                .map(|(&a, &b)| a + b)
                                .collect();
                            let (d_moe, route) = moe.step(&h_mid, true);
                            if capture_routing {
                                captured_routing.push(route);
                            }
                            d_mix
                                .into_iter()
                                .zip(d_moe)
                                .map(|(a, b)| a + b)
                                .collect::<Vec<f32>>()
                        }
                        CpuLayerBlock::Mixer(mixer) => Self::step_mixer(
                            mixer,
                            &h_in,
                            &mut state.layer_states[i],
                            true,
                            layer_replays.as_mut().map(|r| &mut r[i]),
                        )?,
                        CpuLayerBlock::MoE(moe) => {
                            let (d_moe, route) = moe.step(&h_in, true);
                            if capture_routing {
                                captured_routing.push(route);
                            }
                            d_moe
                        }
                    };
                    if let Some(ed) = e_delta {
                        for (dv, &ev) in delta.iter_mut().zip(ed.iter()) {
                            *dv += ev;
                        }
                    }
                    partial = Some(match partial {
                        Some(mut p) => {
                            for (pv, &dv) in p.iter_mut().zip(delta.iter()) {
                                *pv += dv;
                            }
                            p
                        }
                        None => delta,
                    });
                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(self.layers.len(), &bank, partial.as_deref())
            }
        } else {
            let mut h = h0;
            for (i, layer) in self.layers.iter().enumerate() {
                if let (Some(ref indices), Some(&e_idx)) =
                    (&engram_indices, self.engram_layer_map.get(&i))
                {
                    let es = state.engram_states[e_idx].as_host_mut()?;
                    if let Some(ref mut ereps) = engram_replays {
                        if ereps[e_idx].is_none() {
                            ereps[e_idx] = Some(BurnEngramReplay {
                                pre_conv_state: es.conv_state.clone(),
                                un_seq: Vec::new(),
                            });
                        }
                    }
                    let (h_next, un_tr) =
                        self.engram_blocks[e_idx].step_with_trace(&h, indices, es, false)?;
                    if let (Some(ref mut ereps), Some(un)) = (engram_replays.as_mut(), un_tr) {
                        if let Some(rep) = ereps[e_idx].as_mut() {
                            rep.un_seq.push(un);
                        }
                    }
                    h = h_next;
                }
                h = match layer {
                    CpuLayerBlock::Paired { mixer, moe } => {
                        let h_mid = Self::step_mixer(
                            mixer,
                            &h,
                            &mut state.layer_states[i],
                            false,
                            layer_replays.as_mut().map(|r| &mut r[i]),
                        )?;
                        let (h_out, route) = moe.step(&h_mid, false);
                        if capture_routing {
                            captured_routing.push(route);
                        }
                        h_out
                    }
                    CpuLayerBlock::Mixer(mixer) => Self::step_mixer(
                        mixer,
                        &h,
                        &mut state.layer_states[i],
                        false,
                        layer_replays.as_mut().map(|r| &mut r[i]),
                    )?,
                    CpuLayerBlock::MoE(moe) => {
                        let (h_out, route) = moe.step(&h, false);
                        if capture_routing {
                            captured_routing.push(route);
                        }
                        h_out
                    }
                };
            }
            h
        };

        let normed = rms_norm_cpu(&h_final, &self.norm_f_w, 1, self.config.d_model, 1e-5);
        let logits = self.lm_head.gemv(&normed);
        state.last_trunk_hidden = Some(BurnLastTrunkHidden::Host(normed.clone()));
        state.position += 1;
        Ok((logits, normed, captured_routing))
    }

    /// Sequence forward with optional `MoE-Spec` budgeting and ReplaySSM capture.
    fn run_sequence(
        &self,
        tokens: &[u32],
        state: &mut BurnEngineState,
        moe_budget: Option<usize>,
        capture_replay: bool,
        capture_routing: bool,
    ) -> Result<SeqRunOutput> {
        if tokens.is_empty() {
            return Err(ServeError::BadRequest(
                "cannot run forward on empty token slice".to_string(),
            ));
        }
        let pre_position = state.position;
        let pre_engram_history = state.engram_token_history.clone();
        let pre_last_trunk_hidden = if capture_replay {
            state.last_trunk_hidden.clone()
        } else {
            None
        };

        // Fast token-by-token path when no MoE-Spec budget cap is active, or when BlockAttnRes is
        // enabled so cross-layer attention residual bank semantics are never bypassed (still
        // tracking `max_active_experts` when `capture_replay` is set).
        if moe_budget.is_none() || self.attn_res.is_some() {
            if let Some(budget) = moe_budget {
                tracing::debug!(
                    moe_budget = budget,
                    "BlockAttnRes active on CPU run_sequence; routing via BlockAttnRes-aware step_one path"
                );
            }
            let mut layer_replays = if capture_replay {
                Some(vec![None; self.layers.len()])
            } else {
                None
            };
            let mut engram_replays = if capture_replay {
                Some(vec![None; self.engram_blocks.len()])
            } else {
                None
            };
            let mut all_logits = Vec::with_capacity(tokens.len() * self.config.vocab_size);
            let mut trunk_hiddens = Vec::with_capacity(tokens.len());
            let mut per_layer_routing: Vec<Vec<Vec<u16>>> = Vec::new();

            for &tok in tokens {
                let (logits, normed, step_routes) = self.step_one(
                    tok,
                    state,
                    capture_routing || capture_replay,
                    layer_replays.as_mut(),
                    engram_replays.as_mut(),
                )?;
                all_logits.extend_from_slice(&logits);
                if capture_replay {
                    trunk_hiddens.push(normed);
                }
                if !step_routes.is_empty() {
                    if per_layer_routing.is_empty() {
                        per_layer_routing =
                            vec![Vec::with_capacity(tokens.len()); step_routes.len()];
                    }
                    for (m, r) in step_routes.into_iter().enumerate() {
                        per_layer_routing[m].push(r);
                    }
                }
            }

            let mut max_active = 0usize;
            if capture_replay {
                for layer_r in &per_layer_routing {
                    let unique: std::collections::HashSet<u16> =
                        layer_r.iter().flat_map(|v| v.iter().copied()).collect();
                    max_active = max_active.max(unique.len());
                }
            }

            let replay = if capture_replay {
                Some(BurnReplayBuffer {
                    pre_position,
                    tokens: tokens.to_vec(),
                    pre_engram_history,
                    layer_replays: layer_replays.unwrap_or_default(),
                    engram_replays: engram_replays.unwrap_or_default(),
                    gpu_engram_replays: Vec::new(),
                    pre_last_trunk_hidden,
                    trunk_hiddens: BurnTrunkHiddensReplay::Host(trunk_hiddens),
                })
            } else {
                None
            };
            return Ok((
                EngineLogits::new(all_logits, tokens.len(), self.config.vocab_size),
                replay,
                max_active,
                if capture_routing {
                    per_layer_routing
                } else {
                    Vec::new()
                },
            ));
        }

        // Layer-by-layer sequence path when `moe_budget` is active so cross-token MoE-Spec union
        // budgeting enforces the unique routed-expert cap across the full verified block.
        let l = tokens.len();
        let mut hs: Vec<Vec<f32>> = Vec::with_capacity(l);
        for &tok in tokens {
            hs.push(self.embedding.lookup_row(tok)?);
        }
        let engram_indices = if self.config.use_engram && !self.engram_blocks.is_empty() {
            let (idx, new_hist) = compute_engram_indices(
                tokens,
                &state.engram_token_history,
                &self.config.engram_orders,
                self.config.engram_n_heads,
                self.config.engram_table_size,
            );
            state.engram_token_history = new_hist;
            Some(idx)
        } else {
            None
        };

        let mut layer_replays: Vec<Option<BurnLayerReplay>> = vec![None; self.layers.len()];
        let mut engram_replays: Vec<Option<BurnEngramReplay>> =
            vec![None; self.engram_blocks.len()];
        let mut max_active = 0usize;
        let mut per_layer_routing: Vec<Vec<Vec<u16>>> = Vec::new();

        for (i, layer) in self.layers.iter().enumerate() {
            if let (Some(ref indices), Some(&e_idx)) =
                (&engram_indices, self.engram_layer_map.get(&i))
            {
                let es = state.engram_states[e_idx].as_host_mut()?;
                if capture_replay {
                    engram_replays[e_idx] = Some(BurnEngramReplay {
                        pre_conv_state: es.conv_state.clone(),
                        un_seq: Vec::with_capacity(l),
                    });
                }
                for (t, h_t) in hs.iter_mut().enumerate() {
                    let tok_idx: Vec<usize> = indices.iter().map(|row| row[t]).collect();
                    let (h_next, un_tr) =
                        self.engram_blocks[e_idx].step_with_trace(h_t, &tok_idx, es, false)?;
                    if let (true, Some(un)) = (capture_replay, un_tr) {
                        if let Some(rep) = engram_replays[e_idx].as_mut() {
                            rep.un_seq.push(un);
                        }
                    }
                    *h_t = h_next;
                }
            }

            match layer {
                CpuLayerBlock::Paired { mixer, moe } => {
                    for h_t in &mut hs {
                        *h_t = Self::step_mixer(
                            mixer,
                            h_t,
                            &mut state.layer_states[i],
                            false,
                            if capture_replay {
                                Some(&mut layer_replays[i])
                            } else {
                                None
                            },
                        )?;
                    }
                    let (next_hs, active, routes) =
                        moe.forward_seq_with_budget(&hs, false, moe_budget);
                    hs = next_hs;
                    max_active = max_active.max(active);
                    if capture_routing {
                        per_layer_routing.push(routes);
                    }
                }
                CpuLayerBlock::Mixer(mixer) => {
                    for h_t in &mut hs {
                        *h_t = Self::step_mixer(
                            mixer,
                            h_t,
                            &mut state.layer_states[i],
                            false,
                            if capture_replay {
                                Some(&mut layer_replays[i])
                            } else {
                                None
                            },
                        )?;
                    }
                }
                CpuLayerBlock::MoE(moe) => {
                    let (next_hs, active, routes) =
                        moe.forward_seq_with_budget(&hs, false, moe_budget);
                    hs = next_hs;
                    max_active = max_active.max(active);
                    if capture_routing {
                        per_layer_routing.push(routes);
                    }
                }
            }
        }

        let mut all_logits = Vec::with_capacity(l * self.config.vocab_size);
        let mut trunk_hiddens = Vec::with_capacity(l);
        for h_t in &hs {
            let normed = rms_norm_cpu(h_t, &self.norm_f_w, 1, self.config.d_model, 1e-5);
            all_logits.extend_from_slice(&self.lm_head.gemv(&normed));
            trunk_hiddens.push(normed);
        }
        state.last_trunk_hidden = trunk_hiddens.last().cloned().map(BurnLastTrunkHidden::Host);
        state.position += l;

        let replay = if capture_replay {
            Some(BurnReplayBuffer {
                pre_position,
                tokens: tokens.to_vec(),
                pre_engram_history,
                layer_replays,
                engram_replays,
                gpu_engram_replays: Vec::new(),
                pre_last_trunk_hidden,
                trunk_hiddens: BurnTrunkHiddensReplay::Host(trunk_hiddens),
            })
        } else {
            None
        };
        Ok((
            EngineLogits::new(all_logits, l, self.config.vocab_size),
            replay,
            max_active,
            per_layer_routing,
        ))
    }

    fn commit_verify_block(
        &self,
        state: &mut BurnEngineState,
        replay: &BurnReplayBuffer,
        accepted: usize,
    ) -> Result<()> {
        let m = replay.tokens.len();
        if accepted > m {
            return Err(ServeError::State(format!(
                "accepted={accepted} exceeds verified block len {m}"
            )));
        }
        if accepted == m {
            return Ok(());
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref rep) = replay.layer_replays[i] {
                match (layer, &mut state.layer_states[i], rep) {
                    (
                        CpuLayerBlock::Paired { mixer, .. } | CpuLayerBlock::Mixer(mixer),
                        BurnLayerState::Mamba2Host(st),
                        BurnLayerReplay::Mamba2(mrep),
                    ) => {
                        if let CpuMixerLayer::Mamba2(mb) = mixer.as_ref() {
                            *st = mb.rollback_state(mrep, accepted);
                        }
                    }
                    (
                        CpuLayerBlock::Paired { mixer, .. } | CpuLayerBlock::Mixer(mixer),
                        BurnLayerState::Gdn2(st),
                        BurnLayerReplay::Gdn2(grep),
                    ) => {
                        if let CpuMixerLayer::Gdn2(gb) = mixer.as_ref() {
                            *st = gb.rollback_state(grep, accepted);
                        }
                    }
                    (_, BurnLayerState::Attention(st), BurnLayerReplay::Attention { pre_len }) => {
                        st.truncate(pre_len + accepted);
                    }
                    _ => {}
                }
            }
        }
        if self.config.use_engram && !self.engram_blocks.is_empty() {
            for (e_idx, eb) in self.engram_blocks.iter().enumerate() {
                if let Some(ref rep) = replay.engram_replays[e_idx] {
                    state.engram_states[e_idx] =
                        BurnEngramSlotState::Host(eb.rollback_state(rep, accepted));
                }
            }
            if accepted == 0 {
                state.engram_token_history = replay.pre_engram_history.clone();
            } else {
                let (_, new_hist) = compute_engram_indices(
                    &replay.tokens[..accepted],
                    &replay.pre_engram_history,
                    &self.config.engram_orders,
                    self.config.engram_n_heads,
                    self.config.engram_table_size,
                );
                state.engram_token_history = new_hist;
            }
        }
        state.position = replay.pre_position + accepted;
        state.last_trunk_hidden = if accepted == 0 {
            replay.pre_last_trunk_hidden.clone()
        } else {
            match replay.trunk_hiddens {
                BurnTrunkHiddensReplay::Host(ref v) => {
                    v.get(accepted - 1).cloned().map(BurnLastTrunkHidden::Host)
                }
                #[allow(unreachable_patterns)]
                _ => None,
            }
        };
        Ok(())
    }

    fn draft_mtp(
        &self,
        state: &BurnEngineState,
        last_token: u32,
        max_k: usize,
    ) -> Result<Vec<u32>> {
        if self.mtp_blocks.is_empty() || max_k == 0 {
            return Ok(Vec::new());
        }
        let Some(h0) = state.last_trunk_hidden.as_ref().and_then(|h| h.as_host()) else {
            return Ok(Vec::new());
        };
        let depth = max_k.min(self.mtp_blocks.len());
        let mut h = h0.to_vec();
        let mut cur_tok = last_token;
        let mut drafts = Vec::with_capacity(depth);
        for mtp in self.mtp_blocks.iter().take(depth) {
            let emb = self.embedding.lookup_row(cur_tok)?;
            let mut m_state = mtp.layer.init_state();
            let (logits, h_next) = mtp.step_draft(&h, &emb, &mut m_state, &self.lm_head);
            let next_tok = crate::engine::greedy_argmax_f32(&logits);
            drafts.push(next_tok);
            cur_tok = next_tok;
            h = h_next;
        }
        Ok(drafts)
    }
}

/// GPU-accelerated Gorgon model generic over CubeCL `R: CubeRuntime` (Metal / CUDA).
#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
mod gpu_model {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use gorgon_kernels::common::gpu::{
        launch_argmax_f32, launch_argmax_f32_batch, launch_block_attn_res_read,
        launch_block_attn_res_read_batch, launch_block_attn_res_read_rms_norm, launch_rms_norm,
        launch_vec_add, launch_vec_add_inplace, launch_vec_copy_to_offset, launch_vec_slice_copy,
        launch_zero_f32,
    };

    use super::{
        BurnBlockAttnRes, BurnEngineState, BurnEngramReplaySlot, BurnEngramSlotState,
        BurnLastTrunkHidden, BurnLayerReplay, BurnLayerState, BurnReplayBuffer,
        BurnTrunkHiddensReplay, RoutingStep, SeqRunOutput,
    };
    use crate::engine::burn_engine::attention::gpu::{GpuAttentionBlock, GpuAttentionState};
    use crate::engine::burn_engine::engram::compute_engram_indices;
    use crate::engine::burn_engine::engram::gpu::{
        EngramGpuScratch, GpuEngramBlock, GpuEngramReplay, GpuEngramState,
    };
    use crate::engine::burn_engine::gdn2::{BurnGdn2Replay, CpuGdn2Block};
    use crate::engine::burn_engine::mamba2::gpu::{
        GpuMambaBlock, GpuMambaReplay, GpuMambaState, MambaGpuScratch,
    };
    use crate::engine::burn_engine::moe::gpu::{GpuMoEBlock, MoEGpuScratch};
    use crate::engine::burn_engine::quant::gpu::{
        read_f32, read_i32, upload_f32, zeros_f32, zeros_i32, GemvEpilogue, GpuLinear,
    };
    use crate::engine::burn_engine::quant::{BurnEmbedding, BurnWeightStore, WeightPrecision};
    use crate::engine::config::ModelConfig;
    use crate::engine::EngineLogits;
    use crate::error::{Result, ServeError};

    pub enum GpuMixerLayer<R: CubeRuntime> {
        Mamba2(Box<GpuMambaBlock<R>>),
        Gdn2(Box<CpuGdn2Block>),
        Attention(Box<GpuAttentionBlock<R>>),
    }

    pub enum GpuLayerBlock<R: CubeRuntime> {
        Paired {
            mixer: Box<GpuMixerLayer<R>>,
            moe: Box<GpuMoEBlock<R>>,
        },
        Mixer(Box<GpuMixerLayer<R>>),
        MoE(Box<GpuMoEBlock<R>>),
    }

    /// GPU-resident Block Attention Residuals weights uploaded once at model load.
    pub struct GpuBlockAttnRes<R: CubeRuntime> {
        pub key_norm_w: CubeTensor<R>,
        pub queries: Vec<CubeTensor<R>>,
        pub block_size: usize,
        pub sublayer_granularity: bool,
        pub d_model: usize,
    }

    impl<R: CubeRuntime> GpuBlockAttnRes<R> {
        pub fn from_cpu(ar: &BurnBlockAttnRes, dev: &R::Device) -> Self {
            let key_norm_w = upload_f32(&ar.key_norm_w, dev);
            let queries = ar.queries.iter().map(|q| upload_f32(q, dev)).collect();
            Self {
                key_norm_w,
                queries,
                block_size: ar.block_size,
                sublayer_granularity: ar.sublayer_granularity,
                d_model: ar.d_model,
            }
        }
    }

    const MAX_BATCH_M: usize = 4;
    const MAX_PREFILL_M: usize = 16;

    /// Pre-allocated reusable GPU scratch buffers for ZERO allocations per `step()` / `step_batch_m()`.
    pub struct GpuScratch<R: CubeRuntime> {
        pub x_buf: CubeTensor<R>,
        pub x_alt_buf: CubeTensor<R>,
        pub attn_res_bank: CubeTensor<R>,
        pub attn_res_bank_stride: usize,
        pub attn_res_in: CubeTensor<R>,
        pub mamba: MambaGpuScratch<R>,
        pub moe: MoEGpuScratch<R>,
        pub engram: EngramGpuScratch<R>,
        pub qkv_buf: CubeTensor<R>,
        pub q_buf: CubeTensor<R>,
        pub g_buf: CubeTensor<R>,
        pub attn_out_buf: CubeTensor<R>,
        pub logits_buf: CubeTensor<R>,
        pub argmax_buf: CubeTensor<R>,
        pub mtp_he_buf: CubeTensor<R>,
        pub mtp_h_buf: CubeTensor<R>,
        pub mtp_h_next_buf: CubeTensor<R>,
        pub mtp_mamba_state: Option<GpuMambaState<R>>,
    }

    impl<R: CubeRuntime> GpuScratch<R> {
        pub fn new(config: &ModelConfig, dev: &R::Device) -> Self {
            let d_model = config.d_model;
            let d_inner = config.d_inner();
            let d_state = config.d_state;
            let dt_rank = config.dt_rank_resolved();
            let n_heads = config.n_heads();
            let n_experts = config.n_experts.max(1);
            let k_active = (config.top_k + config.n_shared_experts).max(1);
            let max_unique = ((MAX_PREFILL_M * config.top_k).min(n_experts)
                + config.n_shared_experts)
                .max(k_active);
            let moe_d_ff = config.moe_d_ff_resolved();
            let d_attn = config.n_attn_heads_resolved() * config.attn_head_dim();
            let d_kv = config.n_kv_heads_resolved() * config.attn_head_dim();
            let qkv_len = (d_attn + 2 * d_kv).max(1);
            let (attn_res_bank_stride, attn_res_vec_len) = if config.use_block_attn_res {
                let block_size = config.attn_res_block_size.max(1);
                let max_slots = (config.n_layers / block_size) + 4;
                (max_slots * d_model, d_model)
            } else {
                (1, 1)
            };

            let norm_buf = zeros_f32(MAX_PREFILL_M * d_model, dev);
            let out_buf = zeros_f32(MAX_PREFILL_M * d_model, dev);
            let dummy_bias = zeros_f32(1, dev);

            Self {
                x_buf: zeros_f32(MAX_PREFILL_M * d_model, dev),
                x_alt_buf: zeros_f32(MAX_PREFILL_M * d_model, dev),
                attn_res_bank: zeros_f32(MAX_PREFILL_M * attn_res_bank_stride, dev),
                attn_res_bank_stride,
                attn_res_in: zeros_f32(MAX_PREFILL_M * attn_res_vec_len, dev),
                mamba: MambaGpuScratch {
                    norm_buf: norm_buf.clone(),
                    in_proj_buf: zeros_f32(MAX_PREFILL_M * 2 * d_inner, dev),
                    xc_buf: zeros_f32(MAX_PREFILL_M * d_inner, dev),
                    x_proj_buf: zeros_f32(MAX_PREFILL_M * (dt_rank + 2 * d_state), dev),
                    dt_raw_buf: zeros_f32(MAX_PREFILL_M * n_heads, dev),
                    y_buf: zeros_f32(MAX_PREFILL_M * d_inner, dev),
                    out_buf: out_buf.clone(),
                    dummy_bias: dummy_bias.clone(),
                },
                moe: MoEGpuScratch {
                    norm_buf,
                    router_logits_buf: zeros_f32(MAX_PREFILL_M * n_experts, dev),
                    expert_ids_buf: zeros_i32(max_unique, dev),
                    expert_weights_buf: zeros_f32(max_unique * MAX_PREFILL_M, dev),
                    moe_hidden_buf: zeros_f32(max_unique * MAX_PREFILL_M * moe_d_ff, dev),
                    out_buf,
                    dummy_bias: dummy_bias.clone(),
                },
                engram: EngramGpuScratch {
                    k_buf: zeros_f32(d_model, dev),
                    v_buf: zeros_f32(d_model, dev),
                    u_buf: zeros_f32(d_model, dev),
                    un_buf: zeros_f32(d_model, dev),
                    uc_buf: zeros_f32(d_model, dev),
                    dummy_bias,
                },
                qkv_buf: zeros_f32(MAX_PREFILL_M * qkv_len, dev),
                q_buf: zeros_f32(d_attn.max(1), dev),
                g_buf: zeros_f32(MAX_PREFILL_M * d_attn.max(1), dev),
                attn_out_buf: zeros_f32(MAX_PREFILL_M * d_attn.max(1), dev),
                logits_buf: zeros_f32(MAX_PREFILL_M * config.vocab_size, dev),
                argmax_buf: zeros_i32(MAX_PREFILL_M, dev),
                mtp_he_buf: zeros_f32(if config.mtp_depth > 0 { 2 * d_model } else { 1 }, dev),
                mtp_h_buf: zeros_f32(if config.mtp_depth > 0 { d_model } else { 1 }, dev),
                mtp_h_next_buf: zeros_f32(if config.mtp_depth > 0 { d_model } else { 1 }, dev),
                mtp_mamba_state: if config.mtp_depth > 0 {
                    Some(GpuMambaState::zeros(config.d_conv, d_inner, d_state, dev))
                } else {
                    None
                },
            }
        }
    }

    /// GPU-resident Soft-MTP sequential draft block (`mtp_depth > 0`).
    pub struct GpuMtpBlock<R: CubeRuntime> {
        pub norm_h_w: CubeTensor<R>,
        pub norm_e_w: CubeTensor<R>,
        pub proj: GpuLinear<R>,
        pub layer: GpuMambaBlock<R>,
        pub norm_f_w: CubeTensor<R>,
    }

    impl<R: CubeRuntime> GpuMtpBlock<R> {
        pub fn load(
            store: &BurnWeightStore,
            prefix: &str,
            config: &ModelConfig,
            dev: &R::Device,
        ) -> Result<Self> {
            let norm_h_w = upload_f32(
                &store.get_f32_vec(&format!("{prefix}.norm_h.weight"))?.0,
                dev,
            );
            let norm_e_w = upload_f32(
                &store.get_f32_vec(&format!("{prefix}.norm_e.weight"))?.0,
                dev,
            );
            let proj_cpu = store.get_linear_cpu(&format!("{prefix}.proj"), false)?;
            let proj = GpuLinear::from_cpu(&proj_cpu, dev);
            let layer = GpuMambaBlock::load(store, &format!("{prefix}.layer"), config, dev)?;
            let norm_f_w = upload_f32(
                &store.get_f32_vec(&format!("{prefix}.norm_f.weight"))?.0,
                dev,
            );
            Ok(Self {
                norm_h_w,
                norm_e_w,
                proj,
                layer,
                norm_f_w,
            })
        }
    }

    pub trait MambaStateCodec<R: CubeRuntime> {
        fn wrap(st: GpuMambaState<R>) -> BurnLayerState;
        fn get_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &R::Device,
            f16_state: bool,
        ) -> Result<&'a mut GpuMambaState<R>>;
        fn wrap_attn(st: GpuAttentionState<R>) -> BurnLayerState;
        fn get_attn_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &R::Device,
            f16_state: bool,
        ) -> Result<&'a mut GpuAttentionState<R>>;
        fn wrap_engram(st: GpuEngramState<R>) -> BurnEngramSlotState;
        fn get_engram_mut<'a>(
            es: &'a mut BurnEngramSlotState,
            dev: &R::Device,
        ) -> Result<&'a mut GpuEngramState<R>>;
        fn wrap_mamba_replay(rep: GpuMambaReplay<R>) -> BurnLayerReplay;
        fn get_mamba_replay_mut(
            slot: &mut Option<BurnLayerReplay>,
        ) -> Result<&mut GpuMambaReplay<R>>;
        fn get_mamba_replay(rep: &BurnLayerReplay) -> Option<&GpuMambaReplay<R>>;
        fn wrap_engram_replay(rep: GpuEngramReplay<R>) -> BurnEngramReplaySlot;
        fn get_engram_replay_mut(
            slot: &mut Option<BurnEngramReplaySlot>,
        ) -> Result<&mut GpuEngramReplay<R>>;
        fn get_engram_replay(rep: &BurnEngramReplaySlot) -> Option<&GpuEngramReplay<R>>;
        fn wrap_trunk_hidden(ct: CubeTensor<R>) -> BurnLastTrunkHidden;
        fn get_trunk_hidden(h: &BurnLastTrunkHidden, dev: &R::Device) -> Result<CubeTensor<R>>;
        fn wrap_trunk_replay(ct: CubeTensor<R>) -> BurnTrunkHiddensReplay;
        fn get_trunk_replay(r: &BurnTrunkHiddensReplay) -> Option<&CubeTensor<R>>;
    }

    #[cfg(feature = "burn-metal")]
    pub struct MetalCodec;
    #[cfg(feature = "burn-metal")]
    impl MambaStateCodec<burn::backend::wgpu::WgpuRuntime> for MetalCodec {
        fn wrap(st: GpuMambaState<burn::backend::wgpu::WgpuRuntime>) -> BurnLayerState {
            BurnLayerState::Mamba2Metal(Box::new(st))
        }
        fn get_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &burn::backend::wgpu::WgpuDevice,
            f16_state: bool,
        ) -> Result<&'a mut GpuMambaState<burn::backend::wgpu::WgpuRuntime>> {
            if let BurnLayerState::Mamba2Host(host) = ls {
                let gpu_st = GpuMambaState::from_host_with_precision(host, f16_state, dev);
                *ls = BurnLayerState::Mamba2Metal(Box::new(gpu_st));
            }
            match ls {
                BurnLayerState::Mamba2Metal(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected Mamba2Metal state for Metal GPU engine".to_string(),
                )),
            }
        }
        fn wrap_attn(st: GpuAttentionState<burn::backend::wgpu::WgpuRuntime>) -> BurnLayerState {
            BurnLayerState::AttentionMetal(Box::new(st))
        }
        fn get_attn_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &burn::backend::wgpu::WgpuDevice,
            f16_state: bool,
        ) -> Result<&'a mut GpuAttentionState<burn::backend::wgpu::WgpuRuntime>> {
            if let BurnLayerState::Attention(host) = ls {
                let gpu_st = GpuAttentionState::from_host_with_precision(host, f16_state, dev);
                *ls = BurnLayerState::AttentionMetal(Box::new(gpu_st));
            }
            match ls {
                BurnLayerState::AttentionMetal(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected AttentionMetal state for Metal GPU engine".to_string(),
                )),
            }
        }
        fn wrap_engram(
            st: GpuEngramState<burn::backend::wgpu::WgpuRuntime>,
        ) -> BurnEngramSlotState {
            BurnEngramSlotState::Metal(Box::new(st))
        }
        fn get_engram_mut<'a>(
            es: &'a mut BurnEngramSlotState,
            dev: &burn::backend::wgpu::WgpuDevice,
        ) -> Result<&'a mut GpuEngramState<burn::backend::wgpu::WgpuRuntime>> {
            if let BurnEngramSlotState::Host(host) = es {
                let gpu_st = GpuEngramState::from_host(host, dev);
                *es = BurnEngramSlotState::Metal(Box::new(gpu_st));
            }
            match es {
                BurnEngramSlotState::Metal(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected Metal engram state for Metal GPU engine".to_string(),
                )),
            }
        }
        fn wrap_mamba_replay(
            rep: GpuMambaReplay<burn::backend::wgpu::WgpuRuntime>,
        ) -> BurnLayerReplay {
            BurnLayerReplay::Mamba2Metal(Box::new(rep))
        }
        fn get_mamba_replay_mut(
            slot: &mut Option<BurnLayerReplay>,
        ) -> Result<&mut GpuMambaReplay<burn::backend::wgpu::WgpuRuntime>> {
            match slot.as_mut() {
                Some(BurnLayerReplay::Mamba2Metal(r)) => Ok(r.as_mut()),
                _ => Err(ServeError::State("expected Mamba2Metal replay".to_string())),
            }
        }
        fn get_mamba_replay(
            rep: &BurnLayerReplay,
        ) -> Option<&GpuMambaReplay<burn::backend::wgpu::WgpuRuntime>> {
            match rep {
                BurnLayerReplay::Mamba2Metal(r) => Some(r.as_ref()),
                _ => None,
            }
        }
        fn wrap_engram_replay(
            rep: GpuEngramReplay<burn::backend::wgpu::WgpuRuntime>,
        ) -> BurnEngramReplaySlot {
            BurnEngramReplaySlot::Metal(Box::new(rep))
        }
        fn get_engram_replay_mut(
            slot: &mut Option<BurnEngramReplaySlot>,
        ) -> Result<&mut GpuEngramReplay<burn::backend::wgpu::WgpuRuntime>> {
            match slot.as_mut() {
                Some(BurnEngramReplaySlot::Metal(r)) => Ok(r.as_mut()),
                _ => Err(ServeError::State(
                    "expected Metal engram replay".to_string(),
                )),
            }
        }
        fn get_engram_replay(
            rep: &BurnEngramReplaySlot,
        ) -> Option<&GpuEngramReplay<burn::backend::wgpu::WgpuRuntime>> {
            match rep {
                BurnEngramReplaySlot::Metal(r) => Some(r.as_ref()),
                #[allow(unreachable_patterns)]
                _ => None,
            }
        }
        fn wrap_trunk_hidden(
            ct: CubeTensor<burn::backend::wgpu::WgpuRuntime>,
        ) -> BurnLastTrunkHidden {
            BurnLastTrunkHidden::Metal(Box::new(ct))
        }
        fn get_trunk_hidden(
            h: &BurnLastTrunkHidden,
            dev: &burn::backend::wgpu::WgpuDevice,
        ) -> Result<CubeTensor<burn::backend::wgpu::WgpuRuntime>> {
            match h {
                BurnLastTrunkHidden::Metal(ct) => Ok((**ct).clone()),
                BurnLastTrunkHidden::Host(v) => Ok(upload_f32(v, dev)),
                #[allow(unreachable_patterns)]
                _ => Err(ServeError::State(
                    "expected Metal or Host last_trunk_hidden for Metal GPU engine".to_string(),
                )),
            }
        }
        fn wrap_trunk_replay(
            ct: CubeTensor<burn::backend::wgpu::WgpuRuntime>,
        ) -> BurnTrunkHiddensReplay {
            BurnTrunkHiddensReplay::Metal(Box::new(ct))
        }
        fn get_trunk_replay(
            r: &BurnTrunkHiddensReplay,
        ) -> Option<&CubeTensor<burn::backend::wgpu::WgpuRuntime>> {
            match r {
                BurnTrunkHiddensReplay::Metal(ct) => Some(ct.as_ref()),
                _ => None,
            }
        }
    }

    #[cfg(feature = "burn-cuda")]
    pub struct CudaCodec;
    #[cfg(feature = "burn-cuda")]
    impl MambaStateCodec<burn::backend::cuda::CudaRuntime> for CudaCodec {
        fn wrap(st: GpuMambaState<burn::backend::cuda::CudaRuntime>) -> BurnLayerState {
            BurnLayerState::Mamba2Cuda(Box::new(st))
        }
        fn get_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &burn::backend::cuda::CudaDevice,
            f16_state: bool,
        ) -> Result<&'a mut GpuMambaState<burn::backend::cuda::CudaRuntime>> {
            if let BurnLayerState::Mamba2Host(host) = ls {
                let gpu_st = GpuMambaState::from_host_with_precision(host, f16_state, dev);
                *ls = BurnLayerState::Mamba2Cuda(Box::new(gpu_st));
            }
            match ls {
                BurnLayerState::Mamba2Cuda(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected Mamba2Cuda state for CUDA GPU engine".to_string(),
                )),
            }
        }
        fn wrap_attn(st: GpuAttentionState<burn::backend::cuda::CudaRuntime>) -> BurnLayerState {
            BurnLayerState::AttentionCuda(Box::new(st))
        }
        fn get_attn_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &burn::backend::cuda::CudaDevice,
            f16_state: bool,
        ) -> Result<&'a mut GpuAttentionState<burn::backend::cuda::CudaRuntime>> {
            if let BurnLayerState::Attention(host) = ls {
                let gpu_st = GpuAttentionState::from_host_with_precision(host, f16_state, dev);
                *ls = BurnLayerState::AttentionCuda(Box::new(gpu_st));
            }
            match ls {
                BurnLayerState::AttentionCuda(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected AttentionCuda state for CUDA GPU engine".to_string(),
                )),
            }
        }
        fn wrap_engram(
            st: GpuEngramState<burn::backend::cuda::CudaRuntime>,
        ) -> BurnEngramSlotState {
            BurnEngramSlotState::Cuda(Box::new(st))
        }
        fn get_engram_mut<'a>(
            es: &'a mut BurnEngramSlotState,
            dev: &burn::backend::cuda::CudaDevice,
        ) -> Result<&'a mut GpuEngramState<burn::backend::cuda::CudaRuntime>> {
            if let BurnEngramSlotState::Host(host) = es {
                let gpu_st = GpuEngramState::from_host(host, dev);
                *es = BurnEngramSlotState::Cuda(Box::new(gpu_st));
            }
            match es {
                BurnEngramSlotState::Cuda(st) => Ok(st.as_mut()),
                _ => Err(ServeError::State(
                    "expected Cuda engram state for CUDA GPU engine".to_string(),
                )),
            }
        }
        fn wrap_mamba_replay(
            rep: GpuMambaReplay<burn::backend::cuda::CudaRuntime>,
        ) -> BurnLayerReplay {
            BurnLayerReplay::Mamba2Cuda(Box::new(rep))
        }
        fn get_mamba_replay_mut(
            slot: &mut Option<BurnLayerReplay>,
        ) -> Result<&mut GpuMambaReplay<burn::backend::cuda::CudaRuntime>> {
            match slot.as_mut() {
                Some(BurnLayerReplay::Mamba2Cuda(r)) => Ok(r.as_mut()),
                _ => Err(ServeError::State("expected Mamba2Cuda replay".to_string())),
            }
        }
        fn get_mamba_replay(
            rep: &BurnLayerReplay,
        ) -> Option<&GpuMambaReplay<burn::backend::cuda::CudaRuntime>> {
            match rep {
                BurnLayerReplay::Mamba2Cuda(r) => Some(r.as_ref()),
                _ => None,
            }
        }
        fn wrap_engram_replay(
            rep: GpuEngramReplay<burn::backend::cuda::CudaRuntime>,
        ) -> BurnEngramReplaySlot {
            BurnEngramReplaySlot::Cuda(Box::new(rep))
        }
        fn get_engram_replay_mut(
            slot: &mut Option<BurnEngramReplaySlot>,
        ) -> Result<&mut GpuEngramReplay<burn::backend::cuda::CudaRuntime>> {
            match slot.as_mut() {
                Some(BurnEngramReplaySlot::Cuda(r)) => Ok(r.as_mut()),
                _ => Err(ServeError::State("expected Cuda engram replay".to_string())),
            }
        }
        fn get_engram_replay(
            rep: &BurnEngramReplaySlot,
        ) -> Option<&GpuEngramReplay<burn::backend::cuda::CudaRuntime>> {
            match rep {
                BurnEngramReplaySlot::Cuda(r) => Some(r.as_ref()),
                #[allow(unreachable_patterns)]
                _ => None,
            }
        }
        fn wrap_trunk_hidden(
            ct: CubeTensor<burn::backend::cuda::CudaRuntime>,
        ) -> BurnLastTrunkHidden {
            BurnLastTrunkHidden::Cuda(Box::new(ct))
        }
        fn get_trunk_hidden(
            h: &BurnLastTrunkHidden,
            dev: &burn::backend::cuda::CudaDevice,
        ) -> Result<CubeTensor<burn::backend::cuda::CudaRuntime>> {
            match h {
                BurnLastTrunkHidden::Cuda(ct) => Ok((**ct).clone()),
                BurnLastTrunkHidden::Host(v) => Ok(upload_f32(v, dev)),
                #[allow(unreachable_patterns)]
                _ => Err(ServeError::State(
                    "expected Cuda or Host last_trunk_hidden for CUDA GPU engine".to_string(),
                )),
            }
        }
        fn wrap_trunk_replay(
            ct: CubeTensor<burn::backend::cuda::CudaRuntime>,
        ) -> BurnTrunkHiddensReplay {
            BurnTrunkHiddensReplay::Cuda(Box::new(ct))
        }
        fn get_trunk_replay(
            r: &BurnTrunkHiddensReplay,
        ) -> Option<&CubeTensor<burn::backend::cuda::CudaRuntime>> {
            match r {
                BurnTrunkHiddensReplay::Cuda(ct) => Some(ct.as_ref()),
                _ => None,
            }
        }
    }

    pub struct GpuGorgonModel<R: CubeRuntime> {
        pub config: ModelConfig,
        pub dev: R::Device,
        pub embedding: BurnEmbedding,
        pub layers: Vec<GpuLayerBlock<R>>,
        pub engram_blocks: Vec<GpuEngramBlock<R>>,
        pub engram_layer_map: HashMap<usize, usize>,
        pub attn_res_gpu: Option<GpuBlockAttnRes<R>>,
        pub norm_f_w: CubeTensor<R>,
        pub lm_head: GpuLinear<R>,
        pub mtp_blocks: Vec<GpuMtpBlock<R>>,
        pub f16_state: bool,
        pub scratch: Mutex<GpuScratch<R>>,
    }

    impl<R: CubeRuntime> GpuGorgonModel<R> {
        pub fn load(
            config: ModelConfig,
            store: &BurnWeightStore,
            dev: R::Device,
            precision: WeightPrecision,
        ) -> Result<Self> {
            config.validate()?;
            let embedding = store.get_embedding("embedding")?;
            let route_biases = store.get_route_biases()?;

            let mut layers = Vec::with_capacity(config.n_layers);
            for i in 0..config.n_layers {
                let prefix = format!("layers.{i}");
                let layer = if config.block_mode == "paired" {
                    let mp = format!("{prefix}.mixer");
                    let mixer = if config.is_attention_layer(i) {
                        GpuMixerLayer::Attention(Box::new(GpuAttentionBlock::load(
                            store, &mp, &config, &dev,
                        )?))
                    } else if config.recurrent_mixer == "gdn2" {
                        GpuMixerLayer::Gdn2(Box::new(CpuGdn2Block::load(store, &mp, &config)?))
                    } else {
                        GpuMixerLayer::Mamba2(Box::new(GpuMambaBlock::load(
                            store, &mp, &config, &dev,
                        )?))
                    };
                    let moe = GpuMoEBlock::load(
                        store,
                        &format!("{prefix}.moe"),
                        &config,
                        route_biases.get(&i).cloned(),
                        &dev,
                    )?;
                    GpuLayerBlock::Paired {
                        mixer: Box::new(mixer),
                        moe: Box::new(moe),
                    }
                } else if config.is_attention_layer(i) {
                    GpuLayerBlock::Mixer(Box::new(GpuMixerLayer::Attention(Box::new(
                        GpuAttentionBlock::load(store, &prefix, &config, &dev)?,
                    ))))
                } else if config.is_moe_layer(i) {
                    GpuLayerBlock::MoE(Box::new(GpuMoEBlock::load(
                        store,
                        &prefix,
                        &config,
                        route_biases.get(&i).cloned(),
                        &dev,
                    )?))
                } else if config.recurrent_mixer == "gdn2" {
                    GpuLayerBlock::Mixer(Box::new(GpuMixerLayer::Gdn2(Box::new(
                        CpuGdn2Block::load(store, &prefix, &config)?,
                    ))))
                } else {
                    GpuLayerBlock::Mixer(Box::new(GpuMixerLayer::Mamba2(Box::new(
                        GpuMambaBlock::load(store, &prefix, &config, &dev)?,
                    ))))
                };
                layers.push(layer);
            }

            let mut engram_blocks = Vec::new();
            let mut engram_layer_map = HashMap::new();
            if config.use_engram {
                if let Some(ref elayers) = config.engram_layers {
                    for (e_idx, &layer_idx) in elayers.iter().enumerate() {
                        engram_blocks.push(GpuEngramBlock::load(
                            store,
                            &format!("engram_blocks.{e_idx}"),
                            &config,
                            &dev,
                        )?);
                        engram_layer_map.insert(layer_idx, e_idx);
                    }
                }
            }

            let attn_res_gpu = if config.use_block_attn_res {
                let block_size = config.attn_res_block_size.max(1);
                let max_sources = (config.n_layers / block_size) + 2;
                if max_sources > 32 {
                    return Err(ServeError::Config(format!(
                        "GPU BlockAttnRes supports at most 32 bank sources, but n_layers={} / attn_res_block_size={} requires up to {max_sources} sources",
                        config.n_layers, block_size
                    )));
                }
                let cpu_ar = BurnBlockAttnRes::load(store, &config)?;
                Some(GpuBlockAttnRes::from_cpu(&cpu_ar, &dev))
            } else {
                None
            };

            let norm_f_vec = store.get_f32_vec("norm_f.weight")?.0;
            let norm_f_w = upload_f32(&norm_f_vec, &dev);

            let mut mtp_blocks = Vec::new();
            for k in 0..config.mtp_depth {
                let prefix = format!("mtp_blocks.{k}");
                if store.contains(&format!("{prefix}.norm_h.weight"))? {
                    mtp_blocks.push(GpuMtpBlock::load(store, &prefix, &config, &dev)?);
                }
            }

            let lm_head = if config.tie_embeddings {
                let cpu_h = embedding.to_cpu_linear();
                GpuLinear::from_cpu(&cpu_h, &dev)
            } else {
                let cpu_h = store.get_linear_cpu("lm_head", false)?;
                GpuLinear::from_cpu(&cpu_h, &dev)
            };

            let f16_state = precision == WeightPrecision::F16
                && config.d_state.is_multiple_of(2)
                && config.attn_head_dim().is_multiple_of(2);
            let scratch = Mutex::new(GpuScratch::new(&config, &dev));
            Ok(Self {
                config,
                dev,
                embedding,
                layers,
                engram_blocks,
                engram_layer_map,
                attn_res_gpu,
                norm_f_w,
                lm_head,
                mtp_blocks,
                f16_state,
                scratch,
            })
        }

        pub fn init_state<C: MambaStateCodec<R>>(&self) -> BurnEngineState {
            let mut layer_states = Vec::with_capacity(self.layers.len());
            for layer in &self.layers {
                let ls = match layer {
                    GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer) => {
                        match mixer.as_ref() {
                            GpuMixerLayer::Mamba2(m) => {
                                C::wrap(GpuMambaState::zeros_with_precision(
                                    m.d_conv,
                                    m.d_inner,
                                    m.d_state,
                                    self.f16_state,
                                    &self.dev,
                                ))
                            }
                            GpuMixerLayer::Gdn2(g) => BurnLayerState::Gdn2(g.init_state()),
                            GpuMixerLayer::Attention(a) => {
                                C::wrap_attn(GpuAttentionState::empty_with_precision(
                                    a.n_kv_heads * a.head_dim,
                                    self.f16_state,
                                    &self.dev,
                                ))
                            }
                        }
                    }
                    GpuLayerBlock::MoE(_) => BurnLayerState::Stateless,
                };
                layer_states.push(ls);
            }
            let engram_states = self
                .engram_blocks
                .iter()
                .map(|eb| {
                    C::wrap_engram(GpuEngramState::zeros(eb.conv_width, eb.d_model, &self.dev))
                })
                .collect();
            let hist_len = if self.config.use_engram {
                self.config.engram_max_order().saturating_sub(1)
            } else {
                0
            };
            BurnEngineState {
                layer_states,
                engram_states,
                engram_token_history: vec![0u32; hist_len],
                position: 0,
                last_trunk_hidden: None,
            }
        }

        /// Cold-start warmup: run 1 dummy token through all fixed-shape decode kernels so
        /// request #1 pays zero WGSL->MSL / CUDA JIT compilation latency.
        pub fn warmup<C: MambaStateCodec<R>>(&self) -> Result<()> {
            if let Some(ref ar) = self.attn_res_gpu {
                let scratch = self
                    .scratch
                    .lock()
                    .map_err(|_| ServeError::State("GPU scratch mutex poisoned".to_string()))?;
                launch_block_attn_res_read(
                    &scratch.attn_res_bank,
                    &ar.key_norm_w,
                    &ar.queries[0],
                    &scratch.attn_res_in,
                    1,
                    ar.d_model,
                );
            }
            let mut st = self.init_state::<C>();
            let _ = self.step_one::<C>(0, &mut st, false, None, None)?;
            if self.can_batch_m() {
                let _ = self.step_batch_m::<C>(&[0, 0, 0, 0], &mut st, None, None, 4, None)?;
                let _ = self.step_batch_m::<C>(
                    &[0u32; MAX_PREFILL_M],
                    &mut st,
                    None,
                    None,
                    MAX_PREFILL_M,
                    None,
                )?;
            }
            if !self.mtp_blocks.is_empty() {
                let _ = self.draft_mtp::<C>(&st, 0, self.mtp_blocks.len())?;
            }
            Ok(())
        }

        #[inline]
        fn mixer_norm_w(mixer: &GpuMixerLayer<R>) -> Option<&CubeTensor<R>> {
            match mixer {
                GpuMixerLayer::Mamba2(m) => Some(&m.norm_w),
                GpuMixerLayer::Attention(a) => Some(&a.norm_w),
                GpuMixerLayer::Gdn2(_) => None,
            }
        }

        fn gpu_attn_res_read(
            ar: &GpuBlockAttnRes<R>,
            scratch: &GpuScratch<R>,
            read_idx: usize,
            bank_len: usize,
            has_partial: bool,
            fuse_norm_w: Option<&CubeTensor<R>>,
        ) {
            // Partial accumulator lives directly in `attn_res_bank[bank_len * d_model..]`:
            // zero pre-read copy and zero block-boundary commit copy.
            let n_sources = if has_partial { bank_len + 1 } else { bank_len };
            if let Some(norm_w) = fuse_norm_w {
                launch_block_attn_res_read_rms_norm(
                    &scratch.attn_res_bank,
                    &ar.key_norm_w,
                    &ar.queries[read_idx],
                    norm_w,
                    &scratch.attn_res_in,
                    &scratch.mamba.norm_buf,
                    n_sources,
                    ar.d_model,
                );
            } else {
                launch_block_attn_res_read(
                    &scratch.attn_res_bank,
                    &ar.key_norm_w,
                    &ar.queries[read_idx],
                    &scratch.attn_res_in,
                    n_sources,
                    ar.d_model,
                );
            }
        }

        #[inline]
        fn gpu_attn_res_accum_to_bank(
            scratch: &GpuScratch<R>,
            delta_buf: &CubeTensor<R>,
            bank_len: usize,
            has_partial: &mut bool,
            d_model: usize,
        ) {
            let off = bank_len * d_model;
            if *has_partial {
                launch_vec_slice_copy(&scratch.attn_res_bank, &scratch.x_buf, off, d_model);
                launch_vec_add_inplace(&scratch.x_buf, delta_buf, d_model);
                launch_vec_copy_to_offset(&scratch.x_buf, &scratch.attn_res_bank, off, d_model);
            } else {
                launch_vec_copy_to_offset(delta_buf, &scratch.attn_res_bank, off, d_model);
                *has_partial = true;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn step_mixer_gpu<C: MambaStateCodec<R>>(
            &self,
            mixer: &GpuMixerLayer<R>,
            x_ct: &CubeTensor<R>,
            ls: &mut BurnLayerState,
            scratch: &GpuScratch<R>,
            out_dst: &CubeTensor<R>,
            pre_normed: bool,
            epilogue: GemvEpilogue<'_, R>,
            replay_slot: Option<&mut Option<BurnLayerReplay>>,
            replay_cap: usize,
        ) -> Result<()> {
            match mixer {
                GpuMixerLayer::Mamba2(m) => {
                    let st = C::get_mut(ls, &self.dev, self.f16_state)?;
                    if let Some(slot) = replay_slot {
                        if slot.is_none() {
                            *slot = Some(C::wrap_mamba_replay(GpuMambaReplay::capture_pre_state(
                                st,
                                m.d_inner,
                                replay_cap.max(MAX_BATCH_M),
                            )));
                        }
                        m.step_gpu_epilogue(
                            x_ct,
                            st,
                            &scratch.mamba,
                            out_dst,
                            pre_normed,
                            true,
                            epilogue,
                        );
                        C::get_mamba_replay_mut(slot)?.push_step(
                            &scratch.mamba.in_proj_buf,
                            &scratch.mamba.xc_buf,
                            m.d_inner,
                            &scratch.mamba.y_buf,
                        );
                    } else {
                        m.step_gpu_epilogue(
                            x_ct,
                            st,
                            &scratch.mamba,
                            out_dst,
                            pre_normed,
                            false,
                            epilogue,
                        );
                    }
                    Ok(())
                }
                GpuMixerLayer::Attention(a) => {
                    let st = C::get_attn_mut(ls, &self.dev, self.f16_state)?;
                    if let Some(slot) = replay_slot {
                        if slot.is_none() {
                            *slot = Some(BurnLayerReplay::Attention {
                                pre_len: st.seq_len,
                            });
                        }
                    }
                    a.step_gpu_epilogue(
                        x_ct,
                        st,
                        &scratch.mamba.norm_buf,
                        &scratch.qkv_buf,
                        &scratch.q_buf,
                        &scratch.g_buf,
                        &scratch.attn_out_buf,
                        &scratch.mamba.dummy_bias,
                        out_dst,
                        pre_normed,
                        epilogue,
                    )
                }
                GpuMixerLayer::Gdn2(g) => {
                    let BurnLayerState::Gdn2(st) = ls else {
                        return Err(ServeError::State("expected Gdn2 state".to_string()));
                    };
                    let d_model = self.config.d_model;
                    let x_host = read_f32(x_ct, d_model)?;
                    if let Some(slot) = replay_slot {
                        if slot.is_none() {
                            *slot = Some(BurnLayerReplay::Gdn2(BurnGdn2Replay {
                                pre_state: st.clone(),
                                x_seq: Vec::new(),
                            }));
                        }
                        if let Some(BurnLayerReplay::Gdn2(rep)) = slot.as_mut() {
                            rep.x_seq.push(x_host.clone());
                        }
                    }
                    let delta_host = g.step(&x_host, st, true);
                    let delta_ct = upload_f32(&delta_host, &self.dev);
                    match epilogue {
                        GemvEpilogue::Store { out_offset } => {
                            launch_vec_copy_to_offset(&delta_ct, out_dst, out_offset, d_model);
                        }
                        GemvEpilogue::AddResidual {
                            residual,
                            out_offset,
                        } => {
                            if out_offset == 0 {
                                launch_vec_add(residual, &delta_ct, out_dst, d_model);
                            } else {
                                launch_vec_add(
                                    residual,
                                    &delta_ct,
                                    &scratch.mamba.out_buf,
                                    d_model,
                                );
                                launch_vec_copy_to_offset(
                                    &scratch.mamba.out_buf,
                                    out_dst,
                                    out_offset,
                                    d_model,
                                );
                            }
                        }
                        GemvEpilogue::AccumInplace { out_offset } => {
                            launch_vec_slice_copy(
                                out_dst,
                                &scratch.mamba.out_buf,
                                out_offset,
                                d_model,
                            );
                            launch_vec_add_inplace(&scratch.mamba.out_buf, &delta_ct, d_model);
                            launch_vec_copy_to_offset(
                                &scratch.mamba.out_buf,
                                out_dst,
                                out_offset,
                                d_model,
                            );
                        }
                        GemvEpilogue::AddResidualAndStoreAccum {
                            residual,
                            accum,
                            accum_offset,
                        } => {
                            launch_vec_add(residual, &delta_ct, out_dst, d_model);
                            launch_vec_copy_to_offset(&delta_ct, accum, accum_offset, d_model);
                        }
                        GemvEpilogue::AddResidualAndAccumInplace {
                            residual,
                            accum,
                            accum_offset,
                        } => {
                            launch_vec_add(residual, &delta_ct, out_dst, d_model);
                            launch_vec_slice_copy(
                                accum,
                                &scratch.mamba.out_buf,
                                accum_offset,
                                d_model,
                            );
                            launch_vec_add_inplace(&scratch.mamba.out_buf, &delta_ct, d_model);
                            launch_vec_copy_to_offset(
                                &scratch.mamba.out_buf,
                                accum,
                                accum_offset,
                                d_model,
                            );
                        }
                    }
                    Ok(())
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn step_engram_gpu<C: MambaStateCodec<R>>(
            &self,
            e_idx: usize,
            h_ct: &CubeTensor<R>,
            indices: &[usize],
            es: &mut BurnEngramSlotState,
            scratch: &GpuScratch<R>,
            out_dst: &CubeTensor<R>,
            return_delta: bool,
            engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
        ) -> Result<()> {
            let st = C::get_engram_mut(es, &self.dev)?;
            let eb = &self.engram_blocks[e_idx];
            if let Some(ereps) = engram_replays {
                if ereps[e_idx].is_none() {
                    ereps[e_idx] = Some(C::wrap_engram_replay(GpuEngramReplay::capture_pre_state(
                        st,
                    )));
                }
                eb.step_gpu(h_ct, indices, st, &scratch.engram, out_dst, return_delta)?;
                if eb.conv_width > 0 {
                    C::get_engram_replay_mut(&mut ereps[e_idx])?
                        .push_un(&scratch.engram.un_buf, eb.d_model);
                }
            } else {
                eb.step_gpu(h_ct, indices, st, &scratch.engram, out_dst, return_delta)?;
            }
            Ok(())
        }

        /// Zero-host-sync `M=1` step on GPU (standard residual path + BlockAttnRes + Attention + Engram).
        pub fn step_one<C: MambaStateCodec<R>>(
            &self,
            token: u32,
            state: &mut BurnEngineState,
            capture_routing: bool,
            layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
        ) -> Result<(Vec<f32>, RoutingStep)> {
            self.step_one_with_cap::<C>(
                token,
                state,
                capture_routing,
                layer_replays,
                engram_replays,
                MAX_BATCH_M,
                None,
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub fn step_one_with_cap<C: MambaStateCodec<R>>(
            &self,
            token: u32,
            state: &mut BurnEngineState,
            capture_routing: bool,
            layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
            replay_cap: usize,
            trunk_hiddens_out: Option<(&CubeTensor<R>, usize)>,
        ) -> Result<(Vec<f32>, RoutingStep)> {
            let (logits_opt, _, routing) = self.step_one_impl::<C>(
                token,
                state,
                capture_routing,
                layer_replays,
                engram_replays,
                replay_cap,
                trunk_hiddens_out,
                false,
            )?;
            Ok((logits_opt.expect("full logits requested"), routing))
        }

        /// Fast-path greedy `M=1` step on GPU: runs `argmax_f32_kernel` on-device and reads back
        /// 4 bytes instead of `vocab_size * 4` bytes (197 KB).
        pub fn step_greedy_one<C: MambaStateCodec<R>>(
            &self,
            token: u32,
            state: &mut BurnEngineState,
        ) -> Result<u32> {
            let (_, tok, _) =
                self.step_one_impl::<C>(token, state, false, None, None, MAX_BATCH_M, None, true)?;
            Ok(tok)
        }

        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        fn step_one_impl<C: MambaStateCodec<R>>(
            &self,
            token: u32,
            state: &mut BurnEngineState,
            capture_routing: bool,
            mut layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            mut engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
            replay_cap: usize,
            trunk_hiddens_out: Option<(&CubeTensor<R>, usize)>,
            greedy_only: bool,
        ) -> Result<(Option<Vec<f32>>, u32, RoutingStep)> {
            let h0 = self.embedding.lookup_row(token)?;
            let engram_indices = if self.config.use_engram && !self.engram_blocks.is_empty() {
                let (idx, new_hist) = compute_engram_indices(
                    &[token],
                    &state.engram_token_history,
                    &self.config.engram_orders,
                    self.config.engram_n_heads,
                    self.config.engram_table_size,
                );
                state.engram_token_history = new_hist;
                Some(idx.into_iter().map(|v| v[0]).collect::<Vec<usize>>())
            } else {
                None
            };

            let scratch = self
                .scratch
                .lock()
                .map_err(|_| ServeError::State("GPU scratch mutex poisoned".to_string()))?;
            let d_model = self.config.d_model;
            let mut captured_routing = Vec::new();
            let mut final_normed_ready = false;

            let final_x_ct: CubeTensor<R> = if let Some(ref ar) = self.attn_res_gpu {
                // Zero-host-sync GPU BlockAttnRes: bank[0] = h0, partial lives directly at
                // bank[bank_len * d_model..], reads fuse downstream RMSNorm, and projections
                // fuse residual + partial accumulation directly into the epilogue.
                let h0_ct = upload_f32(&h0, &self.dev);
                launch_vec_copy_to_offset(&h0_ct, &scratch.attn_res_bank, 0, d_model);
                let mut bank_len: usize = 1;
                let mut has_partial = false;

                if ar.sublayer_granularity {
                    for (i, layer) in self.layers.iter().enumerate() {
                        let GpuLayerBlock::Paired { mixer, moe } = layer else {
                            return Err(ServeError::Config(
                                "sublayer BlockAttnRes requires paired block_mode".to_string(),
                            ));
                        };
                        let has_engram =
                            engram_indices.is_some() && self.engram_layer_map.contains_key(&i);
                        let fuse_nw = if has_engram {
                            None
                        } else {
                            Self::mixer_norm_w(mixer)
                        };
                        Self::gpu_attn_res_read(
                            ar,
                            &scratch,
                            2 * i,
                            bank_len,
                            has_partial,
                            fuse_nw,
                        );
                        if let (Some(ref indices), Some(&e_idx)) =
                            (&engram_indices, self.engram_layer_map.get(&i))
                        {
                            self.step_engram_gpu::<C>(
                                e_idx,
                                &scratch.attn_res_in,
                                indices,
                                &mut state.engram_states[e_idx],
                                &scratch,
                                &scratch.x_alt_buf,
                                true,
                                engram_replays.as_deref_mut(),
                            )?;
                            launch_vec_add_inplace(
                                &scratch.attn_res_in,
                                &scratch.x_alt_buf,
                                d_model,
                            );
                            Self::gpu_attn_res_accum_to_bank(
                                &scratch,
                                &scratch.x_alt_buf,
                                bank_len,
                                &mut has_partial,
                                d_model,
                            );
                        }
                        let accum_off = bank_len * d_model;
                        let mixer_ep = if has_partial {
                            GemvEpilogue::AccumInplace {
                                out_offset: accum_off,
                            }
                        } else {
                            GemvEpilogue::Store {
                                out_offset: accum_off,
                            }
                        };
                        self.step_mixer_gpu::<C>(
                            mixer,
                            &scratch.attn_res_in,
                            &mut state.layer_states[i],
                            &scratch,
                            &scratch.attn_res_bank,
                            fuse_nw.is_some(),
                            mixer_ep,
                            layer_replays.as_mut().map(|r| &mut r[i]),
                            replay_cap,
                        )?;
                        has_partial = true;

                        Self::gpu_attn_res_read(
                            ar,
                            &scratch,
                            2 * i + 1,
                            bank_len,
                            has_partial,
                            Some(&moe.norm_w),
                        );
                        if let Some(r) = moe.step_gpu_epilogue(
                            &scratch.attn_res_in,
                            &scratch.moe,
                            &scratch.attn_res_bank,
                            true,
                            GemvEpilogue::AccumInplace {
                                out_offset: accum_off,
                            },
                            capture_routing,
                        )? {
                            captured_routing.push(r);
                        }
                        if (i + 1) % ar.block_size == 0 {
                            bank_len += 1;
                            has_partial = false;
                        }
                    }
                    Self::gpu_attn_res_read(
                        ar,
                        &scratch,
                        2 * self.layers.len(),
                        bank_len,
                        has_partial,
                        Some(&self.norm_f_w),
                    );
                    final_normed_ready = true;
                    scratch.attn_res_in.clone()
                } else {
                    for (i, layer) in self.layers.iter().enumerate() {
                        let has_engram =
                            engram_indices.is_some() && self.engram_layer_map.contains_key(&i);
                        let fuse_nw = if has_engram {
                            None
                        } else {
                            match layer {
                                GpuLayerBlock::Paired { mixer, .. }
                                | GpuLayerBlock::Mixer(mixer) => Self::mixer_norm_w(mixer),
                                GpuLayerBlock::MoE(moe) => Some(&moe.norm_w),
                            }
                        };
                        Self::gpu_attn_res_read(ar, &scratch, i, bank_len, has_partial, fuse_nw);
                        if let (Some(ref indices), Some(&e_idx)) =
                            (&engram_indices, self.engram_layer_map.get(&i))
                        {
                            self.step_engram_gpu::<C>(
                                e_idx,
                                &scratch.attn_res_in,
                                indices,
                                &mut state.engram_states[e_idx],
                                &scratch,
                                &scratch.x_alt_buf,
                                true,
                                engram_replays.as_deref_mut(),
                            )?;
                            launch_vec_add_inplace(
                                &scratch.attn_res_in,
                                &scratch.x_alt_buf,
                                d_model,
                            );
                            Self::gpu_attn_res_accum_to_bank(
                                &scratch,
                                &scratch.x_alt_buf,
                                bank_len,
                                &mut has_partial,
                                d_model,
                            );
                        }
                        let accum_off = bank_len * d_model;
                        match layer {
                            GpuLayerBlock::Paired { mixer, moe } => {
                                let mixer_ep = if has_partial {
                                    GemvEpilogue::AddResidualAndAccumInplace {
                                        residual: &scratch.attn_res_in,
                                        accum: &scratch.attn_res_bank,
                                        accum_offset: accum_off,
                                    }
                                } else {
                                    GemvEpilogue::AddResidualAndStoreAccum {
                                        residual: &scratch.attn_res_in,
                                        accum: &scratch.attn_res_bank,
                                        accum_offset: accum_off,
                                    }
                                };
                                self.step_mixer_gpu::<C>(
                                    mixer,
                                    &scratch.attn_res_in,
                                    &mut state.layer_states[i],
                                    &scratch,
                                    &scratch.x_buf,
                                    fuse_nw.is_some(),
                                    mixer_ep,
                                    layer_replays.as_mut().map(|r| &mut r[i]),
                                    replay_cap,
                                )?;
                                has_partial = true;
                                if let Some(r) = moe.step_gpu_epilogue(
                                    &scratch.x_buf,
                                    &scratch.moe,
                                    &scratch.attn_res_bank,
                                    false,
                                    GemvEpilogue::AccumInplace {
                                        out_offset: accum_off,
                                    },
                                    capture_routing,
                                )? {
                                    captured_routing.push(r);
                                }
                            }
                            GpuLayerBlock::Mixer(mixer) => {
                                let mixer_ep = if has_partial {
                                    GemvEpilogue::AccumInplace {
                                        out_offset: accum_off,
                                    }
                                } else {
                                    GemvEpilogue::Store {
                                        out_offset: accum_off,
                                    }
                                };
                                self.step_mixer_gpu::<C>(
                                    mixer,
                                    &scratch.attn_res_in,
                                    &mut state.layer_states[i],
                                    &scratch,
                                    &scratch.attn_res_bank,
                                    fuse_nw.is_some(),
                                    mixer_ep,
                                    layer_replays.as_mut().map(|r| &mut r[i]),
                                    replay_cap,
                                )?;
                                has_partial = true;
                            }
                            GpuLayerBlock::MoE(moe) => {
                                let moe_ep = if has_partial {
                                    GemvEpilogue::AccumInplace {
                                        out_offset: accum_off,
                                    }
                                } else {
                                    GemvEpilogue::Store {
                                        out_offset: accum_off,
                                    }
                                };
                                if let Some(r) = moe.step_gpu_epilogue(
                                    &scratch.attn_res_in,
                                    &scratch.moe,
                                    &scratch.attn_res_bank,
                                    fuse_nw.is_some(),
                                    moe_ep,
                                    capture_routing,
                                )? {
                                    captured_routing.push(r);
                                }
                                has_partial = true;
                            }
                        }
                        if (i + 1) % ar.block_size == 0 {
                            bank_len += 1;
                            has_partial = false;
                        }
                    }
                    Self::gpu_attn_res_read(
                        ar,
                        &scratch,
                        self.layers.len(),
                        bank_len,
                        has_partial,
                        Some(&self.norm_f_w),
                    );
                    final_normed_ready = true;
                    scratch.attn_res_in.clone()
                }
            } else {
                // Zero-allocation ping-pong residual path across all layers.
                let h0_ct = upload_f32(&h0, &self.dev);
                launch_vec_slice_copy(&h0_ct, &scratch.x_buf, 0, d_model);
                let mut cur_is_a = true;

                for (i, layer) in self.layers.iter().enumerate() {
                    if let (Some(ref indices), Some(&e_idx)) =
                        (&engram_indices, self.engram_layer_map.get(&i))
                    {
                        let (src, dst) = if cur_is_a {
                            (&scratch.x_buf, &scratch.x_alt_buf)
                        } else {
                            (&scratch.x_alt_buf, &scratch.x_buf)
                        };
                        self.step_engram_gpu::<C>(
                            e_idx,
                            src,
                            indices,
                            &mut state.engram_states[e_idx],
                            &scratch,
                            dst,
                            false,
                            engram_replays.as_deref_mut(),
                        )?;
                        cur_is_a = !cur_is_a;
                    }

                    match layer {
                        GpuLayerBlock::Paired { mixer, moe } => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            self.step_mixer_gpu::<C>(
                                mixer,
                                src,
                                &mut state.layer_states[i],
                                &scratch,
                                dst,
                                false,
                                GemvEpilogue::AddResidual {
                                    residual: src,
                                    out_offset: 0,
                                },
                                layer_replays.as_mut().map(|r| &mut r[i]),
                                replay_cap,
                            )?;
                            cur_is_a = !cur_is_a;

                            let (src2, dst2) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            if let Some(r) = moe.step_gpu_epilogue(
                                src2,
                                &scratch.moe,
                                dst2,
                                false,
                                GemvEpilogue::AddResidual {
                                    residual: src2,
                                    out_offset: 0,
                                },
                                capture_routing,
                            )? {
                                captured_routing.push(r);
                            }
                            cur_is_a = !cur_is_a;
                        }
                        GpuLayerBlock::Mixer(mixer) => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            self.step_mixer_gpu::<C>(
                                mixer,
                                src,
                                &mut state.layer_states[i],
                                &scratch,
                                dst,
                                false,
                                GemvEpilogue::AddResidual {
                                    residual: src,
                                    out_offset: 0,
                                },
                                layer_replays.as_mut().map(|r| &mut r[i]),
                                replay_cap,
                            )?;
                            cur_is_a = !cur_is_a;
                        }
                        GpuLayerBlock::MoE(moe) => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            if let Some(r) = moe.step_gpu_epilogue(
                                src,
                                &scratch.moe,
                                dst,
                                false,
                                GemvEpilogue::AddResidual {
                                    residual: src,
                                    out_offset: 0,
                                },
                                capture_routing,
                            )? {
                                captured_routing.push(r);
                            }
                            cur_is_a = !cur_is_a;
                        }
                    }
                }
                if cur_is_a {
                    scratch.x_buf.clone()
                } else {
                    scratch.x_alt_buf.clone()
                }
            };

            if !final_normed_ready {
                launch_rms_norm(
                    &final_x_ct,
                    &self.norm_f_w,
                    &scratch.mamba.norm_buf,
                    1,
                    d_model,
                    1e-5,
                );
            }
            self.lm_head.gemv(
                &scratch.mamba.norm_buf,
                &scratch.logits_buf,
                &scratch.mamba.dummy_bias,
            );

            // Capture GPU-resident trunk hidden state for Soft-MTP (zero host sync).
            if !self.mtp_blocks.is_empty() {
                if let Some((dst_all, tok_offset)) = trunk_hiddens_out {
                    launch_vec_copy_to_offset(
                        &scratch.mamba.norm_buf,
                        dst_all,
                        tok_offset * d_model,
                        d_model,
                    );
                }
                let last_h = zeros_f32(d_model, &self.dev);
                launch_vec_slice_copy(&scratch.mamba.norm_buf, &last_h, 0, d_model);
                state.last_trunk_hidden = Some(C::wrap_trunk_hidden(last_h));
            }

            // Single host sync at the end of step(): 4-byte GPU argmax for greedy decode,
            // or full logits readback when sampling/inspection is needed.
            let (logits_opt, greedy_tok) = if greedy_only {
                launch_argmax_f32(
                    &scratch.logits_buf,
                    &scratch.argmax_buf,
                    self.config.vocab_size,
                );
                let idx = read_i32(&scratch.argmax_buf, 1)?;
                (None, idx[0].max(0) as u32)
            } else {
                let logits = read_f32(&scratch.logits_buf, self.config.vocab_size)?;
                (Some(logits), 0u32)
            };
            state.position += 1;
            Ok((logits_opt, greedy_tok, captured_routing))
        }

        /// True when this model can execute batched `M in 2..=4` GPU forward passes
        /// (reading all W4/W8 weights ONCE per `M`-token block in `verify_block` and `prefill`).
        fn can_batch_m(&self) -> bool {
            if let Some(ref ar) = self.attn_res_gpu {
                if ar.sublayer_granularity {
                    return false;
                }
            }
            for layer in &self.layers {
                match layer {
                    GpuLayerBlock::Paired { mixer, moe } => {
                        if matches!(mixer.as_ref(), GpuMixerLayer::Gdn2(_)) {
                            return false;
                        }
                        if moe.latent.is_some()
                            || !matches!(
                                moe.experts,
                                crate::engine::burn_engine::quant::gpu::GpuMoEExperts::PackedW4(_)
                            )
                            || moe.n_experts == 0
                            || moe.n_experts > 32
                            || moe.top_k > 16
                        {
                            return false;
                        }
                    }
                    GpuLayerBlock::Mixer(mixer) => {
                        if matches!(mixer.as_ref(), GpuMixerLayer::Gdn2(_)) {
                            return false;
                        }
                    }
                    GpuLayerBlock::MoE(moe) => {
                        if moe.latent.is_some()
                            || !matches!(
                                moe.experts,
                                crate::engine::burn_engine::quant::gpu::GpuMoEExperts::PackedW4(_)
                            )
                            || moe.n_experts == 0
                            || moe.n_experts > 32
                            || moe.top_k > 16
                        {
                            return false;
                        }
                    }
                }
            }
            true
        }

        /// Batched `M`-token (`batch_m in 2..=16`) GPU forward pass: reads every W4/W8 weight
        /// (Mamba-2, Attention, deduplicated MoE experts, and `lm_head`) ONCE across all `M`
        /// tokens with a single GPU->CPU readback at the end.
        #[allow(clippy::too_many_arguments)]
        fn step_batch_m<C: MambaStateCodec<R>>(
            &self,
            tokens: &[u32],
            state: &mut BurnEngineState,
            layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
            replay_cap: usize,
            trunk_hiddens_out: Option<(&CubeTensor<R>, usize)>,
        ) -> Result<Vec<f32>> {
            let (logits_opt, _) = self.step_batch_m_impl::<C>(
                tokens,
                state,
                layer_replays,
                engram_replays,
                replay_cap,
                trunk_hiddens_out,
                false,
            )?;
            Ok(logits_opt.expect("full logits requested"))
        }

        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        fn step_batch_m_impl<C: MambaStateCodec<R>>(
            &self,
            tokens: &[u32],
            state: &mut BurnEngineState,
            mut layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            mut engram_replays: Option<&mut Vec<Option<BurnEngramReplaySlot>>>,
            replay_cap: usize,
            trunk_hiddens_out: Option<(&CubeTensor<R>, usize)>,
            greedy_only: bool,
        ) -> Result<(Option<Vec<f32>>, Vec<u32>)> {
            let batch_m = tokens.len();
            debug_assert!((2..=MAX_PREFILL_M).contains(&batch_m));
            debug_assert!(!greedy_only || batch_m <= MAX_BATCH_M);
            let d_model = self.config.d_model;

            let mut h0_all = Vec::with_capacity(batch_m * d_model);
            for &tok in tokens {
                h0_all.extend_from_slice(&self.embedding.lookup_row(tok)?);
            }

            let engram_indices_seq: Option<Vec<Vec<usize>>> =
                if self.config.use_engram && !self.engram_blocks.is_empty() {
                    let (idx, new_hist) = compute_engram_indices(
                        tokens,
                        &state.engram_token_history,
                        &self.config.engram_orders,
                        self.config.engram_n_heads,
                        self.config.engram_table_size,
                    );
                    state.engram_token_history = new_hist;
                    let mut per_tok = Vec::with_capacity(batch_m);
                    for t in 0..batch_m {
                        per_tok.push(idx.iter().map(|v| v[t]).collect::<Vec<usize>>());
                    }
                    Some(per_tok)
                } else {
                    None
                };

            let scratch = self
                .scratch
                .lock()
                .map_err(|_| ServeError::State("GPU scratch mutex poisoned".to_string()))?;
            let h0_ct = upload_f32(&h0_all, &self.dev);
            let mut final_normed_ready = false;

            let final_x_ct: CubeTensor<R> = if let Some(ref ar) = self.attn_res_gpu {
                let bank_stride = scratch.attn_res_bank_stride;
                for t in 0..batch_m {
                    launch_vec_slice_copy(&h0_ct, &scratch.x_buf, t * d_model, d_model);
                    launch_vec_copy_to_offset(
                        &scratch.x_buf,
                        &scratch.attn_res_bank,
                        t * bank_stride,
                        d_model,
                    );
                }
                let mut bank_len: usize = 1;
                let mut has_partial = false;

                for (i, layer) in self.layers.iter().enumerate() {
                    let has_engram =
                        engram_indices_seq.is_some() && self.engram_layer_map.contains_key(&i);
                    let fuse_nw = if has_engram {
                        None
                    } else {
                        match layer {
                            GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer) => {
                                Self::mixer_norm_w(mixer)
                            }
                            GpuLayerBlock::MoE(moe) => Some(&moe.norm_w),
                        }
                    };
                    let n_sources = if has_partial { bank_len + 1 } else { bank_len };
                    let nw_ref = fuse_nw.unwrap_or(&ar.key_norm_w);
                    launch_block_attn_res_read_batch(
                        &scratch.attn_res_bank,
                        &ar.key_norm_w,
                        &ar.queries[i],
                        nw_ref,
                        &scratch.attn_res_in,
                        &scratch.mamba.norm_buf,
                        n_sources,
                        bank_stride,
                        d_model,
                        batch_m,
                        fuse_nw.is_some(),
                    );

                    if let (Some(ref indices_seq), Some(&e_idx)) =
                        (&engram_indices_seq, self.engram_layer_map.get(&i))
                    {
                        for (t, indices) in indices_seq.iter().enumerate().take(batch_m) {
                            launch_vec_slice_copy(
                                &scratch.attn_res_in,
                                &scratch.x_buf,
                                t * d_model,
                                d_model,
                            );
                            self.step_engram_gpu::<C>(
                                e_idx,
                                &scratch.x_buf,
                                indices,
                                &mut state.engram_states[e_idx],
                                &scratch,
                                &scratch.x_alt_buf,
                                true,
                                engram_replays.as_deref_mut(),
                            )?;
                            launch_vec_add_inplace(&scratch.x_buf, &scratch.x_alt_buf, d_model);
                            launch_vec_copy_to_offset(
                                &scratch.x_buf,
                                &scratch.attn_res_in,
                                t * d_model,
                                d_model,
                            );
                            let bank_off = t * bank_stride + bank_len * d_model;
                            if has_partial {
                                launch_vec_slice_copy(
                                    &scratch.attn_res_bank,
                                    &scratch.x_buf,
                                    bank_off,
                                    d_model,
                                );
                                launch_vec_add_inplace(&scratch.x_buf, &scratch.x_alt_buf, d_model);
                                launch_vec_copy_to_offset(
                                    &scratch.x_buf,
                                    &scratch.attn_res_bank,
                                    bank_off,
                                    d_model,
                                );
                            } else {
                                launch_vec_copy_to_offset(
                                    &scratch.x_alt_buf,
                                    &scratch.attn_res_bank,
                                    bank_off,
                                    d_model,
                                );
                            }
                        }
                        has_partial = true;
                    }

                    let accum_off = bank_len * d_model;
                    match layer {
                        GpuLayerBlock::Paired { mixer, moe } => {
                            let mixer_ep = if has_partial {
                                GemvEpilogue::AddResidualAndAccumInplace {
                                    residual: &scratch.attn_res_in,
                                    accum: &scratch.attn_res_bank,
                                    accum_offset: accum_off,
                                }
                            } else {
                                GemvEpilogue::AddResidualAndStoreAccum {
                                    residual: &scratch.attn_res_in,
                                    accum: &scratch.attn_res_bank,
                                    accum_offset: accum_off,
                                }
                            };
                            match mixer.as_ref() {
                                GpuMixerLayer::Mamba2(m) => {
                                    let st = C::get_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(C::wrap_mamba_replay(
                                                GpuMambaReplay::capture_pre_state(
                                                    st,
                                                    m.d_inner,
                                                    replay_cap.max(batch_m),
                                                ),
                                            ));
                                        }
                                        let mrep = C::get_mamba_replay_mut(&mut reps[i])?;
                                        m.step_batch_m_gpu(
                                            &scratch.attn_res_in,
                                            st,
                                            &scratch.mamba,
                                            &scratch.x_buf,
                                            batch_m,
                                            fuse_nw.is_some(),
                                            d_model,
                                            bank_stride,
                                            mixer_ep,
                                            Some(mrep),
                                        );
                                    } else {
                                        m.step_batch_m_gpu(
                                            &scratch.attn_res_in,
                                            st,
                                            &scratch.mamba,
                                            &scratch.x_buf,
                                            batch_m,
                                            fuse_nw.is_some(),
                                            d_model,
                                            bank_stride,
                                            mixer_ep,
                                            None,
                                        );
                                    }
                                }
                                GpuMixerLayer::Attention(a) => {
                                    let st = C::get_attn_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(BurnLayerReplay::Attention {
                                                pre_len: st.seq_len,
                                            });
                                        }
                                    }
                                    a.step_batch_m_gpu(
                                        &scratch.attn_res_in,
                                        st,
                                        &scratch.mamba.norm_buf,
                                        &scratch.qkv_buf,
                                        &scratch.q_buf,
                                        &scratch.g_buf,
                                        &scratch.attn_out_buf,
                                        &scratch.mamba.dummy_bias,
                                        &scratch.x_buf,
                                        batch_m,
                                        fuse_nw.is_some(),
                                        d_model,
                                        bank_stride,
                                        mixer_ep,
                                    )?;
                                }
                                GpuMixerLayer::Gdn2(_) => {
                                    unreachable!("can_batch_m excludes Gdn2")
                                }
                            }
                            has_partial = true;
                            moe.step_batch_m_gpu(
                                &scratch.x_buf,
                                &scratch.moe,
                                &scratch.attn_res_bank,
                                batch_m,
                                false,
                                bank_stride,
                                GemvEpilogue::AccumInplace {
                                    out_offset: accum_off,
                                },
                            );
                        }
                        GpuLayerBlock::Mixer(mixer) => {
                            let mixer_ep = if has_partial {
                                GemvEpilogue::AccumInplace {
                                    out_offset: accum_off,
                                }
                            } else {
                                GemvEpilogue::Store {
                                    out_offset: accum_off,
                                }
                            };
                            match mixer.as_ref() {
                                GpuMixerLayer::Mamba2(m) => {
                                    let st = C::get_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(C::wrap_mamba_replay(
                                                GpuMambaReplay::capture_pre_state(
                                                    st,
                                                    m.d_inner,
                                                    replay_cap.max(batch_m),
                                                ),
                                            ));
                                        }
                                        let mrep = C::get_mamba_replay_mut(&mut reps[i])?;
                                        m.step_batch_m_gpu(
                                            &scratch.attn_res_in,
                                            st,
                                            &scratch.mamba,
                                            &scratch.attn_res_bank,
                                            batch_m,
                                            fuse_nw.is_some(),
                                            bank_stride,
                                            bank_stride,
                                            mixer_ep,
                                            Some(mrep),
                                        );
                                    } else {
                                        m.step_batch_m_gpu(
                                            &scratch.attn_res_in,
                                            st,
                                            &scratch.mamba,
                                            &scratch.attn_res_bank,
                                            batch_m,
                                            fuse_nw.is_some(),
                                            bank_stride,
                                            bank_stride,
                                            mixer_ep,
                                            None,
                                        );
                                    }
                                }
                                GpuMixerLayer::Attention(a) => {
                                    let st = C::get_attn_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(BurnLayerReplay::Attention {
                                                pre_len: st.seq_len,
                                            });
                                        }
                                    }
                                    a.step_batch_m_gpu(
                                        &scratch.attn_res_in,
                                        st,
                                        &scratch.mamba.norm_buf,
                                        &scratch.qkv_buf,
                                        &scratch.q_buf,
                                        &scratch.g_buf,
                                        &scratch.attn_out_buf,
                                        &scratch.mamba.dummy_bias,
                                        &scratch.attn_res_bank,
                                        batch_m,
                                        fuse_nw.is_some(),
                                        bank_stride,
                                        bank_stride,
                                        mixer_ep,
                                    )?;
                                }
                                GpuMixerLayer::Gdn2(_) => {
                                    unreachable!("can_batch_m excludes Gdn2")
                                }
                            }
                            has_partial = true;
                        }
                        GpuLayerBlock::MoE(moe) => {
                            let moe_ep = if has_partial {
                                GemvEpilogue::AccumInplace {
                                    out_offset: accum_off,
                                }
                            } else {
                                GemvEpilogue::Store {
                                    out_offset: accum_off,
                                }
                            };
                            moe.step_batch_m_gpu(
                                &scratch.attn_res_in,
                                &scratch.moe,
                                &scratch.attn_res_bank,
                                batch_m,
                                fuse_nw.is_some(),
                                bank_stride,
                                moe_ep,
                            );
                            has_partial = true;
                        }
                    }

                    if (i + 1) % ar.block_size == 0 {
                        bank_len += 1;
                        has_partial = false;
                    }
                }

                let n_sources = if has_partial { bank_len + 1 } else { bank_len };
                launch_block_attn_res_read_batch(
                    &scratch.attn_res_bank,
                    &ar.key_norm_w,
                    &ar.queries[self.layers.len()],
                    &self.norm_f_w,
                    &scratch.attn_res_in,
                    &scratch.mamba.norm_buf,
                    n_sources,
                    bank_stride,
                    d_model,
                    batch_m,
                    true,
                );
                final_normed_ready = true;
                scratch.attn_res_in.clone()
            } else {
                // Standard ping-pong residual path for batched M tokens.
                launch_vec_slice_copy(&h0_ct, &scratch.x_buf, 0, batch_m * d_model);
                let mut cur_is_a = true;

                for (i, layer) in self.layers.iter().enumerate() {
                    if let (Some(ref indices_seq), Some(&e_idx)) =
                        (&engram_indices_seq, self.engram_layer_map.get(&i))
                    {
                        let (src, dst) = if cur_is_a {
                            (&scratch.x_buf, &scratch.x_alt_buf)
                        } else {
                            (&scratch.x_alt_buf, &scratch.x_buf)
                        };
                        for (t, indices) in indices_seq.iter().enumerate().take(batch_m) {
                            launch_vec_slice_copy(
                                src,
                                &scratch.mamba.out_buf,
                                t * d_model,
                                d_model,
                            );
                            self.step_engram_gpu::<C>(
                                e_idx,
                                &scratch.mamba.out_buf,
                                indices,
                                &mut state.engram_states[e_idx],
                                &scratch,
                                &scratch.mamba.norm_buf,
                                false,
                                engram_replays.as_deref_mut(),
                            )?;
                            launch_vec_copy_to_offset(
                                &scratch.mamba.norm_buf,
                                dst,
                                t * d_model,
                                d_model,
                            );
                        }
                        cur_is_a = !cur_is_a;
                    }

                    match layer {
                        GpuLayerBlock::Paired { mixer, moe } => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            let ep = GemvEpilogue::AddResidual {
                                residual: src,
                                out_offset: 0,
                            };
                            match mixer.as_ref() {
                                GpuMixerLayer::Mamba2(m) => {
                                    let st = C::get_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(C::wrap_mamba_replay(
                                                GpuMambaReplay::capture_pre_state(
                                                    st,
                                                    m.d_inner,
                                                    replay_cap.max(batch_m),
                                                ),
                                            ));
                                        }
                                        let mrep = C::get_mamba_replay_mut(&mut reps[i])?;
                                        m.step_batch_m_gpu(
                                            src,
                                            st,
                                            &scratch.mamba,
                                            dst,
                                            batch_m,
                                            false,
                                            d_model,
                                            0,
                                            ep,
                                            Some(mrep),
                                        );
                                    } else {
                                        m.step_batch_m_gpu(
                                            src,
                                            st,
                                            &scratch.mamba,
                                            dst,
                                            batch_m,
                                            false,
                                            d_model,
                                            0,
                                            ep,
                                            None,
                                        );
                                    }
                                }
                                GpuMixerLayer::Attention(a) => {
                                    let st = C::get_attn_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(BurnLayerReplay::Attention {
                                                pre_len: st.seq_len,
                                            });
                                        }
                                    }
                                    a.step_batch_m_gpu(
                                        src,
                                        st,
                                        &scratch.mamba.norm_buf,
                                        &scratch.qkv_buf,
                                        &scratch.q_buf,
                                        &scratch.g_buf,
                                        &scratch.attn_out_buf,
                                        &scratch.mamba.dummy_bias,
                                        dst,
                                        batch_m,
                                        false,
                                        d_model,
                                        0,
                                        ep,
                                    )?;
                                }
                                GpuMixerLayer::Gdn2(_) => unreachable!(),
                            }
                            cur_is_a = !cur_is_a;

                            let (src2, dst2) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            moe.step_batch_m_gpu(
                                src2,
                                &scratch.moe,
                                dst2,
                                batch_m,
                                false,
                                d_model,
                                GemvEpilogue::AddResidual {
                                    residual: src2,
                                    out_offset: 0,
                                },
                            );
                            cur_is_a = !cur_is_a;
                        }
                        GpuLayerBlock::Mixer(mixer) => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            let ep = GemvEpilogue::AddResidual {
                                residual: src,
                                out_offset: 0,
                            };
                            match mixer.as_ref() {
                                GpuMixerLayer::Mamba2(m) => {
                                    let st = C::get_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(C::wrap_mamba_replay(
                                                GpuMambaReplay::capture_pre_state(
                                                    st,
                                                    m.d_inner,
                                                    replay_cap.max(batch_m),
                                                ),
                                            ));
                                        }
                                        let mrep = C::get_mamba_replay_mut(&mut reps[i])?;
                                        m.step_batch_m_gpu(
                                            src,
                                            st,
                                            &scratch.mamba,
                                            dst,
                                            batch_m,
                                            false,
                                            d_model,
                                            0,
                                            ep,
                                            Some(mrep),
                                        );
                                    } else {
                                        m.step_batch_m_gpu(
                                            src,
                                            st,
                                            &scratch.mamba,
                                            dst,
                                            batch_m,
                                            false,
                                            d_model,
                                            0,
                                            ep,
                                            None,
                                        );
                                    }
                                }
                                GpuMixerLayer::Attention(a) => {
                                    let st = C::get_attn_mut(
                                        &mut state.layer_states[i],
                                        &self.dev,
                                        self.f16_state,
                                    )?;
                                    if let Some(ref mut reps) = layer_replays {
                                        if reps[i].is_none() {
                                            reps[i] = Some(BurnLayerReplay::Attention {
                                                pre_len: st.seq_len,
                                            });
                                        }
                                    }
                                    a.step_batch_m_gpu(
                                        src,
                                        st,
                                        &scratch.mamba.norm_buf,
                                        &scratch.qkv_buf,
                                        &scratch.q_buf,
                                        &scratch.g_buf,
                                        &scratch.attn_out_buf,
                                        &scratch.mamba.dummy_bias,
                                        dst,
                                        batch_m,
                                        false,
                                        d_model,
                                        0,
                                        ep,
                                    )?;
                                }
                                GpuMixerLayer::Gdn2(_) => unreachable!(),
                            }
                            cur_is_a = !cur_is_a;
                        }
                        GpuLayerBlock::MoE(moe) => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            moe.step_batch_m_gpu(
                                src,
                                &scratch.moe,
                                dst,
                                batch_m,
                                false,
                                d_model,
                                GemvEpilogue::AddResidual {
                                    residual: src,
                                    out_offset: 0,
                                },
                            );
                            cur_is_a = !cur_is_a;
                        }
                    }
                }
                if cur_is_a {
                    scratch.x_buf.clone()
                } else {
                    scratch.x_alt_buf.clone()
                }
            };

            if !final_normed_ready {
                launch_rms_norm(
                    &final_x_ct,
                    &self.norm_f_w,
                    &scratch.mamba.norm_buf,
                    batch_m,
                    d_model,
                    1e-5,
                );
            }
            if !self.mtp_blocks.is_empty() {
                if let Some((dst_all, tok_offset)) = trunk_hiddens_out {
                    launch_vec_copy_to_offset(
                        &scratch.mamba.norm_buf,
                        dst_all,
                        tok_offset * d_model,
                        batch_m * d_model,
                    );
                }
                let last_h = zeros_f32(d_model, &self.dev);
                launch_vec_slice_copy(
                    &scratch.mamba.norm_buf,
                    &last_h,
                    (batch_m - 1) * d_model,
                    d_model,
                );
                state.last_trunk_hidden = Some(C::wrap_trunk_hidden(last_h));
            }
            self.lm_head.gemm_m_epilogue(
                &scratch.mamba.norm_buf,
                &scratch.logits_buf,
                &scratch.mamba.dummy_bias,
                d_model,
                self.config.vocab_size,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );

            let (logits_opt, greedy_toks) = if greedy_only {
                launch_argmax_f32_batch(
                    &scratch.logits_buf,
                    &scratch.argmax_buf,
                    batch_m,
                    self.config.vocab_size,
                );
                let idxs = read_i32(&scratch.argmax_buf, batch_m)?;
                let toks = idxs.into_iter().map(|i| i.max(0) as u32).collect();
                (None, toks)
            } else {
                let logits = read_f32(&scratch.logits_buf, batch_m * self.config.vocab_size)?;
                (Some(logits), Vec::new())
            };
            state.position += batch_m;
            Ok((logits_opt, greedy_toks))
        }

        /// Sequence forward on GPU via batched `M in 2..=16` weight-reusing steps
        /// (`2..=4` when `capture_replay=true`, or `M=1` steps when ineligible).
        pub fn run_sequence<C: MambaStateCodec<R>>(
            &self,
            tokens: &[u32],
            state: &mut BurnEngineState,
            capture_replay: bool,
            capture_routing: bool,
        ) -> Result<SeqRunOutput> {
            if tokens.is_empty() {
                return Err(ServeError::BadRequest(
                    "cannot run forward on empty token slice".to_string(),
                ));
            }
            let pre_position = state.position;
            let pre_engram_history = state.engram_token_history.clone();
            let pre_last_trunk_hidden = if capture_replay {
                state.last_trunk_hidden.clone()
            } else {
                None
            };
            let mut layer_replays = if capture_replay {
                Some(vec![None; self.layers.len()])
            } else {
                None
            };
            let mut gpu_engram_replays = if capture_replay {
                Some(vec![None; self.engram_blocks.len()])
            } else {
                None
            };
            let trunk_hiddens_gpu = if capture_replay && !self.mtp_blocks.is_empty() {
                Some(zeros_f32(tokens.len() * self.config.d_model, &self.dev))
            } else {
                None
            };
            let mut all_logits = Vec::with_capacity(tokens.len() * self.config.vocab_size);
            let mut per_layer_routing: Vec<Vec<Vec<u16>>> = Vec::new();

            if !capture_routing && tokens.len() >= 2 && self.can_batch_m() {
                let max_m = if capture_replay {
                    MAX_BATCH_M
                } else {
                    MAX_PREFILL_M
                };
                let mut offset = 0usize;
                while offset < tokens.len() {
                    let rem = tokens.len() - offset;
                    let th_out = trunk_hiddens_gpu.as_ref().map(|buf| (buf, offset));
                    if rem >= 2 {
                        let m = rem.min(max_m);
                        let batch_logits = self.step_batch_m::<C>(
                            &tokens[offset..offset + m],
                            state,
                            layer_replays.as_mut(),
                            gpu_engram_replays.as_mut(),
                            tokens.len(),
                            th_out,
                        )?;
                        all_logits.extend_from_slice(&batch_logits);
                        offset += m;
                    } else {
                        let (logits, _) = self.step_one_with_cap::<C>(
                            tokens[offset],
                            state,
                            false,
                            layer_replays.as_mut(),
                            gpu_engram_replays.as_mut(),
                            tokens.len(),
                            th_out,
                        )?;
                        all_logits.extend_from_slice(&logits);
                        offset += 1;
                    }
                }
            } else {
                for (tok_idx, &tok) in tokens.iter().enumerate() {
                    let th_out = trunk_hiddens_gpu.as_ref().map(|buf| (buf, tok_idx));
                    let (logits, step_routes) = self.step_one_with_cap::<C>(
                        tok,
                        state,
                        capture_routing,
                        layer_replays.as_mut(),
                        gpu_engram_replays.as_mut(),
                        tokens.len(),
                        th_out,
                    )?;
                    all_logits.extend_from_slice(&logits);
                    if !step_routes.is_empty() {
                        if per_layer_routing.is_empty() {
                            per_layer_routing =
                                vec![Vec::with_capacity(tokens.len()); step_routes.len()];
                        }
                        for (m, r) in step_routes.into_iter().enumerate() {
                            per_layer_routing[m].push(r);
                        }
                    }
                }
            }

            let mut max_active = 0usize;
            if capture_routing {
                for layer_r in &per_layer_routing {
                    let unique: std::collections::HashSet<u16> =
                        layer_r.iter().flat_map(|v| v.iter().copied()).collect();
                    max_active = max_active.max(unique.len());
                }
            } else if capture_replay && self.config.n_experts > 0 {
                max_active = (self.config.top_k * tokens.len()).min(self.config.n_experts);
            }

            let replay = if capture_replay {
                let trunk_hiddens = match trunk_hiddens_gpu {
                    Some(ct) => C::wrap_trunk_replay(ct),
                    None => BurnTrunkHiddensReplay::Host(Vec::new()),
                };
                Some(BurnReplayBuffer {
                    pre_position,
                    tokens: tokens.to_vec(),
                    pre_engram_history,
                    layer_replays: layer_replays.unwrap_or_default(),
                    engram_replays: Vec::new(),
                    gpu_engram_replays: gpu_engram_replays.unwrap_or_default(),
                    pre_last_trunk_hidden,
                    trunk_hiddens,
                })
            } else {
                None
            };
            Ok((
                EngineLogits::new(all_logits, tokens.len(), self.config.vocab_size),
                replay,
                max_active,
                if capture_routing {
                    per_layer_routing
                } else {
                    Vec::new()
                },
            ))
        }

        /// Fast-path greedy batched speculative verification on GPU: runs `launch_argmax_f32_batch`
        /// on-device and reads back `4 * M` bytes instead of `M * vocab_size * 4` bytes.
        pub fn run_sequence_greedy<C: MambaStateCodec<R>>(
            &self,
            tokens: &[u32],
            state: &mut BurnEngineState,
        ) -> Result<(Vec<u32>, BurnReplayBuffer, usize)> {
            if tokens.is_empty() {
                return Err(ServeError::BadRequest(
                    "cannot run verify_block_greedy on empty token slice".to_string(),
                ));
            }
            let pre_position = state.position;
            let pre_engram_history = state.engram_token_history.clone();
            let pre_last_trunk_hidden = state.last_trunk_hidden.clone();
            let mut layer_replays: Option<Vec<Option<BurnLayerReplay>>> =
                Some(vec![None; self.layers.len()]);
            let mut gpu_engram_replays: Option<Vec<Option<BurnEngramReplaySlot>>> =
                Some(vec![None; self.engram_blocks.len()]);
            let trunk_hiddens_gpu = if !self.mtp_blocks.is_empty() {
                Some(zeros_f32(tokens.len() * self.config.d_model, &self.dev))
            } else {
                None
            };
            let mut argmax_tokens = Vec::with_capacity(tokens.len());

            if tokens.len() >= 2 && self.can_batch_m() {
                let mut offset = 0usize;
                while offset < tokens.len() {
                    let rem = tokens.len() - offset;
                    let th_out = trunk_hiddens_gpu.as_ref().map(|buf| (buf, offset));
                    if rem >= 2 {
                        let m = rem.min(MAX_BATCH_M);
                        let (_, toks) = self.step_batch_m_impl::<C>(
                            &tokens[offset..offset + m],
                            state,
                            layer_replays.as_mut(),
                            gpu_engram_replays.as_mut(),
                            tokens.len(),
                            th_out,
                            true,
                        )?;
                        argmax_tokens.extend_from_slice(&toks);
                        offset += m;
                    } else {
                        let (_, tok, _) = self.step_one_impl::<C>(
                            tokens[offset],
                            state,
                            false,
                            layer_replays.as_mut(),
                            gpu_engram_replays.as_mut(),
                            tokens.len(),
                            th_out,
                            true,
                        )?;
                        argmax_tokens.push(tok);
                        offset += 1;
                    }
                }
            } else {
                for (tok_idx, &tok) in tokens.iter().enumerate() {
                    let th_out = trunk_hiddens_gpu.as_ref().map(|buf| (buf, tok_idx));
                    let (_, win, _) = self.step_one_impl::<C>(
                        tok,
                        state,
                        false,
                        layer_replays.as_mut(),
                        gpu_engram_replays.as_mut(),
                        tokens.len(),
                        th_out,
                        true,
                    )?;
                    argmax_tokens.push(win);
                }
            }

            let max_active = if self.config.n_experts > 0 {
                (self.config.top_k * tokens.len()).min(self.config.n_experts)
            } else {
                0
            };
            let trunk_hiddens = match trunk_hiddens_gpu {
                Some(ct) => C::wrap_trunk_replay(ct),
                None => BurnTrunkHiddensReplay::Host(Vec::new()),
            };
            let replay = BurnReplayBuffer {
                pre_position,
                tokens: tokens.to_vec(),
                pre_engram_history,
                layer_replays: layer_replays.unwrap_or_default(),
                engram_replays: Vec::new(),
                gpu_engram_replays: gpu_engram_replays.unwrap_or_default(),
                pre_last_trunk_hidden,
                trunk_hiddens,
            };
            Ok((argmax_tokens, replay, max_active))
        }

        pub fn commit_verify_block<C: MambaStateCodec<R>>(
            &self,
            state: &mut BurnEngineState,
            replay: &BurnReplayBuffer,
            accepted: usize,
        ) -> Result<()> {
            let m = replay.tokens.len();
            if accepted > m {
                return Err(ServeError::State(format!(
                    "accepted={accepted} exceeds verified block len {m}"
                )));
            }
            if accepted == m {
                return Ok(());
            }
            let scratch = self
                .scratch
                .lock()
                .map_err(|_| ServeError::State("GPU scratch mutex poisoned".to_string()))?;
            for (i, layer) in self.layers.iter().enumerate() {
                if let Some(ref rep) = replay.layer_replays[i] {
                    if let Some(mrep_gpu) = C::get_mamba_replay(rep) {
                        if let GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer) =
                            layer
                        {
                            if let GpuMixerLayer::Mamba2(mb) = mixer.as_ref() {
                                let st = C::get_mut(
                                    &mut state.layer_states[i],
                                    &self.dev,
                                    self.f16_state,
                                )?;
                                mb.rollback_state_gpu(st, mrep_gpu, accepted, &scratch.mamba)?;
                            }
                        }
                        continue;
                    }
                    match (layer, rep) {
                        (
                            GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer),
                            BurnLayerReplay::Mamba2(mrep),
                        ) => {
                            if let GpuMixerLayer::Mamba2(mb) = mixer.as_ref() {
                                let rolled = mb.cpu_rollback_helper.rollback_state(mrep, accepted);
                                state.layer_states[i] =
                                    C::wrap(GpuMambaState::from_host_with_precision(
                                        &rolled,
                                        self.f16_state,
                                        &self.dev,
                                    ));
                            }
                        }
                        (
                            GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer),
                            BurnLayerReplay::Gdn2(grep),
                        ) => {
                            if let (GpuMixerLayer::Gdn2(gb), BurnLayerState::Gdn2(st)) =
                                (mixer.as_ref(), &mut state.layer_states[i])
                            {
                                *st = gb.rollback_state(grep, accepted);
                            }
                        }
                        (_, BurnLayerReplay::Attention { pre_len }) => {
                            let new_len = pre_len + accepted;
                            match &mut state.layer_states[i] {
                                BurnLayerState::Attention(st) => st.truncate(new_len),
                                #[cfg(feature = "burn-metal")]
                                BurnLayerState::AttentionMetal(st) => st.truncate(new_len),
                                #[cfg(feature = "burn-cuda")]
                                BurnLayerState::AttentionCuda(st) => st.truncate(new_len),
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
            if self.config.use_engram && !self.engram_blocks.is_empty() {
                for (e_idx, eb) in self.engram_blocks.iter().enumerate() {
                    if let Some(Some(ref slot)) = replay.gpu_engram_replays.get(e_idx) {
                        if let Some(erep_gpu) = C::get_engram_replay(slot) {
                            let st = C::get_engram_mut(&mut state.engram_states[e_idx], &self.dev)?;
                            eb.rollback_state_gpu(st, erep_gpu, accepted, &scratch.engram);
                            continue;
                        }
                    }
                    if let Some(Some(ref rep)) = replay.engram_replays.get(e_idx) {
                        let rolled = eb.rollback_state(rep, accepted);
                        state.engram_states[e_idx] =
                            C::wrap_engram(GpuEngramState::from_host(&rolled, &self.dev));
                    }
                }
                if accepted == 0 {
                    state.engram_token_history = replay.pre_engram_history.clone();
                } else {
                    let (_, new_hist) = compute_engram_indices(
                        &replay.tokens[..accepted],
                        &replay.pre_engram_history,
                        &self.config.engram_orders,
                        self.config.engram_n_heads,
                        self.config.engram_table_size,
                    );
                    state.engram_token_history = new_hist;
                }
            }
            state.position = replay.pre_position + accepted;
            state.last_trunk_hidden = if accepted == 0 {
                replay.pre_last_trunk_hidden.clone()
            } else if let Some(th_gpu) = C::get_trunk_replay(&replay.trunk_hiddens) {
                let d_model = self.config.d_model;
                let last_h = zeros_f32(d_model, &self.dev);
                launch_vec_slice_copy(th_gpu, &last_h, (accepted - 1) * d_model, d_model);
                Some(C::wrap_trunk_hidden(last_h))
            } else if let BurnTrunkHiddensReplay::Host(ref v) = replay.trunk_hiddens {
                v.get(accepted - 1).cloned().map(BurnLastTrunkHidden::Host)
            } else {
                None
            };
            Ok(())
        }

        pub fn draft_mtp<C: MambaStateCodec<R>>(
            &self,
            state: &BurnEngineState,
            last_token: u32,
            max_k: usize,
        ) -> Result<Vec<u32>> {
            if self.mtp_blocks.is_empty() || max_k == 0 {
                return Ok(Vec::new());
            }
            let Some(ref h0_slot) = state.last_trunk_hidden else {
                return Ok(Vec::new());
            };
            let h0_ct = C::get_trunk_hidden(h0_slot, &self.dev)?;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| ServeError::State("GPU scratch mutex poisoned".to_string()))?;
            let d_model = self.config.d_model;
            let depth = max_k.min(self.mtp_blocks.len());
            launch_vec_slice_copy(&h0_ct, &scratch.mtp_h_buf, 0, d_model);

            let mut cur_tok = last_token;
            let mut drafts = Vec::with_capacity(depth);
            let mut mtp_state = scratch.mtp_mamba_state.take().unwrap_or_else(|| {
                GpuMambaState::zeros(
                    self.config.d_conv,
                    self.config.d_inner(),
                    self.config.d_state,
                    &self.dev,
                )
            });
            let conv_len = self.config.d_conv.saturating_sub(1) * self.config.d_inner();
            let ssm_len = self.config.d_inner() * self.config.d_state;

            let draft_res: Result<()> = (|| {
                for mtp in self.mtp_blocks.iter().take(depth) {
                    let emb = self.embedding.lookup_row(cur_tok)?;
                    let emb_ct = upload_f32(&emb, &self.dev);
                    launch_rms_norm(
                        &scratch.mtp_h_buf,
                        &mtp.norm_h_w,
                        &scratch.mtp_he_buf,
                        1,
                        d_model,
                        1e-5,
                    );
                    launch_rms_norm(
                        &emb_ct,
                        &mtp.norm_e_w,
                        &scratch.mtp_h_next_buf,
                        1,
                        d_model,
                        1e-5,
                    );
                    launch_vec_copy_to_offset(
                        &scratch.mtp_h_next_buf,
                        &scratch.mtp_he_buf,
                        d_model,
                        d_model,
                    );
                    mtp.proj.gemv(
                        &scratch.mtp_he_buf,
                        &scratch.mtp_h_next_buf,
                        &scratch.mamba.dummy_bias,
                    );
                    if conv_len > 0 {
                        launch_zero_f32(&mtp_state.conv_cur, conv_len);
                    }
                    launch_zero_f32(&mtp_state.ssm_cur, ssm_len);
                    mtp.layer.step_gpu_epilogue(
                        &scratch.mtp_h_next_buf,
                        &mut mtp_state,
                        &scratch.mamba,
                        &scratch.mamba.out_buf,
                        false,
                        false,
                        GemvEpilogue::AddResidual {
                            residual: &scratch.mtp_h_next_buf,
                            out_offset: 0,
                        },
                    );
                    launch_rms_norm(
                        &scratch.mamba.out_buf,
                        &mtp.norm_f_w,
                        &scratch.mtp_h_buf,
                        1,
                        d_model,
                        1e-5,
                    );
                    self.lm_head.gemv(
                        &scratch.mtp_h_buf,
                        &scratch.logits_buf,
                        &scratch.mamba.dummy_bias,
                    );
                    launch_argmax_f32(
                        &scratch.logits_buf,
                        &scratch.argmax_buf,
                        self.config.vocab_size,
                    );
                    let idx = read_i32(&scratch.argmax_buf, 1)?;
                    let next_tok = idx[0].max(0) as u32;
                    drafts.push(next_tok);
                    cur_tok = next_tok;
                }
                Ok(())
            })();
            scratch.mtp_mamba_state = Some(mtp_state);
            draft_res?;
            Ok(drafts)
        }
    }
}

enum BurnEngineInner {
    Cpu(Box<CpuGorgonModel>),
    #[cfg(feature = "burn-metal")]
    Metal(Box<gpu_model::GpuGorgonModel<burn::backend::wgpu::WgpuRuntime>>),
    #[cfg(feature = "burn-cuda")]
    Cuda(Box<gpu_model::GpuGorgonModel<burn::backend::cuda::CudaRuntime>>),
}

/// Pure-Rust Burn + CubeCL inference engine for Gorgon `0.1.0`.
pub struct BurnGorgonEngine {
    config: ModelConfig,
    device: BurnDevice,
    inner: BurnEngineInner,
}

impl BurnGorgonEngine {
    /// Load a Gorgon checkpoint (`weights.q4.safetensors` or dense `.safetensors`) onto `device`
    /// with default `WeightPrecision::F32` state storage.
    pub fn load_from_files(
        weights_path: &Path,
        config_path: Option<&Path>,
        device: BurnDevice,
    ) -> Result<Self> {
        Self::load_from_files_with_precision(
            weights_path,
            config_path,
            device,
            WeightPrecision::F32,
        )
    }

    /// Load a Gorgon checkpoint onto `device` with explicit `WeightPrecision` (`F16` enables packed
    /// FP16 GPU `ssm_state` and KV cache storage; `F32` keeps full FP32 state for strict parity).
    pub fn load_from_files_with_precision(
        weights_path: &Path,
        config_path: Option<&Path>,
        device: BurnDevice,
        precision: WeightPrecision,
    ) -> Result<Self> {
        device.validate_compiled()?;
        let cfg_path = match config_path {
            Some(p) => p.to_path_buf(),
            None => ModelConfig::sidecar_path_for(weights_path),
        };
        let config = ModelConfig::from_file(&cfg_path)?;
        let store = BurnWeightStore::from_file(weights_path, config.quant.clone())?;
        Self::load_from_store_with_precision(config, &store, device, precision)
    }

    /// Load from an in-memory `BurnWeightStore` onto `device` with default `WeightPrecision::F32`.
    pub fn load_from_store(
        config: ModelConfig,
        store: &BurnWeightStore,
        device: BurnDevice,
    ) -> Result<Self> {
        Self::load_from_store_with_precision(config, store, device, WeightPrecision::F32)
    }

    /// Load from an in-memory `BurnWeightStore` onto `device` with explicit `WeightPrecision`.
    pub fn load_from_store_with_precision(
        config: ModelConfig,
        store: &BurnWeightStore,
        device: BurnDevice,
        #[allow(unused_variables)] precision: WeightPrecision,
    ) -> Result<Self> {
        device.validate_compiled()?;
        let inner = match device {
            BurnDevice::Cpu => {
                BurnEngineInner::Cpu(Box::new(CpuGorgonModel::load(config.clone(), store)?))
            }
            BurnDevice::Metal => {
                #[cfg(feature = "burn-metal")]
                {
                    let dev = burn::backend::wgpu::WgpuDevice::DefaultDevice;
                    let model =
                        gpu_model::GpuGorgonModel::<burn::backend::wgpu::WgpuRuntime>::load(
                            config.clone(),
                            store,
                            dev,
                            precision,
                        )?;
                    model.warmup::<gpu_model::MetalCodec>()?;
                    BurnEngineInner::Metal(Box::new(model))
                }
                #[cfg(not(feature = "burn-metal"))]
                {
                    unreachable!("validated by device.validate_compiled()")
                }
            }
            BurnDevice::Cuda => {
                #[cfg(feature = "burn-cuda")]
                {
                    let dev = burn::backend::cuda::CudaDevice::default();
                    let model =
                        gpu_model::GpuGorgonModel::<burn::backend::cuda::CudaRuntime>::load(
                            config.clone(),
                            store,
                            dev,
                            precision,
                        )?;
                    model.warmup::<gpu_model::CudaCodec>()?;
                    BurnEngineInner::Cuda(Box::new(model))
                }
                #[cfg(not(feature = "burn-cuda"))]
                {
                    unreachable!("validated by device.validate_compiled()")
                }
            }
        };
        Ok(Self {
            config,
            device,
            inner,
        })
    }

    pub fn device(&self) -> BurnDevice {
        self.device
    }

    fn run_seq_internal(
        &self,
        tokens: &[u32],
        state: &mut BurnEngineState,
        moe_budget: Option<usize>,
        capture_replay: bool,
        capture_routing: bool,
    ) -> Result<SeqRunOutput> {
        match &self.inner {
            BurnEngineInner::Cpu(m) => {
                m.run_sequence(tokens, state, moe_budget, capture_replay, capture_routing)
            }
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => {
                if let Some(budget) = moe_budget {
                    tracing::debug!(
                        moe_budget = budget,
                        "GPU M=1 fused indexed_w4_moe evaluates only top_k active experts per token with zero host sync; ignoring multi-token moe_budget on Metal"
                    );
                }
                m.run_sequence::<gpu_model::MetalCodec>(
                    tokens,
                    state,
                    capture_replay,
                    capture_routing,
                )
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => {
                if let Some(budget) = moe_budget {
                    tracing::debug!(
                        moe_budget = budget,
                        "GPU M=1 fused indexed_w4_moe evaluates only top_k active experts per token with zero host sync; ignoring multi-token moe_budget on CUDA"
                    );
                }
                m.run_sequence::<gpu_model::CudaCodec>(
                    tokens,
                    state,
                    capture_replay,
                    capture_routing,
                )
            }
        }
    }

    fn step_internal(
        &self,
        token: u32,
        state: &mut BurnEngineState,
        capture_routing: bool,
    ) -> Result<(Vec<f32>, Vec<Vec<u16>>)> {
        match &self.inner {
            BurnEngineInner::Cpu(m) => {
                let (logits, _, routes) = m.step_one(token, state, capture_routing, None, None)?;
                Ok((logits, routes))
            }
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => {
                let (logits, routes) =
                    m.step_one::<gpu_model::MetalCodec>(token, state, capture_routing, None, None)?;
                Ok((logits, routes))
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => {
                let (logits, routes) =
                    m.step_one::<gpu_model::CudaCodec>(token, state, capture_routing, None, None)?;
                Ok((logits, routes))
            }
        }
    }

    fn verify_block_greedy_internal(
        &self,
        tokens: &[u32],
        state: &mut BurnEngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockGreedyOutput> {
        match &self.inner {
            BurnEngineInner::Cpu(_) => {
                let (logits, replay, max_active_experts, _) =
                    self.run_seq_internal(tokens, state, moe_budget, true, false)?;
                let mut argmax_tokens = Vec::with_capacity(tokens.len());
                for i in 0..tokens.len() {
                    argmax_tokens.push(crate::engine::greedy_argmax_f32(logits.row(i)));
                }
                Ok(VerifyBlockGreedyOutput {
                    argmax_tokens,
                    replay: ReplayBuffer::Burn(
                        replay.expect("capture_replay=true always yields BurnReplayBuffer"),
                    ),
                    max_active_experts,
                })
            }
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => {
                if let Some(budget) = moe_budget {
                    tracing::debug!(
                        moe_budget = budget,
                        "GPU fused indexed_w4_moe evaluates only top_k active experts per token with zero host sync; ignoring multi-token moe_budget on Metal"
                    );
                }
                let (argmax_tokens, replay, max_active_experts) =
                    m.run_sequence_greedy::<gpu_model::MetalCodec>(tokens, state)?;
                Ok(VerifyBlockGreedyOutput {
                    argmax_tokens,
                    replay: ReplayBuffer::Burn(replay),
                    max_active_experts,
                })
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => {
                if let Some(budget) = moe_budget {
                    tracing::debug!(
                        moe_budget = budget,
                        "GPU fused indexed_w4_moe evaluates only top_k active experts per token with zero host sync; ignoring multi-token moe_budget on CUDA"
                    );
                }
                let (argmax_tokens, replay, max_active_experts) =
                    m.run_sequence_greedy::<gpu_model::CudaCodec>(tokens, state)?;
                Ok(VerifyBlockGreedyOutput {
                    argmax_tokens,
                    replay: ReplayBuffer::Burn(replay),
                    max_active_experts,
                })
            }
        }
    }

    /// Grouped RLVR rollout decoding (`B = 1` single prompt prefill -> `G` independent lanes with
    /// deterministic SplitMix64 seeding, `fp64` log-probabilities, early EOS masking, and optional
    /// R3 `u16` MoE routing capture).
    pub fn rollout_group(
        &self,
        req: &RolloutGroupRequest,
        cache: Option<&mut PrefixStateCache>,
    ) -> Result<RolloutGroupOutput> {
        if req.prompt_ids.is_empty() {
            return Err(ServeError::BadRequest(
                "prompt_ids must not be empty".to_string(),
            ));
        }
        let vocab_size = self.config.vocab_size;
        if let Some(&bad_tok) = req.prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size) {
            return Err(ServeError::BadRequest(format!(
                "prompt token id {bad_tok} out of range for vocab_size {vocab_size}"
            )));
        }
        if req.group_size == 0 {
            return Err(ServeError::BadRequest(
                "group_size must be >= 1".to_string(),
            ));
        }
        if !req.temperature.is_finite() || req.temperature < 0.0 {
            return Err(ServeError::BadRequest(format!(
                "temperature must be finite and >= 0, got {}",
                req.temperature
            )));
        }
        if !req.top_p.is_finite() || req.top_p <= 0.0 || req.top_p > 1.0 {
            return Err(ServeError::BadRequest(format!(
                "top_p must be in (0, 1], got {}",
                req.top_p
            )));
        }
        if req.max_new_tokens > crate::scheduler::MAX_GENERATION_TOKENS {
            return Err(ServeError::BadRequest(format!(
                "max_new_tokens must be <= {}, got {}",
                crate::scheduler::MAX_GENERATION_TOKENS,
                req.max_new_tokens
            )));
        }

        let g = req.group_size;
        let prompt = &req.prompt_ids;

        // 1. Prefill prompt ONCE (B = 1), reusing PrefixStateCache when not capturing full-prompt routing.
        let (prefill_logits, prefill_state, prefill_routing) = if let Some(pcache) = cache {
            if !req.return_routing {
                if let Some((matched, snap)) =
                    pcache.longest_prefix_up_to(prompt, prompt.len().saturating_sub(1))
                {
                    let mut st = self.restore(&snap);
                    let (logits, _, _, _) = self.run_seq_internal(
                        &prompt[matched..],
                        st.as_burn_mut()?,
                        None,
                        false,
                        false,
                    )?;
                    pcache.insert(prompt.clone(), self.snapshot(&st));
                    (logits, st, Vec::new())
                } else {
                    let mut st = self.init_state()?;
                    let (logits, _, _, _) =
                        self.run_seq_internal(prompt, st.as_burn_mut()?, None, false, false)?;
                    pcache.insert(prompt.clone(), self.snapshot(&st));
                    (logits, st, Vec::new())
                }
            } else {
                let mut st = self.init_state()?;
                let (logits, _, _, routing) =
                    self.run_seq_internal(prompt, st.as_burn_mut()?, None, false, true)?;
                pcache.insert(prompt.clone(), self.snapshot(&st));
                (logits, st, routing)
            }
        } else {
            let mut st = self.init_state()?;
            let (logits, _, _, routing) =
                self.run_seq_internal(prompt, st.as_burn_mut()?, None, false, req.return_routing)?;
            (logits, st, routing)
        };

        let last_prompt_logits = prefill_logits.last_row().to_vec();
        let snap = self.snapshot(&prefill_state);
        let mut lane_states: Vec<EngineState> = (0..g).map(|_| self.restore(&snap)).collect();
        let mut cur_logits: Vec<Vec<f32>> = (0..g).map(|_| last_prompt_logits.clone()).collect();

        let mut rngs: Vec<u64> = (0..g)
            .map(|lane| {
                if lane < req.seeds.len() {
                    req.seeds[lane].max(1)
                } else {
                    let base = req.seeds.first().copied().unwrap_or(42);
                    base.wrapping_add((lane as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .max(1)
                }
            })
            .collect();

        let mut token_ids: Vec<Vec<u32>> = vec![Vec::new(); g];
        let mut token_logps: Vec<Vec<f32>> = vec![Vec::new(); g];
        let mut seq_logps: Vec<f64> = vec![0.0_f64; g];
        let mut finished: Vec<bool> = vec![false; g];
        let mut finish_reasons: Vec<String> = vec!["length".to_string(); g];
        let pad_tok = req
            .eos_ids
            .iter()
            .copied()
            .find(|&id| (id as usize) < vocab_size)
            .unwrap_or(0);

        let n_moe_layers = prefill_routing.len();
        // per_layer_lane_steps[layer][lane] = Vec<Vec<u16>> (seq_len steps of top_k)
        let mut per_layer_lane_steps: Vec<Vec<Vec<Vec<u16>>>> =
            if req.return_routing && n_moe_layers > 0 {
                prefill_routing
                    .into_iter()
                    .map(|layer_prompt_steps| vec![layer_prompt_steps; g])
                    .collect()
            } else {
                Vec::new()
            };

        for step_idx in 0..req.max_new_tokens {
            let mut next_tokens = vec![pad_tok; g];
            let mut all_done = true;

            for lane in 0..g {
                if finished[lane] {
                    continue;
                }
                let (tok, logp_f64) = sample_row_with_logp(
                    &cur_logits[lane],
                    req.temperature,
                    req.top_k,
                    req.top_p,
                    &mut rngs[lane],
                );
                token_ids[lane].push(tok);
                seq_logps[lane] += logp_f64;
                if req.return_logprobs {
                    token_logps[lane].push(logp_f64 as f32);
                }
                next_tokens[lane] = tok;
                if req.eos_ids.contains(&tok) {
                    finished[lane] = true;
                    finish_reasons[lane] = "stop".to_string();
                } else {
                    all_done = false;
                }
            }

            if all_done || step_idx + 1 >= req.max_new_tokens {
                break;
            }

            let want_r = req.return_routing && n_moe_layers > 0;
            for lane in 0..g {
                if finished[lane] && !want_r {
                    continue;
                }
                let (next_l, step_r) = self.step_internal(
                    next_tokens[lane],
                    lane_states[lane].as_burn_mut()?,
                    want_r,
                )?;
                cur_logits[lane] = next_l;
                if want_r {
                    for (m, r) in step_r.into_iter().enumerate() {
                        per_layer_lane_steps[m][lane].push(r);
                    }
                }
            }
        }

        let routing = if req.return_routing && n_moe_layers > 0 {
            let top_k = self.config.top_k.min(self.config.n_experts);
            let seq_len = per_layer_lane_steps[0][0].len();
            let mut data = Vec::with_capacity(n_moe_layers * g * seq_len * top_k);
            for layer_lanes in &per_layer_lane_steps {
                for lane_steps in layer_lanes {
                    for step_ids in lane_steps {
                        data.extend_from_slice(step_ids);
                    }
                }
            }
            Some(RolloutRoutingCapture {
                n_layers: n_moe_layers,
                group_size: g,
                seq_len,
                top_k,
                data,
            })
        } else {
            None
        };

        let lanes = (0..g)
            .map(|lane| RolloutLaneOutput {
                token_ids: std::mem::take(&mut token_ids[lane]),
                token_logps: std::mem::take(&mut token_logps[lane]),
                seq_logp: seq_logps[lane],
                finish_reason: std::mem::take(&mut finish_reasons[lane]),
            })
            .collect();

        Ok(RolloutGroupOutput {
            lanes,
            prompt_prefill_count: 1,
            routing,
        })
    }
}

#[inline]
fn next_uniform_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / ((1u64 << 53) as f64)
}

fn sample_row_with_logp(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng_state: &mut u64,
) -> (u32, f64) {
    let raw_max = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
    let raw_sum: f64 = logits.iter().map(|&v| ((v as f64) - raw_max).exp()).sum();
    let raw_lse = raw_max + raw_sum.ln();

    if temperature <= 0.0 {
        let tok = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx);
        let logp = (logits[tok] as f64) - raw_lse;
        return (tok as u32, logp);
    }

    let inv_t = 1.0 / (temperature as f64);
    let mut scored: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v as f64) * inv_t))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if top_k > 0 && top_k < scored.len() {
        scored.truncate(top_k);
    }

    let max_s = scored[0].1;
    let mut probs: Vec<(usize, f64)> = scored
        .iter()
        .map(|&(i, s)| (i, (s - max_s).exp()))
        .collect();
    let sum_p: f64 = probs.iter().map(|&(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    if top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u = next_uniform_f64(rng_state);
    let mut acc = 0.0_f64;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            chosen = idx;
            break;
        }
    }
    let logp = (logits[chosen] as f64) - raw_lse;
    (chosen as u32, logp)
}

impl Engine for BurnGorgonEngine {
    fn init_state(&self) -> Result<EngineState> {
        let st = match &self.inner {
            BurnEngineInner::Cpu(m) => m.init_state(),
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => m.init_state::<gpu_model::MetalCodec>(),
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => m.init_state::<gpu_model::CudaCodec>(),
        };
        Ok(EngineState::Burn(st))
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
        let mut state = self.init_state()?;
        let (logits, _, _, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, None, false, false)?;
        Ok((logits, state))
    }

    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> Result<EngineLogits> {
        let (logits, _, _, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, None, false, false)?;
        Ok(logits)
    }

    fn step(&mut self, token: u32, state: &mut EngineState) -> Result<EngineLogits> {
        let (logits, _) = self.step_internal(token, state.as_burn_mut()?, false)?;
        Ok(EngineLogits::from_step_vec(logits))
    }

    fn step_greedy(&mut self, token: u32, state: &mut EngineState) -> Result<u32> {
        let st = state.as_burn_mut()?;
        match &self.inner {
            BurnEngineInner::Cpu(m) => {
                let (logits, _, _) = m.step_one(token, st, false, None, None)?;
                Ok(crate::engine::greedy_argmax_f32(&logits))
            }
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => m.step_greedy_one::<gpu_model::MetalCodec>(token, st),
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => m.step_greedy_one::<gpu_model::CudaCodec>(token, st),
        }
    }

    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput> {
        let (logits, replay, max_active_experts, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, moe_budget, true, false)?;
        Ok(VerifyBlockOutput {
            logits,
            replay: ReplayBuffer::Burn(
                replay.expect("capture_replay=true always yields BurnReplayBuffer"),
            ),
            max_active_experts,
        })
    }

    fn verify_block_greedy(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockGreedyOutput> {
        self.verify_block_greedy_internal(tokens, state.as_burn_mut()?, moe_budget)
    }

    fn commit_verify_block(
        &self,
        state: &mut EngineState,
        replay: &ReplayBuffer,
        accepted: usize,
    ) -> Result<()> {
        let st = state.as_burn_mut()?;
        let rep = replay.as_burn()?;
        match &self.inner {
            BurnEngineInner::Cpu(m) => m.commit_verify_block(st, rep, accepted),
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => {
                m.commit_verify_block::<gpu_model::MetalCodec>(st, rep, accepted)
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => {
                m.commit_verify_block::<gpu_model::CudaCodec>(st, rep, accepted)
            }
        }
    }

    fn draft_mtp(&self, state: &EngineState, last_token: u32, max_k: usize) -> Result<Vec<u32>> {
        let st = state.as_burn()?;
        match &self.inner {
            BurnEngineInner::Cpu(m) => m.draft_mtp(st, last_token, max_k),
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => {
                m.draft_mtp::<gpu_model::MetalCodec>(st, last_token, max_k)
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => m.draft_mtp::<gpu_model::CudaCodec>(st, last_token, max_k),
        }
    }

    fn snapshot(&self, state: &EngineState) -> StateSnapshot {
        let snap_state = match state {
            EngineState::Burn(st) => {
                let layer_states = st
                    .layer_states
                    .iter()
                    .map(|ls| {
                        ls.to_host_snapshot().unwrap_or_else(|e| {
                            tracing::warn!(
                                "failed to snapshot GPU layer state to host: {e}; falling back to GPU clone"
                            );
                            ls.clone()
                        })
                    })
                    .collect();
                let engram_states = st
                    .engram_states
                    .iter()
                    .map(|es| {
                        es.to_host_snapshot().unwrap_or_else(|e| {
                            tracing::warn!(
                                "failed to snapshot GPU engram state to host: {e}; falling back to GPU clone"
                            );
                            es.clone()
                        })
                    })
                    .collect();
                let last_trunk_hidden = st.last_trunk_hidden.as_ref().map(|h| {
                    h.to_host_snapshot(self.config.d_model).unwrap_or_else(|e| {
                        tracing::warn!(
                            "failed to snapshot GPU last_trunk_hidden to host: {e}; falling back to GPU clone"
                        );
                        h.clone()
                    })
                });
                EngineState::Burn(BurnEngineState {
                    layer_states,
                    engram_states,
                    engram_token_history: st.engram_token_history.clone(),
                    position: st.position,
                    last_trunk_hidden,
                })
            }
        };
        StateSnapshot { state: snap_state }
    }

    fn restore(&self, snapshot: &StateSnapshot) -> EngineState {
        snapshot.state.clone()
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

impl Engine for std::sync::Arc<BurnGorgonEngine> {
    fn init_state(&self) -> Result<EngineState> {
        (**self).init_state()
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
        let mut state = (**self).init_state()?;
        let (logits, _, _, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, None, false, false)?;
        Ok((logits, state))
    }

    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> Result<EngineLogits> {
        let (logits, _, _, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, None, false, false)?;
        Ok(logits)
    }

    fn step(&mut self, token: u32, state: &mut EngineState) -> Result<EngineLogits> {
        let (logits, _) = self.step_internal(token, state.as_burn_mut()?, false)?;
        Ok(EngineLogits::from_step_vec(logits))
    }

    fn step_greedy(&mut self, token: u32, state: &mut EngineState) -> Result<u32> {
        let st = state.as_burn_mut()?;
        match &self.inner {
            BurnEngineInner::Cpu(m) => {
                let (logits, _, _) = m.step_one(token, st, false, None, None)?;
                Ok(crate::engine::greedy_argmax_f32(&logits))
            }
            #[cfg(feature = "burn-metal")]
            BurnEngineInner::Metal(m) => m.step_greedy_one::<gpu_model::MetalCodec>(token, st),
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => m.step_greedy_one::<gpu_model::CudaCodec>(token, st),
        }
    }

    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput> {
        let (logits, replay, max_active_experts, _) =
            self.run_seq_internal(tokens, state.as_burn_mut()?, moe_budget, true, false)?;
        Ok(VerifyBlockOutput {
            logits,
            replay: ReplayBuffer::Burn(
                replay.expect("capture_replay=true always yields BurnReplayBuffer"),
            ),
            max_active_experts,
        })
    }

    fn verify_block_greedy(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockGreedyOutput> {
        (**self).verify_block_greedy_internal(tokens, state.as_burn_mut()?, moe_budget)
    }

    fn commit_verify_block(
        &self,
        state: &mut EngineState,
        replay: &ReplayBuffer,
        accepted: usize,
    ) -> Result<()> {
        (**self).commit_verify_block(state, replay, accepted)
    }

    fn draft_mtp(&self, state: &EngineState, last_token: u32, max_k: usize) -> Result<Vec<u32>> {
        (**self).draft_mtp(state, last_token, max_k)
    }

    fn snapshot(&self, state: &EngineState) -> StateSnapshot {
        (**self).snapshot(state)
    }

    fn restore(&self, snapshot: &StateSnapshot) -> EngineState {
        (**self).restore(snapshot)
    }

    fn config(&self) -> &ModelConfig {
        (**self).config()
    }

    fn vocab_size(&self) -> usize {
        (**self).vocab_size()
    }
}
