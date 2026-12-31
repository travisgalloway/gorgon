//! Full `BurnGorgonEngine` implementing the backend-agnostic `Engine` trait for CPU, Metal, and CUDA.

use std::collections::HashMap;
use std::path::Path;

use gorgon_kernels::common::rms_norm_cpu;

use crate::engine::burn_engine::attention::{BurnAttentionState, CpuAttentionBlock};
use crate::engine::burn_engine::engram::{BurnEngramReplay, BurnEngramState, CpuEngramBlock};
use crate::engine::burn_engine::gdn2::{BurnGdn2Replay, BurnGdn2State, CpuGdn2Block};
use crate::engine::burn_engine::mamba2::{BurnMambaReplay, CpuMambaBlock, HostMambaState};
use crate::engine::burn_engine::moe::CpuMoEBlock;
use crate::engine::burn_engine::quant::{BurnDevice, BurnEmbedding, BurnWeightStore, CpuLinear};
use crate::engine::config::ModelConfig;
use crate::engine::engram::compute_engram_indices;
use crate::engine::{
    Engine, EngineLogits, EngineState, ReplayBuffer, RolloutGroupOutput, RolloutGroupRequest,
    RolloutLaneOutput, RolloutRoutingCapture, StateSnapshot, VerifyBlockOutput,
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

/// Complete mutable Burn inference state for one session.
#[derive(Debug, Clone)]
pub struct BurnEngineState {
    pub layer_states: Vec<BurnLayerState>,
    pub engram_states: Vec<BurnEngramSlotState>,
    pub engram_token_history: Vec<u32>,
    pub position: usize,
    pub last_trunk_hidden: Option<Vec<f32>>,
}

/// Per-layer ReplaySSM buffer for `BurnGorgonEngine`.
#[derive(Debug, Clone)]
pub enum BurnLayerReplay {
    Mamba2(BurnMambaReplay),
    Gdn2(BurnGdn2Replay),
    Attention { pre_len: usize },
}

/// ReplaySSM buffer captured across all layers during `BurnGorgonEngine::verify_block`.
#[derive(Debug, Clone)]
pub struct BurnReplayBuffer {
    pub pre_position: usize,
    pub tokens: Vec<u32>,
    pub pre_engram_history: Vec<u32>,
    pub layer_replays: Vec<Option<BurnLayerReplay>>,
    pub engram_replays: Vec<Option<BurnEngramReplay>>,
    pub pre_last_trunk_hidden: Option<Vec<f32>>,
    pub trunk_hiddens: Vec<Vec<f32>>,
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
        state.last_trunk_hidden = Some(normed.clone());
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
                    pre_last_trunk_hidden,
                    trunk_hiddens,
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
        // budgeting matches `CandleGorgonEngine::verify_block`.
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
        state.last_trunk_hidden = trunk_hiddens.last().cloned();
        state.position += l;

        let replay = if capture_replay {
            Some(BurnReplayBuffer {
                pre_position,
                tokens: tokens.to_vec(),
                pre_engram_history,
                layer_replays,
                engram_replays,
                pre_last_trunk_hidden,
                trunk_hiddens,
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
            replay.trunk_hiddens.get(accepted - 1).cloned()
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
        let Some(ref h0) = state.last_trunk_hidden else {
            return Ok(Vec::new());
        };
        let depth = max_k.min(self.mtp_blocks.len());
        let mut h = h0.clone();
        let mut cur_tok = last_token;
        let mut drafts = Vec::with_capacity(depth);
        for mtp in self.mtp_blocks.iter().take(depth) {
            let emb = self.embedding.lookup_row(cur_tok)?;
            let mut m_state = mtp.layer.init_state();
            let (logits, h_next) = mtp.step_draft(&h, &emb, &mut m_state, &self.lm_head);
            let next_tok = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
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
        launch_block_attn_res_read, launch_rms_norm, launch_vec_add, launch_vec_copy_to_offset,
    };

    use super::{
        BurnBlockAttnRes, BurnEngineState, BurnEngramSlotState, BurnLayerReplay, BurnLayerState,
        BurnMtpBlock, BurnReplayBuffer, RoutingStep, SeqRunOutput,
    };
    use crate::engine::burn_engine::attention::gpu::{GpuAttentionBlock, GpuAttentionState};
    use crate::engine::burn_engine::engram::gpu::{
        EngramGpuScratch, GpuEngramBlock, GpuEngramState,
    };
    use crate::engine::burn_engine::engram::BurnEngramReplay;
    use crate::engine::burn_engine::gdn2::{BurnGdn2Replay, CpuGdn2Block};
    use crate::engine::burn_engine::mamba2::gpu::{GpuMambaBlock, GpuMambaState, MambaGpuScratch};
    use crate::engine::burn_engine::mamba2::BurnMambaReplay;
    use crate::engine::burn_engine::moe::gpu::{GpuMoEBlock, MoEGpuScratch};
    use crate::engine::burn_engine::quant::gpu::{
        read_f32, upload_f32, zeros_f32, zeros_i32, GpuLinear,
    };
    use crate::engine::burn_engine::quant::{BurnEmbedding, BurnWeightStore, CpuLinear};
    use crate::engine::config::ModelConfig;
    use crate::engine::engram::compute_engram_indices;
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

    /// Pre-allocated reusable GPU scratch buffers for ZERO allocations per `step()`.
    pub struct GpuScratch<R: CubeRuntime> {
        pub x_buf: CubeTensor<R>,
        pub x_alt_buf: CubeTensor<R>,
        pub attn_res_bank: CubeTensor<R>,
        pub attn_res_partial: CubeTensor<R>,
        pub attn_res_in: CubeTensor<R>,
        pub mamba: MambaGpuScratch<R>,
        pub moe: MoEGpuScratch<R>,
        pub engram: EngramGpuScratch<R>,
        pub qkv_buf: CubeTensor<R>,
        pub q_buf: CubeTensor<R>,
        pub g_buf: CubeTensor<R>,
        pub attn_out_buf: CubeTensor<R>,
        pub logits_buf: CubeTensor<R>,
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
            let moe_d_ff = config.moe_d_ff_resolved();
            let d_attn = config.n_attn_heads_resolved() * config.attn_head_dim();
            let d_kv = config.n_kv_heads_resolved() * config.attn_head_dim();
            let qkv_len = (d_attn + 2 * d_kv).max(1);
            let (attn_res_bank_len, attn_res_vec_len) = if config.use_block_attn_res {
                let block_size = config.attn_res_block_size.max(1);
                let max_slots = (config.n_layers / block_size) + 4;
                (max_slots * d_model, d_model)
            } else {
                (1, 1)
            };

            let norm_buf = zeros_f32(d_model, dev);
            let out_buf = zeros_f32(d_model, dev);
            let dummy_bias = zeros_f32(1, dev);

            Self {
                x_buf: zeros_f32(d_model, dev),
                x_alt_buf: zeros_f32(d_model, dev),
                attn_res_bank: zeros_f32(attn_res_bank_len, dev),
                attn_res_partial: zeros_f32(attn_res_vec_len, dev),
                attn_res_in: zeros_f32(attn_res_vec_len, dev),
                mamba: MambaGpuScratch {
                    norm_buf: norm_buf.clone(),
                    in_proj_buf: zeros_f32(2 * d_inner, dev),
                    x_main_buf: zeros_f32(d_inner, dev),
                    z_buf: zeros_f32(d_inner, dev),
                    xc_buf: zeros_f32(d_inner, dev),
                    x_proj_buf: zeros_f32(dt_rank + 2 * d_state, dev),
                    dt_pre_buf: zeros_f32(dt_rank, dev),
                    b_buf: zeros_f32(d_state, dev),
                    c_buf: zeros_f32(d_state, dev),
                    dt_raw_buf: zeros_f32(n_heads, dev),
                    y_buf: zeros_f32(d_inner, dev),
                    out_buf: out_buf.clone(),
                    dummy_bias: dummy_bias.clone(),
                },
                moe: MoEGpuScratch {
                    norm_buf,
                    router_logits_buf: zeros_f32(n_experts, dev),
                    expert_ids_buf: zeros_i32(k_active, dev),
                    expert_weights_buf: zeros_f32(k_active, dev),
                    moe_hidden_buf: zeros_f32(k_active * moe_d_ff, dev),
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
                qkv_buf: zeros_f32(qkv_len, dev),
                q_buf: zeros_f32(d_attn.max(1), dev),
                g_buf: zeros_f32(d_attn.max(1), dev),
                attn_out_buf: zeros_f32(d_attn.max(1), dev),
                logits_buf: zeros_f32(config.vocab_size, dev),
            }
        }
    }

    pub trait MambaStateCodec<R: CubeRuntime> {
        fn wrap(st: GpuMambaState<R>) -> BurnLayerState;
        fn get_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &R::Device,
        ) -> Result<&'a mut GpuMambaState<R>>;
        fn wrap_attn(st: GpuAttentionState<R>) -> BurnLayerState;
        fn get_attn_mut<'a>(
            ls: &'a mut BurnLayerState,
            dev: &R::Device,
        ) -> Result<&'a mut GpuAttentionState<R>>;
        fn wrap_engram(st: GpuEngramState<R>) -> BurnEngramSlotState;
        fn get_engram_mut<'a>(
            es: &'a mut BurnEngramSlotState,
            dev: &R::Device,
        ) -> Result<&'a mut GpuEngramState<R>>;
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
        ) -> Result<&'a mut GpuMambaState<burn::backend::wgpu::WgpuRuntime>> {
            if let BurnLayerState::Mamba2Host(host) = ls {
                let gpu_st = GpuMambaState::from_host(host, dev);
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
        ) -> Result<&'a mut GpuAttentionState<burn::backend::wgpu::WgpuRuntime>> {
            if let BurnLayerState::Attention(host) = ls {
                let gpu_st = GpuAttentionState::from_host(host, dev);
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
        ) -> Result<&'a mut GpuMambaState<burn::backend::cuda::CudaRuntime>> {
            if let BurnLayerState::Mamba2Host(host) = ls {
                let gpu_st = GpuMambaState::from_host(host, dev);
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
        ) -> Result<&'a mut GpuAttentionState<burn::backend::cuda::CudaRuntime>> {
            if let BurnLayerState::Attention(host) = ls {
                let gpu_st = GpuAttentionState::from_host(host, dev);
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
        pub lm_head_cpu: Option<CpuLinear>,
        pub mtp_blocks: Vec<BurnMtpBlock>,
        pub scratch: Mutex<GpuScratch<R>>,
    }

    impl<R: CubeRuntime> GpuGorgonModel<R> {
        pub fn load(config: ModelConfig, store: &BurnWeightStore, dev: R::Device) -> Result<Self> {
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
                    mtp_blocks.push(BurnMtpBlock::load(store, &prefix, &config)?);
                }
            }

            let (lm_head, lm_head_cpu) = if config.tie_embeddings {
                let cpu_h = embedding.to_cpu_linear();
                let gpu_h = GpuLinear::from_cpu(&cpu_h, &dev);
                let keep_cpu = if mtp_blocks.is_empty() {
                    None
                } else {
                    Some(cpu_h)
                };
                (gpu_h, keep_cpu)
            } else {
                let cpu_h = store.get_linear_cpu("lm_head", false)?;
                let gpu_h = GpuLinear::from_cpu(&cpu_h, &dev);
                let keep_cpu = if mtp_blocks.is_empty() {
                    None
                } else {
                    Some(cpu_h)
                };
                (gpu_h, keep_cpu)
            };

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
                lm_head_cpu,
                mtp_blocks,
                scratch,
            })
        }

        pub fn init_state<C: MambaStateCodec<R>>(&self) -> BurnEngineState {
            let mut layer_states = Vec::with_capacity(self.layers.len());
            for layer in &self.layers {
                let ls = match layer {
                    GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer) => {
                        match mixer.as_ref() {
                            GpuMixerLayer::Mamba2(m) => C::wrap(GpuMambaState::zeros(
                                m.d_conv, m.d_inner, m.d_state, &self.dev,
                            )),
                            GpuMixerLayer::Gdn2(g) => BurnLayerState::Gdn2(g.init_state()),
                            GpuMixerLayer::Attention(a) => C::wrap_attn(GpuAttentionState::empty(
                                a.n_kv_heads * a.head_dim,
                                &self.dev,
                            )),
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
            Ok(())
        }

        #[inline]
        fn gpu_attn_res_read(
            ar: &GpuBlockAttnRes<R>,
            scratch: &GpuScratch<R>,
            read_idx: usize,
            bank_len: usize,
            has_partial: bool,
        ) {
            let n_sources = if has_partial {
                launch_vec_copy_to_offset(
                    &scratch.attn_res_partial,
                    &scratch.attn_res_bank,
                    bank_len * ar.d_model,
                    ar.d_model,
                );
                bank_len + 1
            } else {
                bank_len
            };
            launch_block_attn_res_read(
                &scratch.attn_res_bank,
                &ar.key_norm_w,
                &ar.queries[read_idx],
                &scratch.attn_res_in,
                n_sources,
                ar.d_model,
            );
        }

        #[inline]
        fn gpu_attn_res_accum(
            scratch: &GpuScratch<R>,
            delta_buf: &CubeTensor<R>,
            has_partial: &mut bool,
            d_model: usize,
        ) {
            if *has_partial {
                launch_vec_add(
                    &scratch.attn_res_partial,
                    delta_buf,
                    &scratch.x_buf,
                    d_model,
                );
                launch_vec_copy_to_offset(&scratch.x_buf, &scratch.attn_res_partial, 0, d_model);
            } else {
                launch_vec_copy_to_offset(delta_buf, &scratch.attn_res_partial, 0, d_model);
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
            return_delta: bool,
            replay_slot: Option<&mut Option<BurnLayerReplay>>,
        ) -> Result<()> {
            match mixer {
                GpuMixerLayer::Mamba2(m) => {
                    let st = C::get_mut(ls, &self.dev)?;
                    if let Some(slot) = replay_slot {
                        if slot.is_none() {
                            *slot = Some(BurnLayerReplay::Mamba2(BurnMambaReplay {
                                pre_state: st.to_host()?,
                                x_main_seq: Vec::new(),
                                xc_seq: Vec::new(),
                            }));
                        }
                        m.step_gpu(x_ct, st, &scratch.mamba, out_dst, return_delta);
                        let xm = read_f32(&scratch.mamba.x_main_buf, m.d_inner)?;
                        let xc = read_f32(&scratch.mamba.xc_buf, m.d_inner)?;
                        if let Some(BurnLayerReplay::Mamba2(rep)) = slot.as_mut() {
                            rep.x_main_seq.push(xm);
                            rep.xc_seq.push(xc);
                        }
                    } else {
                        m.step_gpu(x_ct, st, &scratch.mamba, out_dst, return_delta);
                    }
                    Ok(())
                }
                GpuMixerLayer::Attention(a) => {
                    let st = C::get_attn_mut(ls, &self.dev)?;
                    if let Some(slot) = replay_slot {
                        if slot.is_none() {
                            *slot = Some(BurnLayerReplay::Attention {
                                pre_len: st.seq_len,
                            });
                        }
                    }
                    a.step_gpu(
                        x_ct,
                        st,
                        &scratch.mamba.norm_buf,
                        &scratch.qkv_buf,
                        &scratch.q_buf,
                        &scratch.g_buf,
                        &scratch.attn_out_buf,
                        &scratch.mamba.out_buf,
                        &scratch.mamba.dummy_bias,
                        out_dst,
                        return_delta,
                    )
                }
                GpuMixerLayer::Gdn2(g) => {
                    let BurnLayerState::Gdn2(st) = ls else {
                        return Err(ServeError::State("expected Gdn2 state".to_string()));
                    };
                    let x_host = read_f32(x_ct, self.config.d_model)?;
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
                    let y_host = g.step(&x_host, st, return_delta);
                    let y_ct = upload_f32(&y_host, &self.dev);
                    gorgon_kernels::common::gpu::launch_vec_slice_copy(
                        &y_ct,
                        out_dst,
                        0,
                        self.config.d_model,
                    );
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
            engram_replays: Option<&mut Vec<Option<BurnEngramReplay>>>,
        ) -> Result<()> {
            let st = C::get_engram_mut(es, &self.dev)?;
            let eb = &self.engram_blocks[e_idx];
            if let Some(ereps) = engram_replays {
                if ereps[e_idx].is_none() {
                    ereps[e_idx] = Some(BurnEngramReplay {
                        pre_conv_state: st.to_host()?.conv_state,
                        un_seq: Vec::new(),
                    });
                }
                eb.step_gpu(h_ct, indices, st, &scratch.engram, out_dst, return_delta)?;
                if eb.conv_width > 0 {
                    let un = read_f32(&scratch.engram.un_buf, eb.d_model)?;
                    if let Some(rep) = ereps[e_idx].as_mut() {
                        rep.un_seq.push(un);
                    }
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
            mut layer_replays: Option<&mut Vec<Option<BurnLayerReplay>>>,
            mut engram_replays: Option<&mut Vec<Option<BurnEngramReplay>>>,
        ) -> Result<(Vec<f32>, Option<Vec<f32>>, RoutingStep)> {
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

            let final_x_ct: CubeTensor<R> = if let Some(ref ar) = self.attn_res_gpu {
                // Zero-host-sync GPU BlockAttnRes: bank[0] = h0, all reads/accumulations stay on GPU.
                let h0_ct = upload_f32(&h0, &self.dev);
                launch_vec_copy_to_offset(&h0_ct, &scratch.attn_res_bank, 0, d_model);
                let mut bank_len: usize = 1;
                let mut has_partial = false;

                if ar.sublayer_granularity {
                    for (i, layer) in self.layers.iter().enumerate() {
                        Self::gpu_attn_res_read(ar, &scratch, 2 * i, bank_len, has_partial);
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
                            launch_vec_add(
                                &scratch.attn_res_in,
                                &scratch.x_alt_buf,
                                &scratch.x_buf,
                                d_model,
                            );
                            launch_vec_copy_to_offset(
                                &scratch.x_buf,
                                &scratch.attn_res_in,
                                0,
                                d_model,
                            );
                            Self::gpu_attn_res_accum(
                                &scratch,
                                &scratch.x_alt_buf,
                                &mut has_partial,
                                d_model,
                            );
                        }
                        let GpuLayerBlock::Paired { mixer, moe } = layer else {
                            return Err(ServeError::Config(
                                "sublayer BlockAttnRes requires paired block_mode".to_string(),
                            ));
                        };
                        self.step_mixer_gpu::<C>(
                            mixer,
                            &scratch.attn_res_in,
                            &mut state.layer_states[i],
                            &scratch,
                            &scratch.x_alt_buf,
                            true,
                            layer_replays.as_mut().map(|r| &mut r[i]),
                        )?;
                        Self::gpu_attn_res_accum(
                            &scratch,
                            &scratch.x_alt_buf,
                            &mut has_partial,
                            d_model,
                        );

                        Self::gpu_attn_res_read(ar, &scratch, 2 * i + 1, bank_len, has_partial);
                        if let Some(r) = moe.step_gpu(
                            &scratch.attn_res_in,
                            &scratch.moe,
                            &scratch.x_alt_buf,
                            true,
                            capture_routing,
                        )? {
                            captured_routing.push(r);
                        }
                        Self::gpu_attn_res_accum(
                            &scratch,
                            &scratch.x_alt_buf,
                            &mut has_partial,
                            d_model,
                        );
                        if (i + 1) % ar.block_size == 0 {
                            launch_vec_copy_to_offset(
                                &scratch.attn_res_partial,
                                &scratch.attn_res_bank,
                                bank_len * d_model,
                                d_model,
                            );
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
                    );
                    scratch.attn_res_in.clone()
                } else {
                    for (i, layer) in self.layers.iter().enumerate() {
                        Self::gpu_attn_res_read(ar, &scratch, i, bank_len, has_partial);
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
                            launch_vec_add(
                                &scratch.attn_res_in,
                                &scratch.x_alt_buf,
                                &scratch.x_buf,
                                d_model,
                            );
                            launch_vec_copy_to_offset(
                                &scratch.x_buf,
                                &scratch.attn_res_in,
                                0,
                                d_model,
                            );
                            Self::gpu_attn_res_accum(
                                &scratch,
                                &scratch.x_alt_buf,
                                &mut has_partial,
                                d_model,
                            );
                        }
                        match layer {
                            GpuLayerBlock::Paired { mixer, moe } => {
                                self.step_mixer_gpu::<C>(
                                    mixer,
                                    &scratch.attn_res_in,
                                    &mut state.layer_states[i],
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    true,
                                    layer_replays.as_mut().map(|r| &mut r[i]),
                                )?;
                                Self::gpu_attn_res_accum(
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    &mut has_partial,
                                    d_model,
                                );
                                launch_vec_add(
                                    &scratch.attn_res_in,
                                    &scratch.x_alt_buf,
                                    &scratch.x_buf,
                                    d_model,
                                );
                                if let Some(r) = moe.step_gpu(
                                    &scratch.x_buf,
                                    &scratch.moe,
                                    &scratch.x_alt_buf,
                                    true,
                                    capture_routing,
                                )? {
                                    captured_routing.push(r);
                                }
                                Self::gpu_attn_res_accum(
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    &mut has_partial,
                                    d_model,
                                );
                            }
                            GpuLayerBlock::Mixer(mixer) => {
                                self.step_mixer_gpu::<C>(
                                    mixer,
                                    &scratch.attn_res_in,
                                    &mut state.layer_states[i],
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    true,
                                    layer_replays.as_mut().map(|r| &mut r[i]),
                                )?;
                                Self::gpu_attn_res_accum(
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    &mut has_partial,
                                    d_model,
                                );
                            }
                            GpuLayerBlock::MoE(moe) => {
                                if let Some(r) = moe.step_gpu(
                                    &scratch.attn_res_in,
                                    &scratch.moe,
                                    &scratch.x_alt_buf,
                                    true,
                                    capture_routing,
                                )? {
                                    captured_routing.push(r);
                                }
                                Self::gpu_attn_res_accum(
                                    &scratch,
                                    &scratch.x_alt_buf,
                                    &mut has_partial,
                                    d_model,
                                );
                            }
                        }
                        if (i + 1) % ar.block_size == 0 {
                            launch_vec_copy_to_offset(
                                &scratch.attn_res_partial,
                                &scratch.attn_res_bank,
                                bank_len * d_model,
                                d_model,
                            );
                            bank_len += 1;
                            has_partial = false;
                        }
                    }
                    Self::gpu_attn_res_read(ar, &scratch, self.layers.len(), bank_len, has_partial);
                    scratch.attn_res_in.clone()
                }
            } else {
                // Zero-allocation ping-pong residual path across all layers (Gorgon 0.1.0!).
                let h0_ct = upload_f32(&h0, &self.dev);
                gorgon_kernels::common::gpu::launch_vec_slice_copy(
                    &h0_ct,
                    &scratch.x_buf,
                    0,
                    d_model,
                );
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
                                layer_replays.as_mut().map(|r| &mut r[i]),
                            )?;
                            cur_is_a = !cur_is_a;

                            let (src2, dst2) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            if let Some(r) =
                                moe.step_gpu(src2, &scratch.moe, dst2, false, capture_routing)?
                            {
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
                                layer_replays.as_mut().map(|r| &mut r[i]),
                            )?;
                            cur_is_a = !cur_is_a;
                        }
                        GpuLayerBlock::MoE(moe) => {
                            let (src, dst) = if cur_is_a {
                                (&scratch.x_buf, &scratch.x_alt_buf)
                            } else {
                                (&scratch.x_alt_buf, &scratch.x_buf)
                            };
                            if let Some(r) =
                                moe.step_gpu(src, &scratch.moe, dst, false, capture_routing)?
                            {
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

            launch_rms_norm(
                &final_x_ct,
                &self.norm_f_w,
                &scratch.mamba.norm_buf,
                1,
                d_model,
                1e-5,
            );
            self.lm_head.gemv(
                &scratch.mamba.norm_buf,
                &scratch.logits_buf,
                &scratch.mamba.dummy_bias,
            );

            // Single read_one at the end of step()!
            let logits = read_f32(&scratch.logits_buf, self.config.vocab_size)?;
            let normed_opt = if !self.mtp_blocks.is_empty() || layer_replays.is_some() {
                let n = read_f32(&scratch.mamba.norm_buf, d_model)?;
                state.last_trunk_hidden = Some(n.clone());
                Some(n)
            } else {
                None
            };
            state.position += 1;
            Ok((logits, normed_opt, captured_routing))
        }

        /// Sequence forward on GPU via `M=1` steps.
        ///
        /// Note: GPU `M=1` fused `indexed_w4_moe` already evaluates only `top_k` active experts
        /// per token with zero host sync, so union budgeting across multi-token blocks
        /// (`moe_budget`) is unbudgeted on GPU.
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
            let mut engram_replays = if capture_replay {
                Some(vec![None; self.engram_blocks.len()])
            } else {
                None
            };
            let mut all_logits = Vec::with_capacity(tokens.len() * self.config.vocab_size);
            let mut trunk_hiddens = Vec::with_capacity(tokens.len());
            let mut per_layer_routing: Vec<Vec<Vec<u16>>> = Vec::new();

            for &tok in tokens {
                let (logits, normed_opt, step_routes) = self.step_one::<C>(
                    tok,
                    state,
                    capture_routing || capture_replay,
                    layer_replays.as_mut(),
                    engram_replays.as_mut(),
                )?;
                all_logits.extend_from_slice(&logits);
                if let Some(n) = normed_opt {
                    if capture_replay {
                        trunk_hiddens.push(n);
                    }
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
            for (i, layer) in self.layers.iter().enumerate() {
                if let Some(ref rep) = replay.layer_replays[i] {
                    match (layer, rep) {
                        (
                            GpuLayerBlock::Paired { mixer, .. } | GpuLayerBlock::Mixer(mixer),
                            BurnLayerReplay::Mamba2(mrep),
                        ) => {
                            if let GpuMixerLayer::Mamba2(mb) = mixer.as_ref() {
                                let rolled = mb.cpu_rollback_helper.rollback_state(mrep, accepted);
                                state.layer_states[i] =
                                    C::wrap(GpuMambaState::from_host(&rolled, &self.dev));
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
                    if let Some(ref rep) = replay.engram_replays[e_idx] {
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
            } else {
                replay.trunk_hiddens.get(accepted - 1).cloned()
            };
            Ok(())
        }

        pub fn draft_mtp(
            &self,
            state: &BurnEngineState,
            last_token: u32,
            max_k: usize,
        ) -> Result<Vec<u32>> {
            if self.mtp_blocks.is_empty() || max_k == 0 {
                return Ok(Vec::new());
            }
            let (Some(ref h0), Some(ref head_cpu)) = (&state.last_trunk_hidden, &self.lm_head_cpu)
            else {
                return Ok(Vec::new());
            };
            let depth = max_k.min(self.mtp_blocks.len());
            let mut h = h0.clone();
            let mut cur_tok = last_token;
            let mut drafts = Vec::with_capacity(depth);
            for mtp in self.mtp_blocks.iter().take(depth) {
                let emb = self.embedding.lookup_row(cur_tok)?;
                let mut m_state = mtp.layer.init_state();
                let (logits, h_next) = mtp.step_draft(&h, &emb, &mut m_state, head_cpu);
                let next_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(idx, _)| idx as u32);
                drafts.push(next_tok);
                cur_tok = next_tok;
                h = h_next;
            }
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
    /// Load a Gorgon checkpoint (`weights.q4.safetensors` or dense `.safetensors`) onto `device`.
    /// Runs a single cold-start kernel warmup pass on GPU devices before returning.
    pub fn load_from_files(
        weights_path: &Path,
        config_path: Option<&Path>,
        device: BurnDevice,
    ) -> Result<Self> {
        device.validate_compiled()?;
        let cfg_path = match config_path {
            Some(p) => p.to_path_buf(),
            None => ModelConfig::sidecar_path_for(weights_path),
        };
        let config = ModelConfig::from_file(&cfg_path)?;
        let store = BurnWeightStore::from_file(weights_path, config.quant.clone())?;
        Self::load_from_store(config, &store, device)
    }

    /// Load from an in-memory `BurnWeightStore` onto `device` (with GPU kernel warmup).
    pub fn load_from_store(
        config: ModelConfig,
        store: &BurnWeightStore,
        device: BurnDevice,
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
                let (logits, _, routes) =
                    m.step_one::<gpu_model::MetalCodec>(token, state, capture_routing, None, None)?;
                Ok((logits, routes))
            }
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => {
                let (logits, _, routes) =
                    m.step_one::<gpu_model::CudaCodec>(token, state, capture_routing, None, None)?;
                Ok((logits, routes))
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
            BurnEngineInner::Metal(m) => m.draft_mtp(st, last_token, max_k),
            #[cfg(feature = "burn-cuda")]
            BurnEngineInner::Cuda(m) => m.draft_mtp(st, last_token, max_k),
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
                EngineState::Burn(BurnEngineState {
                    layer_states,
                    engram_states,
                    engram_token_history: st.engram_token_history.clone(),
                    position: st.position,
                    last_trunk_hidden: st.last_trunk_hidden.clone(),
                })
            }
            other => other.clone(),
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
