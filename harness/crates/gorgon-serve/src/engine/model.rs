//! Full Candle Gorgon 0.1.0 model (`CandleGorgonEngine`) implementing the `Engine` trait.
//!
//! Supports:
//! - Paired `[Mixer + MoE]` and sequential block modes
//! - Mamba-2 (SSD chunked scan + step + ReplaySSM rollback) and optional GDN-2
//! - Gated GQA with RoPE, optional QK-Norm, sigmoid output gate, and truncatable KV cache
//! - SwiGLU MoE with shared experts, optional Stable LatentMoE, and MoE-Spec budget cap
//! - Engram conditional N-gram memory (native `u64` SplitMix64 + safe INT8/fp32 tables)
//! - Optional Block Attention Residuals (`use_block_attn_res`, `"layer"` and `"sublayer"`)
//! - Optional Soft-MTP sequential draft heads (`mtp_depth > 0`)
//! - Tied or untied `lm_head`

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor, D};

use crate::engine::attention::{AttentionBlock, AttentionState};
use crate::engine::config::ModelConfig;
use crate::engine::engram::{compute_engram_indices, EngramBlock, EngramBlockState, EngramReplay};
use crate::engine::gdn2::Gdn2Block;
use crate::engine::mamba2::{MambaBlock, MambaState};
use crate::engine::moe::{routing_tensor_to_u16, Expert, LatentMoEProj, MoEBlock};
use crate::engine::ops::RmsNorm;
use crate::engine::quant::{EngramTable, LinearLayer, WeightPrecision, WeightStore};
use crate::engine::{
    BatchedEngineState, CandleEngineState, CandleReplayBuffer, Engine, EngineLogits, EngineState,
    LayerReplay, LayerState, ReplayBuffer, RolloutGroupOutput, RolloutGroupRequest,
    RolloutLaneOutput, RolloutRoutingCapture, StateSnapshot, VerifyBlockOutput,
};
use crate::error::{Result, ServeError};
use crate::prefix_cache::PrefixStateCache;

/// Block Attention Residuals (#547) matching `src/model/cuda_backend.py::BlockAttnRes`.
#[derive(Debug, Clone)]
pub struct BlockAttnRes {
    pub key_norm: RmsNorm,
    pub queries: Vec<Tensor>,
    pub block_size: usize,
    pub sublayer_granularity: bool,
}

impl BlockAttnRes {
    pub fn load(store: &WeightStore, config: &ModelConfig) -> Result<Self> {
        let key_norm = RmsNorm::new(store.get_f32("attn_res.key_norm.weight")?);
        let n_reads = config.attn_res_n_reads();
        let mut queries = Vec::with_capacity(n_reads);
        for i in 0..n_reads {
            queries.push(store.get_f32(&format!("attn_res.queries.{i}.weight"))?);
        }
        Ok(Self {
            key_norm,
            queries,
            block_size: config.attn_res_block_size,
            sublayer_granularity: config.attn_res_granularity == "sublayer",
        })
    }

    pub fn read(
        &self,
        read_idx: usize,
        bank: &[Tensor],
        partial: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut entries: Vec<&Tensor> = bank.iter().collect();
        if let Some(p) = partial {
            entries.push(p);
        }
        let v = Tensor::stack(&entries, 0)?; // (M, ..., d_model)
        let k = self.key_norm.forward(&v)?; // (M, ..., d_model)
        let w = &self.queries[read_idx]; // (d_model,)
        let logits = k.broadcast_mul(w)?.sum(D::Minus1)?; // (M, ...)
        let alpha = candle_nn::ops::softmax(&logits.to_dtype(DType::F32)?, 0)?; // (M, ...)
        let out = v.broadcast_mul(&alpha.unsqueeze(D::Minus1)?)?.sum(0)?;
        Ok(out)
    }
}

/// Optional Soft-MTP sequential draft head (`mtp_depth > 0`).
#[derive(Debug, Clone)]
pub struct MtpBlock {
    pub norm_h: RmsNorm,
    pub norm_e: RmsNorm,
    pub proj: LinearLayer,
    pub layer: MambaBlock,
    pub norm_f: RmsNorm,
}

impl MtpBlock {
    pub fn load(store: &WeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        Ok(Self {
            norm_h: RmsNorm::new(store.get_f32(&format!("{prefix}.norm_h.weight"))?),
            norm_e: RmsNorm::new(store.get_f32(&format!("{prefix}.norm_e.weight"))?),
            proj: store.get_linear(&format!("{prefix}.proj"), false)?,
            layer: MambaBlock::load(store, &format!("{prefix}.layer"), config)?,
            norm_f: RmsNorm::new(store.get_f32(&format!("{prefix}.norm_f.weight"))?),
        })
    }

    pub fn step_draft(
        &self,
        h: &Tensor,
        embed: &Tensor,
        state: &MambaState,
        head_weight: &Tensor,
    ) -> Result<(Tensor, MambaState, Tensor)> {
        let hn = self.norm_h.forward(h)?;
        let en = self.norm_e.forward(embed)?;
        let he = Tensor::cat(&[&hn, &en], D::Minus1)?;
        let x = self.proj.forward(&he)?;
        let (out, next_state) = self.layer.step(&x, state, false)?;
        let h_out = self.norm_f.forward(&out)?;
        let logits = h_out
            .contiguous()?
            .matmul(&head_weight.t()?.contiguous()?)?;
        Ok((logits, next_state, h_out))
    }
}

#[derive(Debug, Clone)]
pub enum MixerLayer {
    Mamba2(Box<MambaBlock>),
    Gdn2(Box<Gdn2Block>),
    Attention(Box<AttentionBlock>),
}

impl MixerLayer {
    pub fn init_state(&self, device: &Device) -> Result<LayerState> {
        match self {
            Self::Mamba2(m) => Ok(LayerState::Mamba2(m.init_state(device)?)),
            Self::Gdn2(g) => Ok(LayerState::Gdn2(g.init_state(device)?)),
            Self::Attention(_) => Ok(LayerState::Attention(AttentionState::empty())),
        }
    }

    pub fn forward_prefill(
        &self,
        x: &Tensor,
        state: Option<&LayerState>,
        return_delta: bool,
        capture_replay: bool,
    ) -> Result<(Tensor, LayerState, Option<LayerReplay>)> {
        match self {
            Self::Mamba2(m) => {
                let st = match state {
                    Some(LayerState::Mamba2(s)) => Some(s),
                    _ => None,
                };
                let (y, ns, rep) = m.forward_prefill(x, st, return_delta, capture_replay)?;
                Ok((y, LayerState::Mamba2(ns), rep.map(LayerReplay::Mamba2)))
            }
            Self::Gdn2(g) => {
                let st = match state {
                    Some(LayerState::Gdn2(s)) => Some(s),
                    _ => None,
                };
                let (y, ns, rep) = g.forward_prefill(x, st, return_delta, capture_replay)?;
                Ok((y, LayerState::Gdn2(ns), rep.map(LayerReplay::Gdn2)))
            }
            Self::Attention(a) => {
                let st = match state {
                    Some(LayerState::Attention(s)) => Some(s),
                    _ => None,
                };
                let pre_len = st.map_or(0, AttentionState::seq_len);
                let (y, ns) = a.forward_prefill(x, st, return_delta)?;
                let rep = if capture_replay {
                    Some(LayerReplay::Attention { pre_len })
                } else {
                    None
                };
                Ok((y, LayerState::Attention(ns), rep))
            }
        }
    }

    pub fn step(
        &self,
        x: &Tensor,
        state: &LayerState,
        return_delta: bool,
    ) -> Result<(Tensor, LayerState)> {
        match (self, state) {
            (Self::Mamba2(m), LayerState::Mamba2(s)) => {
                let (y, ns) = m.step(x, s, return_delta)?;
                Ok((y, LayerState::Mamba2(ns)))
            }
            (Self::Gdn2(g), LayerState::Gdn2(s)) => {
                let (y, ns) = g.step(x, s, return_delta)?;
                Ok((y, LayerState::Gdn2(ns)))
            }
            (Self::Attention(a), LayerState::Attention(s)) => {
                let (y, ns) = a.step(x, s, return_delta)?;
                Ok((y, LayerState::Attention(ns)))
            }
            _ => Err(ServeError::State(
                "layer state variant mismatch in MixerLayer::step".to_string(),
            )),
        }
    }

    pub fn rollback(
        &self,
        state: &mut LayerState,
        replay: &LayerReplay,
        accepted: usize,
    ) -> Result<()> {
        match (self, state, replay) {
            (Self::Mamba2(m), LayerState::Mamba2(st), LayerReplay::Mamba2(rep)) => {
                *st = m.rollback_state(rep, accepted)?;
                Ok(())
            }
            (Self::Gdn2(g), LayerState::Gdn2(st), LayerReplay::Gdn2(rep)) => {
                *st = g.rollback_state(rep, accepted)?;
                Ok(())
            }
            (Self::Attention(_), LayerState::Attention(st), LayerReplay::Attention { pre_len }) => {
                st.truncate(pre_len + accepted)
            }
            _ => Err(ServeError::State(
                "layer rollback variant mismatch".to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub enum LayerBlock {
    Paired {
        mixer: Box<MixerLayer>,
        moe: Box<MoEBlock>,
    },
    Mixer(Box<MixerLayer>),
    MoE(Box<MoEBlock>),
}

impl LayerBlock {
    pub fn init_state(&self, device: &Device) -> Result<LayerState> {
        match self {
            Self::Paired { mixer, .. } | Self::Mixer(mixer) => mixer.init_state(device),
            Self::MoE(_) => Ok(LayerState::Stateless),
        }
    }
}

/// Pure-Rust Candle implementation of Gorgon 0.1.0.
#[derive(Debug, Clone)]
pub struct CandleGorgonEngine {
    pub config: ModelConfig,
    pub device: Device,
    pub embedding: Tensor,
    pub layers: Vec<LayerBlock>,
    pub engram_blocks: Vec<EngramBlock>,
    pub engram_layer_map: HashMap<usize, usize>,
    pub attn_res: Option<BlockAttnRes>,
    pub norm_f: RmsNorm,
    pub lm_head: Option<LinearLayer>,
    pub mtp_blocks: Vec<MtpBlock>,
}

impl CandleGorgonEngine {
    /// Load a Gorgon 0.1.0 checkpoint from `<weights>.safetensors` and `<config>.json` in `f32`.
    pub fn load_from_files(
        weights_path: &Path,
        config_path: Option<&Path>,
        device: Device,
    ) -> Result<Self> {
        Self::load_from_files_with_options(
            weights_path,
            config_path,
            device,
            WeightPrecision::F32,
            false,
        )
    }

    /// Load a Gorgon 0.1.0 checkpoint with explicit weight precision (`f32`/`f16`/`bf16`)
    /// and optional on-load materialization of quantized linears.
    pub fn load_from_files_with_options(
        weights_path: &Path,
        config_path: Option<&Path>,
        device: Device,
        precision: WeightPrecision,
        materialize_quant: bool,
    ) -> Result<Self> {
        let cfg_path = match config_path {
            Some(p) => p.to_path_buf(),
            None => ModelConfig::sidecar_path_for(weights_path),
        };
        let config = ModelConfig::from_file(&cfg_path)?;
        let store = WeightStore::from_file(weights_path, config.quant.clone(), device.clone())?
            .with_options(precision, materialize_quant);
        Self::load_from_store(config, &store)
    }

    /// Load from an already-opened `WeightStore` and `ModelConfig`.
    pub fn load_from_store(config: ModelConfig, store: &WeightStore) -> Result<Self> {
        config.validate()?;
        let device = store.device().clone();
        let embedding = store.get_embedding_weight("embedding")?;
        let route_biases = store.get_route_biases()?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let prefix = format!("layers.{i}");
            let layer = if config.block_mode == "paired" {
                let mixer_prefix = format!("{prefix}.mixer");
                let mixer = if config.is_attention_layer(i) {
                    MixerLayer::Attention(Box::new(AttentionBlock::load(
                        store,
                        &mixer_prefix,
                        &config,
                    )?))
                } else if config.recurrent_mixer == "gdn2" {
                    MixerLayer::Gdn2(Box::new(Gdn2Block::load(store, &mixer_prefix, &config)?))
                } else {
                    MixerLayer::Mamba2(Box::new(MambaBlock::load(store, &mixer_prefix, &config)?))
                };
                let moe = MoEBlock::load(
                    store,
                    &format!("{prefix}.moe"),
                    &config,
                    route_biases.get(&i).cloned(),
                )?;
                LayerBlock::Paired {
                    mixer: Box::new(mixer),
                    moe: Box::new(moe),
                }
            } else if config.is_attention_layer(i) {
                LayerBlock::Mixer(Box::new(MixerLayer::Attention(Box::new(
                    AttentionBlock::load(store, &prefix, &config)?,
                ))))
            } else if config.is_moe_layer(i) {
                LayerBlock::MoE(Box::new(MoEBlock::load(
                    store,
                    &prefix,
                    &config,
                    route_biases.get(&i).cloned(),
                )?))
            } else if config.recurrent_mixer == "gdn2" {
                LayerBlock::Mixer(Box::new(MixerLayer::Gdn2(Box::new(Gdn2Block::load(
                    store, &prefix, &config,
                )?))))
            } else {
                LayerBlock::Mixer(Box::new(MixerLayer::Mamba2(Box::new(MambaBlock::load(
                    store, &prefix, &config,
                )?))))
            };
            layers.push(layer);
        }

        let mut engram_blocks = Vec::new();
        let mut engram_layer_map = HashMap::new();
        if config.use_engram {
            if let Some(ref elayers) = config.engram_layers {
                for (e_idx, &layer_idx) in elayers.iter().enumerate() {
                    engram_blocks.push(EngramBlock::load(
                        store,
                        &format!("engram_blocks.{e_idx}"),
                        &config,
                    )?);
                    engram_layer_map.insert(layer_idx, e_idx);
                }
            }
        }

        let attn_res = if config.use_block_attn_res {
            Some(BlockAttnRes::load(store, &config)?)
        } else {
            None
        };

        let norm_f = RmsNorm::new(store.get_f32("norm_f.weight")?);
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(store.get_linear("lm_head", false)?)
        };

        let mut mtp_blocks = Vec::new();
        for k in 0..config.mtp_depth {
            let prefix = format!("mtp_blocks.{k}");
            if store.contains(&format!("{prefix}.norm_h.weight"))? {
                mtp_blocks.push(MtpBlock::load(store, &prefix, &config)?);
            }
        }

        Ok(Self {
            config,
            device,
            embedding,
            layers,
            engram_blocks,
            engram_layer_map,
            attn_res,
            norm_f,
            lm_head,
            mtp_blocks,
        })
    }

    /// Construct a deterministic small synthetic `CandleGorgonEngine` for tests.
    pub fn new_random_for_test(config: ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let device = Device::Cpu;
        let mut rng = TestRng(seed.max(1));

        let embed_scale = 1.0 / (config.d_model as f32).sqrt();
        let embedding = rng.tensor(&[config.vocab_size, config.d_model], embed_scale, &device)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let layer = if config.block_mode == "paired" {
                let mixer = if config.is_attention_layer(i) {
                    MixerLayer::Attention(Box::new(make_random_attn(&config, &mut rng, &device)?))
                } else if config.recurrent_mixer == "gdn2" {
                    MixerLayer::Gdn2(Box::new(make_random_gdn2(&config, &mut rng, &device)?))
                } else {
                    MixerLayer::Mamba2(Box::new(make_random_mamba2(&config, &mut rng, &device)?))
                };
                let moe = make_random_moe(&config, &mut rng, &device)?;
                LayerBlock::Paired {
                    mixer: Box::new(mixer),
                    moe: Box::new(moe),
                }
            } else if config.is_attention_layer(i) {
                LayerBlock::Mixer(Box::new(MixerLayer::Attention(Box::new(make_random_attn(
                    &config, &mut rng, &device,
                )?))))
            } else if config.is_moe_layer(i) {
                LayerBlock::MoE(Box::new(make_random_moe(&config, &mut rng, &device)?))
            } else if config.recurrent_mixer == "gdn2" {
                LayerBlock::Mixer(Box::new(MixerLayer::Gdn2(Box::new(make_random_gdn2(
                    &config, &mut rng, &device,
                )?))))
            } else {
                LayerBlock::Mixer(Box::new(MixerLayer::Mamba2(Box::new(make_random_mamba2(
                    &config, &mut rng, &device,
                )?))))
            };
            layers.push(layer);
        }

        let mut engram_blocks = Vec::new();
        let mut engram_layer_map = HashMap::new();
        if config.use_engram {
            if let Some(ref elayers) = config.engram_layers {
                for (e_idx, &layer_idx) in elayers.iter().enumerate() {
                    engram_blocks.push(make_random_engram(&config, &mut rng, &device)?);
                    engram_layer_map.insert(layer_idx, e_idx);
                }
            }
        }

        let attn_res = if config.use_block_attn_res {
            let n_reads = config.attn_res_n_reads();
            let mut queries = Vec::with_capacity(n_reads);
            for _ in 0..n_reads {
                queries.push(rng.tensor(&[config.d_model], 0.05, &device)?);
            }
            Some(BlockAttnRes {
                key_norm: RmsNorm::new(Tensor::ones(config.d_model, DType::F32, &device)?),
                queries,
                block_size: config.attn_res_block_size,
                sublayer_granularity: config.attn_res_granularity == "sublayer",
            })
        } else {
            None
        };

        let norm_f = RmsNorm::new(Tensor::ones(config.d_model, DType::F32, &device)?);
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(LinearLayer::dense(
                rng.tensor(&[config.vocab_size, config.d_model], 0.05, &device)?,
                None,
            ))
        };

        let mut mtp_blocks = Vec::new();
        for _ in 0..config.mtp_depth {
            mtp_blocks.push(MtpBlock {
                norm_h: RmsNorm::new(Tensor::ones(config.d_model, DType::F32, &device)?),
                norm_e: RmsNorm::new(Tensor::ones(config.d_model, DType::F32, &device)?),
                proj: LinearLayer::dense(
                    rng.tensor(&[config.d_model, 2 * config.d_model], 0.05, &device)?,
                    None,
                ),
                layer: make_random_mamba2(&config, &mut rng, &device)?,
                norm_f: RmsNorm::new(Tensor::ones(config.d_model, DType::F32, &device)?),
            });
        }

        Ok(Self {
            config,
            device,
            embedding,
            layers,
            engram_blocks,
            engram_layer_map,
            attn_res,
            norm_f,
            lm_head,
            mtp_blocks,
        })
    }

    fn embed_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice(tokens, (tokens.len(),), &self.device)?;
        let emb = self.embedding.index_select(&ids, 0)?; // (L, d_model)
        Ok(emb.unsqueeze(0)?) // (1, L, d_model)
    }

    fn head_logits(&self, h: &Tensor) -> Result<Tensor> {
        let hf = self.norm_f.forward(h)?;
        match &self.lm_head {
            Some(head) => head.forward(&hf),
            None => {
                let dims = hf.dims().to_vec();
                let d_model = *dims.last().expect("non-empty dims");
                let rows: usize = dims[..dims.len() - 1].iter().product();
                let flat = hf.reshape((rows, d_model))?;
                let logits = flat
                    .contiguous()?
                    .matmul(&self.embedding.t()?.contiguous()?)?;
                let mut out_dims = dims;
                *out_dims.last_mut().expect("non-empty dims") = self.config.vocab_size;
                Ok(logits.reshape(out_dims.as_slice())?)
            }
        }
    }

    /// Unified sequence forward supporting prefill, stateful suffix prefill, and `verify_block`.
    fn run_sequence(
        &self,
        tokens: &[u32],
        state: &mut CandleEngineState,
        moe_budget: Option<usize>,
        capture_replay: bool,
    ) -> Result<(Tensor, Option<CandleReplayBuffer>, usize)> {
        let (logits, replay, max_active, _) =
            self.run_sequence_with_routing(tokens, state, moe_budget, capture_replay, false)?;
        Ok((logits, replay, max_active))
    }

    fn run_moe_layer(
        moe: &MoEBlock,
        x: &Tensor,
        return_delta: bool,
        moe_budget: Option<usize>,
        capture_replay: bool,
        capture_routing: bool,
        captured_routing: &mut Vec<Tensor>,
    ) -> Result<(Tensor, usize)> {
        if moe_budget.is_none() && !capture_replay {
            let (out, route) = moe.forward_on_device(x, return_delta, capture_routing)?;
            if let Some(r) = route {
                captured_routing.push(r);
            }
            Ok((out, 0))
        } else {
            let (out, active) = moe.forward_with_budget(x, return_delta, moe_budget)?;
            if capture_routing {
                let (_, route) = moe.forward_on_device(x, return_delta, true)?;
                if let Some(r) = route {
                    captured_routing.push(r);
                }
            }
            Ok((out, active))
        }
    }

    /// Sequence forward with optional per-layer on-device MoE routing capture.
    pub fn run_sequence_with_routing(
        &self,
        tokens: &[u32],
        state: &mut CandleEngineState,
        moe_budget: Option<usize>,
        capture_replay: bool,
        capture_routing: bool,
    ) -> Result<(Tensor, Option<CandleReplayBuffer>, usize, Vec<Tensor>)> {
        if tokens.is_empty() {
            return Err(ServeError::BadRequest(
                "cannot run forward on empty token slice".to_string(),
            ));
        }
        let h0 = self.embed_tokens(tokens)?; // (1, L, d_model)
        let mut max_active_experts = 0usize;
        let mut captured_routing: Vec<Tensor> = Vec::new();

        let pre_engram_history = state.engram_token_history.clone();
        let pre_last_trunk_hidden = if capture_replay {
            state.last_trunk_hidden.clone()
        } else {
            None
        };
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

        let mut layer_replays: Vec<Option<LayerReplay>> = if capture_replay {
            vec![None; self.layers.len()]
        } else {
            Vec::new()
        };
        let mut engram_replays: Vec<Option<EngramReplay>> = if capture_replay {
            vec![None; self.engram_blocks.len()]
        } else {
            Vec::new()
        };

        let h_final = if let Some(ref ar) = self.attn_res {
            let mut bank: Vec<Tensor> = vec![h0];
            let mut partial: Option<Tensor> = None;
            if ar.sublayer_granularity {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_mix = ar.read(2 * i, &bank, partial.as_ref())?;
                    let mut e_delta: Option<Tensor> = None;
                    if let (Some(ref indices), Some(&e_idx)) =
                        (&engram_indices, self.engram_layer_map.get(&i))
                    {
                        let (ed, new_est, rep) = self.engram_blocks[e_idx].forward_prefill(
                            &h_mix,
                            indices,
                            Some(&state.engram_states[e_idx]),
                            true,
                            capture_replay,
                        )?;
                        state.engram_states[e_idx] = new_est;
                        if capture_replay {
                            engram_replays[e_idx] = rep;
                        }
                        h_mix = (h_mix + &ed)?;
                        e_delta = Some(ed);
                    }
                    let LayerBlock::Paired { mixer, moe } = layer else {
                        return Err(ServeError::Config(
                            "sublayer BlockAttnRes requires paired block_mode".to_string(),
                        ));
                    };
                    let (mut d_mix, new_ls, rep) = mixer.forward_prefill(
                        &h_mix,
                        Some(&state.layer_states[i]),
                        true,
                        capture_replay,
                    )?;
                    state.layer_states[i] = new_ls;
                    if capture_replay {
                        layer_replays[i] = rep;
                    }
                    if let Some(ed) = e_delta {
                        d_mix = (ed + d_mix)?;
                    }
                    partial = Some(match partial {
                        Some(p) => (p + d_mix)?,
                        None => d_mix,
                    });

                    let h_moe = ar.read(2 * i + 1, &bank, partial.as_ref())?;
                    let (d_moe, active) = Self::run_moe_layer(
                        moe,
                        &h_moe,
                        true,
                        moe_budget,
                        capture_replay,
                        capture_routing,
                        &mut captured_routing,
                    )?;
                    max_active_experts = max_active_experts.max(active);
                    partial = Some((partial.expect("partial initialized") + d_moe)?);

                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(2 * self.layers.len(), &bank, partial.as_ref())?
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_in = ar.read(i, &bank, partial.as_ref())?;
                    let mut e_delta: Option<Tensor> = None;
                    if let (Some(ref indices), Some(&e_idx)) =
                        (&engram_indices, self.engram_layer_map.get(&i))
                    {
                        let (ed, new_est, rep) = self.engram_blocks[e_idx].forward_prefill(
                            &h_in,
                            indices,
                            Some(&state.engram_states[e_idx]),
                            true,
                            capture_replay,
                        )?;
                        state.engram_states[e_idx] = new_est;
                        if capture_replay {
                            engram_replays[e_idx] = rep;
                        }
                        h_in = (h_in + &ed)?;
                        e_delta = Some(ed);
                    }
                    let mut delta = match layer {
                        LayerBlock::Paired { mixer, moe } => {
                            let (d_mix, new_ls, rep) = mixer.forward_prefill(
                                &h_in,
                                Some(&state.layer_states[i]),
                                true,
                                capture_replay,
                            )?;
                            state.layer_states[i] = new_ls;
                            if capture_replay {
                                layer_replays[i] = rep;
                            }
                            let (d_moe, active) = Self::run_moe_layer(
                                moe,
                                &(&h_in + &d_mix)?,
                                true,
                                moe_budget,
                                capture_replay,
                                capture_routing,
                                &mut captured_routing,
                            )?;
                            max_active_experts = max_active_experts.max(active);
                            (d_mix + d_moe)?
                        }
                        LayerBlock::Mixer(mixer) => {
                            let (d_mix, new_ls, rep) = mixer.forward_prefill(
                                &h_in,
                                Some(&state.layer_states[i]),
                                true,
                                capture_replay,
                            )?;
                            state.layer_states[i] = new_ls;
                            if capture_replay {
                                layer_replays[i] = rep;
                            }
                            d_mix
                        }
                        LayerBlock::MoE(moe) => {
                            let (d_moe, active) = Self::run_moe_layer(
                                moe,
                                &h_in,
                                true,
                                moe_budget,
                                capture_replay,
                                capture_routing,
                                &mut captured_routing,
                            )?;
                            max_active_experts = max_active_experts.max(active);
                            d_moe
                        }
                    };
                    if let Some(ed) = e_delta {
                        delta = (ed + delta)?;
                    }
                    partial = Some(match partial {
                        Some(p) => (p + delta)?,
                        None => delta,
                    });
                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(self.layers.len(), &bank, partial.as_ref())?
            }
        } else {
            let mut h = h0;
            for (i, layer) in self.layers.iter().enumerate() {
                if let (Some(ref indices), Some(&e_idx)) =
                    (&engram_indices, self.engram_layer_map.get(&i))
                {
                    let (h_next, new_est, rep) = self.engram_blocks[e_idx].forward_prefill(
                        &h,
                        indices,
                        Some(&state.engram_states[e_idx]),
                        false,
                        capture_replay,
                    )?;
                    state.engram_states[e_idx] = new_est;
                    if capture_replay {
                        engram_replays[e_idx] = rep;
                    }
                    h = h_next;
                }
                h = match layer {
                    LayerBlock::Paired { mixer, moe } => {
                        let (h_mid, new_ls, rep) = mixer.forward_prefill(
                            &h,
                            Some(&state.layer_states[i]),
                            false,
                            capture_replay,
                        )?;
                        state.layer_states[i] = new_ls;
                        if capture_replay {
                            layer_replays[i] = rep;
                        }
                        let (h_out, active) = Self::run_moe_layer(
                            moe,
                            &h_mid,
                            false,
                            moe_budget,
                            capture_replay,
                            capture_routing,
                            &mut captured_routing,
                        )?;
                        max_active_experts = max_active_experts.max(active);
                        h_out
                    }
                    LayerBlock::Mixer(mixer) => {
                        let (h_out, new_ls, rep) = mixer.forward_prefill(
                            &h,
                            Some(&state.layer_states[i]),
                            false,
                            capture_replay,
                        )?;
                        state.layer_states[i] = new_ls;
                        if capture_replay {
                            layer_replays[i] = rep;
                        }
                        h_out
                    }
                    LayerBlock::MoE(moe) => {
                        let (h_out, active) = Self::run_moe_layer(
                            moe,
                            &h,
                            false,
                            moe_budget,
                            capture_replay,
                            capture_routing,
                            &mut captured_routing,
                        )?;
                        max_active_experts = max_active_experts.max(active);
                        h_out
                    }
                };
            }
            h
        };

        let l = tokens.len();
        let last_normed = self.norm_f.forward(&h_final.i((.., l - 1, ..))?)?; // (1, d_model)
        state.last_trunk_hidden = Some(last_normed);
        state.position += l;

        let logits = self.head_logits(&h_final)?; // (1, L, vocab_size)
        let replay = if capture_replay {
            Some(CandleReplayBuffer {
                pre_position: state.position - l,
                tokens: tokens.to_vec(),
                pre_engram_history,
                layer_replays,
                engram_replays,
                pre_last_trunk_hidden,
                trunk_hiddens: Some(self.norm_f.forward(&h_final)?),
            })
        } else {
            None
        };
        Ok((logits, replay, max_active_experts, captured_routing))
    }

    /// Shared single-step trunk forward supporting arbitrary batch size `B >= 1` and
    /// optional per-layer on-device MoE routing capture (zero host syncs).
    fn step_trunk(
        &self,
        h0: Tensor,
        engram_indices: Option<&[Vec<usize>]>,
        layer_states: &mut [LayerState],
        engram_states: &mut [EngramBlockState],
        capture_routing: bool,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut captured_routing = Vec::new();
        let h_final = if let Some(ref ar) = self.attn_res {
            let mut bank: Vec<Tensor> = vec![h0];
            let mut partial: Option<Tensor> = None;
            if ar.sublayer_granularity {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_mix = ar.read(2 * i, &bank, partial.as_ref())?;
                    let mut e_delta: Option<Tensor> = None;
                    if let (Some(indices), Some(&e_idx)) =
                        (engram_indices, self.engram_layer_map.get(&i))
                    {
                        let (ed, new_est) = self.engram_blocks[e_idx].step(
                            &h_mix,
                            indices,
                            &engram_states[e_idx],
                            true,
                        )?;
                        engram_states[e_idx] = new_est;
                        h_mix = (h_mix + &ed)?;
                        e_delta = Some(ed);
                    }
                    let LayerBlock::Paired { mixer, moe } = layer else {
                        return Err(ServeError::Config(
                            "sublayer BlockAttnRes requires paired block_mode".to_string(),
                        ));
                    };
                    let (mut d_mix, new_ls) = mixer.step(&h_mix, &layer_states[i], true)?;
                    layer_states[i] = new_ls;
                    if let Some(ed) = e_delta {
                        d_mix = (ed + d_mix)?;
                    }
                    partial = Some(match partial {
                        Some(p) => (p + d_mix)?,
                        None => d_mix,
                    });

                    let h_moe = ar.read(2 * i + 1, &bank, partial.as_ref())?;
                    let (d_moe, route) = moe.forward_on_device(&h_moe, true, capture_routing)?;
                    if let Some(r) = route {
                        captured_routing.push(r);
                    }
                    partial = Some((partial.expect("partial") + d_moe)?);
                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(2 * self.layers.len(), &bank, partial.as_ref())?
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_in = ar.read(i, &bank, partial.as_ref())?;
                    let mut e_delta: Option<Tensor> = None;
                    if let (Some(indices), Some(&e_idx)) =
                        (engram_indices, self.engram_layer_map.get(&i))
                    {
                        let (ed, new_est) = self.engram_blocks[e_idx].step(
                            &h_in,
                            indices,
                            &engram_states[e_idx],
                            true,
                        )?;
                        engram_states[e_idx] = new_est;
                        h_in = (h_in + &ed)?;
                        e_delta = Some(ed);
                    }
                    let mut delta = match layer {
                        LayerBlock::Paired { mixer, moe } => {
                            let (d_mix, new_ls) = mixer.step(&h_in, &layer_states[i], true)?;
                            layer_states[i] = new_ls;
                            let (d_moe, route) =
                                moe.forward_on_device(&(&h_in + &d_mix)?, true, capture_routing)?;
                            if let Some(r) = route {
                                captured_routing.push(r);
                            }
                            (d_mix + d_moe)?
                        }
                        LayerBlock::Mixer(mixer) => {
                            let (d_mix, new_ls) = mixer.step(&h_in, &layer_states[i], true)?;
                            layer_states[i] = new_ls;
                            d_mix
                        }
                        LayerBlock::MoE(moe) => {
                            let (d_moe, route) =
                                moe.forward_on_device(&h_in, true, capture_routing)?;
                            if let Some(r) = route {
                                captured_routing.push(r);
                            }
                            d_moe
                        }
                    };
                    if let Some(ed) = e_delta {
                        delta = (ed + delta)?;
                    }
                    partial = Some(match partial {
                        Some(p) => (p + delta)?,
                        None => delta,
                    });
                    if (i + 1) % ar.block_size == 0 {
                        bank.push(partial.take().expect("partial"));
                    }
                }
                ar.read(self.layers.len(), &bank, partial.as_ref())?
            }
        } else {
            let mut h = h0;
            for (i, layer) in self.layers.iter().enumerate() {
                if let (Some(indices), Some(&e_idx)) =
                    (engram_indices, self.engram_layer_map.get(&i))
                {
                    let (h_next, new_est) = self.engram_blocks[e_idx].step(
                        &h,
                        indices,
                        &engram_states[e_idx],
                        false,
                    )?;
                    engram_states[e_idx] = new_est;
                    h = h_next;
                }
                h = match layer {
                    LayerBlock::Paired { mixer, moe } => {
                        let (h_mid, new_ls) = mixer.step(&h, &layer_states[i], false)?;
                        layer_states[i] = new_ls;
                        let (h_out, route) =
                            moe.forward_on_device(&h_mid, false, capture_routing)?;
                        if let Some(r) = route {
                            captured_routing.push(r);
                        }
                        h_out
                    }
                    LayerBlock::Mixer(mixer) => {
                        let (h_out, new_ls) = mixer.step(&h, &layer_states[i], false)?;
                        layer_states[i] = new_ls;
                        h_out
                    }
                    LayerBlock::MoE(moe) => {
                        let (h_out, route) = moe.forward_on_device(&h, false, capture_routing)?;
                        if let Some(r) = route {
                            captured_routing.push(r);
                        }
                        h_out
                    }
                };
            }
            h
        };
        Ok((h_final, captured_routing))
    }

    /// Single-token incremental step (`token`) advancing `state`. Returns `(1, vocab_size)` logits.
    pub fn step_token(&self, token: u32, state: &mut CandleEngineState) -> Result<Tensor> {
        let h0 = self.embed_tokens(&[token])?.squeeze(1)?; // (1, d_model)
        let engram_indices = if self.config.use_engram && !self.engram_blocks.is_empty() {
            let (idx, new_hist) = compute_engram_indices(
                &[token],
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

        let (h_final, _) = self.step_trunk(
            h0,
            engram_indices.as_deref(),
            &mut state.layer_states,
            &mut state.engram_states,
            false,
        )?;
        let normed = self.norm_f.forward(&h_final)?;
        state.last_trunk_hidden = Some(normed);
        state.position += 1;
        self.head_logits(&h_final)
    }

    /// Batched (`B = G`) incremental step advancing `BatchedEngineState`.
    ///
    /// Returns `(logits: (B, vocab_size), per_moe_layer_routing: Vec<Tensor (B, top_k) U32>)`.
    pub fn step_batch_with_routing(
        &self,
        tokens: &[u32],
        state: &mut BatchedEngineState,
        capture_routing: bool,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let b = state.batch_size;
        if tokens.len() != b {
            return Err(ServeError::BadRequest(format!(
                "step_batch expected {b} tokens, got {}",
                tokens.len()
            )));
        }
        let ids = Tensor::from_slice(tokens, (b,), &self.device)?;
        let h0 = self.embedding.index_select(&ids, 0)?; // (B, d_model)

        let engram_indices = if self.config.use_engram && !self.engram_blocks.is_empty() {
            let n_tables = self.config.engram_n_tables();
            let mut transposed = vec![vec![0usize; b]; n_tables];
            for (lane, &tok) in tokens.iter().enumerate() {
                let (idx, new_hist) = compute_engram_indices(
                    &[tok],
                    &state.engram_token_histories[lane],
                    &self.config.engram_orders,
                    self.config.engram_n_heads,
                    self.config.engram_table_size,
                );
                state.engram_token_histories[lane] = new_hist;
                for (t, row) in idx.into_iter().enumerate() {
                    transposed[t][lane] = row[0];
                }
            }
            Some(transposed)
        } else {
            None
        };

        let (h_final, captured) = self.step_trunk(
            h0,
            engram_indices.as_deref(),
            &mut state.layer_states,
            &mut state.engram_states,
            capture_routing,
        )?;
        state.position += 1;
        let logits = self.head_logits(&h_final)?;
        Ok((logits, captured))
    }

    /// Prefill a prompt once (`B = 1`, reusing `PrefixStateCache` when available), broadcast
    /// the resulting state to `B = G`, decode `G` lanes in lockstep with per-lane deterministic
    /// seeding and EOS masking, and optionally capture `fp32`/`fp64` log-probabilities and
    /// `u16` R3 MoE routing indices.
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
                    let (logits, _, _, _) = self.run_sequence_with_routing(
                        &prompt[matched..],
                        st.as_candle_mut()?,
                        None,
                        false,
                        false,
                    )?;
                    pcache.insert(prompt.clone(), self.snapshot(&st));
                    (logits, st, Vec::new())
                } else {
                    let mut st = self.init_state()?;
                    let (logits, _, _, _) = self.run_sequence_with_routing(
                        prompt,
                        st.as_candle_mut()?,
                        None,
                        false,
                        false,
                    )?;
                    pcache.insert(prompt.clone(), self.snapshot(&st));
                    (logits, st, Vec::new())
                }
            } else {
                let mut st = self.init_state()?;
                let (logits, _, _, routing) =
                    self.run_sequence_with_routing(prompt, st.as_candle_mut()?, None, false, true)?;
                pcache.insert(prompt.clone(), self.snapshot(&st));
                (logits, st, routing)
            }
        } else {
            let mut st = self.init_state()?;
            let (logits, _, _, routing) = self.run_sequence_with_routing(
                prompt,
                st.as_candle_mut()?,
                None,
                false,
                req.return_routing,
            )?;
            (logits, st, routing)
        };

        // Extract last-token prompt logits (1, V) and broadcast to (G, V).
        let l_out = prefill_logits.dim(1)?;
        let last_prompt_logits = prefill_logits.narrow(1, l_out - 1, 1)?.squeeze(1)?; // (1, V)
        let mut cur_logits = last_prompt_logits.repeat((g, 1))?; // (G, V)

        // 2. Broadcast B = 1 state snapshot to B = G independent lanes.
        let mut batch_state = BatchedEngineState::from_single(&prefill_state, g)?;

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
        let mut seq_logps: Vec<f64> = vec![0.0f64; g];
        let mut finished: Vec<bool> = vec![false; g];
        let mut finish_reasons: Vec<String> = vec!["length".to_string(); g];
        let pad_tok = req
            .eos_ids
            .iter()
            .copied()
            .find(|&id| (id as usize) < vocab_size)
            .unwrap_or(0);

        let n_moe_layers = prefill_routing.len();
        let mut per_layer_steps: Vec<Vec<Tensor>> = if req.return_routing && n_moe_layers > 0 {
            prefill_routing
                .into_iter()
                .map(|r| {
                    // r: (1, P, top_k) -> repeat to (G, P, top_k)
                    let repeated = r.repeat((g, 1, 1))?;
                    Ok(vec![repeated])
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        // 3. Batched B = G decode loop.
        for step_idx in 0..req.max_new_tokens {
            let logits_rows = cur_logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let mut next_tokens = vec![pad_tok; g];
            let mut all_done = true;

            for lane in 0..g {
                if finished[lane] {
                    continue;
                }
                let (tok, logp_f64) = sample_row_with_logp(
                    &logits_rows[lane],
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

            let (next_logits, step_routing) = self.step_batch_with_routing(
                &next_tokens,
                &mut batch_state,
                req.return_routing && n_moe_layers > 0,
            )?;
            cur_logits = next_logits;

            if req.return_routing && n_moe_layers > 0 {
                for (m, r) in step_routing.into_iter().enumerate() {
                    // r: (G, top_k) -> (G, 1, top_k)
                    per_layer_steps[m].push(r.unsqueeze(1)?);
                }
            }
        }

        // 4. Single host transfer for R3 routing capture (if requested).
        let routing = if req.return_routing && n_moe_layers > 0 {
            let mut layer_tensors = Vec::with_capacity(n_moe_layers);
            let mut seq_len = 0usize;
            for chunks in &per_layer_steps {
                let refs: Vec<&Tensor> = chunks.iter().collect();
                let cat = Tensor::cat(&refs, 1)?; // (G, seq_len, top_k)
                seq_len = cat.dim(1)?;
                layer_tensors.push(cat);
            }
            let refs: Vec<&Tensor> = layer_tensors.iter().collect();
            let stacked = Tensor::stack(&refs, 0)?; // (n_moe_layers, G, seq_len, top_k)
            let data = routing_tensor_to_u16(&stacked)?;
            Some(RolloutRoutingCapture {
                n_layers: n_moe_layers,
                group_size: g,
                seq_len,
                top_k: self.config.top_k.min(self.config.n_experts),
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

/// Deterministic SplitMix64 PRNG step returning a uniform float in `[0, 1)`.
#[inline]
fn next_uniform_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / ((1u64 << 53) as f64)
}

/// Sample one token from raw fp32 logits and return `(token_id, raw_log_prob_f64)`.
///
/// The returned log-probability is computed in `f64` over the unmodified raw logits
/// (`logits[tok] - logsumexp(logits)`), matching `scripts/rlvr.py`.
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
        let mut cum = 0.0f64;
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
    let mut acc = 0.0f64;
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

impl Engine for CandleGorgonEngine {
    fn init_state(&self) -> Result<EngineState> {
        let mut layer_states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layer_states.push(layer.init_state(&self.device)?);
        }
        let mut engram_states = Vec::with_capacity(self.engram_blocks.len());
        for eb in &self.engram_blocks {
            engram_states.push(eb.init_state(&self.device)?);
        }
        let hist_len = if self.config.use_engram {
            self.config.engram_max_order().saturating_sub(1)
        } else {
            0
        };
        Ok(EngineState::Candle(CandleEngineState {
            layer_states,
            engram_states,
            engram_token_history: vec![0u32; hist_len],
            position: 0,
            last_trunk_hidden: None,
        }))
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
        let mut state = self.init_state()?;
        let (logits, _, _) = self.run_sequence(tokens, state.as_candle_mut()?, None, false)?;
        Ok((EngineLogits::from_candle_3d(&logits)?, state))
    }

    fn prefill_with_state(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
    ) -> Result<EngineLogits> {
        let (logits, _, _) = self.run_sequence(tokens, state.as_candle_mut()?, None, false)?;
        EngineLogits::from_candle_3d(&logits)
    }

    fn step(&mut self, token: u32, state: &mut EngineState) -> Result<EngineLogits> {
        let logits = self.step_token(token, state.as_candle_mut()?)?;
        EngineLogits::from_candle_2d(&logits)
    }

    fn verify_block(
        &mut self,
        tokens: &[u32],
        state: &mut EngineState,
        moe_budget: Option<usize>,
    ) -> Result<VerifyBlockOutput> {
        let (logits, replay, max_active_experts) =
            self.run_sequence(tokens, state.as_candle_mut()?, moe_budget, true)?;
        Ok(VerifyBlockOutput {
            logits: EngineLogits::from_candle_3d(&logits)?,
            replay: ReplayBuffer::Candle(
                replay.expect("capture_replay=true always yields CandleReplayBuffer"),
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
        let state = state.as_candle_mut()?;
        let replay = replay.as_candle()?;
        let m = replay.tokens.len();
        if accepted > m {
            return Err(ServeError::State(format!(
                "accepted={accepted} exceeds verified block len {m}"
            )));
        }
        if accepted == m {
            // Fast path: all M tokens accepted; state is already exact!
            return Ok(());
        }

        // Roll back each mixer layer via ReplaySSM input buffer or KV truncation.
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref rep) = replay.layer_replays[i] {
                match layer {
                    LayerBlock::Paired { mixer, .. } | LayerBlock::Mixer(mixer) => {
                        mixer.rollback(&mut state.layer_states[i], rep, accepted)?;
                    }
                    LayerBlock::MoE(_) => {}
                }
            }
        }

        // Roll back Engram conv states and token history.
        if self.config.use_engram && !self.engram_blocks.is_empty() {
            for (e_idx, eb) in self.engram_blocks.iter().enumerate() {
                if let Some(ref rep) = replay.engram_replays[e_idx] {
                    state.engram_states[e_idx] = eb.rollback_state(rep, accepted)?;
                }
            }
            let hist_len = self.config.engram_max_order().saturating_sub(1);
            let mut full = replay.pre_engram_history.clone();
            full.extend_from_slice(&replay.tokens[..accepted]);
            if full.len() >= hist_len {
                state.engram_token_history = full[full.len() - hist_len..].to_vec();
            } else {
                let mut padded = vec![0u32; hist_len - full.len()];
                padded.extend_from_slice(&full);
                state.engram_token_history = padded;
            }
        }

        state.position = replay.pre_position + accepted;
        if accepted > 0 {
            if let Some(ref hiddens) = replay.trunk_hiddens {
                state.last_trunk_hidden = Some(hiddens.i((.., accepted - 1, ..))?);
            }
        } else {
            state.last_trunk_hidden = replay.pre_last_trunk_hidden.clone();
        }
        Ok(())
    }

    fn draft_mtp(&self, state: &EngineState, last_token: u32, max_k: usize) -> Result<Vec<u32>> {
        if self.mtp_blocks.is_empty() || max_k == 0 {
            return Ok(Vec::new());
        }
        let state = state.as_candle()?;
        let Some(ref h0) = state.last_trunk_hidden else {
            return Ok(Vec::new());
        };
        let head_weight = match &self.lm_head {
            Some(head) => head.to_dense_weight()?,
            None => self.embedding.clone(),
        };
        let depth = max_k.min(self.mtp_blocks.len());
        let mut drafts = Vec::with_capacity(depth);
        let mut cur_h = h0.clone();
        let mut cur_tok = last_token;
        for mtp in self.mtp_blocks.iter().take(depth) {
            let emb = self.embed_tokens(&[cur_tok])?.squeeze(1)?;
            let st = mtp.layer.init_state(&self.device)?;
            let (logits, _, next_h) = mtp.step_draft(&cur_h, &emb, &st, &head_weight)?;
            let logits_vec = logits.squeeze(0)?.to_vec1::<f32>()?;
            let next_tok = logits_vec
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
            drafts.push(next_tok);
            cur_h = next_h;
            cur_tok = next_tok;
        }
        Ok(drafts)
    }

    fn snapshot(&self, state: &EngineState) -> StateSnapshot {
        StateSnapshot {
            state: state.clone(),
        }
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

// --------------------------------------------------------------------------- //
// Deterministic synthetic weight builder for unit tests
// --------------------------------------------------------------------------- //
struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0) - 1.0
    }

    fn tensor(&mut self, shape: &[usize], scale: f32, device: &Device) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| self.next_f32() * scale).collect();
        Ok(Tensor::from_vec(vals, shape, device)?)
    }
}

fn make_random_mamba2(
    config: &ModelConfig,
    rng: &mut TestRng,
    device: &Device,
) -> Result<MambaBlock> {
    let d_model = config.d_model;
    let d_inner = config.d_inner();
    let dt_rank = config.dt_rank_resolved();
    let h = config.n_heads();
    let d_state = config.d_state;
    let d_conv = config.d_conv;

    let a_log_vals: Vec<f32> = (1..=h).map(|i| (i as f32).ln()).collect();
    let dt_bias_vals: Vec<f32> = (0..h).map(|_| -2.0f32).collect();

    Ok(MambaBlock {
        norm: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        in_proj: LinearLayer::dense(rng.tensor(&[2 * d_inner, d_model], 0.08, device)?, None),
        conv_w: rng.tensor(&[d_inner, 1, d_conv], 0.1, device)?,
        conv_b: rng.tensor(&[d_inner], 0.02, device)?,
        x_proj: LinearLayer::dense(
            rng.tensor(&[dt_rank + 2 * d_state, d_inner], 0.08, device)?,
            None,
        ),
        dt_proj: LinearLayer::dense(
            rng.tensor(&[h, dt_rank], 0.08, device)?,
            Some(Tensor::from_vec(dt_bias_vals, (h,), device)?),
        ),
        a_log: Tensor::from_vec(a_log_vals, (h,), device)?,
        d_skip: Tensor::ones(h, DType::F32, device)?,
        out_proj: LinearLayer::dense(rng.tensor(&[d_model, d_inner], 0.08, device)?, None),
        d_inner,
        d_conv,
        d_state,
        n_heads: h,
        head_dim: config.head_dim,
        dt_rank,
        chunk_size: config.chunk_size_resolved(),
        long_ctx_factor: config.long_ctx_factor,
    })
}

fn make_random_gdn2(config: &ModelConfig, rng: &mut TestRng, device: &Device) -> Result<Gdn2Block> {
    let d_model = config.d_model;
    let h = config.gdn_n_heads_resolved();
    let d = config.gdn_head_dim;
    let d_gdn = config.gdn_d_inner();
    let cw = config.gdn_conv_width;

    Ok(Gdn2Block {
        norm: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        qkv_proj: LinearLayer::dense(rng.tensor(&[3 * d_gdn, d_model], 0.08, device)?, None),
        g_proj: LinearLayer::dense(rng.tensor(&[d_gdn, d_model], 0.08, device)?, None),
        alpha_proj: LinearLayer::dense(
            rng.tensor(&[h, d_model], 0.05, device)?,
            Some(Tensor::from_vec(vec![2.0f32; h], (h,), device)?),
        ),
        b_proj: LinearLayer::dense(
            rng.tensor(&[h, d_model], 0.05, device)?,
            Some(Tensor::zeros(h, DType::F32, device)?),
        ),
        w_proj: LinearLayer::dense(
            rng.tensor(&[h, d_model], 0.05, device)?,
            Some(Tensor::zeros(h, DType::F32, device)?),
        ),
        gamma_proj: if config.gdn_use_trapezoidal {
            Some(LinearLayer::dense(
                rng.tensor(&[h, d_model], 0.05, device)?,
                Some(Tensor::from_vec(vec![-2.0f32; h], (h,), device)?),
            ))
        } else {
            None
        },
        conv_w: rng.tensor(&[3 * d_gdn, 1, cw], 0.1, device)?,
        conv_b: rng.tensor(&[3 * d_gdn], 0.02, device)?,
        out_norm: RmsNorm::new(Tensor::ones(d, DType::F32, device)?),
        out_proj: LinearLayer::dense(rng.tensor(&[d_model, d_gdn], 0.08, device)?, None),
        n_heads: h,
        head_dim: d,
        d_gdn,
        conv_width: cw,
        use_rope: config.gdn_use_rope_phase,
        use_trapezoidal: config.gdn_use_trapezoidal,
    })
}

fn make_random_attn(
    config: &ModelConfig,
    rng: &mut TestRng,
    device: &Device,
) -> Result<AttentionBlock> {
    let d_model = config.d_model;
    let h = config.n_attn_heads_resolved();
    let h_kv = config.n_kv_heads_resolved();
    let dh = config.attn_head_dim();
    let d_attn = h * dh;
    let d_kv = h_kv * dh;

    Ok(AttentionBlock {
        norm: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        qkv_proj: LinearLayer::dense(
            rng.tensor(&[d_attn + 2 * d_kv, d_model], 0.08, device)?,
            None,
        ),
        q_norm: if config.attn_qk_norm {
            Some(RmsNorm::new(Tensor::ones(dh, DType::F32, device)?))
        } else {
            None
        },
        k_norm: if config.attn_qk_norm {
            Some(RmsNorm::new(Tensor::ones(dh, DType::F32, device)?))
        } else {
            None
        },
        g_proj: if config.attn_output_gate {
            Some(LinearLayer::dense(
                rng.tensor(&[d_attn, d_model], 0.08, device)?,
                None,
            ))
        } else {
            None
        },
        o_proj: LinearLayer::dense(rng.tensor(&[d_model, d_attn], 0.08, device)?, None),
        n_heads: h,
        n_kv_heads: h_kv,
        head_dim: dh,
        rope_base: config.rope_base,
    })
}

fn make_random_expert(
    d_in: usize,
    d_ff: usize,
    rng: &mut TestRng,
    device: &Device,
) -> Result<Expert> {
    Ok(Expert {
        gate: LinearLayer::dense(rng.tensor(&[d_ff, d_in], 0.08, device)?, None),
        up: LinearLayer::dense(rng.tensor(&[d_ff, d_in], 0.08, device)?, None),
        down: LinearLayer::dense(rng.tensor(&[d_in, d_ff], 0.08, device)?, None),
    })
}

fn make_random_moe(config: &ModelConfig, rng: &mut TestRng, device: &Device) -> Result<MoEBlock> {
    let d_model = config.d_model;
    let d_ff = config.moe_d_ff_resolved();
    let d_exp = config.moe_expert_dim();
    let latent = if config.moe_latent_dim.is_some() {
        Some(LatentMoEProj {
            down: LinearLayer::dense(rng.tensor(&[d_exp, d_model], 0.08, device)?, None),
            norm: RmsNorm::new(Tensor::ones(d_exp, DType::F32, device)?),
            up: LinearLayer::dense(rng.tensor(&[d_model, d_exp], 0.08, device)?, None),
        })
    } else {
        None
    };
    let mut experts = Vec::with_capacity(config.n_experts);
    for _ in 0..config.n_experts {
        experts.push(make_random_expert(d_exp, d_ff, rng, device)?);
    }
    let mut shared_experts = Vec::with_capacity(config.n_shared_experts);
    for _ in 0..config.n_shared_experts {
        shared_experts.push(make_random_expert(d_model, d_ff, rng, device)?);
    }
    Ok(MoEBlock {
        norm: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        router: LinearLayer::dense(rng.tensor(&[config.n_experts, d_model], 0.1, device)?, None),
        latent,
        experts,
        shared_experts,
        route_bias: None,
        route_bias_tensor: None,
        n_experts: config.n_experts,
        top_k: config.top_k,
    })
}

fn make_random_engram(
    config: &ModelConfig,
    rng: &mut TestRng,
    device: &Device,
) -> Result<EngramBlock> {
    let n_tables = config.engram_n_tables();
    let mut tables = Vec::with_capacity(n_tables);
    for _ in 0..n_tables {
        let w: Vec<f32> = (0..config.engram_table_size * config.engram_head_dim)
            .map(|_| rng.next_f32() * 0.05)
            .collect();
        tables.push(EngramTable::quantize_rowwise_int8(
            &w,
            config.engram_table_size,
            config.engram_head_dim,
        )?);
    }
    let d_engram = config.engram_d_engram();
    let d_model = config.d_model;
    let cw = config.engram_conv_width;
    Ok(EngramBlock {
        tables,
        w_k: LinearLayer::dense(rng.tensor(&[d_model, d_engram], 0.08, device)?, None),
        w_v: LinearLayer::dense(rng.tensor(&[d_model, d_engram], 0.08, device)?, None),
        norm_h: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        norm_k: RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?),
        norm_u: if cw > 0 {
            Some(RmsNorm::new(Tensor::ones(d_model, DType::F32, device)?))
        } else {
            None
        },
        conv_w: if cw > 0 {
            Some(rng.tensor(&[d_model, 1, cw], 0.1, device)?)
        } else {
            None
        },
        conv_b: if cw > 0 {
            Some(rng.tensor(&[d_model], 0.02, device)?)
        } else {
            None
        },
        conv_width: cw,
        d_model,
        head_dim: config.engram_head_dim,
        inv_sqrt_d: 1.0 / (d_model as f64).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_ref = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| x.abs().max(y.abs()))
            .fold(1e-6f32, f32::max);
        max_diff / max_ref
    }

    fn assert_forward_step_parity(cfg: ModelConfig, seed: u64) {
        let mut engine = CandleGorgonEngine::new_random_for_test(cfg, seed).unwrap();
        let tokens = [5u32, 12, 33, 7, 19, 44, 2, 18, 9];

        let (prefill_logits, _st) = engine.prefill(&tokens).unwrap();
        let prefill_vec = prefill_logits.as_slice();
        assert!(prefill_vec.iter().all(|v| v.is_finite()));

        let mut step_state = engine.init_state().unwrap();
        let mut step_all = Vec::new();
        for &tok in &tokens {
            let l = engine.step(tok, &mut step_state).unwrap();
            step_all.extend_from_slice(l.as_slice());
        }

        let err = max_rel_err(prefill_vec, &step_all);
        assert!(
            err < 1e-4,
            "forward == step parity failed: max_rel_err={err}"
        );
    }

    #[test]
    fn engine_paired_mamba2_gated_gqa_moe_engram_parity() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "chunk_size": 4,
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
                "use_engram": true,
                "engram_layers": [1],
                "engram_orders": [2, 3],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 61,
                "engram_conv_width": 4
            }"#,
        )
        .unwrap();
        assert_forward_step_parity(cfg, 101);
    }

    #[test]
    fn engine_v2_plus_gdn2_latent_moe_block_attn_res_parity() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "block_mode": "paired",
                "recurrent_mixer": "gdn2",
                "gdn_head_dim": 16,
                "attn_layers": [3],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1,
                "moe_latent_dim": 16,
                "use_block_attn_res": true,
                "attn_res_block_size": 2,
                "attn_res_granularity": "sublayer",
                "mtp_depth": 2
            }"#,
        )
        .unwrap();
        assert_forward_step_parity(cfg, 202);
    }

    #[test]
    fn engine_sequential_mode_and_block_attn_res_layer_granularity_parity() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "block_mode": "sequential",
                "attn_every": 4,
                "moe_every": 2,
                "n_attn_heads": 4,
                "n_experts": 4,
                "top_k": 2,
                "use_block_attn_res": true,
                "attn_res_block_size": 2,
                "attn_res_granularity": "layer"
            }"#,
        )
        .unwrap();
        assert_forward_step_parity(cfg, 303);
    }
}
