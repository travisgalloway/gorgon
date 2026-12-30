//! Gorgon `0.1.0` paired hybrid architecture in Burn:
//! - `AttentionBlock`: 4:1 GQA + RoPE + QK-Norm + SDPA Output Gating
//! - `MoEBlock`: SwiGLU routed experts + shared experts + Loss-Free/ID router bias
//! - `BlockAttnRes`: depth-wise softmax-weighted block residual aggregation
//! - `GorgonHybridLm`: paired `[Mixer (Mamba2 | GQA) + MoE]` stack

use burn::module::{Module, Param};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::{Int, TensorData};
use gorgon_config::ModelConfig;

use crate::model::{LinearParam, Mamba2Block, RmsNorm};

/// Compute RoPE `(cos, sin)` tensors of shape `(1, 1, L, head_dim)`.
fn rope_cos_sin<B: Backend>(
    seq_len: usize,
    head_dim: usize,
    base: f64,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| (-base.ln() * (i as f64) / (half as f64)).exp())
        .collect();
    let mut cos_v = Vec::with_capacity(seq_len * head_dim);
    let mut sin_v = Vec::with_capacity(seq_len * head_dim);
    for t in 0..seq_len {
        let tf = t as f64;
        for &f in &inv_freq {
            cos_v.push((tf * f).cos() as f32);
        }
        for &f in &inv_freq {
            cos_v.push((tf * f).cos() as f32);
        }
        for &f in &inv_freq {
            sin_v.push((tf * f).sin() as f32);
        }
        for &f in &inv_freq {
            sin_v.push((tf * f).sin() as f32);
        }
    }
    let cos = Tensor::from_data(TensorData::new(cos_v, [1, 1, seq_len, head_dim]), device);
    let sin = Tensor::from_data(TensorData::new(sin_v, [1, 1, seq_len, head_dim]), device);
    (cos, sin)
}

fn apply_rope<B: Backend>(x: Tensor<B, 4>, cos: &Tensor<B, 4>, sin: &Tensor<B, 4>) -> Tensor<B, 4> {
    let [b, h, l, d] = x.dims();
    let half = d / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..l, 0..half]);
    let x2 = x.clone().slice([0..b, 0..h, 0..l, half..d]);
    let rot = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos.clone() + rot * sin.clone()
}

/// Grouped-Query Attention with RoPE, optional QK-Norm, and optional SDPA Output Gate.
#[derive(Module, Debug)]
pub struct AttentionBlock<B: Backend> {
    pub norm: RmsNorm<B>,
    pub q_proj: LinearParam<B>,
    pub k_proj: LinearParam<B>,
    pub v_proj: LinearParam<B>,
    pub q_norm: Option<RmsNorm<B>>,
    pub k_norm: Option<RmsNorm<B>>,
    pub gate_proj: Option<LinearParam<B>>,
    pub o_proj: LinearParam<B>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_base: f64,
}

impl<B: Backend> AttentionBlock<B> {
    pub fn init(prefix: &str, cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let d_model = cfg.d_model;
        let n_heads = cfg.n_attn_heads_resolved();
        let n_kv_heads = cfg.n_kv_heads_resolved();
        let head_dim = cfg.attn_head_dim();
        let kv_dim = n_kv_heads * head_dim;
        let std = (1.0 / d_model as f64).sqrt() * 0.5;

        let norm = RmsNorm::new(&format!("{prefix}.norm.weight"), d_model, device);
        let q_proj = LinearParam::init_seeded(
            &format!("{prefix}.q_proj"),
            d_model,
            d_model,
            false,
            std,
            seed.wrapping_add(1),
            device,
        );
        let k_proj = LinearParam::init_seeded(
            &format!("{prefix}.k_proj"),
            d_model,
            kv_dim,
            false,
            std,
            seed.wrapping_add(2),
            device,
        );
        let v_proj = LinearParam::init_seeded(
            &format!("{prefix}.v_proj"),
            d_model,
            kv_dim,
            false,
            std,
            seed.wrapping_add(3),
            device,
        );
        let (q_norm, k_norm) = if cfg.attn_qk_norm {
            (
                Some(RmsNorm::new(
                    &format!("{prefix}.q_norm.weight"),
                    head_dim,
                    device,
                )),
                Some(RmsNorm::new(
                    &format!("{prefix}.k_norm.weight"),
                    head_dim,
                    device,
                )),
            )
        } else {
            (None, None)
        };
        let gate_proj = if cfg.attn_output_gate {
            Some(LinearParam::init_seeded(
                &format!("{prefix}.gate_proj"),
                d_model,
                d_model,
                false,
                std,
                seed.wrapping_add(4),
                device,
            ))
        } else {
            None
        };
        let o_proj = LinearParam::init_seeded(
            &format!("{prefix}.o_proj"),
            d_model,
            d_model,
            false,
            std,
            seed.wrapping_add(5),
            device,
        );

        Self {
            norm,
            q_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            gate_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base: cfg.rope_base,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, l, d_model] = x.dims();
        let device = x.device();
        let xn = self.norm.forward(x.clone());

        let mut q = self
            .q_proj
            .forward_3d(xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2); // (B, H, L, Dh)
        let mut k = self
            .k_proj
            .forward_3d(xn.clone())
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2); // (B, Hkv, L, Dh)
        let v = self
            .v_proj
            .forward_3d(xn.clone())
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(q);
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(k);
        }

        let (cos, sin) = rope_cos_sin::<B>(l, self.head_dim, self.rope_base, &device);
        q = apply_rope(q, &cos, &sin);
        k = apply_rope(k, &cos, &sin);

        // Repeat KV heads for GQA
        let repeat = self.n_heads / self.n_kv_heads;
        let (k, v) = if repeat > 1 {
            let k_rep = k
                .unsqueeze_dim::<5>(2)
                .expand([b, self.n_kv_heads, repeat, l, self.head_dim])
                .reshape([b, self.n_heads, l, self.head_dim]);
            let v_rep = v
                .unsqueeze_dim::<5>(2)
                .expand([b, self.n_kv_heads, repeat, l, self.head_dim])
                .reshape([b, self.n_heads, l, self.head_dim]);
            (k_rep, v_rep)
        } else {
            (k, v)
        };

        let scale = (self.head_dim as f32).sqrt().recip();
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale; // (B, H, L, L)

        // Strict causal mask
        let mut mask_vals = vec![0.0f32; l * l];
        for i in 0..l {
            for j in (i + 1)..l {
                mask_vals[i * l + j] = -1e9;
            }
        }
        let causal = Tensor::<B, 4>::from_data(TensorData::new(mask_vals, [1, 1, l, l]), &device);
        scores = scores + causal;

        let probs = softmax(scores, 3);
        let mut out = probs.matmul(v).swap_dims(1, 2).reshape([b, l, d_model]);

        if let Some(ref gate) = self.gate_proj {
            out = out * sigmoid(gate.forward_3d(xn));
        }
        x + self.o_proj.forward_3d(out)
    }
}

/// SwiGLU feed-forward expert (`silu(gate(x)) * up(x) -> down`).
#[derive(Module, Debug)]
pub struct SwiGluExpert<B: Backend> {
    pub w_gate: LinearParam<B>,
    pub w_up: LinearParam<B>,
    pub w_down: LinearParam<B>,
}

impl<B: Backend> SwiGluExpert<B> {
    fn init(prefix: &str, d_model: usize, d_ff: usize, seed: u64, device: &B::Device) -> Self {
        let std = (1.0 / d_model as f64).sqrt() * 0.5;
        Self {
            w_gate: LinearParam::init_seeded(
                &format!("{prefix}.w_gate"),
                d_model,
                d_ff,
                false,
                std,
                seed.wrapping_add(1),
                device,
            ),
            w_up: LinearParam::init_seeded(
                &format!("{prefix}.w_up"),
                d_model,
                d_ff,
                false,
                std,
                seed.wrapping_add(2),
                device,
            ),
            w_down: LinearParam::init_seeded(
                &format!("{prefix}.w_down"),
                d_ff,
                d_model,
                false,
                (1.0 / d_ff as f64).sqrt() * 0.5,
                seed.wrapping_add(3),
                device,
            ),
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let h = silu(self.w_gate.forward_3d(x.clone())) * self.w_up.forward_3d(x);
        self.w_down.forward_3d(h)
    }
}

/// Sparse Mixture-of-Experts FFN with shared experts and Loss-Free / ID router bias.
#[derive(Module, Debug)]
pub struct MoEBlock<B: Backend> {
    pub norm: RmsNorm<B>,
    pub router: LinearParam<B>,
    pub experts: Vec<SwiGluExpert<B>>,
    pub shared_experts: Vec<SwiGluExpert<B>>,
    n_experts: usize,
    top_k: usize,
}

impl<B: Backend> MoEBlock<B> {
    pub fn init(prefix: &str, cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let d_model = cfg.d_model;
        let d_ff = cfg.moe_d_ff_resolved();
        let n_experts = cfg.n_experts;
        let norm = RmsNorm::new(&format!("{prefix}.norm.weight"), d_model, device);
        let router = LinearParam::init_seeded(
            &format!("{prefix}.router"),
            d_model,
            n_experts,
            false,
            (1.0 / d_model as f64).sqrt() * 0.2,
            seed.wrapping_add(10),
            device,
        );
        let experts = (0..n_experts)
            .map(|e| {
                SwiGluExpert::init(
                    &format!("{prefix}.experts.{e}"),
                    d_model,
                    d_ff,
                    seed.wrapping_add((e as u64 + 1) * 100),
                    device,
                )
            })
            .collect();
        let shared_experts = (0..cfg.n_shared_experts)
            .map(|s| {
                SwiGluExpert::init(
                    &format!("{prefix}.shared_experts.{s}"),
                    d_model,
                    d_ff,
                    seed.wrapping_add((s as u64 + 1) * 10_000),
                    device,
                )
            })
            .collect();
        Self {
            norm,
            router,
            experts,
            shared_experts,
            n_experts,
            top_k: cfg.top_k,
        }
    }

    /// Forward pass returning `(updated_hidden, per_expert_loads)` for `MoEBalancer`.
    pub fn forward(&self, x: Tensor<B, 3>, route_bias: &[f32]) -> (Tensor<B, 3>, Vec<f32>) {
        let [b, l, d_model] = x.dims();
        let device = x.device();
        let xn = self.norm.forward(x.clone());

        // Unbiased softmax probabilities for gradient-carrying gating weights
        let logits = self.router.forward_3d(xn.clone()); // (B, L, E)
        let probs = softmax(logits.clone(), 2);

        // Bias-guided top-k selection (Loss-Free / ID Balancing)
        let biased = if route_bias.len() == self.n_experts {
            let bias_t = Tensor::<B, 3>::from_data(
                TensorData::new(route_bias.to_vec(), [1, 1, self.n_experts]),
                &device,
            );
            logits + bias_t
        } else {
            logits
        };
        let biased_vals = biased
            .into_data()
            .to_vec::<f32>()
            .expect("router logits f32");

        let n_tokens = b * l;
        let mut mask_vals = vec![0.0f32; n_tokens * self.n_experts];
        let mut loads = vec![0.0f32; self.n_experts];
        for tok in 0..n_tokens {
            let row = &biased_vals[tok * self.n_experts..(tok + 1) * self.n_experts];
            let mut order: Vec<usize> = (0..self.n_experts).collect();
            order.sort_by(|&a, &b_idx| row[b_idx].total_cmp(&row[a]));
            for &e in order.iter().take(self.top_k) {
                mask_vals[tok * self.n_experts + e] = 1.0;
                loads[e] += 1.0;
            }
        }
        let topk_mask =
            Tensor::<B, 3>::from_data(TensorData::new(mask_vals, [b, l, self.n_experts]), &device);
        let masked_probs = probs * topk_mask;
        let denom = masked_probs.clone().sum_dim(2) + 1e-9;
        let weights = masked_probs / denom; // (B, L, E)

        let mut routed_out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
        for (e, expert) in self.experts.iter().enumerate() {
            let w_e = weights.clone().slice([0..b, 0..l, e..(e + 1)]); // (B, L, 1)
            routed_out = routed_out + expert.forward(xn.clone()) * w_e;
        }

        let mut shared_out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
        for shared in &self.shared_experts {
            shared_out = shared_out + shared.forward(xn.clone());
        }

        (x + routed_out + shared_out, loads)
    }
}

/// Depth-wise Block Attention Residuals (`config/gorgon-0.1.0.yaml`: `use_block_attn_res`).
#[derive(Module, Debug)]
pub struct BlockAttnRes<B: Backend> {
    pub queries: Param<Tensor<B, 2>>,
    block_size: usize,
}

impl<B: Backend> BlockAttnRes<B> {
    pub fn init(n_reads: usize, d_model: usize, block_size: usize, device: &B::Device) -> Self {
        Self {
            queries: crate::model::make_named_param(
                "attn_res.queries",
                Tensor::zeros([n_reads, d_model], device),
            ),
            block_size: block_size.max(1),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Aggregate previous block summaries `blocks` using query `read_idx`.
    pub fn read(&self, read_idx: usize, blocks: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        let [b, l, d] = blocks[0].dims();
        let k = blocks.len();
        let q = self
            .queries
            .val()
            .slice([read_idx..(read_idx + 1), 0..d])
            .reshape([1, 1, d]); // (1, 1, D)
        let mut score_list = Vec::with_capacity(k);
        for blk in blocks {
            // Dot product per token: (B, L, 1)
            let s = (blk.clone() * q.clone()).sum_dim(2);
            score_list.push(s);
        }
        let scores = Tensor::cat(score_list, 2); // (B, L, K)
        let weights = softmax(scores, 2);
        let mut acc = Tensor::<B, 3>::zeros([b, l, d], &blocks[0].device());
        for (idx, blk) in blocks.iter().enumerate() {
            let w = weights.clone().slice([0..b, 0..l, idx..(idx + 1)]);
            acc = acc + blk.clone() * w;
        }
        acc
    }
}

/// One paired `[Mixer + MoE]` layer of Gorgon `0.1.0`.
#[derive(Module, Debug)]
pub struct PairedHybridLayer<B: Backend> {
    pub mamba: Option<Mamba2Block<B>>,
    pub attn: Option<AttentionBlock<B>>,
    pub moe: MoEBlock<B>,
}

/// Full Gorgon `0.1.0` paired `[Mamba2/GQA + MoE]` hybrid language model with optional `BlockAttnRes`.
#[derive(Module, Debug)]
pub struct GorgonHybridLm<B: Backend> {
    pub embedding: Param<Tensor<B, 2>>,
    pub layers: Vec<PairedHybridLayer<B>>,
    pub attn_res: Option<BlockAttnRes<B>>,
    pub final_norm: RmsNorm<B>,
    vocab_size: usize,
    d_model: usize,
}

impl<B: Backend> GorgonHybridLm<B> {
    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let embedding = crate::model::init_embedding_param(
            "embedding.weight",
            cfg.vocab_size,
            cfg.d_model,
            seed,
            device,
        );
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let prefix = format!("layers.{i}");
            let (mamba, attn) = if cfg.is_attention_layer(i) {
                (
                    None,
                    Some(AttentionBlock::init(
                        &format!("{prefix}.mixer"),
                        cfg,
                        seed.wrapping_add((i as u64 + 1) * 1_000),
                        device,
                    )),
                )
            } else {
                (
                    Some(Mamba2Block::init_seeded(
                        &format!("{prefix}.mixer"),
                        cfg,
                        seed.wrapping_add((i as u64 + 1) * 1_000),
                        device,
                    )),
                    None,
                )
            };
            let moe = MoEBlock::init(
                &format!("{prefix}.moe"),
                cfg,
                seed.wrapping_add((i as u64 + 1) * 50_000),
                device,
            );
            layers.push(PairedHybridLayer { mamba, attn, moe });
        }
        let attn_res = if cfg.use_block_attn_res {
            Some(BlockAttnRes::init(
                cfg.attn_res_n_reads(),
                cfg.d_model,
                cfg.attn_res_block_size,
                device,
            ))
        } else {
            None
        };
        let final_norm = RmsNorm::new("norm_f.weight", cfg.d_model, device);
        Self {
            embedding,
            layers,
            attn_res,
            final_norm,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    /// Forward pass returning `(logits: (B, L, V), per_layer_moe_loads)`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        route_biases: &[Vec<f32>],
    ) -> (Tensor<B, 3>, Vec<Vec<f32>>) {
        let [b, l] = tokens.dims();
        let flat = tokens.reshape([b * l]);
        let mut h = self
            .embedding
            .val()
            .select(0, flat)
            .reshape([b, l, self.d_model]);

        let mut block_summaries: Vec<Tensor<B, 3>> = vec![h.clone()];
        let mut all_loads = Vec::with_capacity(self.layers.len());

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref ar) = self.attn_res {
                h = ar.read(i, &block_summaries);
            }
            if let Some(ref mamba) = layer.mamba {
                h = mamba.forward(h, None);
            } else if let Some(ref attn) = layer.attn {
                h = attn.forward(h);
            }
            let bias = route_biases.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            let (h_next, loads) = layer.moe.forward(h, bias);
            h = h_next;
            all_loads.push(loads);

            if let Some(ref ar) = self.attn_res {
                if (i + 1).is_multiple_of(ar.block_size()) {
                    block_summaries.push(h.clone());
                } else if let Some(last) = block_summaries.last_mut() {
                    *last = h.clone();
                }
            }
        }

        if let Some(ref ar) = self.attn_res {
            h = ar.read(self.layers.len(), &block_summaries);
        }
        h = self.final_norm.forward(h);
        let logits = h
            .reshape([b * l, self.d_model])
            .matmul(self.embedding.val().transpose())
            .reshape([b, l, self.vocab_size]);
        (logits, all_loads)
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use burn::optim::{GradientsParams, Optimizer};

    use super::*;
    use crate::muon::{BalanceMode, MoEBalancer};
    use crate::optim::{build_adamw, cross_entropy_loss};

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn mini_010_paired_hybrid_gqa_moe_block_attn_res_trains_cleanly() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "dt_rank": "auto",
                "vocab_size": 128,
                "seq_len": 16,
                "tie_embeddings": true,
                "block_mode": "paired",
                "attn_every": 4,
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1,
                "moe_d_ff": 32,
                "use_block_attn_res": true,
                "attn_res_block_size": 2,
                "attn_res_granularity": "layer"
            }"#,
        )
        .unwrap();
        cfg.validate().unwrap();

        let device = Default::default();
        let mut model = GorgonHybridLm::<CpuAd>::init(&cfg, 7, &device);
        let mut optim = build_adamw(0.01, 0.999).init();
        let mut balancers: Vec<MoEBalancer> = (0..cfg.n_layers)
            .map(|_| MoEBalancer::new(cfg.n_experts, 0.001, 0.04, BalanceMode::Id))
            .collect();

        let inputs: Vec<i64> = (0..32).map(|i| ((i * 13 + 3) % 128) as i64).collect();
        let targets: Vec<i64> = (0..32).map(|i| ((i * 13 + 4) % 128) as i64).collect();

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..8 {
            let biases: Vec<Vec<f32>> = balancers.iter().map(|b| b.biases().to_vec()).collect();
            let tok_t = Tensor::<CpuAd, 2, Int>::from_data(
                TensorData::new(inputs.clone(), [2, 16]),
                &device,
            );
            let (logits, loads) = model.forward(tok_t, &biases);
            let loss = cross_entropy_loss(logits, &targets, &device);
            let loss_val = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(
                loss_val.is_finite(),
                "non-finite hybrid loss at step {step}"
            );
            if step == 0 {
                first_loss = loss_val;
            }
            last_loss = loss_val;

            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(3e-3, model, grads_params);

            for (bal, layer_loads) in balancers.iter_mut().zip(&loads) {
                bal.update(layer_loads, step as f32 / 8.0);
            }
        }
        assert!(
            last_loss < first_loss - 0.3,
            "expected paired hybrid loss descent: first={first_loss:.4}, last={last_loss:.4}"
        );
    }
}
