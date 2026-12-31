//! Gorgon `0.1.0` paired hybrid architecture in Burn with 1:1 `gorgon-serve` contract parity:
//! - `AttentionBlock`: fused `qkv_proj` + `g_proj` (SDPA output gate) + `q_norm`/`k_norm` + RoPE + `o_proj`
//! - `MoEBlock`: SwiGLU routed + shared experts (`gate`/`up`/`down`) + Loss-Free/ID `moe_route_bias.*`
//! - `BlockAttnRes`: `attn_res.key_norm.weight` + per-read `attn_res.queries.{i}.weight` (`bank` + `partial`)
//! - `EngramBlock`: conditional N-gram memory at `engram_layers`
//! - `GorgonHybridLm`: paired `[Mixer (Mamba2 | GQA) + MoE]` + `to_safetensors_bytes` / `load_safetensors_bytes`

use std::collections::BTreeMap;

use burn::module::{Module, Param};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::{FloatDType, Int, TensorData};
use gorgon_config::ModelConfig;
use safetensors::SafeTensors;

use crate::critics::CriticHeadSet;
use crate::engram::{compute_engram_indices_batched_segmented, EngramBlock};
use crate::kernels::GorgonKernelBackend;
use crate::model::{
    f32_slice_to_le_bytes, init_embedding_param, insert_tensor, load_st_1d, load_st_1d_checked,
    load_st_2d, load_st_2d_checked, load_st_3d_checked, make_named_param, GorgonMambaLm,
    LinearParam, Mamba2Block, RawTensorView, RmsNorm,
};
use crate::mtp::MtpHead;
use crate::{Result, TrainError};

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

/// Grouped-Query Attention with fused `qkv_proj`, RoPE, optional QK-Norm, and optional `g_proj`.
///
/// Matches `harness/crates/gorgon-serve/src/engine/attention.rs` 1:1.
#[derive(Module, Debug)]
pub struct AttentionBlock<B: Backend> {
    pub norm: RmsNorm<B>,
    pub qkv_proj: LinearParam<B>,
    pub q_norm: Option<RmsNorm<B>>,
    pub k_norm: Option<RmsNorm<B>>,
    pub g_proj: Option<LinearParam<B>>,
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
        let qkv_out = (n_heads + 2 * n_kv_heads) * head_dim;
        let std = (1.0 / d_model as f64).sqrt() * 0.5;

        let norm = RmsNorm::new(&format!("{prefix}.norm.weight"), d_model, device);
        let qkv_proj = LinearParam::init_seeded(
            &format!("{prefix}.qkv_proj"),
            d_model,
            qkv_out,
            false,
            std,
            seed.wrapping_add(1),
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
        let g_proj = if cfg.attn_output_gate {
            Some(LinearParam::init_seeded(
                &format!("{prefix}.g_proj"),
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
            qkv_proj,
            q_norm,
            k_norm,
            g_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base: cfg.rope_base,
        }
    }

    /// Compute the attention residual delta (before adding `x`) with optional cached RoPE and `seg_ids`.
    pub fn forward_delta_with_rope(
        &self,
        x: Tensor<B, 3>,
        rope: Option<&(Tensor<B, 4>, Tensor<B, 4>)>,
        seg_ids: Option<&[Vec<i32>]>,
    ) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l, d_model] = x.dims();
        let device = x.device();
        let xn = self.norm.forward_fused(x);

        let d_attn = self.n_heads * self.head_dim;
        let d_kv = self.n_kv_heads * self.head_dim;
        let qkv = self.qkv_proj.forward_3d(xn.clone());

        let mut q = qkv
            .clone()
            .slice([0..b, 0..l, 0..d_attn])
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let mut k = qkv
            .clone()
            .slice([0..b, 0..l, d_attn..(d_attn + d_kv)])
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..l, (d_attn + d_kv)..(d_attn + 2 * d_kv)])
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        if let Some(ref qn) = self.q_norm {
            q = qn
                .forward_fused(q.reshape([b * self.n_heads, l, self.head_dim]))
                .reshape([b, self.n_heads, l, self.head_dim]);
        }
        if let Some(ref kn) = self.k_norm {
            k = kn
                .forward_fused(k.reshape([b * self.n_kv_heads, l, self.head_dim]))
                .reshape([b, self.n_kv_heads, l, self.head_dim]);
        }

        if let Some((cos, sin)) = rope {
            q = apply_rope(q, cos, sin);
            k = apply_rope(k, cos, sin);
        } else {
            let (cos, sin) = rope_cos_sin::<B>(l, self.head_dim, self.rope_base, &device);
            q = apply_rope(q, &cos, &sin);
            k = apply_rope(k, &cos, &sin);
        }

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
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale;

        // Causal + optional document-boundary mask.
        let mask = if let Some(sids) = seg_ids {
            let mut m = vec![-1e9_f32; b * l * l];
            for (bi, row) in sids.iter().enumerate().take(b) {
                for i in 0..l {
                    let si = row[i];
                    for j in 0..=i {
                        if row[j] == si {
                            m[bi * l * l + i * l + j] = 0.0;
                        }
                    }
                }
            }
            Tensor::<B, 4>::from_data(TensorData::new(m, [b, 1, l, l]), &device)
        } else {
            (Tensor::<B, 2>::ones([l, l], &device).triu(1) * (-1e9_f32)).reshape([1, 1, l, l])
        };
        scores = scores + mask;

        let score_dtype: FloatDType = scores.dtype().into();
        let probs = softmax(scores.cast(FloatDType::F32), 3).cast(score_dtype);
        let mut out = probs.matmul(v).swap_dims(1, 2).reshape([b, l, d_model]);

        if let Some(ref gate) = self.g_proj {
            out = out * sigmoid(gate.forward_3d(xn));
        }
        self.o_proj.forward_3d(out)
    }

    /// Compute the attention residual delta (before adding `x`).
    pub fn forward_delta(&self, x: Tensor<B, 3>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        self.forward_delta_with_rope(x, None, None)
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let delta = self.forward_delta(x.clone());
        x + delta
    }

    pub(crate) fn param_specs(
        &self,
        prefix: &str,
        out: &mut Vec<(burn::module::ParamId, String, usize)>,
    ) {
        out.push((self.norm.weight.id, format!("{prefix}.norm.weight"), 1));
        out.push((
            self.qkv_proj.weight.id,
            format!("{prefix}.qkv_proj.weight"),
            2,
        ));
        if let Some(ref qn) = self.q_norm {
            out.push((qn.weight.id, format!("{prefix}.q_norm.weight"), 1));
        }
        if let Some(ref kn) = self.k_norm {
            out.push((kn.weight.id, format!("{prefix}.k_norm.weight"), 1));
        }
        if let Some(ref g) = self.g_proj {
            out.push((g.weight.id, format!("{prefix}.g_proj.weight"), 2));
        }
        out.push((self.o_proj.weight.id, format!("{prefix}.o_proj.weight"), 2));
    }

    fn write_safetensors(
        &self,
        prefix: &str,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        insert_tensor(
            tensors,
            &format!("{prefix}.norm.weight"),
            self.norm.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.qkv_proj.weight"),
            self.qkv_proj.weight.val(),
        )?;
        if let Some(ref qn) = self.q_norm {
            insert_tensor(tensors, &format!("{prefix}.q_norm.weight"), qn.weight.val())?;
        }
        if let Some(ref kn) = self.k_norm {
            insert_tensor(tensors, &format!("{prefix}.k_norm.weight"), kn.weight.val())?;
        }
        if let Some(ref g) = self.g_proj {
            insert_tensor(tensors, &format!("{prefix}.g_proj.weight"), g.weight.val())?;
        }
        insert_tensor(
            tensors,
            &format!("{prefix}.o_proj.weight"),
            self.o_proj.weight.val(),
        )?;
        Ok(())
    }

    fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        self.norm.weight = make_named_param(
            &format!("{prefix}.norm.weight"),
            load_st_1d(st, &format!("{prefix}.norm.weight"), device)?,
        );
        self.qkv_proj.weight = make_named_param(
            &format!("{prefix}.qkv_proj.weight"),
            load_st_2d(st, &format!("{prefix}.qkv_proj.weight"), device)?,
        );
        if let Some(ref mut qn) = self.q_norm {
            qn.weight = make_named_param(
                &format!("{prefix}.q_norm.weight"),
                load_st_1d(st, &format!("{prefix}.q_norm.weight"), device)?,
            );
        }
        if let Some(ref mut kn) = self.k_norm {
            kn.weight = make_named_param(
                &format!("{prefix}.k_norm.weight"),
                load_st_1d(st, &format!("{prefix}.k_norm.weight"), device)?,
            );
        }
        if let Some(ref mut g) = self.g_proj {
            g.weight = make_named_param(
                &format!("{prefix}.g_proj.weight"),
                load_st_2d(st, &format!("{prefix}.g_proj.weight"), device)?,
            );
        }
        self.o_proj.weight = make_named_param(
            &format!("{prefix}.o_proj.weight"),
            load_st_2d(st, &format!("{prefix}.o_proj.weight"), device)?,
        );
        Ok(())
    }
}

/// Single SwiGLU expert matching `gorgon-serve/src/engine/moe.rs::Expert` (`gate`/`up`/`down`).
#[derive(Module, Debug)]
pub struct SwiGluExpert<B: Backend> {
    pub gate: LinearParam<B>,
    pub up: LinearParam<B>,
    pub down: LinearParam<B>,
}

impl<B: Backend> SwiGluExpert<B> {
    fn init(prefix: &str, d_model: usize, d_ff: usize, seed: u64, device: &B::Device) -> Self {
        let std = (1.0 / d_model as f64).sqrt() * 0.5;
        Self {
            gate: LinearParam::init_seeded(
                &format!("{prefix}.gate"),
                d_model,
                d_ff,
                false,
                std,
                seed.wrapping_add(1),
                device,
            ),
            up: LinearParam::init_seeded(
                &format!("{prefix}.up"),
                d_model,
                d_ff,
                false,
                std,
                seed.wrapping_add(2),
                device,
            ),
            down: LinearParam::init_seeded(
                &format!("{prefix}.down"),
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
        let h = silu(self.gate.forward_3d(x.clone())) * self.up.forward_3d(x);
        self.down.forward_3d(h)
    }

    fn write_safetensors(
        &self,
        prefix: &str,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        insert_tensor(
            tensors,
            &format!("{prefix}.gate.weight"),
            self.gate.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.up.weight"),
            self.up.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.down.weight"),
            self.down.weight.val(),
        )?;
        Ok(())
    }

    fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        self.gate.weight = make_named_param(
            &format!("{prefix}.gate.weight"),
            load_st_2d(st, &format!("{prefix}.gate.weight"), device)?,
        );
        self.up.weight = make_named_param(
            &format!("{prefix}.up.weight"),
            load_st_2d(st, &format!("{prefix}.up.weight"), device)?,
        );
        self.down.weight = make_named_param(
            &format!("{prefix}.down.weight"),
            load_st_2d(st, &format!("{prefix}.down.weight"), device)?,
        );
        Ok(())
    }
}

/// Sparse Mixture-of-Experts FFN with 3D-packed routed experts, shared experts, and Loss-Free / ID router bias.
#[derive(Module, Debug)]
pub struct MoEBlock<B: Backend> {
    pub norm: RmsNorm<B>,
    pub router: LinearParam<B>,
    /// 3D-packed `[E, D, 2 * d_ff]` gate+up weights for batched 3D GEMM (None when `n_experts == 0`).
    pub w_gate_up: Option<Param<Tensor<B, 3>>>,
    /// 3D-packed `[E, d_ff, D]` down weights for batched 3D GEMM (None when `n_experts == 0`).
    pub w_down: Option<Param<Tensor<B, 3>>>,
    pub shared_experts: Vec<SwiGluExpert<B>>,
    n_experts: usize,
    top_k: usize,
    d_model: usize,
    d_ff: usize,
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
        let (w_gate_up, w_down) = if n_experts > 0 {
            let mut gu_slices = Vec::with_capacity(n_experts);
            let mut dn_slices = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let exp = SwiGluExpert::<B>::init(
                    &format!("{prefix}.experts.{e}"),
                    d_model,
                    d_ff,
                    seed.wrapping_add((e as u64 + 1) * 100),
                    device,
                );
                let gate_t = exp.gate.weight.val().transpose(); // [D, d_ff]
                let up_t = exp.up.weight.val().transpose(); // [D, d_ff]
                let down_t = exp.down.weight.val().transpose(); // [d_ff, D]
                gu_slices.push(Tensor::cat(vec![gate_t, up_t], 1));
                dn_slices.push(down_t);
            }
            let gu = make_named_param(
                &format!("{prefix}.experts.w_gate_up"),
                Tensor::stack(gu_slices, 0).detach(),
            );
            let dn = make_named_param(
                &format!("{prefix}.experts.w_down"),
                Tensor::stack(dn_slices, 0).detach(),
            );
            (Some(gu), Some(dn))
        } else {
            (None, None)
        };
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
            w_gate_up,
            w_down,
            shared_experts,
            n_experts,
            top_k: cfg.top_k,
            d_model,
            d_ff,
        }
    }

    /// Compute MoE residual delta `(routed_out + shared_out, on_device_expert_loads)`
    /// using deterministic atomic-free GPU index building, fused permute/unpermute kernels,
    /// batched 3D GEMM over packed experts, and `f32`-accumulated RMSNorm/router softmax.
    pub fn forward_delta_device(
        &self,
        x: Tensor<B, 3>,
        route_bias: &[f32],
    ) -> (Tensor<B, 3>, Tensor<B, 1>)
    where
        B: GorgonKernelBackend,
    {
        let [b, l, d_model] = x.dims();
        let device = x.device();
        let orig_dtype = x.dtype();
        if self.n_experts == 0 || self.top_k == 0 {
            let mut out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
            if !self.shared_experts.is_empty() {
                let xn = self.norm.forward_fused(x);
                for shared in &self.shared_experts {
                    out = out + shared.forward(xn.clone());
                }
            }
            return (out, Tensor::<B, 1>::zeros([self.n_experts.max(1)], &device));
        }
        let xn = self.norm.forward_fused(x);

        let logits = self.router.forward_3d(xn.clone()).cast(FloatDType::F32); // (B, L, E) in f32
        let probs = softmax(logits.clone(), 2);

        let biased = if route_bias.len() == self.n_experts {
            let bias_t = Tensor::<B, 3>::from_data(
                TensorData::new(route_bias.to_vec(), [1, 1, self.n_experts]),
                (&device, burn::tensor::DType::F32),
            );
            logits + bias_t
        } else {
            logits
        };
        // Compact on-device top-k selection: [N, K] weights (8x smaller than dense [B, L, E]).
        let (_vals, topk_idx) = biased.topk_with_indices(self.top_k, 2); // (B, L, top_k)
        let n_tok = b * l;
        let topk_probs = probs.gather(2, topk_idx.clone()); // (B, L, top_k) in f32
        let denom = topk_probs.clone().sum_dim(2) + 1e-9;
        let topk_weights = (topk_probs / denom)
            .cast(orig_dtype)
            .reshape([n_tok, self.top_k]);
        let topk_idx_2d = topk_idx.reshape([n_tok, self.top_k]);

        // Deterministic zero-D2H capacity: lossless for small batches (N <= 256),
        // 32-aligned 2.0x capacity factor for large batches.
        let capacity = if n_tok <= 256 {
            n_tok.max(1)
        } else {
            let target = (n_tok * self.top_k * 2).div_ceil(self.n_experts).max(32);
            (target.div_ceil(32) * 32).min(n_tok)
        };

        let maps = crate::kernels::moe_build_routing_maps(topk_idx_2d, self.n_experts, capacity);
        let x_flat = xn.clone().reshape([n_tok, d_model]);
        let x_perm =
            crate::kernels::moe_permute(x_flat, maps.gather_idx.clone(), maps.scatter_idx.clone())
                .reshape([self.n_experts, capacity, d_model]);

        let w_gu = self
            .w_gate_up
            .as_ref()
            .expect("w_gate_up present when n_experts > 0")
            .val();
        let w_dn = self
            .w_down
            .as_ref()
            .expect("w_down present when n_experts > 0")
            .val();

        // Batched 3D GEMM: [E, C, D] @ [E, D, 2*d_ff] -> SwiGLU -> [E, C, d_ff] @ [E, d_ff, D]
        let gate_up = x_perm.matmul(w_gu);
        let gate = gate_up
            .clone()
            .slice([0..self.n_experts, 0..capacity, 0..self.d_ff]);
        let up = gate_up.slice([0..self.n_experts, 0..capacity, self.d_ff..(2 * self.d_ff)]);
        let h = silu(gate) * up;
        let y_perm = h.matmul(w_dn).reshape([self.n_experts * capacity, d_model]);

        let routed_flat = crate::kernels::moe_unpermute_combine(
            y_perm,
            maps.scatter_idx,
            maps.gather_idx,
            maps.gather_k,
            topk_weights,
        );
        let routed_out = routed_flat.reshape([b, l, d_model]);

        let mut shared_out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
        for shared in &self.shared_experts {
            shared_out = shared_out + shared.forward(xn.clone());
        }

        (routed_out + shared_out, maps.loads)
    }

    /// Dense all-expert reference path used to verify fused 3D dispatch forward & backward parity.
    #[cfg(test)]
    pub(crate) fn forward_delta_dense(
        &self,
        x: Tensor<B, 3>,
        route_bias: &[f32],
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let [b, l, d_model] = x.dims();
        let device = x.device();
        let xn = self.norm.forward(x);
        let logits = self.router.forward_3d(xn.clone());
        let probs = softmax(logits.clone(), 2);
        let biased = if route_bias.len() == self.n_experts {
            let bias_t = Tensor::<B, 3>::from_data(
                TensorData::new(route_bias.to_vec(), [1, 1, self.n_experts]),
                (&device, burn::tensor::DType::F32),
            );
            logits + bias_t
        } else {
            logits
        };
        let (_vals, topk_idx) = biased.topk_with_indices(self.top_k, 2);
        let ones = Tensor::<B, 3>::ones([b, l, self.top_k], &device);
        let topk_mask = Tensor::<B, 3>::zeros([b, l, self.n_experts], &device).scatter(
            2,
            topk_idx,
            ones,
            burn::tensor::IndexingUpdateOp::Add,
        );
        let loads = topk_mask
            .clone()
            .sum_dim(0)
            .sum_dim(1)
            .reshape([self.n_experts]);
        let masked_probs = probs * topk_mask;
        let denom = masked_probs.clone().sum_dim(2) + 1e-9;
        let weights = masked_probs / denom;

        let mut routed_out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
        if let (Some(w_gu), Some(w_dn)) = (&self.w_gate_up, &self.w_down) {
            let w_gu_v = w_gu.val();
            let w_dn_v = w_dn.val();
            let x_2d = xn.clone().reshape([b * l, d_model]);
            for e in 0..self.n_experts {
                let gate_e = w_gu_v
                    .clone()
                    .slice([e..(e + 1), 0..d_model, 0..self.d_ff])
                    .reshape([d_model, self.d_ff]);
                let up_e = w_gu_v
                    .clone()
                    .slice([e..(e + 1), 0..d_model, self.d_ff..(2 * self.d_ff)])
                    .reshape([d_model, self.d_ff]);
                let down_e = w_dn_v
                    .clone()
                    .slice([e..(e + 1), 0..self.d_ff, 0..d_model])
                    .reshape([self.d_ff, d_model]);
                let h_e = silu(x_2d.clone().matmul(gate_e)) * x_2d.clone().matmul(up_e);
                let y_e = h_e.matmul(down_e).reshape([b, l, d_model]);
                let w_e = weights.clone().slice([0..b, 0..l, e..(e + 1)]);
                routed_out = routed_out + y_e * w_e;
            }
        }
        let mut shared_out = Tensor::<B, 3>::zeros([b, l, d_model], &device);
        for shared in &self.shared_experts {
            shared_out = shared_out + shared.forward(xn.clone());
        }
        (routed_out + shared_out, loads)
    }

    /// Compute MoE residual delta `(routed_out + shared_out, per_expert_loads)`.
    pub fn forward_delta(&self, x: Tensor<B, 3>, route_bias: &[f32]) -> (Tensor<B, 3>, Vec<f32>)
    where
        B: GorgonKernelBackend,
    {
        let (delta, loads_t) = self.forward_delta_device(x, route_bias);
        let loads = loads_t
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("expert loads f32");
        (delta, loads)
    }

    pub fn forward(&self, x: Tensor<B, 3>, route_bias: &[f32]) -> (Tensor<B, 3>, Vec<f32>)
    where
        B: GorgonKernelBackend,
    {
        let (delta, loads) = self.forward_delta(x.clone(), route_bias);
        (x + delta, loads)
    }

    pub(crate) fn param_specs(
        &self,
        prefix: &str,
        out: &mut Vec<(burn::module::ParamId, String, usize)>,
    ) {
        out.push((self.norm.weight.id, format!("{prefix}.norm.weight"), 1));
        out.push((self.router.weight.id, format!("{prefix}.router.weight"), 2));
        if let Some(w_gu) = &self.w_gate_up {
            out.push((w_gu.id, format!("{prefix}.experts.w_gate_up"), 3));
        }
        if let Some(w_dn) = &self.w_down {
            out.push((w_dn.id, format!("{prefix}.experts.w_down"), 3));
        }
        for (s, exp) in self.shared_experts.iter().enumerate() {
            out.push((
                exp.gate.weight.id,
                format!("{prefix}.shared_experts.{s}.gate.weight"),
                2,
            ));
            out.push((
                exp.up.weight.id,
                format!("{prefix}.shared_experts.{s}.up.weight"),
                2,
            ));
            out.push((
                exp.down.weight.id,
                format!("{prefix}.shared_experts.{s}.down.weight"),
                2,
            ));
        }
    }

    fn write_safetensors(
        &self,
        prefix: &str,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        insert_tensor(
            tensors,
            &format!("{prefix}.norm.weight"),
            self.norm.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.router.weight"),
            self.router.weight.val(),
        )?;
        // Unpack 3D experts to legacy `{prefix}.experts.{e}.{gate,up,down}.weight` keys
        // so `gorgon-serve` and existing checkpoints remain 100% compatible.
        if let (Some(w_gu), Some(w_dn)) = (&self.w_gate_up, &self.w_down) {
            let w_gu_v = w_gu.val();
            let w_dn_v = w_dn.val();
            for e in 0..self.n_experts {
                let gate_w = w_gu_v
                    .clone()
                    .slice([e..(e + 1), 0..self.d_model, 0..self.d_ff])
                    .reshape([self.d_model, self.d_ff])
                    .transpose();
                let up_w = w_gu_v
                    .clone()
                    .slice([e..(e + 1), 0..self.d_model, self.d_ff..(2 * self.d_ff)])
                    .reshape([self.d_model, self.d_ff])
                    .transpose();
                let down_w = w_dn_v
                    .clone()
                    .slice([e..(e + 1), 0..self.d_ff, 0..self.d_model])
                    .reshape([self.d_ff, self.d_model])
                    .transpose();
                insert_tensor(
                    tensors,
                    &format!("{prefix}.experts.{e}.gate.weight"),
                    gate_w,
                )?;
                insert_tensor(tensors, &format!("{prefix}.experts.{e}.up.weight"), up_w)?;
                insert_tensor(
                    tensors,
                    &format!("{prefix}.experts.{e}.down.weight"),
                    down_w,
                )?;
            }
        }
        for (s, exp) in self.shared_experts.iter().enumerate() {
            exp.write_safetensors(&format!("{prefix}.shared_experts.{s}"), tensors)?;
        }
        Ok(())
    }

    fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        self.norm.weight = make_named_param(
            &format!("{prefix}.norm.weight"),
            load_st_1d_checked(st, &format!("{prefix}.norm.weight"), [self.d_model], device)?,
        );
        self.router.weight = make_named_param(
            &format!("{prefix}.router.weight"),
            load_st_2d_checked(
                st,
                &format!("{prefix}.router.weight"),
                [self.n_experts, self.d_model],
                device,
            )?,
        );
        if self.n_experts > 0 {
            let gu_key = format!("{prefix}.experts.w_gate_up");
            let dn_key = format!("{prefix}.experts.w_down");
            let has_gu = st.tensor(&gu_key).is_ok();
            let has_dn = st.tensor(&dn_key).is_ok();
            if has_gu || has_dn {
                if !has_gu || !has_dn {
                    return Err(TrainError::Invalid(format!(
                        "incomplete 3D-packed MoE checkpoint at '{prefix}': expected both '{gu_key}' and '{dn_key}'"
                    )));
                }
                let gu = load_st_3d_checked(
                    st,
                    &gu_key,
                    [self.n_experts, self.d_model, 2 * self.d_ff],
                    device,
                )?;
                let dn = load_st_3d_checked(
                    st,
                    &dn_key,
                    [self.n_experts, self.d_ff, self.d_model],
                    device,
                )?;
                self.w_gate_up = Some(make_named_param(&gu_key, gu));
                self.w_down = Some(make_named_param(&dn_key, dn));
            } else {
                let mut gu_slices = Vec::with_capacity(self.n_experts);
                let mut dn_slices = Vec::with_capacity(self.n_experts);
                for e in 0..self.n_experts {
                    let gate_t = load_st_2d_checked(
                        st,
                        &format!("{prefix}.experts.{e}.gate.weight"),
                        [self.d_ff, self.d_model],
                        device,
                    )?
                    .transpose();
                    let up_t = load_st_2d_checked(
                        st,
                        &format!("{prefix}.experts.{e}.up.weight"),
                        [self.d_ff, self.d_model],
                        device,
                    )?
                    .transpose();
                    let down_t = load_st_2d_checked(
                        st,
                        &format!("{prefix}.experts.{e}.down.weight"),
                        [self.d_model, self.d_ff],
                        device,
                    )?
                    .transpose();
                    gu_slices.push(Tensor::cat(vec![gate_t, up_t], 1));
                    dn_slices.push(down_t);
                }
                self.w_gate_up = Some(make_named_param(
                    &gu_key,
                    Tensor::stack(gu_slices, 0).detach(),
                ));
                self.w_down = Some(make_named_param(
                    &dn_key,
                    Tensor::stack(dn_slices, 0).detach(),
                ));
            }
        }
        for (s, exp) in self.shared_experts.iter_mut().enumerate() {
            exp.load_safetensors(&format!("{prefix}.shared_experts.{s}"), st, device)?;
        }
        Ok(())
    }
}

/// Depth-wise Block Attention Residuals matching `gorgon-serve/src/engine/model.rs::BlockAttnRes` 1:1.
#[derive(Module, Debug)]
pub struct BlockAttnRes<B: Backend> {
    pub key_norm: RmsNorm<B>,
    pub queries: Vec<Param<Tensor<B, 1>>>,
    block_size: usize,
    sublayer_granularity: bool,
}

impl<B: Backend> BlockAttnRes<B> {
    pub fn init(
        n_reads: usize,
        d_model: usize,
        block_size: usize,
        sublayer_granularity: bool,
        device: &B::Device,
    ) -> Self {
        let key_norm = RmsNorm::new("attn_res.key_norm.weight", d_model, device);
        let queries = (0..n_reads)
            .map(|i| {
                make_named_param(
                    &format!("attn_res.queries.{i}.weight"),
                    Tensor::zeros([d_model], device),
                )
            })
            .collect();
        Self {
            key_norm,
            queries,
            block_size: block_size.max(1),
            sublayer_granularity,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn sublayer_granularity(&self) -> bool {
        self.sublayer_granularity
    }

    /// Aggregate `bank` + optional `partial` using `f32`-accumulated `key_norm` and `queries[read_idx]`.
    pub fn read(
        &self,
        read_idx: usize,
        bank: &[Tensor<B, 3>],
        partial: Option<&Tensor<B, 3>>,
    ) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l, d] = bank[0].dims();
        let mut entries: Vec<Tensor<B, 3>> = bank.to_vec();
        if let Some(p) = partial {
            entries.push(p.clone());
        }
        let w = self.queries[read_idx].val().reshape([1, 1, d]);
        let mut score_list = Vec::with_capacity(entries.len());
        for entry in &entries {
            let k = self.key_norm.forward_fused(entry.clone());
            let s = (k * w.clone()).sum_dim(2); // (B, L, 1)
            score_list.push(s);
        }
        let scores = Tensor::cat(score_list, 2); // (B, L, M)
        let alpha = softmax(scores, 2);
        let mut acc = Tensor::<B, 3>::zeros([b, l, d], &entries[0].device());
        for (idx, entry) in entries.into_iter().enumerate() {
            let a = alpha.clone().slice([0..b, 0..l, idx..(idx + 1)]);
            acc = acc + entry * a;
        }
        acc
    }

    fn write_safetensors(
        &self,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        insert_tensor(
            tensors,
            "attn_res.key_norm.weight",
            self.key_norm.weight.val(),
        )?;
        for (i, q) in self.queries.iter().enumerate() {
            insert_tensor(tensors, &format!("attn_res.queries.{i}.weight"), q.val())?;
        }
        Ok(())
    }

    fn load_safetensors(&mut self, st: &SafeTensors<'_>, device: &B::Device) -> Result<()> {
        self.key_norm.weight = make_named_param(
            "attn_res.key_norm.weight",
            load_st_1d(st, "attn_res.key_norm.weight", device)?,
        );
        for (i, q) in self.queries.iter_mut().enumerate() {
            *q = make_named_param(
                &format!("attn_res.queries.{i}.weight"),
                load_st_1d(st, &format!("attn_res.queries.{i}.weight"), device)?,
            );
        }
        Ok(())
    }
}

/// One paired `[Mixer + MoE]` layer of Gorgon `0.1.0`.
#[derive(Module, Debug)]
pub struct PairedHybridLayer<B: Backend> {
    pub mamba: Option<Mamba2Block<B>>,
    pub attn: Option<AttentionBlock<B>>,
    pub moe: MoEBlock<B>,
}

/// Full Gorgon `0.1.0` paired `[Mamba2/GQA + MoE]` hybrid language model with
/// optional `EngramBlock`s, `BlockAttnRes`, and untied `lm_head`.
#[derive(Module, Debug)]
pub struct GorgonHybridLm<B: Backend> {
    pub embedding: Param<Tensor<B, 2>>,
    pub layers: Vec<PairedHybridLayer<B>>,
    pub engram_blocks: Vec<EngramBlock<B>>,
    engram_layers: Vec<usize>,
    engram_orders: Vec<usize>,
    engram_n_heads: usize,
    engram_table_size: usize,
    pub attn_res: Option<BlockAttnRes<B>>,
    pub final_norm: RmsNorm<B>,
    pub lm_head: Option<LinearParam<B>>,
    pub mtp: MtpHead<B>,
    pub critics: CriticHeadSet<B>,
    vocab_size: usize,
    d_model: usize,
}

impl<B: Backend> GorgonHybridLm<B> {
    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let embedding = init_embedding_param(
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

        let mut engram_blocks = Vec::new();
        let mut engram_layers = Vec::new();
        if cfg.use_engram {
            if let Some(ref elayers) = cfg.engram_layers {
                for (e_idx, &layer_idx) in elayers.iter().enumerate() {
                    engram_blocks.push(EngramBlock::init(
                        &format!("engram_blocks.{e_idx}"),
                        cfg,
                        seed.wrapping_add((e_idx as u64 + 1) * 900_000),
                        device,
                    ));
                    engram_layers.push(layer_idx);
                }
            }
        }

        let attn_res = if cfg.use_block_attn_res {
            Some(BlockAttnRes::init(
                cfg.attn_res_n_reads(),
                cfg.d_model,
                cfg.attn_res_block_size,
                cfg.attn_res_granularity == "sublayer",
                device,
            ))
        } else {
            None
        };
        let final_norm = RmsNorm::new("norm_f.weight", cfg.d_model, device);
        let lm_head = if cfg.tie_embeddings {
            None
        } else {
            Some(LinearParam::init_seeded(
                "lm_head",
                cfg.d_model,
                cfg.vocab_size,
                false,
                0.02,
                seed.wrapping_add(7_777),
                device,
            ))
        };
        let mtp = MtpHead::init(cfg, seed.wrapping_add(31_337), device);
        let critics = CriticHeadSet::init(cfg, seed.wrapping_add(73_313), device);
        Self {
            embedding,
            layers,
            engram_blocks,
            engram_layers,
            engram_orders: cfg.engram_orders.clone(),
            engram_n_heads: cfg.engram_n_heads,
            engram_table_size: cfg.engram_table_size,
            attn_res,
            final_norm,
            lm_head,
            mtp,
            critics,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn lm_head_weight(&self) -> Tensor<B, 2> {
        match &self.lm_head {
            Some(head) => head.weight.val(),
            None => self.embedding.val(),
        }
    }

    /// Collect `(ParamId, canonical_name, rank)` for all trainable parameters.
    pub fn param_specs(&self) -> Vec<(burn::module::ParamId, String, usize)> {
        let mut specs = vec![
            (self.embedding.id, "embedding.weight".to_string(), 2),
            (self.final_norm.weight.id, "norm_f.weight".to_string(), 1),
        ];
        if let Some(ref head) = self.lm_head {
            specs.push((head.weight.id, "lm_head.weight".to_string(), 2));
            if let Some(ref b) = head.bias {
                specs.push((b.id, "lm_head.bias".to_string(), 1));
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{i}");
            if let Some(ref mamba) = layer.mamba {
                mamba.param_specs(&format!("{prefix}.mixer"), &mut specs);
            }
            if let Some(ref attn) = layer.attn {
                attn.param_specs(&format!("{prefix}.mixer"), &mut specs);
            }
            layer.moe.param_specs(&format!("{prefix}.moe"), &mut specs);
        }
        for (e_idx, eb) in self.engram_blocks.iter().enumerate() {
            eb.param_specs(&format!("engram_blocks.{e_idx}"), &mut specs);
        }
        if let Some(ref ar) = self.attn_res {
            specs.push((
                ar.key_norm.weight.id,
                "attn_res.key_norm.weight".to_string(),
                1,
            ));
            for (i, q) in ar.queries.iter().enumerate() {
                specs.push((q.id, format!("attn_res.queries.{i}.weight"), 1));
            }
        }
        self.mtp.param_specs(&mut specs);
        self.critics.param_specs(&mut specs);
        specs
    }

    /// Forward pass returning `(post_norm_hidden: (B, L, D), on_device_moe_loads)` with
    /// zero mid-forward GPU->CPU sync, shared RoPE cache, and optional `seg_ids`.
    pub fn forward_hidden_device(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        seg_ids: Option<&[Vec<i32>]>,
        route_biases: &[Vec<f32>],
        device: &B::Device,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>)
    where
        B: GorgonKernelBackend,
    {
        let tok_t = Tensor::<B, 1, Int>::from_data(
            TensorData::new(tokens.to_vec(), [batch_size * seq_len]),
            device,
        );
        let h0 = self
            .embedding
            .val()
            .select(0, tok_t)
            .reshape([batch_size, seq_len, self.d_model]);

        let engram_indices = if !self.engram_blocks.is_empty() {
            Some(compute_engram_indices_batched_segmented(
                tokens,
                batch_size,
                seq_len,
                &self.engram_orders,
                self.engram_n_heads,
                self.engram_table_size,
                seg_ids,
            ))
        } else {
            None
        };

        // Compute RoPE (cos, sin) once per forward pass across all attention layers.
        let shared_rope = self
            .layers
            .iter()
            .find_map(|l| l.attn.as_ref())
            .map(|a| rope_cos_sin::<B>(seq_len, a.head_dim, a.rope_base, device));

        let mut all_loads = Vec::with_capacity(self.layers.len());
        let h_final = if let Some(ref ar) = self.attn_res {
            let mut bank: Vec<Tensor<B, 3>> = vec![h0];
            let mut partial: Option<Tensor<B, 3>> = None;

            if ar.sublayer_granularity() {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_mix = ar.read(2 * i, &bank, partial.as_ref());
                    let mut e_delta: Option<Tensor<B, 3>> = None;
                    if let (Some(ref indices), Some(e_idx)) = (
                        &engram_indices,
                        self.engram_layers.iter().position(|&l| l == i),
                    ) {
                        let ed = self.engram_blocks[e_idx].forward_delta(
                            h_mix.clone(),
                            indices,
                            seg_ids,
                        );
                        h_mix = h_mix + ed.clone();
                        e_delta = Some(ed);
                    }
                    let mut d_mix = if let Some(ref mamba) = layer.mamba {
                        mamba.forward_delta(h_mix.clone(), seg_ids)
                    } else if let Some(ref attn) = layer.attn {
                        attn.forward_delta_with_rope(h_mix.clone(), shared_rope.as_ref(), seg_ids)
                    } else {
                        Tensor::zeros([batch_size, seq_len, self.d_model], device)
                    };
                    if let Some(ed) = e_delta {
                        d_mix = ed + d_mix;
                    }
                    partial = Some(match partial {
                        Some(p) => p + d_mix,
                        None => d_mix,
                    });

                    let h_moe = ar.read(2 * i + 1, &bank, partial.as_ref());
                    let bias = route_biases.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                    let (d_moe, loads) = layer.moe.forward_delta_device(h_moe, bias);
                    all_loads.push(loads);
                    partial = Some(partial.expect("partial initialized") + d_moe);

                    if (i + 1).is_multiple_of(ar.block_size()) {
                        bank.push(partial.take().expect("partial present"));
                    }
                }
                ar.read(2 * self.layers.len(), &bank, partial.as_ref())
            } else {
                for (i, layer) in self.layers.iter().enumerate() {
                    let mut h_in = ar.read(i, &bank, partial.as_ref());
                    let mut e_delta: Option<Tensor<B, 3>> = None;
                    if let (Some(ref indices), Some(e_idx)) = (
                        &engram_indices,
                        self.engram_layers.iter().position(|&l| l == i),
                    ) {
                        let ed =
                            self.engram_blocks[e_idx].forward_delta(h_in.clone(), indices, seg_ids);
                        h_in = h_in + ed.clone();
                        e_delta = Some(ed);
                    }
                    let d_mix = if let Some(ref mamba) = layer.mamba {
                        mamba.forward_delta(h_in.clone(), seg_ids)
                    } else if let Some(ref attn) = layer.attn {
                        attn.forward_delta_with_rope(h_in.clone(), shared_rope.as_ref(), seg_ids)
                    } else {
                        Tensor::zeros([batch_size, seq_len, self.d_model], device)
                    };
                    let bias = route_biases.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                    let (d_moe, loads) = layer.moe.forward_delta_device(h_in + d_mix.clone(), bias);
                    all_loads.push(loads);

                    let mut delta = d_mix + d_moe;
                    if let Some(ed) = e_delta {
                        delta = ed + delta;
                    }
                    partial = Some(match partial {
                        Some(p) => p + delta,
                        None => delta,
                    });
                    if (i + 1).is_multiple_of(ar.block_size()) {
                        bank.push(partial.take().expect("partial present"));
                    }
                }
                ar.read(self.layers.len(), &bank, partial.as_ref())
            }
        } else {
            let mut h = h0;
            for (i, layer) in self.layers.iter().enumerate() {
                if let (Some(ref indices), Some(e_idx)) = (
                    &engram_indices,
                    self.engram_layers.iter().position(|&l| l == i),
                ) {
                    let ed = self.engram_blocks[e_idx].forward_delta(h.clone(), indices, seg_ids);
                    h = h + ed;
                }
                if let Some(ref mamba) = layer.mamba {
                    h = mamba.forward(h, seg_ids);
                } else if let Some(ref attn) = layer.attn {
                    let d = attn.forward_delta_with_rope(h.clone(), shared_rope.as_ref(), seg_ids);
                    h = h + d;
                }
                let bias = route_biases.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                let (d_moe, loads) = layer.moe.forward_delta_device(h.clone(), bias);
                h = h + d_moe;
                all_loads.push(loads);
            }
            h
        };

        (self.final_norm.forward_fused(h_final), all_loads)
    }

    /// Forward pass returning `(logits: (B, L, V), per_layer_moe_loads)`.
    pub fn forward(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        route_biases: &[Vec<f32>],
        device: &B::Device,
    ) -> (Tensor<B, 3>, Vec<Vec<f32>>)
    where
        B: GorgonKernelBackend,
    {
        let (h_norm, loads_dev) =
            self.forward_hidden_device(tokens, batch_size, seq_len, None, route_biases, device);
        let logits = match &self.lm_head {
            Some(head) => head.forward_3d(h_norm),
            None => h_norm
                .reshape([batch_size * seq_len, self.d_model])
                .matmul(self.embedding.val().transpose())
                .reshape([batch_size, seq_len, self.vocab_size]),
        };
        let all_loads = loads_dev
            .into_iter()
            .map(|t| {
                t.into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("expert loads f32")
            })
            .collect();
        (logits, all_loads)
    }

    /// Serialize portable weights (including `moe_route_bias.*`) to `safetensors` bytes
    /// directly loadable by `gorgon-serve`.
    pub fn to_safetensors_bytes(&self, route_biases: &[Vec<f32>]) -> Result<Vec<u8>> {
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        insert_tensor(&mut tensors, "embedding.weight", self.embedding.val())?;
        insert_tensor(&mut tensors, "norm_f.weight", self.final_norm.weight.val())?;
        if let Some(ref head) = self.lm_head {
            insert_tensor(&mut tensors, "lm_head.weight", head.weight.val())?;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{i}");
            if let Some(ref mamba) = layer.mamba {
                mamba.write_safetensors(&format!("{prefix}.mixer"), &mut tensors)?;
            }
            if let Some(ref attn) = layer.attn {
                attn.write_safetensors(&format!("{prefix}.mixer"), &mut tensors)?;
            }
            layer
                .moe
                .write_safetensors(&format!("{prefix}.moe"), &mut tensors)?;
            if let Some(bias) = route_biases.get(i) {
                if !bias.is_empty() {
                    tensors.insert(
                        format!("moe_route_bias.{i}"),
                        (vec![bias.len()], f32_slice_to_le_bytes(bias)),
                    );
                }
            }
        }

        for (e_idx, eb) in self.engram_blocks.iter().enumerate() {
            eb.write_safetensors(&format!("engram_blocks.{e_idx}"), &mut tensors)?;
        }
        if let Some(ref ar) = self.attn_res {
            ar.write_safetensors(&mut tensors)?;
        }
        self.mtp.write_safetensors(&mut tensors)?;
        self.critics.write_safetensors(&mut tensors)?;

        let views: Vec<(String, RawTensorView<'_>)> = tensors
            .iter()
            .map(|(k, (shape, data))| {
                (
                    k.clone(),
                    RawTensorView {
                        shape: shape.as_slice(),
                        data: data.as_slice(),
                    },
                )
            })
            .collect();
        safetensors::serialize(views, &None)
            .map_err(|e| TrainError::Invalid(format!("hybrid safetensors serialize: {e}")))
    }

    /// Load portable `safetensors` bytes into this hybrid model.
    pub fn load_safetensors_bytes(&mut self, bytes: &[u8], device: &B::Device) -> Result<()> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| TrainError::Invalid(format!("hybrid safetensors deserialize: {e}")))?;
        self.embedding = make_named_param(
            "embedding.weight",
            load_st_2d(&st, "embedding.weight", device)?,
        );
        self.final_norm.weight =
            make_named_param("norm_f.weight", load_st_1d(&st, "norm_f.weight", device)?);
        if let Some(ref mut head) = self.lm_head {
            head.weight =
                make_named_param("lm_head.weight", load_st_2d(&st, "lm_head.weight", device)?);
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("layers.{i}");
            if let Some(ref mut mamba) = layer.mamba {
                mamba.load_safetensors(&format!("{prefix}.mixer"), &st, device)?;
            }
            if let Some(ref mut attn) = layer.attn {
                attn.load_safetensors(&format!("{prefix}.mixer"), &st, device)?;
            }
            layer
                .moe
                .load_safetensors(&format!("{prefix}.moe"), &st, device)?;
        }
        for (e_idx, eb) in self.engram_blocks.iter_mut().enumerate() {
            eb.load_safetensors(&format!("engram_blocks.{e_idx}"), &st, device)?;
        }
        if let Some(ref mut ar) = self.attn_res {
            ar.load_safetensors(&st, device)?;
        }
        if !self.mtp.is_empty() {
            self.mtp.load_safetensors(&st, device)?;
        }
        if !self.critics.is_empty() {
            self.critics.load_safetensors(&st, device)?;
        }
        Ok(())
    }
}

/// Unified trainable model dispatching cleanly between pure-Mamba (`GorgonMambaLm`)
/// and paired hybrid (`GorgonHybridLm`: Mamba2/GQA + MoE + Engram + BlockAttnRes).
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ActiveModel<B: Backend> {
    Mamba(GorgonMambaLm<B>),
    Hybrid(GorgonHybridLm<B>),
}

impl<B: Backend> ActiveModel<B> {
    /// Returns `true` when `cfg` activates hybrid paired layers (MoE, GQA, Engram, or BlockAttnRes).
    pub fn is_hybrid_config(cfg: &ModelConfig) -> bool {
        cfg.n_experts > 1
            || cfg.use_engram
            || cfg.use_block_attn_res
            || (0..cfg.n_layers).any(|i| cfg.is_attention_layer(i))
    }

    /// Reject model config options not yet implemented in `gorgon-train` so checkpoints
    /// cannot silently diverge from `gorgon-serve`.
    pub fn validate_training_config(cfg: &ModelConfig) -> Result<()> {
        if cfg.moe_latent_dim.is_some() {
            return Err(TrainError::Invalid(
                "moe_latent_dim (Stable LatentMoE) is not yet supported in gorgon-train".into(),
            ));
        }
        if cfg.recurrent_mixer == "gdn2" {
            return Err(TrainError::Invalid(
                "recurrent_mixer=\"gdn2\" is not yet supported in gorgon-train".into(),
            ));
        }
        if Self::is_hybrid_config(cfg) && cfg.block_mode == "sequential" {
            return Err(TrainError::Invalid(
                "block_mode=\"sequential\" with hybrid features (MoE/GQA/Engram/BlockAttnRes) is not yet supported in gorgon-train; use block_mode=\"paired\"".into(),
            ));
        }
        Ok(())
    }

    pub fn try_init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Result<Self> {
        Self::validate_training_config(cfg)?;
        Ok(Self::init(cfg, seed, device))
    }

    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        if Self::is_hybrid_config(cfg) {
            Self::Hybrid(GorgonHybridLm::init(cfg, seed, device))
        } else {
            Self::Mamba(GorgonMambaLm::init(cfg, seed, device))
        }
    }

    pub fn is_hybrid(&self) -> bool {
        matches!(self, Self::Hybrid(_))
    }

    pub fn lm_head_weight(&self) -> Tensor<B, 2> {
        match self {
            Self::Mamba(m) => m.lm_head_weight(),
            Self::Hybrid(h) => h.lm_head_weight(),
        }
    }

    pub fn param_specs(&self) -> Vec<(burn::module::ParamId, String, usize)> {
        match self {
            Self::Mamba(m) => m.param_specs(),
            Self::Hybrid(h) => h.param_specs(),
        }
    }

    pub fn forward_hidden_device(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        seg_ids: Option<&[Vec<i32>]>,
        route_biases: &[Vec<f32>],
        device: &B::Device,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>)
    where
        B: GorgonKernelBackend,
    {
        match self {
            Self::Mamba(m) => {
                let inputs = Tensor::<B, 2, Int>::from_data(
                    TensorData::new(tokens.to_vec(), [batch_size, seq_len]),
                    device,
                );
                (m.forward_hidden(inputs, seg_ids), Vec::new())
            }
            Self::Hybrid(h) => {
                h.forward_hidden_device(tokens, batch_size, seq_len, seg_ids, route_biases, device)
            }
        }
    }

    pub fn forward_logits_device(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        seg_ids: Option<&[Vec<i32>]>,
        route_biases: &[Vec<f32>],
        device: &B::Device,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>)
    where
        B: GorgonKernelBackend,
    {
        let (h_norm, loads) =
            self.forward_hidden_device(tokens, batch_size, seq_len, seg_ids, route_biases, device);
        let w = self.lm_head_weight();
        let [v, d] = w.dims();
        let logits = h_norm
            .reshape([batch_size * seq_len, d])
            .matmul(w.transpose())
            .reshape([batch_size, seq_len, v]);
        (logits, loads)
    }

    pub fn has_mtp(&self) -> bool {
        match self {
            Self::Mamba(m) => !m.mtp.is_empty(),
            Self::Hybrid(h) => !h.mtp.is_empty(),
        }
    }

    pub fn mtp_loss_weight(&self) -> f64 {
        match self {
            Self::Mamba(m) => m.mtp.mtp_loss_weight,
            Self::Hybrid(h) => h.mtp.mtp_loss_weight,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mtp_device(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        seg_ids: Option<&[Vec<i32>]>,
        route_biases: &[Vec<f32>],
        soft_kl_weight_override: Option<f64>,
        loss_weight_override: Option<f64>,
        detach_trunk: bool,
        device: &B::Device,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>, Vec<Tensor<B, 1>>)
    where
        B: GorgonKernelBackend,
    {
        match self {
            Self::Mamba(m) => {
                let inputs = Tensor::<B, 2, Int>::from_data(
                    TensorData::new(tokens.to_vec(), [batch_size, seq_len]),
                    device,
                );
                let (logits, aux) = m.forward_with_mtp(
                    inputs,
                    seg_ids,
                    soft_kl_weight_override,
                    loss_weight_override,
                    detach_trunk,
                );
                (logits, aux, Vec::new())
            }
            Self::Hybrid(h) => {
                let (h_trunk, loads) = h.forward_hidden_device(
                    tokens,
                    batch_size,
                    seq_len,
                    seg_ids,
                    route_biases,
                    device,
                );
                let tok_t = Tensor::<B, 1, Int>::from_data(
                    TensorData::new(tokens.to_vec(), [batch_size * seq_len]),
                    device,
                );
                let embed = h
                    .embedding
                    .val()
                    .select(0, tok_t)
                    .reshape([batch_size, seq_len, h.d_model]);
                let (h_ntp, aux) = h.mtp.forward_with_soft_kl(
                    h_trunk,
                    embed,
                    h.lm_head_weight(),
                    seg_ids,
                    soft_kl_weight_override,
                    loss_weight_override,
                    detach_trunk,
                );
                let w = if detach_trunk {
                    h.lm_head_weight().detach()
                } else {
                    h.lm_head_weight()
                };
                let [v, d] = w.dims();
                let logits = h_ntp
                    .reshape([batch_size * seq_len, d])
                    .matmul(w.transpose())
                    .reshape([batch_size, seq_len, v]);
                (logits, aux, loads)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    pub fn forward_with_critics_device(
        &self,
        tokens: &[i64],
        batch_size: usize,
        seq_len: usize,
        seg_ids: Option<&[Vec<i32>]>,
        route_biases: &[Vec<f32>],
        device: &B::Device,
    ) -> (
        Tensor<B, 3>,
        BTreeMap<String, Tensor<B, 3>>,
        Vec<Tensor<B, 1>>,
    )
    where
        B: GorgonKernelBackend,
    {
        let (h_norm, loads) =
            self.forward_hidden_device(tokens, batch_size, seq_len, seg_ids, route_biases, device);
        let critic_outs = match self {
            Self::Mamba(m) => m.critics.forward_all(h_norm.clone()),
            Self::Hybrid(h) => h.critics.forward_all(h_norm.clone()),
        };
        let w = self.lm_head_weight();
        let [v, d] = w.dims();
        let logits = h_norm
            .reshape([batch_size * seq_len, d])
            .matmul(w.transpose())
            .reshape([batch_size, seq_len, v]);
        (logits, critic_outs, loads)
    }

    pub fn to_safetensors_bytes(&self, route_biases: &[Vec<f32>]) -> Result<Vec<u8>> {
        match self {
            Self::Mamba(m) => m.to_safetensors_bytes(),
            Self::Hybrid(h) => h.to_safetensors_bytes(route_biases),
        }
    }

    pub fn load_safetensors_bytes(&mut self, bytes: &[u8], device: &B::Device) -> Result<()> {
        match self {
            Self::Mamba(m) => m.load_safetensors_bytes(bytes, device),
            Self::Hybrid(h) => h.load_safetensors_bytes(bytes, device),
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use burn::optim::{GradientsParams, Optimizer};
    use tempfile::tempdir;

    use super::*;
    use crate::conformance::{assert_allclose, FP32_ATOL, FP32_RTOL};
    use crate::muon::{BalanceMode, MoEBalancer};
    use crate::optim::{build_adamw, cross_entropy_loss};

    type CpuAd = Autodiff<NdArray<f32>>;

    fn mini_010_config() -> ModelConfig {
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
                "use_engram": true,
                "engram_layers": [1],
                "engram_orders": [2, 3],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 67,
                "engram_conv_width": 4,
                "use_block_attn_res": true,
                "attn_res_block_size": 2,
                "attn_res_granularity": "layer"
            }"#,
        )
        .unwrap();
        cfg.validate().unwrap();
        cfg
    }

    #[test]
    fn mini_010_paired_hybrid_gqa_moe_engram_block_attn_res_trains_and_serves_with_fp32_parity() {
        use candle_core::Device as CandleDevice;
        use gorgon_serve::engine::{CandleGorgonEngine, Engine};

        let cfg = mini_010_config();
        let device = Default::default();
        let mut model = GorgonHybridLm::<CpuAd>::init(&cfg, 7, &device);
        let mut optim = build_adamw(0.01, 0.999).init();
        let mut balancers: Vec<MoEBalancer> = (0..cfg.n_layers)
            .map(|_| MoEBalancer::new(cfg.n_experts, 0.005, 0.04, BalanceMode::Id))
            .collect();

        let inputs: Vec<i64> = (0..32).map(|i| ((i * 13 + 3) % 128) as i64).collect();
        let targets: Vec<i64> = (0..32).map(|i| ((i * 13 + 4) % 128) as i64).collect();

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..6 {
            let biases: Vec<Vec<f32>> = balancers.iter().map(|b| b.biases().to_vec()).collect();
            let (logits, loads) = model.forward(&inputs, 2, 16, &biases, &device);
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
                bal.update(layer_loads, step as f32 / 6.0);
            }
        }
        assert!(
            last_loss < first_loss - 0.2,
            "expected paired hybrid loss descent: first={first_loss:.4}, last={last_loss:.4}"
        );

        // Export portable safetensors + .config.json and load directly into Candle gorgon-serve!
        let biases: Vec<Vec<f32>> = balancers.iter().map(|b| b.biases().to_vec()).collect();
        let dir = tempdir().unwrap();
        let weights_path = dir.path().join("weights.safetensors");
        let sidecar_path = ModelConfig::sidecar_path_for(&weights_path);
        std::fs::write(&weights_path, model.to_safetensors_bytes(&biases).unwrap()).unwrap();
        std::fs::write(&sidecar_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut serve = CandleGorgonEngine::load_from_files(&weights_path, None, CandleDevice::Cpu)
            .expect("gorgon-serve loads GorgonHybridLm checkpoint");

        let prompt_u32: Vec<u32> = (0..10u32).map(|i| (i * 11 + 7) % 128).collect();
        let next_tok: u32 = 19;
        let mut full_i64: Vec<i64> = prompt_u32.iter().map(|&t| t as i64).collect();
        full_i64.push(next_tok as i64);

        let (burn_logits_t, _) = model.forward(&full_i64, 1, 11, &biases, &device);
        let burn_logits = burn_logits_t.into_data().to_vec::<f32>().unwrap();
        let v = cfg.vocab_size;

        let (serve_prefill_t, mut state) = serve.prefill(&prompt_u32).unwrap();
        let serve_prefill = serve_prefill_t
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let serve_step = serve
            .step(next_tok, &mut state)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        assert_allclose(
            &burn_logits[0..10 * v],
            &serve_prefill,
            FP32_RTOL,
            FP32_ATOL,
            "hybrid_burn_train_vs_candle_serve_prefill",
        );
        assert_allclose(
            &burn_logits[10 * v..11 * v],
            &serve_step,
            FP32_RTOL,
            FP32_ATOL,
            "hybrid_burn_train_vs_candle_serve_step",
        );
    }

    #[test]
    fn sparse_moe_matches_dense_fwd_and_bwd_fp32() {
        let mut cfg = mini_010_config();
        cfg.n_experts = 8;
        cfg.top_k = 2;
        cfg.n_shared_experts = 1;
        cfg.validate().unwrap();
        let dev = Default::default();
        let moe = MoEBlock::<CpuAd>::init("moe", &cfg, 77, &dev);
        let bias = vec![0.05f32, -0.02, 0.01, -0.04, 0.03, 0.0, -0.01, 0.02];

        let b = 2usize;
        let l = 12usize;
        let d = cfg.d_model;
        let x_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) * 0.05)
            .collect();
        let w_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 29 % 37) as f32 - 18.0) * 0.03)
            .collect();

        let x_sp = Tensor::<CpuAd, 3>::from_data(TensorData::new(x_vals.clone(), [b, l, d]), &dev)
            .require_grad();
        let w_sp = Tensor::<CpuAd, 3>::from_data(TensorData::new(w_vals.clone(), [b, l, d]), &dev);
        let (y_sp, loads_sp) = moe.forward_delta_device(x_sp.clone(), &bias);
        let g_sp = (y_sp.clone() * w_sp).sum().backward();

        let x_dn =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(x_vals, [b, l, d]), &dev).require_grad();
        let w_dn = Tensor::<CpuAd, 3>::from_data(TensorData::new(w_vals, [b, l, d]), &dev);
        let (y_dn, loads_dn) = moe.forward_delta_dense(x_dn.clone(), &bias);
        let g_dn = (y_dn.clone() * w_dn).sum().backward();

        assert_allclose(
            &y_sp.into_data().to_vec::<f32>().unwrap(),
            &y_dn.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_fwd",
        );
        assert_allclose(
            &loads_sp.into_data().to_vec::<f32>().unwrap(),
            &loads_dn.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_loads",
        );
        assert_allclose(
            &x_sp
                .grad(&g_sp)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &x_dn
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_dx",
        );
        assert_allclose(
            &moe.router
                .weight
                .grad(&g_sp)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &moe.router
                .weight
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_drouter",
        );
        let w_gu_sp = moe
            .w_gate_up
            .as_ref()
            .unwrap()
            .grad(&g_sp)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let w_gu_dn = moe
            .w_gate_up
            .as_ref()
            .unwrap()
            .grad(&g_dn)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(
            &w_gu_sp,
            &w_gu_dn,
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_w_gate_up_grad",
        );

        let w_dn_sp = moe
            .w_down
            .as_ref()
            .unwrap()
            .grad(&g_sp)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let w_dn_dn = moe
            .w_down
            .as_ref()
            .unwrap()
            .grad(&g_dn)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(
            &w_dn_sp,
            &w_dn_dn,
            FP32_RTOL,
            FP32_ATOL,
            "sparse_vs_dense_moe_w_down_grad",
        );
    }

    #[test]
    fn moe_3d_packed_safetensors_legacy_and_packed_roundtrip() {
        let dev = Default::default();
        let cfg = mini_010_config();
        let moe = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 777, &dev);

        // Verify Muon 3D parameter spec routing
        let mut specs = Vec::new();
        moe.param_specs("layers.0.moe", &mut specs);
        assert!(specs
            .iter()
            .any(|(_, name, ndim)| name == "layers.0.moe.experts.w_gate_up" && *ndim == 3));
        assert!(specs
            .iter()
            .any(|(_, name, ndim)| name == "layers.0.moe.experts.w_down" && *ndim == 3));
        for (_, name, ndim) in &specs {
            if name.ends_with(".experts.w_gate_up") || name.ends_with(".experts.w_down") {
                assert!(crate::muon::is_muon_param(name, *ndim));
            }
        }

        // Export legacy keys (`experts.{e}.{gate,up,down}.weight`) for gorgon-serve compatibility.
        let mut legacy_map = BTreeMap::new();
        moe.write_safetensors("layers.0.moe", &mut legacy_map)
            .expect("write legacy safetensors");
        for e in 0..cfg.n_experts {
            assert!(legacy_map.contains_key(&format!("layers.0.moe.experts.{e}.gate.weight")));
            assert!(legacy_map.contains_key(&format!("layers.0.moe.experts.{e}.up.weight")));
            assert!(legacy_map.contains_key(&format!("layers.0.moe.experts.{e}.down.weight")));
        }

        let legacy_views: BTreeMap<&str, RawTensorView<'_>> = legacy_map
            .iter()
            .map(|(k, (shape, bytes))| (k.as_str(), RawTensorView { shape, data: bytes }))
            .collect();
        let legacy_bytes =
            safetensors::serialize(legacy_views, &None).expect("serialize legacy safetensors");
        let legacy_st = SafeTensors::deserialize(&legacy_bytes).expect("deserialize legacy");

        let mut loaded_legacy = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 1, &dev);
        loaded_legacy
            .load_safetensors("layers.0.moe", &legacy_st, &dev)
            .expect("load legacy into 3D packed");

        // Also test direct 3D-packed load
        let mut packed_map = BTreeMap::new();
        insert_tensor(
            &mut packed_map,
            "layers.0.moe.norm.weight",
            moe.norm.weight.val(),
        )
        .unwrap();
        insert_tensor(
            &mut packed_map,
            "layers.0.moe.router.weight",
            moe.router.weight.val(),
        )
        .unwrap();
        insert_tensor(
            &mut packed_map,
            "layers.0.moe.experts.w_gate_up",
            moe.w_gate_up.as_ref().unwrap().val(),
        )
        .unwrap();
        insert_tensor(
            &mut packed_map,
            "layers.0.moe.experts.w_down",
            moe.w_down.as_ref().unwrap().val(),
        )
        .unwrap();
        for (s, exp) in moe.shared_experts.iter().enumerate() {
            exp.write_safetensors(&format!("layers.0.moe.shared_experts.{s}"), &mut packed_map)
                .unwrap();
        }
        let packed_views: BTreeMap<&str, RawTensorView<'_>> = packed_map
            .iter()
            .map(|(k, (shape, bytes))| (k.as_str(), RawTensorView { shape, data: bytes }))
            .collect();
        let packed_bytes =
            safetensors::serialize(packed_views, &None).expect("serialize packed safetensors");
        let packed_st = SafeTensors::deserialize(&packed_bytes).expect("deserialize packed");

        let mut loaded_packed = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 2, &dev);
        loaded_packed
            .load_safetensors("layers.0.moe", &packed_st, &dev)
            .expect("load 3D packed directly");

        let x = Tensor::<CpuAd, 3>::from_data(
            TensorData::new(
                (0..2 * 8 * cfg.d_model)
                    .map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.04)
                    .collect::<Vec<_>>(),
                [2, 8, cfg.d_model],
            ),
            &dev,
        );
        let bias = vec![0.0f32; cfg.n_experts];
        let (y_orig, _) = moe.forward_delta_device(x.clone(), &bias);
        let (y_leg, _) = loaded_legacy.forward_delta_device(x.clone(), &bias);
        let (y_pck, _) = loaded_packed.forward_delta_device(x, &bias);
        let orig_v = y_orig.into_data().to_vec::<f32>().unwrap();
        assert_allclose(
            &y_leg.into_data().to_vec::<f32>().unwrap(),
            &orig_v,
            1e-6,
            1e-6,
            "moe legacy safetensors roundtrip",
        );
        assert_allclose(
            &y_pck.into_data().to_vec::<f32>().unwrap(),
            &orig_v,
            1e-6,
            1e-6,
            "moe 3d packed safetensors roundtrip",
        );
    }

    #[test]
    fn moe_adversarial_extreme_skew_zero_token_experts_and_zero_experts() {
        let dev = Default::default();

        // 1. Extreme routing skew: all tokens routed to expert 0; experts 1..4 get 0 tokens.
        let mut cfg = mini_010_config();
        cfg.n_experts = 4;
        cfg.top_k = 1;
        cfg.n_shared_experts = 1;
        cfg.validate().unwrap();
        let moe = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 901, &dev);
        let bias = vec![100.0f32, -100.0, -100.0, -100.0];

        let b = 2usize;
        let l = 10usize;
        let d = cfg.d_model;
        let x_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.04)
            .collect();
        let w_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 23 % 31) as f32 - 15.0) * 0.03)
            .collect();

        let x_sp = Tensor::<CpuAd, 3>::from_data(TensorData::new(x_vals.clone(), [b, l, d]), &dev)
            .require_grad();
        let w_sp = Tensor::<CpuAd, 3>::from_data(TensorData::new(w_vals.clone(), [b, l, d]), &dev);
        let (y_sp, loads_sp) = moe.forward_delta_device(x_sp.clone(), &bias);
        let g_sp = (y_sp.clone() * w_sp).sum().backward();

        let x_dn =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(x_vals, [b, l, d]), &dev).require_grad();
        let w_dn = Tensor::<CpuAd, 3>::from_data(TensorData::new(w_vals, [b, l, d]), &dev);
        let (y_dn, loads_dn) = moe.forward_delta_dense(x_dn.clone(), &bias);
        let g_dn = (y_dn.clone() * w_dn).sum().backward();

        let loads_v = loads_sp.into_data().to_vec::<f32>().unwrap();
        assert_eq!(loads_v, vec![(b * l) as f32, 0.0, 0.0, 0.0]);
        assert_allclose(
            &loads_v,
            &loads_dn.into_data().to_vec::<f32>().unwrap(),
            1e-5,
            1e-5,
            "extreme_skew_loads",
        );
        assert_allclose(
            &y_sp.into_data().to_vec::<f32>().unwrap(),
            &y_dn.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "extreme_skew_fwd",
        );
        assert_allclose(
            &x_sp
                .grad(&g_sp)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &x_dn
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "extreme_skew_dx",
        );
        assert_allclose(
            &moe.router
                .weight
                .grad(&g_sp)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &moe.router
                .weight
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "extreme_skew_drouter",
        );
        let dw_gu_sp = moe
            .w_gate_up
            .as_ref()
            .unwrap()
            .grad(&g_sp)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_gu_dn = moe
            .w_gate_up
            .as_ref()
            .unwrap()
            .grad(&g_dn)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(
            &dw_gu_sp,
            &dw_gu_dn,
            FP32_RTOL,
            FP32_ATOL,
            "extreme_skew_dw_gate_up",
        );
        let per_e_gu = dw_gu_sp.len() / cfg.n_experts;
        assert!(
            dw_gu_sp[per_e_gu..].iter().all(|&v| v == 0.0),
            "0-token experts must have exact 0.0 w_gate_up grad"
        );
        let dw_dn_sp = moe
            .w_down
            .as_ref()
            .unwrap()
            .grad(&g_sp)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_dn_dn = moe
            .w_down
            .as_ref()
            .unwrap()
            .grad(&g_dn)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_allclose(
            &dw_dn_sp,
            &dw_dn_dn,
            FP32_RTOL,
            FP32_ATOL,
            "extreme_skew_dw_down",
        );
        let per_e_dn = dw_dn_sp.len() / cfg.n_experts;
        assert!(
            dw_dn_sp[per_e_dn..].iter().all(|&v| v == 0.0),
            "0-token experts must have exact 0.0 w_down grad"
        );

        // 2. n_experts == 0 with 1 shared expert: forward, backward, and safetensors roundtrip.
        let mut cfg0 = mini_010_config();
        cfg0.n_experts = 0;
        cfg0.top_k = 0;
        cfg0.n_shared_experts = 1;
        let moe0 = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg0, 902, &dev);
        assert!(moe0.w_gate_up.is_none() && moe0.w_down.is_none());
        let x0 = Tensor::<CpuAd, 3>::from_data(
            TensorData::new(vec![0.1f32; 2 * 4 * d], [2, 4, d]),
            &dev,
        )
        .require_grad();
        let (y0, loads0) = moe0.forward_delta_device(x0.clone(), &[]);
        assert_eq!(loads0.dims(), [1]);
        let g0 = y0.clone().sum().backward();
        let dx0 = x0.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(dx0.iter().all(|v| v.is_finite()));

        let mut st_map = BTreeMap::new();
        moe0.write_safetensors("layers.0.moe", &mut st_map).unwrap();
        let views: BTreeMap<&str, RawTensorView<'_>> = st_map
            .iter()
            .map(|(k, (shape, bytes))| (k.as_str(), RawTensorView { shape, data: bytes }))
            .collect();
        let bytes = safetensors::serialize(views, &None).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut moe0_loaded = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg0, 1, &dev);
        moe0_loaded
            .load_safetensors("layers.0.moe", &st, &dev)
            .expect("n_experts == 0 safetensors roundtrip");
    }

    #[test]
    fn moe_load_safetensors_rejects_shape_mismatch_and_incomplete_packed_keys() {
        let dev = Default::default();
        let cfg = mini_010_config();
        let moe = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 778, &dev);

        let serialize = |map: &BTreeMap<String, (Vec<usize>, Vec<u8>)>| -> Vec<u8> {
            let views: BTreeMap<&str, RawTensorView<'_>> = map
                .iter()
                .map(|(k, (shape, bytes))| (k.as_str(), RawTensorView { shape, data: bytes }))
                .collect();
            safetensors::serialize(views, &None).unwrap()
        };

        // Helper to build a valid packed checkpoint map.
        let base_packed = || {
            let mut m = BTreeMap::new();
            insert_tensor(&mut m, "layers.0.moe.norm.weight", moe.norm.weight.val()).unwrap();
            insert_tensor(
                &mut m,
                "layers.0.moe.router.weight",
                moe.router.weight.val(),
            )
            .unwrap();
            insert_tensor(
                &mut m,
                "layers.0.moe.experts.w_gate_up",
                moe.w_gate_up.as_ref().unwrap().val(),
            )
            .unwrap();
            insert_tensor(
                &mut m,
                "layers.0.moe.experts.w_down",
                moe.w_down.as_ref().unwrap().val(),
            )
            .unwrap();
            for (s, exp) in moe.shared_experts.iter().enumerate() {
                exp.write_safetensors(&format!("layers.0.moe.shared_experts.{s}"), &mut m)
                    .unwrap();
            }
            m
        };

        // 1. Half-packed checkpoint (missing w_down) must error cleanly.
        let mut half = base_packed();
        half.remove("layers.0.moe.experts.w_down");
        let bytes = serialize(&half);
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut dst = MoEBlock::<CpuAd>::init("layers.0.moe", &cfg, 1, &dev);
        let err = dst
            .load_safetensors("layers.0.moe", &st, &dev)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("incomplete 3D-packed"),
            "unexpected error for half-packed: {err}"
        );

        // 2. 3D-packed shape mismatch must error cleanly instead of panicking later.
        let mut bad_packed = base_packed();
        let bad_shape = vec![cfg.n_experts, cfg.d_model, 1];
        bad_packed.insert(
            "layers.0.moe.experts.w_gate_up".to_string(),
            (
                bad_shape,
                f32_slice_to_le_bytes(&vec![0.0f32; cfg.n_experts * cfg.d_model]),
            ),
        );
        let bytes = serialize(&bad_packed);
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let err = dst
            .load_safetensors("layers.0.moe", &st, &dev)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("shape mismatch"),
            "unexpected error for bad packed shape: {err}"
        );

        // 3. Legacy per-expert shape mismatch must error cleanly instead of panicking in cat/stack.
        let mut bad_legacy = BTreeMap::new();
        moe.write_safetensors("layers.0.moe", &mut bad_legacy)
            .unwrap();
        bad_legacy.insert(
            "layers.0.moe.experts.0.gate.weight".to_string(),
            (
                vec![1, cfg.d_model],
                f32_slice_to_le_bytes(&vec![0.0f32; cfg.d_model]),
            ),
        );
        let bytes = serialize(&bad_legacy);
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let err = dst
            .load_safetensors("layers.0.moe", &st, &dev)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("shape mismatch"),
            "unexpected error for bad legacy shape: {err}"
        );

        // 4. Missing legacy expert key must error cleanly.
        let mut missing_legacy = BTreeMap::new();
        moe.write_safetensors("layers.0.moe", &mut missing_legacy)
            .unwrap();
        missing_legacy.remove("layers.0.moe.experts.0.down.weight");
        let bytes = serialize(&missing_legacy);
        let st = SafeTensors::deserialize(&bytes).unwrap();
        assert!(dst.load_safetensors("layers.0.moe", &st, &dev).is_err());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn moe_3d_packed_metal_parity_and_determinism() {
        use burn::backend::wgpu::WgpuDevice;
        use burn::backend::Wgpu;
        type MetalAd = Autodiff<Wgpu<f32, i32>>;

        let dev = WgpuDevice::default();
        let cfg = mini_010_config();
        let moe = MoEBlock::<MetalAd>::init("layers.0.moe", &cfg, 555, &dev);
        let bias = vec![0.1, -0.05, 0.0, 0.08][..cfg.n_experts].to_vec();

        let b = 2usize;
        let l = 12usize;
        let d = cfg.d_model;
        let x_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) * 0.05)
            .collect();
        let w_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 29 % 37) as f32 - 18.0) * 0.03)
            .collect();

        // Run 1 (fused 3D)
        let x1 = Tensor::<MetalAd, 3>::from_data(TensorData::new(x_vals.clone(), [b, l, d]), &dev)
            .require_grad();
        let w1 = Tensor::<MetalAd, 3>::from_data(TensorData::new(w_vals.clone(), [b, l, d]), &dev);
        let (y1, loads1) = moe.forward_delta_device(x1.clone(), &bias);
        let g1 = (y1.clone() * w1).sum().backward();

        // Run 2 (fused 3D, identical inputs -> bit-exact 0.0 diff)
        let x2 = Tensor::<MetalAd, 3>::from_data(TensorData::new(x_vals.clone(), [b, l, d]), &dev)
            .require_grad();
        let w2 = Tensor::<MetalAd, 3>::from_data(TensorData::new(w_vals.clone(), [b, l, d]), &dev);
        let (y2, _) = moe.forward_delta_device(x2.clone(), &bias);
        let g2 = (y2.clone() * w2).sum().backward();

        // Dense reference on Metal
        let x_dn = Tensor::<MetalAd, 3>::from_data(TensorData::new(x_vals, [b, l, d]), &dev)
            .require_grad();
        let w_dn = Tensor::<MetalAd, 3>::from_data(TensorData::new(w_vals, [b, l, d]), &dev);
        let (y_dn, loads_dn) = moe.forward_delta_dense(x_dn.clone(), &bias);
        let g_dn = (y_dn.clone() * w_dn).sum().backward();

        let y1_v = y1.into_data().to_vec::<f32>().unwrap();
        let y2_v = y2.into_data().to_vec::<f32>().unwrap();
        assert_eq!(
            y1_v, y2_v,
            "Metal fused MoE forward must be bit-exact deterministic"
        );

        let dx1 = x1.grad(&g1).unwrap().into_data().to_vec::<f32>().unwrap();
        let dx2 = x2.grad(&g2).unwrap().into_data().to_vec::<f32>().unwrap();
        assert_eq!(
            dx1, dx2,
            "Metal fused MoE dx must be bit-exact deterministic"
        );

        assert_allclose(
            &y1_v,
            &y_dn.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_fwd",
        );
        assert_allclose(
            &loads1.into_data().to_vec::<f32>().unwrap(),
            &loads_dn.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_loads",
        );
        assert_allclose(
            &dx1,
            &x_dn
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_dx",
        );
        assert_allclose(
            &moe.router
                .weight
                .grad(&g1)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &moe.router
                .weight
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_drouter",
        );
        assert_allclose(
            &moe.w_gate_up
                .as_ref()
                .unwrap()
                .grad(&g1)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &moe.w_gate_up
                .as_ref()
                .unwrap()
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_w_gate_up_grad",
        );
        assert_allclose(
            &moe.w_down
                .as_ref()
                .unwrap()
                .grad(&g1)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            &moe.w_down
                .as_ref()
                .unwrap()
                .grad(&g_dn)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "metal_fused_vs_dense_moe_w_down_grad",
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn moe_3d_packed_cuda_bf16_finite_and_grads() {
        use burn::backend::cuda::CudaDevice;
        use burn::backend::Cuda;
        use burn::tensor::bf16;
        type CudaBf16Ad = Autodiff<Cuda<bf16, i32>>;

        let dev = CudaDevice::new(0);
        let cfg = mini_010_config();
        let moe = MoEBlock::<CudaBf16Ad>::init("layers.0.moe", &cfg, 555, &dev);
        let bias = vec![0.0f32; cfg.n_experts];
        let b = 2usize;
        let l = 16usize;
        let d = cfg.d_model;
        let x_vals: Vec<f32> = (0..b * l * d)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) * 0.05)
            .collect();
        let x = Tensor::<CudaBf16Ad, 3>::from_data(TensorData::new(x_vals, [b, l, d]), &dev)
            .require_grad();
        let (y, _loads) = moe.forward_delta_device(x.clone(), &bias);
        let y_v = y
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            y_v.iter().all(|v| v.is_finite()),
            "CUDA bf16 MoE fwd non-finite"
        );
        let g = y.sum().backward();
        let dx = x
            .grad(&g)
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            dx.iter().all(|v| v.is_finite()),
            "CUDA bf16 MoE dx non-finite"
        );
        let dw_gu = moe
            .w_gate_up
            .as_ref()
            .unwrap()
            .grad(&g)
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert!(dw_gu.iter().all(|v| v.is_finite()) && dw_gu.iter().any(|v| *v != 0.0));
        let dw_dn = moe
            .w_down
            .as_ref()
            .unwrap()
            .grad(&g)
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert!(dw_dn.iter().all(|v| v.is_finite()) && dw_dn.iter().any(|v| *v != 0.0));
    }
}
