//! Gated Grouped-Query Attention (GQA) with RoPE, optional QK-Norm, sigmoid output gate,
//! and truncatable KV cache for ReplaySSM rollback.

use candle_core::{DType, Device, Tensor, D};

use crate::engine::config::ModelConfig;
use crate::engine::ops::{apply_rope_bhtd, rope_cos_sin, sigmoid, RmsNorm};
use crate::engine::quant::{LinearLayer, WeightStore};
use crate::error::Result;

/// Explicit KV cache for one attention layer.
#[derive(Debug, Clone)]
pub struct AttentionState {
    /// `(1, H_kv, T, Dh)` fp32 post-QK-Norm, post-RoPE keys.
    pub k_cache: Option<Tensor>,
    /// `(1, H_kv, T, Dh)` fp32 values.
    pub v_cache: Option<Tensor>,
}

impl AttentionState {
    pub fn empty() -> Self {
        Self {
            k_cache: None,
            v_cache: None,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.k_cache
            .as_ref()
            .and_then(|k| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Truncate KV cache back to `new_len` tokens (O(1) rollback for `verify_block`).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len == 0 {
            self.k_cache = None;
            self.v_cache = None;
            return Ok(());
        }
        if let (Some(k), Some(v)) = (&self.k_cache, &self.v_cache) {
            let cur = k.dim(2)?;
            if new_len < cur {
                self.k_cache = Some(k.narrow(2, 0, new_len)?.contiguous()?);
                self.v_cache = Some(v.narrow(2, 0, new_len)?.contiguous()?);
            }
        }
        Ok(())
    }
}

/// Pre-norm causal Gated GQA block matching `src/model/cuda_backend.py::AttentionBlock`.
#[derive(Debug, Clone)]
pub struct AttentionBlock {
    pub norm: RmsNorm,
    pub qkv_proj: LinearLayer,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub g_proj: Option<LinearLayer>,
    pub o_proj: LinearLayer,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f64,
}

impl AttentionBlock {
    pub fn load(store: &WeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm = RmsNorm::new(store.get_f32(&format!("{prefix}.norm.weight"))?);
        let qkv_proj = store.get_linear(&format!("{prefix}.qkv_proj"), false)?;
        let (q_norm, k_norm) = if config.attn_qk_norm {
            (
                Some(RmsNorm::new(
                    store.get_f32(&format!("{prefix}.q_norm.weight"))?,
                )),
                Some(RmsNorm::new(
                    store.get_f32(&format!("{prefix}.k_norm.weight"))?,
                )),
            )
        } else {
            (None, None)
        };
        let g_proj = if config.attn_output_gate {
            Some(store.get_linear(&format!("{prefix}.g_proj"), false)?)
        } else {
            None
        };
        let o_proj = store.get_linear(&format!("{prefix}.o_proj"), false)?;
        Ok(Self {
            norm,
            qkv_proj,
            q_norm,
            k_norm,
            g_proj,
            o_proj,
            n_heads: config.n_attn_heads_resolved(),
            n_kv_heads: config.n_kv_heads_resolved(),
            head_dim: config.attn_head_dim(),
            rope_base: config.rope_base,
        })
    }

    fn repeat_kv(&self, x: &Tensor) -> Result<Tensor> {
        let n_rep = self.n_heads / self.n_kv_heads;
        if n_rep == 1 {
            return Ok(x.clone());
        }
        let (b, h_kv, t, dh) = x.dims4()?;
        let expanded =
            x.unsqueeze(2)?
                .expand((b, h_kv, n_rep, t, dh))?
                .reshape((b, h_kv * n_rep, t, dh))?;
        Ok(expanded)
    }

    fn qkv(&self, xn: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, t, _) = xn.dims3()?;
        let qkv = self.qkv_proj.forward(xn)?;
        let d_attn = self.n_heads * self.head_dim;
        let d_kv = self.n_kv_heads * self.head_dim;
        let q = qkv
            .narrow(D::Minus1, 0, d_attn)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(D::Minus1, d_attn, d_kv)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(D::Minus1, d_attn + d_kv, d_kv)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = match &self.q_norm {
            Some(qn) => qn.forward(&q)?,
            None => q,
        };
        let k = match &self.k_norm {
            Some(kn) => kn.forward(&k)?,
            None => k,
        };
        Ok((q, k, v))
    }

    fn causal_mask(q_len: usize, total_len: usize, t0: usize, device: &Device) -> Result<Tensor> {
        let mut mask = vec![0.0f32; q_len * total_len];
        for qi in 0..q_len {
            let limit = t0 + qi;
            for kj in (limit + 1)..total_len {
                mask[qi * total_len + kj] = f32::NEG_INFINITY;
            }
        }
        Ok(Tensor::from_vec(mask, (1, 1, q_len, total_len), device)?)
    }

    /// Prefill / block forward with optional prior KV state.
    ///
    /// - `x`: `(1, L, d_model)`
    pub fn forward_prefill(
        &self,
        x: &Tensor,
        state: Option<&AttentionState>,
        return_delta: bool,
    ) -> Result<(Tensor, AttentionState)> {
        let (b, l, _) = x.dims3()?;
        let t0 = state.map_or(0, AttentionState::seq_len);
        let xn = self.norm.forward(x)?;
        let (q, k, v) = self.qkv(&xn)?;
        let (cos, sin) = rope_cos_sin(t0, l, self.head_dim, self.rope_base, x.device())?;
        let q = apply_rope_bhtd(&q, &cos, &sin)?;
        let k = apply_rope_bhtd(&k, &cos, &sin)?;

        let (k_cache, v_cache) =
            match state.and_then(|s| s.k_cache.as_ref().zip(s.v_cache.as_ref())) {
                Some((kp, vp)) => (
                    Tensor::cat(&[kp, &k], 2)?.contiguous()?,
                    Tensor::cat(&[vp, &v], 2)?.contiguous()?,
                ),
                None => (k.contiguous()?, v.contiguous()?),
            };

        let k_attn = self.repeat_kv(&k_cache)?.contiguous()?;
        let v_attn = self.repeat_kv(&v_cache)?.contiguous()?;
        let total_len = t0 + l;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        let scores = (q
            .contiguous()?
            .matmul(&k_attn.transpose(2, 3)?.contiguous()?)?
            * scale)?;
        let scores = if l > 1 {
            let mask = Self::causal_mask(l, total_len, t0, x.device())?;
            scores.broadcast_add(&mask)?
        } else {
            scores
        };
        let attn = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?;
        let out = attn
            .matmul(&v_attn)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.n_heads * self.head_dim))?;

        let out = match &self.g_proj {
            Some(gp) => {
                let gate = sigmoid(&gp.forward(&xn)?)?;
                (out * gate)?
            }
            None => out,
        };
        let delta = self.o_proj.forward(&out)?;
        let res = if return_delta { delta } else { (x + delta)? };
        Ok((
            res,
            AttentionState {
                k_cache: Some(k_cache),
                v_cache: Some(v_cache),
            },
        ))
    }

    /// Single-token step: `x` of shape `(1, d_model)`.
    pub fn step(
        &self,
        x: &Tensor,
        state: &AttentionState,
        return_delta: bool,
    ) -> Result<(Tensor, AttentionState)> {
        let (out, next_state) =
            self.forward_prefill(&x.unsqueeze(1)?, Some(state), return_delta)?;
        Ok((out.squeeze(1)?, next_state))
    }
}
