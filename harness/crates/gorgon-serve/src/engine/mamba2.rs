//! Mamba-2 / SSD selective state space mixer with chunked-matmul parallel scan,
//! 1-step recurrence, and ReplaySSM input-buffer rollback for `verify_block`.

use candle_core::{DType, Device, Tensor, D};

use crate::engine::config::ModelConfig;
use crate::engine::ops::{
    causal_depthwise_conv1d_prefill, causal_depthwise_conv1d_step, normalize_conv1d_weight, silu,
    softplus, RmsNorm,
};
use crate::engine::quant::{LinearLayer, WeightStore};
use crate::error::Result;

/// Recurrent state for one Mamba-2 block.
#[derive(Debug, Clone)]
pub struct MambaState {
    /// `(1, d_conv - 1, d_inner)` pre-conv window.
    pub conv_state: Tensor,
    /// `(1, n_heads, head_dim, d_state)` fp32 SSM state.
    pub ssm_state: Tensor,
}

/// Lightweight ReplaySSM buffer captured during `verify_block` (`M = K + 1` tokens).
///
/// Stores only the single pre-round `MambaState` plus the `M` projected `(x_main, xc)`
/// vectors — never `K` full SSM states — enabling exact rollback to any `accepted <= M`.
#[derive(Debug, Clone)]
pub struct MambaReplay {
    pub pre_state: MambaState,
    /// `(1, M, d_inner)` pre-conv main branch inputs.
    pub x_main_seq: Tensor,
    /// `(1, M, d_inner)` post-conv, post-SiLU SSM inputs.
    pub xc_seq: Tensor,
}

/// Pre-norm Mamba-2 / SSD block matching `src/model/cuda_backend.py::MambaBlock`.
#[derive(Debug, Clone)]
pub struct MambaBlock {
    pub norm: RmsNorm,
    pub in_proj: LinearLayer,
    pub conv_w: Tensor,
    pub conv_b: Tensor,
    pub x_proj: LinearLayer,
    pub dt_proj: LinearLayer,
    pub a_log: Tensor,
    pub d_skip: Tensor,
    pub out_proj: LinearLayer,
    pub d_inner: usize,
    pub d_conv: usize,
    pub d_state: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub dt_rank: usize,
    pub chunk_size: usize,
    pub long_ctx_factor: f64,
}

impl MambaBlock {
    pub fn load(store: &WeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm = RmsNorm::new(store.get_f32(&format!("{prefix}.norm.weight"))?);
        let in_proj = store.get_linear(&format!("{prefix}.in_proj"), false)?;
        let conv_w = normalize_conv1d_weight(
            store.get_f32(&format!("{prefix}.conv.weight"))?,
            config.d_inner(),
            config.d_conv,
        )?;
        let conv_b = store.get_f32(&format!("{prefix}.conv.bias"))?;
        let x_proj = store.get_linear(&format!("{prefix}.ssm.x_proj"), false)?;
        let dt_proj = store.get_linear(&format!("{prefix}.ssm.dt_proj"), true)?;
        let a_log = store.get_f32(&format!("{prefix}.ssm.A_log"))?;
        let d_skip = store.get_f32(&format!("{prefix}.ssm.D"))?;
        let out_proj = store.get_linear(&format!("{prefix}.out_proj"), false)?;

        Ok(Self {
            norm,
            in_proj,
            conv_w,
            conv_b,
            x_proj,
            dt_proj,
            a_log,
            d_skip,
            out_proj,
            d_inner: config.d_inner(),
            d_conv: config.d_conv,
            d_state: config.d_state,
            n_heads: config.n_heads(),
            head_dim: config.head_dim,
            dt_rank: config.dt_rank_resolved(),
            chunk_size: config.chunk_size_resolved(),
            long_ctx_factor: config.long_ctx_factor,
        })
    }

    pub fn init_state(&self, device: &Device) -> Result<MambaState> {
        let conv_state = Tensor::zeros((1, self.d_conv - 1, self.d_inner), DType::F32, device)?;
        let ssm_state = Tensor::zeros(
            (1, self.n_heads, self.head_dim, self.d_state),
            DType::F32,
            device,
        )?;
        Ok(MambaState {
            conv_state,
            ssm_state,
        })
    }

    /// Project `xc` `(..., d_inner)` into `(delta, a, B, C)` in fp32.
    fn ssm_project(&self, xc: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let proj = self.x_proj.forward(xc)?;
        let dt_pre = proj.narrow(D::Minus1, 0, self.dt_rank)?;
        let b_m = proj.narrow(D::Minus1, self.dt_rank, self.d_state)?;
        let c_m = proj.narrow(D::Minus1, self.dt_rank + self.d_state, self.d_state)?;
        let mut delta = softplus(&self.dt_proj.forward(&dt_pre)?)?;
        if (self.long_ctx_factor - 1.0).abs() > f64::EPSILON {
            delta = (delta / self.long_ctx_factor)?;
        }
        let a = self.a_log.exp()?.neg()?; // (H,)
        Ok((delta, a, b_m, c_m))
    }

    /// One-step SSM recurrence: `xc` `(B, d_inner)`, `ssm_state` `(B, H, P, N)`.
    fn ssm_recurrence(&self, xc: &Tensor, ssm_state: &Tensor) -> Result<(Tensor, Tensor)> {
        let b = xc.dim(0)?;
        let (delta, a, b_m, c_m) = self.ssm_project(xc)?;
        let xh = xc.reshape((b, self.n_heads, self.head_dim))?; // (B, H, P)
        let da = delta.broadcast_mul(&a.unsqueeze(0)?)?.exp()?; // (B, H)
        let dx = xh.broadcast_mul(&delta.unsqueeze(2)?)?; // (B, H, P)
        let dbx = dx
            .unsqueeze(3)?
            .broadcast_mul(&b_m.reshape((b, 1, 1, self.d_state))?)?; // (B, H, P, N)
        let h_new = (ssm_state.broadcast_mul(&da.reshape((b, self.n_heads, 1, 1))?)? + dbx)?;
        let y_ssm = h_new
            .broadcast_mul(&c_m.reshape((b, 1, 1, self.d_state))?)?
            .sum(3)?; // (B, H, P)
        let skip = xh.broadcast_mul(&self.d_skip.reshape((1, self.n_heads, 1))?)?;
        let y = (y_ssm + skip)?.reshape((b, self.d_inner))?;
        Ok((y, h_new))
    }

    /// Lower-triangular segment-sum matrix `exp(segsum(gc))` for a single chunk `(H, Q)`.
    fn exp_segsum_chunk(gc_hq: &Tensor) -> Result<Tensor> {
        let (h, q) = gc_hq.dims2()?;
        let data = gc_hq.to_vec2::<f32>()?;
        let mut out = vec![0.0f32; h * q * q];
        for hi in 0..h {
            let mut cs = vec![0.0f32; q];
            let mut acc = 0.0f32;
            for t in 0..q {
                acc += data[hi][t];
                cs[t] = acc;
            }
            for i in 0..q {
                for j in 0..=i {
                    out[hi * q * q + i * q + j] = (cs[i] - cs[j]).exp();
                }
            }
        }
        Ok(Tensor::from_vec(out, (h, q, q), gc_hq.device())?)
    }

    /// Chunked-matmul SSD parallel scan matching `src/model/cuda_backend.py::SelectiveSSM.parallel`.
    ///
    /// - `xc`: `(1, L, d_inner)`
    /// - `initial_state`: optional `(1, H, P, N)`
    ///
    /// Returns `(y: (1, L, d_inner), final_state: (1, H, P, N))`.
    fn ssm_parallel(
        &self,
        xc: &Tensor,
        initial_state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (_b, l, _) = xc.dims3()?;
        let h = self.n_heads;
        let p = self.head_dim;
        let n = self.d_state;
        let device = xc.device();

        let (delta, a, b_m, c_m) = self.ssm_project(xc)?; // delta: (1, L, H), B/C: (1, L, N)
        let x_seq = xc.reshape((l, h, p))?; // (L, H, P)
        let delta_lh = delta.squeeze(0)?; // (L, H)
        let b_ln = b_m.squeeze(0)?; // (L, N)
        let c_ln = c_m.squeeze(0)?; // (L, N)

        let q_sz = self.chunk_size.min(l).max(1);
        let n_chunks = l.div_ceil(q_sz);
        let mut cur_state = match initial_state {
            Some(s) => s.squeeze(0)?, // (H, P, N)
            None => Tensor::zeros((h, p, n), DType::F32, device)?,
        };

        let mut chunk_outs = Vec::with_capacity(n_chunks);
        for c_idx in 0..n_chunks {
            let start = c_idx * q_sz;
            let len = (l - start).min(q_sz);
            let x_c = x_seq.narrow(0, start, len)?; // (len, H, P)
            let dt_c = delta_lh.narrow(0, start, len)?; // (len, H)
            let b_c = b_ln.narrow(0, start, len)?.contiguous()?; // (len, N)
            let c_c = c_ln.narrow(0, start, len)?.contiguous()?; // (len, N)

            let g_c = dt_c.broadcast_mul(&a.unsqueeze(0)?)?.t()?.contiguous()?; // (H, len)
            let x_in = x_c
                .broadcast_mul(&dt_c.unsqueeze(2)?)?
                .transpose(0, 1)?
                .contiguous()?; // (H, len, P)

            // 1) Intra-chunk diagonal block: (Lmask * (C @ B^T)) @ X_in
            let lmask = Self::exp_segsum_chunk(&g_c)?; // (H, len, len)
            let cb = c_c.matmul(&b_c.t()?.contiguous()?)?; // (len, len)
            let m_intra = lmask.broadcast_mul(&cb.unsqueeze(0)?)?; // (H, len, len)
            let y_diag = m_intra.matmul(&x_in)?; // (H, len, P)

            // Cumulative decay within chunk
            let g_vec = g_c.to_vec2::<f32>()?;
            let mut cum_vec = vec![0.0f32; h * len];
            let mut end_decay_vec = vec![0.0f32; h * len];
            let mut chunk_decay_vec = vec![0.0f32; h];
            for hi in 0..h {
                let mut acc = 0.0f32;
                for t in 0..len {
                    acc += g_vec[hi][t];
                    cum_vec[hi * len + t] = acc;
                }
                let tot = acc;
                chunk_decay_vec[hi] = tot.exp();
                for t in 0..len {
                    end_decay_vec[hi * len + t] = (tot - cum_vec[hi * len + t]).exp();
                }
            }
            let out_decay = Tensor::from_vec(
                cum_vec.iter().map(|v| v.exp()).collect(),
                (h, len, 1),
                device,
            )?;
            let end_decay = Tensor::from_vec(end_decay_vec, (h, len, 1), device)?;
            let chunk_decay = Tensor::from_vec(chunk_decay_vec, (h, 1, 1), device)?;

            // 2) Off-diagonal output from entering state: (C @ S_enter^T) * exp(Acum)
            // cur_state: (H, P, N) -> transpose -> (H, N, P); c_c: (len, N) -> (H, len, N)
            let c_hln = c_c.unsqueeze(0)?.broadcast_as((h, len, n))?.contiguous()?;
            let s_hnp = cur_state.transpose(1, 2)?.contiguous()?; // (H, N, P)
            let y_off = c_hln.matmul(&s_hnp)?.broadcast_mul(&out_decay)?; // (H, len, P)

            let y_chunk = (y_diag + y_off)?.transpose(0, 1)?.contiguous()?; // (len, H, P)
            chunk_outs.push(y_chunk);

            // 3) Advance chunk state: S_next = exp(tot) * S + (X_in * end_decay)^T @ B
            let x_decayed = x_in.broadcast_mul(&end_decay)?; // (H, len, P)
            let b_hln = b_c.unsqueeze(0)?.broadcast_as((h, len, n))?.contiguous()?;
            let s_local = x_decayed.transpose(1, 2)?.contiguous()?.matmul(&b_hln)?; // (H, P, N)
            cur_state = (cur_state.broadcast_mul(&chunk_decay)? + s_local)?;
        }

        let refs: Vec<&Tensor> = chunk_outs.iter().collect();
        let y_all = Tensor::cat(&refs, 0)?; // (L, H, P)
        let skip = x_seq.broadcast_mul(&self.d_skip.reshape((1, h, 1))?)?;
        let y = (y_all + skip)?.reshape((1, l, self.d_inner))?;
        Ok((y, cur_state.unsqueeze(0)?))
    }

    /// Sequence prefill with optional prior state and optional ReplaySSM capture.
    ///
    /// - `x`: `(1, L, d_model)`
    pub fn forward_prefill(
        &self,
        x: &Tensor,
        state: Option<&MambaState>,
        return_delta: bool,
        capture_replay: bool,
    ) -> Result<(Tensor, MambaState, Option<MambaReplay>)> {
        let xn = self.norm.forward(x)?;
        let xz = self.in_proj.forward(&xn)?;
        let x_main = xz.narrow(D::Minus1, 0, self.d_inner)?;
        let z = xz.narrow(D::Minus1, self.d_inner, self.d_inner)?;

        let pre_state = match state {
            Some(s) => s.clone(),
            None => self.init_state(x.device())?,
        };

        let (xc_raw, new_conv) = causal_depthwise_conv1d_prefill(
            &x_main,
            &self.conv_w,
            &self.conv_b,
            Some(&pre_state.conv_state),
        )?;
        let xc = silu(&xc_raw)?;
        let (y_ssm, new_ssm) = self.ssm_parallel(&xc, Some(&pre_state.ssm_state))?;
        let y = (y_ssm * silu(&z)?)?;
        let delta = self.out_proj.forward(&y)?;
        let out = if return_delta { delta } else { (x + delta)? };

        let replay = if capture_replay {
            Some(MambaReplay {
                pre_state,
                x_main_seq: x_main,
                xc_seq: xc,
            })
        } else {
            None
        };

        Ok((
            out,
            MambaState {
                conv_state: new_conv,
                ssm_state: new_ssm,
            },
            replay,
        ))
    }

    /// Single-token step: `x` `(1, d_model)`.
    pub fn step(
        &self,
        x: &Tensor,
        state: &MambaState,
        return_delta: bool,
    ) -> Result<(Tensor, MambaState)> {
        let xn = self.norm.forward(x)?;
        let xz = self.in_proj.forward(&xn)?;
        let x_main = xz.narrow(D::Minus1, 0, self.d_inner)?;
        let z = xz.narrow(D::Minus1, self.d_inner, self.d_inner)?;

        let (conv_out, new_conv) =
            causal_depthwise_conv1d_step(&x_main, &self.conv_w, &self.conv_b, &state.conv_state)?;
        let xc = silu(&conv_out)?;
        let (y_ssm, new_ssm) = self.ssm_recurrence(&xc, &state.ssm_state)?;
        let y = (y_ssm * silu(&z)?)?;
        let delta = self.out_proj.forward(&y)?;
        let out = if return_delta { delta } else { (x + delta)? };
        Ok((
            out,
            MambaState {
                conv_state: new_conv,
                ssm_state: new_ssm,
            },
        ))
    }

    /// ReplaySSM rollback: reconstruct the exact `(conv_state, ssm_state)` after strictly
    /// `accepted` tokens from the pre-round state using only the cached input buffer.
    pub fn rollback_state(&self, replay: &MambaReplay, accepted: usize) -> Result<MambaState> {
        if accepted == 0 {
            return Ok(replay.pre_state.clone());
        }
        let pad_len = self.d_conv - 1;
        let new_conv = if pad_len == 0 {
            replay.pre_state.conv_state.clone()
        } else {
            let kept = replay.x_main_seq.narrow(1, 0, accepted)?;
            let ext = Tensor::cat(&[&replay.pre_state.conv_state, &kept], 1)?;
            let total = ext.dim(1)?;
            ext.narrow(1, total - pad_len, pad_len)?.contiguous()?
        };

        let mut ssm = replay.pre_state.ssm_state.clone();
        for t in 0..accepted {
            let xc_t = replay.xc_seq.narrow(1, t, 1)?.squeeze(1)?; // (1, d_inner)
            let (_, next_ssm) = self.ssm_recurrence(&xc_t, &ssm)?;
            ssm = next_ssm;
        }
        Ok(MambaState {
            conv_state: new_conv,
            ssm_state: ssm,
        })
    }
}
