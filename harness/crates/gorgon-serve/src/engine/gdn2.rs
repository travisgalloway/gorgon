//! Optional Phase-Rotated Trapezoidal GDN-2 recurrent mixer (`recurrent_mixer = "gdn2"`).

use candle_core::{DType, Device, Tensor, D};

use crate::engine::config::ModelConfig;
use crate::engine::ops::{
    causal_depthwise_conv1d_prefill, causal_depthwise_conv1d_step, normalize_conv1d_weight,
    rope_cos_sin, rotate_half, safe_l2_norm, sigmoid, silu, RmsNorm,
};
use crate::engine::quant::{LinearLayer, WeightStore};
use crate::error::Result;

/// Recurrent state for one GDN-2 block.
#[derive(Debug, Clone)]
pub struct Gdn2State {
    pub conv_state: Tensor,
    pub s_state: Tensor,
    pub prev_v: Tensor,
    pub pos_offset: usize,
}

/// ReplaySSM buffer for one GDN-2 block during `verify_block`.
#[derive(Debug, Clone)]
pub struct Gdn2Replay {
    pub pre_state: Gdn2State,
    pub x_seq: Tensor,
}

/// Phase-Rotated Trapezoidal Gated DeltaNet-2 block matching `src/model/cuda_backend.py::GDN2Block`.
#[derive(Debug, Clone)]
pub struct Gdn2Block {
    pub norm: RmsNorm,
    pub qkv_proj: LinearLayer,
    pub g_proj: LinearLayer,
    pub alpha_proj: LinearLayer,
    pub b_proj: LinearLayer,
    pub w_proj: LinearLayer,
    pub gamma_proj: Option<LinearLayer>,
    pub conv_w: Tensor,
    pub conv_b: Tensor,
    pub out_norm: RmsNorm,
    pub out_proj: LinearLayer,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_gdn: usize,
    pub conv_width: usize,
    pub use_rope: bool,
    pub use_trapezoidal: bool,
}

impl Gdn2Block {
    pub fn load(store: &WeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm = RmsNorm::new(store.get_f32(&format!("{prefix}.norm.weight"))?);
        let qkv_proj = store.get_linear(&format!("{prefix}.qkv_proj"), false)?;
        let g_proj = store.get_linear(&format!("{prefix}.g_proj"), false)?;
        let alpha_proj = store.get_linear(&format!("{prefix}.alpha_proj"), true)?;
        let b_proj = store.get_linear(&format!("{prefix}.b_proj"), true)?;
        let w_proj = store.get_linear(&format!("{prefix}.w_proj"), true)?;
        let gamma_proj = if config.gdn_use_trapezoidal {
            Some(store.get_linear(&format!("{prefix}.gamma_proj"), true)?)
        } else {
            None
        };
        let conv_w = normalize_conv1d_weight(
            store.get_f32(&format!("{prefix}.conv.weight"))?,
            3 * config.gdn_d_inner(),
            config.gdn_conv_width,
        )?;
        let conv_b = store.get_f32(&format!("{prefix}.conv.bias"))?;
        let out_norm = RmsNorm::new(store.get_f32(&format!("{prefix}.out_norm.weight"))?);
        let out_proj = store.get_linear(&format!("{prefix}.out_proj"), false)?;

        Ok(Self {
            norm,
            qkv_proj,
            g_proj,
            alpha_proj,
            b_proj,
            w_proj,
            gamma_proj,
            conv_w,
            conv_b,
            out_norm,
            out_proj,
            n_heads: config.gdn_n_heads_resolved(),
            head_dim: config.gdn_head_dim,
            d_gdn: config.gdn_d_inner(),
            conv_width: config.gdn_conv_width,
            use_rope: config.gdn_use_rope_phase,
            use_trapezoidal: config.gdn_use_trapezoidal,
        })
    }

    pub fn init_state(&self, device: &Device) -> Result<Gdn2State> {
        let conv_state =
            Tensor::zeros((1, self.conv_width - 1, 3 * self.d_gdn), DType::F32, device)?;
        let s_state = Tensor::zeros(
            (1, self.n_heads, self.head_dim, self.head_dim),
            DType::F32,
            device,
        )?;
        let prev_v = Tensor::zeros((1, self.n_heads, self.head_dim), DType::F32, device)?;
        Ok(Gdn2State {
            conv_state,
            s_state,
            prev_v,
            pos_offset: 0,
        })
    }

    /// Single-token step: `x` `(B, d_model)`.
    pub fn step(
        &self,
        x: &Tensor,
        state: &Gdn2State,
        return_delta: bool,
    ) -> Result<(Tensor, Gdn2State)> {
        let b_sz = x.dim(0)?;
        let xn = self.norm.forward(x)?;
        let qkv_pre = self.qkv_proj.forward(&xn)?;
        let g_gate = self.g_proj.forward(&xn)?;
        let alpha = sigmoid(&self.alpha_proj.forward(&xn)?)?; // (B, H)
        let b = (sigmoid(&self.b_proj.forward(&xn)?)? * 2.0)?; // (B, H)
        let w = (sigmoid(&self.w_proj.forward(&xn)?)? * 2.0)?; // (B, H)
        let gamma = match &self.gamma_proj {
            Some(gp) => Some(sigmoid(&gp.forward(&xn)?)?),
            None => None,
        };

        let (conv_out, new_conv) =
            causal_depthwise_conv1d_step(&qkv_pre, &self.conv_w, &self.conv_b, &state.conv_state)?;
        let qkv = silu(&conv_out)?;
        let q =
            qkv.narrow(D::Minus1, 0, self.d_gdn)?
                .reshape((b_sz, self.n_heads, self.head_dim))?;
        let k = qkv.narrow(D::Minus1, self.d_gdn, self.d_gdn)?.reshape((
            b_sz,
            self.n_heads,
            self.head_dim,
        ))?;
        let v = qkv
            .narrow(D::Minus1, 2 * self.d_gdn, self.d_gdn)?
            .reshape((b_sz, self.n_heads, self.head_dim))?;

        let mut q = safe_l2_norm(&q, 1e-6)?;
        let mut k = safe_l2_norm(&k, 1e-6)?;

        if self.use_rope {
            let (cos, sin) = rope_cos_sin(state.pos_offset, 1, self.head_dim, 10000.0, x.device())?;
            let cos_b = cos.unsqueeze(1)?; // (1, 1, D)
            let sin_b = sin.unsqueeze(1)?;
            q = (q.broadcast_mul(&cos_b)? + rotate_half(&q)?.broadcast_mul(&sin_b)?)?;
            k = (k.broadcast_mul(&cos_b)? + rotate_half(&k)?.broadcast_mul(&sin_b)?)?;
        }

        let (v_bar, new_prev_v) = if let Some(ref gam) = gamma {
            let g_u = gam.unsqueeze(2)?; // (B, H, 1)
            let one_minus_g = (g_u.ones_like()? - &g_u)?;
            let vb = (v.broadcast_mul(&one_minus_g)? + state.prev_v.broadcast_mul(&g_u)?)?;
            (vb, v)
        } else {
            (v, state.prev_v.clone())
        };

        let s_hat = state
            .s_state
            .broadcast_mul(&alpha.reshape((b_sz, self.n_heads, 1, 1))?)?;
        let sk = s_hat.broadcast_mul(&k.unsqueeze(3)?)?.sum(2)?; // (B, H, D)
        let u = (v_bar.broadcast_mul(&w.unsqueeze(2)?)? - sk.broadcast_mul(&b.unsqueeze(2)?)?)?;
        let s_new = (s_hat + k.unsqueeze(3)?.broadcast_mul(&u.unsqueeze(2)?)?)?;
        let y_h = s_new.broadcast_mul(&q.unsqueeze(3)?)?.sum(2)?; // (B, H, D)

        let y = self.out_norm.forward(&y_h)?.reshape((b_sz, self.d_gdn))?;
        let y = (y * silu(&g_gate)?)?;
        let delta = self.out_proj.forward(&y)?;
        let out = if return_delta { delta } else { (x + delta)? };

        Ok((
            out,
            Gdn2State {
                conv_state: new_conv,
                s_state: s_new,
                prev_v: new_prev_v,
                pos_offset: state.pos_offset + 1,
            },
        ))
    }

    /// Prefill sequence `x` `(1, L, d_model)` with optional prior state and replay capture.
    pub fn forward_prefill(
        &self,
        x: &Tensor,
        state: Option<&Gdn2State>,
        return_delta: bool,
        capture_replay: bool,
    ) -> Result<(Tensor, Gdn2State, Option<Gdn2Replay>)> {
        let (_b, l, _) = x.dims3()?;
        let pre_state = match state {
            Some(s) => s.clone(),
            None => self.init_state(x.device())?,
        };

        // Run sequence conv once, then step through recurrent delta-rule updates in fp32.
        let xn = self.norm.forward(x)?;
        let qkv_pre = self.qkv_proj.forward(&xn)?;
        let g_gate = self.g_proj.forward(&xn)?;
        let alpha_seq = sigmoid(&self.alpha_proj.forward(&xn)?)?; // (1, L, H)
        let b_seq = (sigmoid(&self.b_proj.forward(&xn)?)? * 2.0)?;
        let w_seq = (sigmoid(&self.w_proj.forward(&xn)?)? * 2.0)?;
        let gamma_seq = match &self.gamma_proj {
            Some(gp) => Some(sigmoid(&gp.forward(&xn)?)?),
            None => None,
        };

        let (qkv_conv, new_conv) = causal_depthwise_conv1d_prefill(
            &qkv_pre,
            &self.conv_w,
            &self.conv_b,
            Some(&pre_state.conv_state),
        )?;
        let qkv = silu(&qkv_conv)?;
        let q_all =
            qkv.narrow(D::Minus1, 0, self.d_gdn)?
                .reshape((1, l, self.n_heads, self.head_dim))?;
        let k_all = qkv.narrow(D::Minus1, self.d_gdn, self.d_gdn)?.reshape((
            1,
            l,
            self.n_heads,
            self.head_dim,
        ))?;
        let v_all = qkv
            .narrow(D::Minus1, 2 * self.d_gdn, self.d_gdn)?
            .reshape((1, l, self.n_heads, self.head_dim))?;

        let mut q_all = safe_l2_norm(&q_all, 1e-6)?;
        let mut k_all = safe_l2_norm(&k_all, 1e-6)?;

        if self.use_rope {
            let (cos, sin) =
                rope_cos_sin(pre_state.pos_offset, l, self.head_dim, 10000.0, x.device())?;
            let cos_b = cos.unsqueeze(0)?.unsqueeze(2)?; // (1, L, 1, D)
            let sin_b = sin.unsqueeze(0)?.unsqueeze(2)?;
            q_all = (q_all.broadcast_mul(&cos_b)? + rotate_half(&q_all)?.broadcast_mul(&sin_b)?)?;
            k_all = (k_all.broadcast_mul(&cos_b)? + rotate_half(&k_all)?.broadcast_mul(&sin_b)?)?;
        }

        let mut s_cur = pre_state.s_state.clone();
        let mut prev_v = pre_state.prev_v.clone();
        let mut ys = Vec::with_capacity(l);
        for t in 0..l {
            let q = q_all.narrow(1, t, 1)?.squeeze(1)?;
            let k = k_all.narrow(1, t, 1)?.squeeze(1)?;
            let v = v_all.narrow(1, t, 1)?.squeeze(1)?;
            let alpha = alpha_seq.narrow(1, t, 1)?.squeeze(1)?;
            let b = b_seq.narrow(1, t, 1)?.squeeze(1)?;
            let w = w_seq.narrow(1, t, 1)?.squeeze(1)?;

            let v_bar = if let Some(ref gseq) = gamma_seq {
                let gam = gseq.narrow(1, t, 1)?.squeeze(1)?.unsqueeze(2)?;
                let one_minus_g = (gam.ones_like()? - &gam)?;
                let vb = (v.broadcast_mul(&one_minus_g)? + prev_v.broadcast_mul(&gam)?)?;
                prev_v = v;
                vb
            } else {
                v
            };

            let s_hat = s_cur.broadcast_mul(&alpha.reshape((1, self.n_heads, 1, 1))?)?;
            let sk = s_hat.broadcast_mul(&k.unsqueeze(3)?)?.sum(2)?;
            let u =
                (v_bar.broadcast_mul(&w.unsqueeze(2)?)? - sk.broadcast_mul(&b.unsqueeze(2)?)?)?;
            s_cur = (s_hat + k.unsqueeze(3)?.broadcast_mul(&u.unsqueeze(2)?)?)?;
            let y_h = s_cur.broadcast_mul(&q.unsqueeze(3)?)?.sum(2)?;
            ys.push(y_h.unsqueeze(1)?);
        }

        let refs: Vec<&Tensor> = ys.iter().collect();
        let y_cat = Tensor::cat(&refs, 1)?; // (1, L, H, D)
        let y = self.out_norm.forward(&y_cat)?.reshape((1, l, self.d_gdn))?;
        let y = (y * silu(&g_gate)?)?;
        let delta = self.out_proj.forward(&y)?;
        let out = if return_delta { delta } else { (x + delta)? };

        let replay = if capture_replay {
            Some(Gdn2Replay {
                pre_state: pre_state.clone(),
                x_seq: x.clone(),
            })
        } else {
            None
        };

        Ok((
            out,
            Gdn2State {
                conv_state: new_conv,
                s_state: s_cur,
                prev_v,
                pos_offset: pre_state.pos_offset + l,
            },
            replay,
        ))
    }

    pub fn rollback_state(&self, replay: &Gdn2Replay, accepted: usize) -> Result<Gdn2State> {
        let mut st = replay.pre_state.clone();
        for t in 0..accepted {
            let x_t = replay.x_seq.narrow(1, t, 1)?.squeeze(1)?;
            let (_, next_st) = self.step(&x_t, &st, true)?;
            st = next_st;
        }
        Ok(st)
    }
}
