//! Shared fp32 neural primitives matching `src/model/cuda_backend.py`.

use candle_core::{DType, Device, Tensor, D};

use crate::error::Result;

/// RMSNorm matching `src/model/cuda_backend.py::RMSNorm` (`eps = 1e-5`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub weight: Tensor,
    pub eps: f64,
}

impl RmsNorm {
    pub fn new(weight: Tensor) -> Self {
        Self { weight, eps: 1e-5 }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let sq = xf.sqr()?;
        let mean = sq.mean_keepdim(D::Minus1)?;
        let denom = (mean + self.eps)?.sqrt()?;
        let normed = xf.broadcast_div(&denom)?;
        Ok(normed.broadcast_mul(&self.weight)?)
    }
}

/// SiLU activation: `x * sigmoid(x)`.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::silu(x)?)
}

/// Sigmoid activation: `1 / (1 + exp(-x))`.
pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::sigmoid(x)?)
}

/// Numerically stable softplus: `log(1 + exp(x)) = max(x, 0) + log(1 + exp(-|x|))`.
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let zeros = xf.zeros_like()?;
    let max_part = xf.maximum(&zeros)?;
    let abs_neg = xf.abs()?.neg()?;
    let log_part = (abs_neg.exp()? + 1.0)?.log()?;
    Ok((max_part + log_part)?)
}

/// Overflow-safe L2 normalization along the last dimension matching `_safe_l2_norm`.
pub fn safe_l2_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let sq_sum = xf.sqr()?.sum_keepdim(D::Minus1)?;
    let denom = (sq_sum + eps)?.sqrt()?;
    Ok(xf.broadcast_div(&denom)?)
}

/// Compute RoPE `(cos, sin)` tensors of shape `(len, head_dim)` for positions `start..start+len`.
pub fn rope_cos_sin(
    start: usize,
    len: usize,
    head_dim: usize,
    base: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = -base.ln() * (i as f64) / (half as f64);
        inv_freq.push(exp.exp());
    }
    let mut cos_v = Vec::with_capacity(len * head_dim);
    let mut sin_v = Vec::with_capacity(len * head_dim);
    for t in start..(start + len) {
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
    let cos = Tensor::from_vec(cos_v, (len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_v, (len, head_dim), device)?;
    Ok((cos, sin))
}

/// Rotate-half along the last dimension: `cat([-x[..., half:], x[..., :half]], dim=-1)`.
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last = x.dim(D::Minus1)?;
    let half = last / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Ok(Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?)
}

/// Apply RoPE to `x` of shape `(B, H, T, Dh)` with `cos`, `sin` of shape `(T, Dh)`.
pub fn apply_rope_bhtd(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let cos_b = cos.unsqueeze(0)?.unsqueeze(0)?;
    let sin_b = sin.unsqueeze(0)?.unsqueeze(0)?;
    let rot = rotate_half(x)?;
    Ok((x.broadcast_mul(&cos_b)? + rot.broadcast_mul(&sin_b)?)?)
}

/// Normalize a portable Conv1d weight to `(C, 1, K)`.
///
/// Portable checkpoints saved by `src/model/cuda_backend.py::_portable_state_dict` use
/// MLX's `(C, K, 1)` layout, whereas PyTorch `nn.Conv1d` uses `(C, 1, K)`.
pub fn normalize_conv1d_weight(w: Tensor, channels: usize, k: usize) -> Result<Tensor> {
    let dims = w.dims3()?;
    if dims == (channels, 1, k) {
        Ok(w)
    } else if dims == (channels, k, 1) {
        Ok(w.transpose(1, 2)?.contiguous()?)
    } else {
        Err(crate::error::ServeError::InvalidWeight {
            name: "conv.weight".to_string(),
            detail: format!("expected ({channels}, 1, {k}) or ({channels}, {k}, 1), got {dims:?}"),
        })
    }
}

/// Causal depthwise 1D convolution for prefill/sequence input.
///
/// - `x`: `(1, L, C)`
/// - `weight`: `(C, 1, K)` (PyTorch `nn.Conv1d` layout)
/// - `bias`: `(C,)`
/// - `conv_state`: optional prior window `(1, K-1, C)`
///
/// Returns `(output: (1, L, C), new_conv_state: (1, K-1, C))`.
pub fn causal_depthwise_conv1d_prefill(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    conv_state: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (b, l, c) = x.dims3()?;
    let (_wc, _g, k) = weight.dims3()?;
    let device = x.device();

    if k == 1 {
        let w0 = weight.narrow(2, 0, 1)?.reshape((1, 1, c))?;
        let out = x
            .broadcast_mul(&w0)?
            .broadcast_add(&bias.reshape((1, 1, c))?)?;
        let empty = Tensor::zeros((b, 0, c), DType::F32, device)?;
        return Ok((out, empty));
    }

    let pad_len = k - 1;
    let prefix = match conv_state {
        Some(st) => st.clone(),
        None => Tensor::zeros((b, pad_len, c), DType::F32, device)?,
    };
    let x_ext = Tensor::cat(&[&prefix, x], 1)?; // (1, L + K - 1, C)

    let mut acc: Option<Tensor> = None;
    for tap in 0..k {
        let slice = x_ext.narrow(1, tap, l)?; // (1, L, C)
        let wk = weight.narrow(2, tap, 1)?.reshape((1, 1, c))?;
        let term = slice.broadcast_mul(&wk)?;
        acc = Some(match acc {
            Some(a) => (a + term)?,
            None => term,
        });
    }
    let out = acc
        .expect("k >= 1")
        .broadcast_add(&bias.reshape((1, 1, c))?)?;
    let new_state = x_ext.narrow(1, l, pad_len)?; // (1, K - 1, C)
    Ok((out, new_state))
}

/// Causal depthwise 1D convolution for a single step.
///
/// - `x`: `(1, C)`
/// - `weight`: `(C, 1, K)`
/// - `bias`: `(C,)`
/// - `conv_state`: `(1, K-1, C)`
///
/// Returns `(output: (1, C), new_conv_state: (1, K-1, C))`.
pub fn causal_depthwise_conv1d_step(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    conv_state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (b, c) = x.dims2()?;
    let (_wc, _g, k) = weight.dims3()?;
    let x_u = x.unsqueeze(1)?; // (1, 1, C)
    if k == 1 {
        let w0 = weight.narrow(2, 0, 1)?.reshape((1, c))?;
        let out = x
            .broadcast_mul(&w0)?
            .broadcast_add(&bias.reshape((1, c))?)?;
        let empty = Tensor::zeros((b, 0, c), DType::F32, x.device())?;
        return Ok((out, empty));
    }
    let window = Tensor::cat(&[conv_state, &x_u], 1)?; // (1, K, C)
    let w_kc = weight.reshape((c, k))?.t()?.unsqueeze(0)?; // (1, K, C)
    let out = window
        .broadcast_mul(&w_kc)?
        .sum(1)?
        .broadcast_add(&bias.reshape((1, c))?)?;
    let new_state = window.narrow(1, 1, k - 1)?;
    Ok((out, new_state))
}
