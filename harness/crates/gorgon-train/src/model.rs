//! Burn `Module` implementation of Gorgon's Mamba-2 / SSD language model.
//!
//! Matches `src/model/cuda_backend.py` and `harness/crates/gorgon-serve/src/engine/mamba2.rs`
//! tensor layouts and portable `safetensors` key names 1:1.

use std::collections::BTreeMap;

use burn::module::{Module, Param, ParamId};
use burn::prelude::*;
use burn::tensor::activation::silu;
use burn::tensor::{Int, TensorData};
use gorgon_config::ModelConfig;
use safetensors::{Dtype as StDtype, SafeTensors, View};

use crate::critics::CriticHeadSet;
use crate::kernels::{
    causal_conv1d_silu, rms_norm_2d, ssd_lmask, ssd_prefix_sum, ssd_state_pass, GorgonKernelBackend,
};
use crate::mtp::MtpHead;
use crate::{Result, TrainError};

const RMS_NORM_EPS: f64 = 1e-5;

/// Deterministic 64-bit FNV-1a `ParamId` derived from canonical parameter name.
///
/// Guarantees optimizer state (`optimizer.mpk`) maps back to exact parameters
/// across process restarts and fresh model instantiations.
fn param_id_for(name: &str) -> ParamId {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    ParamId::from(h)
}

/// Create a trainable `Param` with a deterministic `ParamId` and `require_grad()` enabled.
fn make_param<B: Backend, const D: usize>(
    id: ParamId,
    tensor: Tensor<B, D>,
) -> Param<Tensor<B, D>> {
    Param::initialized(id, tensor.require_grad())
}

pub(crate) fn make_named_param<B: Backend, const D: usize>(
    name: &str,
    tensor: Tensor<B, D>,
) -> Param<Tensor<B, D>> {
    make_param(param_id_for(name), tensor)
}

pub(crate) fn init_embedding_param<B: Backend>(
    name: &str,
    vocab_size: usize,
    d_model: usize,
    seed: u64,
    device: &B::Device,
) -> Param<Tensor<B, 2>> {
    let mut rng = SplitMix64::new(seed);
    let emb_data = rng.normal_vec(vocab_size * d_model, 0.02);
    make_param(
        param_id_for(name),
        Tensor::from_data(TensorData::new(emb_data, [vocab_size, d_model]), device),
    )
}

/// Deterministic SplitMix64 PRNG for reproducible weight initialization.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    fn next_f64(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Box-Muller standard normal sample.
    fn next_normal(&mut self, std: f64) -> f32 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        (z * std) as f32
    }

    fn normal_vec(&mut self, len: usize, std: f64) -> Vec<f32> {
        (0..len).map(|_| self.next_normal(std)).collect()
    }
}

/// Numerically stable softplus: `max(x, 0) + log(1 + exp(-|x|))`.
pub fn softplus<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let max_part = x.clone().clamp_min(0.0);
    let abs_neg = x.abs().neg();
    let log_part = (abs_neg.exp() + 1.0).log();
    max_part + log_part
}

/// Pre-norm RMSNorm (`eps = 1e-5`).
#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    pub weight: Param<Tensor<B, 1>>,
}

impl<B: Backend> RmsNorm<B> {
    pub fn new(name: &str, dim: usize, device: &B::Device) -> Self {
        Self {
            weight: make_param(param_id_for(name), Tensor::ones([dim], device)),
        }
    }

    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let mean_sq = x.clone().powf_scalar(2.0).mean_dim(D - 1);
        let denom = (mean_sq + RMS_NORM_EPS).sqrt();
        let normed = x / denom;
        let mut shape = [1usize; D];
        shape[D - 1] = self.weight.val().dims()[0];
        normed * self.weight.val().reshape(shape)
    }

    /// Fused `f32`-accumulated RMSNorm using [`rms_norm_2d`] (safe under `bf16`/`f16`
    /// without triggering Burn's mixed-dtype `FusedReduceLaunch` bug).
    pub fn forward_fused<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D>
    where
        B: GorgonKernelBackend,
    {
        let dims = x.dims();
        let d = dims[D - 1];
        let rows: usize = dims[..D - 1].iter().product();
        rms_norm_2d(x.reshape([rows, d]), self.weight.val(), RMS_NORM_EPS as f32).reshape(dims)
    }
}

/// Linear projection stored in PyTorch/safetensors `[out_features, in_features]` layout.
#[derive(Module, Debug)]
pub struct LinearParam<B: Backend> {
    pub weight: Param<Tensor<B, 2>>,
    pub bias: Option<Param<Tensor<B, 1>>>,
}

impl<B: Backend> LinearParam<B> {
    pub(crate) fn init_seeded(
        prefix: &str,
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        std: f64,
        seed: u64,
        device: &B::Device,
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self::init(
            prefix,
            in_features,
            out_features,
            with_bias,
            std,
            &mut rng,
            device,
        )
    }

    fn init(
        prefix: &str,
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        std: f64,
        rng: &mut SplitMix64,
        device: &B::Device,
    ) -> Self {
        let data = rng.normal_vec(out_features * in_features, std);
        let w = Tensor::from_data(TensorData::new(data, [out_features, in_features]), device);
        let bias = if with_bias {
            Some(make_param(
                param_id_for(&format!("{prefix}.bias")),
                Tensor::zeros([out_features], device),
            ))
        } else {
            None
        };
        Self {
            weight: make_param(param_id_for(&format!("{prefix}.weight")), w),
            bias,
        }
    }

    pub fn forward_3d(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, l, in_f] = x.dims();
        let [out_f, _] = self.weight.val().dims();
        let y = x
            .reshape([b * l, in_f])
            .matmul(self.weight.val().transpose())
            .reshape([b, l, out_f]);
        match &self.bias {
            Some(bias) => y + bias.val().reshape([1, 1, out_f]),
            None => y,
        }
    }

    pub fn forward_2d(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let [out_f, _] = self.weight.val().dims();
        let y = x.matmul(self.weight.val().transpose());
        match &self.bias {
            Some(bias) => y + bias.val().reshape([1, out_f]),
            None => y,
        }
    }
}

/// Recurrent state for one Mamba-2 block (used for `forward == step` parity).
#[derive(Debug, Clone)]
pub struct MambaStepState<B: Backend> {
    /// `(B, d_conv - 1, d_inner)` pre-conv rolling window.
    pub conv_state: Tensor<B, 3>,
    /// `(B, n_heads, head_dim, d_state)` SSM state.
    pub ssm_state: Tensor<B, 4>,
}

/// Pre-norm Mamba-2 / SSD block matching `src/model/cuda_backend.py::MambaBlock`.
#[derive(Module, Debug)]
pub struct Mamba2Block<B: Backend> {
    pub norm: RmsNorm<B>,
    pub in_proj: LinearParam<B>,
    /// `(d_inner, 1, d_conv)` depthwise causal conv weights.
    pub conv_weight: Param<Tensor<B, 3>>,
    pub conv_bias: Param<Tensor<B, 1>>,
    pub x_proj: LinearParam<B>,
    pub dt_proj: LinearParam<B>,
    pub a_log: Param<Tensor<B, 1>>,
    pub d_skip: Param<Tensor<B, 1>>,
    pub out_proj: LinearParam<B>,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    head_dim: usize,
    dt_rank: usize,
    chunk_size: usize,
    long_ctx_factor: f64,
}

impl<B: Backend> Mamba2Block<B> {
    pub(crate) fn init_seeded(
        prefix: &str,
        cfg: &ModelConfig,
        seed: u64,
        device: &B::Device,
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self::init(prefix, cfg, &mut rng, device)
    }

    fn init(prefix: &str, cfg: &ModelConfig, rng: &mut SplitMix64, device: &B::Device) -> Self {
        let d_model = cfg.d_model;
        let d_inner = cfg.d_inner();
        let d_conv = cfg.d_conv;
        let d_state = cfg.d_state;
        let n_heads = cfg.n_heads();
        let head_dim = cfg.head_dim;
        let dt_rank = cfg.dt_rank_resolved();

        let std_in = (1.0 / d_model as f64).sqrt() * 0.5;
        let std_inner = (1.0 / d_inner as f64).sqrt() * 0.5;
        let std_dt = (1.0 / dt_rank as f64).sqrt();

        let norm = RmsNorm::new(&format!("{prefix}.norm.weight"), d_model, device);
        let in_proj = LinearParam::init(
            &format!("{prefix}.in_proj"),
            d_model,
            2 * d_inner,
            false,
            std_in,
            rng,
            device,
        );

        let conv_w_data = rng.normal_vec(d_inner * d_conv, (1.0 / d_conv as f64).sqrt() * 0.5);
        let conv_weight = make_param(
            param_id_for(&format!("{prefix}.conv.weight")),
            Tensor::from_data(TensorData::new(conv_w_data, [d_inner, 1, d_conv]), device),
        );
        let conv_bias = make_param(
            param_id_for(&format!("{prefix}.conv.bias")),
            Tensor::zeros([d_inner], device),
        );

        let x_proj = LinearParam::init(
            &format!("{prefix}.ssm.x_proj"),
            d_inner,
            dt_rank + 2 * d_state,
            false,
            std_inner,
            rng,
            device,
        );
        let mut dt_proj = LinearParam::init(
            &format!("{prefix}.ssm.dt_proj"),
            dt_rank,
            n_heads,
            true,
            std_dt,
            rng,
            device,
        );

        // Load-bearing inverse-softplus log-uniform per-head dt_bias initialization.
        let log_min = cfg.dt_min.ln();
        let log_max = cfg.dt_max.ln();
        let mut dt_bias_vals = Vec::with_capacity(n_heads);
        for _ in 0..n_heads {
            let u = rng.next_f64();
            let dt = (log_min + u * (log_max - log_min))
                .exp()
                .max(cfg.dt_init_floor);
            // inverse softplus: dt + log(-expm1(-dt))
            let inv_sp = dt + (-(-dt).exp_m1()).ln();
            dt_bias_vals.push(inv_sp as f32);
        }
        dt_proj.bias = Some(make_param(
            param_id_for(&format!("{prefix}.ssm.dt_proj.bias")),
            Tensor::from_data(TensorData::new(dt_bias_vals, [n_heads]), device),
        ));

        // Scalar A per head: A_log = ln(1..=n_heads)
        let a_log_vals: Vec<f32> = (1..=n_heads).map(|h| (h as f32).ln()).collect();
        let a_log = make_param(
            param_id_for(&format!("{prefix}.ssm.A_log")),
            Tensor::from_data(TensorData::new(a_log_vals, [n_heads]), device),
        );
        let d_skip = make_param(
            param_id_for(&format!("{prefix}.ssm.D")),
            Tensor::ones([n_heads], device),
        );

        let out_std = (1.0 / (2.0 * cfg.n_layers as f64 * d_inner as f64)).sqrt();
        let out_proj = LinearParam::init(
            &format!("{prefix}.out_proj"),
            d_inner,
            d_model,
            false,
            out_std,
            rng,
            device,
        );

        Self {
            norm,
            in_proj,
            conv_weight,
            conv_bias,
            x_proj,
            dt_proj,
            a_log,
            d_skip,
            out_proj,
            d_inner,
            d_conv,
            d_state,
            n_heads,
            head_dim,
            dt_rank,
            chunk_size: cfg.chunk_size_resolved(),
            long_ctx_factor: cfg.long_ctx_factor,
        }
    }

    pub fn init_state(&self, batch_size: usize, device: &B::Device) -> MambaStepState<B> {
        MambaStepState {
            conv_state: Tensor::zeros([batch_size, self.d_conv - 1, self.d_inner], device),
            ssm_state: Tensor::zeros(
                [batch_size, self.n_heads, self.head_dim, self.d_state],
                device,
            ),
        }
    }

    /// Differentiable causal depthwise conv1d over `(B, L, C)` with optional `seg_ids` masking.
    fn causal_conv1d(&self, x: Tensor<B, 3>, seg_ids: Option<&[Vec<i32>]>) -> Tensor<B, 3> {
        let [b, l, c] = x.dims();
        let k = self.d_conv;
        let device = x.device();
        let w = self.conv_weight.val(); // (C, 1, K)
        let bias = self.conv_bias.val().reshape([1, 1, c]);

        if k == 1 {
            let w0 = w.slice([0..c, 0..1, 0..1]).reshape([1, 1, c]);
            return x * w0 + bias;
        }

        let pad = Tensor::zeros([b, k - 1, c], &device);
        let x_ext = Tensor::cat(vec![pad, x], 1); // (B, L + K - 1, C)

        let mut acc: Option<Tensor<B, 3>> = None;
        for tap in 0..k {
            let mut slice = x_ext.clone().slice([0..b, tap..(tap + l), 0..c]);
            let lag = (k - 1) - tap;
            if lag > 0 {
                if let Some(sids) = seg_ids {
                    let mut mask_vals = vec![0.0f32; b * l];
                    for (bi, row) in sids.iter().enumerate().take(b) {
                        for t in lag..l {
                            if row[t] == row[t - lag] {
                                mask_vals[bi * l + t] = 1.0;
                            }
                        }
                    }
                    let mask = Tensor::from_data(TensorData::new(mask_vals, [b, l, 1]), &device);
                    slice = slice * mask;
                }
            }
            let wk = w
                .clone()
                .slice([0..c, 0..1, tap..(tap + 1)])
                .reshape([1, 1, c]);
            let term = slice * wk;
            acc = Some(match acc {
                Some(a) => a + term,
                None => term,
            });
        }
        acc.expect("d_conv >= 1") + bias
    }

    /// Differentiable chunked-matmul SSD scan over `xc: (B, L, d_inner)`.
    fn ssm_parallel(&self, xc: Tensor<B, 3>, seg_ids: Option<&[Vec<i32>]>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l, _] = xc.dims();
        let h = self.n_heads;
        let p = self.head_dim;
        let n = self.d_state;
        let device = xc.device();

        let proj = self.x_proj.forward_3d(xc.clone());
        let dt_pre = proj.clone().slice([0..b, 0..l, 0..self.dt_rank]);
        let b_m = proj
            .clone()
            .slice([0..b, 0..l, self.dt_rank..(self.dt_rank + n)]);
        let c_m = proj.slice([0..b, 0..l, (self.dt_rank + n)..(self.dt_rank + 2 * n)]);

        // Precision-critical prefix-sum, lmask exp(), and state-pass accumulate in f32
        // inside our fused CubeCL kernels while keeping graph tensors in compute_dtype.
        let mut delta = softplus(self.dt_proj.forward_3d(dt_pre)); // (B, L, H)
        if (self.long_ctx_factor - 1.0).abs() > f64::EPSILON {
            delta = delta / self.long_ctx_factor;
        }
        let a = self.a_log.val().exp().neg(); // (H,)

        let x_seq = xc.reshape([b, l, h, p]); // (B, L, H, P)
        let q_sz = self.chunk_size.min(l).max(1);
        let n_chunks = l.div_ceil(q_sz);

        // Fused #[cube] fast path: no document-boundary masks and exact chunk multiple.
        // Zero Rust chunk loop: 1 fused ssd_state_pass kernel + 4 batched Tensor Core GEMMs.
        if seg_ids.is_none() && l.is_multiple_of(q_sz) {
            let bc = b * n_chunks;
            let x_c = x_seq.clone().reshape([bc, q_sz, h, p]); // (BC, Q, H, P)
            let dt_c = delta.reshape([bc, q_sz, h]); // (BC, Q, H)
            let b_c = b_m.reshape([bc, q_sz, n]); // (BC, Q, N)
            let c_c = c_m.reshape([bc, q_sz, n]); // (BC, Q, N)

            let g_c = (dt_c.clone() * a.reshape([1, 1, h])).swap_dims(1, 2); // (BC, H, Q)
            let x_in = (x_c * dt_c.unsqueeze_dim(3)).swap_dims(1, 2); // (BC, H, Q, P)

            let cs = ssd_prefix_sum(g_c); // (BC, H, Q)
            let lmask = ssd_lmask(cs.clone()); // (BC, H, Q, Q)
            let cb = c_c.clone().matmul(b_c.clone().transpose()); // (BC, Q, Q)
            let y_diag = (lmask * cb.unsqueeze_dim(1)).matmul(x_in.clone()); // (BC, H, Q, P)

            if n_chunks == 1 {
                let y_all = y_diag.swap_dims(1, 2); // (B, L, H, P)
                let skip = x_seq * self.d_skip.val().reshape([1, 1, h, 1]);
                return (y_all + skip).reshape([b, l, self.d_inner]);
            }

            let out_decay_all = cs.clone().clamp_max(0.0).exp().unsqueeze_dim::<4>(3); // (BC, H, Q, 1)
            let tot = cs.clone().slice([0..bc, 0..h, (q_sz - 1)..q_sz]); // (BC, H, 1)
            let chunk_decay_all = tot.clone().clamp_max(0.0).exp().reshape([b, n_chunks, h]); // (B, C, H)
            let end_decay = (tot - cs).clamp_max(0.0).exp().unsqueeze_dim::<4>(3); // (BC, H, Q, 1)
            let x_decayed = x_in * end_decay; // (BC, H, Q, P)
            let b_bhln = b_c.unsqueeze_dim::<4>(1).expand([bc, h, q_sz, n]);
            let s_local_all = x_decayed
                .swap_dims(2, 3)
                .matmul(b_bhln)
                .reshape([b, n_chunks, h, p, n]); // (B, C, H, P, N)

            // Single fused inter-chunk state pass (replaces n_chunks Rust loop).
            let prev_states = ssd_state_pass(s_local_all, chunk_decay_all); // (B, C, H, P, N)
            let prev_states_bc = prev_states.reshape([bc, h, p, n]);
            let c_bhqn = c_c.unsqueeze_dim::<4>(1).expand([bc, h, q_sz, n]); // (BC, H, Q, N)
            let y_off = c_bhqn.matmul(prev_states_bc.swap_dims(2, 3)) * out_decay_all; // (BC, H, Q, P)

            let y_all = (y_diag + y_off).swap_dims(1, 2).reshape([b, l, h, p]);
            let skip = x_seq * self.d_skip.val().reshape([1, 1, h, 1]);
            return (y_all + skip).reshape([b, l, self.d_inner]);
        }

        // General path (document-boundary seg_ids or partial last chunk).
        let tril_full = Tensor::<B, 2>::ones([q_sz, q_sz], &device).tril(0);
        let tril_t_full = tril_full.clone().transpose();
        let lower_mask_full = tril_full.reshape([1, 1, q_sz, q_sz]);
        let mut cur_state = Tensor::<B, 4>::zeros([b, h, p, n], &device);
        let mut chunk_outs = Vec::with_capacity(n_chunks);

        for c_idx in 0..n_chunks {
            let start = c_idx * q_sz;
            let len = (l - start).min(q_sz);

            let x_c = x_seq
                .clone()
                .slice([0..b, start..(start + len), 0..h, 0..p]); // (B, len, H, P)
            let dt_c = delta.clone().slice([0..b, start..(start + len), 0..h]); // (B, len, H)
            let b_c = b_m.clone().slice([0..b, start..(start + len), 0..n]); // (B, len, N)
            let c_c = c_m.clone().slice([0..b, start..(start + len), 0..n]); // (B, len, N)

            // g_c: (B, H, len) = dt_c^T * a
            let g_c = (dt_c.clone() * a.clone().reshape([1, 1, h])).swap_dims(1, 2); // (B, H, len)
                                                                                     // x_in: (B, H, len, P)
            let x_in = (x_c * dt_c.unsqueeze_dim(3)).swap_dims(1, 2);

            let tril_t = if len == q_sz {
                tril_t_full.clone()
            } else {
                tril_t_full.clone().slice([0..len, 0..len])
            };

            // cs: (B, H, len)
            let cs = g_c
                .reshape([b * h, len])
                .matmul(tril_t)
                .reshape([b, h, len]);

            // Intra-chunk lower-triangular decay mask (overflow-safe via clamp_max(0.0)).
            let diff = cs.clone().unsqueeze_dim(3) - cs.clone().unsqueeze_dim(2); // (B, H, len, len)
            let lower_mask = if let Some(sids) = seg_ids {
                let mut m = vec![0.0f32; b * len * len];
                for (bi, row) in sids.iter().enumerate().take(b) {
                    for i in 0..len {
                        let si = row[start + i];
                        for j in 0..=i {
                            if row[start + j] == si {
                                m[bi * len * len + i * len + j] = 1.0;
                            }
                        }
                    }
                }
                Tensor::<B, 4>::from_data(TensorData::new(m, [b, 1, len, len]), &device)
            } else if len == q_sz {
                lower_mask_full.clone()
            } else {
                lower_mask_full.clone().slice([0..1, 0..1, 0..len, 0..len])
            };
            let lmask = diff.clamp_max(0.0).exp() * lower_mask; // (B, H, len, len)

            // 1) Intra-chunk diagonal block: (lmask * (C @ B^T)) @ x_in
            let cb = c_c.clone().matmul(b_c.clone().transpose()); // (B, len, len)
            let m_intra = lmask * cb.unsqueeze_dim(1); // (B, H, len, len)
            let y_diag = m_intra.matmul(x_in.clone()); // (B, H, len, P)

            // If a document boundary occurred before this chunk, zero out incoming state.
            if let Some(sids) = seg_ids {
                if start > 0 {
                    let mut keep = vec![0.0f32; b];
                    for (bi, row) in sids.iter().enumerate().take(b) {
                        if row[start] == row[start - 1] {
                            keep[bi] = 1.0;
                        }
                    }
                    let keep_t =
                        Tensor::<B, 4>::from_data(TensorData::new(keep, [b, 1, 1, 1]), &device);
                    cur_state = cur_state * keep_t;
                }
            }

            // 2) Off-diagonal output from entering state: (C @ cur_state^T) * exp(cs)
            // Mask positions inside the chunk whose seg_id differs from the chunk's first token.
            let mut out_decay = cs.clone().clamp_max(0.0).exp().unsqueeze_dim(3); // (B, H, len, 1)
            if let Some(sids) = seg_ids {
                let mut same_as_start = vec![0.0f32; b * len];
                for (bi, row) in sids.iter().enumerate().take(b) {
                    let s0 = row[start];
                    for i in 0..len {
                        if row[start + i] == s0 {
                            same_as_start[bi * len + i] = 1.0;
                        }
                    }
                }
                let m = Tensor::<B, 4>::from_data(
                    TensorData::new(same_as_start, [b, 1, len, 1]),
                    &device,
                );
                out_decay = out_decay * m;
            }
            let c_bhln = c_c.unsqueeze_dim::<4>(1).expand([b, h, len, n]);
            let s_bhnp = cur_state.clone().swap_dims(2, 3); // (B, H, N, P)
            let y_off = c_bhln.matmul(s_bhnp) * out_decay; // (B, H, len, P)

            let y_chunk = (y_diag + y_off).swap_dims(1, 2); // (B, len, H, P)
            chunk_outs.push(y_chunk);

            // 3) Advance chunk state: S_next = exp(tot) * S + (x_in * end_decay)^T @ B
            let tot = cs.clone().slice([0..b, 0..h, (len - 1)..len]); // (B, H, 1)
            let mut chunk_decay = tot.clone().clamp_max(0.0).exp().unsqueeze_dim(3); // (B, H, 1, 1)
            let mut end_decay = (tot - cs).clamp_max(0.0).exp().unsqueeze_dim(3); // (B, H, len, 1)

            if let Some(sids) = seg_ids {
                let mut carry_prev = vec![0.0f32; b];
                let mut same_as_end = vec![0.0f32; b * len];
                for (bi, row) in sids.iter().enumerate().take(b) {
                    let s_start = row[start];
                    let s_end = row[start + len - 1];
                    if s_start == s_end {
                        carry_prev[bi] = 1.0;
                    }
                    for i in 0..len {
                        if row[start + i] == s_end {
                            same_as_end[bi * len + i] = 1.0;
                        }
                    }
                }
                chunk_decay = chunk_decay
                    * Tensor::<B, 4>::from_data(TensorData::new(carry_prev, [b, 1, 1, 1]), &device);
                end_decay = end_decay
                    * Tensor::<B, 4>::from_data(
                        TensorData::new(same_as_end, [b, 1, len, 1]),
                        &device,
                    );
            }

            let x_decayed = x_in * end_decay; // (B, H, len, P)
            let b_bhln = b_c.unsqueeze_dim::<4>(1).expand([b, h, len, n]);
            let s_local = x_decayed.swap_dims(2, 3).matmul(b_bhln); // (B, H, P, N)
            cur_state = cur_state * chunk_decay + s_local;
        }

        let y_all = Tensor::cat(chunk_outs, 1); // (B, L, H, P)
        let skip = x_seq * self.d_skip.val().reshape([1, 1, h, 1]);
        (y_all + skip).reshape([b, l, self.d_inner])
    }

    /// Residual delta: `out_proj(ssm(silu(conv1d(x_main))) * silu(z))` (before adding `x`).
    pub fn forward_delta(&self, x: Tensor<B, 3>, seg_ids: Option<&[Vec<i32>]>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l, _] = x.dims();
        let xn = self.norm.forward_fused(x);
        let xz = self.in_proj.forward_3d(xn);
        let x_main = xz.clone().slice([0..b, 0..l, 0..self.d_inner]);
        let z = xz.slice([0..b, 0..l, self.d_inner..(2 * self.d_inner)]);

        let xc = if seg_ids.is_none() {
            causal_conv1d_silu(x_main, self.conv_weight.val(), self.conv_bias.val())
        } else {
            silu(self.causal_conv1d(x_main, seg_ids))
        };
        let y_ssm = self.ssm_parallel(xc, seg_ids);
        let y_gated = y_ssm * silu(z);
        self.out_proj.forward_3d(y_gated)
    }

    /// Parallel sequence forward pass: `x: (B, L, d_model) -> (B, L, d_model)` (with residual).
    pub fn forward(&self, x: Tensor<B, 3>, seg_ids: Option<&[Vec<i32>]>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let delta = self.forward_delta(x.clone(), seg_ids);
        x + delta
    }

    pub(crate) fn param_specs(&self, prefix: &str, out: &mut Vec<(ParamId, String, usize)>) {
        out.push((self.norm.weight.id, format!("{prefix}.norm.weight"), 1));
        out.push((
            self.in_proj.weight.id,
            format!("{prefix}.in_proj.weight"),
            2,
        ));
        out.push((self.conv_weight.id, format!("{prefix}.conv.weight"), 3));
        out.push((self.conv_bias.id, format!("{prefix}.conv.bias"), 1));
        out.push((
            self.x_proj.weight.id,
            format!("{prefix}.ssm.x_proj.weight"),
            2,
        ));
        out.push((
            self.dt_proj.weight.id,
            format!("{prefix}.ssm.dt_proj.weight"),
            2,
        ));
        if let Some(ref b) = self.dt_proj.bias {
            out.push((b.id, format!("{prefix}.ssm.dt_proj.bias"), 1));
        }
        out.push((self.a_log.id, format!("{prefix}.ssm.A_log"), 1));
        out.push((self.d_skip.id, format!("{prefix}.ssm.D"), 1));
        out.push((
            self.out_proj.weight.id,
            format!("{prefix}.out_proj.weight"),
            2,
        ));
    }

    pub(crate) fn write_safetensors(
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
            &format!("{prefix}.in_proj.weight"),
            self.in_proj.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.conv.weight"),
            self.conv_weight.val().swap_dims(1, 2),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.conv.bias"),
            self.conv_bias.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.ssm.x_proj.weight"),
            self.x_proj.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.ssm.dt_proj.weight"),
            self.dt_proj.weight.val(),
        )?;
        if let Some(ref b) = self.dt_proj.bias {
            insert_tensor(tensors, &format!("{prefix}.ssm.dt_proj.bias"), b.val())?;
        }
        insert_tensor(tensors, &format!("{prefix}.ssm.A_log"), self.a_log.val())?;
        insert_tensor(tensors, &format!("{prefix}.ssm.D"), self.d_skip.val())?;
        insert_tensor(
            tensors,
            &format!("{prefix}.out_proj.weight"),
            self.out_proj.weight.val(),
        )?;
        Ok(())
    }

    pub(crate) fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        self.norm.weight = make_param(
            self.norm.weight.id,
            load_st_1d(st, &format!("{prefix}.norm.weight"), device)?,
        );
        self.in_proj.weight = make_param(
            self.in_proj.weight.id,
            load_st_2d(st, &format!("{prefix}.in_proj.weight"), device)?,
        );
        let conv_raw = load_st_3d(st, &format!("{prefix}.conv.weight"), device)?;
        let dims = conv_raw.dims();
        let conv_c1k = if dims == [self.d_inner, 1, self.d_conv] {
            conv_raw
        } else if dims == [self.d_inner, self.d_conv, 1] {
            conv_raw.swap_dims(1, 2)
        } else {
            return Err(TrainError::Invalid(format!(
                "unexpected {prefix}.conv.weight shape: {dims:?}"
            )));
        };
        self.conv_weight = make_param(self.conv_weight.id, conv_c1k);
        self.conv_bias = make_param(
            self.conv_bias.id,
            load_st_1d(st, &format!("{prefix}.conv.bias"), device)?,
        );
        self.x_proj.weight = make_param(
            self.x_proj.weight.id,
            load_st_2d(st, &format!("{prefix}.ssm.x_proj.weight"), device)?,
        );
        self.dt_proj.weight = make_param(
            self.dt_proj.weight.id,
            load_st_2d(st, &format!("{prefix}.ssm.dt_proj.weight"), device)?,
        );
        let dt_bias_id = self
            .dt_proj
            .bias
            .as_ref()
            .map(|b| b.id)
            .unwrap_or_else(|| param_id_for(&format!("{prefix}.ssm.dt_proj.bias")));
        self.dt_proj.bias = Some(make_param(
            dt_bias_id,
            load_st_1d(st, &format!("{prefix}.ssm.dt_proj.bias"), device)?,
        ));
        self.a_log = make_param(
            self.a_log.id,
            load_st_1d(st, &format!("{prefix}.ssm.A_log"), device)?,
        );
        self.d_skip = make_param(
            self.d_skip.id,
            load_st_1d(st, &format!("{prefix}.ssm.D"), device)?,
        );
        self.out_proj.weight = make_param(
            self.out_proj.weight.id,
            load_st_2d(st, &format!("{prefix}.out_proj.weight"), device)?,
        );
        Ok(())
    }

    /// Single-token recurrent step: `x: (B, d_model)` + `state` -> `(B, d_model)` + updated `state`.
    pub fn step(
        &self,
        x: Tensor<B, 2>,
        state: MambaStepState<B>,
    ) -> (Tensor<B, 2>, MambaStepState<B>) {
        let [b, _] = x.dims();
        let c = self.d_inner;
        let k = self.d_conv;
        let h = self.n_heads;
        let p = self.head_dim;
        let n = self.d_state;

        let xn = self.norm.forward(x.clone());
        let xz = self.in_proj.forward_2d(xn);
        let x_main = xz.clone().slice([0..b, 0..c]);
        let z = xz.slice([0..b, c..(2 * c)]);

        // Causal depthwise conv1d step
        let w = self.conv_weight.val(); // (C, 1, K)
        let bias = self.conv_bias.val().reshape([1, c]);
        let x_ext = Tensor::cat(vec![state.conv_state, x_main.unsqueeze_dim(1)], 1); // (B, K, C)
        let mut conv_acc: Option<Tensor<B, 2>> = None;
        for tap in 0..k {
            let xt = x_ext
                .clone()
                .slice([0..b, tap..(tap + 1), 0..c])
                .reshape([b, c]);
            let wk = w
                .clone()
                .slice([0..c, 0..1, tap..(tap + 1)])
                .reshape([1, c]);
            let term = xt * wk;
            conv_acc = Some(match conv_acc {
                Some(a) => a + term,
                None => term,
            });
        }
        let x_conv = conv_acc.expect("d_conv >= 1") + bias;
        let new_conv_state = if k > 1 {
            x_ext.slice([0..b, 1..k, 0..c])
        } else {
            Tensor::zeros([b, 0, c], &x.device())
        };

        let xc = silu(x_conv); // (B, C)

        // SSM recurrence
        let proj = self.x_proj.forward_2d(xc.clone());
        let dt_pre = proj.clone().slice([0..b, 0..self.dt_rank]);
        let b_m = proj.clone().slice([0..b, self.dt_rank..(self.dt_rank + n)]);
        let c_m = proj.slice([0..b, (self.dt_rank + n)..(self.dt_rank + 2 * n)]);
        let mut delta = softplus(self.dt_proj.forward_2d(dt_pre)); // (B, H)
        if (self.long_ctx_factor - 1.0).abs() > f64::EPSILON {
            delta = delta / self.long_ctx_factor;
        }
        let a = self.a_log.val().exp().neg(); // (H,)
        let xh = xc.reshape([b, h, p]); // (B, H, P)

        let da = (delta.clone() * a.reshape([1, h])).exp(); // (B, H)
        let dx = xh.clone() * delta.unsqueeze_dim(2); // (B, H, P)
        let dbx = dx.unsqueeze_dim(3) * b_m.reshape([b, 1, 1, n]); // (B, H, P, N)
        let h_new = state.ssm_state * da.reshape([b, h, 1, 1]) + dbx;

        let y_ssm = (h_new.clone() * c_m.reshape([b, 1, 1, n]))
            .sum_dim(3)
            .reshape([b, h, p]);
        let skip = xh * self.d_skip.val().reshape([1, h, 1]);
        let y = (y_ssm + skip).reshape([b, c]);

        let out = self.out_proj.forward_2d(y * silu(z));
        (
            x + out,
            MambaStepState {
                conv_state: new_conv_state,
                ssm_state: h_new,
            },
        )
    }
}

/// Full dense Mamba-2 language model matching `config/toy.yaml` and `config/poc.yaml`.
#[derive(Module, Debug)]
pub struct GorgonMambaLm<B: Backend> {
    pub embedding: Param<Tensor<B, 2>>,
    pub layers: Vec<Mamba2Block<B>>,
    pub final_norm: RmsNorm<B>,
    pub lm_head: Option<LinearParam<B>>,
    pub mtp: MtpHead<B>,
    pub critics: CriticHeadSet<B>,
    vocab_size: usize,
    d_model: usize,
}

impl<B: Backend> GorgonMambaLm<B> {
    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let mut rng = SplitMix64::new(seed);
        let emb_data = rng.normal_vec(cfg.vocab_size * cfg.d_model, 0.02);
        let embedding = make_param(
            param_id_for("embedding.weight"),
            Tensor::from_data(
                TensorData::new(emb_data, [cfg.vocab_size, cfg.d_model]),
                device,
            ),
        );
        let layers = (0..cfg.n_layers)
            .map(|i| Mamba2Block::init(&format!("layers.{i}"), cfg, &mut rng, device))
            .collect();
        let final_norm = RmsNorm::new("norm_f.weight", cfg.d_model, device);
        let lm_head = if cfg.tie_embeddings {
            None
        } else {
            Some(LinearParam::init(
                "lm_head",
                cfg.d_model,
                cfg.vocab_size,
                false,
                0.02,
                &mut rng,
                device,
            ))
        };
        let mtp = MtpHead::init(cfg, seed.wrapping_add(31_337), device);
        let critics = CriticHeadSet::init(cfg, seed.wrapping_add(73_313), device);
        Self {
            embedding,
            layers,
            final_norm,
            lm_head,
            mtp,
            critics,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn lm_head_weight(&self) -> Tensor<B, 2> {
        match &self.lm_head {
            Some(head) => head.weight.val(),
            None => self.embedding.val(),
        }
    }

    /// Parallel forward pass returning post-final-norm hidden states `(B, L, D)`.
    pub fn forward_hidden(
        &self,
        tokens: Tensor<B, 2, Int>,
        seg_ids: Option<&[Vec<i32>]>,
    ) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l] = tokens.dims();
        let flat = tokens.reshape([b * l]);
        let mut h = self
            .embedding
            .val()
            .select(0, flat)
            .reshape([b, l, self.d_model]);
        for layer in &self.layers {
            h = layer.forward(h, seg_ids);
        }
        self.final_norm.forward_fused(h)
    }

    /// Parallel forward pass: `tokens: (B, L)` -> `logits: (B, L, V)`.
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, seg_ids: Option<&[Vec<i32>]>) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l] = tokens.dims();
        let h = self.forward_hidden(tokens, seg_ids);
        self.project_logits(h, b, l, false)
    }

    fn project_logits(
        &self,
        h: Tensor<B, 3>,
        b: usize,
        l: usize,
        detach_head: bool,
    ) -> Tensor<B, 3> {
        let w = if detach_head {
            self.lm_head_weight().detach()
        } else {
            self.lm_head_weight()
        };
        let mut logits = h
            .reshape([b * l, self.d_model])
            .matmul(w.transpose())
            .reshape([b, l, self.vocab_size]);
        if let Some(ref head) = self.lm_head {
            if let Some(ref bias) = head.bias {
                let bv = if detach_head {
                    bias.val().detach()
                } else {
                    bias.val()
                };
                logits = logits + bv.reshape([1, 1, self.vocab_size]);
            }
        }
        logits
    }

    /// Forward pass returning `(trunk_logits, aux_mtp_logits)` with optional Soft-MTP KL
    /// straight-through gradient recovery and optional `detach_trunk` (Stage 6).
    pub fn forward_with_mtp(
        &self,
        tokens: Tensor<B, 2, Int>,
        seg_ids: Option<&[Vec<i32>]>,
        soft_kl_weight_override: Option<f64>,
        loss_weight_override: Option<f64>,
        detach_trunk: bool,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>)
    where
        B: GorgonKernelBackend,
    {
        let [b, l] = tokens.dims();
        let flat = tokens.reshape([b * l]);
        let embed = self
            .embedding
            .val()
            .select(0, flat)
            .reshape([b, l, self.d_model]);
        let mut h = embed.clone();
        for layer in &self.layers {
            h = layer.forward(h, seg_ids);
        }
        let h_trunk = self.final_norm.forward_fused(h);
        let (h_ntp, aux_logits) = self.mtp.forward_with_soft_kl(
            h_trunk,
            embed,
            self.lm_head_weight(),
            seg_ids,
            soft_kl_weight_override,
            loss_weight_override,
            detach_trunk,
        );
        let logits = self.project_logits(h_ntp, b, l, detach_trunk);
        (logits, aux_logits)
    }

    /// Forward pass returning `(trunk_logits, critic_logits_by_name)` over post-norm hidden states.
    pub fn forward_with_critics(
        &self,
        tokens: Tensor<B, 2, Int>,
        seg_ids: Option<&[Vec<i32>]>,
    ) -> (Tensor<B, 3>, BTreeMap<String, Tensor<B, 3>>)
    where
        B: GorgonKernelBackend,
    {
        let [b, l] = tokens.dims();
        let h = self.forward_hidden(tokens, seg_ids);
        let critic_outs = self.critics.forward_all(h.clone());
        let logits = self.project_logits(h, b, l, false);
        (logits, critic_outs)
    }

    /// Collect `(ParamId, canonical_name, rank)` for all trainable parameters.
    pub fn param_specs(&self) -> Vec<(ParamId, String, usize)> {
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
            layer.param_specs(&format!("layers.{i}"), &mut specs);
        }
        self.mtp.param_specs(&mut specs);
        self.critics.param_specs(&mut specs);
        specs
    }

    /// Recurrent single-token step over `(B,)` token IDs.
    pub fn step(
        &self,
        token: Tensor<B, 1, Int>,
        states: Vec<MambaStepState<B>>,
    ) -> (Tensor<B, 2>, Vec<MambaStepState<B>>) {
        let mut h = self.embedding.val().select(0, token);
        let mut next_states = Vec::with_capacity(self.layers.len());
        for (layer, st) in self.layers.iter().zip(states) {
            let (h_next, st_next) = layer.step(h, st);
            h = h_next;
            next_states.push(st_next);
        }
        h = self.final_norm.forward(h);
        let logits = match &self.lm_head {
            Some(head) => head.forward_2d(h),
            None => h.matmul(self.embedding.val().transpose()),
        };
        (logits, next_states)
    }

    pub fn init_states(&self, batch_size: usize, device: &B::Device) -> Vec<MambaStepState<B>> {
        self.layers
            .iter()
            .map(|l| l.init_state(batch_size, device))
            .collect()
    }

    /// Serialize model weights to portable Gorgon `safetensors` bytes (`fp32`).
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

        insert_tensor(&mut tensors, "embedding.weight", self.embedding.val())?;
        insert_tensor(&mut tensors, "norm_f.weight", self.final_norm.weight.val())?;
        if let Some(ref head) = self.lm_head {
            insert_tensor(&mut tensors, "lm_head.weight", head.weight.val())?;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            insert_tensor(
                &mut tensors,
                &format!("{p}.norm.weight"),
                layer.norm.weight.val(),
            )?;
            insert_tensor(
                &mut tensors,
                &format!("{p}.in_proj.weight"),
                layer.in_proj.weight.val(),
            )?;
            // Portable checkpoint format stores conv.weight as (C, K, 1) matching MLX/Python portable dict.
            let conv_ck1 = layer.conv_weight.val().swap_dims(1, 2);
            insert_tensor(&mut tensors, &format!("{p}.conv.weight"), conv_ck1)?;
            insert_tensor(
                &mut tensors,
                &format!("{p}.conv.bias"),
                layer.conv_bias.val(),
            )?;
            insert_tensor(
                &mut tensors,
                &format!("{p}.ssm.x_proj.weight"),
                layer.x_proj.weight.val(),
            )?;
            insert_tensor(
                &mut tensors,
                &format!("{p}.ssm.dt_proj.weight"),
                layer.dt_proj.weight.val(),
            )?;
            if let Some(ref b) = layer.dt_proj.bias {
                insert_tensor(&mut tensors, &format!("{p}.ssm.dt_proj.bias"), b.val())?;
            }
            insert_tensor(&mut tensors, &format!("{p}.ssm.A_log"), layer.a_log.val())?;
            insert_tensor(&mut tensors, &format!("{p}.ssm.D"), layer.d_skip.val())?;
            insert_tensor(
                &mut tensors,
                &format!("{p}.out_proj.weight"),
                layer.out_proj.weight.val(),
            )?;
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
            .map_err(|e| TrainError::Invalid(format!("safetensors serialize: {e}")))
    }

    /// Load portable Gorgon `safetensors` bytes (`fp32`) into this model.
    pub fn load_safetensors_bytes(&mut self, bytes: &[u8], device: &B::Device) -> Result<()> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| TrainError::Invalid(format!("safetensors deserialize: {e}")))?;

        let emb_dims = self.embedding.val().dims();
        self.embedding = make_param(
            self.embedding.id,
            load_st_2d_checked(&st, "embedding.weight", emb_dims, device)?,
        );
        let norm_dims = self.final_norm.weight.val().dims();
        self.final_norm.weight = make_param(
            self.final_norm.weight.id,
            load_st_1d_checked(&st, "norm_f.weight", norm_dims, device)?,
        );
        if let Some(ref mut head) = self.lm_head {
            head.weight = make_param(head.weight.id, load_st_2d(&st, "lm_head.weight", device)?);
        }

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("layers.{i}");
            layer.norm.weight = make_param(
                layer.norm.weight.id,
                load_st_1d(&st, &format!("{p}.norm.weight"), device)?,
            );
            layer.in_proj.weight = make_param(
                layer.in_proj.weight.id,
                load_st_2d(&st, &format!("{p}.in_proj.weight"), device)?,
            );

            let conv_raw = load_st_3d(&st, &format!("{p}.conv.weight"), device)?;
            let dims = conv_raw.dims();
            let conv_c1k = if dims == [layer.d_inner, 1, layer.d_conv] {
                conv_raw
            } else if dims == [layer.d_inner, layer.d_conv, 1] {
                conv_raw.swap_dims(1, 2)
            } else {
                return Err(TrainError::Invalid(format!(
                    "unexpected {p}.conv.weight shape: {dims:?}"
                )));
            };
            layer.conv_weight = make_param(layer.conv_weight.id, conv_c1k);
            layer.conv_bias = make_param(
                layer.conv_bias.id,
                load_st_1d(&st, &format!("{p}.conv.bias"), device)?,
            );
            layer.x_proj.weight = make_param(
                layer.x_proj.weight.id,
                load_st_2d(&st, &format!("{p}.ssm.x_proj.weight"), device)?,
            );
            layer.dt_proj.weight = make_param(
                layer.dt_proj.weight.id,
                load_st_2d(&st, &format!("{p}.ssm.dt_proj.weight"), device)?,
            );
            let dt_bias_id = layer
                .dt_proj
                .bias
                .as_ref()
                .map(|b| b.id)
                .unwrap_or_else(|| param_id_for(&format!("{p}.ssm.dt_proj.bias")));
            layer.dt_proj.bias = Some(make_param(
                dt_bias_id,
                load_st_1d(&st, &format!("{p}.ssm.dt_proj.bias"), device)?,
            ));
            layer.a_log = make_param(
                layer.a_log.id,
                load_st_1d(&st, &format!("{p}.ssm.A_log"), device)?,
            );
            layer.d_skip = make_param(
                layer.d_skip.id,
                load_st_1d(&st, &format!("{p}.ssm.D"), device)?,
            );
            layer.out_proj.weight = make_param(
                layer.out_proj.weight.id,
                load_st_2d(&st, &format!("{p}.out_proj.weight"), device)?,
            );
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

pub(crate) struct RawTensorView<'a> {
    pub(crate) shape: &'a [usize],
    pub(crate) data: &'a [u8],
}

impl View for RawTensorView<'_> {
    fn dtype(&self) -> StDtype {
        StDtype::F32
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Borrowed(self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

pub(crate) fn insert_tensor<B: Backend, const D: usize>(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, D>,
) -> Result<()> {
    let shape = t.dims().to_vec();
    let vals = t
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| TrainError::Invalid(format!("tensor {name} f32 read: {e:?}")))?;
    tensors.insert(name.to_string(), (shape, f32_slice_to_le_bytes(&vals)));
    Ok(())
}

pub(crate) fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .map_err(|e| TrainError::Invalid(format!("missing tensor '{name}': {e}")))?;
    let data = view.data();
    let vals = match view.dtype() {
        StDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        StDtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        StDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        other => {
            return Err(TrainError::Invalid(format!(
                "tensor '{name}' expected F32, BF16, or F16, got {other:?}"
            )));
        }
    };
    Ok((view.shape().to_vec(), vals))
}

pub(crate) fn load_st_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 1 {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' expected 1D, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(TensorData::new(vals, [shape[0]]), device))
}

pub(crate) fn load_st_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 2 {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' expected 2D, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(
        TensorData::new(vals, [shape[0], shape[1]]),
        device,
    ))
}

pub(crate) fn load_st_3d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 3>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 3 {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' expected 3D, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(
        TensorData::new(vals, [shape[0], shape[1], shape[2]]),
        device,
    ))
}

pub(crate) fn load_st_1d_checked<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    expected: [usize; 1],
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let t = load_st_1d::<B>(st, name, device)?;
    if t.dims() != expected {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' shape mismatch: expected {expected:?}, got {:?}",
            t.dims()
        )));
    }
    Ok(t)
}

pub(crate) fn load_st_2d_checked<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    expected: [usize; 2],
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let t = load_st_2d::<B>(st, name, device)?;
    if t.dims() != expected {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' shape mismatch: expected {expected:?}, got {:?}",
            t.dims()
        )));
    }
    Ok(t)
}

pub(crate) fn load_st_3d_checked<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    expected: [usize; 3],
    device: &B::Device,
) -> Result<Tensor<B, 3>> {
    let t = load_st_3d::<B>(st, name, device)?;
    if t.dims() != expected {
        return Err(TrainError::Invalid(format!(
            "tensor '{name}' shape mismatch: expected {expected:?}, got {:?}",
            t.dims()
        )));
    }
    Ok(t)
}
