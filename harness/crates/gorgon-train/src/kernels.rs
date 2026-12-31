//! Custom CubeCL `#[cube(launch)]` autodiff kernels for Gorgon under `unsafe_code = "forbid"`.
//!
//! Currently implements:
//! - `causal_conv1d_silu`: fused causal depthwise 1D convolution + bias + SiLU natively
//!   on `(B, L, C)` with custom forward + backward (`dx`, `dw`, `db`) registered on
//!   `CubeBackend` (Metal/CUDA), `Fusion<B>`, and `Autodiff<B, C>`.

use burn::prelude::*;
use burn::tensor::activation::silu;
use burn::tensor::ops::{FloatTensor, IntTensor};
#[cfg(feature = "cpu")]
use burn::tensor::TensorData;
use burn::tensor::TensorPrimitive;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::CheckpointStrategy;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_autodiff::Autodiff;

/// Backend extension trait exposing Gorgon's fused GPU kernels with portable CPU fallback.
pub trait GorgonKernelBackend: Backend {
    /// Fused causal depthwise 1D conv + bias + SiLU over `x: (B, L, C)`, `weight: (C, 1, K)`, `bias: (C,)`.
    fn causal_conv1d_silu_fwd(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Backward pass step 1 for `causal_conv1d_silu`: returns `d_pre: (B, L, C)`.
    fn causal_conv1d_silu_bwd_pre(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Backward pass step 2 for `causal_conv1d_silu`: returns `dx: (B, L, C)` from `d_pre` and `weight`.
    fn causal_conv1d_silu_bwd_x(
        d_pre: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Backward pass step 3 for `causal_conv1d_silu`: returns `dw: (C, 1, K)` from `x` and `d_pre`.
    fn causal_conv1d_silu_bwd_dw(
        x: FloatTensor<Self>,
        d_pre: FloatTensor<Self>,
        k_size: usize,
    ) -> FloatTensor<Self>;

    /// Backward pass step 4 for `causal_conv1d_silu`: returns `db: (C,)` from `d_pre`.
    fn causal_conv1d_silu_bwd_db(d_pre: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Inclusive prefix sum along the last dimension of `g: (BC, H, Q)`.
    fn ssd_prefix_sum_fwd(g: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Reverse suffix sum backward for `ssd_prefix_sum` over `grad_cs: (BC, H, Q)`.
    fn ssd_prefix_sum_bwd(grad_cs: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Lower-triangular decay mask `lmask[bh, i, j] = (j <= i) ? exp(min(cs[i] - cs[j], 0)) : 0`.
    fn ssd_lmask_fwd(cs: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Backward pass for `ssd_lmask_fwd` returning `grad_cs: (BC, H, Q)`.
    fn ssd_lmask_bwd(
        cs: FloatTensor<Self>,
        lmask: FloatTensor<Self>,
        grad_lmask: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Inter-chunk SSD state scan: given `s_local: (B, C, H, P, N)` and `chunk_decay: (B, C, H)`,
    /// returns `prev_states: (B, C, H, P, N)` where `prev_states[:, 0] = 0` and
    /// `prev_states[:, c+1] = prev_states[:, c] * chunk_decay[:, c] + s_local[:, c]`.
    fn ssd_state_pass_fwd(
        s_local: FloatTensor<Self>,
        chunk_decay: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Backward pass for `ssd_state_pass_fwd` returning `grad_s_local: (B, C, H, P, N)`.
    /// (`grad_chunk_decay` is computed via parallel `sum_dim` in `Autodiff`.)
    fn ssd_state_pass_bwd_s(
        chunk_decay: FloatTensor<Self>,
        grad_prev_states: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Fused `f32`-accumulated RMSNorm forward over `x: (rows, d)` and `weight: (d,)`.
    fn rms_norm_fwd(x: FloatTensor<Self>, weight: FloatTensor<Self>, eps: f32)
        -> FloatTensor<Self>;

    /// Fused `f32`-accumulated RMSNorm backward for `dx: (rows, d)`.
    fn rms_norm_bwd_dx(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self>;

    /// Fused `f32`-accumulated RMSNorm backward for `dweight: (d,)`.
    fn rms_norm_bwd_dw(
        x: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self>;

    /// Pass 1 of deterministic atomic-free MoE index builder:
    /// given `topk_idx: (N, K)`, computes per-tile expert histograms `(T, E)` where `T = ceil(N*K / 256)`.
    fn moe_tile_hist(topk_idx: IntTensor<Self>, n_experts: usize) -> IntTensor<Self>;

    /// Pass 2 of deterministic atomic-free MoE index builder:
    /// exclusive prefix-sum along dim 0 of `tile_hist: (T, E)` -> `(T + 1, E)` (row `T` is total per-expert loads).
    fn moe_tile_scan(tile_hist: IntTensor<Self>) -> IntTensor<Self>;

    /// Pass 3a: build `gather_idx: (E * C,)` mapping flat expert slot -> token id (`-1` for padding).
    fn moe_build_gather_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self>;

    /// Pass 3b: build `gather_k: (E * C,)` mapping flat expert slot -> top-k slot `0..K` (`-1` for padding).
    fn moe_build_gather_k(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self>;

    /// Pass 3c: build `scatter_idx: (N, K)` mapping `(token, k)` -> flat expert slot `0..E*C` (`-1` if dropped).
    fn moe_build_scatter_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self>;

    /// Fused MoE permute forward: `x: (N, D)` -> `x_perm: (S, D)` using `gather_idx: (S,)`.
    /// `scatter_idx: (N, K)` is forwarded for `Autodiff` backward capture.
    fn moe_permute_fwd(
        x: FloatTensor<Self>,
        gather_idx: IntTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Atomic-free token-centric MoE permute backward: `dy_perm: (S, D)`, `scatter_idx: (N, K)` -> `dx: (N, D)`.
    fn moe_permute_bwd_dx(
        dy_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Atomic-free token-centric MoE unpermute + weighted combine forward:
    /// `y_perm: (S, D)`, `scatter_idx: (N, K)`, `weights: (N, K)` -> `out: (N, D)`.
    /// `gather_idx` and `gather_k` are forwarded for `Autodiff` backward capture.
    fn moe_unpermute_combine_fwd(
        y_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
        gather_idx: IntTensor<Self>,
        gather_k: IntTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Fused MoE unpermute+combine backward for `dy_perm: (S, D)`.
    fn moe_unpermute_combine_bwd_dy(
        d_out: FloatTensor<Self>,
        gather_idx: IntTensor<Self>,
        gather_k: IntTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Fused MoE unpermute+combine backward for `dw: (N, K)`.
    fn moe_unpermute_combine_bwd_dw(
        d_out: FloatTensor<Self>,
        y_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self>;
}

/// Deterministic on-device routing permutation maps for 3D-packed `MoEBlock`.
pub struct MoeRoutingMaps<B: Backend> {
    pub gather_idx: Tensor<B, 1, Int>,
    pub gather_k: Tensor<B, 1, Int>,
    pub scatter_idx: Tensor<B, 2, Int>,
    pub loads: Tensor<B, 1>,
    pub capacity: usize,
}

/// Build deterministic, atomic-free MoE permutation maps and expert loads on-device (zero D2H sync).
pub fn moe_build_routing_maps<B: GorgonKernelBackend>(
    topk_idx: Tensor<B, 2, Int>,
    n_experts: usize,
    capacity: usize,
) -> MoeRoutingMaps<B> {
    let topk_p = topk_idx.into_primitive();
    let hist = B::moe_tile_hist(topk_p.clone(), n_experts);
    let offsets = B::moe_tile_scan(hist);
    let offsets_t = Tensor::<B, 2, Int>::from_primitive(offsets.clone());
    let [t_plus_1, e] = offsets_t.dims();
    let loads = offsets_t
        .slice([(t_plus_1 - 1)..t_plus_1, 0..e])
        .reshape([e])
        .float();
    let gather_idx = Tensor::<B, 1, Int>::from_primitive(B::moe_build_gather_idx(
        topk_p.clone(),
        offsets.clone(),
        n_experts,
        capacity,
    ));
    let gather_k = Tensor::<B, 1, Int>::from_primitive(B::moe_build_gather_k(
        topk_p.clone(),
        offsets.clone(),
        n_experts,
        capacity,
    ));
    let scatter_idx = Tensor::<B, 2, Int>::from_primitive(B::moe_build_scatter_idx(
        topk_p, offsets, n_experts, capacity,
    ));
    MoeRoutingMaps {
        gather_idx,
        gather_k,
        scatter_idx,
        loads,
        capacity,
    }
}

/// Differentiable fused MoE permute: `x: (N, D)` -> `(E * C, D)`.
pub fn moe_permute<B: GorgonKernelBackend>(
    x: Tensor<B, 2>,
    gather_idx: Tensor<B, 1, Int>,
    scatter_idx: Tensor<B, 2, Int>,
) -> Tensor<B, 2> {
    let out = B::moe_permute_fwd(
        x.into_primitive().tensor(),
        gather_idx.into_primitive(),
        scatter_idx.into_primitive(),
    );
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// Differentiable fused MoE unpermute + weighted combine: `y_perm: (E * C, D)`, `weights: (N, K)` -> `(N, D)`.
pub fn moe_unpermute_combine<B: GorgonKernelBackend>(
    y_perm: Tensor<B, 2>,
    scatter_idx: Tensor<B, 2, Int>,
    gather_idx: Tensor<B, 1, Int>,
    gather_k: Tensor<B, 1, Int>,
    weights: Tensor<B, 2>,
) -> Tensor<B, 2> {
    let out = B::moe_unpermute_combine_fwd(
        y_perm.into_primitive().tensor(),
        scatter_idx.into_primitive(),
        gather_idx.into_primitive(),
        gather_k.into_primitive(),
        weights.into_primitive().tensor(),
    );
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// High-level differentiable `f32`-accumulated fused RMSNorm over `(rows, d)` and `(d,)`.
pub fn rms_norm_2d<B: GorgonKernelBackend>(
    x: Tensor<B, 2>,
    weight: Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    let out = B::rms_norm_fwd(
        x.into_primitive().tensor(),
        weight.into_primitive().tensor(),
        eps,
    );
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// High-level differentiable inter-chunk SSD state scan `(B, C, H, P, N), (B, C, H) -> (B, C, H, P, N)`.
pub fn ssd_state_pass<B: GorgonKernelBackend>(
    s_local: Tensor<B, 5>,
    chunk_decay: Tensor<B, 3>,
) -> Tensor<B, 5> {
    let out = B::ssd_state_pass_fwd(
        s_local.into_primitive().tensor(),
        chunk_decay.into_primitive().tensor(),
    );
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// High-level differentiable inclusive prefix sum along dim 2 of `g: (BC, H, Q)`.
pub fn ssd_prefix_sum<B: GorgonKernelBackend>(g: Tensor<B, 3>) -> Tensor<B, 3> {
    let out = B::ssd_prefix_sum_fwd(g.into_primitive().tensor());
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// High-level differentiable lower-triangular SSD decay mask `(BC, H, Q) -> (BC, H, Q, Q)`.
pub fn ssd_lmask<B: GorgonKernelBackend>(cs: Tensor<B, 3>) -> Tensor<B, 4> {
    let out = B::ssd_lmask_fwd(cs.into_primitive().tensor());
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// High-level differentiable fused `silu(causal_conv1d(x, weight, bias))` over `(B, L, C)`.
pub fn causal_conv1d_silu<B: GorgonKernelBackend>(
    x: Tensor<B, 3>,
    weight: Tensor<B, 3>,
    bias: Tensor<B, 1>,
) -> Tensor<B, 3> {
    let out = B::causal_conv1d_silu_fwd(
        x.into_primitive().tensor(),
        weight.into_primitive().tensor(),
        bias.into_primitive().tensor(),
    );
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

/// Pure-tensor reference implementation of `silu(causal_conv1d(x, weight, bias))`.
pub fn causal_conv1d_silu_ref<B: Backend>(
    x: Tensor<B, 3>,
    weight: Tensor<B, 3>,
    bias: Tensor<B, 1>,
) -> Tensor<B, 3> {
    let [b, l, c] = x.dims();
    let [_, _, k] = weight.dims();
    let device = x.device();
    let bias_3d = bias.reshape([1, 1, c]);

    if k == 1 {
        let w0 = weight.slice([0..c, 0..1, 0..1]).reshape([1, 1, c]);
        return silu(x * w0 + bias_3d);
    }

    let pad = Tensor::zeros([b, k - 1, c], &device);
    let x_ext = Tensor::cat(vec![pad, x], 1);
    let mut acc: Option<Tensor<B, 3>> = None;
    for tap in 0..k {
        let slice = x_ext.clone().slice([0..b, tap..(tap + l), 0..c]);
        let wk = weight
            .clone()
            .slice([0..c, 0..1, tap..(tap + 1)])
            .reshape([1, 1, c]);
        let term = slice * wk;
        acc = Some(match acc {
            Some(a) => a + term,
            None => term,
        });
    }
    silu(acc.expect("d_conv >= 1") + bias_3d)
}

#[cfg(feature = "cpu")]
impl GorgonKernelBackend for burn::backend::NdArray<f32> {
    fn causal_conv1d_silu_fwd(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(x));
        let w_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(weight));
        let b_t = Tensor::<Self, 1>::from_primitive(TensorPrimitive::Float(bias));
        causal_conv1d_silu_ref(x_t, w_t, b_t)
            .into_primitive()
            .tensor()
    }

    fn causal_conv1d_silu_bwd_pre(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(x));
        let w_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(weight));
        let b_t = Tensor::<Self, 1>::from_primitive(TensorPrimitive::Float(bias));
        let go_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(grad_out));

        let [b, l, c] = x_t.dims();
        let [_, _, k] = w_t.dims();
        let device = x_t.device();
        let pad = Tensor::zeros([b, k - 1, c], &device);
        let x_ext = Tensor::cat(vec![pad, x_t], 1);
        let mut pre = b_t.reshape([1, 1, c]);
        for tap in 0..k {
            let slice = x_ext.clone().slice([0..b, tap..(tap + l), 0..c]);
            let wk = w_t
                .clone()
                .slice([0..c, 0..1, tap..(tap + 1)])
                .reshape([1, 1, c]);
            pre = pre + slice * wk;
        }
        let sig = burn::tensor::activation::sigmoid(pre.clone());
        let d_silu =
            sig.clone() * (Tensor::ones_like(&pre) + pre * (Tensor::ones_like(&sig) - sig));
        (go_t * d_silu).into_primitive().tensor()
    }

    fn causal_conv1d_silu_bwd_x(
        d_pre: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let dp_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(d_pre));
        let w_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(weight));
        let [b, l, c] = dp_t.dims();
        let [_, _, k] = w_t.dims();
        let device = dp_t.device();
        let pad_r = Tensor::zeros([b, k - 1, c], &device);
        let dp_ext = Tensor::cat(vec![dp_t, pad_r], 1);
        let mut dx = Tensor::zeros([b, l, c], &device);
        for tap in 0..k {
            let lag = (k - 1) - tap;
            let wk = w_t
                .clone()
                .slice([0..c, 0..1, tap..(tap + 1)])
                .reshape([1, 1, c]);
            let dp_shift = dp_ext.clone().slice([0..b, lag..(lag + l), 0..c]);
            dx = dx + dp_shift * wk;
        }
        dx.into_primitive().tensor()
    }

    fn causal_conv1d_silu_bwd_dw(
        x: FloatTensor<Self>,
        d_pre: FloatTensor<Self>,
        k_size: usize,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(x));
        let dp_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(d_pre));
        let [b, l, c] = x_t.dims();
        let dev = x_t.device();
        let pad = Tensor::zeros([b, k_size - 1, c], &dev);
        let x_ext = Tensor::cat(vec![pad, x_t], 1);
        let mut dw_taps = Vec::with_capacity(k_size);
        for tap in 0..k_size {
            let x_shift = x_ext.clone().slice([0..b, tap..(tap + l), 0..c]);
            let dw_tap = (dp_t.clone() * x_shift)
                .sum_dim(0)
                .sum_dim(1)
                .reshape([c, 1, 1]);
            dw_taps.push(dw_tap);
        }
        Tensor::cat(dw_taps, 2).into_primitive().tensor()
    }

    fn causal_conv1d_silu_bwd_db(d_pre: FloatTensor<Self>) -> FloatTensor<Self> {
        let dp_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(d_pre));
        let [_, _, c] = dp_t.dims();
        dp_t.sum_dim(0)
            .sum_dim(1)
            .reshape([c])
            .into_primitive()
            .tensor()
    }

    fn ssd_prefix_sum_fwd(g: FloatTensor<Self>) -> FloatTensor<Self> {
        let g_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(g));
        let [bc, h, q] = g_t.dims();
        let dev = g_t.device();
        let tril_t = Tensor::<Self, 2>::ones([q, q], &dev).tril(0).transpose();
        g_t.reshape([bc * h, q])
            .matmul(tril_t)
            .reshape([bc, h, q])
            .into_primitive()
            .tensor()
    }

    fn ssd_prefix_sum_bwd(grad_cs: FloatTensor<Self>) -> FloatTensor<Self> {
        let g_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(grad_cs));
        let [bc, h, q] = g_t.dims();
        let dev = g_t.device();
        let tril = Tensor::<Self, 2>::ones([q, q], &dev).tril(0);
        g_t.reshape([bc * h, q])
            .matmul(tril)
            .reshape([bc, h, q])
            .into_primitive()
            .tensor()
    }

    fn ssd_lmask_fwd(cs: FloatTensor<Self>) -> FloatTensor<Self> {
        let cs_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(cs));
        let [_, _, q] = cs_t.dims();
        let dev = cs_t.device();
        let lower = Tensor::<Self, 2>::ones([q, q], &dev)
            .tril(0)
            .reshape([1, 1, q, q]);
        let diff = cs_t.clone().unsqueeze_dim::<4>(3) - cs_t.unsqueeze_dim::<4>(2);
        (diff.clamp_max(0.0).exp() * lower)
            .into_primitive()
            .tensor()
    }

    fn ssd_lmask_bwd(
        cs: FloatTensor<Self>,
        lmask: FloatTensor<Self>,
        grad_lmask: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let cs_t = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(cs));
        let lm_t = Tensor::<Self, 4>::from_primitive(TensorPrimitive::Float(lmask));
        let gl_t = Tensor::<Self, 4>::from_primitive(TensorPrimitive::Float(grad_lmask));
        let [bc, h, q] = cs_t.dims();
        let diff = cs_t.clone().unsqueeze_dim::<4>(3) - cs_t.unsqueeze_dim::<4>(2);
        let active = diff.lower_equal_elem(0.0_f32).float();
        let d_diff = gl_t * lm_t * active; // (BC, H, Q, Q)
        let pos = d_diff.clone().sum_dim(3).reshape([bc, h, q]);
        let neg = d_diff.sum_dim(2).reshape([bc, h, q]);
        (pos - neg).into_primitive().tensor()
    }

    fn ssd_state_pass_fwd(
        s_local: FloatTensor<Self>,
        chunk_decay: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let sl = Tensor::<Self, 5>::from_primitive(TensorPrimitive::Float(s_local));
        let cd = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(chunk_decay));
        let [b, c, h, p, n] = sl.dims();
        let dev = sl.device();
        let mut cur = Tensor::<Self, 4>::zeros([b, h, p, n], &dev);
        let mut outs = Vec::with_capacity(c);
        for ci in 0..c {
            outs.push(cur.clone().unsqueeze_dim::<5>(1));
            if ci + 1 < c {
                let d_step = cd
                    .clone()
                    .slice([0..b, ci..(ci + 1), 0..h])
                    .reshape([b, h, 1, 1]);
                let s_step = sl
                    .clone()
                    .slice([0..b, ci..(ci + 1), 0..h, 0..p, 0..n])
                    .reshape([b, h, p, n]);
                cur = cur * d_step + s_step;
            }
        }
        Tensor::cat(outs, 1).into_primitive().tensor()
    }

    fn ssd_state_pass_bwd_s(
        chunk_decay: FloatTensor<Self>,
        grad_prev_states: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let cd = Tensor::<Self, 3>::from_primitive(TensorPrimitive::Float(chunk_decay));
        let gp = Tensor::<Self, 5>::from_primitive(TensorPrimitive::Float(grad_prev_states));
        let [b, c, h, p, n] = gp.dims();
        let dev = gp.device();

        let mut a_next = Tensor::<Self, 4>::zeros([b, h, p, n], &dev);
        let mut d_sl_rev = Vec::with_capacity(c);

        for ci in (0..c).rev() {
            // grad_s_local[:, ci] = a_{ci+1} (0 for ci == C-1)
            d_sl_rev.push(a_next.clone().unsqueeze_dim::<5>(1));
            // a_ci = grad_prev[:, ci] + a_{ci+1} * chunk_decay[:, ci]
            let gp_c = gp
                .clone()
                .slice([0..b, ci..(ci + 1), 0..h, 0..p, 0..n])
                .reshape([b, h, p, n]);
            let cd_c = cd
                .clone()
                .slice([0..b, ci..(ci + 1), 0..h])
                .reshape([b, h, 1, 1]);
            a_next = gp_c + a_next * cd_c;
        }

        d_sl_rev.reverse();
        Tensor::cat(d_sl_rev, 1).into_primitive().tensor()
    }

    fn rms_norm_fwd(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(x));
        let w_t = Tensor::<Self, 1>::from_primitive(TensorPrimitive::Float(weight));
        let [_, d] = x_t.dims();
        let mean_sq = x_t.clone().powf_scalar(2.0).mean_dim(1);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        (x_t * inv_rms * w_t.reshape([1, d]))
            .into_primitive()
            .tensor()
    }

    fn rms_norm_bwd_dx(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(x));
        let w_t = Tensor::<Self, 1>::from_primitive(TensorPrimitive::Float(weight));
        let go_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(grad_out));
        let [_, d] = x_t.dims();
        let w_row = w_t.reshape([1, d]);
        let mean_sq = x_t.clone().powf_scalar(2.0).mean_dim(1);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        let go_w = go_t * w_row;
        let dot_mean = (go_w.clone() * x_t.clone()).mean_dim(1);
        let inv_rms_3 = inv_rms.clone() * inv_rms.clone() * inv_rms.clone();
        (go_w * inv_rms - x_t * (dot_mean * inv_rms_3))
            .into_primitive()
            .tensor()
    }

    fn rms_norm_bwd_dw(
        x: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(x));
        let go_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(grad_out));
        let [_, d] = x_t.dims();
        let mean_sq = x_t.clone().powf_scalar(2.0).mean_dim(1);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        (go_t * x_t * inv_rms)
            .sum_dim(0)
            .reshape([d])
            .into_primitive()
            .tensor()
    }

    fn moe_tile_hist(topk_idx: IntTensor<Self>, n_experts: usize) -> IntTensor<Self> {
        let topk_t = Tensor::<Self, 2, Int>::from_primitive(topk_idx);
        let [n, k] = topk_t.dims();
        let device = topk_t.device();
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let topk_v: Vec<i64> = topk_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("topk_idx i64");
        let mut hist = vec![0i64; n_tiles * n_experts];
        for (slot, &e_raw) in topk_v.iter().enumerate() {
            let e = e_raw as usize;
            if e_raw >= 0 && e < n_experts {
                let tile = slot / 256;
                hist[tile * n_experts + e] += 1;
            }
        }
        Tensor::<Self, 2, Int>::from_data(TensorData::new(hist, [n_tiles, n_experts]), &device)
            .into_primitive()
    }

    fn moe_tile_scan(tile_hist: IntTensor<Self>) -> IntTensor<Self> {
        let hist_t = Tensor::<Self, 2, Int>::from_primitive(tile_hist);
        let [n_tiles, n_experts] = hist_t.dims();
        let device = hist_t.device();
        let hist_v: Vec<i64> = hist_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("tile_hist i64");
        let mut offsets = vec![0i64; (n_tiles + 1) * n_experts];
        for e in 0..n_experts {
            let mut acc = 0i64;
            for t in 0..n_tiles {
                offsets[t * n_experts + e] = acc;
                acc += hist_v[t * n_experts + e];
            }
            offsets[n_tiles * n_experts + e] = acc;
        }
        Tensor::<Self, 2, Int>::from_data(
            TensorData::new(offsets, [n_tiles + 1, n_experts]),
            &device,
        )
        .into_primitive()
    }

    fn moe_build_gather_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        let topk_t = Tensor::<Self, 2, Int>::from_primitive(topk_idx);
        let off_t = Tensor::<Self, 2, Int>::from_primitive(tile_offsets);
        let [n, k] = topk_t.dims();
        let device = topk_t.device();
        let topk_v: Vec<i64> = topk_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("topk_idx i64");
        let off_v: Vec<i64> = off_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("tile_offsets i64");
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let mut gather = vec![-1i64; n_experts * capacity];
        for tile in 0..n_tiles {
            let start = tile * 256;
            let end = (start + 256).min(m);
            let mut pos: Vec<usize> = (0..n_experts)
                .map(|e| off_v[tile * n_experts + e] as usize)
                .collect();
            for (slot, &e_raw) in topk_v.iter().enumerate().take(end).skip(start) {
                if e_raw >= 0 && (e_raw as usize) < n_experts {
                    let e = e_raw as usize;
                    let p = pos[e];
                    if p < capacity {
                        gather[e * capacity + p] = (slot / k) as i64;
                    }
                    pos[e] = p + 1;
                }
            }
        }
        Tensor::<Self, 1, Int>::from_data(TensorData::new(gather, [n_experts * capacity]), &device)
            .into_primitive()
    }

    fn moe_build_gather_k(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        let topk_t = Tensor::<Self, 2, Int>::from_primitive(topk_idx);
        let off_t = Tensor::<Self, 2, Int>::from_primitive(tile_offsets);
        let [n, k] = topk_t.dims();
        let device = topk_t.device();
        let topk_v: Vec<i64> = topk_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("topk_idx i64");
        let off_v: Vec<i64> = off_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("tile_offsets i64");
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let mut gather_k = vec![-1i64; n_experts * capacity];
        for tile in 0..n_tiles {
            let start = tile * 256;
            let end = (start + 256).min(m);
            let mut pos: Vec<usize> = (0..n_experts)
                .map(|e| off_v[tile * n_experts + e] as usize)
                .collect();
            for (slot, &e_raw) in topk_v.iter().enumerate().take(end).skip(start) {
                if e_raw >= 0 && (e_raw as usize) < n_experts {
                    let e = e_raw as usize;
                    let p = pos[e];
                    if p < capacity {
                        gather_k[e * capacity + p] = (slot % k) as i64;
                    }
                    pos[e] = p + 1;
                }
            }
        }
        Tensor::<Self, 1, Int>::from_data(
            TensorData::new(gather_k, [n_experts * capacity]),
            &device,
        )
        .into_primitive()
    }

    fn moe_build_scatter_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        let topk_t = Tensor::<Self, 2, Int>::from_primitive(topk_idx);
        let off_t = Tensor::<Self, 2, Int>::from_primitive(tile_offsets);
        let [n, k] = topk_t.dims();
        let device = topk_t.device();
        let topk_v: Vec<i64> = topk_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("topk_idx i64");
        let off_v: Vec<i64> = off_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("tile_offsets i64");
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let mut scatter = vec![-1i64; m];
        for tile in 0..n_tiles {
            let start = tile * 256;
            let end = (start + 256).min(m);
            let mut pos: Vec<usize> = (0..n_experts)
                .map(|e| off_v[tile * n_experts + e] as usize)
                .collect();
            for (slot, &e_raw) in topk_v.iter().enumerate().take(end).skip(start) {
                if e_raw >= 0 && (e_raw as usize) < n_experts {
                    let e = e_raw as usize;
                    let p = pos[e];
                    if p < capacity {
                        scatter[slot] = (e * capacity + p) as i64;
                    }
                    pos[e] = p + 1;
                }
            }
        }
        Tensor::<Self, 2, Int>::from_data(TensorData::new(scatter, [n, k]), &device)
            .into_primitive()
    }

    fn moe_permute_fwd(
        x: FloatTensor<Self>,
        gather_idx: IntTensor<Self>,
        _scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let x_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(x));
        let g_t = Tensor::<Self, 1, Int>::from_primitive(gather_idx);
        let [_n, d] = x_t.dims();
        let [s] = g_t.dims();
        let device = x_t.device();
        let x_v: Vec<f32> = x_t.into_data().to_vec::<f32>().expect("x f32");
        let g_v: Vec<i64> = g_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("gather_idx i64");
        let mut out = vec![0.0f32; s * d];
        for (slot, &tok) in g_v.iter().enumerate() {
            if tok >= 0 {
                let src = (tok as usize) * d;
                let dst = slot * d;
                out[dst..dst + d].copy_from_slice(&x_v[src..src + d]);
            }
        }
        Tensor::<Self, 2>::from_data(TensorData::new(out, [s, d]), &device)
            .into_primitive()
            .tensor()
    }

    fn moe_permute_bwd_dx(
        dy_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let dy_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(dy_perm));
        let sc_t = Tensor::<Self, 2, Int>::from_primitive(scatter_idx);
        let [_s, d] = dy_t.dims();
        let [n, k] = sc_t.dims();
        let device = dy_t.device();
        let dy_v: Vec<f32> = dy_t.into_data().to_vec::<f32>().expect("dy_perm f32");
        let sc_v: Vec<i64> = sc_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("scatter_idx i64");
        let mut dx = vec![0.0f32; n * d];
        for t in 0..n {
            for k_i in 0..k {
                let slot = sc_v[t * k + k_i];
                if slot >= 0 {
                    let src = (slot as usize) * d;
                    let dst = t * d;
                    for c in 0..d {
                        dx[dst + c] += dy_v[src + c];
                    }
                }
            }
        }
        Tensor::<Self, 2>::from_data(TensorData::new(dx, [n, d]), &device)
            .into_primitive()
            .tensor()
    }

    fn moe_unpermute_combine_fwd(
        y_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
        _gather_idx: IntTensor<Self>,
        _gather_k: IntTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let y_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(y_perm));
        let sc_t = Tensor::<Self, 2, Int>::from_primitive(scatter_idx);
        let w_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(weights));
        let [_s, d] = y_t.dims();
        let [n, k] = sc_t.dims();
        let device = y_t.device();
        let y_v: Vec<f32> = y_t.into_data().to_vec::<f32>().expect("y_perm f32");
        let sc_v: Vec<i64> = sc_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("scatter_idx i64");
        let w_v: Vec<f32> = w_t.into_data().to_vec::<f32>().expect("weights f32");
        let mut out = vec![0.0f32; n * d];
        for t in 0..n {
            for k_i in 0..k {
                let slot = sc_v[t * k + k_i];
                if slot >= 0 {
                    let w = w_v[t * k + k_i];
                    let src = (slot as usize) * d;
                    let dst = t * d;
                    for c in 0..d {
                        out[dst + c] += w * y_v[src + c];
                    }
                }
            }
        }
        Tensor::<Self, 2>::from_data(TensorData::new(out, [n, d]), &device)
            .into_primitive()
            .tensor()
    }

    fn moe_unpermute_combine_bwd_dy(
        d_out: FloatTensor<Self>,
        gather_idx: IntTensor<Self>,
        gather_k: IntTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let go_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(d_out));
        let gi_t = Tensor::<Self, 1, Int>::from_primitive(gather_idx);
        let gk_t = Tensor::<Self, 1, Int>::from_primitive(gather_k);
        let w_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(weights));
        let [_n, d] = go_t.dims();
        let [s] = gi_t.dims();
        let [_nw, k] = w_t.dims();
        let device = go_t.device();
        let go_v: Vec<f32> = go_t.into_data().to_vec::<f32>().expect("d_out f32");
        let gi_v: Vec<i64> = gi_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("gather_idx i64");
        let gk_v: Vec<i64> = gk_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("gather_k i64");
        let w_v: Vec<f32> = w_t.into_data().to_vec::<f32>().expect("weights f32");
        let mut dy = vec![0.0f32; s * d];
        for slot in 0..s {
            let tok = gi_v[slot];
            let k_i = gk_v[slot];
            if tok >= 0 && k_i >= 0 {
                let w = w_v[(tok as usize) * k + (k_i as usize)];
                let src = (tok as usize) * d;
                let dst = slot * d;
                for c in 0..d {
                    dy[dst + c] = go_v[src + c] * w;
                }
            }
        }
        Tensor::<Self, 2>::from_data(TensorData::new(dy, [s, d]), &device)
            .into_primitive()
            .tensor()
    }

    fn moe_unpermute_combine_bwd_dw(
        d_out: FloatTensor<Self>,
        y_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let go_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(d_out));
        let y_t = Tensor::<Self, 2>::from_primitive(TensorPrimitive::Float(y_perm));
        let sc_t = Tensor::<Self, 2, Int>::from_primitive(scatter_idx);
        let [_n, d] = go_t.dims();
        let [n, k] = sc_t.dims();
        let device = go_t.device();
        let go_v: Vec<f32> = go_t.into_data().to_vec::<f32>().expect("d_out f32");
        let y_v: Vec<f32> = y_t.into_data().to_vec::<f32>().expect("y_perm f32");
        let sc_v: Vec<i64> = sc_t
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("scatter_idx i64");
        let mut dw = vec![0.0f32; n * k];
        for t in 0..n {
            for k_i in 0..k {
                let slot = sc_v[t * k + k_i];
                if slot >= 0 {
                    let mut acc = 0.0f32;
                    let g_off = t * d;
                    let y_off = (slot as usize) * d;
                    for c in 0..d {
                        acc += go_v[g_off + c] * y_v[y_off + c];
                    }
                    dw[t * k + k_i] = acc;
                }
            }
        }
        Tensor::<Self, 2>::from_data(TensorData::new(dw, [n, k]), &device)
            .into_primitive()
            .tensor()
    }
}

impl<B: GorgonKernelBackend, C: CheckpointStrategy> GorgonKernelBackend for Autodiff<B, C> {
    fn causal_conv1d_silu_fwd(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct CausalConv1dSiluBackward;

        impl<B: GorgonKernelBackend> Backward<B, 3> for CausalConv1dSiluBackward {
            type State = (
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_w, node_b] = ops.parents;
                let grad_out = grads.consume::<B>(&ops.node);
                let (x_p, w_p, b_p) = ops.state;
                let d_pre_p =
                    B::causal_conv1d_silu_bwd_pre(x_p.clone(), w_p.clone(), b_p, grad_out);
                if let Some(node) = node_x {
                    let dx = B::causal_conv1d_silu_bwd_x(d_pre_p.clone(), w_p.clone());
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_b {
                    let db = B::causal_conv1d_silu_bwd_db(d_pre_p.clone());
                    grads.register::<B>(node.id, db);
                }
                if let Some(node) = node_w {
                    let w_t = Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(w_p));
                    let [_, _, k] = w_t.dims();
                    let dw = B::causal_conv1d_silu_bwd_dw(x_p, d_pre_p, k);
                    grads.register::<B>(node.id, dw);
                }
            }
        }

        match CausalConv1dSiluBackward
            .prepare::<C>([x.node.clone(), weight.node.clone(), bias.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let state = (
                    x.primitive.clone(),
                    weight.primitive.clone(),
                    bias.primitive.clone(),
                );
                let out = B::causal_conv1d_silu_fwd(x.primitive, weight.primitive, bias.primitive);
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::causal_conv1d_silu_fwd(x.primitive, weight.primitive, bias.primitive);
                prep.finish(out)
            }
        }
    }

    fn causal_conv1d_silu_bwd_pre(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _bias: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of causal_conv1d_silu is not supported")
    }

    fn causal_conv1d_silu_bwd_x(
        _d_pre: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of causal_conv1d_silu is not supported")
    }

    fn causal_conv1d_silu_bwd_dw(
        _x: FloatTensor<Self>,
        _d_pre: FloatTensor<Self>,
        _k_size: usize,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of causal_conv1d_silu is not supported")
    }

    fn causal_conv1d_silu_bwd_db(_d_pre: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("second-order differentiation of causal_conv1d_silu is not supported")
    }

    fn ssd_prefix_sum_fwd(g: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct SsdPrefixSumBackward;

        impl<B: GorgonKernelBackend> Backward<B, 1> for SsdPrefixSumBackward {
            type State = ();

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                burn_autodiff::ops::unary::<B, _>(ops.parents, ops.node, grads, |grad| {
                    B::ssd_prefix_sum_bwd(grad)
                });
            }
        }

        SsdPrefixSumBackward
            .prepare::<C>([g.node.clone()])
            .compute_bound()
            .stateless(B::ssd_prefix_sum_fwd(g.primitive))
    }

    fn ssd_prefix_sum_bwd(_grad_cs: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("second-order differentiation of ssd_prefix_sum is not supported")
    }

    fn ssd_lmask_fwd(cs: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct SsdLmaskBackward;

        impl<B: GorgonKernelBackend> Backward<B, 1> for SsdLmaskBackward {
            type State = (B::FloatTensorPrimitive, B::FloatTensorPrimitive);

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let (cs_p, lmask_p) = ops.state;
                burn_autodiff::ops::unary::<B, _>(ops.parents, ops.node, grads, |grad| {
                    B::ssd_lmask_bwd(cs_p, lmask_p, grad)
                });
            }
        }

        match SsdLmaskBackward
            .prepare::<C>([cs.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let out = B::ssd_lmask_fwd(cs.primitive.clone());
                let state = (cs.primitive, out.clone());
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::ssd_lmask_fwd(cs.primitive)),
        }
    }

    fn ssd_lmask_bwd(
        _cs: FloatTensor<Self>,
        _lmask: FloatTensor<Self>,
        _grad_lmask: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of ssd_lmask is not supported")
    }

    fn ssd_state_pass_fwd(
        s_local: FloatTensor<Self>,
        chunk_decay: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct SsdStatePassBackward;

        impl<B: GorgonKernelBackend> Backward<B, 2> for SsdStatePassBackward {
            type State = (B::FloatTensorPrimitive, B::FloatTensorPrimitive);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let [node_sl, node_cd] = ops.parents;
                let grad_out = grads.consume::<B>(&ops.node);
                let (prev_p, cd_p) = ops.state;
                let d_sl = B::ssd_state_pass_bwd_s(cd_p, grad_out);
                if let Some(node) = node_cd {
                    let ps_t = Tensor::<B, 5>::from_primitive(TensorPrimitive::Float(prev_p));
                    let dsl_t =
                        Tensor::<B, 5>::from_primitive(TensorPrimitive::Float(d_sl.clone()));
                    let [b, c, h, p, n] = ps_t.dims();
                    let d_cd = (dsl_t * ps_t)
                        .reshape([b, c, h, p * n])
                        .sum_dim(3)
                        .reshape([b, c, h])
                        .into_primitive()
                        .tensor();
                    grads.register::<B>(node.id, d_cd);
                }
                if let Some(node) = node_sl {
                    grads.register::<B>(node.id, d_sl);
                }
            }
        }

        match SsdStatePassBackward
            .prepare::<C>([s_local.node.clone(), chunk_decay.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let out = B::ssd_state_pass_fwd(s_local.primitive, chunk_decay.primitive.clone());
                let state = (out.clone(), chunk_decay.primitive);
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::ssd_state_pass_fwd(s_local.primitive, chunk_decay.primitive);
                prep.finish(out)
            }
        }
    }

    fn ssd_state_pass_bwd_s(
        _chunk_decay: FloatTensor<Self>,
        _grad_prev_states: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of ssd_state_pass is not supported")
    }

    fn rms_norm_fwd(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct RmsNormBackward {
            eps: f32,
        }

        impl<B: GorgonKernelBackend> Backward<B, 2> for RmsNormBackward {
            type State = (B::FloatTensorPrimitive, B::FloatTensorPrimitive);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_w] = ops.parents;
                let grad_out = grads.consume::<B>(&ops.node);
                let (x_p, w_p) = ops.state;
                if let Some(node) = node_x {
                    let dx = B::rms_norm_bwd_dx(x_p.clone(), w_p, grad_out.clone(), self.eps);
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_w {
                    let dw = B::rms_norm_bwd_dw(x_p, grad_out, self.eps);
                    grads.register::<B>(node.id, dw);
                }
            }
        }

        let bwd = RmsNormBackward { eps };
        match bwd
            .prepare::<C>([x.node.clone(), weight.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let state = (x.primitive.clone(), weight.primitive.clone());
                let out = B::rms_norm_fwd(x.primitive, weight.primitive, eps);
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::rms_norm_fwd(x.primitive, weight.primitive, eps);
                prep.finish(out)
            }
        }
    }

    fn rms_norm_bwd_dx(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
        _eps: f32,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of rms_norm is not supported")
    }

    fn rms_norm_bwd_dw(
        _x: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
        _eps: f32,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of rms_norm is not supported")
    }

    fn moe_tile_hist(topk_idx: IntTensor<Self>, n_experts: usize) -> IntTensor<Self> {
        B::moe_tile_hist(topk_idx, n_experts)
    }

    fn moe_tile_scan(tile_hist: IntTensor<Self>) -> IntTensor<Self> {
        B::moe_tile_scan(tile_hist)
    }

    fn moe_build_gather_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        B::moe_build_gather_idx(topk_idx, tile_offsets, n_experts, capacity)
    }

    fn moe_build_gather_k(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        B::moe_build_gather_k(topk_idx, tile_offsets, n_experts, capacity)
    }

    fn moe_build_scatter_idx(
        topk_idx: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        n_experts: usize,
        capacity: usize,
    ) -> IntTensor<Self> {
        B::moe_build_scatter_idx(topk_idx, tile_offsets, n_experts, capacity)
    }

    fn moe_permute_fwd(
        x: FloatTensor<Self>,
        gather_idx: IntTensor<Self>,
        scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct MoePermuteBackward;

        impl<B: GorgonKernelBackend> Backward<B, 1> for MoePermuteBackward {
            type State = B::IntTensorPrimitive;

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let [node_x] = ops.parents;
                let grad_out = grads.consume::<B>(&ops.node);
                let scatter_idx = ops.state;
                if let Some(node) = node_x {
                    let dx = B::moe_permute_bwd_dx(grad_out, scatter_idx);
                    grads.register::<B>(node.id, dx);
                }
            }
        }

        match MoePermuteBackward
            .prepare::<C>([x.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let state = scatter_idx.clone();
                let out = B::moe_permute_fwd(x.primitive, gather_idx, scatter_idx);
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::moe_permute_fwd(x.primitive, gather_idx, scatter_idx);
                prep.finish(out)
            }
        }
    }

    fn moe_permute_bwd_dx(
        _dy_perm: FloatTensor<Self>,
        _scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of moe_permute is not supported")
    }

    fn moe_unpermute_combine_fwd(
        y_perm: FloatTensor<Self>,
        scatter_idx: IntTensor<Self>,
        gather_idx: IntTensor<Self>,
        gather_k: IntTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct MoeUnpermuteCombineBackward;

        impl<B: GorgonKernelBackend> Backward<B, 2> for MoeUnpermuteCombineBackward {
            type State = (
                B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,
                B::IntTensorPrimitive,
                B::IntTensorPrimitive,
                B::IntTensorPrimitive,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let [node_y, node_w] = ops.parents;
                let grad_out = grads.consume::<B>(&ops.node);
                let (y_perm_p, weights_p, scatter_idx, gather_idx, gather_k) = ops.state;
                if let Some(node) = node_y {
                    let dy = B::moe_unpermute_combine_bwd_dy(
                        grad_out.clone(),
                        gather_idx,
                        gather_k,
                        weights_p,
                    );
                    grads.register::<B>(node.id, dy);
                }
                if let Some(node) = node_w {
                    let dw = B::moe_unpermute_combine_bwd_dw(grad_out, y_perm_p, scatter_idx);
                    grads.register::<B>(node.id, dw);
                }
            }
        }

        match MoeUnpermuteCombineBackward
            .prepare::<C>([y_perm.node.clone(), weights.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let state = (
                    y_perm.primitive.clone(),
                    weights.primitive.clone(),
                    scatter_idx.clone(),
                    gather_idx.clone(),
                    gather_k.clone(),
                );
                let out = B::moe_unpermute_combine_fwd(
                    y_perm.primitive,
                    scatter_idx,
                    gather_idx,
                    gather_k,
                    weights.primitive,
                );
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::moe_unpermute_combine_fwd(
                    y_perm.primitive,
                    scatter_idx,
                    gather_idx,
                    gather_k,
                    weights.primitive,
                );
                prep.finish(out)
            }
        }
    }

    fn moe_unpermute_combine_bwd_dy(
        _d_out: FloatTensor<Self>,
        _gather_idx: IntTensor<Self>,
        _gather_k: IntTensor<Self>,
        _weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of moe_unpermute_combine is not supported")
    }

    fn moe_unpermute_combine_bwd_dw(
        _d_out: FloatTensor<Self>,
        _y_perm: FloatTensor<Self>,
        _scatter_idx: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("second-order differentiation of moe_unpermute_combine is not supported")
    }
}

#[cfg(any(feature = "metal", feature = "cuda"))]
mod cube_impl {
    use std::marker::PhantomData;

    use burn::tensor::ops::{FloatTensor, IntTensor};
    use burn::tensor::{Shape, TensorMetadata};
    use burn_cubecl::kernel::into_contiguous;
    use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::{BoolElement, CubeBackend, CubeRuntime, FloatElement, IntElement};
    use burn_fusion::stream::{Operation, OperationStreams};
    use burn_fusion::{Fusion, FusionBackend};
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};
    use cubecl::prelude::*;

    use super::GorgonKernelBackend;

    /// Fused causal depthwise 1D conv + bias + SiLU forward kernel on `(B, L, C)` (supports strided `x` without copying).
    #[cube(launch)]
    fn causal_conv1d_silu_fwd_kernel<F: Float>(
        x: &Tensor<F>,
        weight: &Tensor<F>,
        bias: &Tensor<F>,
        output: &mut Tensor<F>,
        #[comptime] seq_len: u32,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= output.len() {
            terminate!();
        }
        let c_u = channels as usize;
        let l_u = seq_len as usize;
        let k_u = k_size as usize;

        let c = idx % c_u;
        let bl = idx / c_u;
        let t = bl % l_u;
        let b = bl / l_u;

        let sx0 = x.stride(0);
        let sx1 = x.stride(1);
        let sx2 = x.stride(2);

        let mut acc = f32::cast_from(bias[c]);
        let base_w = c * k_u;
        let base_b = b * sx0 + c * sx2;

        #[unroll]
        for tap in 0..k_u {
            let lag = (k_u - 1) - tap;
            if t >= lag {
                let x_idx = base_b + (t - lag) * sx1;
                acc += f32::cast_from(x[x_idx]) * f32::cast_from(weight[base_w + tap]);
            }
        }

        let sig = 1.0_f32 / (1.0_f32 + f32::exp(-acc));
        output[idx] = F::cast_from(acc * sig);
    }

    /// Computes `d_pre[b, t, c] = grad_out[b, t, c] * d_silu(pre[b, t, c])` in one coalesced pass (supports strided `x`).
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_pre_kernel<F: Float>(
        x: &Tensor<F>,
        weight: &Tensor<F>,
        bias: &Tensor<F>,
        grad_out: &Tensor<F>,
        d_pre: &mut Tensor<F>,
        #[comptime] seq_len: u32,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= d_pre.len() {
            terminate!();
        }
        let c_u = channels as usize;
        let l_u = seq_len as usize;
        let k_u = k_size as usize;

        let c = idx % c_u;
        let bl = idx / c_u;
        let t = bl % l_u;
        let b = bl / l_u;

        let sx0 = x.stride(0);
        let sx1 = x.stride(1);
        let sx2 = x.stride(2);

        let mut pre = f32::cast_from(bias[c]);
        let base_w = c * k_u;
        let base_b = b * sx0 + c * sx2;

        #[unroll]
        for tap in 0..k_u {
            let lag = (k_u - 1) - tap;
            if t >= lag {
                let x_idx = base_b + (t - lag) * sx1;
                pre += f32::cast_from(x[x_idx]) * f32::cast_from(weight[base_w + tap]);
            }
        }

        let sig = 1.0_f32 / (1.0_f32 + f32::exp(-pre));
        let d_silu = sig * (1.0_f32 + pre * (1.0_f32 - sig));
        d_pre[idx] = F::cast_from(f32::cast_from(grad_out[idx]) * d_silu);
    }

    /// Computes `dx[b, t, c] = sum_{lag=0..K} d_pre[b, t + lag, c] * weight[c, 0, K - 1 - lag]`.
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_x_kernel<F: Float>(
        d_pre: &Tensor<F>,
        weight: &Tensor<F>,
        dx: &mut Tensor<F>,
        #[comptime] seq_len: u32,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= dx.len() {
            terminate!();
        }
        let c_u = channels as usize;
        let l_u = seq_len as usize;
        let k_u = k_size as usize;

        let c = idx % c_u;
        let bl = idx / c_u;
        let t = bl % l_u;
        let b = bl / l_u;

        let mut acc = 0.0_f32;
        let base_w = c * k_u;
        let base_b = b * l_u * c_u;

        #[unroll]
        for tap in 0..k_u {
            let lag = (k_u - 1) - tap;
            let t_out = t + lag;
            if t_out < l_u {
                let dp_idx = base_b + t_out * c_u + c;
                acc += f32::cast_from(d_pre[dp_idx]) * f32::cast_from(weight[base_w + tap]);
            }
        }
        dx[idx] = F::cast_from(acc);
    }

    /// Fold a 1D workgroup count into `(gx, gy, 1)` with `gx <= 65_535` to stay within
    /// WGPU/Metal's `max_compute_workgroups_per_dimension` limit while guaranteeing `>= 1`.
    fn cube_count_folded(cubes: usize) -> CubeCount {
        const MAX_DIM: usize = 65_535;
        let c = cubes.max(1);
        if c <= MAX_DIM {
            CubeCount::Static(c as u32, 1, 1)
        } else {
            let gy = c.div_ceil(MAX_DIM);
            let gx = c.div_ceil(gy);
            CubeCount::Static(gx as u32, gy as u32, 1)
        }
    }

    fn cube_conv1d_silu_fwd<R: CubeRuntime>(
        x: CubeTensor<R>,
        weight: CubeTensor<R>,
        bias: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let weight = into_contiguous(weight);
        let bias = into_contiguous(bias);

        let [b, l, c] = x.shape().dims::<3>();
        let [_cw, _one, k] = weight.shape().dims::<3>();
        let total = b * l * c;
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;

        let output = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([b, l, c]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cube_count = cube_count_folded(total.div_ceil(256));

        causal_conv1d_silu_fwd_kernel::launch::<R>(
            &client,
            cube_count,
            cube_dim,
            x.into_tensor_arg(),
            weight.into_tensor_arg(),
            bias.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            l as u32,
            c as u32,
            k as u32,
            dtype.into(),
        );

        output
    }

    fn cube_conv1d_silu_bwd_pre<R: CubeRuntime>(
        x: CubeTensor<R>,
        weight: CubeTensor<R>,
        bias: CubeTensor<R>,
        grad_out: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let weight = into_contiguous(weight);
        let bias = into_contiguous(bias);
        let grad_out = into_contiguous(grad_out);

        let [b, l, c] = x.shape().dims::<3>();
        let [_cw, _one, k] = weight.shape().dims::<3>();
        let total = b * l * c;
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;

        let d_pre = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([b, l, c]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cube_count = cube_count_folded(total.div_ceil(256));

        causal_conv1d_silu_bwd_pre_kernel::launch::<R>(
            &client,
            cube_count,
            cube_dim,
            x.into_tensor_arg(),
            weight.into_tensor_arg(),
            bias.into_tensor_arg(),
            grad_out.into_tensor_arg(),
            d_pre.clone().into_tensor_arg(),
            l as u32,
            c as u32,
            k as u32,
            dtype.into(),
        );

        d_pre
    }

    fn cube_conv1d_silu_bwd_x<R: CubeRuntime>(
        d_pre: CubeTensor<R>,
        weight: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let d_pre = into_contiguous(d_pre);
        let weight = into_contiguous(weight);

        let [b, l, c] = d_pre.shape().dims::<3>();
        let [_cw, _one, k] = weight.shape().dims::<3>();
        let total = b * l * c;
        let client = d_pre.client.clone();
        let device = d_pre.device.clone();
        let dtype = d_pre.dtype;

        let dx = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([b, l, c]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cube_count = cube_count_folded(total.div_ceil(256));

        causal_conv1d_silu_bwd_x_kernel::launch::<R>(
            &client,
            cube_count,
            cube_dim,
            d_pre.into_tensor_arg(),
            weight.into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            l as u32,
            c as u32,
            k as u32,
            dtype.into(),
        );

        dx
    }

    /// Stage 1 of coalesced `causal_conv1d_silu` weight gradient: 1 thread per `(ch, split, tap)`.
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_dw_partial_kernel<F: Float>(
        x: &Tensor<F>,
        d_pre: &Tensor<F>,
        partials: &mut Tensor<f32>,
        #[comptime] total_rows: u32,
        #[comptime] seq_len: u32,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
        #[comptime] rows_per_split: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let ch = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
        let c_u = channels as usize;
        if ch >= c_u {
            terminate!();
        }
        let s = CUBE_POS_Y as usize;
        let tap = CUBE_POS_Z as usize;
        let k_u = k_size as usize;
        let l_u = seq_len as usize;
        let rows_u = total_rows as usize;
        let rps = rows_per_split as usize;
        let lag = (k_u - 1) - tap;

        let r_start = s * rps;
        let r_end = select(r_start + rps < rows_u, r_start + rps, rows_u);

        let mut acc = 0.0_f32;
        for row in r_start..r_end {
            let t = row % l_u;
            if t >= lag {
                let dp = f32::cast_from(d_pre[row * c_u + ch]);
                let xv = f32::cast_from(x[(row - lag) * c_u + ch]);
                acc += dp * xv;
            }
        }
        partials[(s * k_u + tap) * c_u + ch] = acc;
    }

    /// Stage 2 of `causal_conv1d_silu` weight gradient: sums `n_splits` partials into `dw: (C, 1, K)`.
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_dw_finalize_kernel<F: Float>(
        partials: &Tensor<f32>,
        dw: &mut Tensor<F>,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
        #[comptime] n_splits: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        let c_u = channels as usize;
        let k_u = k_size as usize;
        if idx >= c_u * k_u {
            terminate!();
        }
        let ch = idx / k_u;
        let tap = idx % k_u;
        let ns = n_splits as usize;
        let mut acc = 0.0_f32;
        for s in 0..ns {
            acc += partials[(s * k_u + tap) * c_u + ch];
        }
        dw[idx] = F::cast_from(acc);
    }

    /// Stage 1 of coalesced `causal_conv1d_silu` bias gradient: 1 thread per `(ch, split)`.
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_db_partial_kernel<F: Float>(
        d_pre: &Tensor<F>,
        partials: &mut Tensor<f32>,
        #[comptime] total_rows: u32,
        #[comptime] channels: u32,
        #[comptime] rows_per_split: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let ch = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
        let c_u = channels as usize;
        if ch >= c_u {
            terminate!();
        }
        let s = CUBE_POS_Y as usize;
        let rows_u = total_rows as usize;
        let rps = rows_per_split as usize;
        let r_start = s * rps;
        let r_end = select(r_start + rps < rows_u, r_start + rps, rows_u);

        let mut acc = 0.0_f32;
        for row in r_start..r_end {
            acc += f32::cast_from(d_pre[row * c_u + ch]);
        }
        partials[s * c_u + ch] = acc;
    }

    /// Stage 2 of `causal_conv1d_silu` bias gradient: sums `n_splits` partials into `db: (C,)`.
    #[cube(launch)]
    fn causal_conv1d_silu_bwd_db_finalize_kernel<F: Float>(
        partials: &Tensor<f32>,
        db: &mut Tensor<F>,
        #[comptime] channels: u32,
        #[comptime] n_splits: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let ch = ABSOLUTE_POS;
        let c_u = channels as usize;
        if ch >= c_u {
            terminate!();
        }
        let ns = n_splits as usize;
        let mut acc = 0.0_f32;
        for s in 0..ns {
            acc += partials[s * c_u + ch];
        }
        db[ch] = F::cast_from(acc);
    }

    fn cube_conv1d_silu_bwd_dw<R: CubeRuntime>(
        x: CubeTensor<R>,
        d_pre: CubeTensor<R>,
        k_size: usize,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let d_pre = into_contiguous(d_pre);
        let [b, l, c] = x.shape().dims::<3>();
        let total_rows = b * l;
        let n_splits = total_rows.clamp(1, 64);
        let rows_per_split = total_rows.div_ceil(n_splits);
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;

        let partials = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device.clone(),
            Shape::new([n_splits * k_size, c]),
            burn::tensor::DType::F32,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cubes_c = (c as u32).div_ceil(256).max(1);
        causal_conv1d_silu_bwd_dw_partial_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_c, n_splits as u32, k_size as u32),
            cube_dim,
            x.into_tensor_arg(),
            d_pre.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            total_rows as u32,
            l as u32,
            c as u32,
            k_size as u32,
            rows_per_split as u32,
            dtype.into(),
        );

        let dw = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([c, 1, k_size]),
            dtype,
        );
        let cubes_fin = ((c * k_size) as u32).div_ceil(256).max(1);
        causal_conv1d_silu_bwd_dw_finalize_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_fin, 1, 1),
            cube_dim,
            partials.into_tensor_arg(),
            dw.clone().into_tensor_arg(),
            c as u32,
            k_size as u32,
            n_splits as u32,
            dtype.into(),
        );
        dw
    }

    fn cube_conv1d_silu_bwd_db<R: CubeRuntime>(d_pre: CubeTensor<R>) -> CubeTensor<R> {
        let d_pre = into_contiguous(d_pre);
        let [b, l, c] = d_pre.shape().dims::<3>();
        let total_rows = b * l;
        let n_splits = total_rows.clamp(1, 64);
        let rows_per_split = total_rows.div_ceil(n_splits);
        let client = d_pre.client.clone();
        let device = d_pre.device.clone();
        let dtype = d_pre.dtype;

        let partials = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device.clone(),
            Shape::new([n_splits, c]),
            burn::tensor::DType::F32,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cubes_c = (c as u32).div_ceil(256).max(1);
        causal_conv1d_silu_bwd_db_partial_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_c, n_splits as u32, 1),
            cube_dim,
            d_pre.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            total_rows as u32,
            c as u32,
            rows_per_split as u32,
            dtype.into(),
        );

        let db = empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([c]), dtype);
        causal_conv1d_silu_bwd_db_finalize_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_c, 1, 1),
            cube_dim,
            partials.into_tensor_arg(),
            db.clone().into_tensor_arg(),
            c as u32,
            n_splits as u32,
            dtype.into(),
        );
        db
    }

    /// Inclusive prefix sum along the last dimension of `g: (BC, H, Q)` (supports strided `swap_dims` views).
    #[cube(launch)]
    fn ssd_prefix_sum_fwd_kernel<F: Float>(
        g: &Tensor<F>,
        cs: &mut Tensor<F>,
        #[comptime] h_size: u32,
        #[comptime] q_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let bh = ABSOLUTE_POS;
        let h_u = h_size as usize;
        let q_u = q_size as usize;
        if bh * q_u >= cs.len() {
            terminate!();
        }
        let bc_i = bh / h_u;
        let h_i = bh % h_u;
        let g_base = bc_i * g.stride(0) + h_i * g.stride(1);
        let g_sq = g.stride(2);
        let cs_base = bh * q_u;
        let mut acc = 0.0_f32;
        for t in 0..q_u {
            acc += f32::cast_from(g[g_base + t * g_sq]);
            cs[cs_base + t] = F::cast_from(acc);
        }
    }

    /// Reverse suffix sum backward along the last dimension of `grad_cs: (BC, H, Q)`.
    #[cube(launch)]
    fn ssd_prefix_sum_bwd_kernel<F: Float>(
        grad_cs: &Tensor<F>,
        grad_g: &mut Tensor<F>,
        #[comptime] q_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let bh = ABSOLUTE_POS;
        let q_u = q_size as usize;
        if bh * q_u >= grad_g.len() {
            terminate!();
        }
        let base = bh * q_u;
        let mut acc = 0.0_f32;
        for rev in 0..q_u {
            let t = (q_u - 1) - rev;
            acc += f32::cast_from(grad_cs[base + t]);
            grad_g[base + t] = F::cast_from(acc);
        }
    }

    /// Lower-triangular SSD decay mask `lmask[bh, i, j] = (j <= i) ? exp(min(cs[i] - cs[j], 0)) : 0`.
    #[cube(launch)]
    fn ssd_lmask_fwd_kernel<F: Float>(
        cs: &Tensor<F>,
        lmask: &mut Tensor<F>,
        #[comptime] q_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= lmask.len() {
            terminate!();
        }
        let q_u = q_size as usize;
        let qq = q_u * q_u;
        let bh = idx / qq;
        let rem = idx % qq;
        let i = rem / q_u;
        let j = rem % q_u;

        if j <= i {
            let base = bh * q_u;
            let diff = f32::cast_from(cs[base + i]) - f32::cast_from(cs[base + j]);
            let clamped = select(diff < 0.0_f32, diff, 0.0_f32);
            lmask[idx] = F::cast_from(f32::exp(clamped));
        } else {
            lmask[idx] = F::cast_from(0.0_f32);
        }
    }

    /// Backward pass for `ssd_lmask_fwd`: 1 thread per `(bh, k)` computing
    /// `grad_cs[bh, k] = sum_{j < k} d_diff[k, j] - sum_{i > k} d_diff[i, k]`.
    #[cube(launch)]
    fn ssd_lmask_bwd_kernel<F: Float>(
        cs: &Tensor<F>,
        lmask: &Tensor<F>,
        grad_lmask: &Tensor<F>,
        grad_cs: &mut Tensor<F>,
        #[comptime] q_size: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= grad_cs.len() {
            terminate!();
        }
        let q_u = q_size as usize;
        let bh = idx / q_u;
        let k = idx % q_u;
        let cs_base = bh * q_u;
        let lm_base = bh * q_u * q_u;
        let cs_k = f32::cast_from(cs[cs_base + k]);

        let mut acc = 0.0_f32;
        // Row k: j in 0..k (since j == k cancels between row and col)
        let row_base = lm_base + k * q_u;
        for j in 0..k {
            let diff = cs_k - f32::cast_from(cs[cs_base + j]);
            if diff <= 0.0_f32 {
                acc +=
                    f32::cast_from(grad_lmask[row_base + j]) * f32::cast_from(lmask[row_base + j]);
            }
        }
        // Col k: i in (k + 1)..q_u
        for i in (k + 1)..q_u {
            let diff = f32::cast_from(cs[cs_base + i]) - cs_k;
            if diff <= 0.0_f32 {
                let off = lm_base + i * q_u + k;
                acc -= f32::cast_from(grad_lmask[off]) * f32::cast_from(lmask[off]);
            }
        }
        grad_cs[idx] = F::cast_from(acc);
    }

    fn cube_ssd_prefix_sum_fwd<R: CubeRuntime>(g: CubeTensor<R>) -> CubeTensor<R> {
        let g = into_contiguous(g);
        let [bc, h, q] = g.shape().dims::<3>();
        let bh = bc * h;
        let client = g.client.clone();
        let device = g.device.clone();
        let dtype = g.dtype;
        let cs = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([bc, h, q]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(64);
        let cubes = (bh as u32).div_ceil(64).max(1);
        ssd_prefix_sum_fwd_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes, 1, 1),
            cube_dim,
            g.into_tensor_arg(),
            cs.clone().into_tensor_arg(),
            h as u32,
            q as u32,
            dtype.into(),
        );
        cs
    }

    fn cube_ssd_prefix_sum_bwd<R: CubeRuntime>(grad_cs: CubeTensor<R>) -> CubeTensor<R> {
        let grad_cs = into_contiguous(grad_cs);
        let [bc, h, q] = grad_cs.shape().dims::<3>();
        let bh = bc * h;
        let client = grad_cs.client.clone();
        let device = grad_cs.device.clone();
        let dtype = grad_cs.dtype;
        let grad_g = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([bc, h, q]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(64);
        let cubes = (bh as u32).div_ceil(64).max(1);
        ssd_prefix_sum_bwd_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes, 1, 1),
            cube_dim,
            grad_cs.into_tensor_arg(),
            grad_g.clone().into_tensor_arg(),
            q as u32,
            dtype.into(),
        );
        grad_g
    }

    fn cube_ssd_lmask_fwd<R: CubeRuntime>(cs: CubeTensor<R>) -> CubeTensor<R> {
        let cs = into_contiguous(cs);
        let [bc, h, q] = cs.shape().dims::<3>();
        let total = bc * h * q * q;
        let client = cs.client.clone();
        let device = cs.device.clone();
        let dtype = cs.dtype;
        let lmask = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([bc, h, q, q]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        ssd_lmask_fwd_kernel::launch::<R>(
            &client,
            cube_count_folded(total.div_ceil(256)),
            cube_dim,
            cs.into_tensor_arg(),
            lmask.clone().into_tensor_arg(),
            q as u32,
            dtype.into(),
        );
        lmask
    }

    fn cube_ssd_lmask_bwd<R: CubeRuntime>(
        cs: CubeTensor<R>,
        lmask: CubeTensor<R>,
        grad_lmask: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let cs = into_contiguous(cs);
        let lmask = into_contiguous(lmask);
        let grad_lmask = into_contiguous(grad_lmask);
        let [bc, h, q] = cs.shape().dims::<3>();
        let total = bc * h * q;
        let client = cs.client.clone();
        let device = cs.device.clone();
        let dtype = cs.dtype;
        let grad_cs = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([bc, h, q]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        ssd_lmask_bwd_kernel::launch::<R>(
            &client,
            cube_count_folded(total.div_ceil(256)),
            cube_dim,
            cs.into_tensor_arg(),
            lmask.into_tensor_arg(),
            grad_lmask.into_tensor_arg(),
            grad_cs.clone().into_tensor_arg(),
            q as u32,
            dtype.into(),
        );
        grad_cs
    }

    /// Inter-chunk SSD state pass forward: 1 thread per `(b, h, p, n)` sweeping `c = 0..n_chunks`.
    #[cube(launch)]
    fn ssd_state_pass_fwd_kernel<F: Float>(
        s_local: &Tensor<F>,
        chunk_decay: &Tensor<F>,
        prev_states: &mut Tensor<F>,
        #[comptime] n_chunks: u32,
        #[comptime] n_heads: u32,
        #[comptime] pn: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let lane = ABSOLUTE_POS;
        let h_u = n_heads as usize;
        let pn_u = pn as usize;
        let c_u = n_chunks as usize;
        let total_lanes = s_local.len() / c_u;
        if lane >= total_lanes {
            terminate!();
        }
        let pn_idx = lane % pn_u;
        let bh = lane / pn_u;
        let h = bh % h_u;
        let b = bh / h_u;

        let stride_c = h_u * pn_u;
        let base_s = b * c_u * stride_c + h * pn_u + pn_idx;
        let base_d = b * c_u * h_u + h;

        let mut cur = 0.0_f32;
        for ci in 0..c_u {
            let s_idx = base_s + ci * stride_c;
            prev_states[s_idx] = F::cast_from(cur);
            let d = f32::cast_from(chunk_decay[base_d + ci * h_u]);
            cur = cur * d + f32::cast_from(s_local[s_idx]);
        }
    }

    /// Inter-chunk SSD state pass backward for `grad_s_local`: 1 thread per `(b, h, p, n)`
    /// sweeping reverse `c = n_chunks-1..=0`.
    #[cube(launch)]
    fn ssd_state_pass_bwd_s_kernel<F: Float>(
        chunk_decay: &Tensor<F>,
        grad_prev: &Tensor<F>,
        grad_s_local: &mut Tensor<F>,
        #[comptime] n_chunks: u32,
        #[comptime] n_heads: u32,
        #[comptime] pn: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let lane = ABSOLUTE_POS;
        let h_u = n_heads as usize;
        let pn_u = pn as usize;
        let c_u = n_chunks as usize;
        let total_lanes = grad_prev.len() / c_u;
        if lane >= total_lanes {
            terminate!();
        }
        let pn_idx = lane % pn_u;
        let bh = lane / pn_u;
        let h = bh % h_u;
        let b = bh / h_u;

        let stride_c = h_u * pn_u;
        let base_s = b * c_u * stride_c + h * pn_u + pn_idx;
        let base_d = b * c_u * h_u + h;

        let mut a_next = 0.0_f32;
        for rev in 0..c_u {
            let ci = (c_u - 1) - rev;
            let s_idx = base_s + ci * stride_c;
            grad_s_local[s_idx] = F::cast_from(a_next);
            let d = f32::cast_from(chunk_decay[base_d + ci * h_u]);
            a_next = f32::cast_from(grad_prev[s_idx]) + a_next * d;
        }
    }

    fn cube_ssd_state_pass_fwd<R: CubeRuntime>(
        s_local: CubeTensor<R>,
        chunk_decay: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let s_local = into_contiguous(s_local);
        let chunk_decay = into_contiguous(chunk_decay);
        let [b, c, h, p, n] = s_local.shape().dims::<5>();
        let pn = p * n;
        let total_lanes = b * h * pn;
        let client = s_local.client.clone();
        let device = s_local.device.clone();
        let dtype = s_local.dtype;
        let prev_states = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([b, c, h, p, n]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cubes = (total_lanes as u32).div_ceil(256).max(1);
        ssd_state_pass_fwd_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes, 1, 1),
            cube_dim,
            s_local.into_tensor_arg(),
            chunk_decay.into_tensor_arg(),
            prev_states.clone().into_tensor_arg(),
            c as u32,
            h as u32,
            pn as u32,
            dtype.into(),
        );
        prev_states
    }

    fn cube_ssd_state_pass_bwd_s<R: CubeRuntime>(
        chunk_decay: CubeTensor<R>,
        grad_prev_states: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let chunk_decay = into_contiguous(chunk_decay);
        let grad_prev_states = into_contiguous(grad_prev_states);
        let [b, c, h, p, n] = grad_prev_states.shape().dims::<5>();
        let pn = p * n;
        let total_lanes = b * h * pn;
        let client = grad_prev_states.client.clone();
        let device = grad_prev_states.device.clone();
        let dtype = grad_prev_states.dtype;

        let grad_s_local = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([b, c, h, p, n]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        let cubes = (total_lanes as u32).div_ceil(256).max(1);
        ssd_state_pass_bwd_s_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes, 1, 1),
            cube_dim,
            chunk_decay.into_tensor_arg(),
            grad_prev_states.into_tensor_arg(),
            grad_s_local.clone().into_tensor_arg(),
            c as u32,
            h as u32,
            pn as u32,
            dtype.into(),
        );
        grad_s_local
    }

    /// Coalesced `f32`-accumulated RMSNorm forward: 1 cube (256 threads) per row with shared-memory reduction.
    #[cube(launch)]
    fn rms_norm_fwd_kernel<F: Float>(
        x: &Tensor<F>,
        weight: &Tensor<F>,
        output: &mut Tensor<F>,
        #[comptime] d_size: u32,
        eps: f32,
        #[define(F)] _dtype: StorageType,
    ) {
        let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let d_u = d_size as usize;
        let base = row * d_u;
        if base >= x.len() {
            terminate!();
        }

        let mut smem = SharedMemory::<f32>::new(256usize);
        let mut sum_sq = 0.0_f32;
        let mut c = tid;
        while c < d_u {
            let v = f32::cast_from(x[base + c]);
            sum_sq += v * v;
            c += 256usize;
        }
        smem[tid] = sum_sq;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem[tid] += smem[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }

        let inv_rms = 1.0_f32 / f32::sqrt(smem[0] / (d_size as f32) + eps);
        let mut c2 = tid;
        while c2 < d_u {
            let v = f32::cast_from(x[base + c2]);
            let w = f32::cast_from(weight[c2]);
            output[base + c2] = F::cast_from(v * inv_rms * w);
            c2 += 256usize;
        }
    }

    /// Coalesced `f32`-accumulated RMSNorm backward (`dx`): 1 cube (256 threads) per row with shared-memory reduction.
    #[cube(launch)]
    fn rms_norm_bwd_dx_kernel<F: Float>(
        x: &Tensor<F>,
        weight: &Tensor<F>,
        grad_out: &Tensor<F>,
        dx: &mut Tensor<F>,
        #[comptime] d_size: u32,
        eps: f32,
        #[define(F)] _dtype: StorageType,
    ) {
        let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let d_u = d_size as usize;
        let base = row * d_u;
        if base >= x.len() {
            terminate!();
        }

        let mut smem_sq = SharedMemory::<f32>::new(256usize);
        let mut smem_dot = SharedMemory::<f32>::new(256usize);
        let mut sum_sq = 0.0_f32;
        let mut dot = 0.0_f32;
        let mut c = tid;
        while c < d_u {
            let v = f32::cast_from(x[base + c]);
            let w = f32::cast_from(weight[c]);
            let g = f32::cast_from(grad_out[base + c]);
            sum_sq += v * v;
            dot += g * w * v;
            c += 256usize;
        }
        smem_sq[tid] = sum_sq;
        smem_dot[tid] = dot;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem_sq[tid] += smem_sq[tid + stride];
                smem_dot[tid] += smem_dot[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }

        let d_f = d_size as f32;
        let inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / d_f + eps);
        let coeff = (smem_dot[0] / d_f) * inv_rms * inv_rms * inv_rms;
        let mut c2 = tid;
        while c2 < d_u {
            let v = f32::cast_from(x[base + c2]);
            let w = f32::cast_from(weight[c2]);
            let g = f32::cast_from(grad_out[base + c2]);
            dx[base + c2] = F::cast_from(g * w * inv_rms - v * coeff);
            c2 += 256usize;
        }
    }

    /// Coalesced per-row `inv_rms[row]` in `f32` for `rms_norm_bwd_dw`: 1 cube (256 threads) per row.
    #[cube(launch)]
    fn rms_norm_inv_rms_kernel<F: Float>(
        x: &Tensor<F>,
        inv_rms_out: &mut Tensor<f32>,
        #[comptime] d_size: u32,
        eps: f32,
        #[define(F)] _dtype: StorageType,
    ) {
        let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let d_u = d_size as usize;
        let base = row * d_u;
        if row >= inv_rms_out.len() {
            terminate!();
        }

        let mut smem = SharedMemory::<f32>::new(256usize);
        let mut sum_sq = 0.0_f32;
        let mut c = tid;
        while c < d_u {
            let v = f32::cast_from(x[base + c]);
            sum_sq += v * v;
            c += 256usize;
        }
        smem[tid] = sum_sq;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem[tid] += smem[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }

        if tid == 0 {
            inv_rms_out[row] = 1.0_f32 / f32::sqrt(smem[0] / (d_size as f32) + eps);
        }
    }

    /// Stage 1 of high-occupancy `rms_norm_bwd_dw`: coalesced split-row partial sums in `f32`.
    #[cube(launch)]
    fn rms_norm_bwd_dw_partial_kernel<F: Float>(
        x: &Tensor<F>,
        grad_out: &Tensor<F>,
        inv_rms: &Tensor<f32>,
        partials: &mut Tensor<f32>,
        #[comptime] d_size: u32,
        #[comptime] rows_per_split: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
        let d_u = d_size as usize;
        if c >= d_u {
            terminate!();
        }
        let s = CUBE_POS_Y as usize;
        let rows = inv_rms.len();
        let rps = rows_per_split as usize;
        let r_start = s * rps;
        let r_end = select(r_start + rps < rows, r_start + rps, rows);

        let mut acc = 0.0_f32;
        for r in r_start..r_end {
            let idx = r * d_u + c;
            let v = f32::cast_from(x[idx]);
            let g = f32::cast_from(grad_out[idx]);
            acc += g * v * inv_rms[r];
        }
        partials[s * d_u + c] = acc;
    }

    /// Stage 2 of `rms_norm_bwd_dw`: sums `n_splits` partials into `dw: (d,)`.
    #[cube(launch)]
    fn rms_norm_bwd_dw_finalize_kernel<F: Float>(
        partials: &Tensor<f32>,
        dw: &mut Tensor<F>,
        #[comptime] d_size: u32,
        #[comptime] n_splits: u32,
        #[define(F)] _dtype: StorageType,
    ) {
        let c = ABSOLUTE_POS;
        let d_u = d_size as usize;
        if c >= d_u {
            terminate!();
        }
        let ns = n_splits as usize;
        let mut acc = 0.0_f32;
        for s in 0..ns {
            acc += partials[s * d_u + c];
        }
        dw[c] = F::cast_from(acc);
    }

    fn cube_rms_norm_fwd<R: CubeRuntime>(
        x: CubeTensor<R>,
        weight: CubeTensor<R>,
        eps: f32,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let weight = into_contiguous(weight);
        let [rows, d] = x.shape().dims::<2>();
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;
        let out = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([rows, d]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        rms_norm_fwd_kernel::launch::<R>(
            &client,
            cube_count_folded(rows),
            cube_dim,
            x.into_tensor_arg(),
            weight.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            d as u32,
            eps,
            dtype.into(),
        );
        out
    }

    fn cube_rms_norm_bwd_dx<R: CubeRuntime>(
        x: CubeTensor<R>,
        weight: CubeTensor<R>,
        grad_out: CubeTensor<R>,
        eps: f32,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let weight = into_contiguous(weight);
        let grad_out = into_contiguous(grad_out);
        let [rows, d] = x.shape().dims::<2>();
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;

        let dx = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([rows, d]),
            dtype,
        );
        let cube_dim = CubeDim::new_1d(256);
        rms_norm_bwd_dx_kernel::launch::<R>(
            &client,
            cube_count_folded(rows),
            cube_dim,
            x.into_tensor_arg(),
            weight.into_tensor_arg(),
            grad_out.into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            d as u32,
            eps,
            dtype.into(),
        );
        dx
    }

    fn cube_rms_norm_bwd_dw<R: CubeRuntime>(
        x: CubeTensor<R>,
        grad_out: CubeTensor<R>,
        eps: f32,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let grad_out = into_contiguous(grad_out);
        let [rows, d] = x.shape().dims::<2>();
        let n_splits = rows.clamp(1, 64);
        let rows_per_split = rows.div_ceil(n_splits);
        let client = x.client.clone();
        let device = x.device.clone();
        let dtype = x.dtype;

        let inv_rms = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device.clone(),
            Shape::new([rows]),
            burn::tensor::DType::F32,
        );
        let cube_dim = CubeDim::new_1d(256);
        rms_norm_inv_rms_kernel::launch::<R>(
            &client,
            cube_count_folded(rows),
            cube_dim,
            x.clone().into_tensor_arg(),
            inv_rms.clone().into_tensor_arg(),
            d as u32,
            eps,
            dtype.into(),
        );

        let partials = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device.clone(),
            Shape::new([n_splits, d]),
            burn::tensor::DType::F32,
        );
        let cubes_d = (d as u32).div_ceil(256).max(1);
        rms_norm_bwd_dw_partial_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_d, n_splits as u32, 1),
            cube_dim,
            x.into_tensor_arg(),
            grad_out.into_tensor_arg(),
            inv_rms.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            d as u32,
            rows_per_split as u32,
            dtype.into(),
        );

        let dw = empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([d]), dtype);
        rms_norm_bwd_dw_finalize_kernel::launch::<R>(
            &client,
            CubeCount::Static(cubes_d, 1, 1),
            cube_dim,
            partials.into_tensor_arg(),
            dw.clone().into_tensor_arg(),
            d as u32,
            n_splits as u32,
            dtype.into(),
        );
        dw
    }

    impl<R, F, I, BT> GorgonKernelBackend for CubeBackend<R, F, I, BT>
    where
        R: CubeRuntime,
        F: FloatElement,
        I: IntElement,
        BT: BoolElement,
    {
        fn causal_conv1d_silu_fwd(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_conv1d_silu_fwd(x, weight, bias)
        }

        fn causal_conv1d_silu_bwd_pre(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_conv1d_silu_bwd_pre(x, weight, bias, grad_out)
        }

        fn causal_conv1d_silu_bwd_x(
            d_pre: FloatTensor<Self>,
            weight: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_conv1d_silu_bwd_x(d_pre, weight)
        }

        fn causal_conv1d_silu_bwd_dw(
            x: FloatTensor<Self>,
            d_pre: FloatTensor<Self>,
            k_size: usize,
        ) -> FloatTensor<Self> {
            cube_conv1d_silu_bwd_dw(x, d_pre, k_size)
        }

        fn causal_conv1d_silu_bwd_db(d_pre: FloatTensor<Self>) -> FloatTensor<Self> {
            cube_conv1d_silu_bwd_db(d_pre)
        }

        fn ssd_prefix_sum_fwd(g: FloatTensor<Self>) -> FloatTensor<Self> {
            cube_ssd_prefix_sum_fwd(g)
        }

        fn ssd_prefix_sum_bwd(grad_cs: FloatTensor<Self>) -> FloatTensor<Self> {
            cube_ssd_prefix_sum_bwd(grad_cs)
        }

        fn ssd_lmask_fwd(cs: FloatTensor<Self>) -> FloatTensor<Self> {
            cube_ssd_lmask_fwd(cs)
        }

        fn ssd_lmask_bwd(
            cs: FloatTensor<Self>,
            lmask: FloatTensor<Self>,
            grad_lmask: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_ssd_lmask_bwd(cs, lmask, grad_lmask)
        }

        fn ssd_state_pass_fwd(
            s_local: FloatTensor<Self>,
            chunk_decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_ssd_state_pass_fwd(s_local, chunk_decay)
        }

        fn ssd_state_pass_bwd_s(
            chunk_decay: FloatTensor<Self>,
            grad_prev_states: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_ssd_state_pass_bwd_s(chunk_decay, grad_prev_states)
        }

        fn rms_norm_fwd(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            cube_rms_norm_fwd(x, weight, eps)
        }

        fn rms_norm_bwd_dx(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            cube_rms_norm_bwd_dx(x, weight, grad_out, eps)
        }

        fn rms_norm_bwd_dw(
            x: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            cube_rms_norm_bwd_dw(x, grad_out, eps)
        }

        fn moe_tile_hist(topk_idx: IntTensor<Self>, n_experts: usize) -> IntTensor<Self> {
            cube_moe_tile_hist(topk_idx, n_experts)
        }

        fn moe_tile_scan(tile_hist: IntTensor<Self>) -> IntTensor<Self> {
            cube_moe_tile_scan(tile_hist)
        }

        fn moe_build_gather_idx(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            cube_moe_build_gather_idx(topk_idx, tile_offsets, n_experts, capacity)
        }

        fn moe_build_gather_k(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            cube_moe_build_gather_k(topk_idx, tile_offsets, n_experts, capacity)
        }

        fn moe_build_scatter_idx(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            cube_moe_build_scatter_idx(topk_idx, tile_offsets, n_experts, capacity)
        }

        fn moe_permute_fwd(
            x: FloatTensor<Self>,
            gather_idx: IntTensor<Self>,
            _scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_moe_permute_fwd(x, gather_idx)
        }

        fn moe_permute_bwd_dx(
            dy_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_moe_permute_bwd_dx(dy_perm, scatter_idx)
        }

        fn moe_unpermute_combine_fwd(
            y_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
            _gather_idx: IntTensor<Self>,
            _gather_k: IntTensor<Self>,
            weights: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_moe_unpermute_combine_fwd(y_perm, scatter_idx, weights)
        }

        fn moe_unpermute_combine_bwd_dy(
            d_out: FloatTensor<Self>,
            gather_idx: IntTensor<Self>,
            gather_k: IntTensor<Self>,
            weights: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_moe_unpermute_combine_bwd_dy(d_out, gather_idx, gather_k, weights)
        }

        fn moe_unpermute_combine_bwd_dw(
            d_out: FloatTensor<Self>,
            y_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            cube_moe_unpermute_combine_bwd_dw(d_out, y_perm, scatter_idx)
        }
    }

    // -------------------------------------------------------------------------
    // Deterministic atomic-free MoE index builder + 5 fused permute/unpermute kernels
    // -------------------------------------------------------------------------

    /// Pass 1: per-tile expert histogram `(T, E)` from `topk_idx: (N, K)`, zero atomics.
    #[cube(launch)]
    fn moe_tile_hist_kernel<I: Int>(
        topk_idx: &Tensor<I>,
        tile_hist: &mut Tensor<I>,
        #[comptime] m_total: u32,
        #[comptime] n_tiles: u32,
        #[comptime] n_experts: u32,
        #[define(I)] _idtype: StorageType,
    ) {
        let tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let m_u = m_total as usize;
        let t_u = n_tiles as usize;
        let e_u = n_experts as usize;
        if tile >= t_u {
            terminate!();
        }
        let slot = tile * 256usize + tid;

        let mut smem = SharedMemory::<i32>::new(256usize);
        if slot < m_u {
            smem[tid] = i32::cast_from(topk_idx[slot]);
        } else {
            smem[tid] = -1i32;
        }
        sync_cube();

        let mut e: usize = tid;
        while e < e_u {
            let target = e as i32;
            let mut cnt: i32 = 0i32;
            for j in 0..256usize {
                if smem[j] == target {
                    cnt += 1i32;
                }
            }
            tile_hist[tile * e_u + e] = I::cast_from(cnt);
            e += 256usize;
        }
    }

    /// Pass 2: exclusive prefix-sum across tiles -> `tile_offsets: (T + 1, E)` (row `T` = total loads).
    #[cube(launch)]
    fn moe_tile_scan_kernel<I: Int>(
        tile_hist: &Tensor<I>,
        tile_offsets: &mut Tensor<I>,
        #[comptime] n_tiles: u32,
        #[comptime] n_experts: u32,
        #[define(I)] _idtype: StorageType,
    ) {
        let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let e = cube * 256usize + (UNIT_POS_X as usize);
        let e_u = n_experts as usize;
        let t_u = n_tiles as usize;
        if e >= e_u {
            terminate!();
        }
        let mut acc: i32 = 0i32;
        for t in 0..t_u {
            tile_offsets[t * e_u + e] = I::cast_from(acc);
            acc += i32::cast_from(tile_hist[t * e_u + e]);
        }
        tile_offsets[t_u * e_u + e] = I::cast_from(acc);
    }

    /// Pass 3a/3b: replay tile deterministically to fill `gather_idx` (`mode == 0`) or `gather_k` (`mode == 1`),
    /// and tail-pad unused slots with `-1` in the last tile. Zero atomics.
    #[cube(launch)]
    fn moe_build_gather_kernel<I: Int>(
        topk_idx: &Tensor<I>,
        tile_offsets: &Tensor<I>,
        out: &mut Tensor<I>,
        #[comptime] m_total: u32,
        #[comptime] n_tiles: u32,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] capacity: u32,
        #[comptime] mode: u32,
        #[define(I)] _idtype: StorageType,
    ) {
        let tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let m_u = m_total as usize;
        let t_u = n_tiles as usize;
        let e_u = n_experts as usize;
        let k_u = top_k as usize;
        let c_u = capacity as usize;
        if tile >= t_u {
            terminate!();
        }
        let slot = tile * 256usize + tid;

        let mut smem = SharedMemory::<i32>::new(256usize);
        if slot < m_u {
            smem[tid] = i32::cast_from(topk_idx[slot]);
        } else {
            smem[tid] = -1i32;
        }
        sync_cube();

        let mut e: usize = tid;
        while e < e_u {
            let target = e as i32;
            let mut pos: i32 = i32::cast_from(tile_offsets[tile * e_u + e]);
            for j in 0..256usize {
                if smem[j] == target {
                    if pos < capacity as i32 {
                        let s = tile * 256usize + j;
                        let val = if mode == 0u32 {
                            (s / k_u) as i32
                        } else {
                            (s % k_u) as i32
                        };
                        out[e * c_u + pos as usize] = I::cast_from(val);
                    }
                    pos += 1i32;
                }
            }
            if tile + 1usize == t_u {
                while pos < capacity as i32 {
                    out[e * c_u + pos as usize] = I::cast_from(-1i32);
                    pos += 1i32;
                }
            }
            e += 256usize;
        }
    }

    /// Pass 3c: replay tile deterministically to fill `scatter_idx: (N, K)` with flat slot `e * C + pos` (or `-1`).
    #[cube(launch)]
    fn moe_build_scatter_kernel<I: Int>(
        topk_idx: &Tensor<I>,
        tile_offsets: &Tensor<I>,
        scatter_idx: &mut Tensor<I>,
        #[comptime] m_total: u32,
        #[comptime] n_tiles: u32,
        #[comptime] n_experts: u32,
        #[comptime] capacity: u32,
        #[define(I)] _idtype: StorageType,
    ) {
        let tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let m_u = m_total as usize;
        let t_u = n_tiles as usize;
        let e_u = n_experts as usize;
        let c_u = capacity as usize;
        if tile >= t_u {
            terminate!();
        }
        let slot = tile * 256usize + tid;

        let mut smem = SharedMemory::<i32>::new(256usize);
        if slot < m_u {
            let v = i32::cast_from(topk_idx[slot]);
            smem[tid] = v;
            if v < 0i32 || v >= e_u as i32 {
                scatter_idx[slot] = I::cast_from(-1i32);
            }
        } else {
            smem[tid] = -1i32;
        }
        sync_cube();

        let mut e: usize = tid;
        while e < e_u {
            let target = e as i32;
            let mut pos: i32 = i32::cast_from(tile_offsets[tile * e_u + e]);
            for j in 0..256usize {
                if smem[j] == target {
                    let s = tile * 256usize + j;
                    if pos < capacity as i32 {
                        scatter_idx[s] = I::cast_from((e * c_u + pos as usize) as i32);
                    } else {
                        scatter_idx[s] = I::cast_from(-1i32);
                    }
                    pos += 1i32;
                }
            }
            e += 256usize;
        }
    }

    /// Kernel 1: `moe_permute_fwd`: coalesced gather `x[gather_idx[s], d] -> x_perm[s, d]`.
    #[cube(launch)]
    fn moe_permute_fwd_kernel<F: Float, I: Int>(
        x: &Tensor<F>,
        gather_idx: &Tensor<I>,
        x_perm: &mut Tensor<F>,
        #[comptime] d_size: u32,
        #[define(F)] _fdtype: StorageType,
        #[define(I)] _idtype: StorageType,
    ) {
        let s = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let d_u = d_size as usize;
        if s >= gather_idx.len() {
            terminate!();
        }
        let tok = i32::cast_from(gather_idx[s]);
        let dst_base = s * d_u;
        if tok < 0i32 {
            let mut c = tid;
            while c < d_u {
                x_perm[dst_base + c] = F::cast_from(0.0_f32);
                c += 256usize;
            }
        } else {
            let src_base = (tok as usize) * d_u;
            let mut c = tid;
            while c < d_u {
                x_perm[dst_base + c] = x[src_base + c];
                c += 256usize;
            }
        }
    }

    /// Kernel 2: `moe_permute_bwd_dx`: atomic-free token-centric sum over `top_k` in `f32`.
    #[cube(launch)]
    fn moe_permute_bwd_dx_kernel<F: Float, I: Int>(
        dy_perm: &Tensor<F>,
        scatter_idx: &Tensor<I>,
        dx: &mut Tensor<F>,
        #[comptime] n_tokens: u32,
        #[comptime] top_k: u32,
        #[comptime] d_size: u32,
        #[define(F)] _fdtype: StorageType,
        #[define(I)] _idtype: StorageType,
    ) {
        let t = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let n_u = n_tokens as usize;
        let k_u = top_k as usize;
        let d_u = d_size as usize;
        if t >= n_u {
            terminate!();
        }
        let sc_base = t * k_u;
        let out_base = t * d_u;
        let mut c = tid;
        while c < d_u {
            let mut acc = 0.0_f32;
            for k in 0..k_u {
                let slot = i32::cast_from(scatter_idx[sc_base + k]);
                if slot >= 0i32 {
                    acc += f32::cast_from(dy_perm[(slot as usize) * d_u + c]);
                }
            }
            dx[out_base + c] = F::cast_from(acc);
            c += 256usize;
        }
    }

    /// Kernel 3: `moe_unpermute_combine_fwd`: atomic-free token-centric weighted sum over `top_k` in `f32`.
    #[cube(launch)]
    fn moe_unpermute_combine_fwd_kernel<F: Float, I: Int>(
        y_perm: &Tensor<F>,
        scatter_idx: &Tensor<I>,
        weights: &Tensor<F>,
        out: &mut Tensor<F>,
        #[comptime] n_tokens: u32,
        #[comptime] top_k: u32,
        #[comptime] d_size: u32,
        #[define(F)] _fdtype: StorageType,
        #[define(I)] _idtype: StorageType,
    ) {
        let t = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let n_u = n_tokens as usize;
        let k_u = top_k as usize;
        let d_u = d_size as usize;
        if t >= n_u {
            terminate!();
        }
        let sc_base = t * k_u;
        let out_base = t * d_u;
        let mut c = tid;
        while c < d_u {
            let mut acc = 0.0_f32;
            for k in 0..k_u {
                let slot = i32::cast_from(scatter_idx[sc_base + k]);
                if slot >= 0i32 {
                    let w = f32::cast_from(weights[sc_base + k]);
                    acc += w * f32::cast_from(y_perm[(slot as usize) * d_u + c]);
                }
            }
            out[out_base + c] = F::cast_from(acc);
            c += 256usize;
        }
    }

    /// Kernel 4: `moe_unpermute_combine_bwd_dy`: coalesced `d_out[tok, d] * weights[tok, k] -> dy_perm[s, d]`.
    #[cube(launch)]
    fn moe_unpermute_combine_bwd_dy_kernel<F: Float, I: Int>(
        d_out: &Tensor<F>,
        gather_idx: &Tensor<I>,
        gather_k: &Tensor<I>,
        weights: &Tensor<F>,
        dy_perm: &mut Tensor<F>,
        #[comptime] top_k: u32,
        #[comptime] d_size: u32,
        #[define(F)] _fdtype: StorageType,
        #[define(I)] _idtype: StorageType,
    ) {
        let s = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let k_u = top_k as usize;
        let d_u = d_size as usize;
        if s >= gather_idx.len() {
            terminate!();
        }
        let tok = i32::cast_from(gather_idx[s]);
        let k_i = i32::cast_from(gather_k[s]);
        let dst_base = s * d_u;
        if tok < 0i32 || k_i < 0i32 {
            let mut c = tid;
            while c < d_u {
                dy_perm[dst_base + c] = F::cast_from(0.0_f32);
                c += 256usize;
            }
        } else {
            let w = f32::cast_from(weights[(tok as usize) * k_u + (k_i as usize)]);
            let src_base = (tok as usize) * d_u;
            let mut c = tid;
            while c < d_u {
                let g = f32::cast_from(d_out[src_base + c]);
                dy_perm[dst_base + c] = F::cast_from(g * w);
                c += 256usize;
            }
        }
    }

    /// Kernel 5: `moe_unpermute_combine_bwd_dw`: 1 cube (256 threads) per `(t, k)` with shared-memory reduction.
    #[cube(launch)]
    fn moe_unpermute_combine_bwd_dw_kernel<F: Float, I: Int>(
        d_out: &Tensor<F>,
        y_perm: &Tensor<F>,
        scatter_idx: &Tensor<I>,
        dw: &mut Tensor<F>,
        #[comptime] top_k: u32,
        #[comptime] d_size: u32,
        #[define(F)] _fdtype: StorageType,
        #[define(I)] _idtype: StorageType,
    ) {
        let mk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let tid = UNIT_POS_X as usize;
        let k_u = top_k as usize;
        let d_u = d_size as usize;
        if mk >= scatter_idx.len() {
            terminate!();
        }
        let slot = i32::cast_from(scatter_idx[mk]);
        let t = mk / k_u;
        let mut smem = SharedMemory::<f32>::new(256usize);
        let mut acc = 0.0_f32;
        if slot >= 0i32 {
            let g_base = t * d_u;
            let y_base = (slot as usize) * d_u;
            let mut c = tid;
            while c < d_u {
                acc += f32::cast_from(d_out[g_base + c]) * f32::cast_from(y_perm[y_base + c]);
                c += 256usize;
            }
        }
        smem[tid] = acc;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem[tid] += smem[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        if tid == 0usize {
            dw[mk] = F::cast_from(smem[0]);
        }
    }

    fn cube_moe_tile_hist<R: CubeRuntime>(
        topk_idx: CubeTensor<R>,
        n_experts: usize,
    ) -> CubeTensor<R> {
        let topk_idx = into_contiguous(topk_idx);
        let [n, k] = topk_idx.shape().dims::<2>();
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let client = topk_idx.client.clone();
        let device = topk_idx.device.clone();
        let idtype = topk_idx.dtype;
        let tile_hist = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([n_tiles, n_experts]),
            idtype,
        );
        moe_tile_hist_kernel::launch::<R>(
            &client,
            cube_count_folded(n_tiles),
            CubeDim::new_1d(256),
            topk_idx.into_tensor_arg(),
            tile_hist.clone().into_tensor_arg(),
            m as u32,
            n_tiles as u32,
            n_experts as u32,
            idtype.into(),
        );
        tile_hist
    }

    fn cube_moe_tile_scan<R: CubeRuntime>(tile_hist: CubeTensor<R>) -> CubeTensor<R> {
        let tile_hist = into_contiguous(tile_hist);
        let [n_tiles, n_experts] = tile_hist.shape().dims::<2>();
        let client = tile_hist.client.clone();
        let device = tile_hist.device.clone();
        let idtype = tile_hist.dtype;
        let tile_offsets = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([n_tiles + 1, n_experts]),
            idtype,
        );
        moe_tile_scan_kernel::launch::<R>(
            &client,
            cube_count_folded(n_experts.div_ceil(256)),
            CubeDim::new_1d(256),
            tile_hist.into_tensor_arg(),
            tile_offsets.clone().into_tensor_arg(),
            n_tiles as u32,
            n_experts as u32,
            idtype.into(),
        );
        tile_offsets
    }

    fn cube_moe_build_gather_idx<R: CubeRuntime>(
        topk_idx: CubeTensor<R>,
        tile_offsets: CubeTensor<R>,
        n_experts: usize,
        capacity: usize,
    ) -> CubeTensor<R> {
        let topk_idx = into_contiguous(topk_idx);
        let tile_offsets = into_contiguous(tile_offsets);
        assert_eq!(
            topk_idx.dtype, tile_offsets.dtype,
            "moe_build_gather_idx: topk_idx and tile_offsets int dtypes must match"
        );
        let [n, k] = topk_idx.shape().dims::<2>();
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let client = topk_idx.client.clone();
        let device = topk_idx.device.clone();
        let idtype = topk_idx.dtype;
        let out = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([n_experts * capacity]),
            idtype,
        );
        moe_build_gather_kernel::launch::<R>(
            &client,
            cube_count_folded(n_tiles),
            CubeDim::new_1d(256),
            topk_idx.into_tensor_arg(),
            tile_offsets.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            m as u32,
            n_tiles as u32,
            n_experts as u32,
            k as u32,
            capacity as u32,
            0u32,
            idtype.into(),
        );
        out
    }

    fn cube_moe_build_gather_k<R: CubeRuntime>(
        topk_idx: CubeTensor<R>,
        tile_offsets: CubeTensor<R>,
        n_experts: usize,
        capacity: usize,
    ) -> CubeTensor<R> {
        let topk_idx = into_contiguous(topk_idx);
        let tile_offsets = into_contiguous(tile_offsets);
        assert_eq!(
            topk_idx.dtype, tile_offsets.dtype,
            "moe_build_gather_idx: topk_idx and tile_offsets int dtypes must match"
        );
        let [n, k] = topk_idx.shape().dims::<2>();
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let client = topk_idx.client.clone();
        let device = topk_idx.device.clone();
        let idtype = topk_idx.dtype;
        let out = empty_device_contiguous_dtype::<R>(
            client.clone(),
            device,
            Shape::new([n_experts * capacity]),
            idtype,
        );
        moe_build_gather_kernel::launch::<R>(
            &client,
            cube_count_folded(n_tiles),
            CubeDim::new_1d(256),
            topk_idx.into_tensor_arg(),
            tile_offsets.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            m as u32,
            n_tiles as u32,
            n_experts as u32,
            k as u32,
            capacity as u32,
            1u32,
            idtype.into(),
        );
        out
    }

    fn cube_moe_build_scatter_idx<R: CubeRuntime>(
        topk_idx: CubeTensor<R>,
        tile_offsets: CubeTensor<R>,
        n_experts: usize,
        capacity: usize,
    ) -> CubeTensor<R> {
        let topk_idx = into_contiguous(topk_idx);
        let tile_offsets = into_contiguous(tile_offsets);
        assert_eq!(
            topk_idx.dtype, tile_offsets.dtype,
            "moe_build_gather_idx: topk_idx and tile_offsets int dtypes must match"
        );
        let [n, k] = topk_idx.shape().dims::<2>();
        let m = n * k;
        let n_tiles = m.div_ceil(256).max(1);
        let client = topk_idx.client.clone();
        let device = topk_idx.device.clone();
        let idtype = topk_idx.dtype;
        let scatter =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([n, k]), idtype);
        moe_build_scatter_kernel::launch::<R>(
            &client,
            cube_count_folded(n_tiles),
            CubeDim::new_1d(256),
            topk_idx.into_tensor_arg(),
            tile_offsets.into_tensor_arg(),
            scatter.clone().into_tensor_arg(),
            m as u32,
            n_tiles as u32,
            n_experts as u32,
            capacity as u32,
            idtype.into(),
        );
        scatter
    }

    fn cube_moe_permute_fwd<R: CubeRuntime>(
        x: CubeTensor<R>,
        gather_idx: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let gather_idx = into_contiguous(gather_idx);
        let [_n, d] = x.shape().dims::<2>();
        let [s] = gather_idx.shape().dims::<1>();
        let client = x.client.clone();
        let device = x.device.clone();
        let fdtype = x.dtype;
        let idtype = gather_idx.dtype;
        let x_perm =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([s, d]), fdtype);
        moe_permute_fwd_kernel::launch::<R>(
            &client,
            cube_count_folded(s),
            CubeDim::new_1d(256),
            x.into_tensor_arg(),
            gather_idx.into_tensor_arg(),
            x_perm.clone().into_tensor_arg(),
            d as u32,
            fdtype.into(),
            idtype.into(),
        );
        x_perm
    }

    fn cube_moe_permute_bwd_dx<R: CubeRuntime>(
        dy_perm: CubeTensor<R>,
        scatter_idx: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let dy_perm = into_contiguous(dy_perm);
        let scatter_idx = into_contiguous(scatter_idx);
        let [_s, d] = dy_perm.shape().dims::<2>();
        let [n, k] = scatter_idx.shape().dims::<2>();
        let client = dy_perm.client.clone();
        let device = dy_perm.device.clone();
        let fdtype = dy_perm.dtype;
        let idtype = scatter_idx.dtype;
        let dx =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([n, d]), fdtype);
        moe_permute_bwd_dx_kernel::launch::<R>(
            &client,
            cube_count_folded(n),
            CubeDim::new_1d(256),
            dy_perm.into_tensor_arg(),
            scatter_idx.into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            n as u32,
            k as u32,
            d as u32,
            fdtype.into(),
            idtype.into(),
        );
        dx
    }

    fn cube_moe_unpermute_combine_fwd<R: CubeRuntime>(
        y_perm: CubeTensor<R>,
        scatter_idx: CubeTensor<R>,
        weights: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let y_perm = into_contiguous(y_perm);
        let scatter_idx = into_contiguous(scatter_idx);
        let weights = into_contiguous(weights);
        assert_eq!(
            y_perm.dtype, weights.dtype,
            "moe_unpermute_combine_fwd: y_perm and weights float dtypes must match"
        );
        let [_s, d] = y_perm.shape().dims::<2>();
        let [n, k] = scatter_idx.shape().dims::<2>();
        let client = y_perm.client.clone();
        let device = y_perm.device.clone();
        let fdtype = y_perm.dtype;
        let idtype = scatter_idx.dtype;
        let out =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([n, d]), fdtype);
        moe_unpermute_combine_fwd_kernel::launch::<R>(
            &client,
            cube_count_folded(n),
            CubeDim::new_1d(256),
            y_perm.into_tensor_arg(),
            scatter_idx.into_tensor_arg(),
            weights.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n as u32,
            k as u32,
            d as u32,
            fdtype.into(),
            idtype.into(),
        );
        out
    }

    fn cube_moe_unpermute_combine_bwd_dy<R: CubeRuntime>(
        d_out: CubeTensor<R>,
        gather_idx: CubeTensor<R>,
        gather_k: CubeTensor<R>,
        weights: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let d_out = into_contiguous(d_out);
        let gather_idx = into_contiguous(gather_idx);
        let gather_k = into_contiguous(gather_k);
        let weights = into_contiguous(weights);
        assert_eq!(
            d_out.dtype, weights.dtype,
            "moe_unpermute_combine_bwd_dy: d_out and weights float dtypes must match"
        );
        assert_eq!(
            gather_idx.dtype, gather_k.dtype,
            "moe_unpermute_combine_bwd_dy: gather_idx and gather_k int dtypes must match"
        );
        let [_n, d] = d_out.shape().dims::<2>();
        let [s] = gather_idx.shape().dims::<1>();
        let [_nw, k] = weights.shape().dims::<2>();
        let client = d_out.client.clone();
        let device = d_out.device.clone();
        let fdtype = d_out.dtype;
        let idtype = gather_idx.dtype;
        let dy_perm =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([s, d]), fdtype);
        moe_unpermute_combine_bwd_dy_kernel::launch::<R>(
            &client,
            cube_count_folded(s),
            CubeDim::new_1d(256),
            d_out.into_tensor_arg(),
            gather_idx.into_tensor_arg(),
            gather_k.into_tensor_arg(),
            weights.into_tensor_arg(),
            dy_perm.clone().into_tensor_arg(),
            k as u32,
            d as u32,
            fdtype.into(),
            idtype.into(),
        );
        dy_perm
    }

    fn cube_moe_unpermute_combine_bwd_dw<R: CubeRuntime>(
        d_out: CubeTensor<R>,
        y_perm: CubeTensor<R>,
        scatter_idx: CubeTensor<R>,
    ) -> CubeTensor<R> {
        let d_out = into_contiguous(d_out);
        let y_perm = into_contiguous(y_perm);
        let scatter_idx = into_contiguous(scatter_idx);
        assert_eq!(
            d_out.dtype, y_perm.dtype,
            "moe_unpermute_combine_bwd_dw: d_out and y_perm float dtypes must match"
        );
        let [_n, d] = d_out.shape().dims::<2>();
        let [n, k] = scatter_idx.shape().dims::<2>();
        let client = d_out.client.clone();
        let device = d_out.device.clone();
        let fdtype = d_out.dtype;
        let idtype = scatter_idx.dtype;
        let dw =
            empty_device_contiguous_dtype::<R>(client.clone(), device, Shape::new([n, k]), fdtype);
        moe_unpermute_combine_bwd_dw_kernel::launch::<R>(
            &client,
            cube_count_folded(n * k),
            CubeDim::new_1d(256),
            d_out.into_tensor_arg(),
            y_perm.into_tensor_arg(),
            scatter_idx.into_tensor_arg(),
            dw.clone().into_tensor_arg(),
            k as u32,
            d as u32,
            fdtype.into(),
            idtype.into(),
        );
        dw
    }

    #[derive(Debug)]
    struct FusionConv1dSiluFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionConv1dSiluFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, w_ir, b_ir], [out_ir]) = self.desc.as_fixed::<3, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let b = handles.get_float_tensor::<B>(b_ir);
            let out = B::causal_conv1d_silu_fwd(x, w, b);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionConv1dSiluBwdPreOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionConv1dSiluBwdPreOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, w_ir, b_ir, go_ir], [dpre_ir]) = self.desc.as_fixed::<4, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let b = handles.get_float_tensor::<B>(b_ir);
            let go = handles.get_float_tensor::<B>(go_ir);
            let d_pre = B::causal_conv1d_silu_bwd_pre(x, w, b, go);
            handles.register_float_tensor::<B>(&dpre_ir.id, d_pre);
        }
    }

    #[derive(Debug)]
    struct FusionConv1dSiluBwdXOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionConv1dSiluBwdXOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([dpre_ir, w_ir], [dx_ir]) = self.desc.as_fixed::<2, 1>();
            let d_pre = handles.get_float_tensor::<B>(dpre_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let dx = B::causal_conv1d_silu_bwd_x(d_pre, w);
            handles.register_float_tensor::<B>(&dx_ir.id, dx);
        }
    }

    #[derive(Debug)]
    struct FusionConv1dSiluBwdDwOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        k_size: usize,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionConv1dSiluBwdDwOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, dpre_ir], [dw_ir]) = self.desc.as_fixed::<2, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let d_pre = handles.get_float_tensor::<B>(dpre_ir);
            let dw = B::causal_conv1d_silu_bwd_dw(x, d_pre, self.k_size);
            handles.register_float_tensor::<B>(&dw_ir.id, dw);
        }
    }

    #[derive(Debug)]
    struct FusionConv1dSiluBwdDbOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionConv1dSiluBwdDbOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([dpre_ir], [db_ir]) = self.desc.as_fixed::<1, 1>();
            let d_pre = handles.get_float_tensor::<B>(dpre_ir);
            let db = B::causal_conv1d_silu_bwd_db(d_pre);
            handles.register_float_tensor::<B>(&db_ir.id, db);
        }
    }

    #[derive(Debug)]
    struct FusionSsdPrefixSumFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdPrefixSumFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([g_ir], [out_ir]) = self.desc.as_fixed::<1, 1>();
            let g = handles.get_float_tensor::<B>(g_ir);
            let out = B::ssd_prefix_sum_fwd(g);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionSsdPrefixSumBwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdPrefixSumBwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([g_ir], [out_ir]) = self.desc.as_fixed::<1, 1>();
            let g = handles.get_float_tensor::<B>(g_ir);
            let out = B::ssd_prefix_sum_bwd(g);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionSsdLmaskFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdLmaskFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([cs_ir], [out_ir]) = self.desc.as_fixed::<1, 1>();
            let cs = handles.get_float_tensor::<B>(cs_ir);
            let out = B::ssd_lmask_fwd(cs);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionSsdLmaskBwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdLmaskBwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([cs_ir, lm_ir, gl_ir], [out_ir]) = self.desc.as_fixed::<3, 1>();
            let cs = handles.get_float_tensor::<B>(cs_ir);
            let lm = handles.get_float_tensor::<B>(lm_ir);
            let gl = handles.get_float_tensor::<B>(gl_ir);
            let out = B::ssd_lmask_bwd(cs, lm, gl);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionSsdStatePassFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdStatePassFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([sl_ir, cd_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let sl = handles.get_float_tensor::<B>(sl_ir);
            let cd = handles.get_float_tensor::<B>(cd_ir);
            let out = B::ssd_state_pass_fwd(sl, cd);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionSsdStatePassBwdSOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionSsdStatePassBwdSOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([cd_ir, gp_ir], [dsl_ir]) = self.desc.as_fixed::<2, 1>();
            let cd = handles.get_float_tensor::<B>(cd_ir);
            let gp = handles.get_float_tensor::<B>(gp_ir);
            let d_sl = B::ssd_state_pass_bwd_s(cd, gp);
            handles.register_float_tensor::<B>(&dsl_ir.id, d_sl);
        }
    }

    #[derive(Debug)]
    struct FusionRmsNormFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        eps: f32,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime> for FusionRmsNormFwdOp<B> {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, w_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let out = B::rms_norm_fwd(x, w, self.eps);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionRmsNormBwdDxOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        eps: f32,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionRmsNormBwdDxOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, w_ir, go_ir], [dx_ir]) = self.desc.as_fixed::<3, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let go = handles.get_float_tensor::<B>(go_ir);
            let dx = B::rms_norm_bwd_dx(x, w, go, self.eps);
            handles.register_float_tensor::<B>(&dx_ir.id, dx);
        }
    }

    #[derive(Debug)]
    struct FusionRmsNormBwdDwOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        eps: f32,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionRmsNormBwdDwOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, go_ir], [dw_ir]) = self.desc.as_fixed::<2, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let go = handles.get_float_tensor::<B>(go_ir);
            let dw = B::rms_norm_bwd_dw(x, go, self.eps);
            handles.register_float_tensor::<B>(&dw_ir.id, dw);
        }
    }

    impl<B: FusionBackend + GorgonKernelBackend> GorgonKernelBackend for Fusion<B> {
        fn causal_conv1d_silu_fwd(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &weight, &bias]);
            let client = x.client.clone();
            let out_shape = x.shape.clone();
            let out_dtype = x.dtype;
            let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, out_dtype);
            let desc = CustomOpIr::new(
                "gorgon_causal_conv1d_silu_fwd",
                &[x.into_ir(), weight.into_ir(), bias.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionConv1dSiluFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn causal_conv1d_silu_bwd_pre(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &weight, &bias, &grad_out]);
            let client = x.client.clone();
            let dpre_ir = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), x.dtype);
            let desc = CustomOpIr::new(
                "gorgon_causal_conv1d_silu_bwd_pre",
                &[
                    x.into_ir(),
                    weight.into_ir(),
                    bias.into_ir(),
                    grad_out.into_ir(),
                ],
                &[dpre_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionConv1dSiluBwdPreOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn causal_conv1d_silu_bwd_x(
            d_pre: FloatTensor<Self>,
            weight: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&d_pre, &weight]);
            let client = d_pre.client.clone();
            let dx_ir = TensorIr::uninit(
                client.create_empty_handle(),
                d_pre.shape.clone(),
                d_pre.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_causal_conv1d_silu_bwd_x",
                &[d_pre.into_ir(), weight.into_ir()],
                &[dx_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionConv1dSiluBwdXOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn causal_conv1d_silu_bwd_dw(
            x: FloatTensor<Self>,
            d_pre: FloatTensor<Self>,
            k_size: usize,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &d_pre]);
            let client = x.client.clone();
            let [_, _, c] = x.shape.dims::<3>();
            let dw_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([c, 1, k_size]),
                x.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_causal_conv1d_silu_bwd_dw",
                &[x.into_ir(), d_pre.into_ir()],
                &[dw_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionConv1dSiluBwdDwOp::<B> {
                        desc,
                        k_size,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn causal_conv1d_silu_bwd_db(d_pre: FloatTensor<Self>) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&d_pre]);
            let client = d_pre.client.clone();
            let [_, _, c] = d_pre.shape.dims::<3>();
            let db_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([c]), d_pre.dtype);
            let desc = CustomOpIr::new(
                "gorgon_causal_conv1d_silu_bwd_db",
                &[d_pre.into_ir()],
                &[db_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionConv1dSiluBwdDbOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_prefix_sum_fwd(g: FloatTensor<Self>) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&g]);
            let client = g.client.clone();
            let out_ir = TensorIr::uninit(client.create_empty_handle(), g.shape.clone(), g.dtype);
            let desc = CustomOpIr::new("gorgon_ssd_prefix_sum_fwd", &[g.into_ir()], &[out_ir]);
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdPrefixSumFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_prefix_sum_bwd(grad_cs: FloatTensor<Self>) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&grad_cs]);
            let client = grad_cs.client.clone();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                grad_cs.shape.clone(),
                grad_cs.dtype,
            );
            let desc =
                CustomOpIr::new("gorgon_ssd_prefix_sum_bwd", &[grad_cs.into_ir()], &[out_ir]);
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdPrefixSumBwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_lmask_fwd(cs: FloatTensor<Self>) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&cs]);
            let client = cs.client.clone();
            let [bc, h, q] = cs.shape.dims::<3>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([bc, h, q, q]),
                cs.dtype,
            );
            let desc = CustomOpIr::new("gorgon_ssd_lmask_fwd", &[cs.into_ir()], &[out_ir]);
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdLmaskFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_lmask_bwd(
            cs: FloatTensor<Self>,
            lmask: FloatTensor<Self>,
            grad_lmask: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&cs, &lmask, &grad_lmask]);
            let client = cs.client.clone();
            let out_ir = TensorIr::uninit(client.create_empty_handle(), cs.shape.clone(), cs.dtype);
            let desc = CustomOpIr::new(
                "gorgon_ssd_lmask_bwd",
                &[cs.into_ir(), lmask.into_ir(), grad_lmask.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdLmaskBwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_state_pass_fwd(
            s_local: FloatTensor<Self>,
            chunk_decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&s_local, &chunk_decay]);
            let client = s_local.client.clone();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                s_local.shape.clone(),
                s_local.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_ssd_state_pass_fwd",
                &[s_local.into_ir(), chunk_decay.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdStatePassFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn ssd_state_pass_bwd_s(
            chunk_decay: FloatTensor<Self>,
            grad_prev_states: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&chunk_decay, &grad_prev_states]);
            let client = grad_prev_states.client.clone();
            let dsl_ir = TensorIr::uninit(
                client.create_empty_handle(),
                grad_prev_states.shape.clone(),
                grad_prev_states.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_ssd_state_pass_bwd_s",
                &[chunk_decay.into_ir(), grad_prev_states.into_ir()],
                &[dsl_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionSsdStatePassBwdSOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn rms_norm_fwd(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &weight]);
            let client = x.client.clone();
            let out_ir = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), x.dtype);
            let desc = CustomOpIr::new(
                "gorgon_rms_norm_fwd",
                &[x.into_ir(), weight.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionRmsNormFwdOp::<B> {
                        desc,
                        eps,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn rms_norm_bwd_dx(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &weight, &grad_out]);
            let client = x.client.clone();
            let dx_ir = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), x.dtype);
            let desc = CustomOpIr::new(
                "gorgon_rms_norm_bwd_dx",
                &[x.into_ir(), weight.into_ir(), grad_out.into_ir()],
                &[dx_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionRmsNormBwdDxOp::<B> {
                        desc,
                        eps,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn rms_norm_bwd_dw(
            x: FloatTensor<Self>,
            grad_out: FloatTensor<Self>,
            eps: f32,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &grad_out]);
            let client = x.client.clone();
            let [_rows, d] = x.shape.dims::<2>();
            let dw_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([d]), x.dtype);
            let desc = CustomOpIr::new(
                "gorgon_rms_norm_bwd_dw",
                &[x.into_ir(), grad_out.into_ir()],
                &[dw_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionRmsNormBwdDwOp::<B> {
                        desc,
                        eps,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_tile_hist(topk_idx: IntTensor<Self>, n_experts: usize) -> IntTensor<Self> {
            let streams = OperationStreams::with_inputs([&topk_idx]);
            let client = topk_idx.client.clone();
            let [n, k] = topk_idx.shape.dims::<2>();
            let n_tiles = (n * k).div_ceil(256).max(1);
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n_tiles, n_experts]),
                topk_idx.dtype,
            );
            let desc = CustomOpIr::new("gorgon_moe_tile_hist", &[topk_idx.into_ir()], &[out_ir]);
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeTileHistOp::<B> {
                        desc,
                        n_experts,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_tile_scan(tile_hist: IntTensor<Self>) -> IntTensor<Self> {
            let streams = OperationStreams::with_inputs([&tile_hist]);
            let client = tile_hist.client.clone();
            let [n_tiles, n_experts] = tile_hist.shape.dims::<2>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n_tiles + 1, n_experts]),
                tile_hist.dtype,
            );
            let desc = CustomOpIr::new("gorgon_moe_tile_scan", &[tile_hist.into_ir()], &[out_ir]);
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeTileScanOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_build_gather_idx(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            let streams = OperationStreams::with_inputs([&topk_idx, &tile_offsets]);
            let client = topk_idx.client.clone();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n_experts * capacity]),
                topk_idx.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_build_gather_idx",
                &[topk_idx.into_ir(), tile_offsets.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeBuildGatherIdxOp::<B> {
                        desc,
                        n_experts,
                        capacity,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_build_gather_k(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            let streams = OperationStreams::with_inputs([&topk_idx, &tile_offsets]);
            let client = topk_idx.client.clone();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n_experts * capacity]),
                topk_idx.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_build_gather_k",
                &[topk_idx.into_ir(), tile_offsets.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeBuildGatherKOp::<B> {
                        desc,
                        n_experts,
                        capacity,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_build_scatter_idx(
            topk_idx: IntTensor<Self>,
            tile_offsets: IntTensor<Self>,
            n_experts: usize,
            capacity: usize,
        ) -> IntTensor<Self> {
            let streams = OperationStreams::with_inputs([&topk_idx, &tile_offsets]);
            let client = topk_idx.client.clone();
            let [n, k] = topk_idx.shape.dims::<2>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n, k]),
                topk_idx.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_build_scatter_idx",
                &[topk_idx.into_ir(), tile_offsets.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeBuildScatterIdxOp::<B> {
                        desc,
                        n_experts,
                        capacity,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_permute_fwd(
            x: FloatTensor<Self>,
            gather_idx: IntTensor<Self>,
            scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&x, &gather_idx, &scatter_idx]);
            let client = x.client.clone();
            let [_n, d] = x.shape.dims::<2>();
            let [s] = gather_idx.shape.dims::<1>();
            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([s, d]), x.dtype);
            let desc = CustomOpIr::new(
                "gorgon_moe_permute_fwd",
                &[x.into_ir(), gather_idx.into_ir(), scatter_idx.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoePermuteFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_permute_bwd_dx(
            dy_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&dy_perm, &scatter_idx]);
            let client = dy_perm.client.clone();
            let [_s, d] = dy_perm.shape.dims::<2>();
            let [n, _k] = scatter_idx.shape.dims::<2>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n, d]),
                dy_perm.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_permute_bwd_dx",
                &[dy_perm.into_ir(), scatter_idx.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoePermuteBwdDxOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_unpermute_combine_fwd(
            y_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
            gather_idx: IntTensor<Self>,
            gather_k: IntTensor<Self>,
            weights: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([
                &y_perm,
                &scatter_idx,
                &gather_idx,
                &gather_k,
                &weights,
            ]);
            let client = y_perm.client.clone();
            let [_s, d] = y_perm.shape.dims::<2>();
            let [n, _k] = scatter_idx.shape.dims::<2>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n, d]),
                y_perm.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_unpermute_combine_fwd",
                &[
                    y_perm.into_ir(),
                    scatter_idx.into_ir(),
                    gather_idx.into_ir(),
                    gather_k.into_ir(),
                    weights.into_ir(),
                ],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeUnpermuteCombineFwdOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_unpermute_combine_bwd_dy(
            d_out: FloatTensor<Self>,
            gather_idx: IntTensor<Self>,
            gather_k: IntTensor<Self>,
            weights: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&d_out, &gather_idx, &gather_k, &weights]);
            let client = d_out.client.clone();
            let [_n, d] = d_out.shape.dims::<2>();
            let [s] = gather_idx.shape.dims::<1>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([s, d]),
                d_out.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_unpermute_combine_bwd_dy",
                &[
                    d_out.into_ir(),
                    gather_idx.into_ir(),
                    gather_k.into_ir(),
                    weights.into_ir(),
                ],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeUnpermuteCombineBwdDyOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }

        fn moe_unpermute_combine_bwd_dw(
            d_out: FloatTensor<Self>,
            y_perm: FloatTensor<Self>,
            scatter_idx: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            let streams = OperationStreams::with_inputs([&d_out, &y_perm, &scatter_idx]);
            let client = d_out.client.clone();
            let [n, k] = scatter_idx.shape.dims::<2>();
            let out_ir = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([n, k]),
                d_out.dtype,
            );
            let desc = CustomOpIr::new(
                "gorgon_moe_unpermute_combine_bwd_dw",
                &[d_out.into_ir(), y_perm.into_ir(), scatter_idx.into_ir()],
                &[out_ir],
            );
            client
                .register(
                    streams,
                    OperationIr::Custom(desc.clone()),
                    FusionMoeUnpermuteCombineBwdDwOp::<B> {
                        desc,
                        _b: PhantomData,
                    },
                )
                .output()
        }
    }

    #[derive(Debug)]
    struct FusionMoeTileHistOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        n_experts: usize,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeTileHistOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([topk_ir], [out_ir]) = self.desc.as_fixed::<1, 1>();
            let topk = handles.get_int_tensor::<B>(topk_ir);
            let out = B::moe_tile_hist(topk, self.n_experts);
            handles.register_int_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeTileScanOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeTileScanOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([hist_ir], [out_ir]) = self.desc.as_fixed::<1, 1>();
            let hist = handles.get_int_tensor::<B>(hist_ir);
            let out = B::moe_tile_scan(hist);
            handles.register_int_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeBuildGatherIdxOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        n_experts: usize,
        capacity: usize,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeBuildGatherIdxOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([topk_ir, off_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let topk = handles.get_int_tensor::<B>(topk_ir);
            let off = handles.get_int_tensor::<B>(off_ir);
            let out = B::moe_build_gather_idx(topk, off, self.n_experts, self.capacity);
            handles.register_int_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeBuildGatherKOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        n_experts: usize,
        capacity: usize,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeBuildGatherKOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([topk_ir, off_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let topk = handles.get_int_tensor::<B>(topk_ir);
            let off = handles.get_int_tensor::<B>(off_ir);
            let out = B::moe_build_gather_k(topk, off, self.n_experts, self.capacity);
            handles.register_int_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeBuildScatterIdxOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        n_experts: usize,
        capacity: usize,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeBuildScatterIdxOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([topk_ir, off_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let topk = handles.get_int_tensor::<B>(topk_ir);
            let off = handles.get_int_tensor::<B>(off_ir);
            let out = B::moe_build_scatter_idx(topk, off, self.n_experts, self.capacity);
            handles.register_int_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoePermuteFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoePermuteFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([x_ir, gi_ir, sc_ir], [out_ir]) = self.desc.as_fixed::<3, 1>();
            let x = handles.get_float_tensor::<B>(x_ir);
            let gi = handles.get_int_tensor::<B>(gi_ir);
            let sc = handles.get_int_tensor::<B>(sc_ir);
            let out = B::moe_permute_fwd(x, gi, sc);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoePermuteBwdDxOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoePermuteBwdDxOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([dy_ir, sc_ir], [out_ir]) = self.desc.as_fixed::<2, 1>();
            let dy = handles.get_float_tensor::<B>(dy_ir);
            let sc = handles.get_int_tensor::<B>(sc_ir);
            let out = B::moe_permute_bwd_dx(dy, sc);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeUnpermuteCombineFwdOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeUnpermuteCombineFwdOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([y_ir, sc_ir, gi_ir, gk_ir, w_ir], [out_ir]) = self.desc.as_fixed::<5, 1>();
            let y = handles.get_float_tensor::<B>(y_ir);
            let sc = handles.get_int_tensor::<B>(sc_ir);
            let gi = handles.get_int_tensor::<B>(gi_ir);
            let gk = handles.get_int_tensor::<B>(gk_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let out = B::moe_unpermute_combine_fwd(y, sc, gi, gk, w);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeUnpermuteCombineBwdDyOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeUnpermuteCombineBwdDyOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([go_ir, gi_ir, gk_ir, w_ir], [out_ir]) = self.desc.as_fixed::<4, 1>();
            let go = handles.get_float_tensor::<B>(go_ir);
            let gi = handles.get_int_tensor::<B>(gi_ir);
            let gk = handles.get_int_tensor::<B>(gk_ir);
            let w = handles.get_float_tensor::<B>(w_ir);
            let out = B::moe_unpermute_combine_bwd_dy(go, gi, gk, w);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }

    #[derive(Debug)]
    struct FusionMoeUnpermuteCombineBwdDwOp<B: FusionBackend + GorgonKernelBackend> {
        desc: CustomOpIr,
        _b: PhantomData<B>,
    }

    impl<B: FusionBackend + GorgonKernelBackend> Operation<B::FusionRuntime>
        for FusionMoeUnpermuteCombineBwdDwOp<B>
    {
        fn execute(&self, handles: &mut HandleContainer<B::Handle>) {
            let ([go_ir, y_ir, sc_ir], [out_ir]) = self.desc.as_fixed::<3, 1>();
            let go = handles.get_float_tensor::<B>(go_ir);
            let y = handles.get_float_tensor::<B>(y_ir);
            let sc = handles.get_int_tensor::<B>(sc_ir);
            let out = B::moe_unpermute_combine_bwd_dw(go, y, sc);
            handles.register_float_tensor::<B>(&out_ir.id, out);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "metal"))]
mod tests {
    use burn::backend::wgpu::WgpuDevice;
    use burn::backend::{Autodiff, NdArray, Wgpu};
    use burn::tensor::TensorData;

    use super::*;
    use crate::conformance::assert_allclose;

    type CpuAd = Autodiff<NdArray<f32>>;
    type MetalAd = Autodiff<Wgpu<f32, i32>>;

    #[test]
    fn metal_causal_conv1d_silu_matches_cpu_ref_fwd_and_bwd() {
        let b = 2usize;
        let l = 16usize;
        let c = 32usize;
        let k = 4usize;

        let x_vals: Vec<f32> = (0..b * l * c)
            .map(|i| ((i * 19 % 37) as f32 - 18.0) * 0.05)
            .collect();
        let w_vals: Vec<f32> = (0..c * k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05)
            .collect();
        let b_vals: Vec<f32> = (0..c).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.05).collect();
        let go_vals: Vec<f32> = (0..b * l * c)
            .map(|i| ((i * 23 % 41) as f32 - 20.0) * 0.02)
            .collect();

        // CPU reference (pure tensor ops)
        let cpu_dev = Default::default();
        let x_cpu =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(x_vals.clone(), [b, l, c]), &cpu_dev)
                .require_grad();
        let w_cpu =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(w_vals.clone(), [c, 1, k]), &cpu_dev)
                .require_grad();
        let b_cpu = Tensor::<CpuAd, 1>::from_data(TensorData::new(b_vals.clone(), [c]), &cpu_dev)
            .require_grad();
        let go_cpu =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(go_vals.clone(), [b, l, c]), &cpu_dev);

        let y_cpu = causal_conv1d_silu_ref(x_cpu.clone(), w_cpu.clone(), b_cpu.clone());
        let loss_cpu = (y_cpu.clone() * go_cpu).sum();
        let grads_cpu = loss_cpu.backward();
        let dx_cpu = x_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_cpu = w_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let db_cpu = b_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let y_cpu_v = y_cpu.into_data().to_vec::<f32>().unwrap();

        // Metal #[cube(launch)] fused kernel
        let gpu_dev = WgpuDevice::DefaultDevice;
        let x_gpu = Tensor::<MetalAd, 3>::from_data(TensorData::new(x_vals, [b, l, c]), &gpu_dev)
            .require_grad();
        let w_gpu = Tensor::<MetalAd, 3>::from_data(TensorData::new(w_vals, [c, 1, k]), &gpu_dev)
            .require_grad();
        let b_gpu =
            Tensor::<MetalAd, 1>::from_data(TensorData::new(b_vals, [c]), &gpu_dev).require_grad();
        let go_gpu = Tensor::<MetalAd, 3>::from_data(TensorData::new(go_vals, [b, l, c]), &gpu_dev);

        let y_gpu = causal_conv1d_silu(x_gpu.clone(), w_gpu.clone(), b_gpu.clone());
        let loss_gpu = (y_gpu.clone() * go_gpu).sum();
        let grads_gpu = loss_gpu.backward();
        let dx_gpu = x_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_gpu = w_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let db_gpu = b_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let y_gpu_v = y_gpu.into_data().to_vec::<f32>().unwrap();

        assert_allclose(&y_gpu_v, &y_cpu_v, 1e-4, 1e-4, "causal_conv1d_silu fwd");
        assert_allclose(&dx_gpu, &dx_cpu, 1e-4, 1e-4, "causal_conv1d_silu dx");
        assert_allclose(&dw_gpu, &dw_cpu, 1e-4, 1e-4, "causal_conv1d_silu dw");
        assert_allclose(&db_gpu, &db_cpu, 1e-4, 1e-4, "causal_conv1d_silu db");
    }

    #[test]
    fn metal_ssd_prefix_sum_and_lmask_match_cpu_ref_fwd_and_bwd() {
        let bc = 4usize;
        let h = 4usize;
        let q = 16usize;

        // Negative decay inputs matching dt * (-exp(a_log))
        let g_vals: Vec<f32> = (0..bc * h * q)
            .map(|i| -0.01 - ((i * 11 % 23) as f32) * 0.005)
            .collect();
        let gl_vals: Vec<f32> = (0..bc * h * q * q)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.02)
            .collect();

        // CPU reference
        let cpu_dev = Default::default();
        let g_cpu =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(g_vals.clone(), [bc, h, q]), &cpu_dev)
                .require_grad();
        let gl_cpu = Tensor::<CpuAd, 4>::from_data(
            TensorData::new(gl_vals.clone(), [bc, h, q, q]),
            &cpu_dev,
        );
        let tril = Tensor::<CpuAd, 2>::ones([q, q], &cpu_dev).tril(0);
        let cs_cpu = g_cpu
            .clone()
            .reshape([bc * h, q])
            .matmul(tril.clone().transpose())
            .reshape([bc, h, q]);
        let diff_cpu = cs_cpu.clone().unsqueeze_dim::<4>(3) - cs_cpu.clone().unsqueeze_dim::<4>(2);
        let lm_cpu = diff_cpu.clamp_max(0.0).exp() * tril.reshape([1, 1, q, q]);
        let loss_cpu = (lm_cpu.clone() * gl_cpu).sum();
        let grads_cpu = loss_cpu.backward();
        let dg_cpu = g_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let cs_cpu_v = cs_cpu.into_data().to_vec::<f32>().unwrap();
        let lm_cpu_v = lm_cpu.into_data().to_vec::<f32>().unwrap();

        // Metal #[cube(launch)] fused split-SSD kernels
        let gpu_dev = WgpuDevice::DefaultDevice;
        let g_gpu = Tensor::<MetalAd, 3>::from_data(TensorData::new(g_vals, [bc, h, q]), &gpu_dev)
            .require_grad();
        let gl_gpu =
            Tensor::<MetalAd, 4>::from_data(TensorData::new(gl_vals, [bc, h, q, q]), &gpu_dev);
        let cs_gpu = ssd_prefix_sum(g_gpu.clone());
        let lm_gpu = ssd_lmask(cs_gpu.clone());
        let loss_gpu = (lm_gpu.clone() * gl_gpu).sum();
        let grads_gpu = loss_gpu.backward();
        let dg_gpu = g_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let cs_gpu_v = cs_gpu.into_data().to_vec::<f32>().unwrap();
        let lm_gpu_v = lm_gpu.into_data().to_vec::<f32>().unwrap();

        assert_allclose(&cs_gpu_v, &cs_cpu_v, 1e-4, 1e-4, "ssd_prefix_sum fwd");
        assert_allclose(&lm_gpu_v, &lm_cpu_v, 1e-4, 1e-4, "ssd_lmask fwd");
        assert_allclose(&dg_gpu, &dg_cpu, 1e-4, 1e-4, "ssd split bwd dg");
    }

    #[test]
    fn metal_ssd_state_pass_matches_cpu_ref_fwd_and_bwd() {
        let b = 2usize;
        let c = 5usize;
        let h = 4usize;
        let p = 8usize;
        let n = 6usize;

        let sl_vals: Vec<f32> = (0..b * c * h * p * n)
            .map(|i| ((i * 19 % 37) as f32 - 18.0) * 0.04)
            .collect();
        let cd_vals: Vec<f32> = (0..b * c * h)
            .map(|i| 0.4 + ((i * 11 % 19) as f32) * 0.03)
            .collect();
        let gp_vals: Vec<f32> = (0..b * c * h * p * n)
            .map(|i| ((i * 23 % 41) as f32 - 20.0) * 0.03)
            .collect();

        // CPU reference via ssd_state_pass on NdArray<f32>
        let cpu_dev = Default::default();
        let sl_cpu = Tensor::<CpuAd, 5>::from_data(
            TensorData::new(sl_vals.clone(), [b, c, h, p, n]),
            &cpu_dev,
        )
        .require_grad();
        let cd_cpu =
            Tensor::<CpuAd, 3>::from_data(TensorData::new(cd_vals.clone(), [b, c, h]), &cpu_dev)
                .require_grad();
        let gp_cpu = Tensor::<CpuAd, 5>::from_data(
            TensorData::new(gp_vals.clone(), [b, c, h, p, n]),
            &cpu_dev,
        );
        let out_cpu = ssd_state_pass(sl_cpu.clone(), cd_cpu.clone());
        let loss_cpu = (out_cpu.clone() * gp_cpu).sum();
        let grads_cpu = loss_cpu.backward();
        let dsl_cpu = sl_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dcd_cpu = cd_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let out_cpu_v = out_cpu.into_data().to_vec::<f32>().unwrap();

        // Metal #[cube(launch)] fused ssd_state_pass
        let gpu_dev = WgpuDevice::DefaultDevice;
        let sl_gpu =
            Tensor::<MetalAd, 5>::from_data(TensorData::new(sl_vals, [b, c, h, p, n]), &gpu_dev)
                .require_grad();
        let cd_gpu = Tensor::<MetalAd, 3>::from_data(TensorData::new(cd_vals, [b, c, h]), &gpu_dev)
            .require_grad();
        let gp_gpu =
            Tensor::<MetalAd, 5>::from_data(TensorData::new(gp_vals, [b, c, h, p, n]), &gpu_dev);
        let out_gpu = ssd_state_pass(sl_gpu.clone(), cd_gpu.clone());
        let loss_gpu = (out_gpu.clone() * gp_gpu).sum();
        let grads_gpu = loss_gpu.backward();
        let dsl_gpu = sl_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dcd_gpu = cd_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let out_gpu_v = out_gpu.into_data().to_vec::<f32>().unwrap();

        assert_allclose(&out_gpu_v, &out_cpu_v, 1e-4, 1e-4, "ssd_state_pass fwd");
        assert_allclose(&dsl_gpu, &dsl_cpu, 1e-4, 1e-4, "ssd_state_pass bwd d_sl");
        assert_allclose(&dcd_gpu, &dcd_cpu, 1e-4, 1e-4, "ssd_state_pass bwd d_cd");
    }

    #[test]
    fn metal_rms_norm_matches_cpu_ref_fwd_and_bwd() {
        let rows = 12usize;
        let d = 64usize;
        let eps = 1e-5_f32;

        let x_vals: Vec<f32> = (0..rows * d)
            .map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.08)
            .collect();
        let w_vals: Vec<f32> = (0..d)
            .map(|i| 0.8 + ((i * 13 % 23) as f32) * 0.02)
            .collect();
        let go_vals: Vec<f32> = (0..rows * d)
            .map(|i| ((i * 29 % 37) as f32 - 18.0) * 0.05)
            .collect();

        let cpu_dev = Default::default();
        let x_cpu =
            Tensor::<CpuAd, 2>::from_data(TensorData::new(x_vals.clone(), [rows, d]), &cpu_dev)
                .require_grad();
        let w_cpu = Tensor::<CpuAd, 1>::from_data(TensorData::new(w_vals.clone(), [d]), &cpu_dev)
            .require_grad();
        let go_cpu =
            Tensor::<CpuAd, 2>::from_data(TensorData::new(go_vals.clone(), [rows, d]), &cpu_dev);
        let out_cpu = rms_norm_2d(x_cpu.clone(), w_cpu.clone(), eps);
        let grads_cpu = (out_cpu.clone() * go_cpu).sum().backward();
        let dx_cpu = x_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_cpu = w_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let out_cpu_v = out_cpu.into_data().to_vec::<f32>().unwrap();

        let gpu_dev = WgpuDevice::DefaultDevice;
        let x_gpu = Tensor::<MetalAd, 2>::from_data(TensorData::new(x_vals, [rows, d]), &gpu_dev)
            .require_grad();
        let w_gpu =
            Tensor::<MetalAd, 1>::from_data(TensorData::new(w_vals, [d]), &gpu_dev).require_grad();
        let go_gpu = Tensor::<MetalAd, 2>::from_data(TensorData::new(go_vals, [rows, d]), &gpu_dev);
        let out_gpu = rms_norm_2d(x_gpu.clone(), w_gpu.clone(), eps);
        let grads_gpu = (out_gpu.clone() * go_gpu).sum().backward();
        let dx_gpu = x_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dw_gpu = w_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let out_gpu_v = out_gpu.into_data().to_vec::<f32>().unwrap();

        assert_allclose(&out_gpu_v, &out_cpu_v, 1e-4, 1e-4, "rms_norm fwd");
        assert_allclose(&dx_gpu, &dx_cpu, 1e-4, 1e-4, "rms_norm bwd dx");
        assert_allclose(&dw_gpu, &dw_cpu, 1e-4, 1e-4, "rms_norm bwd dw");
    }

    #[test]
    fn moe_routing_maps_and_permute_unpermute_metal_matches_cpu() {
        let cpu_dev = Default::default();
        let gpu_dev = WgpuDevice::default();

        // Multi-tile: N = 140, K = 3 => M = 420 (> 256, exercises 2 tiles + tail padding).
        // Also tests both lossless capacity (C = 140) and overflow capacity (C = 32).
        for capacity in [140usize, 32usize] {
            let n = 140usize;
            let k = 3usize;
            let e = 8usize;
            let d = 64usize;

            let topk_data: Vec<i64> = (0..n)
                .flat_map(|t| {
                    let e0 = ((t * 5 + 1) % e) as i64;
                    let e1 = ((e0 as usize + 1 + (t % 3)) % e) as i64;
                    let e2 = ((e1 as usize + 1 + (t % 2)) % e) as i64;
                    [e0, e1, e2]
                })
                .collect();
            let x_data: Vec<f32> = (0..n * d)
                .map(|i| ((i * 13 % 47) as f32 - 23.0) * 0.04)
                .collect();
            let w_data: Vec<f32> = (0..n * k)
                .map(|i| 0.1 + ((i * 7 % 19) as f32) * 0.04)
                .collect();
            let scale_data: Vec<f32> = (0..n * d)
                .map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.03)
                .collect();

            // CPU
            let topk_c = Tensor::<CpuAd, 2, Int>::from_data(
                TensorData::new(topk_data.clone(), [n, k]),
                &cpu_dev,
            );
            let maps_c = moe_build_routing_maps(topk_c, e, capacity);
            let x_c =
                Tensor::<CpuAd, 2>::from_data(TensorData::new(x_data.clone(), [n, d]), &cpu_dev)
                    .require_grad();
            let w_c =
                Tensor::<CpuAd, 2>::from_data(TensorData::new(w_data.clone(), [n, k]), &cpu_dev)
                    .require_grad();
            let x_perm_c = moe_permute(
                x_c.clone(),
                maps_c.gather_idx.clone(),
                maps_c.scatter_idx.clone(),
            );
            let y_perm_c = x_perm_c.clone() * 1.5 - 0.25;
            let out_c = moe_unpermute_combine(
                y_perm_c,
                maps_c.scatter_idx.clone(),
                maps_c.gather_idx.clone(),
                maps_c.gather_k.clone(),
                w_c.clone(),
            );
            let sc_c = Tensor::<CpuAd, 2>::from_data(
                TensorData::new(scale_data.clone(), [n, d]),
                &cpu_dev,
            );
            let g_c = (out_c.clone() * sc_c).sum().backward();

            // Metal (Wgpu<f32, i32> + Fusion + CubeCL)
            let topk_g = Tensor::<MetalAd, 2, Int>::from_data(
                TensorData::new(
                    topk_data.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                    [n, k],
                ),
                &gpu_dev,
            );
            let maps_g = moe_build_routing_maps(topk_g, e, capacity);
            let x_g = Tensor::<MetalAd, 2>::from_data(TensorData::new(x_data, [n, d]), &gpu_dev)
                .require_grad();
            let w_g = Tensor::<MetalAd, 2>::from_data(TensorData::new(w_data, [n, k]), &gpu_dev)
                .require_grad();
            let x_perm_g = moe_permute(
                x_g.clone(),
                maps_g.gather_idx.clone(),
                maps_g.scatter_idx.clone(),
            );
            let y_perm_g = x_perm_g.clone() * 1.5 - 0.25;
            let out_g = moe_unpermute_combine(
                y_perm_g,
                maps_g.scatter_idx.clone(),
                maps_g.gather_idx.clone(),
                maps_g.gather_k.clone(),
                w_g.clone(),
            );
            let sc_g =
                Tensor::<MetalAd, 2>::from_data(TensorData::new(scale_data, [n, d]), &gpu_dev);
            let g_g = (out_g.clone() * sc_g).sum().backward();

            // Exact integer map equality
            assert_eq!(
                maps_g
                    .gather_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .gather_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "gather_idx mismatch (cap={capacity})"
            );
            assert_eq!(
                maps_g
                    .gather_k
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .gather_k
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "gather_k mismatch (cap={capacity})"
            );
            assert_eq!(
                maps_g
                    .scatter_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .scatter_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "scatter_idx mismatch (cap={capacity})"
            );
            assert_allclose(
                &maps_g.loads.into_data().to_vec::<f32>().unwrap(),
                &maps_c.loads.into_data().to_vec::<f32>().unwrap(),
                1e-5,
                1e-5,
                &format!("moe loads cap={capacity}"),
            );
            assert_allclose(
                &x_perm_g.into_data().to_vec::<f32>().unwrap(),
                &x_perm_c.into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("moe permute fwd cap={capacity}"),
            );
            assert_allclose(
                &out_g.into_data().to_vec::<f32>().unwrap(),
                &out_c.into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("moe unpermute fwd cap={capacity}"),
            );
            assert_allclose(
                &x_g.grad(&g_g).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("moe bwd dx cap={capacity}"),
            );
            assert_allclose(
                &w_g.grad(&g_g).unwrap().into_data().to_vec::<f32>().unwrap(),
                &w_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("moe bwd dw cap={capacity}"),
            );
        }
    }

    #[test]
    fn moe_adversarial_boundaries_skew_large_experts_and_oob_metal_matches_cpu() {
        let cpu_dev = Default::default();
        let gpu_dev = WgpuDevice::default();

        struct Case {
            label: &'static str,
            n: usize,
            k: usize,
            e: usize,
            capacity: usize,
            topk_data: Vec<i64>,
        }
        let mut cases: Vec<Case> = Vec::new();

        // 1. Exact tile boundary M = 256 with n_experts = 260 (> 256).
        let topk_256: Vec<i64> = (0..128)
            .flat_map(|t| [((t * 3) % 260) as i64, ((t * 7 + 130) % 260) as i64])
            .collect();
        cases.push(Case {
            label: "m256_e260",
            n: 128,
            k: 2,
            e: 260,
            capacity: 4,
            topk_data: topk_256,
        });

        // 2. Multi-tile boundary M = 257 with extreme skew (all tokens to expert 0) & overflow (cap=32).
        let topk_skew = vec![0i64; 257];
        cases.push(Case {
            label: "m257_extreme_skew_overflow",
            n: 257,
            k: 1,
            e: 8,
            capacity: 32,
            topk_data: topk_skew,
        });

        // 3. Out-of-range expert indices (-1 and n_experts) mixed with valid routes across 2 tiles.
        let topk_oob: Vec<i64> = (0..260)
            .map(|i| match i % 5 {
                0 => -1i64,
                1 => 8i64, // == n_experts (out of range)
                _ => (i % 8) as i64,
            })
            .collect();
        cases.push(Case {
            label: "m260_oob_indices",
            n: 130,
            k: 2,
            e: 8,
            capacity: 32,
            topk_data: topk_oob,
        });

        let d = 32usize;
        for Case {
            label,
            n,
            k,
            e,
            capacity,
            topk_data,
        } in cases
        {
            let x_data: Vec<f32> = (0..n * d)
                .map(|i| ((i * 13 % 47) as f32 - 23.0) * 0.04)
                .collect();
            let w_data: Vec<f32> = (0..n * k)
                .map(|i| 0.1 + ((i * 7 % 19) as f32) * 0.04)
                .collect();
            let scale_data: Vec<f32> = (0..n * d)
                .map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.03)
                .collect();

            // CPU
            let topk_c = Tensor::<CpuAd, 2, Int>::from_data(
                TensorData::new(topk_data.clone(), [n, k]),
                &cpu_dev,
            );
            let maps_c = moe_build_routing_maps(topk_c, e, capacity);
            let x_c =
                Tensor::<CpuAd, 2>::from_data(TensorData::new(x_data.clone(), [n, d]), &cpu_dev)
                    .require_grad();
            let w_c =
                Tensor::<CpuAd, 2>::from_data(TensorData::new(w_data.clone(), [n, k]), &cpu_dev)
                    .require_grad();
            let x_perm_c = moe_permute(
                x_c.clone(),
                maps_c.gather_idx.clone(),
                maps_c.scatter_idx.clone(),
            );
            let y_perm_c = x_perm_c.clone() * 1.25 + 0.1;
            let out_c = moe_unpermute_combine(
                y_perm_c,
                maps_c.scatter_idx.clone(),
                maps_c.gather_idx.clone(),
                maps_c.gather_k.clone(),
                w_c.clone(),
            );
            let sc_c = Tensor::<CpuAd, 2>::from_data(
                TensorData::new(scale_data.clone(), [n, d]),
                &cpu_dev,
            );
            let g_c = (out_c.clone() * sc_c).sum().backward();

            // Metal
            let topk_g = Tensor::<MetalAd, 2, Int>::from_data(
                TensorData::new(
                    topk_data.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                    [n, k],
                ),
                &gpu_dev,
            );
            let maps_g = moe_build_routing_maps(topk_g, e, capacity);
            let x_g = Tensor::<MetalAd, 2>::from_data(TensorData::new(x_data, [n, d]), &gpu_dev)
                .require_grad();
            let w_g = Tensor::<MetalAd, 2>::from_data(TensorData::new(w_data, [n, k]), &gpu_dev)
                .require_grad();
            let x_perm_g = moe_permute(
                x_g.clone(),
                maps_g.gather_idx.clone(),
                maps_g.scatter_idx.clone(),
            );
            let y_perm_g = x_perm_g.clone() * 1.25 + 0.1;
            let out_g = moe_unpermute_combine(
                y_perm_g,
                maps_g.scatter_idx.clone(),
                maps_g.gather_idx.clone(),
                maps_g.gather_k.clone(),
                w_g.clone(),
            );
            let sc_g =
                Tensor::<MetalAd, 2>::from_data(TensorData::new(scale_data, [n, d]), &gpu_dev);
            let g_g = (out_g.clone() * sc_g).sum().backward();

            assert_eq!(
                maps_g
                    .gather_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .gather_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "{label}: gather_idx mismatch"
            );
            assert_eq!(
                maps_g
                    .gather_k
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .gather_k
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "{label}: gather_k mismatch"
            );
            assert_eq!(
                maps_g
                    .scatter_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                maps_c
                    .scatter_idx
                    .into_data()
                    .convert::<i64>()
                    .to_vec::<i64>()
                    .unwrap(),
                "{label}: scatter_idx mismatch"
            );
            assert_allclose(
                &maps_g.loads.into_data().to_vec::<f32>().unwrap(),
                &maps_c.loads.into_data().to_vec::<f32>().unwrap(),
                1e-5,
                1e-5,
                &format!("{label}: loads"),
            );
            assert_allclose(
                &out_g.into_data().to_vec::<f32>().unwrap(),
                &out_c.into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("{label}: unpermute fwd"),
            );
            assert_allclose(
                &x_g.grad(&g_g).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("{label}: bwd dx"),
            );
            assert_allclose(
                &w_g.grad(&g_g).unwrap().into_data().to_vec::<f32>().unwrap(),
                &w_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap(),
                1e-4,
                1e-4,
                &format!("{label}: bwd dw"),
            );
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
mod moe_cpu_tests {
    use burn::backend::{Autodiff, NdArray};
    use burn::tensor::{Int, TensorData};

    use super::*;
    use crate::conformance::assert_allclose;

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn moe_permute_unpermute_cpu_roundtrip_and_grad_finite() {
        let dev = Default::default();
        let n = 16usize;
        let k = 2usize;
        let e = 4usize;
        let d = 8usize;
        let topk: Vec<i64> = (0..n)
            .flat_map(|t| [(t % e) as i64, ((t + 1) % e) as i64])
            .collect();
        let topk_t = Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(topk, [n, k]), &dev);
        let maps = moe_build_routing_maps(topk_t, e, n);
        let loads = maps.loads.into_data().to_vec::<f32>().unwrap();
        assert_eq!(loads, vec![8.0, 8.0, 8.0, 8.0]);

        let x_data: Vec<f32> = (0..n * d).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let w_data: Vec<f32> = vec![0.5; n * k];
        let x = Tensor::<CpuAd, 2>::from_data(TensorData::new(x_data.clone(), [n, d]), &dev)
            .require_grad();
        let w = Tensor::<CpuAd, 2>::from_data(TensorData::new(w_data, [n, k]), &dev).require_grad();
        let x_perm = moe_permute(x.clone(), maps.gather_idx.clone(), maps.scatter_idx.clone());
        // With identity expert and weights summing to 1.0 per token, unpermute recovers x.
        let out = moe_unpermute_combine(
            x_perm,
            maps.scatter_idx,
            maps.gather_idx,
            maps.gather_k,
            w.clone(),
        );
        assert_allclose(
            &out.clone().into_data().to_vec::<f32>().unwrap(),
            &x_data,
            1e-5,
            1e-5,
            "moe identity roundtrip",
        );
        let g = out.sum().backward();
        let dx = x.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
        assert_allclose(&dx, &vec![1.0f32; n * d], 1e-5, 1e-5, "moe identity dx");
        let dw = w.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(dw.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_bf16_tests {
    use burn::backend::cuda::CudaDevice;
    use burn::backend::{Autodiff, Cuda};
    use burn::tensor::{bf16, Int, TensorData};

    use super::*;
    use crate::conformance::toy_test_config;
    use crate::model::{softplus, GorgonMambaLm};
    use crate::optim::chunked_linear_cross_entropy;

    type CudaBf16Ad = Autodiff<Cuda<bf16, i32>>;

    fn assert_all_finite(label: &str, vals: &[f32]) {
        let bad: Vec<(usize, f32)> = vals
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, v)| !v.is_finite())
            .take(8)
            .collect();
        assert!(bad.is_empty(), "{label} has non-finite values: {bad:?}");
    }

    #[test]
    fn cuda_bf16_isolate_ssm_primitives() {
        let dev = CudaDevice::new(0);
        let bc = 32usize;
        let h = 24usize;
        let q = 64usize;

        let dt_raw: Vec<f32> = (0..bc * q * h)
            .map(|i| -5.0 + ((i * 19 % 97) as f32) * 0.08)
            .collect();
        let a_raw: Vec<f32> = (1..=h).map(|i| (i as f32).ln()).collect();
        let dt_t = Tensor::<CudaBf16Ad, 3>::from_data(TensorData::new(dt_raw, [bc, q, h]), &dev)
            .require_grad();
        let a_t =
            Tensor::<CudaBf16Ad, 1>::from_data(TensorData::new(a_raw, [h]), &dev).require_grad();

        let delta = softplus(dt_t.clone());
        let a = a_t.clone().exp().neg();
        let g_c = (delta * a.reshape([1, 1, h])).swap_dims(1, 2);
        let cs = ssd_prefix_sum(g_c);
        let lmask = ssd_lmask(cs.clone());
        let tot = cs.clone().slice([0..bc, 0..h, (q - 1)..q]);
        let out_decay = cs.clone().clamp_max(0.0).exp();
        let chunk_decay = tot.clone().clamp_max(0.0).exp().reshape([2, 16, h]);
        let end_decay = (tot - cs).clamp_max(0.0).exp();

        let sl_vals: Vec<f32> = (0..2 * 16 * h * 64 * 16)
            .map(|i| ((i * 17 % 37) as f32 - 18.0) * 0.01)
            .collect();
        let sl_t =
            Tensor::<CudaBf16Ad, 5>::from_data(TensorData::new(sl_vals, [2, 16, h, 64, 16]), &dev)
                .require_grad();
        let prev = ssd_state_pass(sl_t.clone(), chunk_decay);

        let loss = lmask.sum() + out_decay.sum() + end_decay.sum() + prev.sum();
        let grads = loss.backward();
        assert_all_finite(
            "prim.a_log.grad",
            &a_t.grad(&grads)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap(),
        );
        assert_all_finite(
            "prim.dt.grad",
            &dt_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap(),
        );
        assert_all_finite(
            "prim.s_local.grad",
            &sl_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap(),
        );
    }

    #[test]
    fn cuda_bf16_poc_2l_grad_check() {
        let dev = CudaDevice::new(0);
        let mut cfg = toy_test_config();
        cfg.d_model = 256;
        cfg.n_layers = 2;
        cfg.d_state = 16;
        cfg.head_dim = 64;
        cfg.vocab_size = 4096;
        cfg.seq_len = 256;
        let b = 2usize;
        let l = cfg.seq_len;
        for &q_chunk in &[64usize, 256usize] {
            cfg.chunk_size = Some(q_chunk);
            cfg.validate().unwrap();
            let model = GorgonMambaLm::<CudaBf16Ad>::init(&cfg, 0, &dev);
            let inputs: Vec<i64> = (0..b * l)
                .map(|i| ((i % 32) * 3 + 7) as i64 % 256)
                .collect();
            let targets: Vec<i64> = (0..b * l)
                .map(|i| (((i + 1) % 32) * 3 + 7) as i64 % 256)
                .collect();
            let inp =
                Tensor::<CudaBf16Ad, 2, Int>::from_data(TensorData::new(inputs, [b, l]), &dev);
            let hidden = model.forward_hidden(inp, None);
            let loss =
                chunked_linear_cross_entropy(hidden, model.embedding.val(), &targets, 256, &dev);
            let loss_v = loss
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap()[0];
            assert!(loss_v.is_finite(), "q={q_chunk}: non-finite loss {loss_v}");
            let grads = loss.backward();
            for (li, layer) in model.layers.iter().enumerate() {
                assert_all_finite(
                    &format!("q={q_chunk} L{li}.a_log.grad"),
                    &layer
                        .a_log
                        .grad(&grads)
                        .unwrap()
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .unwrap(),
                );
                assert_all_finite(
                    &format!("q={q_chunk} L{li}.conv_weight.grad"),
                    &layer
                        .conv_weight
                        .grad(&grads)
                        .unwrap()
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .unwrap(),
                );
            }
        }
    }
}
