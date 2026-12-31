//! GPU-indexed batched top-k active-expert W4A16 MoE GEMV kernels (zero host syncs).
//!
//! Executes an entire MoE layer's `M=1` active experts (`top_k` routed experts + optional shared
//! expert) in **2 GPU launches**:
//! 1. `indexed_w4_moe_gate_up_silu_kernel`: computes `hidden[slot, r] = SiLU(gate[e, r] · x) * (up[e, r] · x)`
//!    for every active slot `slot in 0..k_active`, reading `expert_ids[slot]` directly on GPU.
//! 2. `indexed_w4_moe_down_combine_kernel`: computes `out[r] = sum_{slot} weights[slot] * (down[e, r] · hidden[slot])`
//!    directly into `[d_model]`, reading `expert_ids[slot]` and `expert_weights[slot]` on GPU.

use crate::w4_gemv::w4_affine_g64_gemv_cpu;

/// Portable CPU reference for batched active-expert W4A16 SwiGLU MoE (`M=1`).
///
/// - `x`: `[d_in]`
/// - `gate_packed`, `up_packed`: `[n_experts * d_ff * (d_in / 8)]`
/// - `gate_sb`, `up_sb`: `[n_experts * d_ff * (d_in / 64)]`
/// - `down_packed`: `[n_experts * d_out * (d_ff / 8)]`
/// - `down_sb`: `[n_experts * d_out * (d_ff / 64)]`
/// - `expert_ids`: `[k_active]` indices into `0..n_experts`
/// - `expert_weights`: `[k_active]` routing weights (use `1.0` for a shared expert slot)
#[allow(clippy::too_many_arguments)]
pub fn indexed_w4_moe_cpu(
    x: &[f32],
    gate_packed: &[u32],
    gate_sb: &[u32],
    up_packed: &[u32],
    up_sb: &[u32],
    down_packed: &[u32],
    down_sb: &[u32],
    expert_ids: &[u32],
    expert_weights: &[f32],
    d_in: usize,
    d_ff: usize,
    d_out: usize,
) -> Vec<f32> {
    let k_active = expert_ids.len();
    assert_eq!(expert_weights.len(), k_active);
    let in_words = d_in / 8;
    let in_groups = d_in / 64;
    let ff_words = d_ff / 8;
    let ff_groups = d_ff / 64;

    let mut out = vec![0.0_f32; d_out];
    for slot in 0..k_active {
        let e = expert_ids[slot] as usize;
        let w = expert_weights[slot];
        let gp = &gate_packed[e * d_ff * in_words..(e + 1) * d_ff * in_words];
        let gs = &gate_sb[e * d_ff * in_groups..(e + 1) * d_ff * in_groups];
        let up = &up_packed[e * d_ff * in_words..(e + 1) * d_ff * in_words];
        let us = &up_sb[e * d_ff * in_groups..(e + 1) * d_ff * in_groups];

        let g_vec = w4_affine_g64_gemv_cpu(x, gp, gs, d_ff, d_in);
        let u_vec = w4_affine_g64_gemv_cpu(x, up, us, d_ff, d_in);
        let hidden: Vec<f32> = g_vec
            .iter()
            .zip(u_vec.iter())
            .map(|(&gv, &uv)| {
                let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                (gv * sig) * uv
            })
            .collect();

        let dp = &down_packed[e * d_out * ff_words..(e + 1) * d_out * ff_words];
        let ds = &down_sb[e * d_out * ff_groups..(e + 1) * d_out * ff_groups];
        let d_vec = w4_affine_g64_gemv_cpu(&hidden, dp, ds, d_out, d_ff);
        for (o, &dv) in out.iter_mut().zip(d_vec.iter()) {
            *o += w * dv;
        }
    }
    out
}

/// Portable CPU reference for MoE router top-k selection (`M=1`) with optional `route_bias` and
/// `n_shared` appended shared-expert slots (`id = n_experts + s`, `weight = 1.0`).
pub fn moe_router_topk_cpu(
    logits: &[f32],
    route_bias: Option<&[f32]>,
    top_k: usize,
    n_shared: usize,
) -> (Vec<u32>, Vec<f32>) {
    let n_experts = logits.len();
    let k = top_k.min(n_experts);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_e: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();

    let scores: Vec<f32> = match route_bias {
        Some(bias) => logits
            .iter()
            .zip(bias.iter())
            .map(|(&l, &b)| l + b)
            .collect(),
        None => probs.clone(),
    };

    let mut order: Vec<usize> = (0..n_experts).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut top_ids: Vec<usize> = order[..k].to_vec();
    top_ids.sort_unstable();

    let raw_sum: f32 = top_ids.iter().map(|&id| probs[id]).sum();
    let denom = if raw_sum > 1e-12 { raw_sum } else { 1.0 };

    let mut ids_out = Vec::with_capacity(k + n_shared);
    let mut w_out = Vec::with_capacity(k + n_shared);
    for &id in &top_ids {
        ids_out.push(id as u32);
        w_out.push(probs[id] / denom);
    }
    for s in 0..n_shared {
        ids_out.push((n_experts + s) as u32);
        w_out.push(1.0_f32);
    }
    (ids_out, w_out)
}

#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod gpu {
    use crate::w4_gemv::gpu::unpack_f16_lo;
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use cubecl::prelude::*;

    /// Launch 1 of 2: Fused GPU-indexed `gate_proj` + `up_proj` + `SiLU(gate) * up` for `k_active`
    /// experts in parallel (`CUBE_POS_Y` = expert slot `0..k_active`).
    ///
    /// - `CubeDim::new_2d(32, 4)` (4 rows per cube, 1 plane per row, computing both `gate` and `up`
    ///   while reusing `x` across both projections in registers).
    #[cube(launch)]
    pub fn indexed_w4_moe_gate_up_silu_kernel(
        x: &Tensor<f32>,
        gate_packed: &Tensor<u32>,
        gate_sb: &Tensor<u32>,
        up_packed: &Tensor<u32>,
        up_sb: &Tensor<u32>,
        expert_ids: &Tensor<i32>,
        hidden: &mut Tensor<f32>,
        #[comptime] d_ff: u32,
        #[comptime] d_in: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let local_r = UNIT_POS_Y as usize; // 0..4
        let row = (CUBE_POS_X as usize) * 4usize + local_r;
        let slot = CUBE_POS_Y as usize;
        let d_ff_u = d_ff as usize;
        let n_words = (d_in / 8u32) as usize;
        let n_groups = (d_in / 64u32) as usize;

        let e = expert_ids[slot] as usize;
        let mut acc_g = 0.0_f32;
        let mut acc_u = 0.0_f32;

        if row < d_ff_u {
            let row_global = e * d_ff_u + row;
            let p_base = row_global * n_words;
            let g_base = row_global * n_groups;

            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 8usize;
                let c0 = w_idx * 8usize;
                let x0 = x[c0];
                let x1 = x[c0 + 1usize];
                let x2 = x[c0 + 2usize];
                let x3 = x[c0 + 3usize];
                let x4 = x[c0 + 4usize];
                let x5 = x[c0 + 5usize];
                let x6 = x[c0 + 6usize];
                let x7 = x[c0 + 7usize];
                let sum_x = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

                let wg = gate_packed[p_base + w_idx];
                let sbg = gate_sb[g_base + g];
                let sg = unpack_f16_lo(sbg & 0xFFFFu32);
                let bg = unpack_f16_lo((sbg >> 16u32) & 0xFFFFu32);
                let dqg = x0 * f32::cast_from(wg & 0xFu32)
                    + x1 * f32::cast_from((wg >> 4u32) & 0xFu32)
                    + x2 * f32::cast_from((wg >> 8u32) & 0xFu32)
                    + x3 * f32::cast_from((wg >> 12u32) & 0xFu32)
                    + x4 * f32::cast_from((wg >> 16u32) & 0xFu32)
                    + x5 * f32::cast_from((wg >> 20u32) & 0xFu32)
                    + x6 * f32::cast_from((wg >> 24u32) & 0xFu32)
                    + x7 * f32::cast_from((wg >> 28u32) & 0xFu32);
                acc_g += sg * dqg + bg * sum_x;

                let wu = up_packed[p_base + w_idx];
                let sbu = up_sb[g_base + g];
                let su = unpack_f16_lo(sbu & 0xFFFFu32);
                let bu = unpack_f16_lo((sbu >> 16u32) & 0xFFFFu32);
                let dqu = x0 * f32::cast_from(wu & 0xFu32)
                    + x1 * f32::cast_from((wu >> 4u32) & 0xFu32)
                    + x2 * f32::cast_from((wu >> 8u32) & 0xFu32)
                    + x3 * f32::cast_from((wu >> 12u32) & 0xFu32)
                    + x4 * f32::cast_from((wu >> 16u32) & 0xFu32)
                    + x5 * f32::cast_from((wu >> 20u32) & 0xFu32)
                    + x6 * f32::cast_from((wu >> 24u32) & 0xFu32)
                    + x7 * f32::cast_from((wu >> 28u32) & 0xFu32);
                acc_u += su * dqu + bu * sum_x;

                w_idx += 32usize;
            }
        }

        let tg = plane_sum(acc_g);
        let tu = plane_sum(acc_u);

        if tid == 0usize && row < d_ff_u {
            let sig = 1.0_f32 / (1.0_f32 + f32::exp(-tg));
            hidden[slot * d_ff_u + row] = (tg * sig) * tu;
        }
    }

    /// Launch 2 of 2: Fused GPU-indexed `down_proj` + weighted sum across all `k_active` experts.
    ///
    /// - `hidden`: `[k_active * d_ff]` (`f32`)
    /// - `out`: `[d_out]` (`f32`)
    /// - `CubeDim::new_2d(32, 4)` (4 output rows per workgroup).
    #[cube(launch)]
    pub fn indexed_w4_moe_down_combine_kernel(
        hidden: &Tensor<f32>,
        down_packed: &Tensor<u32>,
        down_sb: &Tensor<u32>,
        expert_ids: &Tensor<i32>,
        expert_weights: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] d_out: u32,
        #[comptime] d_ff: u32,
        #[comptime] k_active: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let local_r = UNIT_POS_Y as usize; // 0..4
        let row = (CUBE_POS_X as usize) * 4usize + local_r;
        let d_out_u = d_out as usize;
        let d_ff_u = d_ff as usize;
        let n_words = (d_ff / 8u32) as usize;
        let n_groups = (d_ff / 64u32) as usize;

        let mut total_acc = 0.0_f32;

        if row < d_out_u {
            #[unroll]
            for slot in 0..(k_active as usize) {
                let e = expert_ids[slot] as usize;
                let rw = expert_weights[slot];
                let h_base = slot * d_ff_u;
                let row_global = e * d_out_u + row;
                let p_base = row_global * n_words;
                let g_base = row_global * n_groups;

                let mut acc = 0.0_f32;
                let mut w_idx = tid;
                while w_idx < n_words {
                    let g = w_idx / 8usize;
                    let c0 = h_base + w_idx * 8usize;
                    let x0 = hidden[c0];
                    let x1 = hidden[c0 + 1usize];
                    let x2 = hidden[c0 + 2usize];
                    let x3 = hidden[c0 + 3usize];
                    let x4 = hidden[c0 + 4usize];
                    let x5 = hidden[c0 + 5usize];
                    let x6 = hidden[c0 + 6usize];
                    let x7 = hidden[c0 + 7usize];
                    let sum_x = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

                    let wd = down_packed[p_base + w_idx];
                    let sbd = down_sb[g_base + g];
                    let sd = unpack_f16_lo(sbd & 0xFFFFu32);
                    let bd = unpack_f16_lo((sbd >> 16u32) & 0xFFFFu32);
                    let dqd = x0 * f32::cast_from(wd & 0xFu32)
                        + x1 * f32::cast_from((wd >> 4u32) & 0xFu32)
                        + x2 * f32::cast_from((wd >> 8u32) & 0xFu32)
                        + x3 * f32::cast_from((wd >> 12u32) & 0xFu32)
                        + x4 * f32::cast_from((wd >> 16u32) & 0xFu32)
                        + x5 * f32::cast_from((wd >> 20u32) & 0xFu32)
                        + x6 * f32::cast_from((wd >> 24u32) & 0xFu32)
                        + x7 * f32::cast_from((wd >> 28u32) & 0xFu32);
                    acc += sd * dqd + bd * sum_x;

                    w_idx += 32usize;
                }
                total_acc += rw * acc;
            }
        }

        let reduced = plane_sum(total_acc);
        if tid == 0usize && row < d_out_u {
            out[row] = reduced;
        }
    }

    /// Launch both GPU-indexed batched MoE W4A16 kernels (`gate_up_silu` + `down_combine`) with
    /// zero host synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexed_w4_moe<R: CubeRuntime>(
        x: &CubeTensor<R>,
        gate_packed: &CubeTensor<R>,
        gate_sb: &CubeTensor<R>,
        up_packed: &CubeTensor<R>,
        up_sb: &CubeTensor<R>,
        down_packed: &CubeTensor<R>,
        down_sb: &CubeTensor<R>,
        expert_ids: &CubeTensor<R>,
        expert_weights: &CubeTensor<R>,
        hidden_scratch: &CubeTensor<R>,
        out: &CubeTensor<R>,
        d_in: usize,
        d_ff: usize,
        d_out: usize,
        k_active: usize,
    ) {
        let cubes_ff = d_ff.div_ceil(4) as u32;
        indexed_w4_moe_gate_up_silu_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes_ff, k_active as u32, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            gate_packed.clone().into_tensor_arg(),
            gate_sb.clone().into_tensor_arg(),
            up_packed.clone().into_tensor_arg(),
            up_sb.clone().into_tensor_arg(),
            expert_ids.clone().into_tensor_arg(),
            hidden_scratch.clone().into_tensor_arg(),
            d_ff as u32,
            d_in as u32,
        );

        let cubes_out = d_out.div_ceil(4) as u32;
        indexed_w4_moe_down_combine_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes_out, 1, 1),
            CubeDim::new_2d(32, 4),
            hidden_scratch.clone().into_tensor_arg(),
            down_packed.clone().into_tensor_arg(),
            down_sb.clone().into_tensor_arg(),
            expert_ids.clone().into_tensor_arg(),
            expert_weights.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            d_out as u32,
            d_ff as u32,
            k_active as u32,
        );
    }

    /// Single-thread GPU top-k MoE router (`n_experts <= 128`, `M=1`):
    /// Computes `softmax(logits)`, selects `top_k` by `logits + route_bias` (or `probs`),
    /// sorts selected expert IDs ascending, renormalizes weights, and appends `n_shared`
    /// shared-expert slots (`id = n_experts + s`, `weight = 1.0`) — **zero host syncs**.
    #[cube(launch)]
    pub fn moe_router_topk_kernel(
        logits: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        expert_ids_out: &mut Tensor<i32>,
        expert_weights_out: &mut Tensor<f32>,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] has_bias: bool,
    ) {
        if ABSOLUTE_POS != 0usize {
            terminate!();
        }
        let ne = n_experts as usize;
        let k = top_k as usize;
        let ns = n_shared as usize;

        let mut probs = SharedMemory::<f32>::new(128usize);
        let mut scores = SharedMemory::<f32>::new(128usize);
        let mut taken = SharedMemory::<u32>::new(128usize);
        let mut sel = SharedMemory::<u32>::new(16usize);

        let mut max_l = logits[0];
        let mut i = 0usize;
        while i < ne {
            let v = logits[i];
            if v > max_l {
                max_l = v;
            }
            taken[i] = 0u32;
            i += 1usize;
        }

        let mut sum_e = 0.0_f32;
        let mut j = 0usize;
        while j < ne {
            let e = f32::exp(logits[j] - max_l);
            probs[j] = e;
            sum_e += e;
            j += 1usize;
        }

        let mut m = 0usize;
        while m < ne {
            let p = probs[m] / sum_e;
            probs[m] = p;
            if has_bias {
                scores[m] = logits[m] + route_bias[m];
            } else {
                scores[m] = p;
            }
            m += 1usize;
        }

        // Greedy top-k selection
        let mut slot = 0usize;
        while slot < k {
            let mut best_idx = 0usize;
            let mut best_val = 0.0_f32;
            let mut found = false;
            let mut e = 0usize;
            while e < ne {
                if taken[e] == 0u32 {
                    let sc = scores[e];
                    if !found {
                        best_val = sc;
                        best_idx = e;
                        found = true;
                    } else if sc > best_val {
                        best_val = sc;
                        best_idx = e;
                    }
                }
                e += 1usize;
            }
            taken[best_idx] = 1u32;
            sel[slot] = best_idx as u32;
            slot += 1usize;
        }

        // Insertion sort ascending on `sel[0..k]`
        let mut a = 1usize;
        while a < k {
            let key = sel[a];
            let mut b = a;
            while b > 0usize && sel[b - 1usize] > key {
                sel[b] = sel[b - 1usize];
                b -= 1usize;
            }
            sel[b] = key;
            a += 1usize;
        }

        let mut raw_sum = 0.0_f32;
        let mut r = 0usize;
        while r < k {
            raw_sum += probs[sel[r] as usize];
            r += 1usize;
        }
        let mut denom = 1.0_f32;
        if raw_sum > 1.0e-12_f32 {
            denom = raw_sum;
        }

        let mut w_i = 0usize;
        while w_i < k {
            let id = sel[w_i];
            expert_ids_out[w_i] = i32::cast_from(id);
            expert_weights_out[w_i] = probs[id as usize] / denom;
            w_i += 1usize;
        }

        let mut s_i = 0usize;
        while s_i < ns {
            expert_ids_out[k + s_i] = i32::cast_from(n_experts + (s_i as u32));
            expert_weights_out[k + s_i] = 1.0_f32;
            s_i += 1usize;
        }
    }

    /// Launch `moe_router_topk_kernel` on a CubeCL runtime (zero host syncs).
    ///
    /// # Panics
    /// Panics if `n_experts` is not in `1..=128` or `top_k > min(16, n_experts)` to prevent
    /// out-of-bounds shared-memory writes on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_router_topk<R: CubeRuntime>(
        logits: &CubeTensor<R>,
        route_bias: &CubeTensor<R>,
        expert_ids_out: &CubeTensor<R>,
        expert_weights_out: &CubeTensor<R>,
        n_experts: usize,
        top_k: usize,
        n_shared: usize,
        has_bias: bool,
    ) {
        assert!(
            (1..=128).contains(&n_experts),
            "moe_router_topk_kernel requires 1 <= n_experts <= 128, got {n_experts}"
        );
        assert!(
            top_k <= 16 && top_k <= n_experts,
            "moe_router_topk_kernel requires top_k <= min(16, n_experts), got top_k={top_k}, n_experts={n_experts}"
        );
        moe_router_topk_kernel::launch::<R>(
            &logits.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            logits.clone().into_tensor_arg(),
            route_bias.clone().into_tensor_arg(),
            expert_ids_out.clone().into_tensor_arg(),
            expert_weights_out.clone().into_tensor_arg(),
            n_experts as u32,
            top_k as u32,
            n_shared as u32,
            has_bias,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack_f16_pair;
    use half::f16;

    fn make_quant(rows: usize, cols: usize, seed: u32) -> (Vec<u32>, Vec<u32>) {
        let n_words = cols / 8;
        let n_groups = cols / 64;
        let packed = (0..rows * n_words)
            .map(|i| ((i as u32).wrapping_add(seed)).wrapping_mul(2654435761) ^ 0x5A5A_A5A5)
            .collect();
        let sb = (0..rows * n_groups)
            .map(|i| {
                pack_f16_pair(
                    f16::from_f32(0.008 + ((i + seed as usize) % 11) as f32 * 0.0015),
                    f16::from_f32(-0.04 + ((i + seed as usize) % 9) as f32 * 0.007),
                )
            })
            .collect();
        (packed, sb)
    }

    #[test]
    fn indexed_w4_moe_cpu_matches_dense_masked() {
        let (n_exp, d_in, d_ff, d_out) = (8, 128, 128, 128);
        let x: Vec<f32> = (0..d_in)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let (gp, gs) = make_quant(n_exp * d_ff, d_in, 1);
        let (up, us) = make_quant(n_exp * d_ff, d_in, 2);
        let (dp, ds) = make_quant(n_exp * d_out, d_ff, 3);
        let ids = vec![1u32, 4, 6, 2, 7];
        let weights = vec![0.4f32, 0.25, 0.2, 0.15, 1.0];

        let sparse = indexed_w4_moe_cpu(
            &x, &gp, &gs, &up, &us, &dp, &ds, &ids, &weights, d_in, d_ff, d_out,
        );

        // Dense all-expert masked reference
        let all_ids: Vec<u32> = (0..n_exp as u32).collect();
        let mut all_weights = vec![0.0_f32; n_exp];
        for (&id, &w) in ids.iter().zip(weights.iter()) {
            all_weights[id as usize] = w;
        }
        let dense = indexed_w4_moe_cpu(
            &x,
            &gp,
            &gs,
            &up,
            &us,
            &dp,
            &ds,
            &all_ids,
            &all_weights,
            d_in,
            d_ff,
            d_out,
        );
        let scale = dense.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = sparse
            .iter()
            .zip(dense.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel < 1e-6,
            "CPU sparse vs dense MoE mismatch: {max_rel}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_indexed_w4_moe_parity() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        let (n_exp, d_in, d_ff, d_out) = (8, 256, 256, 256);
        let x_h: Vec<f32> = (0..d_in)
            .map(|i| ((i as f32) * 0.029).sin() * 0.4)
            .collect();
        let (gp, gs) = make_quant(n_exp * d_ff, d_in, 11);
        let (up, us) = make_quant(n_exp * d_ff, d_in, 22);
        let (dp, ds) = make_quant(n_exp * d_out, d_ff, 33);
        let ids_u32 = vec![0u32, 3, 5, 7, 2];
        let ids_i32: Vec<i32> = ids_u32.iter().map(|&v| v as i32).collect();
        let weights = vec![0.35f32, 0.30, 0.20, 0.15, 1.0];
        let k_active = ids_u32.len();

        let to_u32_ct = |v: &[u32]| {
            let vi: Vec<i32> = v.iter().map(|&x| x as i32).collect();
            Tensor::<RawMetal, 1, Int>::from_data(TensorData::new(vi, [v.len()]), &dev)
                .into_primitive()
        };

        let x_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(x_h.clone(), [d_in]), &dev)
            .into_primitive()
            .tensor();
        let gp_ct = to_u32_ct(&gp);
        let gs_ct = to_u32_ct(&gs);
        let up_ct = to_u32_ct(&up);
        let us_ct = to_u32_ct(&us);
        let dp_ct = to_u32_ct(&dp);
        let ds_ct = to_u32_ct(&ds);
        let ids_ct =
            Tensor::<RawMetal, 1, Int>::from_data(TensorData::new(ids_i32, [k_active]), &dev)
                .into_primitive();
        let w_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(weights.clone(), [k_active]), &dev)
                .into_primitive()
                .tensor();
        let hidden_ct = Tensor::<RawMetal, 1>::zeros([k_active * d_ff], &dev)
            .into_primitive()
            .tensor();
        let out_ct = Tensor::<RawMetal, 1>::zeros([d_out], &dev)
            .into_primitive()
            .tensor();

        gpu::launch_indexed_w4_moe(
            &x_ct, &gp_ct, &gs_ct, &up_ct, &us_ct, &dp_ct, &ds_ct, &ids_ct, &w_ct, &hidden_ct,
            &out_ct, d_in, d_ff, d_out, k_active,
        );

        let got_bytes = out_ct
            .client
            .read_one(out_ct.handle.clone())
            .expect("read moe");
        let got = f32::from_bytes(&got_bytes);
        let exp = indexed_w4_moe_cpu(
            &x_h, &gp, &gs, &up, &us, &dp, &ds, &ids_u32, &weights, d_in, d_ff, d_out,
        );
        let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel < 1e-4,
            "indexed_w4_moe Metal parity failed: {max_rel}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_moe_router_topk_parity_bias_and_shared() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        for (n_experts, top_k, n_shared, has_bias) in [
            (8usize, 2usize, 0usize, false),
            (8, 2, 1, false),
            (8, 4, 1, true),
            (128, 4, 1, true),
            (128, 4, 0, false),
        ] {
            let logits: Vec<f32> = (0..n_experts)
                .map(|i| (((i * 17 + 3) as f32) * 0.23).sin() * 2.5 - 0.5)
                .collect();
            let bias: Vec<f32> = (0..n_experts)
                .map(|i| (((i * 13 + 7) as f32) * 0.31).cos() * 1.2)
                .collect();
            let k_active = top_k + n_shared;

            let logits_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(logits.clone(), [n_experts]),
                &dev,
            )
            .into_primitive()
            .tensor();
            let bias_ct =
                Tensor::<RawMetal, 1>::from_data(TensorData::new(bias.clone(), [n_experts]), &dev)
                    .into_primitive()
                    .tensor();
            let ids_ct = Tensor::<RawMetal, 1, Int>::zeros([k_active], &dev).into_primitive();
            let ws_ct = Tensor::<RawMetal, 1>::zeros([k_active], &dev)
                .into_primitive()
                .tensor();

            gpu::launch_moe_router_topk(
                &logits_ct, &bias_ct, &ids_ct, &ws_ct, n_experts, top_k, n_shared, has_bias,
            );

            let got_ids_bytes = ids_ct
                .client
                .read_one(ids_ct.handle.clone())
                .expect("read ids");
            let got_ids: Vec<u32> = i32::from_bytes(&got_ids_bytes)
                .iter()
                .map(|&v| v as u32)
                .collect();
            let got_ws_bytes = ws_ct
                .client
                .read_one(ws_ct.handle.clone())
                .expect("read weights");
            let got_ws = f32::from_bytes(&got_ws_bytes);

            let (exp_ids, exp_ws) = moe_router_topk_cpu(
                &logits,
                if has_bias { Some(&bias) } else { None },
                top_k,
                n_shared,
            );
            assert_eq!(
                got_ids, exp_ids,
                "router ids mismatch (n_experts={n_experts}, top_k={top_k}, n_shared={n_shared}, has_bias={has_bias})"
            );
            for (g, e) in got_ws.iter().zip(exp_ws.iter()) {
                assert!(
                    (g - e).abs() < 1e-5,
                    "router weight mismatch: got={g} exp={e}"
                );
            }
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    #[should_panic(expected = "1 <= n_experts <= 128")]
    fn metal_moe_router_topk_rejects_n_experts_gt_128() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor};
        use burn_cubecl::CubeBackend;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;
        let logits_ct = Tensor::<RawMetal, 1>::zeros([129], &dev)
            .into_primitive()
            .tensor();
        let bias_ct = Tensor::<RawMetal, 1>::zeros([129], &dev)
            .into_primitive()
            .tensor();
        let ids_ct = Tensor::<RawMetal, 1, Int>::zeros([4], &dev).into_primitive();
        let ws_ct = Tensor::<RawMetal, 1>::zeros([4], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_moe_router_topk(&logits_ct, &bias_ct, &ids_ct, &ws_ct, 129, 4, 0, false);
    }
}
