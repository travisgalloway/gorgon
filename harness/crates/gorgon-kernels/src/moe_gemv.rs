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

    /// Launch 1 of 2: 2-row-reusing fused GPU-indexed `gate_proj` + `up_proj` + `SiLU(gate) * up`
    /// for `k_active` experts in parallel (`CUBE_POS_Y` = expert slot `0..k_active`).
    ///
    /// - `CubeDim::new_2d(32, 4)` (8 rows per cube, 2 rows per 32-thread plane, reusing `x[c0..c0+8]`
    ///   across 2 rows x 2 projections = 4 dot products in registers — matches `w4_affine_g64_gemv_kernel`
    #[cube]
    fn dot_w4_u32_vec4_moe(w: u32, xa: Vector<f32, Const<4>>, xb: Vector<f32, Const<4>>) -> f32 {
        let lo0 = xa[0] * f32::cast_from(w & 0xFu32) + xa[1] * f32::cast_from((w >> 4u32) & 0xFu32);
        let lo1 = xa[2] * f32::cast_from((w >> 8u32) & 0xFu32)
            + xa[3] * f32::cast_from((w >> 12u32) & 0xFu32);
        let hi0 = xb[0] * f32::cast_from((w >> 16u32) & 0xFu32)
            + xb[1] * f32::cast_from((w >> 20u32) & 0xFu32);
        let hi1 = xb[2] * f32::cast_from((w >> 24u32) & 0xFu32)
            + xb[3] * f32::cast_from((w >> 28u32) & 0xFu32);
        (lo0 + lo1) + (hi0 + hi1)
    }

    #[cube]
    fn sum_vec4_moe(v: Vector<f32, Const<4>>) -> f32 {
        v[0] + v[1] + v[2] + v[3]
    }

    ///   register pressure with zero spilling and 2x more workgroups).
    /// Vectorized with `Vector<f32, Const<4>>` (`float4`) activation loads and
    /// `Vector<u32, Const<2>>` (`uint2`, 16 weights = 1/4 group) weight loads, accumulating in `f32`.
    #[cube(launch)]
    pub fn indexed_w4_moe_gate_up_silu_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        gate_packed: &Tensor<Vector<u32, Const<2>>>,
        gate_sb: &Tensor<u32>,
        up_packed: &Tensor<Vector<u32, Const<2>>>,
        up_sb: &Tensor<u32>,
        expert_ids: &Tensor<i32>,
        hidden: &mut Tensor<f32>,
        #[comptime] d_ff: u32,
        #[comptime] d_in: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let local_q = UNIT_POS_Y as usize; // 0..4
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 2usize;
        let r1 = r0 + 1usize;
        let slot = CUBE_POS_Y as usize;
        let d_ff_u = d_ff as usize;
        let n_v2 = (d_in / 16u32) as usize;
        let n_groups = (d_in / 64u32) as usize;

        let has0 = r0 < d_ff_u;
        let has1 = r1 < d_ff_u;

        let e = expert_ids[slot] as usize;
        let mut acc_g0 = 0.0_f32;
        let mut acc_u0 = 0.0_f32;
        let mut acc_g1 = 0.0_f32;
        let mut acc_u1 = 0.0_f32;

        if has0 {
            let rg0 = e * d_ff_u + r0;
            let p0 = rg0 * n_v2;
            let p1 = (rg0 + 1usize) * n_v2;
            let g0 = rg0 * n_groups;
            let g1 = (rg0 + 1usize) * n_groups;

            let mut v_idx = tid;
            while v_idx < n_v2 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x =
                    sum_vec4_moe(xv0) + sum_vec4_moe(xv1) + sum_vec4_moe(xv2) + sum_vec4_moe(xv3);

                let wg0 = gate_packed[p0 + v_idx];
                let sbg0 = gate_sb[g0 + g];
                let sg0 = unpack_f16_lo(sbg0 & 0xFFFFu32);
                let bg0 = unpack_f16_lo((sbg0 >> 16u32) & 0xFFFFu32);
                let dqg0 =
                    dot_w4_u32_vec4_moe(wg0[0], xv0, xv1) + dot_w4_u32_vec4_moe(wg0[1], xv2, xv3);
                acc_g0 += sg0 * dqg0 + bg0 * sum_x;

                let wu0 = up_packed[p0 + v_idx];
                let sbu0 = up_sb[g0 + g];
                let su0 = unpack_f16_lo(sbu0 & 0xFFFFu32);
                let bu0 = unpack_f16_lo((sbu0 >> 16u32) & 0xFFFFu32);
                let dqu0 =
                    dot_w4_u32_vec4_moe(wu0[0], xv0, xv1) + dot_w4_u32_vec4_moe(wu0[1], xv2, xv3);
                acc_u0 += su0 * dqu0 + bu0 * sum_x;

                if has1 {
                    let wg1 = gate_packed[p1 + v_idx];
                    let sbg1 = gate_sb[g1 + g];
                    let sg1 = unpack_f16_lo(sbg1 & 0xFFFFu32);
                    let bg1 = unpack_f16_lo((sbg1 >> 16u32) & 0xFFFFu32);
                    let dqg1 = dot_w4_u32_vec4_moe(wg1[0], xv0, xv1)
                        + dot_w4_u32_vec4_moe(wg1[1], xv2, xv3);
                    acc_g1 += sg1 * dqg1 + bg1 * sum_x;

                    let wu1 = up_packed[p1 + v_idx];
                    let sbu1 = up_sb[g1 + g];
                    let su1 = unpack_f16_lo(sbu1 & 0xFFFFu32);
                    let bu1 = unpack_f16_lo((sbu1 >> 16u32) & 0xFFFFu32);
                    let dqu1 = dot_w4_u32_vec4_moe(wu1[0], xv0, xv1)
                        + dot_w4_u32_vec4_moe(wu1[1], xv2, xv3);
                    acc_u1 += su1 * dqu1 + bu1 * sum_x;
                }

                v_idx += 32usize;
            }
        }

        let tg0 = plane_sum(acc_g0);
        let tu0 = plane_sum(acc_u0);
        let tg1 = plane_sum(acc_g1);
        let tu1 = plane_sum(acc_u1);

        if tid == 0usize {
            let h_base = slot * d_ff_u;
            if has0 {
                let sig0 = 1.0_f32 / (1.0_f32 + f32::exp(-tg0));
                hidden[h_base + r0] = (tg0 * sig0) * tu0;
            }
            if has1 {
                let sig1 = 1.0_f32 / (1.0_f32 + f32::exp(-tg1));
                hidden[h_base + r1] = (tg1 * sig1) * tu1;
            }
        }
    }

    /// Launch 2 of 2: 4-row-reusing fused GPU-indexed `down_proj` + weighted sum across all
    /// `k_active` experts + fused residual/BlockAttnRes epilogue:
    /// - `epilogue_mode == 0`: `out[out_offset + r] = reduced`
    /// - `epilogue_mode == 1`: `out[out_offset + r] = residual[r] + reduced`
    /// - `epilogue_mode == 2`: `out[out_offset + r] += reduced`
    ///
    /// - `hidden`: `[k_active * d_ff]` (`f32`)
    /// - `out`: `[>= out_offset + d_out]` (`f32`)
    /// - `CubeDim::new_2d(32, 4)` (16 output rows per workgroup, 4 rows per 32-thread plane).
    #[cube(launch)]
    pub fn indexed_w4_moe_down_combine_kernel(
        hidden: &Tensor<Vector<f32, Const<4>>>,
        down_packed: &Tensor<Vector<u32, Const<2>>>,
        down_sb: &Tensor<u32>,
        expert_ids: &Tensor<i32>,
        expert_weights: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        out_offset: u32,
        #[comptime] d_out: u32,
        #[comptime] d_ff: u32,
        #[comptime] k_active: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let local_q = UNIT_POS_Y as usize; // 0..4
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 2usize;
        let r1 = r0 + 1usize;
        let d_out_u = d_out as usize;
        let d_ff_v4 = (d_ff / 4u32) as usize;
        let n_v2 = (d_ff / 16u32) as usize;
        let n_groups = (d_ff / 64u32) as usize;

        let has0 = r0 < d_out_u;
        let has1 = r1 < d_out_u;

        let mut total_acc0 = 0.0_f32;
        let mut total_acc1 = 0.0_f32;

        if has0 {
            #[unroll]
            for slot in 0..(k_active as usize) {
                let e = expert_ids[slot] as usize;
                let rw = expert_weights[slot];
                let h_base_v4 = slot * d_ff_v4;
                let rg0 = e * d_out_u + r0;
                let p0 = rg0 * n_v2;
                let p1 = (rg0 + 1usize) * n_v2;
                let g0 = rg0 * n_groups;
                let g1 = (rg0 + 1usize) * n_groups;

                let mut acc0 = 0.0_f32;
                let mut acc1 = 0.0_f32;

                let mut v_idx = tid;
                while v_idx < n_v2 {
                    let g = v_idx / 4usize;
                    let cv = h_base_v4 + v_idx * 4usize;
                    let xv0 = hidden[cv];
                    let xv1 = hidden[cv + 1usize];
                    let xv2 = hidden[cv + 2usize];
                    let xv3 = hidden[cv + 3usize];
                    let sum_x = sum_vec4_moe(xv0)
                        + sum_vec4_moe(xv1)
                        + sum_vec4_moe(xv2)
                        + sum_vec4_moe(xv3);

                    let wd0 = down_packed[p0 + v_idx];
                    let sbd0 = down_sb[g0 + g];
                    let sd0 = unpack_f16_lo(sbd0 & 0xFFFFu32);
                    let bd0 = unpack_f16_lo((sbd0 >> 16u32) & 0xFFFFu32);
                    let dqd0 = dot_w4_u32_vec4_moe(wd0[0], xv0, xv1)
                        + dot_w4_u32_vec4_moe(wd0[1], xv2, xv3);
                    acc0 += sd0 * dqd0 + bd0 * sum_x;

                    if has1 {
                        let wd1 = down_packed[p1 + v_idx];
                        let sbd1 = down_sb[g1 + g];
                        let sd1 = unpack_f16_lo(sbd1 & 0xFFFFu32);
                        let bd1 = unpack_f16_lo((sbd1 >> 16u32) & 0xFFFFu32);
                        let dqd1 = dot_w4_u32_vec4_moe(wd1[0], xv0, xv1)
                            + dot_w4_u32_vec4_moe(wd1[1], xv2, xv3);
                        acc1 += sd1 * dqd1 + bd1 * sum_x;
                    }

                    v_idx += 32usize;
                }
                total_acc0 += rw * acc0;
                total_acc1 += rw * acc1;
            }
        }

        let t0 = plane_sum(total_acc0);
        let t1 = plane_sum(total_acc1);

        if tid == 0usize {
            let o_off = out_offset as usize;
            if has0 {
                if epilogue_mode == 0u32 {
                    out[o_off + r0] = t0;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r0] = residual[r0] + t0;
                } else {
                    out[o_off + r0] = out[o_off + r0] + t0;
                }
            }
            if has1 {
                if epilogue_mode == 0u32 {
                    out[o_off + r1] = t1;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r1] = residual[r1] + t1;
                } else {
                    out[o_off + r1] = out[o_off + r1] + t1;
                }
            }
        }
    }

    /// Launch both GPU-indexed batched MoE W4A16 kernels (`gate_up_silu` + `down_combine`) with
    /// fused residual/BlockAttnRes epilogue and zero host synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexed_w4_moe_epilogue<R: CubeRuntime>(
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
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        out_offset: usize,
        d_in: usize,
        d_ff: usize,
        d_out: usize,
        k_active: usize,
        epilogue_mode: u32,
    ) {
        let cubes_ff = d_ff.div_ceil(8) as u32;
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

        let cubes_out = d_out.div_ceil(8) as u32;
        indexed_w4_moe_down_combine_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes_out, 1, 1),
            CubeDim::new_2d(32, 4),
            hidden_scratch.clone().into_tensor_arg(),
            down_packed.clone().into_tensor_arg(),
            down_sb.clone().into_tensor_arg(),
            expert_ids.clone().into_tensor_arg(),
            expert_weights.clone().into_tensor_arg(),
            residual.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            out_offset as u32,
            d_out as u32,
            d_ff as u32,
            k_active as u32,
            epilogue_mode,
        );
    }

    /// Fused 32-lane SIMD router top-k + 2-row `gate_up_silu` kernel (`n_experts <= 32`):
    /// Eliminates the separate `moe_router_topk_warp32_kernel` launch (-28 launches/tok).
    /// Warp 0 computes top-k from L1-cached `router_logits[0..32]` in ~50ns; cube `(0, 0)`
    /// persists `expert_ids_out` and `expert_weights_out` for `down_combine`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::collapsible_if)]
    pub fn indexed_w4_moe_topk_gate_up_silu_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        router_logits: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        gate_packed: &Tensor<Vector<u32, Const<2>>>,
        gate_sb: &Tensor<u32>,
        up_packed: &Tensor<Vector<u32, Const<2>>>,
        up_sb: &Tensor<u32>,
        expert_ids_out: &mut Tensor<i32>,
        expert_weights_out: &mut Tensor<f32>,
        hidden: &mut Tensor<f32>,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] has_bias: bool,
        #[comptime] d_ff: u32,
        #[comptime] d_in: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let local_q = UNIT_POS_Y as usize; // 0..4
        let slot = CUBE_POS_Y as usize;
        let ne = n_experts as usize;
        let k = top_k as usize;
        let ns = n_shared as usize;

        let mut smem_ids = SharedMemory::<i32>::new(24usize);
        let mut smem_ws = SharedMemory::<f32>::new(24usize);
        let mut smem_sel = SharedMemory::<u32>::new(32usize);
        let mut smem_w = SharedMemory::<f32>::new(32usize);

        if local_q == 0usize {
            let tid_u32 = tid as u32;
            let active = tid < ne;
            let mut l = router_logits[0];
            if active {
                l = router_logits[tid];
            } else {
                l = -1.0e38_f32;
            }
            let max_l: f32 = plane_max(l);
            let mut ev = f32::exp(l - max_l);
            if !active {
                ev = 0.0_f32;
            }
            let sum_e: f32 = plane_sum(ev);
            let p = ev / sum_e;

            let mut sc = p;
            if has_bias {
                if active {
                    sc = l + route_bias[tid];
                } else {
                    sc = -1.0e38_f32;
                }
            } else if !active {
                sc = -1.0e38_f32;
            }

            let mut selected = 0u32;
            #[unroll]
            for _slot in 0..(top_k as usize) {
                let best_sc: f32 = plane_max(sc);
                let mut cand_id = 999u32;
                if active {
                    if selected == 0u32 {
                        if sc == best_sc {
                            cand_id = tid_u32;
                        }
                    }
                }
                let win_id: u32 = plane_min(cand_id);
                if tid_u32 == win_id {
                    sc = -1.0e38_f32;
                    selected = 1u32;
                }
            }

            let mut sel_p = p;
            if selected == 0u32 {
                sel_p = 0.0_f32;
            }
            let raw_sum: f32 = plane_sum(sel_p);
            let mut denom = 1.0_f32;
            if raw_sum > 1.0e-12_f32 {
                denom = raw_sum;
            }
            smem_sel[tid] = selected;
            smem_w[tid] = p / denom;
        }
        sync_cube();

        if local_q == 0usize {
            if tid == 0usize {
                let mut out_i = 0usize;
                let mut e_i = 0usize;
                while e_i < ne {
                    if smem_sel[e_i] != 0u32 {
                        smem_ids[out_i] = i32::cast_from(e_i as u32);
                        smem_ws[out_i] = smem_w[e_i];
                        out_i += 1usize;
                    }
                    e_i += 1usize;
                }
                let mut s_i: usize = 0usize;
                while s_i < ns {
                    smem_ids[k + s_i] = i32::cast_from(n_experts + (s_i as u32));
                    smem_ws[k + s_i] = 1.0_f32;
                    s_i += 1usize;
                }
                if CUBE_POS_X == 0u32 {
                    if CUBE_POS_Y == 0u32 {
                        let k_tot = k + ns;
                        let mut p = 0usize;
                        while p < k_tot {
                            expert_ids_out[p] = smem_ids[p];
                            expert_weights_out[p] = smem_ws[p];
                            p += 1usize;
                        }
                    }
                }
            }
        }
        sync_cube();

        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 2usize;
        let r1 = r0 + 1usize;
        let d_ff_u = d_ff as usize;
        let n_v2 = (d_in / 16u32) as usize;
        let n_groups = (d_in / 64u32) as usize;
        let has0 = r0 < d_ff_u;
        let has1 = r1 < d_ff_u;

        let e = smem_ids[slot] as usize;
        let mut acc_g0 = 0.0_f32;
        let mut acc_u0 = 0.0_f32;
        let mut acc_g1 = 0.0_f32;
        let mut acc_u1 = 0.0_f32;

        if has0 {
            let rg0 = e * d_ff_u + r0;
            let p0 = rg0 * n_v2;
            let p1 = (rg0 + 1usize) * n_v2;
            let g0 = rg0 * n_groups;
            let g1 = (rg0 + 1usize) * n_groups;

            let mut v_idx = tid;
            while v_idx < n_v2 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x =
                    sum_vec4_moe(xv0) + sum_vec4_moe(xv1) + sum_vec4_moe(xv2) + sum_vec4_moe(xv3);

                let wg0 = gate_packed[p0 + v_idx];
                let sbg0 = gate_sb[g0 + g];
                let sg0 = unpack_f16_lo(sbg0 & 0xFFFFu32);
                let bg0 = unpack_f16_lo((sbg0 >> 16u32) & 0xFFFFu32);
                let dqg0 =
                    dot_w4_u32_vec4_moe(wg0[0], xv0, xv1) + dot_w4_u32_vec4_moe(wg0[1], xv2, xv3);
                acc_g0 += sg0 * dqg0 + bg0 * sum_x;

                let wu0 = up_packed[p0 + v_idx];
                let sbu0 = up_sb[g0 + g];
                let su0 = unpack_f16_lo(sbu0 & 0xFFFFu32);
                let bu0 = unpack_f16_lo((sbu0 >> 16u32) & 0xFFFFu32);
                let dqu0 =
                    dot_w4_u32_vec4_moe(wu0[0], xv0, xv1) + dot_w4_u32_vec4_moe(wu0[1], xv2, xv3);
                acc_u0 += su0 * dqu0 + bu0 * sum_x;

                if has1 {
                    let wg1 = gate_packed[p1 + v_idx];
                    let sbg1 = gate_sb[g1 + g];
                    let sg1 = unpack_f16_lo(sbg1 & 0xFFFFu32);
                    let bg1 = unpack_f16_lo((sbg1 >> 16u32) & 0xFFFFu32);
                    let dqg1 = dot_w4_u32_vec4_moe(wg1[0], xv0, xv1)
                        + dot_w4_u32_vec4_moe(wg1[1], xv2, xv3);
                    acc_g1 += sg1 * dqg1 + bg1 * sum_x;

                    let wu1 = up_packed[p1 + v_idx];
                    let sbu1 = up_sb[g1 + g];
                    let su1 = unpack_f16_lo(sbu1 & 0xFFFFu32);
                    let bu1 = unpack_f16_lo((sbu1 >> 16u32) & 0xFFFFu32);
                    let dqu1 = dot_w4_u32_vec4_moe(wu1[0], xv0, xv1)
                        + dot_w4_u32_vec4_moe(wu1[1], xv2, xv3);
                    acc_u1 += su1 * dqu1 + bu1 * sum_x;
                }

                v_idx += 32usize;
            }
        }

        let tg0 = plane_sum(acc_g0);
        let tu0 = plane_sum(acc_u0);
        let tg1 = plane_sum(acc_g1);
        let tu1 = plane_sum(acc_u1);

        if tid == 0usize {
            let h_base = slot * d_ff_u;
            if has0 {
                let sig0 = 1.0_f32 / (1.0_f32 + f32::exp(-tg0));
                hidden[h_base + r0] = (tg0 * sig0) * tu0;
            }
            if has1 {
                let sig1 = 1.0_f32 / (1.0_f32 + f32::exp(-tg1));
                hidden[h_base + r1] = (tg1 * sig1) * tu1;
            }
        }
    }

    /// Launch fused router top-k + `gate_up_silu` + `down_combine` (2 launches instead of 3).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexed_w4_moe_topk_epilogue<R: CubeRuntime>(
        x: &CubeTensor<R>,
        router_logits: &CubeTensor<R>,
        route_bias: &CubeTensor<R>,
        gate_packed: &CubeTensor<R>,
        gate_sb: &CubeTensor<R>,
        up_packed: &CubeTensor<R>,
        up_sb: &CubeTensor<R>,
        down_packed: &CubeTensor<R>,
        down_sb: &CubeTensor<R>,
        expert_ids: &CubeTensor<R>,
        expert_weights: &CubeTensor<R>,
        hidden_scratch: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        out_offset: usize,
        n_experts: usize,
        top_k: usize,
        n_shared: usize,
        has_bias: bool,
        d_in: usize,
        d_ff: usize,
        d_out: usize,
        epilogue_mode: u32,
    ) {
        assert!(
            (1..=32).contains(&n_experts),
            "launch_indexed_w4_moe_topk_epilogue requires 1 <= n_experts <= 32, got {n_experts}"
        );
        assert!(
            top_k + n_shared <= 24 && top_k <= n_experts,
            "launch_indexed_w4_moe_topk_epilogue requires top_k + n_shared <= 24 and top_k <= n_experts"
        );
        assert!(
            d_in.is_multiple_of(64) && d_ff.is_multiple_of(64),
            "launch_indexed_w4_moe_topk_epilogue requires d_in and d_ff divisible by 64"
        );
        let k_active = top_k + n_shared;
        let cubes_ff = d_ff.div_ceil(8) as u32;
        indexed_w4_moe_topk_gate_up_silu_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes_ff, k_active as u32, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            router_logits.clone().into_tensor_arg(),
            route_bias.clone().into_tensor_arg(),
            gate_packed.clone().into_tensor_arg(),
            gate_sb.clone().into_tensor_arg(),
            up_packed.clone().into_tensor_arg(),
            up_sb.clone().into_tensor_arg(),
            expert_ids.clone().into_tensor_arg(),
            expert_weights.clone().into_tensor_arg(),
            hidden_scratch.clone().into_tensor_arg(),
            n_experts as u32,
            top_k as u32,
            n_shared as u32,
            has_bias,
            d_ff as u32,
            d_in as u32,
        );

        let cubes_out = d_out.div_ceil(8) as u32;
        indexed_w4_moe_down_combine_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes_out, 1, 1),
            CubeDim::new_2d(32, 4),
            hidden_scratch.clone().into_tensor_arg(),
            down_packed.clone().into_tensor_arg(),
            down_sb.clone().into_tensor_arg(),
            expert_ids.clone().into_tensor_arg(),
            expert_weights.clone().into_tensor_arg(),
            residual.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            out_offset as u32,
            d_out as u32,
            d_ff as u32,
            k_active as u32,
            epilogue_mode,
        );
    }

    /// Launch both GPU-indexed batched MoE W4A16 kernels (`gate_up_silu` + `down_combine`, plain store).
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
        launch_indexed_w4_moe_epilogue(
            x,
            gate_packed,
            gate_sb,
            up_packed,
            up_sb,
            down_packed,
            down_sb,
            expert_ids,
            expert_weights,
            hidden_scratch,
            x,
            out,
            0,
            d_in,
            d_ff,
            d_out,
            k_active,
            0,
        );
    }

    /// Single-launch fused dense `f32` MoE router GEMV + softmax + top-k + shared-expert append.
    ///
    /// Uses `CubeDim::new_2d(32, 8)` (8 warps = 256 threads) to compute `logits[0..n_experts]` in
    /// parallel via `plane_sum`, then thread `(0, 0)` selects `top_k` and appends `n_shared`.
    #[cube(launch)]
    pub fn moe_router_dense_topk_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        expert_ids_out: &mut Tensor<i32>,
        expert_weights_out: &mut Tensor<f32>,
        #[comptime] n_experts: u32,
        #[comptime] d_model: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] has_bias: bool,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32
        let warp = UNIT_POS_Y as usize; // 0..8
        let ne = n_experts as usize;
        let dm = d_model as usize;
        let k = top_k as usize;
        let ns = n_shared as usize;

        let mut logits = SharedMemory::<f32>::new(128usize);
        let mut probs = SharedMemory::<f32>::new(128usize);
        let mut scores = SharedMemory::<f32>::new(128usize);
        let mut taken = SharedMemory::<u32>::new(128usize);
        let mut sel = SharedMemory::<u32>::new(16usize);

        let mut e0 = warp * 4usize;
        while e0 < ne {
            let e1 = e0 + 1usize;
            let e2 = e0 + 2usize;
            let e3 = e0 + 3usize;
            let has1 = e1 < ne;
            let has2 = e2 < ne;
            let has3 = e3 < ne;
            let b0 = e0 * dm;
            let b1 = e1 * dm;
            let b2 = e2 * dm;
            let b3 = e3 * dm;

            let mut acc0 = 0.0_f32;
            let mut acc1 = 0.0_f32;
            let mut acc2 = 0.0_f32;
            let mut acc3 = 0.0_f32;
            let mut c = tid;
            while c < dm {
                let xv = x[c];
                acc0 += weight[b0 + c] * xv;
                if has1 {
                    acc1 += weight[b1 + c] * xv;
                }
                if has2 {
                    acc2 += weight[b2 + c] * xv;
                }
                if has3 {
                    acc3 += weight[b3 + c] * xv;
                }
                c += 32usize;
            }
            let s0 = plane_sum(acc0);
            let s1 = plane_sum(acc1);
            let s2 = plane_sum(acc2);
            let s3 = plane_sum(acc3);
            if tid == 0usize {
                logits[e0] = s0;
                if has1 {
                    logits[e1] = s1;
                }
                if has2 {
                    logits[e2] = s2;
                }
                if has3 {
                    logits[e3] = s3;
                }
            }
            e0 += 32usize;
        }
        sync_cube();

        if warp == 0usize && tid == 0usize {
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
                let ev = f32::exp(logits[j] - max_l);
                probs[j] = ev;
                sum_e += ev;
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

            let mut slot = 0usize;
            while slot < k {
                let mut best_idx = 0usize;
                let mut best_val = 0.0_f32;
                let mut found = false;
                let mut ei = 0usize;
                while ei < ne {
                    if taken[ei] == 0u32 {
                        let sc = scores[ei];
                        if !found {
                            best_val = sc;
                            best_idx = ei;
                            found = true;
                        } else if sc > best_val {
                            best_val = sc;
                            best_idx = ei;
                        }
                    }
                    ei += 1usize;
                }
                taken[best_idx] = 1u32;
                sel[slot] = best_idx as u32;
                slot += 1usize;
            }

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

            let mut s_i: usize = 0usize;
            while s_i < ns {
                expert_ids_out[k + s_i] = i32::cast_from(n_experts + (s_i as u32));
                expert_weights_out[k + s_i] = 1.0_f32;
                s_i += 1usize;
            }
        }
    }

    /// Launch `moe_router_dense_topk_kernel` (fuses router GEMV + top-k in 1 launch).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_router_dense_topk<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        route_bias: &CubeTensor<R>,
        expert_ids_out: &CubeTensor<R>,
        expert_weights_out: &CubeTensor<R>,
        n_experts: usize,
        d_model: usize,
        top_k: usize,
        n_shared: usize,
        has_bias: bool,
    ) {
        assert!(
            (1..=128).contains(&n_experts),
            "moe_router_dense_topk_kernel requires 1 <= n_experts <= 128, got {n_experts}"
        );
        assert!(
            top_k <= 16 && top_k <= n_experts,
            "moe_router_dense_topk_kernel requires top_k <= min(16, n_experts), got top_k={top_k}, n_experts={n_experts}"
        );
        moe_router_dense_topk_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_2d(32, 8),
            x.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            route_bias.clone().into_tensor_arg(),
            expert_ids_out.clone().into_tensor_arg(),
            expert_weights_out.clone().into_tensor_arg(),
            n_experts as u32,
            d_model as u32,
            top_k as u32,
            n_shared as u32,
            has_bias,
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

    /// Fast 1-warp (32-lane SIMD) GPU top-k MoE router for `n_experts <= 32`:
    /// Uses `plane_max`, `plane_min`, and `plane_sum` across all 32 lanes in parallel,
    /// eliminating the serial `O(k * n_experts)` single-thread scan (~4x faster).
    #[cube(launch)]
    #[allow(clippy::collapsible_if)]
    pub fn moe_router_topk_warp32_kernel(
        logits: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        expert_ids_out: &mut Tensor<i32>,
        expert_weights_out: &mut Tensor<f32>,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] has_bias: bool,
    ) {
        let tid_u32 = UNIT_POS_X;
        let tid = tid_u32 as usize; // 0..32
        let ne = n_experts as usize;
        let k = top_k as usize;
        let ns = n_shared as usize;
        let active = tid < ne;

        let mut l = logits[0];
        if active {
            l = logits[tid];
        } else {
            l = -1.0e38_f32;
        }
        let max_l: f32 = plane_max(l);
        let mut ev = f32::exp(l - max_l);
        if !active {
            ev = 0.0_f32;
        }
        let sum_e: f32 = plane_sum(ev);
        let p = ev / sum_e;

        let mut sc = p;
        if has_bias {
            if active {
                sc = l + route_bias[tid];
            } else {
                sc = -1.0e38_f32;
            }
        } else if !active {
            sc = -1.0e38_f32;
        }

        let mut selected = 0u32;
        #[unroll]
        for _slot in 0..(top_k as usize) {
            let best_sc: f32 = plane_max(sc);
            let mut cand_id = 999u32;
            if active {
                if sc == best_sc {
                    cand_id = tid_u32;
                }
            }
            let win_id: u32 = plane_min(cand_id);
            if tid_u32 == win_id {
                sc = -1.0e38_f32;
                selected = 1u32;
            }
        }

        let mut sel_p = p;
        if selected == 0u32 {
            sel_p = 0.0_f32;
        }
        let raw_sum: f32 = plane_sum(sel_p);
        let mut denom = 1.0_f32;
        if raw_sum > 1.0e-12_f32 {
            denom = raw_sum;
        }

        let mut smem_sel = SharedMemory::<u32>::new(32usize);
        let mut smem_w = SharedMemory::<f32>::new(32usize);
        smem_sel[tid] = selected;
        smem_w[tid] = p / denom;
        sync_cube();

        if tid == 0usize {
            let mut out_i = 0usize;
            let mut e = 0usize;
            while e < ne {
                if smem_sel[e] != 0u32 {
                    expert_ids_out[out_i] = i32::cast_from(e as u32);
                    expert_weights_out[out_i] = smem_w[e];
                    out_i += 1usize;
                }
                e += 1usize;
            }
            let mut s_i: usize = 0usize;
            while s_i < ns {
                expert_ids_out[k + s_i] = i32::cast_from(n_experts + (s_i as u32));
                expert_weights_out[k + s_i] = 1.0_f32;
                s_i += 1usize;
            }
        }
    }

    /// Launch `moe_router_topk_kernel` (or fast 32-lane SIMD `moe_router_topk_warp32_kernel`
    /// when `n_experts <= 32`) on a CubeCL runtime (zero host syncs).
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
        if n_experts <= 32 {
            moe_router_topk_warp32_kernel::launch::<R>(
                &logits.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                logits.clone().into_tensor_arg(),
                route_bias.clone().into_tensor_arg(),
                expert_ids_out.clone().into_tensor_arg(),
                expert_weights_out.clone().into_tensor_arg(),
                n_experts as u32,
                top_k as u32,
                n_shared as u32,
                has_bias,
            );
        } else {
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

    /// Batched `M`-token (`batch_m in 2..=4`, `n_experts <= 32`) GPU router that deduplicates
    /// active experts across all `batch_m` tokens into `unique_ids[0..max_unique]` (padded with
    /// `-1`) and `unique_weights[u * 4 + t]` (`0.0` if token `t` did not select expert `u`).
    /// Every active expert weight (including shared experts) is then read AT MOST ONCE across
    /// the entire `M`-token block!
    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::collapsible_if)]
    pub fn moe_router_unique_batch_m_kernel(
        logits: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        unique_ids_out: &mut Tensor<i32>,
        unique_weights_out: &mut Tensor<f32>,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] batch_m: u32,
        #[comptime] max_unique: u32,
        #[comptime] has_bias: bool,
    ) {
        let tid_u32 = UNIT_POS_X;
        let tid = tid_u32 as usize; // 0..32
        let ne = n_experts as usize;
        let ns = n_shared as usize;
        let bm = batch_m as usize;
        let mu = max_unique as usize;
        let active = tid < ne;

        let mut smem_w = SharedMemory::<f32>::new(128usize); // [4, 32]
        let mut smem_any = SharedMemory::<u32>::new(32usize);

        let mut any_sel: u32 = 0u32;

        let mut t = 0usize;
        while t < bm {
            let l_base = t * ne;
            let mut l = logits[l_base];
            if active {
                l = logits[l_base + tid];
            } else {
                l = -1.0e38_f32;
            }
            let max_l: f32 = plane_max(l);
            let mut ev = f32::exp(l - max_l);
            if !active {
                ev = 0.0_f32;
            }
            let sum_e: f32 = plane_sum(ev);
            let p = ev / sum_e;

            let mut sc = p;
            if has_bias {
                if active {
                    sc = l + route_bias[tid];
                } else {
                    sc = -1.0e38_f32;
                }
            } else if !active {
                sc = -1.0e38_f32;
            }

            let mut selected: u32 = 0u32;
            #[unroll]
            for _slot in 0..(top_k as usize) {
                let best_sc: f32 = plane_max(sc);
                let mut cand_id = 999u32;
                if active {
                    if selected == 0u32 {
                        if sc == best_sc {
                            cand_id = tid_u32;
                        }
                    }
                }
                let win_id: u32 = plane_min(cand_id);
                if tid_u32 == win_id {
                    sc = -1.0e38_f32;
                    selected = 1u32;
                }
            }

            let mut sel_p = p;
            if selected == 0u32 {
                sel_p = 0.0_f32;
            }
            let raw_sum: f32 = plane_sum(sel_p);
            let mut denom = 1.0_f32;
            if raw_sum > 1.0e-12_f32 {
                denom = raw_sum;
            }

            let mut rw = 0.0_f32;
            if selected != 0u32 {
                rw = p / denom;
                any_sel = 1u32;
            }
            smem_w[t * 32usize + tid] = rw;
            t += 1usize;
        }
        smem_any[tid] = any_sel;
        sync_cube();

        if tid == 0usize {
            let mut u = 0usize;
            let mut e = 0usize;
            while e < ne {
                if smem_any[e] != 0u32 {
                    if u < mu {
                        unique_ids_out[u] = i32::cast_from(e as u32);
                        let w_base = u * 4usize;
                        unique_weights_out[w_base] = smem_w[e];
                        unique_weights_out[w_base + 1usize] = 0.0_f32;
                        unique_weights_out[w_base + 2usize] = 0.0_f32;
                        unique_weights_out[w_base + 3usize] = 0.0_f32;
                        if batch_m >= 2u32 {
                            unique_weights_out[w_base + 1usize] = smem_w[32usize + e];
                        }
                        if batch_m >= 3u32 {
                            unique_weights_out[w_base + 2usize] = smem_w[64usize + e];
                        }
                        if batch_m >= 4u32 {
                            unique_weights_out[w_base + 3usize] = smem_w[96usize + e];
                        }
                        u += 1usize;
                    }
                }
                e += 1usize;
            }
            let mut s_i: usize = 0usize;
            while s_i < ns {
                if u < mu {
                    let shared_id = (ne + s_i) as u32;
                    unique_ids_out[u] = i32::cast_from(shared_id);
                    let w_base = u * 4usize;
                    unique_weights_out[w_base] = 1.0_f32;
                    unique_weights_out[w_base + 1usize] = 0.0_f32;
                    unique_weights_out[w_base + 2usize] = 0.0_f32;
                    unique_weights_out[w_base + 3usize] = 0.0_f32;
                    if batch_m >= 2u32 {
                        unique_weights_out[w_base + 1usize] = 1.0_f32;
                    }
                    if batch_m >= 3u32 {
                        unique_weights_out[w_base + 2usize] = 1.0_f32;
                    }
                    if batch_m >= 4u32 {
                        unique_weights_out[w_base + 3usize] = 1.0_f32;
                    }
                    u += 1usize;
                }
                s_i += 1usize;
            }
            while u < mu {
                unique_ids_out[u] = 2_000_000_000i32;
                let w_base = u * 4usize;
                unique_weights_out[w_base] = 0.0_f32;
                unique_weights_out[w_base + 1usize] = 0.0_f32;
                unique_weights_out[w_base + 2usize] = 0.0_f32;
                unique_weights_out[w_base + 3usize] = 0.0_f32;
                u += 1usize;
            }
        }
    }

    /// Batched `M`-token (`batch_m in 2..=4`) GPU-indexed `gate_proj` + `up_proj` + `SiLU(gate)*up`
    /// over deduplicated `unique_ids[0..max_unique]`. Loads each unique expert's weights ONCE
    /// across all tokens that selected it (`unique_weights[u * 4 + t] != 0.0`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_w4_moe_gate_up_silu_batch_m_kernel(
        x: &Tensor<f32>,
        gate_packed: &Tensor<u32>,
        gate_sb: &Tensor<u32>,
        up_packed: &Tensor<u32>,
        up_sb: &Tensor<u32>,
        unique_ids: &Tensor<i32>,
        unique_weights: &Tensor<f32>,
        hidden: &mut Tensor<f32>,
        #[comptime] d_ff: u32,
        #[comptime] d_in: u32,
        #[comptime] batch_m: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let row = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let u = CUBE_POS_Y as usize;
        let d_ff_u = d_ff as usize;
        let d_in_u = d_in as usize;
        let n_words = (d_in / 8u32) as usize;
        let n_groups = (d_in / 64u32) as usize;

        let e_i32 = unique_ids[u];
        if e_i32 >= 1_000_000_000i32 || row >= d_ff_u {
            terminate!();
        }
        let e = e_i32 as usize;
        let wb = u * 4usize;
        let m0 = unique_weights[wb] != 0.0_f32;
        let m1 = batch_m >= 2u32 && unique_weights[wb + 1usize] != 0.0_f32;
        let m2 = batch_m >= 3u32 && unique_weights[wb + 2usize] != 0.0_f32;
        let m3 = batch_m >= 4u32 && unique_weights[wb + 3usize] != 0.0_f32;

        let rg = e * d_ff_u + row;
        let p_base = rg * n_words;
        let g_base = rg * n_groups;

        let mut ag0 = 0.0_f32;
        let mut au0 = 0.0_f32;
        let mut ag1 = 0.0_f32;
        let mut au1 = 0.0_f32;
        let mut ag2 = 0.0_f32;
        let mut au2 = 0.0_f32;
        let mut ag3 = 0.0_f32;
        let mut au3 = 0.0_f32;

        let mut w_idx = tid;
        while w_idx < n_words {
            let g = w_idx / 8usize;
            let c0 = w_idx * 8usize;

            let wg = gate_packed[p_base + w_idx];
            let sbg = gate_sb[g_base + g];
            let sg = unpack_f16_lo(sbg & 0xFFFFu32);
            let bg = unpack_f16_lo((sbg >> 16u32) & 0xFFFFu32);
            let qg0 = f32::cast_from(wg & 0xFu32);
            let qg1 = f32::cast_from((wg >> 4u32) & 0xFu32);
            let qg2 = f32::cast_from((wg >> 8u32) & 0xFu32);
            let qg3 = f32::cast_from((wg >> 12u32) & 0xFu32);
            let qg4 = f32::cast_from((wg >> 16u32) & 0xFu32);
            let qg5 = f32::cast_from((wg >> 20u32) & 0xFu32);
            let qg6 = f32::cast_from((wg >> 24u32) & 0xFu32);
            let qg7 = f32::cast_from((wg >> 28u32) & 0xFu32);

            let wu = up_packed[p_base + w_idx];
            let sbu = up_sb[g_base + g];
            let su = unpack_f16_lo(sbu & 0xFFFFu32);
            let bu = unpack_f16_lo((sbu >> 16u32) & 0xFFFFu32);
            let qu0 = f32::cast_from(wu & 0xFu32);
            let qu1 = f32::cast_from((wu >> 4u32) & 0xFu32);
            let qu2 = f32::cast_from((wu >> 8u32) & 0xFu32);
            let qu3 = f32::cast_from((wu >> 12u32) & 0xFu32);
            let qu4 = f32::cast_from((wu >> 16u32) & 0xFu32);
            let qu5 = f32::cast_from((wu >> 20u32) & 0xFu32);
            let qu6 = f32::cast_from((wu >> 24u32) & 0xFu32);
            let qu7 = f32::cast_from((wu >> 28u32) & 0xFu32);

            if m0 {
                let x0 = x[c0];
                let x1 = x[c0 + 1usize];
                let x2 = x[c0 + 2usize];
                let x3 = x[c0 + 3usize];
                let x4 = x[c0 + 4usize];
                let x5 = x[c0 + 5usize];
                let x6 = x[c0 + 6usize];
                let x7 = x[c0 + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag0 += sg
                    * (x0 * qg0
                        + x1 * qg1
                        + x2 * qg2
                        + x3 * qg3
                        + x4 * qg4
                        + x5 * qg5
                        + x6 * qg6
                        + x7 * qg7)
                    + bg * sx;
                au0 += su
                    * (x0 * qu0
                        + x1 * qu1
                        + x2 * qu2
                        + x3 * qu3
                        + x4 * qu4
                        + x5 * qu5
                        + x6 * qu6
                        + x7 * qu7)
                    + bu * sx;
            }
            if m1 {
                let b1 = d_in_u + c0;
                let x0 = x[b1];
                let x1 = x[b1 + 1usize];
                let x2 = x[b1 + 2usize];
                let x3 = x[b1 + 3usize];
                let x4 = x[b1 + 4usize];
                let x5 = x[b1 + 5usize];
                let x6 = x[b1 + 6usize];
                let x7 = x[b1 + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag1 += sg
                    * (x0 * qg0
                        + x1 * qg1
                        + x2 * qg2
                        + x3 * qg3
                        + x4 * qg4
                        + x5 * qg5
                        + x6 * qg6
                        + x7 * qg7)
                    + bg * sx;
                au1 += su
                    * (x0 * qu0
                        + x1 * qu1
                        + x2 * qu2
                        + x3 * qu3
                        + x4 * qu4
                        + x5 * qu5
                        + x6 * qu6
                        + x7 * qu7)
                    + bu * sx;
            }
            if m2 {
                let b2 = 2usize * d_in_u + c0;
                let x0 = x[b2];
                let x1 = x[b2 + 1usize];
                let x2 = x[b2 + 2usize];
                let x3 = x[b2 + 3usize];
                let x4 = x[b2 + 4usize];
                let x5 = x[b2 + 5usize];
                let x6 = x[b2 + 6usize];
                let x7 = x[b2 + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag2 += sg
                    * (x0 * qg0
                        + x1 * qg1
                        + x2 * qg2
                        + x3 * qg3
                        + x4 * qg4
                        + x5 * qg5
                        + x6 * qg6
                        + x7 * qg7)
                    + bg * sx;
                au2 += su
                    * (x0 * qu0
                        + x1 * qu1
                        + x2 * qu2
                        + x3 * qu3
                        + x4 * qu4
                        + x5 * qu5
                        + x6 * qu6
                        + x7 * qu7)
                    + bu * sx;
            }
            if m3 {
                let b3 = 3usize * d_in_u + c0;
                let x0 = x[b3];
                let x1 = x[b3 + 1usize];
                let x2 = x[b3 + 2usize];
                let x3 = x[b3 + 3usize];
                let x4 = x[b3 + 4usize];
                let x5 = x[b3 + 5usize];
                let x6 = x[b3 + 6usize];
                let x7 = x[b3 + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag3 += sg
                    * (x0 * qg0
                        + x1 * qg1
                        + x2 * qg2
                        + x3 * qg3
                        + x4 * qg4
                        + x5 * qg5
                        + x6 * qg6
                        + x7 * qg7)
                    + bg * sx;
                au3 += su
                    * (x0 * qu0
                        + x1 * qu1
                        + x2 * qu2
                        + x3 * qu3
                        + x4 * qu4
                        + x5 * qu5
                        + x6 * qu6
                        + x7 * qu7)
                    + bu * sx;
            }

            w_idx += 32usize;
        }

        let tg0 = plane_sum(ag0);
        let tu0 = plane_sum(au0);
        let tg1 = plane_sum(ag1);
        let tu1 = plane_sum(au1);
        let tg2 = plane_sum(ag2);
        let tu2 = plane_sum(au2);
        let tg3 = plane_sum(ag3);
        let tu3 = plane_sum(au3);

        if tid == 0usize {
            let hb = u * 4usize * d_ff_u + row;
            if m0 {
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-tg0));
                hidden[hb] = (tg0 * sig) * tu0;
            }
            if m1 {
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-tg1));
                hidden[hb + d_ff_u] = (tg1 * sig) * tu1;
            }
            if m2 {
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-tg2));
                hidden[hb + 2usize * d_ff_u] = (tg2 * sig) * tu2;
            }
            if m3 {
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-tg3));
                hidden[hb + 3usize * d_ff_u] = (tg3 * sig) * tu3;
            }
        }
    }

    /// Batched `M`-token (`batch_m in 2..=4`) GPU-indexed `down_proj` + weighted combine over
    /// deduplicated `unique_ids[0..max_unique]`, with fused residual/BlockAttnRes epilogue.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_w4_moe_down_combine_batch_m_kernel(
        hidden: &Tensor<f32>,
        down_packed: &Tensor<u32>,
        down_sb: &Tensor<u32>,
        unique_ids: &Tensor<i32>,
        unique_weights: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        out_offset: u32,
        #[comptime] d_out: u32,
        #[comptime] d_ff: u32,
        #[comptime] out_stride: u32,
        #[comptime] batch_m: u32,
        #[comptime] max_unique: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let row = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_out_u = d_out as usize;
        let d_ff_u = d_ff as usize;
        let n_words = (d_ff / 8u32) as usize;
        let n_groups = (d_ff / 64u32) as usize;
        let mu = max_unique as usize;

        let mut tot0 = 0.0_f32;
        let mut tot1 = 0.0_f32;
        let mut tot2 = 0.0_f32;
        let mut tot3 = 0.0_f32;

        if row < d_out_u {
            let mut u = 0usize;
            while u < mu {
                let e_i32 = unique_ids[u];
                if e_i32 >= 1_000_000_000i32 {
                    break;
                }
                let e = e_i32 as usize;
                let wb = u * 4usize;
                let rw0 = unique_weights[wb];
                let mut rw1 = 0.0_f32;
                if batch_m >= 2u32 {
                    rw1 = unique_weights[wb + 1usize];
                }
                let mut rw2 = 0.0_f32;
                if batch_m >= 3u32 {
                    rw2 = unique_weights[wb + 2usize];
                }
                let mut rw3 = 0.0_f32;
                if batch_m >= 4u32 {
                    rw3 = unique_weights[wb + 3usize];
                }
                let m0 = rw0 != 0.0_f32;
                let m1 = rw1 != 0.0_f32;
                let m2 = rw2 != 0.0_f32;
                let m3 = rw3 != 0.0_f32;

                let rg = e * d_out_u + row;
                let p_base = rg * n_words;
                let g_base = rg * n_groups;
                let h_u_base = u * 4usize * d_ff_u;

                let mut a0 = 0.0_f32;
                let mut a1 = 0.0_f32;
                let mut a2 = 0.0_f32;
                let mut a3 = 0.0_f32;

                let mut w_idx = tid;
                while w_idx < n_words {
                    let g = w_idx / 8usize;
                    let c0 = w_idx * 8usize;
                    let wd = down_packed[p_base + w_idx];
                    let sbd = down_sb[g_base + g];
                    let sd = unpack_f16_lo(sbd & 0xFFFFu32);
                    let bd = unpack_f16_lo((sbd >> 16u32) & 0xFFFFu32);
                    let q0 = f32::cast_from(wd & 0xFu32);
                    let q1 = f32::cast_from((wd >> 4u32) & 0xFu32);
                    let q2 = f32::cast_from((wd >> 8u32) & 0xFu32);
                    let q3 = f32::cast_from((wd >> 12u32) & 0xFu32);
                    let q4 = f32::cast_from((wd >> 16u32) & 0xFu32);
                    let q5 = f32::cast_from((wd >> 20u32) & 0xFu32);
                    let q6 = f32::cast_from((wd >> 24u32) & 0xFu32);
                    let q7 = f32::cast_from((wd >> 28u32) & 0xFu32);

                    if m0 {
                        let b0 = h_u_base + c0;
                        let x0 = hidden[b0];
                        let x1 = hidden[b0 + 1usize];
                        let x2 = hidden[b0 + 2usize];
                        let x3 = hidden[b0 + 3usize];
                        let x4 = hidden[b0 + 4usize];
                        let x5 = hidden[b0 + 5usize];
                        let x6 = hidden[b0 + 6usize];
                        let x7 = hidden[b0 + 7usize];
                        a0 += sd
                            * (x0 * q0
                                + x1 * q1
                                + x2 * q2
                                + x3 * q3
                                + x4 * q4
                                + x5 * q5
                                + x6 * q6
                                + x7 * q7)
                            + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                    }
                    if m1 {
                        let b1 = h_u_base + d_ff_u + c0;
                        let x0 = hidden[b1];
                        let x1 = hidden[b1 + 1usize];
                        let x2 = hidden[b1 + 2usize];
                        let x3 = hidden[b1 + 3usize];
                        let x4 = hidden[b1 + 4usize];
                        let x5 = hidden[b1 + 5usize];
                        let x6 = hidden[b1 + 6usize];
                        let x7 = hidden[b1 + 7usize];
                        a1 += sd
                            * (x0 * q0
                                + x1 * q1
                                + x2 * q2
                                + x3 * q3
                                + x4 * q4
                                + x5 * q5
                                + x6 * q6
                                + x7 * q7)
                            + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                    }
                    if m2 {
                        let b2 = h_u_base + 2usize * d_ff_u + c0;
                        let x0 = hidden[b2];
                        let x1 = hidden[b2 + 1usize];
                        let x2 = hidden[b2 + 2usize];
                        let x3 = hidden[b2 + 3usize];
                        let x4 = hidden[b2 + 4usize];
                        let x5 = hidden[b2 + 5usize];
                        let x6 = hidden[b2 + 6usize];
                        let x7 = hidden[b2 + 7usize];
                        a2 += sd
                            * (x0 * q0
                                + x1 * q1
                                + x2 * q2
                                + x3 * q3
                                + x4 * q4
                                + x5 * q5
                                + x6 * q6
                                + x7 * q7)
                            + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                    }
                    if m3 {
                        let b3 = h_u_base + 3usize * d_ff_u + c0;
                        let x0 = hidden[b3];
                        let x1 = hidden[b3 + 1usize];
                        let x2 = hidden[b3 + 2usize];
                        let x3 = hidden[b3 + 3usize];
                        let x4 = hidden[b3 + 4usize];
                        let x5 = hidden[b3 + 5usize];
                        let x6 = hidden[b3 + 6usize];
                        let x7 = hidden[b3 + 7usize];
                        a3 += sd
                            * (x0 * q0
                                + x1 * q1
                                + x2 * q2
                                + x3 * q3
                                + x4 * q4
                                + x5 * q5
                                + x6 * q6
                                + x7 * q7)
                            + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                    }
                    w_idx += 32usize;
                }

                tot0 += rw0 * a0;
                tot1 += rw1 * a1;
                tot2 += rw2 * a2;
                tot3 += rw3 * a3;
                u += 1usize;
            }
        }

        let t0 = plane_sum(tot0);
        let t1 = plane_sum(tot1);
        let t2 = plane_sum(tot2);
        let t3 = plane_sum(tot3);

        if tid == 0usize && row < d_out_u {
            let o_off = out_offset as usize;
            let os = out_stride as usize;
            if epilogue_mode == 0u32 {
                out[o_off + row] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + row] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + row] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + row] = t3;
                }
            } else if epilogue_mode == 1u32 {
                out[o_off + row] = residual[row] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + row] = residual[d_out_u + row] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + row] = residual[2usize * d_out_u + row] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + row] = residual[3usize * d_out_u + row] + t3;
                }
            } else {
                out[o_off + row] = out[o_off + row] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + row] = out[o_off + os + row] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + row] = out[o_off + 2usize * os + row] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + row] = out[o_off + 3usize * os + row] + t3;
                }
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`, `n_experts <= 32`) GPU router deduplicating active
    /// experts across all `batch_m` tokens into `unique_ids[0..max_unique]` and
    /// `unique_weights[u * 16 + t]` (runtime `batch_m` / `max_unique` for zero per-length JIT).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::collapsible_if)]
    pub fn moe_router_unique_tile16_kernel(
        logits: &Tensor<f32>,
        route_bias: &Tensor<f32>,
        unique_ids_out: &mut Tensor<i32>,
        unique_weights_out: &mut Tensor<f32>,
        batch_m: u32,
        max_unique: u32,
        #[comptime] n_experts: u32,
        #[comptime] top_k: u32,
        #[comptime] n_shared: u32,
        #[comptime] has_bias: bool,
    ) {
        let tid_u32 = UNIT_POS_X;
        let tid = tid_u32 as usize; // 0..32
        let ne = n_experts as usize;
        let ns = n_shared as usize;
        let bm = batch_m as usize;
        let mu = max_unique as usize;
        let active = tid < ne;

        let mut smem_w = SharedMemory::<f32>::new(512usize); // [16, 32]
        let mut smem_any = SharedMemory::<u32>::new(32usize);

        let mut any_sel: u32 = 0u32;

        let mut t = 0usize;
        while t < bm {
            let l_base = t * ne;
            let mut l = logits[l_base];
            if active {
                l = logits[l_base + tid];
            } else {
                l = -1.0e38_f32;
            }
            let max_l: f32 = plane_max(l);
            let mut ev = f32::exp(l - max_l);
            if !active {
                ev = 0.0_f32;
            }
            let sum_e: f32 = plane_sum(ev);
            let p = ev / sum_e;

            let mut sc = p;
            if has_bias {
                if active {
                    sc = l + route_bias[tid];
                } else {
                    sc = -1.0e38_f32;
                }
            } else if !active {
                sc = -1.0e38_f32;
            }

            let mut selected: u32 = 0u32;
            #[unroll]
            for _slot in 0..(top_k as usize) {
                let best_sc: f32 = plane_max(sc);
                let mut cand_id = 999u32;
                if active {
                    if selected == 0u32 {
                        if sc == best_sc {
                            cand_id = tid_u32;
                        }
                    }
                }
                let win_id: u32 = plane_min(cand_id);
                if tid_u32 == win_id {
                    sc = -1.0e38_f32;
                    selected = 1u32;
                }
            }

            let mut sel_p = p;
            if selected == 0u32 {
                sel_p = 0.0_f32;
            }
            let raw_sum: f32 = plane_sum(sel_p);
            let mut denom = 1.0_f32;
            if raw_sum > 1.0e-12_f32 {
                denom = raw_sum;
            }

            let mut rw = 0.0_f32;
            if selected != 0u32 {
                rw = p / denom;
                any_sel = 1u32;
            }
            smem_w[t * 32usize + tid] = rw;
            t += 1usize;
        }
        smem_any[tid] = any_sel;
        sync_cube();

        if tid == 0usize {
            let mut u = 0usize;
            let mut e = 0usize;
            while e < ne {
                if smem_any[e] != 0u32 {
                    if u < mu {
                        unique_ids_out[u] = i32::cast_from(e as u32);
                        let w_base = u * 16usize;
                        let mut tt = 0usize;
                        while tt < 16usize {
                            if tt < bm {
                                unique_weights_out[w_base + tt] = smem_w[tt * 32usize + e];
                            } else {
                                unique_weights_out[w_base + tt] = 0.0_f32;
                            }
                            tt += 1usize;
                        }
                        u += 1usize;
                    }
                }
                e += 1usize;
            }
            let mut s_i: usize = 0usize;
            while s_i < ns {
                if u < mu {
                    let shared_id = (ne + s_i) as u32;
                    unique_ids_out[u] = i32::cast_from(shared_id);
                    let w_base = u * 16usize;
                    let mut tt = 0usize;
                    while tt < 16usize {
                        if tt < bm {
                            unique_weights_out[w_base + tt] = 1.0_f32;
                        } else {
                            unique_weights_out[w_base + tt] = 0.0_f32;
                        }
                        tt += 1usize;
                    }
                    u += 1usize;
                }
                s_i += 1usize;
            }
            while u < mu {
                unique_ids_out[u] = 2_000_000_000i32;
                let w_base = u * 16usize;
                let mut tt = 0usize;
                while tt < 16usize {
                    unique_weights_out[w_base + tt] = 0.0_f32;
                    tt += 1usize;
                }
                u += 1usize;
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`) GPU-indexed `gate_proj` + `up_proj` + `SiLU(gate)*up`
    /// over deduplicated `unique_ids[0..max_unique]`, tiled in 4-token register sub-tiles along
    /// `CUBE_POS_Z` (zero `Array<f32>` stack spills, runtime `batch_m`, skipping inactive sub-tiles).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_w4_moe_gate_up_silu_tile16_kernel(
        x: &Tensor<f32>,
        gate_packed: &Tensor<u32>,
        gate_sb: &Tensor<u32>,
        up_packed: &Tensor<u32>,
        up_sb: &Tensor<u32>,
        unique_ids: &Tensor<i32>,
        unique_weights: &Tensor<f32>,
        hidden: &mut Tensor<f32>,
        batch_m: u32,
        #[comptime] d_ff: u32,
        #[comptime] d_in: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let row = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let u = CUBE_POS_Y as usize;
        let t_base = (CUBE_POS_Z as usize) * 4usize;
        let bm = batch_m as usize;
        let d_ff_u = d_ff as usize;
        let d_in_u = d_in as usize;
        let n_words = (d_in / 8u32) as usize;
        let n_groups = (d_in / 64u32) as usize;

        let e_i32 = unique_ids[u];
        if e_i32 >= 1_000_000_000i32 || row >= d_ff_u || t_base >= bm {
            terminate!();
        }
        let e = e_i32 as usize;
        let wb = u * 16usize + t_base;
        let rem = bm - t_base;
        let m0 = unique_weights[wb] != 0.0_f32;
        let m1 = rem >= 2usize && unique_weights[wb + 1usize] != 0.0_f32;
        let m2 = rem >= 3usize && unique_weights[wb + 2usize] != 0.0_f32;
        let m3 = rem >= 4usize && unique_weights[wb + 3usize] != 0.0_f32;
        if !m0 && !m1 && !m2 && !m3 {
            terminate!();
        }

        let rg = e * d_ff_u + row;
        let p_base = rg * n_words;
        let g_base = rg * n_groups;

        let mut ag0 = 0.0_f32;
        let mut au0 = 0.0_f32;
        let mut ag1 = 0.0_f32;
        let mut au1 = 0.0_f32;
        let mut ag2 = 0.0_f32;
        let mut au2 = 0.0_f32;
        let mut ag3 = 0.0_f32;
        let mut au3 = 0.0_f32;

        let xb0 = t_base * d_in_u;
        let mut w_idx = tid;
        while w_idx < n_words {
            let g = w_idx / 8usize;
            let c0 = w_idx * 8usize;

            let wg = gate_packed[p_base + w_idx];
            let sbg = gate_sb[g_base + g];
            let sg = unpack_f16_lo(sbg & 0xFFFFu32);
            let bg = unpack_f16_lo((sbg >> 16u32) & 0xFFFFu32);
            let g0 = f32::cast_from(wg & 0xFu32);
            let g1 = f32::cast_from((wg >> 4u32) & 0xFu32);
            let g2 = f32::cast_from((wg >> 8u32) & 0xFu32);
            let g3 = f32::cast_from((wg >> 12u32) & 0xFu32);
            let g4 = f32::cast_from((wg >> 16u32) & 0xFu32);
            let g5 = f32::cast_from((wg >> 20u32) & 0xFu32);
            let g6 = f32::cast_from((wg >> 24u32) & 0xFu32);
            let g7 = f32::cast_from((wg >> 28u32) & 0xFu32);

            let wu = up_packed[p_base + w_idx];
            let sbu = up_sb[g_base + g];
            let su = unpack_f16_lo(sbu & 0xFFFFu32);
            let bu = unpack_f16_lo((sbu >> 16u32) & 0xFFFFu32);
            let u0 = f32::cast_from(wu & 0xFu32);
            let u1 = f32::cast_from((wu >> 4u32) & 0xFu32);
            let u2 = f32::cast_from((wu >> 8u32) & 0xFu32);
            let u3 = f32::cast_from((wu >> 12u32) & 0xFu32);
            let u4 = f32::cast_from((wu >> 16u32) & 0xFu32);
            let u5 = f32::cast_from((wu >> 20u32) & 0xFu32);
            let u6 = f32::cast_from((wu >> 24u32) & 0xFu32);
            let u7 = f32::cast_from((wu >> 28u32) & 0xFu32);

            if m0 {
                let bt = xb0 + c0;
                let x0 = x[bt];
                let x1 = x[bt + 1usize];
                let x2 = x[bt + 2usize];
                let x3 = x[bt + 3usize];
                let x4 = x[bt + 4usize];
                let x5 = x[bt + 5usize];
                let x6 = x[bt + 6usize];
                let x7 = x[bt + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag0 += sg
                    * (x0 * g0
                        + x1 * g1
                        + x2 * g2
                        + x3 * g3
                        + x4 * g4
                        + x5 * g5
                        + x6 * g6
                        + x7 * g7)
                    + bg * sx;
                au0 += su
                    * (x0 * u0
                        + x1 * u1
                        + x2 * u2
                        + x3 * u3
                        + x4 * u4
                        + x5 * u5
                        + x6 * u6
                        + x7 * u7)
                    + bu * sx;
            }
            if m1 {
                let bt = xb0 + d_in_u + c0;
                let x0 = x[bt];
                let x1 = x[bt + 1usize];
                let x2 = x[bt + 2usize];
                let x3 = x[bt + 3usize];
                let x4 = x[bt + 4usize];
                let x5 = x[bt + 5usize];
                let x6 = x[bt + 6usize];
                let x7 = x[bt + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag1 += sg
                    * (x0 * g0
                        + x1 * g1
                        + x2 * g2
                        + x3 * g3
                        + x4 * g4
                        + x5 * g5
                        + x6 * g6
                        + x7 * g7)
                    + bg * sx;
                au1 += su
                    * (x0 * u0
                        + x1 * u1
                        + x2 * u2
                        + x3 * u3
                        + x4 * u4
                        + x5 * u5
                        + x6 * u6
                        + x7 * u7)
                    + bu * sx;
            }
            if m2 {
                let bt = xb0 + 2usize * d_in_u + c0;
                let x0 = x[bt];
                let x1 = x[bt + 1usize];
                let x2 = x[bt + 2usize];
                let x3 = x[bt + 3usize];
                let x4 = x[bt + 4usize];
                let x5 = x[bt + 5usize];
                let x6 = x[bt + 6usize];
                let x7 = x[bt + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag2 += sg
                    * (x0 * g0
                        + x1 * g1
                        + x2 * g2
                        + x3 * g3
                        + x4 * g4
                        + x5 * g5
                        + x6 * g6
                        + x7 * g7)
                    + bg * sx;
                au2 += su
                    * (x0 * u0
                        + x1 * u1
                        + x2 * u2
                        + x3 * u3
                        + x4 * u4
                        + x5 * u5
                        + x6 * u6
                        + x7 * u7)
                    + bu * sx;
            }
            if m3 {
                let bt = xb0 + 3usize * d_in_u + c0;
                let x0 = x[bt];
                let x1 = x[bt + 1usize];
                let x2 = x[bt + 2usize];
                let x3 = x[bt + 3usize];
                let x4 = x[bt + 4usize];
                let x5 = x[bt + 5usize];
                let x6 = x[bt + 6usize];
                let x7 = x[bt + 7usize];
                let sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                ag3 += sg
                    * (x0 * g0
                        + x1 * g1
                        + x2 * g2
                        + x3 * g3
                        + x4 * g4
                        + x5 * g5
                        + x6 * g6
                        + x7 * g7)
                    + bg * sx;
                au3 += su
                    * (x0 * u0
                        + x1 * u1
                        + x2 * u2
                        + x3 * u3
                        + x4 * u4
                        + x5 * u5
                        + x6 * u6
                        + x7 * u7)
                    + bu * sx;
            }
            w_idx += 32usize;
        }

        let h_u_base = u * 16usize * d_ff_u + t_base * d_ff_u;
        let tg0 = plane_sum(ag0);
        let tu0 = plane_sum(au0);
        let tg1 = plane_sum(ag1);
        let tu1 = plane_sum(au1);
        let tg2 = plane_sum(ag2);
        let tu2 = plane_sum(au2);
        let tg3 = plane_sum(ag3);
        let tu3 = plane_sum(au3);
        if tid == 0usize {
            if m0 {
                hidden[h_u_base + row] = tg0 / (1.0_f32 + f32::exp(-tg0)) * tu0;
            }
            if m1 {
                hidden[h_u_base + d_ff_u + row] = tg1 / (1.0_f32 + f32::exp(-tg1)) * tu1;
            }
            if m2 {
                hidden[h_u_base + 2usize * d_ff_u + row] = tg2 / (1.0_f32 + f32::exp(-tg2)) * tu2;
            }
            if m3 {
                hidden[h_u_base + 3usize * d_ff_u + row] = tg3 / (1.0_f32 + f32::exp(-tg3)) * tu3;
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`) GPU-indexed `down_proj` + weighted combine over
    /// deduplicated `unique_ids[0..max_unique]`, tiled in 4-token register sub-tiles along
    /// `CUBE_POS_Y` (zero `Array<f32>` stack spills, runtime `batch_m` / `max_unique`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_w4_moe_down_combine_tile16_kernel(
        hidden: &Tensor<f32>,
        down_packed: &Tensor<u32>,
        down_sb: &Tensor<u32>,
        unique_ids: &Tensor<i32>,
        unique_weights: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        out_offset: u32,
        batch_m: u32,
        max_unique: u32,
        #[comptime] d_out: u32,
        #[comptime] d_ff: u32,
        #[comptime] out_stride: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let row = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let t_base = (CUBE_POS_Y as usize) * 4usize;
        let bm = batch_m as usize;
        if t_base >= bm {
            terminate!();
        }
        let rem = bm - t_base;
        let d_out_u = d_out as usize;
        let d_ff_u = d_ff as usize;
        let n_words = (d_ff / 8u32) as usize;
        let n_groups = (d_ff / 64u32) as usize;
        let mu = max_unique as usize;

        let mut tot0 = 0.0_f32;
        let mut tot1 = 0.0_f32;
        let mut tot2 = 0.0_f32;
        let mut tot3 = 0.0_f32;

        if row < d_out_u {
            let mut u = 0usize;
            while u < mu {
                let e_i32 = unique_ids[u];
                if e_i32 >= 1_000_000_000i32 {
                    break;
                }
                let e = e_i32 as usize;
                let wb = u * 16usize + t_base;
                let rw0 = unique_weights[wb];
                let mut rw1 = 0.0_f32;
                if rem >= 2usize {
                    rw1 = unique_weights[wb + 1usize];
                }
                let mut rw2 = 0.0_f32;
                if rem >= 3usize {
                    rw2 = unique_weights[wb + 2usize];
                }
                let mut rw3 = 0.0_f32;
                if rem >= 4usize {
                    rw3 = unique_weights[wb + 3usize];
                }
                let m0 = rw0 != 0.0_f32;
                let m1 = rw1 != 0.0_f32;
                let m2 = rw2 != 0.0_f32;
                let m3 = rw3 != 0.0_f32;

                if m0 || m1 || m2 || m3 {
                    let rg = e * d_out_u + row;
                    let p_base = rg * n_words;
                    let g_base = rg * n_groups;
                    let h_u_base = u * 16usize * d_ff_u + t_base * d_ff_u;

                    let mut w_idx = tid;
                    while w_idx < n_words {
                        let g = w_idx / 8usize;
                        let c0 = w_idx * 8usize;
                        let wd = down_packed[p_base + w_idx];
                        let sbd = down_sb[g_base + g];
                        let sd = unpack_f16_lo(sbd & 0xFFFFu32);
                        let bd = unpack_f16_lo((sbd >> 16u32) & 0xFFFFu32);
                        let q0 = f32::cast_from(wd & 0xFu32);
                        let q1 = f32::cast_from((wd >> 4u32) & 0xFu32);
                        let q2 = f32::cast_from((wd >> 8u32) & 0xFu32);
                        let q3 = f32::cast_from((wd >> 12u32) & 0xFu32);
                        let q4 = f32::cast_from((wd >> 16u32) & 0xFu32);
                        let q5 = f32::cast_from((wd >> 20u32) & 0xFu32);
                        let q6 = f32::cast_from((wd >> 24u32) & 0xFu32);
                        let q7 = f32::cast_from((wd >> 28u32) & 0xFu32);

                        if m0 {
                            let bt = h_u_base + c0;
                            let x0 = hidden[bt];
                            let x1 = hidden[bt + 1usize];
                            let x2 = hidden[bt + 2usize];
                            let x3 = hidden[bt + 3usize];
                            let x4 = hidden[bt + 4usize];
                            let x5 = hidden[bt + 5usize];
                            let x6 = hidden[bt + 6usize];
                            let x7 = hidden[bt + 7usize];
                            tot0 += rw0
                                * (sd
                                    * (x0 * q0
                                        + x1 * q1
                                        + x2 * q2
                                        + x3 * q3
                                        + x4 * q4
                                        + x5 * q5
                                        + x6 * q6
                                        + x7 * q7)
                                    + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7));
                        }
                        if m1 {
                            let bt = h_u_base + d_ff_u + c0;
                            let x0 = hidden[bt];
                            let x1 = hidden[bt + 1usize];
                            let x2 = hidden[bt + 2usize];
                            let x3 = hidden[bt + 3usize];
                            let x4 = hidden[bt + 4usize];
                            let x5 = hidden[bt + 5usize];
                            let x6 = hidden[bt + 6usize];
                            let x7 = hidden[bt + 7usize];
                            tot1 += rw1
                                * (sd
                                    * (x0 * q0
                                        + x1 * q1
                                        + x2 * q2
                                        + x3 * q3
                                        + x4 * q4
                                        + x5 * q5
                                        + x6 * q6
                                        + x7 * q7)
                                    + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7));
                        }
                        if m2 {
                            let bt = h_u_base + 2usize * d_ff_u + c0;
                            let x0 = hidden[bt];
                            let x1 = hidden[bt + 1usize];
                            let x2 = hidden[bt + 2usize];
                            let x3 = hidden[bt + 3usize];
                            let x4 = hidden[bt + 4usize];
                            let x5 = hidden[bt + 5usize];
                            let x6 = hidden[bt + 6usize];
                            let x7 = hidden[bt + 7usize];
                            tot2 += rw2
                                * (sd
                                    * (x0 * q0
                                        + x1 * q1
                                        + x2 * q2
                                        + x3 * q3
                                        + x4 * q4
                                        + x5 * q5
                                        + x6 * q6
                                        + x7 * q7)
                                    + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7));
                        }
                        if m3 {
                            let bt = h_u_base + 3usize * d_ff_u + c0;
                            let x0 = hidden[bt];
                            let x1 = hidden[bt + 1usize];
                            let x2 = hidden[bt + 2usize];
                            let x3 = hidden[bt + 3usize];
                            let x4 = hidden[bt + 4usize];
                            let x5 = hidden[bt + 5usize];
                            let x6 = hidden[bt + 6usize];
                            let x7 = hidden[bt + 7usize];
                            tot3 += rw3
                                * (sd
                                    * (x0 * q0
                                        + x1 * q1
                                        + x2 * q2
                                        + x3 * q3
                                        + x4 * q4
                                        + x5 * q5
                                        + x6 * q6
                                        + x7 * q7)
                                    + bd * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7));
                        }
                        w_idx += 32usize;
                    }
                }
                u += 1usize;
            }
        }

        let v0 = plane_sum(tot0);
        let v1 = plane_sum(tot1);
        let v2 = plane_sum(tot2);
        let v3 = plane_sum(tot3);

        if tid == 0usize && row < d_out_u {
            let o_off = out_offset as usize;
            let os = out_stride as usize;
            write_moe_down_epilogue(
                out,
                residual,
                t_base,
                row,
                d_out_u,
                o_off,
                os,
                v0,
                epilogue_mode,
            );
            if rem >= 2usize {
                write_moe_down_epilogue(
                    out,
                    residual,
                    t_base + 1usize,
                    row,
                    d_out_u,
                    o_off,
                    os,
                    v1,
                    epilogue_mode,
                );
            }
            if rem >= 3usize {
                write_moe_down_epilogue(
                    out,
                    residual,
                    t_base + 2usize,
                    row,
                    d_out_u,
                    o_off,
                    os,
                    v2,
                    epilogue_mode,
                );
            }
            if rem >= 4usize {
                write_moe_down_epilogue(
                    out,
                    residual,
                    t_base + 3usize,
                    row,
                    d_out_u,
                    o_off,
                    os,
                    v3,
                    epilogue_mode,
                );
            }
        }
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn write_moe_down_epilogue(
        out: &mut Tensor<f32>,
        residual: &Tensor<f32>,
        t: usize,
        row: usize,
        d_out_u: usize,
        o_off: usize,
        os: usize,
        val: f32,
        #[comptime] epilogue_mode: u32,
    ) {
        let oi = o_off + t * os + row;
        let ri = t * d_out_u + row;
        if epilogue_mode == 0u32 {
            out[oi] = val;
        } else if epilogue_mode == 1u32 {
            out[oi] = residual[ri] + val;
        } else {
            out[oi] = out[oi] + val;
        }
    }

    /// Launch deduplicated batched `M`-token (`batch_m in 2..=16`) W4A16 MoE (router + gate_up + down).
    /// `2..=4` dispatches the unrolled `batch_m` kernels; `5..=16` dispatches `tile16` kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_indexed_w4_moe_batch_m<R: CubeRuntime>(
        x: &CubeTensor<R>,
        router_logits: &CubeTensor<R>,
        route_bias: &CubeTensor<R>,
        gate_packed: &CubeTensor<R>,
        gate_sb: &CubeTensor<R>,
        up_packed: &CubeTensor<R>,
        up_sb: &CubeTensor<R>,
        down_packed: &CubeTensor<R>,
        down_sb: &CubeTensor<R>,
        unique_ids: &CubeTensor<R>,
        unique_weights: &CubeTensor<R>,
        hidden_scratch: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        out_offset: usize,
        out_stride: usize,
        n_experts: usize,
        top_k: usize,
        n_shared: usize,
        d_in: usize,
        d_ff: usize,
        d_out: usize,
        batch_m: usize,
        has_bias: bool,
        epilogue_mode: u32,
    ) {
        assert!((2..=16).contains(&batch_m), "batch_m must be in 2..=16");
        assert!(
            (1..=32).contains(&n_experts),
            "batched MoE router requires 1 <= n_experts <= 32"
        );
        let max_unique = (batch_m * top_k).min(n_experts) + n_shared;
        let cubes_ff = d_ff.div_ceil(4) as u32;
        let cubes_out = d_out.div_ceil(4) as u32;
        if batch_m <= 4 {
            moe_router_unique_batch_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                router_logits.clone().into_tensor_arg(),
                route_bias.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                n_experts as u32,
                top_k as u32,
                n_shared as u32,
                batch_m as u32,
                max_unique as u32,
                has_bias,
            );
            indexed_w4_moe_gate_up_silu_batch_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes_ff, max_unique as u32, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                gate_packed.clone().into_tensor_arg(),
                gate_sb.clone().into_tensor_arg(),
                up_packed.clone().into_tensor_arg(),
                up_sb.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                hidden_scratch.clone().into_tensor_arg(),
                d_ff as u32,
                d_in as u32,
                batch_m as u32,
            );
            indexed_w4_moe_down_combine_batch_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes_out, 1, 1),
                CubeDim::new_2d(32, 4),
                hidden_scratch.clone().into_tensor_arg(),
                down_packed.clone().into_tensor_arg(),
                down_sb.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out_offset as u32,
                d_out as u32,
                d_ff as u32,
                out_stride as u32,
                batch_m as u32,
                max_unique as u32,
                epilogue_mode,
            );
        } else {
            let sub4 = batch_m.div_ceil(4) as u32;
            moe_router_unique_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                router_logits.clone().into_tensor_arg(),
                route_bias.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                batch_m as u32,
                max_unique as u32,
                n_experts as u32,
                top_k as u32,
                n_shared as u32,
                has_bias,
            );
            indexed_w4_moe_gate_up_silu_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes_ff, max_unique as u32, sub4),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                gate_packed.clone().into_tensor_arg(),
                gate_sb.clone().into_tensor_arg(),
                up_packed.clone().into_tensor_arg(),
                up_sb.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                hidden_scratch.clone().into_tensor_arg(),
                batch_m as u32,
                d_ff as u32,
                d_in as u32,
            );
            indexed_w4_moe_down_combine_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes_out, sub4, 1),
                CubeDim::new_2d(32, 4),
                hidden_scratch.clone().into_tensor_arg(),
                down_packed.clone().into_tensor_arg(),
                down_sb.clone().into_tensor_arg(),
                unique_ids.clone().into_tensor_arg(),
                unique_weights.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out_offset as u32,
                batch_m as u32,
                max_unique as u32,
                d_out as u32,
                d_ff as u32,
                out_stride as u32,
                epilogue_mode,
            );
        }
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

    #[cfg(feature = "metal")]
    #[test]
    fn metal_moe_tile16_parity() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;
        let (n_experts, top_k, n_shared) = (12usize, 2usize, 1usize);
        let n_tot = n_experts + n_shared;
        let (d_in, d_ff, d_out, batch_m) = (64usize, 64usize, 64usize, 16usize);
        let max_unique = (batch_m * top_k).min(n_experts) + n_shared;

        let x_h: Vec<f32> = (0..batch_m * d_in)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let logits_h: Vec<f32> = (0..batch_m * n_experts)
            .map(|i| ((i as f32) * 0.41).sin() * 2.0)
            .collect();
        let bias_h: Vec<f32> = (0..n_experts)
            .map(|e| ((e as f32) * 0.27).cos() * 0.2)
            .collect();
        let res_h: Vec<f32> = (0..batch_m * d_out)
            .map(|i| ((i as f32) * 0.017).cos() * 0.3)
            .collect();

        let (gp_h, gsb_h) = make_quant(n_tot * d_ff, d_in, 11);
        let (up_h, usb_h) = make_quant(n_tot * d_ff, d_in, 23);
        let (dp_h, dsb_h) = make_quant(n_tot * d_out, d_ff, 37);

        let to_u32_ct = |v: &[u32]| {
            Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(v.iter().map(|&x| x as i32).collect::<Vec<_>>(), [v.len()]),
                &dev,
            )
            .into_primitive()
        };
        let to_f32_ct = |v: &[f32]| {
            Tensor::<RawMetal, 1>::from_data(TensorData::new(v.to_vec(), [v.len()]), &dev)
                .into_primitive()
                .tensor()
        };

        let x_ct = to_f32_ct(&x_h);
        let logits_ct = to_f32_ct(&logits_h);
        let bias_ct = to_f32_ct(&bias_h);
        let res_ct = to_f32_ct(&res_h);
        let gp_ct = to_u32_ct(&gp_h);
        let gsb_ct = to_u32_ct(&gsb_h);
        let up_ct = to_u32_ct(&up_h);
        let usb_ct = to_u32_ct(&usb_h);
        let dp_ct = to_u32_ct(&dp_h);
        let dsb_ct = to_u32_ct(&dsb_h);

        let uids_ct = Tensor::<RawMetal, 1, Int>::zeros([max_unique], &dev).into_primitive();
        let uws_ct = Tensor::<RawMetal, 1>::zeros([max_unique * 16], &dev)
            .into_primitive()
            .tensor();
        let hid_ct = Tensor::<RawMetal, 1>::zeros([max_unique * 16 * d_ff], &dev)
            .into_primitive()
            .tensor();
        let out_ct = Tensor::<RawMetal, 1>::zeros([batch_m * d_out], &dev)
            .into_primitive()
            .tensor();

        gpu::launch_indexed_w4_moe_batch_m(
            &x_ct, &logits_ct, &bias_ct, &gp_ct, &gsb_ct, &up_ct, &usb_ct, &dp_ct, &dsb_ct,
            &uids_ct, &uws_ct, &hid_ct, &res_ct, &out_ct, 0, d_out, n_experts, top_k, n_shared,
            d_in, d_ff, d_out, batch_m, true, 1,
        );
        let got = f32::from_bytes(&out_ct.client.read_one(out_ct.handle.clone()).unwrap()).to_vec();

        for t in 0..batch_m {
            let (ids, ws) = moe_router_topk_cpu(
                &logits_h[t * n_experts..(t + 1) * n_experts],
                Some(&bias_h),
                top_k,
                n_shared,
            );
            let exp = indexed_w4_moe_cpu(
                &x_h[t * d_in..(t + 1) * d_in],
                &gp_h,
                &gsb_h,
                &up_h,
                &usb_h,
                &dp_h,
                &dsb_h,
                &ids,
                &ws,
                d_in,
                d_ff,
                d_out,
            );
            let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            for r in 0..d_out {
                let err = (got[t * d_out + r] - (res_h[t * d_out + r] + exp[r])).abs() / scale;
                assert!(err < 1e-4, "MoE tile16 mismatch t={t} r={r} err={err}");
            }
        }

        // Edge cases: batch_m in [5, 15, 16], epilogue modes 0/1/2, n_shared=0, has_bias=false,
        // and strided output buffer with non-zero out_offset (BlockAttnRes partial bank).
        let out_stride = d_out * 3;
        let out_offset = d_out;
        for &(bm, ns, has_bias) in &[
            (5usize, 0usize, false),
            (15usize, 1usize, false),
            (16usize, 0usize, true),
        ] {
            let x_sub = &x_h[..bm * d_in];
            let logits_sub = &logits_h[..bm * n_experts];
            let res_sub = &res_h[..bm * d_out];
            let x_sub_ct = to_f32_ct(x_sub);
            let logits_sub_ct = to_f32_ct(logits_sub);
            let res_sub_ct = to_f32_ct(res_sub);
            let init_out: Vec<f32> = (0..bm * out_stride)
                .map(|i| ((i as f32) * 0.019).sin() * 0.2)
                .collect();

            for mode in 0u32..=2u32 {
                let o_ct = to_f32_ct(&init_out);
                gpu::launch_indexed_w4_moe_batch_m(
                    &x_sub_ct,
                    &logits_sub_ct,
                    &bias_ct,
                    &gp_ct,
                    &gsb_ct,
                    &up_ct,
                    &usb_ct,
                    &dp_ct,
                    &dsb_ct,
                    &uids_ct,
                    &uws_ct,
                    &hid_ct,
                    &res_sub_ct,
                    &o_ct,
                    out_offset,
                    out_stride,
                    n_experts,
                    top_k,
                    ns,
                    d_in,
                    d_ff,
                    d_out,
                    bm,
                    has_bias,
                    mode,
                );
                let got_o =
                    f32::from_bytes(&o_ct.client.read_one(o_ct.handle.clone()).unwrap()).to_vec();
                for t in 0..bm {
                    let (ids, ws) = moe_router_topk_cpu(
                        &logits_sub[t * n_experts..(t + 1) * n_experts],
                        if has_bias { Some(&bias_h) } else { None },
                        top_k,
                        ns,
                    );
                    let exp = indexed_w4_moe_cpu(
                        &x_sub[t * d_in..(t + 1) * d_in],
                        &gp_h,
                        &gsb_h,
                        &up_h,
                        &usb_h,
                        &dp_h,
                        &dsb_h,
                        &ids,
                        &ws,
                        d_in,
                        d_ff,
                        d_out,
                    );
                    let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                    for r in 0..d_out {
                        let oi = out_offset + t * out_stride + r;
                        let exp_o = match mode {
                            0 => exp[r],
                            1 => res_sub[t * d_out + r] + exp[r],
                            _ => init_out[oi] + exp[r],
                        };
                        let err = (got_o[oi] - exp_o).abs() / scale;
                        assert!(
                            err < 1e-4,
                            "MoE tile16 bm={bm} ns={ns} bias={has_bias} mode={mode} t={t} r={r} err={err}"
                        );
                    }
                    // Adjacent untouched slot in out buffer must remain intact
                    let untouched = t * out_stride;
                    assert_eq!(got_o[untouched], init_out[untouched]);
                }
            }
        }

        // Panic guards for out-of-range batch_m (0, 1, 17)
        for bad_m in [0usize, 1, 17] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gpu::launch_indexed_w4_moe_batch_m(
                        &x_ct, &logits_ct, &bias_ct, &gp_ct, &gsb_ct, &up_ct, &usb_ct, &dp_ct,
                        &dsb_ct, &uids_ct, &uws_ct, &hid_ct, &res_ct, &out_ct, 0, d_out, n_experts,
                        top_k, n_shared, d_in, d_ff, d_out, bad_m, true, 0,
                    );
                }))
                .is_err(),
                "MoE batch_m must panic for batch_m={bad_m}"
            );
        }
    }
}
