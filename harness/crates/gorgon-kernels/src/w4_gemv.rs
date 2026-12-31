//! 4-row-reusing, `plane_sum`-reduced W4A16 (`group_size=64`) GEMV with packed `u32` `f16` `(scale, bias)`.

use crate::unpack_f16_pair;

/// Portable CPU reference for W4A16 (`group_size=64`, 8 4-bit codes per `u32`, packed `f16`
/// `(scale, bias)` per `u32`) GEMV:
/// `out[r] = sum_{c=0..cols} x[c] * (q(r, c) * scale(r, c/64) + bias(r, c/64))`.
pub fn w4_affine_g64_gemv_cpu(
    x: &[f32],
    packed: &[u32],
    sb_packed: &[u32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(cols % 64, 0, "cols ({cols}) must be a multiple of 64");
    let n_words = cols / 8;
    let n_groups = cols / 64;
    assert_eq!(x.len(), cols);
    assert_eq!(packed.len(), rows * n_words);
    assert_eq!(sb_packed.len(), rows * n_groups);

    let mut out = vec![0.0_f32; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let p_base = r * n_words;
        let g_base = r * n_groups;
        for w_idx in 0..n_words {
            let word = packed[p_base + w_idx];
            let g = w_idx / 8;
            let (s, b) = unpack_f16_pair(sb_packed[g_base + g]);
            let s64 = s as f64;
            let b64 = b as f64;
            let c0 = w_idx * 8;
            for k in 0..8 {
                let q = ((word >> (k * 4)) & 0xF) as f64;
                acc += (x[c0 + k] as f64) * (q * s64 + b64);
            }
        }
        *out_r = acc as f32;
    }
    out
}

/// Portable CPU reference for W8A16 (`group_size=64`, 4 8-bit codes per `u32`, packed `f16`
/// `(scale, bias)` per `u32`) GEMV.
pub fn w8_affine_g64_gemv_cpu(
    x: &[f32],
    packed: &[u32],
    sb_packed: &[u32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(cols % 64, 0, "cols ({cols}) must be a multiple of 64");
    let n_words = cols / 4;
    let n_groups = cols / 64;
    assert_eq!(x.len(), cols);
    assert_eq!(packed.len(), rows * n_words);
    assert_eq!(sb_packed.len(), rows * n_groups);

    let mut out = vec![0.0_f32; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let p_base = r * n_words;
        let g_base = r * n_groups;
        for w_idx in 0..n_words {
            let word = packed[p_base + w_idx];
            let g = w_idx / 16;
            let (s, b) = unpack_f16_pair(sb_packed[g_base + g]);
            let s64 = s as f64;
            let b64 = b as f64;
            let c0 = w_idx * 4;
            for k in 0..4 {
                let q = ((word >> (k * 8)) & 0xFF) as f64;
                acc += (x[c0 + k] as f64) * (q * s64 + b64);
            }
        }
        *out_r = acc as f32;
    }
    out
}

/// Portable CPU reference for dense `f32` GEMV: `out[r] = sum_c w[r, c] * x[c] + bias[r]`.
pub fn dense_f32_gemv_cpu(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), cols);
    assert_eq!(weight.len(), rows * cols);
    let mut out = vec![0.0_f32; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let mut acc = bias.map_or(0.0_f64, |b| b[r] as f64);
        let base = r * cols;
        for c in 0..cols {
            acc += (weight[base + c] as f64) * (x[c] as f64);
        }
        *out_r = acc as f32;
    }
    out
}

#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use cubecl::prelude::*;
    use half::f16;

    /// Hardware 1-cycle IEEE-754 binary16 (lower 16 bits of `bits`) -> `f32` via native `f16` reinterpret.
    #[cube]
    pub fn unpack_f16_lo(bits: u32) -> f32 {
        f32::cast_from(f16::reinterpret(u16::cast_from(bits)))
    }

    #[cube]
    fn dot_w4_u32_vec4(w: u32, xa: Vector<f32, Const<4>>, xb: Vector<f32, Const<4>>) -> f32 {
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
    fn dot_w8_u32_vec4(w: u32, xv: Vector<f32, Const<4>>) -> f32 {
        xv[0] * f32::cast_from(w & 0xFFu32)
            + xv[1] * f32::cast_from((w >> 8u32) & 0xFFu32)
            + xv[2] * f32::cast_from((w >> 16u32) & 0xFFu32)
            + xv[3] * f32::cast_from((w >> 24u32) & 0xFFu32)
    }

    #[cube]
    fn sum_vec4(v: Vector<f32, Const<4>>) -> f32 {
        v[0] + v[1] + v[2] + v[3]
    }

    /// 4-row-reusing `plane_sum` W4A16 (`group_size=64`) GEMV kernel with fused epilogue:
    /// - `epilogue_mode == 0`: `out[out_offset + r] = t`
    /// - `epilogue_mode == 1`: `out[out_offset + r] = residual[r] + t`
    /// - `epilogue_mode == 2`: `out[out_offset + r] += t`
    /// - `epilogue_mode == 3`: `out[out_offset + r] = residual[r] + t` and `accum_out[accum_offset + r] = t`
    /// - `epilogue_mode == 4`: `out[out_offset + r] = residual[r] + t` and `accum_out[accum_offset + r] += t`
    ///
    /// Vectorized with `Vector<f32, Const<4>>` (`float4`) activation loads and
    /// `Vector<u32, Const<2>>` (`uint2`, 16 weights = 1/4 group) weight loads (100% warp
    /// efficiency on `cols = 1024, 1536, 3072`), accumulating in `f32`.
    ///
    /// Launch with `CubeDim::new_2d(32, 4)` (16 rows per workgroup, 4 rows per 32-thread plane).
    #[cube(launch)]
    pub fn w4_affine_g64_gemv_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        packed: &Tensor<Vector<u32, Const<2>>>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32 (1 simdgroup / warp)
        let local_q = UNIT_POS_Y as usize; // 0..4
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = rows as usize;
        let n_v2 = (cols / 16u32) as usize;
        let n_groups = (cols / 64u32) as usize;

        let has0 = r0 < rows_u;
        let has1 = r1 < rows_u;
        let has2 = r2 < rows_u;
        let has3 = r3 < rows_u;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if has0 {
            let p0 = r0 * n_v2;
            let p1 = r1 * n_v2;
            let p2 = r2 * n_v2;
            let p3 = r3 * n_v2;
            let g0 = r0 * n_groups;
            let g1 = r1 * n_groups;
            let g2 = r2 * n_groups;
            let g3 = r3 * n_groups;

            let mut v_idx = tid;
            while v_idx < n_v2 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x = sum_vec4(xv0) + sum_vec4(xv1) + sum_vec4(xv2) + sum_vec4(xv3);

                let w0 = packed[p0 + v_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = dot_w4_u32_vec4(w0[0], xv0, xv1) + dot_w4_u32_vec4(w0[1], xv2, xv3);
                acc0 += s0 * dq0 + b0 * sum_x;

                if has1 {
                    let w1 = packed[p1 + v_idx];
                    let sb1 = sb_packed[g1 + g];
                    let s1 = unpack_f16_lo(sb1 & 0xFFFFu32);
                    let b1 = unpack_f16_lo((sb1 >> 16u32) & 0xFFFFu32);
                    let dq1 = dot_w4_u32_vec4(w1[0], xv0, xv1) + dot_w4_u32_vec4(w1[1], xv2, xv3);
                    acc1 += s1 * dq1 + b1 * sum_x;
                }

                if has2 {
                    let w2 = packed[p2 + v_idx];
                    let sb2 = sb_packed[g2 + g];
                    let s2 = unpack_f16_lo(sb2 & 0xFFFFu32);
                    let b2 = unpack_f16_lo((sb2 >> 16u32) & 0xFFFFu32);
                    let dq2 = dot_w4_u32_vec4(w2[0], xv0, xv1) + dot_w4_u32_vec4(w2[1], xv2, xv3);
                    acc2 += s2 * dq2 + b2 * sum_x;
                }

                if has3 {
                    let w3 = packed[p3 + v_idx];
                    let sb3 = sb_packed[g3 + g];
                    let s3 = unpack_f16_lo(sb3 & 0xFFFFu32);
                    let b3 = unpack_f16_lo((sb3 >> 16u32) & 0xFFFFu32);
                    let dq3 = dot_w4_u32_vec4(w3[0], xv0, xv1) + dot_w4_u32_vec4(w3[1], xv2, xv3);
                    acc3 += s3 * dq3 + b3 * sum_x;
                }

                v_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            if has0 {
                if epilogue_mode == 0u32 {
                    out[o_off + r0] = t0;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r0] = residual[r0] + t0;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r0] = out[o_off + r0] + t0;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r0] = residual[r0] + t0;
                    accum_out[a_off + r0] = t0;
                } else {
                    out[o_off + r0] = residual[r0] + t0;
                    accum_out[a_off + r0] = accum_out[a_off + r0] + t0;
                }
            }
            if has1 {
                if epilogue_mode == 0u32 {
                    out[o_off + r1] = t1;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r1] = residual[r1] + t1;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r1] = out[o_off + r1] + t1;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r1] = residual[r1] + t1;
                    accum_out[a_off + r1] = t1;
                } else {
                    out[o_off + r1] = residual[r1] + t1;
                    accum_out[a_off + r1] = accum_out[a_off + r1] + t1;
                }
            }
            if has2 {
                if epilogue_mode == 0u32 {
                    out[o_off + r2] = t2;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r2] = residual[r2] + t2;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r2] = out[o_off + r2] + t2;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r2] = residual[r2] + t2;
                    accum_out[a_off + r2] = t2;
                } else {
                    out[o_off + r2] = residual[r2] + t2;
                    accum_out[a_off + r2] = accum_out[a_off + r2] + t2;
                }
            }
            if has3 {
                if epilogue_mode == 0u32 {
                    out[o_off + r3] = t3;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r3] = residual[r3] + t3;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r3] = out[o_off + r3] + t3;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r3] = residual[r3] + t3;
                    accum_out[a_off + r3] = t3;
                } else {
                    out[o_off + r3] = residual[r3] + t3;
                    accum_out[a_off + r3] = accum_out[a_off + r3] + t3;
                }
            }
        }
    }

    /// Launch `w4_affine_g64_gemv_kernel` with fused residual/BlockAttnRes epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_w4_affine_g64_gemv_epilogue<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        epilogue_mode: u32,
    ) {
        assert!(
            cols.is_multiple_of(64),
            "w4_affine_g64_gemv_kernel requires cols ({cols}) to be a multiple of 64"
        );
        let cubes = rows.div_ceil(16) as u32;
        w4_affine_g64_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            packed.clone().into_tensor_arg(),
            sb_packed.clone().into_tensor_arg(),
            residual.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            accum_out.clone().into_tensor_arg(),
            out_offset as u32,
            accum_offset as u32,
            rows as u32,
            cols as u32,
            epilogue_mode,
        );
    }

    /// Launch `w4_affine_g64_gemv_kernel` on a CubeCL runtime (plain store mode).
    pub fn launch_w4_affine_g64_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
    ) {
        launch_w4_affine_g64_gemv_epilogue(x, packed, sb_packed, x, out, x, 0, 0, rows, cols, 0);
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_store_row(
        r: usize,
        val: f32,
        conv_state: &Tensor<f32>,
        conv_w: &Tensor<f32>,
        conv_b: &Tensor<f32>,
        xc_out: &mut Tensor<f32>,
        next_conv_state: &mut Tensor<f32>,
        z_out: &mut Tensor<f32>,
        #[comptime] d_inner: u32,
        #[comptime] d_conv: u32,
    ) {
        let d_u = d_inner as usize;
        if r < d_u {
            let k_u = d_conv as usize;
            let hist = k_u - 1usize;
            let mut acc = conv_b[r];
            let w_base = r * k_u;
            #[unroll]
            for tap in 0..hist {
                acc += conv_state[tap * d_u + r] * conv_w[w_base + tap];
            }
            acc += val * conv_w[w_base + hist];
            let sig = 1.0_f32 / (1.0_f32 + f32::exp(-acc));
            xc_out[r] = acc * sig;
            #[unroll]
            for tap in 0..hist {
                if tap + 1usize < hist {
                    next_conv_state[tap * d_u + r] = conv_state[(tap + 1usize) * d_u + r];
                } else {
                    next_conv_state[tap * d_u + r] = val;
                }
            }
        } else {
            z_out[r] = val;
        }
    }

    /// Fused Mamba-2 `in_proj` W4A16 GEMV (`rows = 2 * d_inner`) + causal `conv1d_silu_step`
    /// on the `x_main` half (`r < d_inner`), eliminating all 24 `conv1d_silu_step` launches/tok
    /// and the intermediate `x_main` global write/read.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn w4_in_proj_conv1d_silu_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        packed: &Tensor<Vector<u32, Const<2>>>,
        sb_packed: &Tensor<u32>,
        conv_state: &Tensor<f32>,
        conv_w: &Tensor<f32>,
        conv_b: &Tensor<f32>,
        xc_out: &mut Tensor<f32>,
        next_conv_state: &mut Tensor<f32>,
        z_out: &mut Tensor<f32>,
        #[comptime] d_inner: u32,
        #[comptime] cols: u32,
        #[comptime] d_conv: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let local_q = UNIT_POS_Y as usize;
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = (2u32 * d_inner) as usize;
        let n_v2 = (cols / 16u32) as usize;
        let n_groups = (cols / 64u32) as usize;

        let has0 = r0 < rows_u;
        let has1 = r1 < rows_u;
        let has2 = r2 < rows_u;
        let has3 = r3 < rows_u;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if has0 {
            let p0 = r0 * n_v2;
            let p1 = r1 * n_v2;
            let p2 = r2 * n_v2;
            let p3 = r3 * n_v2;
            let g0 = r0 * n_groups;
            let g1 = r1 * n_groups;
            let g2 = r2 * n_groups;
            let g3 = r3 * n_groups;

            let mut v_idx = tid;
            while v_idx < n_v2 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x = sum_vec4(xv0) + sum_vec4(xv1) + sum_vec4(xv2) + sum_vec4(xv3);

                let w0 = packed[p0 + v_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = dot_w4_u32_vec4(w0[0], xv0, xv1) + dot_w4_u32_vec4(w0[1], xv2, xv3);
                acc0 += s0 * dq0 + b0 * sum_x;

                if has1 {
                    let w1 = packed[p1 + v_idx];
                    let sb1 = sb_packed[g1 + g];
                    let s1 = unpack_f16_lo(sb1 & 0xFFFFu32);
                    let b1 = unpack_f16_lo((sb1 >> 16u32) & 0xFFFFu32);
                    let dq1 = dot_w4_u32_vec4(w1[0], xv0, xv1) + dot_w4_u32_vec4(w1[1], xv2, xv3);
                    acc1 += s1 * dq1 + b1 * sum_x;
                }

                if has2 {
                    let w2 = packed[p2 + v_idx];
                    let sb2 = sb_packed[g2 + g];
                    let s2 = unpack_f16_lo(sb2 & 0xFFFFu32);
                    let b2 = unpack_f16_lo((sb2 >> 16u32) & 0xFFFFu32);
                    let dq2 = dot_w4_u32_vec4(w2[0], xv0, xv1) + dot_w4_u32_vec4(w2[1], xv2, xv3);
                    acc2 += s2 * dq2 + b2 * sum_x;
                }

                if has3 {
                    let w3 = packed[p3 + v_idx];
                    let sb3 = sb_packed[g3 + g];
                    let s3 = unpack_f16_lo(sb3 & 0xFFFFu32);
                    let b3 = unpack_f16_lo((sb3 >> 16u32) & 0xFFFFu32);
                    let dq3 = dot_w4_u32_vec4(w3[0], xv0, xv1) + dot_w4_u32_vec4(w3[1], xv2, xv3);
                    acc3 += s3 * dq3 + b3 * sum_x;
                }

                v_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            if has0 {
                conv1d_silu_store_row(
                    r0,
                    t0,
                    conv_state,
                    conv_w,
                    conv_b,
                    xc_out,
                    next_conv_state,
                    z_out,
                    d_inner,
                    d_conv,
                );
            }
            if has1 {
                conv1d_silu_store_row(
                    r1,
                    t1,
                    conv_state,
                    conv_w,
                    conv_b,
                    xc_out,
                    next_conv_state,
                    z_out,
                    d_inner,
                    d_conv,
                );
            }
            if has2 {
                conv1d_silu_store_row(
                    r2,
                    t2,
                    conv_state,
                    conv_w,
                    conv_b,
                    xc_out,
                    next_conv_state,
                    z_out,
                    d_inner,
                    d_conv,
                );
            }
            if has3 {
                conv1d_silu_store_row(
                    r3,
                    t3,
                    conv_state,
                    conv_w,
                    conv_b,
                    xc_out,
                    next_conv_state,
                    z_out,
                    d_inner,
                    d_conv,
                );
            }
        }
    }

    /// Launch fused Mamba-2 `in_proj` W4A16 GEMV + `conv1d_silu_step`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_w4_in_proj_conv1d_silu<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        conv_state: &CubeTensor<R>,
        conv_w: &CubeTensor<R>,
        conv_b: &CubeTensor<R>,
        xc_out: &CubeTensor<R>,
        next_conv_state: &CubeTensor<R>,
        z_out: &CubeTensor<R>,
        d_inner: usize,
        cols: usize,
        d_conv: usize,
    ) {
        assert!(
            cols.is_multiple_of(64),
            "w4_in_proj_conv1d_silu_kernel requires cols ({cols}) to be a multiple of 64"
        );
        let rows = 2 * d_inner;
        let cubes = rows.div_ceil(16) as u32;
        w4_in_proj_conv1d_silu_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            packed.clone().into_tensor_arg(),
            sb_packed.clone().into_tensor_arg(),
            conv_state.clone().into_tensor_arg(),
            conv_w.clone().into_tensor_arg(),
            conv_b.clone().into_tensor_arg(),
            xc_out.clone().into_tensor_arg(),
            next_conv_state.clone().into_tensor_arg(),
            z_out.clone().into_tensor_arg(),
            d_inner as u32,
            cols as u32,
            d_conv as u32,
        );
    }

    /// 4-row-reusing `plane_sum` W8A16 (`group_size=64`, 4 8-bit codes per `u32`) GEMV kernel
    /// with fused residual/BlockAttnRes epilogue (`epilogue_mode` 0..=4).
    /// Vectorized with `Vector<f32, Const<4>>` (`float4`) activation loads and
    /// `Vector<u32, Const<4>>` (`uint4`, 16 weights = 1/4 group) weight loads.
    #[cube(launch)]
    pub fn w8_affine_g64_gemv_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        packed: &Tensor<Vector<u32, Const<4>>>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let local_q = UNIT_POS_Y as usize;
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = rows as usize;
        let n_v4 = (cols / 16u32) as usize;
        let n_groups = (cols / 64u32) as usize;

        let has0 = r0 < rows_u;
        let has1 = r1 < rows_u;
        let has2 = r2 < rows_u;
        let has3 = r3 < rows_u;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if has0 {
            let p0 = r0 * n_v4;
            let p1 = r1 * n_v4;
            let p2 = r2 * n_v4;
            let p3 = r3 * n_v4;
            let g0 = r0 * n_groups;
            let g1 = r1 * n_groups;
            let g2 = r2 * n_groups;
            let g3 = r3 * n_groups;

            let mut v_idx = tid;
            while v_idx < n_v4 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x = sum_vec4(xv0) + sum_vec4(xv1) + sum_vec4(xv2) + sum_vec4(xv3);

                let w0 = packed[p0 + v_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = dot_w8_u32_vec4(w0[0], xv0)
                    + dot_w8_u32_vec4(w0[1], xv1)
                    + dot_w8_u32_vec4(w0[2], xv2)
                    + dot_w8_u32_vec4(w0[3], xv3);
                acc0 += s0 * dq0 + b0 * sum_x;

                if has1 {
                    let w1 = packed[p1 + v_idx];
                    let sb1 = sb_packed[g1 + g];
                    let s1 = unpack_f16_lo(sb1 & 0xFFFFu32);
                    let b1 = unpack_f16_lo((sb1 >> 16u32) & 0xFFFFu32);
                    let dq1 = dot_w8_u32_vec4(w1[0], xv0)
                        + dot_w8_u32_vec4(w1[1], xv1)
                        + dot_w8_u32_vec4(w1[2], xv2)
                        + dot_w8_u32_vec4(w1[3], xv3);
                    acc1 += s1 * dq1 + b1 * sum_x;
                }

                if has2 {
                    let w2 = packed[p2 + v_idx];
                    let sb2 = sb_packed[g2 + g];
                    let s2 = unpack_f16_lo(sb2 & 0xFFFFu32);
                    let b2 = unpack_f16_lo((sb2 >> 16u32) & 0xFFFFu32);
                    let dq2 = dot_w8_u32_vec4(w2[0], xv0)
                        + dot_w8_u32_vec4(w2[1], xv1)
                        + dot_w8_u32_vec4(w2[2], xv2)
                        + dot_w8_u32_vec4(w2[3], xv3);
                    acc2 += s2 * dq2 + b2 * sum_x;
                }

                if has3 {
                    let w3 = packed[p3 + v_idx];
                    let sb3 = sb_packed[g3 + g];
                    let s3 = unpack_f16_lo(sb3 & 0xFFFFu32);
                    let b3 = unpack_f16_lo((sb3 >> 16u32) & 0xFFFFu32);
                    let dq3 = dot_w8_u32_vec4(w3[0], xv0)
                        + dot_w8_u32_vec4(w3[1], xv1)
                        + dot_w8_u32_vec4(w3[2], xv2)
                        + dot_w8_u32_vec4(w3[3], xv3);
                    acc3 += s3 * dq3 + b3 * sum_x;
                }

                v_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            if has0 {
                if epilogue_mode == 0u32 {
                    out[o_off + r0] = t0;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r0] = residual[r0] + t0;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r0] = out[o_off + r0] + t0;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r0] = residual[r0] + t0;
                    accum_out[a_off + r0] = t0;
                } else {
                    out[o_off + r0] = residual[r0] + t0;
                    accum_out[a_off + r0] = accum_out[a_off + r0] + t0;
                }
            }
            if has1 {
                if epilogue_mode == 0u32 {
                    out[o_off + r1] = t1;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r1] = residual[r1] + t1;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r1] = out[o_off + r1] + t1;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r1] = residual[r1] + t1;
                    accum_out[a_off + r1] = t1;
                } else {
                    out[o_off + r1] = residual[r1] + t1;
                    accum_out[a_off + r1] = accum_out[a_off + r1] + t1;
                }
            }
            if has2 {
                if epilogue_mode == 0u32 {
                    out[o_off + r2] = t2;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r2] = residual[r2] + t2;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r2] = out[o_off + r2] + t2;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r2] = residual[r2] + t2;
                    accum_out[a_off + r2] = t2;
                } else {
                    out[o_off + r2] = residual[r2] + t2;
                    accum_out[a_off + r2] = accum_out[a_off + r2] + t2;
                }
            }
            if has3 {
                if epilogue_mode == 0u32 {
                    out[o_off + r3] = t3;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r3] = residual[r3] + t3;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r3] = out[o_off + r3] + t3;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r3] = residual[r3] + t3;
                    accum_out[a_off + r3] = t3;
                } else {
                    out[o_off + r3] = residual[r3] + t3;
                    accum_out[a_off + r3] = accum_out[a_off + r3] + t3;
                }
            }
        }
    }

    /// 4-row-reusing `plane_sum` dense `f32` GEMV kernel with optional bias (`has_bias`)
    /// and fused residual/BlockAttnRes epilogue (`epilogue_mode` 0..=4).
    #[cube(launch)]
    pub fn dense_f32_gemv_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        bias: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] has_bias: bool,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let local_q = UNIT_POS_Y as usize;
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = rows as usize;
        let cols_u = cols as usize;

        let has0 = r0 < rows_u;
        let has1 = r1 < rows_u;
        let has2 = r2 < rows_u;
        let has3 = r3 < rows_u;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if has0 {
            let b0 = r0 * cols_u;
            let b1 = r1 * cols_u;
            let b2 = r2 * cols_u;
            let b3 = r3 * cols_u;
            let mut c = tid;
            while c < cols_u {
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
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            if has0 {
                let v0 = if has_bias { t0 + bias[r0] } else { t0 };
                if epilogue_mode == 0u32 {
                    out[o_off + r0] = v0;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r0] = residual[r0] + v0;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r0] = out[o_off + r0] + v0;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r0] = residual[r0] + v0;
                    accum_out[a_off + r0] = v0;
                } else {
                    out[o_off + r0] = residual[r0] + v0;
                    accum_out[a_off + r0] = accum_out[a_off + r0] + v0;
                }
            }
            if has1 {
                let v1 = if has_bias { t1 + bias[r1] } else { t1 };
                if epilogue_mode == 0u32 {
                    out[o_off + r1] = v1;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r1] = residual[r1] + v1;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r1] = out[o_off + r1] + v1;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r1] = residual[r1] + v1;
                    accum_out[a_off + r1] = v1;
                } else {
                    out[o_off + r1] = residual[r1] + v1;
                    accum_out[a_off + r1] = accum_out[a_off + r1] + v1;
                }
            }
            if has2 {
                let v2 = if has_bias { t2 + bias[r2] } else { t2 };
                if epilogue_mode == 0u32 {
                    out[o_off + r2] = v2;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r2] = residual[r2] + v2;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r2] = out[o_off + r2] + v2;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r2] = residual[r2] + v2;
                    accum_out[a_off + r2] = v2;
                } else {
                    out[o_off + r2] = residual[r2] + v2;
                    accum_out[a_off + r2] = accum_out[a_off + r2] + v2;
                }
            }
            if has3 {
                let v3 = if has_bias { t3 + bias[r3] } else { t3 };
                if epilogue_mode == 0u32 {
                    out[o_off + r3] = v3;
                } else if epilogue_mode == 1u32 {
                    out[o_off + r3] = residual[r3] + v3;
                } else if epilogue_mode == 2u32 {
                    out[o_off + r3] = out[o_off + r3] + v3;
                } else if epilogue_mode == 3u32 {
                    out[o_off + r3] = residual[r3] + v3;
                    accum_out[a_off + r3] = v3;
                } else {
                    out[o_off + r3] = residual[r3] + v3;
                    accum_out[a_off + r3] = accum_out[a_off + r3] + v3;
                }
            }
        }
    }

    /// 1-row-per-warp (4 rows/cube) W8A16 (`group_size=64`) GEMV kernel for small-row projections
    /// (`rows <= 512`, e.g. Mamba-2 `x_proj` `[352, 3072]`) to eliminate GPU core tail effects.
    #[cube(launch)]
    pub fn w8_affine_g64_gemv_small_rows_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        packed: &Tensor<Vector<u32, Const<4>>>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let rows_u = rows as usize;
        let n_v4 = (cols / 16u32) as usize;
        let n_groups = (cols / 64u32) as usize;

        let mut acc = 0.0_f32;
        if r < rows_u {
            let p0 = r * n_v4;
            let g0 = r * n_groups;
            let mut v_idx = tid;
            while v_idx < n_v4 {
                let g = v_idx / 4usize;
                let cv = v_idx * 4usize;
                let xv0 = x[cv];
                let xv1 = x[cv + 1usize];
                let xv2 = x[cv + 2usize];
                let xv3 = x[cv + 3usize];
                let sum_x = sum_vec4(xv0) + sum_vec4(xv1) + sum_vec4(xv2) + sum_vec4(xv3);

                let w0 = packed[p0 + v_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = dot_w8_u32_vec4(w0[0], xv0)
                    + dot_w8_u32_vec4(w0[1], xv1)
                    + dot_w8_u32_vec4(w0[2], xv2)
                    + dot_w8_u32_vec4(w0[3], xv3);
                acc += s0 * dq0 + b0 * sum_x;

                v_idx += 32usize;
            }
        }
        let t0 = plane_sum(acc);
        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            if epilogue_mode == 0u32 {
                out[o_off + r] = t0;
            } else if epilogue_mode == 1u32 {
                out[o_off + r] = residual[r] + t0;
            } else if epilogue_mode == 2u32 {
                out[o_off + r] = out[o_off + r] + t0;
            } else if epilogue_mode == 3u32 {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = t0;
            } else {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = accum_out[a_off + r] + t0;
            }
        }
    }

    /// Launch `w8_affine_g64_gemv_kernel` with fused residual/BlockAttnRes epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_w8_affine_g64_gemv_epilogue<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        epilogue_mode: u32,
    ) {
        assert!(
            cols.is_multiple_of(64),
            "w8_affine_g64_gemv_kernel requires cols ({cols}) to be a multiple of 64"
        );
        if rows <= 512 && cols >= 512 {
            let cubes = rows.div_ceil(4) as u32;
            w8_affine_g64_gemv_small_rows_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                sb_packed.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                rows as u32,
                cols as u32,
                epilogue_mode,
            );
            return;
        }
        let cubes = rows.div_ceil(16) as u32;
        w8_affine_g64_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            packed.clone().into_tensor_arg(),
            sb_packed.clone().into_tensor_arg(),
            residual.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            accum_out.clone().into_tensor_arg(),
            out_offset as u32,
            accum_offset as u32,
            rows as u32,
            cols as u32,
            epilogue_mode,
        );
    }

    /// Launch `w8_affine_g64_gemv_kernel` on a CubeCL runtime (plain store mode).
    pub fn launch_w8_affine_g64_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
    ) {
        launch_w8_affine_g64_gemv_epilogue(x, packed, sb_packed, x, out, x, 0, 0, rows, cols, 0);
    }

    /// 1-row-per-cube (128-thread, 4-warp) vectorized dense `f32` GEMV kernel for small-row projections
    /// (`rows <= 64`, `cols >= 256`, `cols % 4 == 0`, e.g. MoE router `[32, 1536]`) so all GPU cores participate.
    #[cube(launch)]
    pub fn dense_f32_gemv_small_rows_kernel(
        x: &Tensor<Vector<f32, Const<4>>>,
        weight: &Tensor<Vector<f32, Const<4>>>,
        bias: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] has_bias: bool,
        #[comptime] epilogue_mode: u32,
    ) {
        let lane = UNIT_POS_X as usize; // 0..32
        let warp = UNIT_POS_Y as usize; // 0..4
        let tid = warp * 32usize + lane; // 0..128
        let r = CUBE_POS_X as usize;
        let rows_u = rows as usize;
        let cols_v4 = (cols / 4u32) as usize;
        if r >= rows_u {
            terminate!();
        }

        let base = r * cols_v4;
        let mut acc = 0.0_f32;
        let mut c = tid;
        while c < cols_v4 {
            let wv = weight[base + c];
            let xv = x[c];
            acc += (wv[0] * xv[0] + wv[1] * xv[1]) + (wv[2] * xv[2] + wv[3] * xv[3]);
            c += 128usize;
        }
        let wsum = plane_sum(acc);
        let mut smem = SharedMemory::<f32>::new(4usize);
        if lane == 0usize {
            smem[warp] = wsum;
        }
        sync_cube();

        if tid == 0usize {
            let t = smem[0] + smem[1] + smem[2] + smem[3];
            let v = if has_bias { t + bias[r] } else { t };
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            if epilogue_mode == 0u32 {
                out[o_off + r] = v;
            } else if epilogue_mode == 1u32 {
                out[o_off + r] = residual[r] + v;
            } else if epilogue_mode == 2u32 {
                out[o_off + r] = out[o_off + r] + v;
            } else if epilogue_mode == 3u32 {
                out[o_off + r] = residual[r] + v;
                accum_out[a_off + r] = v;
            } else {
                out[o_off + r] = residual[r] + v;
                accum_out[a_off + r] = accum_out[a_off + r] + v;
            }
        }
    }

    /// Launch `dense_f32_gemv_kernel` with fused residual/BlockAttnRes epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dense_f32_gemv_epilogue<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        bias: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        has_bias: bool,
        epilogue_mode: u32,
    ) {
        if rows <= 64 && cols >= 256 && cols.is_multiple_of(4) {
            dense_f32_gemv_small_rows_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                weight.clone().into_tensor_arg(),
                bias.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                rows as u32,
                cols as u32,
                has_bias,
                epilogue_mode,
            );
            return;
        }
        let cubes = rows.div_ceil(16) as u32;
        dense_f32_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            residual.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            accum_out.clone().into_tensor_arg(),
            out_offset as u32,
            accum_offset as u32,
            rows as u32,
            cols as u32,
            has_bias,
            epilogue_mode,
        );
    }

    /// Launch `dense_f32_gemv_kernel` on a CubeCL runtime (plain store mode).
    pub fn launch_dense_f32_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        bias: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
        has_bias: bool,
    ) {
        launch_dense_f32_gemv_epilogue(x, weight, bias, x, out, x, 0, 0, rows, cols, has_bias, 0);
    }

    /// Batched `M`-token (`batch_m in 2..=4`) W4A16 (`group_size=64`) GEMM kernel.
    ///
    /// Reads each quantized weight word and `(scale, bias)` pair ONCE and multiplies against
    /// `batch_m` activation vectors `x[t * x_stride + c]` in registers (`CubeDim::new_2d(32, 4)`,
    /// 1 row per warp, 4 rows per workgroup). Supports fused residual/BlockAttnRes epilogue
    /// (`epilogue_mode` 0..=4) with per-token strides (`out_stride`, `accum_stride`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn w4_affine_g64_gemm_m_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] batch_m: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let rows_u = rows as usize;
        let n_words = (cols / 8u32) as usize;
        let n_groups = (cols / 64u32) as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if r < rows_u {
            let p0 = r * n_words;
            let g0 = r * n_groups;
            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 8usize;
                let c0 = w_idx * 8usize;
                let w = packed[p0 + w_idx];
                let sb = sb_packed[g0 + g];
                let s = unpack_f16_lo(sb & 0xFFFFu32);
                let b = unpack_f16_lo((sb >> 16u32) & 0xFFFFu32);

                let q0 = f32::cast_from(w & 0xFu32);
                let q1 = f32::cast_from((w >> 4u32) & 0xFu32);
                let q2 = f32::cast_from((w >> 8u32) & 0xFu32);
                let q3 = f32::cast_from((w >> 12u32) & 0xFu32);
                let q4 = f32::cast_from((w >> 16u32) & 0xFu32);
                let q5 = f32::cast_from((w >> 20u32) & 0xFu32);
                let q6 = f32::cast_from((w >> 24u32) & 0xFu32);
                let q7 = f32::cast_from((w >> 28u32) & 0xFu32);

                // Token 0
                let x00 = x[c0];
                let x01 = x[c0 + 1usize];
                let x02 = x[c0 + 2usize];
                let x03 = x[c0 + 3usize];
                let x04 = x[c0 + 4usize];
                let x05 = x[c0 + 5usize];
                let x06 = x[c0 + 6usize];
                let x07 = x[c0 + 7usize];
                acc0 += s
                    * (x00 * q0
                        + x01 * q1
                        + x02 * q2
                        + x03 * q3
                        + x04 * q4
                        + x05 * q5
                        + x06 * q6
                        + x07 * q7)
                    + b * (x00 + x01 + x02 + x03 + x04 + x05 + x06 + x07);

                if batch_m >= 2u32 {
                    let b1 = xs + c0;
                    let x10 = x[b1];
                    let x11 = x[b1 + 1usize];
                    let x12 = x[b1 + 2usize];
                    let x13 = x[b1 + 3usize];
                    let x14 = x[b1 + 4usize];
                    let x15 = x[b1 + 5usize];
                    let x16 = x[b1 + 6usize];
                    let x17 = x[b1 + 7usize];
                    acc1 += s
                        * (x10 * q0
                            + x11 * q1
                            + x12 * q2
                            + x13 * q3
                            + x14 * q4
                            + x15 * q5
                            + x16 * q6
                            + x17 * q7)
                        + b * (x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17);
                }
                if batch_m >= 3u32 {
                    let b2 = 2usize * xs + c0;
                    let x20 = x[b2];
                    let x21 = x[b2 + 1usize];
                    let x22 = x[b2 + 2usize];
                    let x23 = x[b2 + 3usize];
                    let x24 = x[b2 + 4usize];
                    let x25 = x[b2 + 5usize];
                    let x26 = x[b2 + 6usize];
                    let x27 = x[b2 + 7usize];
                    acc2 += s
                        * (x20 * q0
                            + x21 * q1
                            + x22 * q2
                            + x23 * q3
                            + x24 * q4
                            + x25 * q5
                            + x26 * q6
                            + x27 * q7)
                        + b * (x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27);
                }
                if batch_m >= 4u32 {
                    let b3 = 3usize * xs + c0;
                    let x30 = x[b3];
                    let x31 = x[b3 + 1usize];
                    let x32 = x[b3 + 2usize];
                    let x33 = x[b3 + 3usize];
                    let x34 = x[b3 + 4usize];
                    let x35 = x[b3 + 5usize];
                    let x36 = x[b3 + 6usize];
                    let x37 = x[b3 + 7usize];
                    acc3 += s
                        * (x30 * q0
                            + x31 * q1
                            + x32 * q2
                            + x33 * q3
                            + x34 * q4
                            + x35 * q5
                            + x36 * q6
                            + x37 * q7)
                        + b * (x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37);
                }

                w_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            if epilogue_mode == 0u32 {
                out[o_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = t3;
                }
            } else if epilogue_mode == 1u32 {
                out[o_off + r] = residual[r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                }
            } else if epilogue_mode == 2u32 {
                out[o_off + r] = out[o_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = out[o_off + os + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = out[o_off + 2usize * os + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = out[o_off + 3usize * os + r] + t3;
                }
            } else if epilogue_mode == 3u32 {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = t3;
                }
            } else {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = accum_out[a_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = accum_out[a_off + as_ + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = accum_out[a_off + 2usize * as_ + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = accum_out[a_off + 3usize * as_ + r] + t3;
                }
            }
        }
    }

    /// Batched `M`-token (`batch_m in 2..=4`) W8A16 (`group_size=64`) GEMM kernel.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn w8_affine_g64_gemm_m_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] batch_m: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let rows_u = rows as usize;
        let n_words = (cols / 4u32) as usize;
        let n_groups = (cols / 64u32) as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if r < rows_u {
            let p0 = r * n_words;
            let g0 = r * n_groups;
            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 16usize;
                let c0 = w_idx * 4usize;
                let w = packed[p0 + w_idx];
                let sb = sb_packed[g0 + g];
                let s = unpack_f16_lo(sb & 0xFFFFu32);
                let b = unpack_f16_lo((sb >> 16u32) & 0xFFFFu32);

                let q0 = f32::cast_from(w & 0xFFu32);
                let q1 = f32::cast_from((w >> 8u32) & 0xFFu32);
                let q2 = f32::cast_from((w >> 16u32) & 0xFFu32);
                let q3 = f32::cast_from((w >> 24u32) & 0xFFu32);

                let x00 = x[c0];
                let x01 = x[c0 + 1usize];
                let x02 = x[c0 + 2usize];
                let x03 = x[c0 + 3usize];
                acc0 +=
                    s * (x00 * q0 + x01 * q1 + x02 * q2 + x03 * q3) + b * (x00 + x01 + x02 + x03);

                if batch_m >= 2u32 {
                    let b1 = xs + c0;
                    let x10 = x[b1];
                    let x11 = x[b1 + 1usize];
                    let x12 = x[b1 + 2usize];
                    let x13 = x[b1 + 3usize];
                    acc1 += s * (x10 * q0 + x11 * q1 + x12 * q2 + x13 * q3)
                        + b * (x10 + x11 + x12 + x13);
                }
                if batch_m >= 3u32 {
                    let b2 = 2usize * xs + c0;
                    let x20 = x[b2];
                    let x21 = x[b2 + 1usize];
                    let x22 = x[b2 + 2usize];
                    let x23 = x[b2 + 3usize];
                    acc2 += s * (x20 * q0 + x21 * q1 + x22 * q2 + x23 * q3)
                        + b * (x20 + x21 + x22 + x23);
                }
                if batch_m >= 4u32 {
                    let b3 = 3usize * xs + c0;
                    let x30 = x[b3];
                    let x31 = x[b3 + 1usize];
                    let x32 = x[b3 + 2usize];
                    let x33 = x[b3 + 3usize];
                    acc3 += s * (x30 * q0 + x31 * q1 + x32 * q2 + x33 * q3)
                        + b * (x30 + x31 + x32 + x33);
                }

                w_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            if epilogue_mode == 0u32 {
                out[o_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = t3;
                }
            } else if epilogue_mode == 1u32 {
                out[o_off + r] = residual[r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                }
            } else if epilogue_mode == 2u32 {
                out[o_off + r] = out[o_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = out[o_off + os + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = out[o_off + 2usize * os + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = out[o_off + 3usize * os + r] + t3;
                }
            } else if epilogue_mode == 3u32 {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = t3;
                }
            } else {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = accum_out[a_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = accum_out[a_off + as_ + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = accum_out[a_off + 2usize * as_ + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = accum_out[a_off + 3usize * as_ + r] + t3;
                }
            }
        }
    }

    /// Batched `M`-token (`batch_m in 2..=4`) dense `f32` GEMM kernel.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn dense_f32_gemm_m_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        bias: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] batch_m: u32,
        #[comptime] has_bias: bool,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let rows_u = rows as usize;
        let cols_u = cols as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        if r < rows_u {
            let b0 = r * cols_u;
            let mut c = tid;
            while c < cols_u {
                let w = weight[b0 + c];
                acc0 += w * x[c];
                if batch_m >= 2u32 {
                    acc1 += w * x[xs + c];
                }
                if batch_m >= 3u32 {
                    acc2 += w * x[2usize * xs + c];
                }
                if batch_m >= 4u32 {
                    acc3 += w * x[3usize * xs + c];
                }
                c += 32usize;
            }
        }

        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        let s2 = plane_sum(acc2);
        let s3 = plane_sum(acc3);

        if tid == 0usize && r < rows_u {
            let mut bv = 0.0_f32;
            if has_bias {
                bv = bias[r];
            }
            let t0 = s0 + bv;
            let t1 = s1 + bv;
            let t2 = s2 + bv;
            let t3 = s3 + bv;
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            if epilogue_mode == 0u32 {
                out[o_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = t3;
                }
            } else if epilogue_mode == 1u32 {
                out[o_off + r] = residual[r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                }
            } else if epilogue_mode == 2u32 {
                out[o_off + r] = out[o_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = out[o_off + os + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = out[o_off + 2usize * os + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = out[o_off + 3usize * os + r] + t3;
                }
            } else if epilogue_mode == 3u32 {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = t3;
                }
            } else {
                out[o_off + r] = residual[r] + t0;
                accum_out[a_off + r] = accum_out[a_off + r] + t0;
                if batch_m >= 2u32 {
                    out[o_off + os + r] = residual[rows_u + r] + t1;
                    accum_out[a_off + as_ + r] = accum_out[a_off + as_ + r] + t1;
                }
                if batch_m >= 3u32 {
                    out[o_off + 2usize * os + r] = residual[2usize * rows_u + r] + t2;
                    accum_out[a_off + 2usize * as_ + r] = accum_out[a_off + 2usize * as_ + r] + t2;
                }
                if batch_m >= 4u32 {
                    out[o_off + 3usize * os + r] = residual[3usize * rows_u + r] + t3;
                    accum_out[a_off + 3usize * as_ + r] = accum_out[a_off + 3usize * as_ + r] + t3;
                }
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`) W4A16 (`group_size=64`) GEMM kernel.
    ///
    /// Processes 8-token sub-tiles along `CUBE_POS_Y` (`0..batch_m.div_ceil(8)`) in 8 explicit
    /// scalar registers (`acc0..acc7`, zero stack spill) with runtime `batch_m` (single compiled
    /// shader for all `5..=16`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn w4_affine_g64_gemm_tile16_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        batch_m: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let t_base = (CUBE_POS_Y as usize) * 8usize;
        let bm = batch_m as usize;
        if t_base >= bm {
            terminate!();
        }
        let rem = bm - t_base;
        let rows_u = rows as usize;
        let n_words = (cols / 8u32) as usize;
        let n_groups = (cols / 64u32) as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut acc4 = 0.0_f32;
        let mut acc5 = 0.0_f32;
        let mut acc6 = 0.0_f32;
        let mut acc7 = 0.0_f32;

        let has1 = rem >= 2usize;
        let has2 = rem >= 3usize;
        let has3 = rem >= 4usize;
        let has4 = rem >= 5usize;
        let has5 = rem >= 6usize;
        let has6 = rem >= 7usize;
        let has7 = rem >= 8usize;

        if r < rows_u {
            let p0 = r * n_words;
            let g0 = r * n_groups;
            let xb0 = t_base * xs;
            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 8usize;
                let c0 = w_idx * 8usize;
                let w = packed[p0 + w_idx];
                let sb = sb_packed[g0 + g];
                let s = unpack_f16_lo(sb & 0xFFFFu32);
                let b = unpack_f16_lo((sb >> 16u32) & 0xFFFFu32);

                let q0 = f32::cast_from(w & 0xFu32);
                let q1 = f32::cast_from((w >> 4u32) & 0xFu32);
                let q2 = f32::cast_from((w >> 8u32) & 0xFu32);
                let q3 = f32::cast_from((w >> 12u32) & 0xFu32);
                let q4 = f32::cast_from((w >> 16u32) & 0xFu32);
                let q5 = f32::cast_from((w >> 20u32) & 0xFu32);
                let q6 = f32::cast_from((w >> 24u32) & 0xFu32);
                let q7 = f32::cast_from((w >> 28u32) & 0xFu32);

                let b0 = xb0 + c0;
                let x0 = x[b0];
                let x1 = x[b0 + 1usize];
                let x2 = x[b0 + 2usize];
                let x3 = x[b0 + 3usize];
                let x4 = x[b0 + 4usize];
                let x5 = x[b0 + 5usize];
                let x6 = x[b0 + 6usize];
                let x7 = x[b0 + 7usize];
                acc0 += s
                    * (x0 * q0
                        + x1 * q1
                        + x2 * q2
                        + x3 * q3
                        + x4 * q4
                        + x5 * q5
                        + x6 * q6
                        + x7 * q7)
                    + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);

                if has1 {
                    let b1 = xb0 + xs + c0;
                    let x0 = x[b1];
                    let x1 = x[b1 + 1usize];
                    let x2 = x[b1 + 2usize];
                    let x3 = x[b1 + 3usize];
                    let x4 = x[b1 + 4usize];
                    let x5 = x[b1 + 5usize];
                    let x6 = x[b1 + 6usize];
                    let x7 = x[b1 + 7usize];
                    acc1 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has2 {
                    let b2 = xb0 + 2usize * xs + c0;
                    let x0 = x[b2];
                    let x1 = x[b2 + 1usize];
                    let x2 = x[b2 + 2usize];
                    let x3 = x[b2 + 3usize];
                    let x4 = x[b2 + 4usize];
                    let x5 = x[b2 + 5usize];
                    let x6 = x[b2 + 6usize];
                    let x7 = x[b2 + 7usize];
                    acc2 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has3 {
                    let b3 = xb0 + 3usize * xs + c0;
                    let x0 = x[b3];
                    let x1 = x[b3 + 1usize];
                    let x2 = x[b3 + 2usize];
                    let x3 = x[b3 + 3usize];
                    let x4 = x[b3 + 4usize];
                    let x5 = x[b3 + 5usize];
                    let x6 = x[b3 + 6usize];
                    let x7 = x[b3 + 7usize];
                    acc3 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has4 {
                    let b4 = xb0 + 4usize * xs + c0;
                    let x0 = x[b4];
                    let x1 = x[b4 + 1usize];
                    let x2 = x[b4 + 2usize];
                    let x3 = x[b4 + 3usize];
                    let x4 = x[b4 + 4usize];
                    let x5 = x[b4 + 5usize];
                    let x6 = x[b4 + 6usize];
                    let x7 = x[b4 + 7usize];
                    acc4 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has5 {
                    let b5 = xb0 + 5usize * xs + c0;
                    let x0 = x[b5];
                    let x1 = x[b5 + 1usize];
                    let x2 = x[b5 + 2usize];
                    let x3 = x[b5 + 3usize];
                    let x4 = x[b5 + 4usize];
                    let x5 = x[b5 + 5usize];
                    let x6 = x[b5 + 6usize];
                    let x7 = x[b5 + 7usize];
                    acc5 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has6 {
                    let b6 = xb0 + 6usize * xs + c0;
                    let x0 = x[b6];
                    let x1 = x[b6 + 1usize];
                    let x2 = x[b6 + 2usize];
                    let x3 = x[b6 + 3usize];
                    let x4 = x[b6 + 4usize];
                    let x5 = x[b6 + 5usize];
                    let x6 = x[b6 + 6usize];
                    let x7 = x[b6 + 7usize];
                    acc6 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                if has7 {
                    let b7 = xb0 + 7usize * xs + c0;
                    let x0 = x[b7];
                    let x1 = x[b7 + 1usize];
                    let x2 = x[b7 + 2usize];
                    let x3 = x[b7 + 3usize];
                    let x4 = x[b7 + 4usize];
                    let x5 = x[b7 + 5usize];
                    let x6 = x[b7 + 6usize];
                    let x7 = x[b7 + 7usize];
                    acc7 += s
                        * (x0 * q0
                            + x1 * q1
                            + x2 * q2
                            + x3 * q3
                            + x4 * q4
                            + x5 * q5
                            + x6 * q6
                            + x7 * q7)
                        + b * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }
                w_idx += 32usize;
            }
        }

        let v0 = plane_sum(acc0);
        let v1 = plane_sum(acc1);
        let v2 = plane_sum(acc2);
        let v3 = plane_sum(acc3);
        let v4 = plane_sum(acc4);
        let v5 = plane_sum(acc5);
        let v6 = plane_sum(acc6);
        let v7 = plane_sum(acc7);

        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            write_gemm_epilogue_slot(
                out,
                residual,
                accum_out,
                t_base,
                r,
                rows_u,
                o_off,
                os,
                a_off,
                as_,
                v0,
                epilogue_mode,
            );
            if has1 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 1usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v1,
                    epilogue_mode,
                );
            }
            if has2 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 2usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v2,
                    epilogue_mode,
                );
            }
            if has3 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 3usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v3,
                    epilogue_mode,
                );
            }
            if has4 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 4usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v4,
                    epilogue_mode,
                );
            }
            if has5 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 5usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v5,
                    epilogue_mode,
                );
            }
            if has6 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 6usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v6,
                    epilogue_mode,
                );
            }
            if has7 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 7usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v7,
                    epilogue_mode,
                );
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`) W8A16 (`group_size=64`) GEMM kernel
    /// (8 explicit scalar registers per thread along `CUBE_POS_Y`, runtime `batch_m`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn w8_affine_g64_gemm_tile16_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        batch_m: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let t_base = (CUBE_POS_Y as usize) * 8usize;
        let bm = batch_m as usize;
        if t_base >= bm {
            terminate!();
        }
        let rem = bm - t_base;
        let rows_u = rows as usize;
        let n_words = (cols / 4u32) as usize;
        let n_groups = (cols / 64u32) as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut acc4 = 0.0_f32;
        let mut acc5 = 0.0_f32;
        let mut acc6 = 0.0_f32;
        let mut acc7 = 0.0_f32;

        let has1 = rem >= 2usize;
        let has2 = rem >= 3usize;
        let has3 = rem >= 4usize;
        let has4 = rem >= 5usize;
        let has5 = rem >= 6usize;
        let has6 = rem >= 7usize;
        let has7 = rem >= 8usize;

        if r < rows_u {
            let p0 = r * n_words;
            let g0 = r * n_groups;
            let xb0 = t_base * xs;
            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 16usize;
                let c0 = w_idx * 4usize;
                let w = packed[p0 + w_idx];
                let sb = sb_packed[g0 + g];
                let s = unpack_f16_lo(sb & 0xFFFFu32);
                let b = unpack_f16_lo((sb >> 16u32) & 0xFFFFu32);

                let q0 = f32::cast_from(w & 0xFFu32);
                let q1 = f32::cast_from((w >> 8u32) & 0xFFu32);
                let q2 = f32::cast_from((w >> 16u32) & 0xFFu32);
                let q3 = f32::cast_from((w >> 24u32) & 0xFFu32);

                let b0 = xb0 + c0;
                let x0 = x[b0];
                let x1 = x[b0 + 1usize];
                let x2 = x[b0 + 2usize];
                let x3 = x[b0 + 3usize];
                acc0 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);

                if has1 {
                    let b1 = xb0 + xs + c0;
                    let x0 = x[b1];
                    let x1 = x[b1 + 1usize];
                    let x2 = x[b1 + 2usize];
                    let x3 = x[b1 + 3usize];
                    acc1 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has2 {
                    let b2 = xb0 + 2usize * xs + c0;
                    let x0 = x[b2];
                    let x1 = x[b2 + 1usize];
                    let x2 = x[b2 + 2usize];
                    let x3 = x[b2 + 3usize];
                    acc2 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has3 {
                    let b3 = xb0 + 3usize * xs + c0;
                    let x0 = x[b3];
                    let x1 = x[b3 + 1usize];
                    let x2 = x[b3 + 2usize];
                    let x3 = x[b3 + 3usize];
                    acc3 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has4 {
                    let b4 = xb0 + 4usize * xs + c0;
                    let x0 = x[b4];
                    let x1 = x[b4 + 1usize];
                    let x2 = x[b4 + 2usize];
                    let x3 = x[b4 + 3usize];
                    acc4 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has5 {
                    let b5 = xb0 + 5usize * xs + c0;
                    let x0 = x[b5];
                    let x1 = x[b5 + 1usize];
                    let x2 = x[b5 + 2usize];
                    let x3 = x[b5 + 3usize];
                    acc5 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has6 {
                    let b6 = xb0 + 6usize * xs + c0;
                    let x0 = x[b6];
                    let x1 = x[b6 + 1usize];
                    let x2 = x[b6 + 2usize];
                    let x3 = x[b6 + 3usize];
                    acc6 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                if has7 {
                    let b7 = xb0 + 7usize * xs + c0;
                    let x0 = x[b7];
                    let x1 = x[b7 + 1usize];
                    let x2 = x[b7 + 2usize];
                    let x3 = x[b7 + 3usize];
                    acc7 += s * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3) + b * (x0 + x1 + x2 + x3);
                }
                w_idx += 32usize;
            }
        }

        let v0 = plane_sum(acc0);
        let v1 = plane_sum(acc1);
        let v2 = plane_sum(acc2);
        let v3 = plane_sum(acc3);
        let v4 = plane_sum(acc4);
        let v5 = plane_sum(acc5);
        let v6 = plane_sum(acc6);
        let v7 = plane_sum(acc7);

        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            write_gemm_epilogue_slot(
                out,
                residual,
                accum_out,
                t_base,
                r,
                rows_u,
                o_off,
                os,
                a_off,
                as_,
                v0,
                epilogue_mode,
            );
            if has1 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 1usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v1,
                    epilogue_mode,
                );
            }
            if has2 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 2usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v2,
                    epilogue_mode,
                );
            }
            if has3 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 3usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v3,
                    epilogue_mode,
                );
            }
            if has4 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 4usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v4,
                    epilogue_mode,
                );
            }
            if has5 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 5usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v5,
                    epilogue_mode,
                );
            }
            if has6 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 6usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v6,
                    epilogue_mode,
                );
            }
            if has7 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 7usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v7,
                    epilogue_mode,
                );
            }
        }
    }

    /// Tiled `M`-token (`batch_m in 5..=16`) dense `f32` GEMM kernel
    /// (8 explicit scalar registers per thread along `CUBE_POS_Y`, runtime `batch_m`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn dense_f32_gemm_tile16_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        bias: &Tensor<f32>,
        residual: &Tensor<f32>,
        out: &mut Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        out_offset: u32,
        accum_offset: u32,
        batch_m: u32,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] x_stride: u32,
        #[comptime] out_stride: u32,
        #[comptime] accum_stride: u32,
        #[comptime] has_bias: bool,
        #[comptime] epilogue_mode: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let r = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let t_base = (CUBE_POS_Y as usize) * 8usize;
        let bm = batch_m as usize;
        if t_base >= bm {
            terminate!();
        }
        let rem = bm - t_base;
        let rows_u = rows as usize;
        let cols_u = cols as usize;
        let xs = x_stride as usize;

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut acc4 = 0.0_f32;
        let mut acc5 = 0.0_f32;
        let mut acc6 = 0.0_f32;
        let mut acc7 = 0.0_f32;

        let has1 = rem >= 2usize;
        let has2 = rem >= 3usize;
        let has3 = rem >= 4usize;
        let has4 = rem >= 5usize;
        let has5 = rem >= 6usize;
        let has6 = rem >= 7usize;
        let has7 = rem >= 8usize;

        if r < rows_u {
            let w0 = r * cols_u;
            let xb0 = t_base * xs;
            let mut c = tid;
            while c < cols_u {
                let w = weight[w0 + c];
                acc0 += x[xb0 + c] * w;
                if has1 {
                    acc1 += x[xb0 + xs + c] * w;
                }
                if has2 {
                    acc2 += x[xb0 + 2usize * xs + c] * w;
                }
                if has3 {
                    acc3 += x[xb0 + 3usize * xs + c] * w;
                }
                if has4 {
                    acc4 += x[xb0 + 4usize * xs + c] * w;
                }
                if has5 {
                    acc5 += x[xb0 + 5usize * xs + c] * w;
                }
                if has6 {
                    acc6 += x[xb0 + 6usize * xs + c] * w;
                }
                if has7 {
                    acc7 += x[xb0 + 7usize * xs + c] * w;
                }
                c += 32usize;
            }
        }

        let mut bv = 0.0_f32;
        if has_bias && r < rows_u {
            bv = bias[r];
        }
        let v0 = plane_sum(acc0) + bv;
        let v1 = plane_sum(acc1) + bv;
        let v2 = plane_sum(acc2) + bv;
        let v3 = plane_sum(acc3) + bv;
        let v4 = plane_sum(acc4) + bv;
        let v5 = plane_sum(acc5) + bv;
        let v6 = plane_sum(acc6) + bv;
        let v7 = plane_sum(acc7) + bv;

        if tid == 0usize && r < rows_u {
            let o_off = out_offset as usize;
            let a_off = accum_offset as usize;
            let os = out_stride as usize;
            let as_ = accum_stride as usize;

            write_gemm_epilogue_slot(
                out,
                residual,
                accum_out,
                t_base,
                r,
                rows_u,
                o_off,
                os,
                a_off,
                as_,
                v0,
                epilogue_mode,
            );
            if has1 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 1usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v1,
                    epilogue_mode,
                );
            }
            if has2 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 2usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v2,
                    epilogue_mode,
                );
            }
            if has3 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 3usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v3,
                    epilogue_mode,
                );
            }
            if has4 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 4usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v4,
                    epilogue_mode,
                );
            }
            if has5 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 5usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v5,
                    epilogue_mode,
                );
            }
            if has6 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 6usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v6,
                    epilogue_mode,
                );
            }
            if has7 {
                write_gemm_epilogue_slot(
                    out,
                    residual,
                    accum_out,
                    t_base + 7usize,
                    r,
                    rows_u,
                    o_off,
                    os,
                    a_off,
                    as_,
                    v7,
                    epilogue_mode,
                );
            }
        }
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn write_gemm_epilogue_slot(
        out: &mut Tensor<f32>,
        residual: &Tensor<f32>,
        accum_out: &mut Tensor<f32>,
        t: usize,
        r: usize,
        rows_u: usize,
        o_off: usize,
        os: usize,
        a_off: usize,
        as_: usize,
        val: f32,
        #[comptime] epilogue_mode: u32,
    ) {
        let oi = o_off + t * os + r;
        let ri = t * rows_u + r;
        let ai = a_off + t * as_ + r;
        if epilogue_mode == 0u32 {
            out[oi] = val;
        } else if epilogue_mode == 1u32 {
            out[oi] = residual[ri] + val;
        } else if epilogue_mode == 2u32 {
            out[oi] = out[oi] + val;
        } else if epilogue_mode == 3u32 {
            out[oi] = residual[ri] + val;
            accum_out[ai] = val;
        } else {
            out[oi] = residual[ri] + val;
            accum_out[ai] = accum_out[ai] + val;
        }
    }

    /// Launch batched W4A16 GEMM (`batch_m in 2..=16`; `2..=4` uses unrolled `gemm_m`,
    /// `5..=16` uses `gemm_tile16`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_w4_affine_g64_gemm_m<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        x_stride: usize,
        out_stride: usize,
        accum_stride: usize,
        batch_m: usize,
        epilogue_mode: u32,
    ) {
        assert!((2..=16).contains(&batch_m), "batch_m must be in 2..=16");
        assert!(
            cols.is_multiple_of(64),
            "w4_affine_g64_gemm_m_kernel requires cols ({cols}) to be a multiple of 64"
        );
        let cubes = rows.div_ceil(4) as u32;
        if batch_m <= 4 {
            w4_affine_g64_gemm_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                sb_packed.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                batch_m as u32,
                epilogue_mode,
            );
        } else {
            let y_tiles = batch_m.div_ceil(8) as u32;
            w4_affine_g64_gemm_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, y_tiles, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                sb_packed.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                batch_m as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                epilogue_mode,
            );
        }
    }

    /// Launch batched W8A16 GEMM (`batch_m in 2..=16`; `2..=4` uses unrolled `gemm_m`,
    /// `5..=16` uses `gemm_tile16`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_w8_affine_g64_gemm_m<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        x_stride: usize,
        out_stride: usize,
        accum_stride: usize,
        batch_m: usize,
        epilogue_mode: u32,
    ) {
        assert!((2..=16).contains(&batch_m), "batch_m must be in 2..=16");
        assert!(
            cols.is_multiple_of(64),
            "w8_affine_g64_gemm_m_kernel requires cols ({cols}) to be a multiple of 64"
        );
        let cubes = rows.div_ceil(4) as u32;
        if batch_m <= 4 {
            w8_affine_g64_gemm_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                sb_packed.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                batch_m as u32,
                epilogue_mode,
            );
        } else {
            let y_tiles = batch_m.div_ceil(8) as u32;
            w8_affine_g64_gemm_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, y_tiles, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                sb_packed.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                batch_m as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                epilogue_mode,
            );
        }
    }

    /// Launch batched dense `f32` GEMM (`batch_m in 2..=16`; `2..=4` uses unrolled `gemm_m`,
    /// `5..=16` uses `gemm_tile16`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dense_f32_gemm_m<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        bias: &CubeTensor<R>,
        residual: &CubeTensor<R>,
        out: &CubeTensor<R>,
        accum_out: &CubeTensor<R>,
        out_offset: usize,
        accum_offset: usize,
        rows: usize,
        cols: usize,
        x_stride: usize,
        out_stride: usize,
        accum_stride: usize,
        batch_m: usize,
        has_bias: bool,
        epilogue_mode: u32,
    ) {
        assert!((2..=16).contains(&batch_m), "batch_m must be in 2..=16");
        let cubes = rows.div_ceil(4) as u32;
        if batch_m <= 4 {
            dense_f32_gemm_m_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                weight.clone().into_tensor_arg(),
                bias.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                batch_m as u32,
                has_bias,
                epilogue_mode,
            );
        } else {
            let y_tiles = batch_m.div_ceil(8) as u32;
            dense_f32_gemm_tile16_kernel::launch::<R>(
                &x.client,
                CubeCount::Static(cubes, y_tiles, 1),
                CubeDim::new_2d(32, 4),
                x.clone().into_tensor_arg(),
                weight.clone().into_tensor_arg(),
                bias.clone().into_tensor_arg(),
                residual.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                accum_out.clone().into_tensor_arg(),
                out_offset as u32,
                accum_offset as u32,
                batch_m as u32,
                rows as u32,
                cols as u32,
                x_stride as u32,
                out_stride as u32,
                accum_stride as u32,
                has_bias,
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

    #[test]
    fn f16_pair_pack_unpack_edge_cases() {
        let cases: &[(f32, f32)] = &[
            (0.0, -0.0),
            (1.0, -1.0),
            (0.00000006, -0.00000012), // subnormals
            (0.015625, -0.125),
            (65504.0, -65504.0), // max finite f16
        ];
        for &(s, b) in cases {
            let hs = f16::from_f32(s);
            let hb = f16::from_f32(b);
            let packed = pack_f16_pair(hs, hb);
            let (us, ub) = unpack_f16_pair(packed);
            assert_eq!(us, hs.to_f32());
            assert_eq!(ub, hb.to_f32());
        }
    }

    #[test]
    fn w4_gemv_cpu_sanity() {
        let (rows, cols) = (13, 128);
        let n_words = cols / 8;
        let n_groups = cols / 64;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let packed: Vec<u32> = (0..rows * n_words)
            .map(|i| (i as u32).wrapping_mul(2654435761))
            .collect();
        let sb: Vec<u32> = (0..rows * n_groups)
            .map(|i| {
                pack_f16_pair(
                    f16::from_f32(0.01 + (i % 7) as f32 * 0.005),
                    f16::from_f32(-0.04 + (i % 5) as f32 * 0.01),
                )
            })
            .collect();
        let y = w4_affine_g64_gemv_cpu(&x, &packed, &sb, rows, cols);
        assert_eq!(y.len(), rows);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_w4_gemv_parity_gorgon_shapes() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        // Include non-multiple-of-16 rows (19x128) plus Gorgon 0.1.0 projection shapes
        for (name, rows, cols) in [
            ("tail_rows", 19usize, 128usize),
            ("mamba_in_proj", 6144, 1536),
            ("mamba_out_proj", 1536, 3072),
            ("moe_expert_proj", 1536, 1536),
        ] {
            let n_words = cols / 8;
            let n_groups = cols / 64;
            let x_h: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let p_h: Vec<u32> = (0..rows * n_words)
                .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A)
                .collect();
            let p_i32: Vec<i32> = p_h.iter().map(|&v| v as i32).collect();
            let sb_h: Vec<u32> = (0..rows * n_groups)
                .map(|i| {
                    let s = if i % 29 == 0 {
                        0.00000012 // subnormal f16
                    } else {
                        0.01 + ((i % 17) as f32) * 0.002
                    };
                    let b = if i % 31 == 0 {
                        0.0
                    } else {
                        -0.05 + ((i % 13) as f32) * 0.008
                    };
                    pack_f16_pair(f16::from_f32(s), f16::from_f32(b))
                })
                .collect();
            let sb_i32: Vec<i32> = sb_h.iter().map(|&v| v as i32).collect();

            let x_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(x_h.clone(), [cols]), &dev)
                .into_primitive()
                .tensor();
            let p_ct = Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(p_i32, [rows * n_words]),
                &dev,
            )
            .into_primitive();
            let sb_ct = Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(sb_i32, [rows * n_groups]),
                &dev,
            )
            .into_primitive();
            let o_ct = Tensor::<RawMetal, 1>::zeros([rows], &dev)
                .into_primitive()
                .tensor();

            gpu::launch_w4_affine_g64_gemv(&x_ct, &p_ct, &sb_ct, &o_ct, rows, cols);
            let got_bytes = o_ct.client.read_one(o_ct.handle.clone()).expect("read w4");
            let got = f32::from_bytes(&got_bytes);
            let exp = w4_affine_g64_gemv_cpu(&x_h, &p_h, &sb_h, rows, cols);
            let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            let max_rel = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0.0_f32, f32::max);
            assert!(
                max_rel < 1e-4,
                "w4_gemv Metal parity failed for {name} ({rows}x{cols}): max_rel={max_rel}"
            );
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_w4_and_w8_gemv_edge_cases_and_f16_unpack() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        // Raw binary16 bit patterns covering +0.0, -0.0 (0x8000), smallest/largest +/- subnormals,
        // smallest +/- normals, and typical normal scales/biases.
        let edge_f16_bits: &[u16] = &[
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal (2^-24)
            0x8001, // smallest negative subnormal (-2^-24)
            0x03FF, // largest positive subnormal
            0x83FF, // largest negative subnormal
            0x0400, // smallest positive normal (2^-14)
            0x8400, // smallest negative normal (-2^-14)
            0x3C00, // +1.0
            0xBC00, // -1.0
            0x2C00, // +0.0625
            0xAC00, // -0.0625
        ];

        // Non-multiple-of-16 row counts including 1, 13, 17, 19, 31 across both W4 and W8 kernels.
        let cols = 128usize;
        let x_h: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.75 + 0.1)
            .collect();
        let x_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(x_h.clone(), [cols]), &dev)
            .into_primitive()
            .tensor();

        for rows in [1usize, 13, 17, 19, 31] {
            let n_groups = cols / 64;
            let sb_h: Vec<u32> = (0..rows * n_groups)
                .map(|i| {
                    let s_bits = edge_f16_bits[i % edge_f16_bits.len()];
                    let b_bits = edge_f16_bits[(i * 5 + 1) % edge_f16_bits.len()];
                    (s_bits as u32) | ((b_bits as u32) << 16)
                })
                .collect();
            let sb_i32: Vec<i32> = sb_h.iter().map(|&v| v as i32).collect();
            let sb_ct = Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(sb_i32, [rows * n_groups]),
                &dev,
            )
            .into_primitive();

            // W4A16 check
            let w4_words = cols / 8;
            let p4_h: Vec<u32> = (0..rows * w4_words)
                .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0x5A5A_A5A5)
                .collect();
            let p4_i32: Vec<i32> = p4_h.iter().map(|&v| v as i32).collect();
            let p4_ct = Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(p4_i32, [rows * w4_words]),
                &dev,
            )
            .into_primitive();
            let o4_ct = Tensor::<RawMetal, 1>::zeros([rows], &dev)
                .into_primitive()
                .tensor();
            gpu::launch_w4_affine_g64_gemv(&x_ct, &p4_ct, &sb_ct, &o4_ct, rows, cols);
            let got4_bytes = o4_ct
                .client
                .read_one(o4_ct.handle.clone())
                .expect("read w4 edge");
            let got4 = f32::from_bytes(&got4_bytes);
            let exp4 = w4_affine_g64_gemv_cpu(&x_h, &p4_h, &sb_h, rows, cols);
            assert!(got4.iter().all(|v| v.is_finite()), "W4 non-finite output");
            let scale4 = exp4.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
            let rel4 = got4
                .iter()
                .zip(exp4.iter())
                .map(|(a, b)| (a - b).abs() / scale4)
                .fold(0.0_f32, f32::max);
            assert!(
                rel4 < 1e-4,
                "W4 edge-case parity failed for rows={rows}: rel={rel4}"
            );

            // W8A16 check
            let w8_words = cols / 4;
            let p8_h: Vec<u32> = (0..rows * w8_words)
                .map(|i| ((i as u32).wrapping_mul(2246822519)) ^ 0x3C3C_C3C3)
                .collect();
            let p8_i32: Vec<i32> = p8_h.iter().map(|&v| v as i32).collect();
            let p8_ct = Tensor::<RawMetal, 1, Int>::from_data(
                TensorData::new(p8_i32, [rows * w8_words]),
                &dev,
            )
            .into_primitive();
            let o8_ct = Tensor::<RawMetal, 1>::zeros([rows], &dev)
                .into_primitive()
                .tensor();
            gpu::launch_w8_affine_g64_gemv(&x_ct, &p8_ct, &sb_ct, &o8_ct, rows, cols);
            let got8_bytes = o8_ct
                .client
                .read_one(o8_ct.handle.clone())
                .expect("read w8 edge");
            let got8 = f32::from_bytes(&got8_bytes);
            let exp8 = w8_affine_g64_gemv_cpu(&x_h, &p8_h, &sb_h, rows, cols);
            assert!(got8.iter().all(|v| v.is_finite()), "W8 non-finite output");
            let scale8 = exp8.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
            let rel8 = got8
                .iter()
                .zip(exp8.iter())
                .map(|(a, b)| (a - b).abs() / scale8)
                .fold(0.0_f32, f32::max);
            assert!(
                rel8 < 1e-4,
                "W8 edge-case parity failed for rows={rows}: rel={rel8}"
            );
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_gemm_tile16_w4_w8_dense_parity() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;
        let rows = 37usize;
        let cols = 128usize;
        let batch_m = 16usize;

        let x_h: Vec<f32> = (0..batch_m * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.6)
            .collect();
        let res_h: Vec<f32> = (0..batch_m * rows)
            .map(|i| ((i as f32) * 0.023).cos() * 0.4)
            .collect();
        let sb_h: Vec<u32> = (0..rows * (cols / 64))
            .map(|i| {
                pack_f16_pair(
                    f16::from_f32(0.03 + ((i % 7) as f32) * 0.01),
                    f16::from_f32(-0.12 + ((i % 5) as f32) * 0.04),
                )
            })
            .collect();
        let sb_ct = Tensor::<RawMetal, 1, Int>::from_data(
            TensorData::new(
                sb_h.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                [sb_h.len()],
            ),
            &dev,
        )
        .into_primitive();
        let x_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(x_h.clone(), [x_h.len()]), &dev)
                .into_primitive()
                .tensor();
        let res_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(res_h.clone(), [res_h.len()]), &dev)
                .into_primitive()
                .tensor();

        // 1. W4 tile16 with epilogue_mode=3 (AddResidualAndStoreAccum)
        let p4_h: Vec<u32> = (0..rows * (cols / 8))
            .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0x5A5A_A5A5)
            .collect();
        let p4_ct = Tensor::<RawMetal, 1, Int>::from_data(
            TensorData::new(
                p4_h.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                [p4_h.len()],
            ),
            &dev,
        )
        .into_primitive();
        let out_ct = Tensor::<RawMetal, 1>::zeros([batch_m * rows], &dev)
            .into_primitive()
            .tensor();
        let acc_ct = Tensor::<RawMetal, 1>::zeros([batch_m * rows], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_w4_affine_g64_gemm_m(
            &x_ct, &p4_ct, &sb_ct, &res_ct, &out_ct, &acc_ct, 0, 0, rows, cols, cols, rows, rows,
            batch_m, 3,
        );
        let got_out =
            f32::from_bytes(&out_ct.client.read_one(out_ct.handle.clone()).unwrap()).to_vec();
        let got_acc =
            f32::from_bytes(&acc_ct.client.read_one(acc_ct.handle.clone()).unwrap()).to_vec();
        for t in 0..batch_m {
            let exp =
                w4_affine_g64_gemv_cpu(&x_h[t * cols..(t + 1) * cols], &p4_h, &sb_h, rows, cols);
            let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            for r in 0..rows {
                let err_acc = (got_acc[t * rows + r] - exp[r]).abs() / scale;
                let err_out =
                    (got_out[t * rows + r] - (res_h[t * rows + r] + exp[r])).abs() / scale;
                assert!(
                    err_acc < 1e-4 && err_out < 1e-4,
                    "W4 tile16 mismatch t={t} r={r}"
                );
            }
        }

        // 2. W8 tile16 with epilogue_mode=0 (Store)
        let p8_h: Vec<u32> = (0..rows * (cols / 4))
            .map(|i| ((i as u32).wrapping_mul(2246822519)) ^ 0x3C3C_C3C3)
            .collect();
        let p8_ct = Tensor::<RawMetal, 1, Int>::from_data(
            TensorData::new(
                p8_h.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                [p8_h.len()],
            ),
            &dev,
        )
        .into_primitive();
        let out8_ct = Tensor::<RawMetal, 1>::zeros([batch_m * rows], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_w8_affine_g64_gemm_m(
            &x_ct, &p8_ct, &sb_ct, &res_ct, &out8_ct, &acc_ct, 0, 0, rows, cols, cols, rows, rows,
            batch_m, 0,
        );
        let got8 =
            f32::from_bytes(&out8_ct.client.read_one(out8_ct.handle.clone()).unwrap()).to_vec();
        for t in 0..batch_m {
            let exp =
                w8_affine_g64_gemv_cpu(&x_h[t * cols..(t + 1) * cols], &p8_h, &sb_h, rows, cols);
            let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            for r in 0..rows {
                let err = (got8[t * rows + r] - exp[r]).abs() / scale;
                assert!(err < 1e-4, "W8 tile16 mismatch t={t} r={r} err={err}");
            }
        }

        // 3. Dense tile16 with bias + epilogue_mode=1 (AddResidual)
        let w_h: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).sin() * 0.25)
            .collect();
        let b_h: Vec<f32> = (0..rows).map(|r| -0.1 + (r as f32) * 0.01).collect();
        let w_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(w_h.clone(), [w_h.len()]), &dev)
                .into_primitive()
                .tensor();
        let b_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(b_h.clone(), [b_h.len()]), &dev)
                .into_primitive()
                .tensor();
        let outd_ct = Tensor::<RawMetal, 1>::zeros([batch_m * rows], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_dense_f32_gemm_m(
            &x_ct, &w_ct, &b_ct, &res_ct, &outd_ct, &acc_ct, 0, 0, rows, cols, cols, rows, rows,
            batch_m, true, 1,
        );
        let gotd =
            f32::from_bytes(&outd_ct.client.read_one(outd_ct.handle.clone()).unwrap()).to_vec();
        for t in 0..batch_m {
            for r in 0..rows {
                let mut exp = b_h[r] + res_h[t * rows + r];
                for c in 0..cols {
                    exp += x_h[t * cols + c] * w_h[r * cols + c];
                }
                let err = (gotd[t * rows + r] - exp).abs() / exp.abs().max(1.0);
                assert!(err < 1e-4, "Dense tile16 mismatch t={t} r={r} err={err}");
            }
        }

        // 4. Boundary batch_m (5, 15, 16), all epilogue modes (0..=4), has_bias=false,
        //    and strided out/accum buffers with non-zero offsets (e.g. BlockAttnRes bank).
        let out_stride = rows * 3;
        let accum_stride = rows * 3;
        let out_offset = rows;
        let accum_offset = 2 * rows;
        for bm in [5usize, 15, 16] {
            let x_sub = &x_h[..bm * cols];
            let res_sub = &res_h[..bm * rows];
            let x_sub_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(x_sub.to_vec(), [x_sub.len()]),
                &dev,
            )
            .into_primitive()
            .tensor();
            let res_sub_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(res_sub.to_vec(), [res_sub.len()]),
                &dev,
            )
            .into_primitive()
            .tensor();
            let init_out: Vec<f32> = (0..bm * out_stride)
                .map(|i| ((i as f32) * 0.013).sin() * 0.25)
                .collect();
            let init_acc: Vec<f32> = (0..bm * accum_stride)
                .map(|i| ((i as f32) * 0.029).cos() * 0.35)
                .collect();

            for mode in 0u32..=4u32 {
                // W4 across all 5 epilogue modes with strided offsets
                let o4_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_out.clone(), [init_out.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                let a4_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_acc.clone(), [init_acc.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                gpu::launch_w4_affine_g64_gemm_m(
                    &x_sub_ct,
                    &p4_ct,
                    &sb_ct,
                    &res_sub_ct,
                    &o4_ct,
                    &a4_ct,
                    out_offset,
                    accum_offset,
                    rows,
                    cols,
                    cols,
                    out_stride,
                    accum_stride,
                    bm,
                    mode,
                );
                let got_o =
                    f32::from_bytes(&o4_ct.client.read_one(o4_ct.handle.clone()).unwrap()).to_vec();
                let got_a =
                    f32::from_bytes(&a4_ct.client.read_one(a4_ct.handle.clone()).unwrap()).to_vec();
                for t in 0..bm {
                    let exp = w4_affine_g64_gemv_cpu(
                        &x_sub[t * cols..(t + 1) * cols],
                        &p4_h,
                        &sb_h,
                        rows,
                        cols,
                    );
                    let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                    for r in 0..rows {
                        let oi = out_offset + t * out_stride + r;
                        let ai = accum_offset + t * accum_stride + r;
                        let exp_o = match mode {
                            0 => exp[r],
                            2 => init_out[oi] + exp[r],
                            _ => res_sub[t * rows + r] + exp[r],
                        };
                        let err_o = (got_o[oi] - exp_o).abs() / scale;
                        assert!(
                            err_o < 1e-4,
                            "W4 tile16 bm={bm} mode={mode} out mismatch t={t} r={r} err={err_o}"
                        );
                        if mode == 3 || mode == 4 {
                            let exp_a = if mode == 3 {
                                exp[r]
                            } else {
                                init_acc[ai] + exp[r]
                            };
                            let err_a = (got_a[ai] - exp_a).abs() / scale;
                            assert!(
                                err_a < 1e-4,
                                "W4 tile16 bm={bm} mode={mode} acc mismatch t={t} r={r} err={err_a}"
                            );
                        }
                    }
                    // Adjacent untouched slot in out buffer must remain intact
                    let untouched = t * out_stride;
                    assert_eq!(got_o[untouched], init_out[untouched]);
                }

                // W8 across all 5 epilogue modes with strided offsets
                let o8_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_out.clone(), [init_out.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                let a8_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_acc.clone(), [init_acc.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                gpu::launch_w8_affine_g64_gemm_m(
                    &x_sub_ct,
                    &p8_ct,
                    &sb_ct,
                    &res_sub_ct,
                    &o8_ct,
                    &a8_ct,
                    out_offset,
                    accum_offset,
                    rows,
                    cols,
                    cols,
                    out_stride,
                    accum_stride,
                    bm,
                    mode,
                );
                let got_o8 =
                    f32::from_bytes(&o8_ct.client.read_one(o8_ct.handle.clone()).unwrap()).to_vec();
                let got_a8 =
                    f32::from_bytes(&a8_ct.client.read_one(a8_ct.handle.clone()).unwrap()).to_vec();
                for t in 0..bm {
                    let exp = w8_affine_g64_gemv_cpu(
                        &x_sub[t * cols..(t + 1) * cols],
                        &p8_h,
                        &sb_h,
                        rows,
                        cols,
                    );
                    let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                    for r in 0..rows {
                        let oi = out_offset + t * out_stride + r;
                        let ai = accum_offset + t * accum_stride + r;
                        let exp_o = match mode {
                            0 => exp[r],
                            2 => init_out[oi] + exp[r],
                            _ => res_sub[t * rows + r] + exp[r],
                        };
                        let err_o = (got_o8[oi] - exp_o).abs() / scale;
                        assert!(
                            err_o < 1e-4,
                            "W8 tile16 bm={bm} mode={mode} out mismatch t={t} r={r} err={err_o}"
                        );
                        if mode == 3 || mode == 4 {
                            let exp_a = if mode == 3 {
                                exp[r]
                            } else {
                                init_acc[ai] + exp[r]
                            };
                            let err_a = (got_a8[ai] - exp_a).abs() / scale;
                            assert!(
                                err_a < 1e-4,
                                "W8 tile16 bm={bm} mode={mode} acc mismatch t={t} r={r} err={err_a}"
                            );
                        }
                    }
                }

                // Dense across all 5 epilogue modes with has_bias=false and strided offsets
                let od_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_out.clone(), [init_out.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                let ad_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(init_acc.clone(), [init_acc.len()]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                gpu::launch_dense_f32_gemm_m(
                    &x_sub_ct,
                    &w_ct,
                    &b_ct,
                    &res_sub_ct,
                    &od_ct,
                    &ad_ct,
                    out_offset,
                    accum_offset,
                    rows,
                    cols,
                    cols,
                    out_stride,
                    accum_stride,
                    bm,
                    false,
                    mode,
                );
                let got_od =
                    f32::from_bytes(&od_ct.client.read_one(od_ct.handle.clone()).unwrap()).to_vec();
                let got_ad =
                    f32::from_bytes(&ad_ct.client.read_one(ad_ct.handle.clone()).unwrap()).to_vec();
                for t in 0..bm {
                    for r in 0..rows {
                        let mut exp = 0.0_f32;
                        for c in 0..cols {
                            exp += x_sub[t * cols + c] * w_h[r * cols + c];
                        }
                        let oi = out_offset + t * out_stride + r;
                        let ai = accum_offset + t * accum_stride + r;
                        let exp_o = match mode {
                            0 => exp,
                            2 => init_out[oi] + exp,
                            _ => res_sub[t * rows + r] + exp,
                        };
                        let err_o = (got_od[oi] - exp_o).abs() / exp_o.abs().max(1.0);
                        assert!(
                            err_o < 1e-4,
                            "Dense tile16 (no bias) bm={bm} mode={mode} out mismatch t={t} r={r} err={err_o}"
                        );
                        if mode == 3 || mode == 4 {
                            let exp_a = if mode == 3 { exp } else { init_acc[ai] + exp };
                            let err_a = (got_ad[ai] - exp_a).abs() / exp_a.abs().max(1.0);
                            assert!(
                                err_a < 1e-4,
                                "Dense tile16 (no bias) bm={bm} mode={mode} acc mismatch t={t} r={r} err={err_a}"
                            );
                        }
                    }
                }
            }
        }

        // 5. Panic guards for out-of-range batch_m (0, 1, 17)
        for bad_m in [0usize, 1, 17] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gpu::launch_w4_affine_g64_gemm_m(
                        &x_ct, &p4_ct, &sb_ct, &res_ct, &out_ct, &acc_ct, 0, 0, rows, cols, cols,
                        rows, rows, bad_m, 0,
                    );
                }))
                .is_err(),
                "W4 gemm_m must panic for batch_m={bad_m}"
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gpu::launch_w8_affine_g64_gemm_m(
                        &x_ct, &p8_ct, &sb_ct, &res_ct, &out8_ct, &acc_ct, 0, 0, rows, cols, cols,
                        rows, rows, bad_m, 0,
                    );
                }))
                .is_err(),
                "W8 gemm_m must panic for batch_m={bad_m}"
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gpu::launch_dense_f32_gemm_m(
                        &x_ct, &w_ct, &b_ct, &res_ct, &outd_ct, &acc_ct, 0, 0, rows, cols, cols,
                        rows, rows, bad_m, false, 0,
                    );
                }))
                .is_err(),
                "Dense gemm_m must panic for batch_m={bad_m}"
            );
        }
    }
}
