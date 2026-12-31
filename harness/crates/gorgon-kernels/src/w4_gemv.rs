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

    /// Pure-bitwise IEEE-754 binary16 (lower 16 bits of `bits`) -> `f32` via `f32::reinterpret`.
    /// 1-cycle bitcast for normal numbers, exact for signed zero, subnormals, and Inf/NaN across Metal & CUDA.
    #[cube]
    pub fn unpack_f16_lo(bits: u32) -> f32 {
        let sign = (bits >> 15u32) & 1u32;
        let exp = (bits >> 10u32) & 0x1Fu32;
        let mant = bits & 0x3FFu32;

        if exp == 0u32 {
            let mut val = f32::cast_from(mant) * 5.9604645e-8_f32;
            if sign != 0u32 {
                val = -val;
            }
            val
        } else if exp == 31u32 {
            f32::reinterpret((sign << 31u32) | (0xFFu32 << 23u32) | (mant << 13u32))
        } else {
            f32::reinterpret((sign << 31u32) | ((exp + 112u32) << 23u32) | (mant << 13u32))
        }
    }

    /// 4-row-reusing `plane_sum` W4A16 (`group_size=64`) GEMV kernel.
    ///
    /// - `x`: `[cols]` (`f32`)
    /// - `packed`: `[rows * (cols / 8)]` (`u32`, 8 4-bit codes per word)
    /// - `sb_packed`: `[rows * (cols / 64)]` (`u32`, `lo16 = scale_f16`, `hi16 = bias_f16`)
    /// - `out`: `[rows]` (`f32`)
    ///
    /// Launch with `CubeDim::new_2d(32, 4)` (16 rows per workgroup, 4 rows per 32-thread plane).
    #[cube(launch)]
    pub fn w4_affine_g64_gemv_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        out: &mut Tensor<f32>,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32 (1 simdgroup / warp)
        let local_q = UNIT_POS_Y as usize; // 0..4
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = rows as usize;
        let n_words = (cols / 8u32) as usize;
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
            let p0 = r0 * n_words;
            let p1 = r1 * n_words;
            let p2 = r2 * n_words;
            let p3 = r3 * n_words;
            let g0 = r0 * n_groups;
            let g1 = r1 * n_groups;
            let g2 = r2 * n_groups;
            let g3 = r3 * n_groups;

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

                let w0 = packed[p0 + w_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = x0 * f32::cast_from(w0 & 0xFu32)
                    + x1 * f32::cast_from((w0 >> 4u32) & 0xFu32)
                    + x2 * f32::cast_from((w0 >> 8u32) & 0xFu32)
                    + x3 * f32::cast_from((w0 >> 12u32) & 0xFu32)
                    + x4 * f32::cast_from((w0 >> 16u32) & 0xFu32)
                    + x5 * f32::cast_from((w0 >> 20u32) & 0xFu32)
                    + x6 * f32::cast_from((w0 >> 24u32) & 0xFu32)
                    + x7 * f32::cast_from((w0 >> 28u32) & 0xFu32);
                acc0 += s0 * dq0 + b0 * sum_x;

                if has1 {
                    let w1 = packed[p1 + w_idx];
                    let sb1 = sb_packed[g1 + g];
                    let s1 = unpack_f16_lo(sb1 & 0xFFFFu32);
                    let b1 = unpack_f16_lo((sb1 >> 16u32) & 0xFFFFu32);
                    let dq1 = x0 * f32::cast_from(w1 & 0xFu32)
                        + x1 * f32::cast_from((w1 >> 4u32) & 0xFu32)
                        + x2 * f32::cast_from((w1 >> 8u32) & 0xFu32)
                        + x3 * f32::cast_from((w1 >> 12u32) & 0xFu32)
                        + x4 * f32::cast_from((w1 >> 16u32) & 0xFu32)
                        + x5 * f32::cast_from((w1 >> 20u32) & 0xFu32)
                        + x6 * f32::cast_from((w1 >> 24u32) & 0xFu32)
                        + x7 * f32::cast_from((w1 >> 28u32) & 0xFu32);
                    acc1 += s1 * dq1 + b1 * sum_x;
                }

                if has2 {
                    let w2 = packed[p2 + w_idx];
                    let sb2 = sb_packed[g2 + g];
                    let s2 = unpack_f16_lo(sb2 & 0xFFFFu32);
                    let b2 = unpack_f16_lo((sb2 >> 16u32) & 0xFFFFu32);
                    let dq2 = x0 * f32::cast_from(w2 & 0xFu32)
                        + x1 * f32::cast_from((w2 >> 4u32) & 0xFu32)
                        + x2 * f32::cast_from((w2 >> 8u32) & 0xFu32)
                        + x3 * f32::cast_from((w2 >> 12u32) & 0xFu32)
                        + x4 * f32::cast_from((w2 >> 16u32) & 0xFu32)
                        + x5 * f32::cast_from((w2 >> 20u32) & 0xFu32)
                        + x6 * f32::cast_from((w2 >> 24u32) & 0xFu32)
                        + x7 * f32::cast_from((w2 >> 28u32) & 0xFu32);
                    acc2 += s2 * dq2 + b2 * sum_x;
                }

                if has3 {
                    let w3 = packed[p3 + w_idx];
                    let sb3 = sb_packed[g3 + g];
                    let s3 = unpack_f16_lo(sb3 & 0xFFFFu32);
                    let b3 = unpack_f16_lo((sb3 >> 16u32) & 0xFFFFu32);
                    let dq3 = x0 * f32::cast_from(w3 & 0xFu32)
                        + x1 * f32::cast_from((w3 >> 4u32) & 0xFu32)
                        + x2 * f32::cast_from((w3 >> 8u32) & 0xFu32)
                        + x3 * f32::cast_from((w3 >> 12u32) & 0xFu32)
                        + x4 * f32::cast_from((w3 >> 16u32) & 0xFu32)
                        + x5 * f32::cast_from((w3 >> 20u32) & 0xFu32)
                        + x6 * f32::cast_from((w3 >> 24u32) & 0xFu32)
                        + x7 * f32::cast_from((w3 >> 28u32) & 0xFu32);
                    acc3 += s3 * dq3 + b3 * sum_x;
                }

                w_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            if has0 {
                out[r0] = t0;
            }
            if has1 {
                out[r1] = t1;
            }
            if has2 {
                out[r2] = t2;
            }
            if has3 {
                out[r3] = t3;
            }
        }
    }

    /// Launch `w4_affine_g64_gemv_kernel` on a CubeCL runtime.
    pub fn launch_w4_affine_g64_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
    ) {
        let cubes = rows.div_ceil(16) as u32;
        w4_affine_g64_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            packed.clone().into_tensor_arg(),
            sb_packed.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
        );
    }

    /// 4-row-reusing `plane_sum` W8A16 (`group_size=64`, 4 8-bit codes per `u32`) GEMV kernel.
    #[cube(launch)]
    pub fn w8_affine_g64_gemv_kernel(
        x: &Tensor<f32>,
        packed: &Tensor<u32>,
        sb_packed: &Tensor<u32>,
        out: &mut Tensor<f32>,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let local_q = UNIT_POS_Y as usize;
        let r0 = ((CUBE_POS_X as usize) * 4usize + local_q) * 4usize;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let rows_u = rows as usize;
        let n_words = (cols / 4u32) as usize;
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
            let p0 = r0 * n_words;
            let p1 = r1 * n_words;
            let p2 = r2 * n_words;
            let p3 = r3 * n_words;
            let g0 = r0 * n_groups;
            let g1 = r1 * n_groups;
            let g2 = r2 * n_groups;
            let g3 = r3 * n_groups;

            let mut w_idx = tid;
            while w_idx < n_words {
                let g = w_idx / 16usize;
                let c0 = w_idx * 4usize;
                let x0 = x[c0];
                let x1 = x[c0 + 1usize];
                let x2 = x[c0 + 2usize];
                let x3 = x[c0 + 3usize];
                let sum_x = x0 + x1 + x2 + x3;

                let w0 = packed[p0 + w_idx];
                let sb0 = sb_packed[g0 + g];
                let s0 = unpack_f16_lo(sb0 & 0xFFFFu32);
                let b0 = unpack_f16_lo((sb0 >> 16u32) & 0xFFFFu32);
                let dq0 = x0 * f32::cast_from(w0 & 0xFFu32)
                    + x1 * f32::cast_from((w0 >> 8u32) & 0xFFu32)
                    + x2 * f32::cast_from((w0 >> 16u32) & 0xFFu32)
                    + x3 * f32::cast_from((w0 >> 24u32) & 0xFFu32);
                acc0 += s0 * dq0 + b0 * sum_x;

                if has1 {
                    let w1 = packed[p1 + w_idx];
                    let sb1 = sb_packed[g1 + g];
                    let s1 = unpack_f16_lo(sb1 & 0xFFFFu32);
                    let b1 = unpack_f16_lo((sb1 >> 16u32) & 0xFFFFu32);
                    let dq1 = x0 * f32::cast_from(w1 & 0xFFu32)
                        + x1 * f32::cast_from((w1 >> 8u32) & 0xFFu32)
                        + x2 * f32::cast_from((w1 >> 16u32) & 0xFFu32)
                        + x3 * f32::cast_from((w1 >> 24u32) & 0xFFu32);
                    acc1 += s1 * dq1 + b1 * sum_x;
                }

                if has2 {
                    let w2 = packed[p2 + w_idx];
                    let sb2 = sb_packed[g2 + g];
                    let s2 = unpack_f16_lo(sb2 & 0xFFFFu32);
                    let b2 = unpack_f16_lo((sb2 >> 16u32) & 0xFFFFu32);
                    let dq2 = x0 * f32::cast_from(w2 & 0xFFu32)
                        + x1 * f32::cast_from((w2 >> 8u32) & 0xFFu32)
                        + x2 * f32::cast_from((w2 >> 16u32) & 0xFFu32)
                        + x3 * f32::cast_from((w2 >> 24u32) & 0xFFu32);
                    acc2 += s2 * dq2 + b2 * sum_x;
                }

                if has3 {
                    let w3 = packed[p3 + w_idx];
                    let sb3 = sb_packed[g3 + g];
                    let s3 = unpack_f16_lo(sb3 & 0xFFFFu32);
                    let b3 = unpack_f16_lo((sb3 >> 16u32) & 0xFFFFu32);
                    let dq3 = x0 * f32::cast_from(w3 & 0xFFu32)
                        + x1 * f32::cast_from((w3 >> 8u32) & 0xFFu32)
                        + x2 * f32::cast_from((w3 >> 16u32) & 0xFFu32)
                        + x3 * f32::cast_from((w3 >> 24u32) & 0xFFu32);
                    acc3 += s3 * dq3 + b3 * sum_x;
                }

                w_idx += 32usize;
            }
        }

        let t0 = plane_sum(acc0);
        let t1 = plane_sum(acc1);
        let t2 = plane_sum(acc2);
        let t3 = plane_sum(acc3);

        if tid == 0usize {
            if has0 {
                out[r0] = t0;
            }
            if has1 {
                out[r1] = t1;
            }
            if has2 {
                out[r2] = t2;
            }
            if has3 {
                out[r3] = t3;
            }
        }
    }

    /// 4-row-reusing `plane_sum` dense `f32` GEMV kernel with optional bias (`has_bias`).
    #[cube(launch)]
    pub fn dense_f32_gemv_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        bias: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] rows: u32,
        #[comptime] cols: u32,
        #[comptime] has_bias: bool,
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
            if has0 {
                out[r0] = if has_bias { t0 + bias[r0] } else { t0 };
            }
            if has1 {
                out[r1] = if has_bias { t1 + bias[r1] } else { t1 };
            }
            if has2 {
                out[r2] = if has_bias { t2 + bias[r2] } else { t2 };
            }
            if has3 {
                out[r3] = if has_bias { t3 + bias[r3] } else { t3 };
            }
        }
    }

    /// Launch `w8_affine_g64_gemv_kernel` on a CubeCL runtime.
    pub fn launch_w8_affine_g64_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        packed: &CubeTensor<R>,
        sb_packed: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
    ) {
        let cubes = rows.div_ceil(16) as u32;
        w8_affine_g64_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            packed.clone().into_tensor_arg(),
            sb_packed.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
        );
    }

    /// Launch `dense_f32_gemv_kernel` on a CubeCL runtime.
    pub fn launch_dense_f32_gemv<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        bias: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        cols: usize,
        has_bias: bool,
    ) {
        let cubes = rows.div_ceil(16) as u32;
        dense_f32_gemv_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            x.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
            has_bias,
        );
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
}
