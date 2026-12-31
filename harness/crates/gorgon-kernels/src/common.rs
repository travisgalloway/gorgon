//! Shared `rms_norm` and `causal_conv1d_silu` forward kernels (CPU + CubeCL GPU).

/// Portable CPU reference implementation of RMSNorm over `[rows, d_size]`.
pub fn rms_norm_cpu(x: &[f32], weight: &[f32], rows: usize, d_size: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * d_size);
    assert_eq!(weight.len(), d_size);
    let mut out = vec![0.0_f32; rows * d_size];
    for r in 0..rows {
        let base = r * d_size;
        let mut sum_sq = 0.0_f64;
        for c in 0..d_size {
            let v = x[base + c] as f64;
            sum_sq += v * v;
        }
        let inv_rms = (1.0_f64 / (sum_sq / (d_size as f64) + eps as f64).sqrt()) as f32;
        for c in 0..d_size {
            out[base + c] = x[base + c] * inv_rms * weight[c];
        }
    }
    out
}

/// Portable CPU reference implementation of causal depthwise 1D conv + bias + SiLU on `(B, L, C)`.
pub fn causal_conv1d_silu_cpu(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
    k_size: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), batch * seq_len * channels);
    assert_eq!(weight.len(), channels * k_size);
    assert_eq!(bias.len(), channels);
    let mut out = vec![0.0_f32; batch * seq_len * channels];
    for b in 0..batch {
        for t in 0..seq_len {
            for c in 0..channels {
                let mut acc = bias[c];
                for tap in 0..k_size {
                    let lag = (k_size - 1) - tap;
                    if t >= lag {
                        let x_idx = (b * seq_len + (t - lag)) * channels + c;
                        acc += x[x_idx] * weight[c * k_size + tap];
                    }
                }
                let sig = 1.0_f32 / (1.0_f32 + (-acc).exp());
                out[(b * seq_len + t) * channels + c] = acc * sig;
            }
        }
    }
    out
}

#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use cubecl::prelude::*;

    /// Coalesced `f32`-accumulated RMSNorm forward: 1 cube (256 threads) per row.
    #[cube(launch)]
    pub fn rms_norm_fwd_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        output: &mut Tensor<f32>,
        #[comptime] d_size: u32,
        eps: f32,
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
            let v = x[base + c];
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
            output[base + c2] = x[base + c2] * inv_rms * weight[c2];
            c2 += 256usize;
        }
    }

    /// Fused causal depthwise 1D conv + bias + SiLU forward kernel on `(B, L, C)`.
    #[cube(launch)]
    pub fn causal_conv1d_silu_fwd_kernel(
        x: &Tensor<f32>,
        weight: &Tensor<f32>,
        bias: &Tensor<f32>,
        output: &mut Tensor<f32>,
        #[comptime] seq_len: u32,
        #[comptime] channels: u32,
        #[comptime] k_size: u32,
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

        let mut acc = bias[c];
        let base_w = c * k_u;
        let base_b = b * l_u * c_u + c;

        #[unroll]
        for tap in 0..k_u {
            let lag = (k_u - 1) - tap;
            if t >= lag {
                let x_idx = base_b + (t - lag) * c_u;
                acc += x[x_idx] * weight[base_w + tap];
            }
        }

        let sig = 1.0_f32 / (1.0_f32 + f32::exp(-acc));
        output[idx] = acc * sig;
    }

    /// Elementwise vector addition: `out[i] = a[i] + b[i]`.
    #[cube(launch)]
    pub fn vec_add_kernel(
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] len: u32,
    ) {
        let i = ABSOLUTE_POS;
        if i < (len as usize) {
            out[i] = a[i] + b[i];
        }
    }

    /// In-place elementwise vector addition: `out[i] += b[i]` (single mutable binding, zero aliasing).
    #[cube(launch)]
    pub fn vec_add_inplace_kernel(out: &mut Tensor<f32>, b: &Tensor<f32>, #[comptime] len: u32) {
        let i = ABSOLUTE_POS;
        if i < (len as usize) {
            out[i] = out[i] + b[i];
        }
    }

    /// Contiguous slice copy: `dst[i] = src[src_offset + i]` for `i in 0..len`.
    #[cube(launch)]
    pub fn vec_slice_copy_kernel(
        src: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        src_offset: u32,
        #[comptime] len: u32,
    ) {
        let i = ABSOLUTE_POS;
        if i < (len as usize) {
            dst[i] = src[(src_offset as usize) + i];
        }
    }

    /// Contiguous slice copy into a destination offset: `dst[dst_offset + i] = src[i]` for `i in 0..len`.
    #[cube(launch)]
    pub fn vec_copy_to_offset_kernel(
        src: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        dst_offset: u32,
        #[comptime] len: u32,
    ) {
        let i = ABSOLUTE_POS;
        if i < (len as usize) {
            dst[(dst_offset as usize) + i] = src[i];
        }
    }

    /// Single-workgroup GPU Block AttnRes read (`m <= 32` bank entries, `eps = 1e-5`):
    /// - `bank`: `[max_slots * d_model]` (`f32`, first `n_sources` slots active)
    /// - `key_norm_w`: `[d_model]` (`f32`)
    /// - `query`: `[d_model]` (`f32`)
    /// - `out`: `[d_model]` (`f32`)
    ///
    /// Launch with `CubeCount::Static(1, 1, 1)` and `CubeDim::new_1d(256)` — zero host syncs.
    #[cube(launch)]
    pub fn block_attn_res_read_kernel(
        bank: &Tensor<f32>,
        key_norm_w: &Tensor<f32>,
        query: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_sources: u32,
        #[comptime] d_model: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let d_u = d_model as usize;
        let m_u = n_sources as usize;

        let mut smem_sq = SharedMemory::<f32>::new(256usize);
        let mut smem_dot = SharedMemory::<f32>::new(256usize);
        let mut logits = SharedMemory::<f32>::new(32usize);

        let mut s = 0usize;
        while s < m_u {
            let base = s * d_u;
            let mut sq = 0.0_f32;
            let mut dot = 0.0_f32;
            let mut c = tid;
            while c < d_u {
                let v = bank[base + c];
                sq += v * v;
                dot += v * key_norm_w[c] * query[c];
                c += 256usize;
            }
            smem_sq[tid] = sq;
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

            if tid == 0usize {
                let inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / (d_model as f32) + 1.0e-5_f32);
                logits[s] = smem_dot[0] * inv_rms;
            }
            sync_cube();
            s += 1usize;
        }

        // Thread 0 computes softmax over logits[0..m_u]
        if tid == 0usize {
            let mut max_l = logits[0];
            let mut i = 1usize;
            while i < m_u {
                if logits[i] > max_l {
                    max_l = logits[i];
                }
                i += 1usize;
            }
            let mut sum_e = 0.0_f32;
            let mut j = 0usize;
            while j < m_u {
                let e = f32::exp(logits[j] - max_l);
                logits[j] = e;
                sum_e += e;
                j += 1usize;
            }
            let mut k = 0usize;
            while k < m_u {
                logits[k] /= sum_e;
                k += 1usize;
            }
        }
        sync_cube();

        // Weighted sum across all `m_u` bank entries
        let mut c2 = tid;
        while c2 < d_u {
            let mut acc = 0.0_f32;
            let mut s2 = 0usize;
            while s2 < m_u {
                acc += logits[s2] * bank[s2 * d_u + c2];
                s2 += 1usize;
            }
            out[c2] = acc;
            c2 += 256usize;
        }
    }

    /// Single-workgroup GPU Engram scalar gate (`eps = 1e-5`):
    /// computes `alpha = sigmoid(dot(RMSNorm(h, norm_h_w), RMSNorm(k, norm_k_w)) * inv_sqrt_d)`
    /// and writes `u_out[c] = alpha * v[c]`.
    ///
    /// Launch with `CubeCount::Static(1, 1, 1)` and `CubeDim::new_1d(256)` — zero host syncs.
    #[cube(launch)]
    pub fn engram_gate_kernel(
        h: &Tensor<f32>,
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        norm_h_w: &Tensor<f32>,
        norm_k_w: &Tensor<f32>,
        u_out: &mut Tensor<f32>,
        inv_sqrt_d: f32,
        #[comptime] d_model: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let d_u = d_model as usize;

        let mut smem_sq_h = SharedMemory::<f32>::new(256usize);
        let mut smem_sq_k = SharedMemory::<f32>::new(256usize);
        let mut smem_dot = SharedMemory::<f32>::new(256usize);

        let mut sq_h = 0.0_f32;
        let mut sq_k = 0.0_f32;
        let mut dot = 0.0_f32;
        let mut c = tid;
        while c < d_u {
            let hv = h[c];
            let kv = k[c];
            sq_h += hv * hv;
            sq_k += kv * kv;
            dot += (hv * norm_h_w[c]) * (kv * norm_k_w[c]);
            c += 256usize;
        }
        smem_sq_h[tid] = sq_h;
        smem_sq_k[tid] = sq_k;
        smem_dot[tid] = dot;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem_sq_h[tid] += smem_sq_h[tid + stride];
                smem_sq_k[tid] += smem_sq_k[tid + stride];
                smem_dot[tid] += smem_dot[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }

        let inv_rms_h = 1.0_f32 / f32::sqrt(smem_sq_h[0] / (d_model as f32) + 1.0e-5_f32);
        let inv_rms_k = 1.0_f32 / f32::sqrt(smem_sq_k[0] / (d_model as f32) + 1.0e-5_f32);
        let scaled_dot = smem_dot[0] * inv_rms_h * inv_rms_k * inv_sqrt_d;
        let alpha = 1.0_f32 / (1.0_f32 + f32::exp(-scaled_dot));

        let mut c2 = tid;
        while c2 < d_u {
            u_out[c2] = alpha * v[c2];
            c2 += 256usize;
        }
    }

    /// Launch `engram_gate_kernel` on a CubeCL runtime (zero host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_engram_gate<R: CubeRuntime>(
        h: &CubeTensor<R>,
        k: &CubeTensor<R>,
        v: &CubeTensor<R>,
        norm_h_w: &CubeTensor<R>,
        norm_k_w: &CubeTensor<R>,
        u_out: &CubeTensor<R>,
        inv_sqrt_d: f32,
        d_model: usize,
    ) {
        engram_gate_kernel::launch::<R>(
            &h.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            h.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            norm_h_w.clone().into_tensor_arg(),
            norm_k_w.clone().into_tensor_arg(),
            u_out.clone().into_tensor_arg(),
            inv_sqrt_d,
            d_model as u32,
        );
    }

    /// Launch `vec_copy_to_offset_kernel` on a CubeCL runtime.
    pub fn launch_vec_copy_to_offset<R: CubeRuntime>(
        src: &CubeTensor<R>,
        dst: &CubeTensor<R>,
        dst_offset: usize,
        len: usize,
    ) {
        let cubes = len.div_ceil(256) as u32;
        vec_copy_to_offset_kernel::launch::<R>(
            &src.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src.clone().into_tensor_arg(),
            dst.clone().into_tensor_arg(),
            dst_offset as u32,
            len as u32,
        );
    }

    /// Launch `block_attn_res_read_kernel` on a CubeCL runtime (zero host syncs).
    pub fn launch_block_attn_res_read<R: CubeRuntime>(
        bank: &CubeTensor<R>,
        key_norm_w: &CubeTensor<R>,
        query: &CubeTensor<R>,
        out: &CubeTensor<R>,
        n_sources: usize,
        d_model: usize,
    ) {
        assert!(
            (1..=32).contains(&n_sources),
            "block_attn_res_read_kernel requires 1 <= n_sources <= 32, got {n_sources}"
        );
        block_attn_res_read_kernel::launch::<R>(
            &bank.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            bank.clone().into_tensor_arg(),
            key_norm_w.clone().into_tensor_arg(),
            query.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n_sources as u32,
            d_model as u32,
        );
    }

    /// Launch `vec_add_kernel` on a CubeCL runtime.
    pub fn launch_vec_add<R: CubeRuntime>(
        a: &CubeTensor<R>,
        b: &CubeTensor<R>,
        out: &CubeTensor<R>,
        len: usize,
    ) {
        let cubes = len.div_ceil(256) as u32;
        vec_add_kernel::launch::<R>(
            &a.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            a.clone().into_tensor_arg(),
            b.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            len as u32,
        );
    }

    /// Launch `vec_add_inplace_kernel` on a CubeCL runtime (`out += b`, zero aliasing).
    pub fn launch_vec_add_inplace<R: CubeRuntime>(
        out: &CubeTensor<R>,
        b: &CubeTensor<R>,
        len: usize,
    ) {
        let cubes = len.div_ceil(256) as u32;
        vec_add_inplace_kernel::launch::<R>(
            &out.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            out.clone().into_tensor_arg(),
            b.clone().into_tensor_arg(),
            len as u32,
        );
    }

    /// Launch `vec_slice_copy_kernel` on a CubeCL runtime.
    pub fn launch_vec_slice_copy<R: CubeRuntime>(
        src: &CubeTensor<R>,
        dst: &CubeTensor<R>,
        src_offset: usize,
        len: usize,
    ) {
        let cubes = len.div_ceil(256) as u32;
        vec_slice_copy_kernel::launch::<R>(
            &src.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src.clone().into_tensor_arg(),
            dst.clone().into_tensor_arg(),
            src_offset as u32,
            len as u32,
        );
    }

    /// Launch `rms_norm_fwd_kernel` on a CubeCL runtime.
    pub fn launch_rms_norm<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        out: &CubeTensor<R>,
        rows: usize,
        d_size: usize,
        eps: f32,
    ) {
        let grid_x = rows.min(65535) as u32;
        let grid_y = rows.div_ceil(65535) as u32;
        rms_norm_fwd_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            d_size as u32,
            eps,
        );
    }

    /// Launch `causal_conv1d_silu_fwd_kernel` on a CubeCL runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_causal_conv1d_silu<R: CubeRuntime>(
        x: &CubeTensor<R>,
        weight: &CubeTensor<R>,
        bias: &CubeTensor<R>,
        out: &CubeTensor<R>,
        batch: usize,
        seq_len: usize,
        channels: usize,
        k_size: usize,
    ) {
        let total = batch * seq_len * channels;
        let cubes = total.div_ceil(256) as u32;
        causal_conv1d_silu_fwd_kernel::launch::<R>(
            &x.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            seq_len as u32,
            channels as u32,
            k_size as u32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_cpu_sanity() {
        let x = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5];
        let w = vec![1.0, 0.5, 1.5, 2.0];
        let y = rms_norm_cpu(&x, &w, 2, 4, 1e-6);
        assert_eq!(y.len(), 8);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn causal_conv1d_silu_cpu_sanity() {
        let x = vec![0.1_f32; 2 * 5 * 4];
        let w = vec![0.25_f32; 4 * 4];
        let b = vec![0.05_f32; 4];
        let y = causal_conv1d_silu_cpu(&x, &w, &b, 2, 5, 4, 4);
        assert_eq!(y.len(), 40);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_common_kernels_parity() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        // 1. RMSNorm parity
        let (rows, d) = (16, 1536);
        let x_h: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.013).sin()).collect();
        let w_h: Vec<f32> = (0..d).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
        let x_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(x_h.clone(), [rows * d]), &dev)
            .into_primitive()
            .tensor();
        let w_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(w_h.clone(), [d]), &dev)
            .into_primitive()
            .tensor();
        let o_ct = Tensor::<RawMetal, 1>::zeros([rows * d], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_rms_norm(&x_ct, &w_ct, &o_ct, rows, d, 1e-6);
        let got_bytes = o_ct.client.read_one(o_ct.handle.clone()).expect("read rms");
        let got = f32::from_bytes(&got_bytes);
        let exp = rms_norm_cpu(&x_h, &w_h, rows, d, 1e-6);
        let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(max_rel < 1e-4, "rms_norm Metal parity failed: {max_rel}");

        // 2. Causal conv1d + SiLU parity
        let (b, l, c, k) = (2, 8, 64, 4);
        let cx_h: Vec<f32> = (0..b * l * c).map(|i| ((i as f32) * 0.021).cos()).collect();
        let cw_h: Vec<f32> = (0..c * k)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();
        let cb_h: Vec<f32> = (0..c).map(|i| -0.1 + (i as f32) * 0.003).collect();
        let cx_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(cx_h.clone(), [b * l * c]), &dev)
                .into_primitive()
                .tensor();
        let cw_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(cw_h.clone(), [c * k]), &dev)
            .into_primitive()
            .tensor();
        let cb_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(cb_h.clone(), [c]), &dev)
            .into_primitive()
            .tensor();
        let co_ct = Tensor::<RawMetal, 1>::zeros([b * l * c], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_causal_conv1d_silu(&cx_ct, &cw_ct, &cb_ct, &co_ct, b, l, c, k);
        let cgot_bytes = co_ct
            .client
            .read_one(co_ct.handle.clone())
            .expect("read conv");
        let cgot = f32::from_bytes(&cgot_bytes);
        let cexp = causal_conv1d_silu_cpu(&cx_h, &cw_h, &cb_h, b, l, c, k);
        let cscale = cexp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let cmax_rel = cgot
            .iter()
            .zip(cexp.iter())
            .map(|(a, b)| (a - b).abs() / cscale)
            .fold(0.0_f32, f32::max);
        assert!(
            cmax_rel < 1e-4,
            "causal_conv1d_silu Metal parity failed: {cmax_rel}"
        );

        // 3. Engram gate parity
        let dm = 1536usize;
        let h_h: Vec<f32> = (0..dm).map(|i| ((i as f32) * 0.019).sin() * 0.9).collect();
        let k_h: Vec<f32> = (0..dm).map(|i| ((i as f32) * 0.027).cos() * 0.8).collect();
        let v_h: Vec<f32> = (0..dm).map(|i| ((i as f32) * 0.031).sin() * 1.1).collect();
        let nhw_h: Vec<f32> = (0..dm).map(|i| 0.85 + ((i % 11) as f32) * 0.03).collect();
        let nkw_h: Vec<f32> = (0..dm).map(|i| 0.9 + ((i % 7) as f32) * 0.04).collect();
        let inv_sqrt_d = (1.0_f64 / (dm as f64).sqrt()) as f32;

        let h_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(h_h.clone(), [dm]), &dev)
            .into_primitive()
            .tensor();
        let k_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(k_h.clone(), [dm]), &dev)
            .into_primitive()
            .tensor();
        let v_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(v_h.clone(), [dm]), &dev)
            .into_primitive()
            .tensor();
        let nhw_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(nhw_h.clone(), [dm]), &dev)
            .into_primitive()
            .tensor();
        let nkw_ct = Tensor::<RawMetal, 1>::from_data(TensorData::new(nkw_h.clone(), [dm]), &dev)
            .into_primitive()
            .tensor();
        let u_ct = Tensor::<RawMetal, 1>::zeros([dm], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_engram_gate(&h_ct, &k_ct, &v_ct, &nhw_ct, &nkw_ct, &u_ct, inv_sqrt_d, dm);
        let ugot_bytes = u_ct
            .client
            .read_one(u_ct.handle.clone())
            .expect("read engram");
        let ugot = f32::from_bytes(&ugot_bytes);

        let nh = rms_norm_cpu(&h_h, &nhw_h, 1, dm, 1e-5);
        let nk = rms_norm_cpu(&k_h, &nkw_h, 1, dm, 1e-5);
        let dot: f32 = nh.iter().zip(nk.iter()).map(|(a, b)| a * b).sum();
        let alpha = 1.0_f32 / (1.0_f32 + (-(dot * inv_sqrt_d)).exp());
        let uexp: Vec<f32> = v_h.iter().map(|&vv| alpha * vv).collect();
        let uscale = uexp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let umax_rel = ugot
            .iter()
            .zip(uexp.iter())
            .map(|(a, b)| (a - b).abs() / uscale)
            .fold(0.0_f32, f32::max);
        assert!(
            umax_rel < 1e-4,
            "engram_gate Metal parity failed: {umax_rel}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    #[should_panic(expected = "block_attn_res_read_kernel requires 1 <= n_sources <= 32")]
    fn metal_block_attn_res_read_rejects_zero_sources() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::Tensor;
        use burn_cubecl::CubeBackend;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;
        let bank = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        let knw = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        let q = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        let out = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_block_attn_res_read(&bank, &knw, &q, &out, 0, 64);
    }

    #[cfg(feature = "metal")]
    #[test]
    #[should_panic(expected = "block_attn_res_read_kernel requires 1 <= n_sources <= 32")]
    fn metal_block_attn_res_read_rejects_overflow_sources() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::Tensor;
        use burn_cubecl::CubeBackend;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;
        let bank = Tensor::<RawMetal, 1>::zeros([33 * 64], &dev)
            .into_primitive()
            .tensor();
        let knw = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        let q = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        let out = Tensor::<RawMetal, 1>::zeros([64], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_block_attn_res_read(&bank, &knw, &q, &out, 33, 64);
    }
}
