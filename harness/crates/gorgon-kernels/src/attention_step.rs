//! Zero-host-sync GPU Gated Grouped-Query Attention (GQA) `M=1` decode kernels:
//! - [`gpu::gqa_qk_norm_rope_cache_kernel`]: fused optional QK-Norm (`eps=1e-5`), half-split RoPE,
//!   and in-place append into GPU-resident `k_cache` / `v_cache`.
//! - [`gpu::gqa_decode_attn_gated_kernel`]: 1 cube per query head tiled online-softmax decode
//!   attention over `0..total_len` with optional `sigmoid(g_pre)` output gate.

#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use cubecl::prelude::*;

    /// Fused optional QK-Norm (`eps = 1e-5`), half-split RoPE at `pos`, and KV cache append.
    ///
    /// Launch with `CubeCount::Static((n_heads + n_kv_heads) as u32, 1, 1)` and `CubeDim::new_1d(128)`:
    /// - Cubes `0..n_heads`: normalize + RoPE query head `h` from `qkv[h * head_dim ..]` -> `q_out[h * head_dim ..]`.
    /// - Cubes `n_heads..n_heads + n_kv_heads`: normalize + RoPE key head `kh` from `qkv[d_attn + kh * head_dim ..]`
    ///   -> `k_cache[pos * d_kv + kh * head_dim ..]`, and copy value head `kh` from
    ///   `qkv[d_attn + d_kv + kh * head_dim ..]` -> `v_cache[pos * d_kv + kh * head_dim ..]`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_qk_norm_rope_cache_kernel(
        qkv: &Tensor<f32>,
        q_norm_w: &Tensor<f32>,
        k_norm_w: &Tensor<f32>,
        q_out: &mut Tensor<f32>,
        k_cache: &mut Tensor<f32>,
        v_cache: &mut Tensor<f32>,
        pos: u32,
        qkv_offset: u32,
        rope_base_ln: f32,
        #[comptime] n_heads: u32,
        #[comptime] n_kv_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] has_qk_norm: u32,
    ) {
        let head_idx = CUBE_POS_X as usize;
        let tid = UNIT_POS_X as usize;
        let nh_u = n_heads as usize;
        let nkv_u = n_kv_heads as usize;
        let hd_u = head_dim as usize;
        let half_u = hd_u / 2usize;
        let d_attn = nh_u * hd_u;
        let d_kv = nkv_u * hd_u;
        let pos_u = pos as usize;
        let qkv_off = qkv_offset as usize;

        if head_idx >= nh_u + nkv_u {
            terminate!();
        }

        let mut smem_sq = SharedMemory::<f32>::new(128usize);

        if head_idx < nh_u {
            // Query head
            let q_base = head_idx * hd_u;
            let q_src_base = qkv_off + q_base;
            let mut inv_rms = 1.0_f32;
            if has_qk_norm != 0u32 {
                let mut sum_sq = 0.0_f32;
                let mut d = tid;
                while d < hd_u {
                    let v = qkv[q_src_base + d];
                    sum_sq += v * v;
                    d += 128usize;
                }
                smem_sq[tid] = sum_sq;
                sync_cube();
                let mut stride = 64usize;
                while stride > 0 {
                    if tid < stride {
                        smem_sq[tid] += smem_sq[tid + stride];
                    }
                    sync_cube();
                    stride /= 2usize;
                }
                inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / (head_dim as f32) + 1.0e-5_f32);
            }

            let half_f = half_u as f32;
            let pos_f = pos as f32;
            let mut i = tid;
            while i < half_u {
                let mut x1 = qkv[q_src_base + i];
                let mut x2 = qkv[q_src_base + half_u + i];
                if has_qk_norm != 0u32 {
                    x1 = x1 * inv_rms * q_norm_w[i];
                    x2 = x2 * inv_rms * q_norm_w[half_u + i];
                }
                let freq = f32::exp(-rope_base_ln * (i as f32) / half_f);
                let angle = pos_f * freq;
                let c = f32::cos(angle);
                let s = f32::sin(angle);
                q_out[q_base + i] = x1 * c - x2 * s;
                q_out[q_base + half_u + i] = x2 * c + x1 * s;
                i += 128usize;
            }
        } else {
            // Key + Value head
            let kh = head_idx - nh_u;
            let k_src_base = qkv_off + d_attn + kh * hd_u;
            let v_src_base = qkv_off + d_attn + d_kv + kh * hd_u;
            let kv_dst_base = pos_u * d_kv + kh * hd_u;

            let mut inv_rms = 1.0_f32;
            if has_qk_norm != 0u32 {
                let mut sum_sq = 0.0_f32;
                let mut d = tid;
                while d < hd_u {
                    let v = qkv[k_src_base + d];
                    sum_sq += v * v;
                    d += 128usize;
                }
                smem_sq[tid] = sum_sq;
                sync_cube();
                let mut stride = 64usize;
                while stride > 0 {
                    if tid < stride {
                        smem_sq[tid] += smem_sq[tid + stride];
                    }
                    sync_cube();
                    stride /= 2usize;
                }
                inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / (head_dim as f32) + 1.0e-5_f32);
            }

            let half_f = half_u as f32;
            let pos_f = pos as f32;
            let mut i = tid;
            while i < half_u {
                let mut x1 = qkv[k_src_base + i];
                let mut x2 = qkv[k_src_base + half_u + i];
                if has_qk_norm != 0u32 {
                    x1 = x1 * inv_rms * k_norm_w[i];
                    x2 = x2 * inv_rms * k_norm_w[half_u + i];
                }
                let freq = f32::exp(-rope_base_ln * (i as f32) / half_f);
                let angle = pos_f * freq;
                let c = f32::cos(angle);
                let s = f32::sin(angle);
                k_cache[kv_dst_base + i] = x1 * c - x2 * s;
                k_cache[kv_dst_base + half_u + i] = x2 * c + x1 * s;
                i += 128usize;
            }

            // Copy V into v_cache at `pos`
            let mut d_v = tid;
            while d_v < hd_u {
                v_cache[kv_dst_base + d_v] = qkv[v_src_base + d_v];
                d_v += 128usize;
            }
        }
    }

    /// Tiled online-softmax GQA `M=1` decode attention with optional `sigmoid(g_pre)` output gate.
    ///
    /// Launch with `CubeCount::Static(n_heads as u32, 1, 1)` and `CubeDim::new_1d(128)`.
    /// Processes `total_len` cached KV positions in tiles of 128 using O(1) shared memory.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attn_gated_kernel(
        q: &Tensor<f32>,
        k_cache: &Tensor<f32>,
        v_cache: &Tensor<f32>,
        g_pre: &Tensor<f32>,
        attn_out: &mut Tensor<f32>,
        total_len: u32,
        g_offset: u32,
        out_offset: u32,
        scale: f32,
        #[comptime] n_heads: u32,
        #[comptime] n_kv_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] has_output_gate: u32,
    ) {
        let h = CUBE_POS_X as usize;
        let tid = UNIT_POS_X as usize;
        let nh_u = n_heads as usize;
        if h >= nh_u {
            terminate!();
        }
        let nkv_u = n_kv_heads as usize;
        let hd_u = head_dim as usize;
        let n_rep = nh_u / nkv_u;
        let kvh = h / n_rep;
        let d_kv = nkv_u * hd_u;
        let q_base = h * hd_u;
        let total_u = total_len as usize;

        let mut smem_q = SharedMemory::<f32>::new(head_dim as usize);
        let mut smem_out = SharedMemory::<f32>::new(head_dim as usize);
        let mut smem_scores = SharedMemory::<f32>::new(128usize);
        let mut smem_reduce = SharedMemory::<f32>::new(128usize);

        // Load Q head into shared memory and zero output accumulator
        let mut d_init = tid;
        while d_init < hd_u {
            smem_q[d_init] = q[q_base + d_init];
            smem_out[d_init] = 0.0_f32;
            d_init += 128usize;
        }
        sync_cube();

        let mut running_max = 0.0_f32;
        running_max -= 3.4e38_f32;
        let mut running_sum = 0.0_f32;

        let mut t_base = 0usize;
        while t_base < total_u {
            let t = t_base + tid;
            let mut s = 0.0_f32;
            s -= 3.4e38_f32;
            if t < total_u {
                let k_off = t * d_kv + kvh * hd_u;
                let mut dot = 0.0_f32;
                let mut d = 0usize;
                while d < hd_u {
                    dot += smem_q[d] * k_cache[k_off + d];
                    d += 1usize;
                }
                s = dot * scale;
            }
            smem_scores[tid] = s;
            smem_reduce[tid] = s;
            sync_cube();

            // Parallel max over tile
            let mut stride = 64usize;
            while stride > 0 {
                if tid < stride {
                    let other = smem_reduce[tid + stride];
                    if other > smem_reduce[tid] {
                        smem_reduce[tid] = other;
                    }
                }
                sync_cube();
                stride /= 2usize;
            }
            let tile_max = smem_reduce[0];

            let mut new_max = tile_max;
            let mut alpha = 0.0_f32;
            if running_sum > 0.0_f32 {
                if running_max > tile_max {
                    new_max = running_max;
                }
                alpha = f32::exp(running_max - new_max);
            }

            let mut w = 0.0_f32;
            if t < total_u {
                w = f32::exp(smem_scores[tid] - new_max);
            }
            smem_scores[tid] = w;
            smem_reduce[tid] = w;
            sync_cube();

            // Parallel sum over tile
            let mut stride2 = 64usize;
            while stride2 > 0 {
                if tid < stride2 {
                    smem_reduce[tid] += smem_reduce[tid + stride2];
                }
                sync_cube();
                stride2 /= 2usize;
            }
            let tile_sum = smem_reduce[0];
            running_sum = running_sum * alpha + tile_sum;
            running_max = new_max;

            // Rescale accumulator and add weighted V for this tile
            let mut tile_len = total_u - t_base;
            if tile_len > 128usize {
                tile_len = 128usize;
            }
            let mut d_o = tid;
            while d_o < hd_u {
                let mut acc = smem_out[d_o] * alpha;
                let mut j = 0usize;
                while j < tile_len {
                    let v_off = (t_base + j) * d_kv + kvh * hd_u + d_o;
                    acc += smem_scores[j] * v_cache[v_off];
                    j += 1usize;
                }
                smem_out[d_o] = acc;
                d_o += 128usize;
            }
            sync_cube();

            t_base += 128usize;
        }

        let inv_sum = 1.0_f32 / running_sum;
        let g_off = g_offset as usize;
        let o_off = out_offset as usize;
        let mut d_w = tid;
        while d_w < hd_u {
            let mut val = smem_out[d_w] * inv_sum;
            if has_output_gate != 0u32 {
                let gv = g_pre[g_off + q_base + d_w];
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-gv));
                val *= sig;
            }
            attn_out[o_off + q_base + d_w] = val;
            d_w += 128usize;
        }
    }

    use crate::common::gpu::{pack_f16_lo, unpack_f16_lo};

    /// Packed `f16x2` (`u32`) KV cache variant of `gqa_qk_norm_rope_cache_kernel`: computes QK-Norm
    /// and RoPE in `f32`, writes `q_out` in `f32`, and stores `k_cache`/`v_cache` as packed `f16x2`
    /// (`head_dim` must be even).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_qk_norm_rope_cache_f16_kernel(
        qkv: &Tensor<f32>,
        q_norm_w: &Tensor<f32>,
        k_norm_w: &Tensor<f32>,
        q_out: &mut Tensor<f32>,
        k_cache_u32: &mut Tensor<u32>,
        v_cache_u32: &mut Tensor<u32>,
        pos: u32,
        qkv_offset: u32,
        rope_base_ln: f32,
        #[comptime] n_heads: u32,
        #[comptime] n_kv_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] has_qk_norm: u32,
    ) {
        let head_idx = CUBE_POS_X as usize;
        let tid = UNIT_POS_X as usize;
        let nh_u = n_heads as usize;
        let nkv_u = n_kv_heads as usize;
        let hd_u = head_dim as usize;
        let half_u = hd_u / 2usize;
        let d_attn = nh_u * hd_u;
        let d_kv = nkv_u * hd_u;
        let d_kv_u32 = d_kv / 2usize;
        let hd_u32 = hd_u / 2usize;
        let pos_u = pos as usize;
        let qkv_off = qkv_offset as usize;

        if head_idx >= nh_u + nkv_u {
            terminate!();
        }

        let mut smem_sq = SharedMemory::<f32>::new(128usize);

        if head_idx < nh_u {
            let q_base = head_idx * hd_u;
            let q_src_base = qkv_off + q_base;
            let mut inv_rms = 1.0_f32;
            if has_qk_norm != 0u32 {
                let mut sum_sq = 0.0_f32;
                let mut d = tid;
                while d < hd_u {
                    let v = qkv[q_src_base + d];
                    sum_sq += v * v;
                    d += 128usize;
                }
                smem_sq[tid] = sum_sq;
                sync_cube();
                let mut stride = 64usize;
                while stride > 0 {
                    if tid < stride {
                        smem_sq[tid] += smem_sq[tid + stride];
                    }
                    sync_cube();
                    stride /= 2usize;
                }
                inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / (head_dim as f32) + 1.0e-5_f32);
            }

            let half_f = half_u as f32;
            let pos_f = pos as f32;
            let mut i = tid;
            while i < half_u {
                let mut x1 = qkv[q_src_base + i];
                let mut x2 = qkv[q_src_base + half_u + i];
                if has_qk_norm != 0u32 {
                    x1 = x1 * inv_rms * q_norm_w[i];
                    x2 = x2 * inv_rms * q_norm_w[half_u + i];
                }
                let freq = f32::exp(-rope_base_ln * (i as f32) / half_f);
                let angle = pos_f * freq;
                let c = f32::cos(angle);
                let s = f32::sin(angle);
                q_out[q_base + i] = x1 * c - x2 * s;
                q_out[q_base + half_u + i] = x2 * c + x1 * s;
                i += 128usize;
            }
        } else {
            let kh = head_idx - nh_u;
            let k_src_base = qkv_off + d_attn + kh * hd_u;
            let v_src_base = qkv_off + d_attn + d_kv + kh * hd_u;
            let kv_dst_u32 = pos_u * d_kv_u32 + kh * hd_u32;

            let mut inv_rms = 1.0_f32;
            if has_qk_norm != 0u32 {
                let mut sum_sq = 0.0_f32;
                let mut d = tid;
                while d < hd_u {
                    let v = qkv[k_src_base + d];
                    sum_sq += v * v;
                    d += 128usize;
                }
                smem_sq[tid] = sum_sq;
                sync_cube();
                let mut stride = 64usize;
                while stride > 0 {
                    if tid < stride {
                        smem_sq[tid] += smem_sq[tid + stride];
                    }
                    sync_cube();
                    stride /= 2usize;
                }
                inv_rms = 1.0_f32 / f32::sqrt(smem_sq[0] / (head_dim as f32) + 1.0e-5_f32);
            }

            // Compute RoPE-rotated K in shared memory, then pack consecutive pairs into u32
            let mut smem_k = SharedMemory::<f32>::new(head_dim as usize);
            let half_f = half_u as f32;
            let pos_f = pos as f32;
            let mut i = tid;
            while i < half_u {
                let mut x1 = qkv[k_src_base + i];
                let mut x2 = qkv[k_src_base + half_u + i];
                if has_qk_norm != 0u32 {
                    x1 = x1 * inv_rms * k_norm_w[i];
                    x2 = x2 * inv_rms * k_norm_w[half_u + i];
                }
                let freq = f32::exp(-rope_base_ln * (i as f32) / half_f);
                let angle = pos_f * freq;
                let c = f32::cos(angle);
                let s = f32::sin(angle);
                smem_k[i] = x1 * c - x2 * s;
                smem_k[half_u + i] = x2 * c + x1 * s;
                i += 128usize;
            }
            sync_cube();

            let mut d2 = tid;
            while d2 < hd_u32 {
                let d0 = d2 * 2usize;
                k_cache_u32[kv_dst_u32 + d2] =
                    pack_f16_lo(smem_k[d0]) | (pack_f16_lo(smem_k[d0 + 1usize]) << 16u32);
                v_cache_u32[kv_dst_u32 + d2] = pack_f16_lo(qkv[v_src_base + d0])
                    | (pack_f16_lo(qkv[v_src_base + d0 + 1usize]) << 16u32);
                d2 += 128usize;
            }
        }
    }

    /// Packed `f16x2` (`u32`) KV cache variant of `gqa_decode_attn_gated_kernel`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attn_gated_f16_kernel(
        q: &Tensor<f32>,
        k_cache_u32: &Tensor<u32>,
        v_cache_u32: &Tensor<u32>,
        g_pre: &Tensor<f32>,
        attn_out: &mut Tensor<f32>,
        total_len: u32,
        g_offset: u32,
        out_offset: u32,
        scale: f32,
        #[comptime] n_heads: u32,
        #[comptime] n_kv_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] has_output_gate: u32,
    ) {
        let h = CUBE_POS_X as usize;
        let tid = UNIT_POS_X as usize;
        let nh_u = n_heads as usize;
        if h >= nh_u {
            terminate!();
        }
        let nkv_u = n_kv_heads as usize;
        let hd_u = head_dim as usize;
        let hd_u32 = hd_u / 2usize;
        let n_rep = nh_u / nkv_u;
        let kvh = h / n_rep;
        let d_kv_u32 = nkv_u * hd_u32;
        let q_base = h * hd_u;
        let total_u = total_len as usize;

        let mut smem_q = SharedMemory::<f32>::new(head_dim as usize);
        let mut smem_out = SharedMemory::<f32>::new(head_dim as usize);
        let mut smem_scores = SharedMemory::<f32>::new(128usize);
        let mut smem_reduce = SharedMemory::<f32>::new(128usize);

        let mut d_init = tid;
        while d_init < hd_u {
            smem_q[d_init] = q[q_base + d_init];
            smem_out[d_init] = 0.0_f32;
            d_init += 128usize;
        }
        sync_cube();

        let mut running_max = 0.0_f32;
        running_max -= 3.4e38_f32;
        let mut running_sum = 0.0_f32;

        let mut t_base = 0usize;
        while t_base < total_u {
            let t = t_base + tid;
            let mut s = 0.0_f32;
            s -= 3.4e38_f32;
            if t < total_u {
                let k_off = t * d_kv_u32 + kvh * hd_u32;
                let mut dot = 0.0_f32;
                let mut d2 = 0usize;
                while d2 < hd_u32 {
                    let pair = k_cache_u32[k_off + d2];
                    let k0 = unpack_f16_lo(pair & 0xFFFFu32);
                    let k1 = unpack_f16_lo((pair >> 16u32) & 0xFFFFu32);
                    dot += smem_q[d2 * 2usize] * k0 + smem_q[d2 * 2usize + 1usize] * k1;
                    d2 += 1usize;
                }
                s = dot * scale;
            }
            smem_scores[tid] = s;
            smem_reduce[tid] = s;
            sync_cube();

            let mut stride = 64usize;
            while stride > 0 {
                if tid < stride {
                    let other = smem_reduce[tid + stride];
                    if other > smem_reduce[tid] {
                        smem_reduce[tid] = other;
                    }
                }
                sync_cube();
                stride /= 2usize;
            }
            let tile_max = smem_reduce[0];

            let mut new_max = tile_max;
            let mut alpha = 0.0_f32;
            if running_sum > 0.0_f32 {
                if running_max > tile_max {
                    new_max = running_max;
                }
                alpha = f32::exp(running_max - new_max);
            }

            let mut w = 0.0_f32;
            if t < total_u {
                w = f32::exp(smem_scores[tid] - new_max);
            }
            smem_scores[tid] = w;
            smem_reduce[tid] = w;
            sync_cube();

            let mut stride2 = 64usize;
            while stride2 > 0 {
                if tid < stride2 {
                    smem_reduce[tid] += smem_reduce[tid + stride2];
                }
                sync_cube();
                stride2 /= 2usize;
            }
            let tile_sum = smem_reduce[0];
            running_sum = running_sum * alpha + tile_sum;
            running_max = new_max;

            let mut tile_len = total_u - t_base;
            if tile_len > 128usize {
                tile_len = 128usize;
            }
            let mut d2 = tid;
            while d2 < hd_u32 {
                let mut acc0 = smem_out[d2 * 2usize] * alpha;
                let mut acc1 = smem_out[d2 * 2usize + 1usize] * alpha;
                let mut j = 0usize;
                while j < tile_len {
                    let v_off = (t_base + j) * d_kv_u32 + kvh * hd_u32 + d2;
                    let pair = v_cache_u32[v_off];
                    let sc = smem_scores[j];
                    acc0 += sc * unpack_f16_lo(pair & 0xFFFFu32);
                    acc1 += sc * unpack_f16_lo((pair >> 16u32) & 0xFFFFu32);
                    j += 1usize;
                }
                smem_out[d2 * 2usize] = acc0;
                smem_out[d2 * 2usize + 1usize] = acc1;
                d2 += 128usize;
            }
            sync_cube();

            t_base += 128usize;
        }

        let inv_sum = 1.0_f32 / running_sum;
        let g_off = g_offset as usize;
        let o_off = out_offset as usize;
        let mut d_w = tid;
        while d_w < hd_u {
            let mut val = smem_out[d_w] * inv_sum;
            if has_output_gate != 0u32 {
                let gv = g_pre[g_off + q_base + d_w];
                let sig = 1.0_f32 / (1.0_f32 + f32::exp(-gv));
                val *= sig;
            }
            attn_out[o_off + q_base + d_w] = val;
            d_w += 128usize;
        }
    }

    /// Launch `gqa_qk_norm_rope_cache_kernel` with an explicit `qkv_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_qk_norm_rope_cache_offset<R: CubeRuntime>(
        qkv: &CubeTensor<R>,
        q_norm_w: &CubeTensor<R>,
        k_norm_w: &CubeTensor<R>,
        q_out: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        pos: usize,
        qkv_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f64,
        has_qk_norm: bool,
    ) {
        let cubes = (n_heads + n_kv_heads) as u32;
        let rope_base_ln = rope_base.ln() as f32;
        gqa_qk_norm_rope_cache_kernel::launch::<R>(
            &qkv.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(128),
            qkv.clone().into_tensor_arg(),
            q_norm_w.clone().into_tensor_arg(),
            k_norm_w.clone().into_tensor_arg(),
            q_out.clone().into_tensor_arg(),
            k_cache.clone().into_tensor_arg(),
            v_cache.clone().into_tensor_arg(),
            pos as u32,
            qkv_offset as u32,
            rope_base_ln,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            u32::from(has_qk_norm),
        );
    }

    /// Launch `gqa_qk_norm_rope_cache_kernel` on a CubeCL runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_qk_norm_rope_cache<R: CubeRuntime>(
        qkv: &CubeTensor<R>,
        q_norm_w: &CubeTensor<R>,
        k_norm_w: &CubeTensor<R>,
        q_out: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f64,
        has_qk_norm: bool,
    ) {
        launch_gqa_qk_norm_rope_cache_offset(
            qkv,
            q_norm_w,
            k_norm_w,
            q_out,
            k_cache,
            v_cache,
            pos,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
            has_qk_norm,
        );
    }

    /// Launch `gqa_decode_attn_gated_kernel` with explicit `g_offset` and `out_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode_attn_gated_offset<R: CubeRuntime>(
        q: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        g_pre: &CubeTensor<R>,
        attn_out: &CubeTensor<R>,
        total_len: usize,
        g_offset: usize,
        out_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        has_output_gate: bool,
    ) {
        let scale = (1.0_f64 / (head_dim as f64).sqrt()) as f32;
        gqa_decode_attn_gated_kernel::launch::<R>(
            &q.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(128),
            q.clone().into_tensor_arg(),
            k_cache.clone().into_tensor_arg(),
            v_cache.clone().into_tensor_arg(),
            g_pre.clone().into_tensor_arg(),
            attn_out.clone().into_tensor_arg(),
            total_len as u32,
            g_offset as u32,
            out_offset as u32,
            scale,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            u32::from(has_output_gate),
        );
    }

    /// Launch `gqa_decode_attn_gated_kernel` on a CubeCL runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode_attn_gated<R: CubeRuntime>(
        q: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        g_pre: &CubeTensor<R>,
        attn_out: &CubeTensor<R>,
        total_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        has_output_gate: bool,
    ) {
        launch_gqa_decode_attn_gated_offset(
            q,
            k_cache,
            v_cache,
            g_pre,
            attn_out,
            total_len,
            0,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
            has_output_gate,
        );
    }

    /// Launch `gqa_qk_norm_rope_cache_f16_kernel` with an explicit `qkv_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_qk_norm_rope_cache_f16_offset<R: CubeRuntime>(
        qkv: &CubeTensor<R>,
        q_norm_w: &CubeTensor<R>,
        k_norm_w: &CubeTensor<R>,
        q_out: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        pos: usize,
        qkv_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f64,
        has_qk_norm: bool,
    ) {
        assert!(
            head_dim.is_multiple_of(2),
            "launch_gqa_qk_norm_rope_cache_f16_offset requires even head_dim, got {head_dim}"
        );
        let cubes = (n_heads + n_kv_heads) as u32;
        let rope_base_ln = rope_base.ln() as f32;
        gqa_qk_norm_rope_cache_f16_kernel::launch::<R>(
            &qkv.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(128),
            qkv.clone().into_tensor_arg(),
            q_norm_w.clone().into_tensor_arg(),
            k_norm_w.clone().into_tensor_arg(),
            q_out.clone().into_tensor_arg(),
            k_cache.clone().into_tensor_arg(),
            v_cache.clone().into_tensor_arg(),
            pos as u32,
            qkv_offset as u32,
            rope_base_ln,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            u32::from(has_qk_norm),
        );
    }

    /// Launch `gqa_decode_attn_gated_f16_kernel` with explicit `g_offset` and `out_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode_attn_gated_f16_offset<R: CubeRuntime>(
        q: &CubeTensor<R>,
        k_cache: &CubeTensor<R>,
        v_cache: &CubeTensor<R>,
        g_pre: &CubeTensor<R>,
        attn_out: &CubeTensor<R>,
        total_len: usize,
        g_offset: usize,
        out_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        has_output_gate: bool,
    ) {
        assert!(
            head_dim.is_multiple_of(2),
            "launch_gqa_decode_attn_gated_f16_offset requires even head_dim, got {head_dim}"
        );
        let scale = (1.0_f64 / (head_dim as f64).sqrt()) as f32;
        gqa_decode_attn_gated_f16_kernel::launch::<R>(
            &q.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(128),
            q.clone().into_tensor_arg(),
            k_cache.clone().into_tensor_arg(),
            v_cache.clone().into_tensor_arg(),
            g_pre.clone().into_tensor_arg(),
            attn_out.clone().into_tensor_arg(),
            total_len as u32,
            g_offset as u32,
            out_offset as u32,
            scale,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            u32::from(has_output_gate),
        );
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
    use burn::tensor::{Tensor, TensorData};
    use burn_cubecl::CubeBackend;
    use cubecl::prelude::CubeElement;

    use super::gpu::{launch_gqa_decode_attn_gated, launch_gqa_qk_norm_rope_cache};
    use crate::common::rms_norm_cpu;

    type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;

    fn apply_rope_cpu(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, base: f64) {
        let half = head_dim / 2;
        let tf = pos as f64;
        let mut cos_v = vec![0.0_f32; half];
        let mut sin_v = vec![0.0_f32; half];
        for i in 0..half {
            let freq = (-base.ln() * (i as f64) / (half as f64)).exp();
            cos_v[i] = (tf * freq).cos() as f32;
            sin_v[i] = (tf * freq).sin() as f32;
        }
        for h in 0..n_heads {
            let base_idx = h * head_dim;
            for i in 0..half {
                let x1 = x[base_idx + i];
                let x2 = x[base_idx + half + i];
                let c = cos_v[i];
                let s = sin_v[i];
                x[base_idx + i] = x1 * c - x2 * s;
                x[base_idx + half + i] = x2 * c + x1 * s;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_gqa_step(
        qkv: &[f32],
        g_pre: Option<&[f32]>,
        q_norm_w: Option<&[f32]>,
        k_norm_w: Option<&[f32]>,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f64,
    ) -> Vec<f32> {
        let d_attn = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let mut q = qkv[..d_attn].to_vec();
        let mut k = qkv[d_attn..d_attn + d_kv].to_vec();
        let v = &qkv[d_attn + d_kv..d_attn + 2 * d_kv];
        if let Some(qw) = q_norm_w {
            q = rms_norm_cpu(&q, qw, n_heads, head_dim, 1e-5);
        }
        if let Some(kw) = k_norm_w {
            k = rms_norm_cpu(&k, kw, n_kv_heads, head_dim, 1e-5);
        }
        apply_rope_cpu(&mut q, n_heads, head_dim, pos, rope_base);
        apply_rope_cpu(&mut k, n_kv_heads, head_dim, pos, rope_base);
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(v);

        let total_len = pos + 1;
        let n_rep = n_heads / n_kv_heads;
        let scale = (1.0_f64 / (head_dim as f64).sqrt()) as f32;
        let mut out = vec![0.0_f32; d_attn];
        for h in 0..n_heads {
            let kvh = h / n_rep;
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![0.0_f32; total_len];
            let mut max_s = f32::NEG_INFINITY;
            for (t, sc) in scores.iter_mut().enumerate() {
                let kb = t * d_kv + kvh * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_h[d] * k_cache[kb + d];
                }
                let s = dot * scale;
                *sc = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0_f32;
            for sc in &mut scores {
                let e = (*sc - max_s).exp();
                *sc = e;
                sum_e += e;
            }
            for (t, &w) in scores.iter().enumerate() {
                let p = w / sum_e;
                let vb = t * d_kv + kvh * head_dim;
                for d in 0..head_dim {
                    out[h * head_dim + d] += p * v_cache[vb + d];
                }
            }
        }
        if let Some(gp) = g_pre {
            for (o, &gv) in out.iter_mut().zip(gp.iter()) {
                *o *= 1.0_f32 / (1.0_f32 + (-gv).exp());
            }
        }
        out
    }

    #[test]
    fn metal_gqa_attention_step_parity_multi_tile() {
        let dev = WgpuDevice::DefaultDevice;
        let n_heads = 12usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;
        let rope_base = 500_000.0_f64;
        let d_attn = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let qkv_len = d_attn + 2 * d_kv;
        // 160 tokens crosses the 128-token online-softmax tile boundary!
        let n_steps = 160usize;

        for (has_qk_norm, has_output_gate) in [(true, true), (false, false)] {
            let q_norm_h: Vec<f32> = (0..head_dim)
                .map(|i| 0.8 + ((i % 9) as f32) * 0.04)
                .collect();
            let k_norm_h: Vec<f32> = (0..head_dim)
                .map(|i| 0.9 + ((i % 7) as f32) * 0.03)
                .collect();
            let q_norm_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(q_norm_h.clone(), [head_dim]),
                &dev,
            )
            .into_primitive()
            .tensor();
            let k_norm_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(k_norm_h.clone(), [head_dim]),
                &dev,
            )
            .into_primitive()
            .tensor();

            let q_buf = Tensor::<RawMetal, 1>::zeros([d_attn], &dev)
                .into_primitive()
                .tensor();
            let attn_out_buf = Tensor::<RawMetal, 1>::zeros([d_attn], &dev)
                .into_primitive()
                .tensor();
            let k_cache_gpu = Tensor::<RawMetal, 1>::zeros([n_steps * d_kv], &dev)
                .into_primitive()
                .tensor();
            let v_cache_gpu = Tensor::<RawMetal, 1>::zeros([n_steps * d_kv], &dev)
                .into_primitive()
                .tensor();

            let mut k_cache_cpu = Vec::new();
            let mut v_cache_cpu = Vec::new();

            let mut max_rel_all = 0.0_f32;
            for pos in 0..n_steps {
                let qkv_h: Vec<f32> = (0..qkv_len)
                    .map(|i| (((pos * 31 + i) as f32) * 0.017).sin() * 0.7)
                    .collect();
                let g_h: Vec<f32> = (0..d_attn)
                    .map(|i| (((pos * 19 + i) as f32) * 0.023).cos() * 1.2)
                    .collect();

                let qkv_ct = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(qkv_h.clone(), [qkv_len]),
                    &dev,
                )
                .into_primitive()
                .tensor();
                let g_ct =
                    Tensor::<RawMetal, 1>::from_data(TensorData::new(g_h.clone(), [d_attn]), &dev)
                        .into_primitive()
                        .tensor();

                launch_gqa_qk_norm_rope_cache(
                    &qkv_ct,
                    &q_norm_ct,
                    &k_norm_ct,
                    &q_buf,
                    &k_cache_gpu,
                    &v_cache_gpu,
                    pos,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_base,
                    has_qk_norm,
                );
                launch_gqa_decode_attn_gated(
                    &q_buf,
                    &k_cache_gpu,
                    &v_cache_gpu,
                    &g_ct,
                    &attn_out_buf,
                    pos + 1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    has_output_gate,
                );

                let exp = cpu_gqa_step(
                    &qkv_h,
                    if has_output_gate { Some(&g_h) } else { None },
                    if has_qk_norm { Some(&q_norm_h) } else { None },
                    if has_qk_norm { Some(&k_norm_h) } else { None },
                    &mut k_cache_cpu,
                    &mut v_cache_cpu,
                    pos,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_base,
                );

                // Spot-check first, tile-boundary, and final steps
                if pos == 0 || pos == 127 || pos == 128 || pos == n_steps - 1 {
                    let got_bytes = attn_out_buf
                        .client
                        .read_one(attn_out_buf.handle.clone())
                        .expect("read attn_out");
                    let got = f32::from_bytes(&got_bytes);
                    let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                    let rel = got
                        .iter()
                        .zip(exp.iter())
                        .map(|(a, b)| (a - b).abs() / scale)
                        .fold(0.0_f32, f32::max);
                    max_rel_all = max_rel_all.max(rel);
                }
            }
            assert!(
                max_rel_all < 1e-4,
                "GQA Metal parity failed (qk_norm={has_qk_norm}, gate={has_output_gate}): {max_rel_all}"
            );
        }
    }

    #[test]
    fn metal_gqa_f16_kv_cache_matches_f32_reference() {
        use burn::tensor::Int;

        use super::gpu::{
            launch_gqa_decode_attn_gated_f16_offset, launch_gqa_qk_norm_rope_cache_f16_offset,
        };
        let dev = WgpuDevice::DefaultDevice;
        let (n_heads, n_kv_heads, head_dim) = (8usize, 2usize, 64usize);
        let d_attn = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let n_steps = 16usize;
        let rope_base = 1_000_000.0_f64;

        let q_norm_h: Vec<f32> = (0..head_dim)
            .map(|i| 0.9 + ((i % 7) as f32) * 0.03)
            .collect();
        let k_norm_h: Vec<f32> = (0..head_dim)
            .map(|i| 0.85 + ((i % 5) as f32) * 0.04)
            .collect();
        let q_norm_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(q_norm_h.clone(), [head_dim]), &dev)
                .into_primitive()
                .tensor();
        let k_norm_ct =
            Tensor::<RawMetal, 1>::from_data(TensorData::new(k_norm_h.clone(), [head_dim]), &dev)
                .into_primitive()
                .tensor();
        let q_buf = Tensor::<RawMetal, 1>::zeros([d_attn], &dev)
            .into_primitive()
            .tensor();
        let attn_out_buf = Tensor::<RawMetal, 1>::zeros([d_attn], &dev)
            .into_primitive()
            .tensor();
        let k_cache_gpu =
            Tensor::<RawMetal, 1, Int>::zeros([n_steps * (d_kv / 2)], &dev).into_primitive();
        let v_cache_gpu =
            Tensor::<RawMetal, 1, Int>::zeros([n_steps * (d_kv / 2)], &dev).into_primitive();

        let mut k_cache_cpu = Vec::new();
        let mut v_cache_cpu = Vec::new();
        let mut max_rel = 0.0_f32;
        for pos in 0..n_steps {
            let qkv_h: Vec<f32> = (0..d_attn + 2 * d_kv)
                .map(|i| (((pos * 131 + i) as f32) * 0.023).sin() * 0.7)
                .collect();
            let g_h: Vec<f32> = (0..d_attn)
                .map(|i| (((pos * 73 + i) as f32) * 0.031).cos() * 0.8)
                .collect();
            let qkv_ct = Tensor::<RawMetal, 1>::from_data(
                TensorData::new(qkv_h.clone(), [d_attn + 2 * d_kv]),
                &dev,
            )
            .into_primitive()
            .tensor();
            let g_ct =
                Tensor::<RawMetal, 1>::from_data(TensorData::new(g_h.clone(), [d_attn]), &dev)
                    .into_primitive()
                    .tensor();

            launch_gqa_qk_norm_rope_cache_f16_offset(
                &qkv_ct,
                &q_norm_ct,
                &k_norm_ct,
                &q_buf,
                &k_cache_gpu,
                &v_cache_gpu,
                pos,
                0,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_base,
                true,
            );
            launch_gqa_decode_attn_gated_f16_offset(
                &q_buf,
                &k_cache_gpu,
                &v_cache_gpu,
                &g_ct,
                &attn_out_buf,
                pos + 1,
                0,
                0,
                n_heads,
                n_kv_heads,
                head_dim,
                true,
            );
            let exp = cpu_gqa_step(
                &qkv_h,
                Some(&g_h),
                Some(&q_norm_h),
                Some(&k_norm_h),
                &mut k_cache_cpu,
                &mut v_cache_cpu,
                pos,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_base,
            );
            let got = f32::from_bytes(
                &attn_out_buf
                    .client
                    .read_one(attn_out_buf.handle.clone())
                    .unwrap(),
            )
            .to_vec();
            let scale = exp.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            let rel = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0.0_f32, f32::max);
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 2e-3,
            "GQA f16 KV cache Metal parity failed: {max_rel}"
        );
    }
}
