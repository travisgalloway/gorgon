//! Gated Grouped-Query Attention (GQA) with RoPE, optional QK-Norm, sigmoid output gate,
//! and truncatable KV cache for `BurnGorgonEngine`.

use gorgon_kernels::common::rms_norm_cpu;

use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear};
use crate::engine::config::ModelConfig;
use crate::error::Result;

/// Explicit fp32 KV cache for one attention layer, stored row-major `[T, n_kv_heads * head_dim]`.
#[derive(Debug, Clone, Default)]
pub struct BurnAttentionState {
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub seq_len: usize,
    pub kv_dim: usize,
}

impl BurnAttentionState {
    pub fn empty(kv_dim: usize) -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            seq_len: 0,
            kv_dim,
        }
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq_len {
            self.seq_len = new_len;
            self.k_cache.truncate(new_len * self.kv_dim);
            self.v_cache.truncate(new_len * self.kv_dim);
        }
    }
}

/// Apply RoPE in-place to `[n_heads, head_dim]` at token position `pos`.
pub fn apply_rope_single(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, base: f64) {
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

/// Core GQA attention step given projected `qkv`, optional `g_pre` (pre-sigmoid gate),
/// optional QK-Norm weights, and mutable `BurnAttentionState`. Returns `attn_out: [n_heads * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_core_step(
    qkv: &[f32],
    g_pre: Option<&[f32]>,
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    state: &mut BurnAttentionState,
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

    let pos = state.seq_len;
    apply_rope_single(&mut q, n_heads, head_dim, pos, rope_base);
    apply_rope_single(&mut k, n_kv_heads, head_dim, pos, rope_base);

    state.k_cache.extend_from_slice(&k);
    state.v_cache.extend_from_slice(v);
    state.seq_len += 1;
    let total_len = state.seq_len;

    let n_rep = n_heads / n_kv_heads;
    let scale = (1.0_f64 / (head_dim as f64).sqrt()) as f32;
    let mut out = vec![0.0_f32; d_attn];
    let mut scores = vec![0.0_f32; total_len];

    for h in 0..n_heads {
        let kvh = h / n_rep;
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for (t, sc_slot) in scores.iter_mut().enumerate().take(total_len) {
            let k_base = t * d_kv + kvh * head_dim;
            let k_t = &state.k_cache[k_base..k_base + head_dim];
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_t[d];
            }
            let s = dot * scale;
            *sc_slot = s;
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
        let inv_sum = 1.0_f32 / sum_e;

        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &w_raw) in scores.iter().enumerate().take(total_len) {
            let p = w_raw * inv_sum;
            let v_base = t * d_kv + kvh * head_dim;
            let v_t = &state.v_cache[v_base..v_base + head_dim];
            for d in 0..head_dim {
                out_h[d] += p * v_t[d];
            }
        }
    }

    if let Some(gp) = g_pre {
        for (o, &gv) in out.iter_mut().zip(gp.iter()) {
            let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
            *o *= sig;
        }
    }
    out
}

/// Portable CPU Gated GQA Attention block.
#[derive(Debug, Clone)]
pub struct CpuAttentionBlock {
    pub norm_w: Vec<f32>,
    pub qkv_proj: CpuLinear,
    pub q_norm_w: Option<Vec<f32>>,
    pub k_norm_w: Option<Vec<f32>>,
    pub g_proj: Option<CpuLinear>,
    pub o_proj: CpuLinear,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f64,
}

impl CpuAttentionBlock {
    pub fn load(store: &BurnWeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm_w = store.get_f32_vec(&format!("{prefix}.norm.weight"))?.0;
        let qkv_proj = store.get_linear_cpu(&format!("{prefix}.qkv_proj"), false)?;
        let (q_norm_w, k_norm_w) = if config.attn_qk_norm {
            (
                Some(store.get_f32_vec(&format!("{prefix}.q_norm.weight"))?.0),
                Some(store.get_f32_vec(&format!("{prefix}.k_norm.weight"))?.0),
            )
        } else {
            (None, None)
        };
        let g_proj = if config.attn_output_gate {
            Some(store.get_linear_cpu(&format!("{prefix}.g_proj"), false)?)
        } else {
            None
        };
        let o_proj = store.get_linear_cpu(&format!("{prefix}.o_proj"), false)?;
        Ok(Self {
            norm_w,
            qkv_proj,
            q_norm_w,
            k_norm_w,
            g_proj,
            o_proj,
            d_model: config.d_model,
            n_heads: config.n_attn_heads_resolved(),
            n_kv_heads: config.n_kv_heads_resolved(),
            head_dim: config.attn_head_dim(),
            rope_base: config.rope_base,
        })
    }

    pub fn init_state(&self) -> BurnAttentionState {
        BurnAttentionState::empty(self.n_kv_heads * self.head_dim)
    }

    pub fn step(&self, x: &[f32], state: &mut BurnAttentionState, return_delta: bool) -> Vec<f32> {
        let xn = rms_norm_cpu(x, &self.norm_w, 1, self.d_model, 1e-5);
        let qkv = self.qkv_proj.gemv(&xn);
        let g_pre = self.g_proj.as_ref().map(|gp| gp.gemv(&xn));
        let attn_out = gqa_attention_core_step(
            &qkv,
            g_pre.as_deref(),
            self.q_norm_w.as_deref(),
            self.k_norm_w.as_deref(),
            state,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rope_base,
        );
        let mut delta = self.o_proj.gemv(&attn_out);
        if !return_delta {
            for (d, &xv) in delta.iter_mut().zip(x.iter()) {
                *d += xv;
            }
        }
        delta
    }
}

#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use gorgon_kernels::attention_step::gpu::{
        launch_gqa_decode_attn_gated, launch_gqa_decode_attn_gated_f16_offset,
        launch_gqa_decode_attn_gated_offset, launch_gqa_qk_norm_rope_cache,
        launch_gqa_qk_norm_rope_cache_f16_offset, launch_gqa_qk_norm_rope_cache_offset,
    };
    use gorgon_kernels::common::gpu::{
        launch_rms_norm, launch_vec_copy_to_offset, launch_vec_copy_to_offset_u32,
        launch_vec_slice_copy, launch_vec_slice_copy_u32,
    };

    use super::{BurnAttentionState, CpuAttentionBlock};
    use crate::engine::burn_engine::quant::gpu::{
        read_f16_packed_as_f32, read_f32, upload_f32, upload_f32_as_f16_packed, zeros_f16_packed,
        zeros_f32, GemvEpilogue, GpuLinear,
    };
    use crate::engine::burn_engine::quant::BurnWeightStore;
    use crate::engine::config::ModelConfig;
    use crate::error::Result;

    const INITIAL_KV_CAPACITY: usize = 2048;

    /// GPU-resident KV cache for one attention layer, stored row-major `[capacity, kv_dim]`.
    pub struct GpuAttentionState<R: CubeRuntime> {
        pub k_cache: CubeTensor<R>,
        pub v_cache: CubeTensor<R>,
        pub seq_len: usize,
        pub capacity: usize,
        pub kv_dim: usize,
        pub f16_state: bool,
    }

    impl<R: CubeRuntime> GpuAttentionState<R> {
        pub fn empty(kv_dim: usize, dev: &R::Device) -> Self {
            Self::with_capacity_precision(kv_dim, INITIAL_KV_CAPACITY, false, dev)
        }

        pub fn empty_with_precision(kv_dim: usize, f16_state: bool, dev: &R::Device) -> Self {
            Self::with_capacity_precision(kv_dim, INITIAL_KV_CAPACITY, f16_state, dev)
        }

        pub fn with_capacity(kv_dim: usize, capacity: usize, dev: &R::Device) -> Self {
            Self::with_capacity_precision(kv_dim, capacity, false, dev)
        }

        pub fn with_capacity_precision(
            kv_dim: usize,
            capacity: usize,
            f16_state: bool,
            dev: &R::Device,
        ) -> Self {
            let capacity = capacity.max(1);
            let use_f16 = f16_state && kv_dim.is_multiple_of(2);
            let (k_cache, v_cache) = if use_f16 {
                (
                    zeros_f16_packed(capacity * kv_dim, dev),
                    zeros_f16_packed(capacity * kv_dim, dev),
                )
            } else {
                (
                    zeros_f32(capacity * kv_dim, dev),
                    zeros_f32(capacity * kv_dim, dev),
                )
            };
            Self {
                k_cache,
                v_cache,
                seq_len: 0,
                capacity,
                kv_dim,
                f16_state: use_f16,
            }
        }

        /// Grow GPU KV cache by doubling capacity only when full (zero host syncs).
        pub fn ensure_capacity(&mut self, needed_len: usize) {
            if needed_len <= self.capacity {
                return;
            }
            let new_cap = (self.capacity.max(1) * 2).max(needed_len);
            let dev = &self.k_cache.device;
            let used = self.seq_len * self.kv_dim;
            let (new_k, new_v) = if self.f16_state {
                let nk = zeros_f16_packed(new_cap * self.kv_dim, dev);
                let nv = zeros_f16_packed(new_cap * self.kv_dim, dev);
                if used > 0 {
                    launch_vec_slice_copy_u32(&self.k_cache, &nk, 0, used / 2);
                    launch_vec_slice_copy_u32(&self.v_cache, &nv, 0, used / 2);
                }
                (nk, nv)
            } else {
                let nk = zeros_f32(new_cap * self.kv_dim, dev);
                let nv = zeros_f32(new_cap * self.kv_dim, dev);
                if used > 0 {
                    launch_vec_slice_copy(&self.k_cache, &nk, 0, used);
                    launch_vec_slice_copy(&self.v_cache, &nv, 0, used);
                }
                (nk, nv)
            };
            self.k_cache = new_k;
            self.v_cache = new_v;
            self.capacity = new_cap;
        }

        pub fn truncate(&mut self, new_len: usize) {
            if new_len < self.seq_len {
                self.seq_len = new_len;
            }
        }

        pub fn to_host(&self) -> Result<BurnAttentionState> {
            let used = self.seq_len * self.kv_dim;
            if used == 0 {
                return Ok(BurnAttentionState::empty(self.kv_dim));
            }
            let (k_cache, v_cache) = if self.f16_state {
                (
                    read_f16_packed_as_f32(&self.k_cache, used)?,
                    read_f16_packed_as_f32(&self.v_cache, used)?,
                )
            } else {
                (
                    read_f32(&self.k_cache, used)?,
                    read_f32(&self.v_cache, used)?,
                )
            };
            Ok(BurnAttentionState {
                k_cache,
                v_cache,
                seq_len: self.seq_len,
                kv_dim: self.kv_dim,
            })
        }

        pub fn from_host(host: &BurnAttentionState, dev: &R::Device) -> Self {
            Self::from_host_with_precision(host, false, dev)
        }

        pub fn from_host_with_precision(
            host: &BurnAttentionState,
            f16_state: bool,
            dev: &R::Device,
        ) -> Self {
            let capacity = host.seq_len.max(INITIAL_KV_CAPACITY);
            let use_f16 = f16_state && host.kv_dim.is_multiple_of(2);
            let used = host.seq_len * host.kv_dim;
            let (k_cache, v_cache) = if use_f16 {
                let kc = zeros_f16_packed(capacity * host.kv_dim, dev);
                let vc = zeros_f16_packed(capacity * host.kv_dim, dev);
                if used > 0 {
                    let k_up = upload_f32_as_f16_packed(&host.k_cache[..used], dev);
                    let v_up = upload_f32_as_f16_packed(&host.v_cache[..used], dev);
                    launch_vec_copy_to_offset_u32(&k_up, &kc, 0, used / 2);
                    launch_vec_copy_to_offset_u32(&v_up, &vc, 0, used / 2);
                }
                (kc, vc)
            } else {
                let kc = zeros_f32(capacity * host.kv_dim, dev);
                let vc = zeros_f32(capacity * host.kv_dim, dev);
                if used > 0 {
                    let k_up = upload_f32(&host.k_cache[..used], dev);
                    let v_up = upload_f32(&host.v_cache[..used], dev);
                    launch_vec_copy_to_offset(&k_up, &kc, 0, used);
                    launch_vec_copy_to_offset(&v_up, &vc, 0, used);
                }
                (kc, vc)
            };
            Self {
                k_cache,
                v_cache,
                seq_len: host.seq_len,
                capacity,
                kv_dim: host.kv_dim,
                f16_state: use_f16,
            }
        }

        /// Deep-copy GPU KV cache into fresh non-aliased GPU handles.
        pub fn deep_clone(&self) -> Self {
            let dev = &self.k_cache.device;
            let used = self.seq_len * self.kv_dim;
            let (k_cache, v_cache) = if self.f16_state {
                let kc = zeros_f16_packed(self.capacity * self.kv_dim, dev);
                let vc = zeros_f16_packed(self.capacity * self.kv_dim, dev);
                if used > 0 {
                    launch_vec_slice_copy_u32(&self.k_cache, &kc, 0, used / 2);
                    launch_vec_slice_copy_u32(&self.v_cache, &vc, 0, used / 2);
                }
                (kc, vc)
            } else {
                let kc = zeros_f32(self.capacity * self.kv_dim, dev);
                let vc = zeros_f32(self.capacity * self.kv_dim, dev);
                if used > 0 {
                    launch_vec_slice_copy(&self.k_cache, &kc, 0, used);
                    launch_vec_slice_copy(&self.v_cache, &vc, 0, used);
                }
                (kc, vc)
            };
            Self {
                k_cache,
                v_cache,
                seq_len: self.seq_len,
                capacity: self.capacity,
                kv_dim: self.kv_dim,
                f16_state: self.f16_state,
            }
        }
    }

    /// GPU-accelerated Gated GQA Attention block executing 100% on GPU with zero host syncs.
    pub struct GpuAttentionBlock<R: CubeRuntime> {
        pub norm_w: CubeTensor<R>,
        pub qkv_proj: GpuLinear<R>,
        pub q_norm_w: Option<CubeTensor<R>>,
        pub k_norm_w: Option<CubeTensor<R>>,
        pub g_proj: Option<GpuLinear<R>>,
        pub o_proj: GpuLinear<R>,
        pub d_model: usize,
        pub n_heads: usize,
        pub n_kv_heads: usize,
        pub head_dim: usize,
        pub rope_base: f64,
    }

    impl<R: CubeRuntime> GpuAttentionBlock<R> {
        pub fn load(
            store: &BurnWeightStore,
            prefix: &str,
            config: &ModelConfig,
            dev: &R::Device,
        ) -> Result<Self> {
            let cpu = CpuAttentionBlock::load(store, prefix, config)?;
            Ok(Self {
                norm_w: upload_f32(&cpu.norm_w, dev),
                qkv_proj: GpuLinear::from_cpu(&cpu.qkv_proj, dev),
                q_norm_w: cpu.q_norm_w.as_ref().map(|w| upload_f32(w, dev)),
                k_norm_w: cpu.k_norm_w.as_ref().map(|w| upload_f32(w, dev)),
                g_proj: cpu.g_proj.as_ref().map(|g| GpuLinear::from_cpu(g, dev)),
                o_proj: GpuLinear::from_cpu(&cpu.o_proj, dev),
                d_model: cpu.d_model,
                n_heads: cpu.n_heads,
                n_kv_heads: cpu.n_kv_heads,
                head_dim: cpu.head_dim,
                rope_base: cpu.rope_base,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn step_gpu_epilogue(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuAttentionState<R>,
            norm_buf: &CubeTensor<R>,
            qkv_buf: &CubeTensor<R>,
            q_buf: &CubeTensor<R>,
            g_buf: &CubeTensor<R>,
            attn_out_buf: &CubeTensor<R>,
            dummy_bias: &CubeTensor<R>,
            out_dst: &CubeTensor<R>,
            pre_normed: bool,
            epilogue: GemvEpilogue<'_, R>,
        ) -> Result<()> {
            if !pre_normed {
                launch_rms_norm(x, &self.norm_w, norm_buf, 1, self.d_model, 1e-5);
            }
            self.qkv_proj.gemv(norm_buf, qkv_buf, dummy_bias);
            let has_output_gate = if let Some(ref gp) = self.g_proj {
                gp.gemv(norm_buf, g_buf, dummy_bias);
                true
            } else {
                false
            };

            state.ensure_capacity(state.seq_len + 1);
            let pos = state.seq_len;
            let (q_norm_ref, k_norm_ref, has_qk_norm) = match (&self.q_norm_w, &self.k_norm_w) {
                (Some(qw), Some(kw)) => (qw, kw, true),
                _ => (dummy_bias, dummy_bias, false),
            };
            if state.f16_state {
                launch_gqa_qk_norm_rope_cache_f16_offset(
                    qkv_buf,
                    q_norm_ref,
                    k_norm_ref,
                    q_buf,
                    &state.k_cache,
                    &state.v_cache,
                    pos,
                    0,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.rope_base,
                    has_qk_norm,
                );
                state.seq_len += 1;
                launch_gqa_decode_attn_gated_f16_offset(
                    q_buf,
                    &state.k_cache,
                    &state.v_cache,
                    g_buf,
                    attn_out_buf,
                    state.seq_len,
                    0,
                    0,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    has_output_gate,
                );
            } else {
                launch_gqa_qk_norm_rope_cache(
                    qkv_buf,
                    q_norm_ref,
                    k_norm_ref,
                    q_buf,
                    &state.k_cache,
                    &state.v_cache,
                    pos,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.rope_base,
                    has_qk_norm,
                );
                state.seq_len += 1;

                launch_gqa_decode_attn_gated(
                    q_buf,
                    &state.k_cache,
                    &state.v_cache,
                    g_buf,
                    attn_out_buf,
                    state.seq_len,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    has_output_gate,
                );
            }

            self.o_proj
                .gemv_epilogue(attn_out_buf, out_dst, dummy_bias, epilogue);
            Ok(())
        }

        /// Batched `M`-token (`batch_m in 2..=4`) GQA attention step: reads `qkv_proj`, `g_proj`,
        /// and `o_proj` weights ONCE across all `M` tokens.
        #[allow(clippy::too_many_arguments)]
        pub fn step_batch_m_gpu(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuAttentionState<R>,
            norm_buf: &CubeTensor<R>,
            qkv_buf: &CubeTensor<R>,
            q_buf: &CubeTensor<R>,
            g_buf: &CubeTensor<R>,
            attn_out_buf: &CubeTensor<R>,
            dummy_bias: &CubeTensor<R>,
            out_dst: &CubeTensor<R>,
            batch_m: usize,
            pre_normed: bool,
            out_stride: usize,
            accum_stride: usize,
            epilogue: GemvEpilogue<'_, R>,
        ) -> Result<()> {
            if !pre_normed {
                launch_rms_norm(x, &self.norm_w, norm_buf, batch_m, self.d_model, 1e-5);
            }
            let d_attn = self.n_heads * self.head_dim;
            let d_kv = self.n_kv_heads * self.head_dim;
            let qkv_stride = d_attn + 2 * d_kv;
            self.qkv_proj.gemm_m_epilogue(
                norm_buf,
                qkv_buf,
                dummy_bias,
                self.d_model,
                qkv_stride,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );
            let has_output_gate = if let Some(ref gp) = self.g_proj {
                gp.gemm_m_epilogue(
                    norm_buf,
                    g_buf,
                    dummy_bias,
                    self.d_model,
                    d_attn,
                    0,
                    batch_m,
                    GemvEpilogue::Store { out_offset: 0 },
                );
                true
            } else {
                false
            };

            state.ensure_capacity(state.seq_len + batch_m);
            let (q_norm_ref, k_norm_ref, has_qk_norm) = match (&self.q_norm_w, &self.k_norm_w) {
                (Some(qw), Some(kw)) => (qw, kw, true),
                _ => (dummy_bias, dummy_bias, false),
            };
            for t in 0..batch_m {
                let pos = state.seq_len;
                if state.f16_state {
                    launch_gqa_qk_norm_rope_cache_f16_offset(
                        qkv_buf,
                        q_norm_ref,
                        k_norm_ref,
                        q_buf,
                        &state.k_cache,
                        &state.v_cache,
                        pos,
                        t * qkv_stride,
                        self.n_heads,
                        self.n_kv_heads,
                        self.head_dim,
                        self.rope_base,
                        has_qk_norm,
                    );
                    state.seq_len += 1;
                    launch_gqa_decode_attn_gated_f16_offset(
                        q_buf,
                        &state.k_cache,
                        &state.v_cache,
                        g_buf,
                        attn_out_buf,
                        state.seq_len,
                        t * d_attn,
                        t * d_attn,
                        self.n_heads,
                        self.n_kv_heads,
                        self.head_dim,
                        has_output_gate,
                    );
                } else {
                    launch_gqa_qk_norm_rope_cache_offset(
                        qkv_buf,
                        q_norm_ref,
                        k_norm_ref,
                        q_buf,
                        &state.k_cache,
                        &state.v_cache,
                        pos,
                        t * qkv_stride,
                        self.n_heads,
                        self.n_kv_heads,
                        self.head_dim,
                        self.rope_base,
                        has_qk_norm,
                    );
                    state.seq_len += 1;
                    launch_gqa_decode_attn_gated_offset(
                        q_buf,
                        &state.k_cache,
                        &state.v_cache,
                        g_buf,
                        attn_out_buf,
                        state.seq_len,
                        t * d_attn,
                        t * d_attn,
                        self.n_heads,
                        self.n_kv_heads,
                        self.head_dim,
                        has_output_gate,
                    );
                }
            }

            self.o_proj.gemm_m_epilogue(
                attn_out_buf,
                out_dst,
                dummy_bias,
                d_attn,
                out_stride,
                accum_stride,
                batch_m,
                epilogue,
            );
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn step_gpu(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuAttentionState<R>,
            norm_buf: &CubeTensor<R>,
            qkv_buf: &CubeTensor<R>,
            q_buf: &CubeTensor<R>,
            g_buf: &CubeTensor<R>,
            attn_out_buf: &CubeTensor<R>,
            _out_buf: &CubeTensor<R>,
            dummy_bias: &CubeTensor<R>,
            out_dst: &CubeTensor<R>,
            return_delta: bool,
        ) -> Result<()> {
            let epilogue = if return_delta {
                GemvEpilogue::Store { out_offset: 0 }
            } else {
                GemvEpilogue::AddResidual {
                    residual: x,
                    out_offset: 0,
                }
            };
            self.step_gpu_epilogue(
                x,
                state,
                norm_buf,
                qkv_buf,
                q_buf,
                g_buf,
                attn_out_buf,
                dummy_bias,
                out_dst,
                false,
                epilogue,
            )
        }
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::CpuAttentionBlock;
    use crate::engine::burn_engine::build_random_safetensors_for_test;
    use crate::engine::burn_engine::quant::BurnWeightStore;
    use crate::engine::config::ModelConfig;

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let scale = a
            .iter()
            .chain(b.iter())
            .map(|v| v.abs())
            .fold(1e-6_f32, f32::max);
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs() / scale)
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn cpu_attention_kv_growth_truncate_rollback_and_return_delta_parity() {
        let mut cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 64,
                "n_layers": 1,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 64,
                "chunk_size": 4,
                "block_mode": "paired",
                "attn_layers": [0],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "rope_base": 1000000.0,
                "n_experts": 2,
                "top_k": 1,
                "n_shared_experts": 0,
                "moe_d_ff": 64
            }"#,
        )
        .unwrap();

        let bytes = build_random_safetensors_for_test(&mut cfg, false, 7373);
        let store = BurnWeightStore::from_bytes(bytes, cfg.quant.clone()).unwrap();
        let block = CpuAttentionBlock::load(&store, "layers.0.mixer", &cfg).unwrap();
        let kv_dim = block.n_kv_heads * block.head_dim;

        let make_x = |t: usize| -> Vec<f32> {
            (0..cfg.d_model)
                .map(|i| (((t * 29 + i * 5 + 1) as f32) * 0.08).sin() * 0.6)
                .collect()
        };

        let mut state = block.init_state();
        for t in 0..3 {
            let y = block.step(&make_x(t), &mut state, false);
            assert!(y.iter().all(|v| v.is_finite()));
        }
        assert_eq!(state.seq_len, 3);
        assert_eq!(state.k_cache.len(), 3 * kv_dim);
        assert_eq!(state.v_cache.len(), 3 * kv_dim);

        let mut ref_state = state.clone();

        // return_delta == true + x matches return_delta == false
        let x_probe = make_x(50);
        let mut st_full = state.clone();
        let mut st_delta = state.clone();
        let y_full = block.step(&x_probe, &mut st_full, false);
        let delta = block.step(&x_probe, &mut st_delta, true);
        let y_recon: Vec<f32> = delta
            .iter()
            .zip(x_probe.iter())
            .map(|(d, x)| d + x)
            .collect();
        assert!(max_rel_err(&y_recon, &y_full) <= 1e-5);

        // Speculatively advance 4 steps then truncate back to prefix length 3
        for t in 3..7 {
            let _ = block.step(&make_x(t), &mut state, false);
        }
        assert_eq!(state.seq_len, 7);
        state.truncate(3);
        assert_eq!(state.seq_len, 3);
        assert_eq!(state.k_cache.len(), 3 * kv_dim);
        assert_eq!(state.v_cache.len(), 3 * kv_dim);

        // Follow-up steps must match unbranched sequential run from prefix
        for t in 10..12 {
            let x = make_x(t);
            let y_trunc = block.step(&x, &mut state, false);
            let y_ref = block.step(&x, &mut ref_state, false);
            assert!(
                max_rel_err(&y_trunc, &y_ref) <= 1e-5,
                "post-truncate attention output diverged at t={t}"
            );
        }
    }
}

#[cfg(all(test, feature = "burn-metal"))]
mod tests {
    use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};

    use super::gpu::{GpuAttentionBlock, GpuAttentionState};
    use super::{BurnAttentionState, CpuAttentionBlock};
    use crate::engine::burn_engine::quant::gpu::{read_f32, upload_f32, zeros_f32, GpuLinear};
    use crate::engine::burn_engine::quant::CpuLinear;

    #[test]
    fn metal_gpu_attention_state_growth_and_truncate_rollback() {
        let dev = WgpuDevice::DefaultDevice;
        let d_model = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 16usize;
        let d_attn = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let rope_base = 1_000_000.0_f64;

        let make_dense = |rows: usize, cols: usize, seed: usize| CpuLinear::Dense {
            weight: (0..rows * cols)
                .map(|i| (((i + seed * 17) as f32) * 0.031).sin() * 0.08)
                .collect(),
            bias: None,
            out_features: rows,
            in_features: cols,
        };
        let cpu_block = CpuAttentionBlock {
            norm_w: vec![1.0_f32; d_model],
            qkv_proj: make_dense(d_attn + 2 * d_kv, d_model, 1),
            q_norm_w: Some(vec![1.0_f32; head_dim]),
            k_norm_w: Some(vec![1.0_f32; head_dim]),
            g_proj: Some(make_dense(d_attn, d_model, 2)),
            o_proj: make_dense(d_model, d_attn, 3),
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
        };
        let gpu_block = GpuAttentionBlock::<WgpuRuntime> {
            norm_w: upload_f32(&cpu_block.norm_w, &dev),
            qkv_proj: GpuLinear::from_cpu(&cpu_block.qkv_proj, &dev),
            q_norm_w: cpu_block.q_norm_w.as_ref().map(|w| upload_f32(w, &dev)),
            k_norm_w: cpu_block.k_norm_w.as_ref().map(|w| upload_f32(w, &dev)),
            g_proj: cpu_block
                .g_proj
                .as_ref()
                .map(|g| GpuLinear::from_cpu(g, &dev)),
            o_proj: GpuLinear::from_cpu(&cpu_block.o_proj, &dev),
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
        };

        // Start with tiny capacity=2 to force multiple capacity doublings (2 -> 4 -> 8 -> 16).
        let mut gpu_state = GpuAttentionState::<WgpuRuntime>::with_capacity(d_kv, 2, &dev);
        let mut cpu_state = BurnAttentionState::empty(d_kv);

        let norm_buf = zeros_f32(d_model, &dev);
        let qkv_buf = zeros_f32(d_attn + 2 * d_kv, &dev);
        let q_buf = zeros_f32(d_attn, &dev);
        let g_buf = zeros_f32(d_attn, &dev);
        let attn_out_buf = zeros_f32(d_attn, &dev);
        let out_buf = zeros_f32(d_model, &dev);
        let out_dst = zeros_f32(d_model, &dev);
        let dummy_bias = zeros_f32(1, &dev);

        let assert_step_eq = |x: &[f32],
                              gpu_st: &mut GpuAttentionState<WgpuRuntime>,
                              cpu_st: &mut BurnAttentionState,
                              label: &str| {
            let x_ct = upload_f32(x, &dev);
            gpu_block
                .step_gpu(
                    &x_ct,
                    gpu_st,
                    &norm_buf,
                    &qkv_buf,
                    &q_buf,
                    &g_buf,
                    &attn_out_buf,
                    &out_buf,
                    &dummy_bias,
                    &out_dst,
                    false,
                )
                .unwrap();
            let got = read_f32(&out_dst, d_model).unwrap();
            let exp = cpu_block.step(x, cpu_st, false);
            let scale = exp.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
            let rel = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0.0_f32, f32::max);
            assert!(rel < 1e-4, "{label}: rel={rel}");
        };

        // 1. Grow across 2 -> 4 -> 8
        for t in 0..6 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 23 + i) as f32) * 0.05).sin() * 0.6)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "growth");
        }
        assert_eq!(gpu_state.seq_len, 6);
        assert_eq!(gpu_state.capacity, 8);

        // 2. Simulate speculative verify_block of 4 tokens (crosses 8 -> 16), then partial accept 2/4
        for t in 6..10 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 41 + i) as f32) * 0.07).cos() * 1.4)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "spec_draft");
        }
        assert_eq!(gpu_state.seq_len, 10);
        assert_eq!(gpu_state.capacity, 16);

        gpu_state.truncate(8);
        cpu_state.truncate(8);
        assert_eq!(gpu_state.seq_len, 8);

        // 3. Verify deep_clone & to_host only preserve [0..8] and subsequent steps see zero stale KV
        let mut cloned = gpu_state.deep_clone();
        let host_snap = gpu_state.to_host().unwrap();
        assert_eq!(host_snap.seq_len, 8);
        assert_eq!(host_snap.k_cache.len(), 8 * d_kv);
        assert_eq!(host_snap.v_cache.len(), 8 * d_kv);

        let mut cpu_clone = cpu_state.clone();
        for t in 0..3 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 59 + i + 100) as f32) * 0.04).sin() * 0.9)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "post_rollback");
            assert_step_eq(&x, &mut cloned, &mut cpu_clone, "post_rollback_clone");
        }
    }

    #[test]
    fn metal_gpu_attention_state_f16_growth_truncate_clone_and_host_roundtrip() {
        let dev = WgpuDevice::DefaultDevice;
        let d_model = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 16usize;
        let d_attn = n_heads * head_dim;
        let d_kv = n_kv_heads * head_dim;
        let rope_base = 1_000_000.0_f64;

        let make_dense = |rows: usize, cols: usize, seed: usize| CpuLinear::Dense {
            weight: (0..rows * cols)
                .map(|i| (((i + seed * 19) as f32) * 0.029).sin() * 0.08)
                .collect(),
            bias: None,
            out_features: rows,
            in_features: cols,
        };
        let cpu_block = CpuAttentionBlock {
            norm_w: vec![1.0_f32; d_model],
            qkv_proj: make_dense(d_attn + 2 * d_kv, d_model, 1),
            q_norm_w: Some(vec![1.0_f32; head_dim]),
            k_norm_w: Some(vec![1.0_f32; head_dim]),
            g_proj: Some(make_dense(d_attn, d_model, 2)),
            o_proj: make_dense(d_model, d_attn, 3),
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
        };
        let gpu_block = GpuAttentionBlock::<WgpuRuntime> {
            norm_w: upload_f32(&cpu_block.norm_w, &dev),
            qkv_proj: GpuLinear::from_cpu(&cpu_block.qkv_proj, &dev),
            q_norm_w: cpu_block.q_norm_w.as_ref().map(|w| upload_f32(w, &dev)),
            k_norm_w: cpu_block.k_norm_w.as_ref().map(|w| upload_f32(w, &dev)),
            g_proj: cpu_block
                .g_proj
                .as_ref()
                .map(|g| GpuLinear::from_cpu(g, &dev)),
            o_proj: GpuLinear::from_cpu(&cpu_block.o_proj, &dev),
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
        };

        // Start with small capacity=4 and f16_state=true to force 4 -> 8 -> 16 doublings.
        let mut gpu_state =
            GpuAttentionState::<WgpuRuntime>::with_capacity_precision(d_kv, 4, true, &dev);
        assert!(gpu_state.f16_state);
        let mut cpu_state = BurnAttentionState::empty(d_kv);

        let norm_buf = zeros_f32(d_model, &dev);
        let qkv_buf = zeros_f32(d_attn + 2 * d_kv, &dev);
        let q_buf = zeros_f32(d_attn, &dev);
        let g_buf = zeros_f32(d_attn, &dev);
        let attn_out_buf = zeros_f32(d_attn, &dev);
        let out_buf = zeros_f32(d_model, &dev);
        let out_dst = zeros_f32(d_model, &dev);
        let dummy_bias = zeros_f32(1, &dev);

        let assert_step_eq = |x: &[f32],
                              gpu_st: &mut GpuAttentionState<WgpuRuntime>,
                              cpu_st: &mut BurnAttentionState,
                              label: &str| {
            let x_ct = upload_f32(x, &dev);
            gpu_block
                .step_gpu(
                    &x_ct,
                    gpu_st,
                    &norm_buf,
                    &qkv_buf,
                    &q_buf,
                    &g_buf,
                    &attn_out_buf,
                    &out_buf,
                    &dummy_bias,
                    &out_dst,
                    false,
                )
                .unwrap();
            let got = read_f32(&out_dst, d_model).unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{label}: non-finite output"
            );
            let exp = cpu_block.step(x, cpu_st, false);
            let scale = exp.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
            let rel = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0.0_f32, f32::max);
            assert!(rel < 5e-3, "{label}: rel={rel}");
        };

        // 1. Grow across 4 -> 8
        for t in 0..6 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 23 + i) as f32) * 0.05).sin() * 0.6)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "f16_growth");
        }
        assert_eq!(gpu_state.seq_len, 6);
        assert_eq!(gpu_state.capacity, 8);
        assert!(gpu_state.f16_state);

        // 2. Grow across 8 -> 16, then truncate back to 8
        for t in 6..10 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 41 + i) as f32) * 0.07).cos() * 1.1)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "f16_spec_draft");
        }
        assert_eq!(gpu_state.seq_len, 10);
        assert_eq!(gpu_state.capacity, 16);
        gpu_state.truncate(8);
        cpu_state.truncate(8);

        // 3. Verify deep_clone and to_host -> from_host_with_precision preserve f16_state and values
        let mut cloned = gpu_state.deep_clone();
        assert!(cloned.f16_state);
        assert_eq!(cloned.seq_len, 8);

        let host_snap = gpu_state.to_host().unwrap();
        assert_eq!(host_snap.seq_len, 8);
        assert_eq!(host_snap.k_cache.len(), 8 * d_kv);
        assert_eq!(host_snap.v_cache.len(), 8 * d_kv);
        let mut reloaded =
            GpuAttentionState::<WgpuRuntime>::from_host_with_precision(&host_snap, true, &dev);
        assert!(reloaded.f16_state);
        assert_eq!(reloaded.seq_len, 8);

        let mut cpu_clone = cpu_state.clone();
        let mut cpu_reload = cpu_state.clone();
        for t in 0..3 {
            let x: Vec<f32> = (0..d_model)
                .map(|i| (((t * 59 + i + 100) as f32) * 0.04).sin() * 0.9)
                .collect();
            assert_step_eq(&x, &mut gpu_state, &mut cpu_state, "f16_post_rollback");
            assert_step_eq(&x, &mut cloned, &mut cpu_clone, "f16_post_rollback_clone");
            assert_step_eq(
                &x,
                &mut reloaded,
                &mut cpu_reload,
                "f16_post_rollback_host_roundtrip",
            );
        }
    }
}
