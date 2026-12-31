//! Mamba-2 / SSD selective state space mixer for `BurnGorgonEngine` (CPU + zero-host-sync GPU).

use gorgon_kernels::common::rms_norm_cpu;
use gorgon_kernels::mamba2_step::{conv1d_silu_step_cpu, mamba2_ssm_step_gated_cpu};

use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear};
use crate::engine::config::ModelConfig;
use crate::error::Result;

/// Host-side fp32 recurrent state for one Mamba-2 layer (also used in immutable snapshots).
#[derive(Debug, Clone)]
pub struct HostMambaState {
    /// `[(d_conv - 1) * d_inner]` row-major `[lag_slot, channel]`.
    pub conv_state: Vec<f32>,
    /// `[n_heads * head_dim * d_state]` row-major `[h, p, n]`.
    pub ssm_state: Vec<f32>,
}

/// Lightweight ReplaySSM buffer captured during `verify_block` (`M = K + 1` tokens).
#[derive(Debug, Clone)]
pub struct BurnMambaReplay {
    pub pre_state: HostMambaState,
    pub x_main_seq: Vec<Vec<f32>>,
    pub xc_seq: Vec<Vec<f32>>,
}

/// Portable CPU Mamba-2 block using `gorgon-kernels` CPU primitives.
#[derive(Debug, Clone)]
pub struct CpuMambaBlock {
    pub norm_w: Vec<f32>,
    pub in_proj: CpuLinear,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub x_proj: CpuLinear,
    pub dt_proj: CpuLinear,
    pub a_log: Vec<f32>,
    pub d_skip: Vec<f32>,
    pub out_proj: CpuLinear,
    pub d_model: usize,
    pub d_inner: usize,
    pub d_conv: usize,
    pub d_state: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub dt_rank: usize,
    pub long_ctx_factor: f32,
}

impl CpuMambaBlock {
    pub fn load(store: &BurnWeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let norm_w = store.get_f32_vec(&format!("{prefix}.norm.weight"))?.0;
        let in_proj = store.get_linear_cpu(&format!("{prefix}.in_proj"), false)?;
        let conv_w = store.get_conv1d_weight(
            &format!("{prefix}.conv.weight"),
            config.d_inner(),
            config.d_conv,
        )?;
        let conv_b = store.get_f32_vec(&format!("{prefix}.conv.bias"))?.0;
        let x_proj = store.get_linear_cpu(&format!("{prefix}.ssm.x_proj"), false)?;
        let dt_proj = store.get_linear_cpu(&format!("{prefix}.ssm.dt_proj"), true)?;
        let a_log = store.get_f32_vec(&format!("{prefix}.ssm.A_log"))?.0;
        let d_skip = store.get_f32_vec(&format!("{prefix}.ssm.D"))?.0;
        let out_proj = store.get_linear_cpu(&format!("{prefix}.out_proj"), false)?;

        Ok(Self {
            norm_w,
            in_proj,
            conv_w,
            conv_b,
            x_proj,
            dt_proj,
            a_log,
            d_skip,
            out_proj,
            d_model: config.d_model,
            d_inner: config.d_inner(),
            d_conv: config.d_conv,
            d_state: config.d_state,
            n_heads: config.n_heads(),
            head_dim: config.head_dim,
            dt_rank: config.dt_rank_resolved(),
            long_ctx_factor: config.long_ctx_factor as f32,
        })
    }

    pub fn init_state(&self) -> HostMambaState {
        HostMambaState {
            conv_state: vec![0.0_f32; (self.d_conv - 1) * self.d_inner],
            ssm_state: vec![0.0_f32; self.d_inner * self.d_state],
        }
    }

    /// Single-token Mamba-2 step on CPU, optionally returning `(x_main, xc)` for ReplaySSM.
    pub fn step_with_trace(
        &self,
        x: &[f32],
        state: &mut HostMambaState,
        return_delta: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let xn = rms_norm_cpu(x, &self.norm_w, 1, self.d_model, 1e-5);
        let xz = self.in_proj.gemv(&xn);
        let x_main = &xz[..self.d_inner];
        let z = &xz[self.d_inner..2 * self.d_inner];

        let (xc, next_conv) = conv1d_silu_step_cpu(
            x_main,
            &state.conv_state,
            &self.conv_w,
            &self.conv_b,
            self.d_inner,
            self.d_conv,
        );
        let proj = self.x_proj.gemv(&xc);
        let dt_pre = &proj[..self.dt_rank];
        let b_vec = &proj[self.dt_rank..self.dt_rank + self.d_state];
        let c_vec = &proj[self.dt_rank + self.d_state..self.dt_rank + 2 * self.d_state];
        let dt_raw = self.dt_proj.gemv(dt_pre);

        let (y, next_ssm) = mamba2_ssm_step_gated_cpu(
            &xc,
            z,
            &dt_raw,
            b_vec,
            c_vec,
            &self.a_log,
            &self.d_skip,
            &state.ssm_state,
            self.n_heads,
            self.head_dim,
            self.d_state,
            self.long_ctx_factor,
        );
        state.conv_state = next_conv;
        state.ssm_state = next_ssm;

        let mut delta = self.out_proj.gemv(&y);
        if !return_delta {
            for (d, &xv) in delta.iter_mut().zip(x.iter()) {
                *d += xv;
            }
        }
        (delta, x_main.to_vec(), xc)
    }

    pub fn step(&self, x: &[f32], state: &mut HostMambaState, return_delta: bool) -> Vec<f32> {
        self.step_with_trace(x, state, return_delta).0
    }

    /// ReplaySSM rollback: reconstruct exact `(conv_state, ssm_state)` after `accepted` tokens.
    pub fn rollback_state(&self, replay: &BurnMambaReplay, accepted: usize) -> HostMambaState {
        let mut st = replay.pre_state.clone();
        if accepted == 0 {
            return st;
        }
        let hist = self.d_conv - 1;
        if hist > 0 {
            let mut next_conv = st.conv_state.clone();
            for xm in replay.x_main_seq.iter().take(accepted) {
                for tap in 0..hist.saturating_sub(1) {
                    let dst_start = tap * self.d_inner;
                    let src_start = (tap + 1) * self.d_inner;
                    next_conv.copy_within(src_start..src_start + self.d_inner, dst_start);
                }
                next_conv[(hist - 1) * self.d_inner..hist * self.d_inner].copy_from_slice(xm);
            }
            st.conv_state = next_conv;
        }
        let zeros_z = vec![0.0_f32; self.d_inner];
        for xc in replay.xc_seq.iter().take(accepted) {
            let proj = self.x_proj.gemv(xc);
            let dt_pre = &proj[..self.dt_rank];
            let b_vec = &proj[self.dt_rank..self.dt_rank + self.d_state];
            let c_vec = &proj[self.dt_rank + self.d_state..self.dt_rank + 2 * self.d_state];
            let dt_raw = self.dt_proj.gemv(dt_pre);
            let (_, next_ssm) = mamba2_ssm_step_gated_cpu(
                xc,
                &zeros_z,
                &dt_raw,
                b_vec,
                c_vec,
                &self.a_log,
                &self.d_skip,
                &st.ssm_state,
                self.n_heads,
                self.head_dim,
                self.d_state,
                self.long_ctx_factor,
            );
            st.ssm_state = next_ssm;
        }
        st
    }
}

#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use gorgon_kernels::common::gpu::{
        launch_rms_norm, launch_vec_slice_copy, launch_vec_slice_copy_u32,
    };
    use gorgon_kernels::mamba2_step::gpu::{
        launch_conv1d_silu_step, launch_conv1d_silu_step_offset,
        launch_mamba2_dt_ssm_step_gated_f16_offset, launch_mamba2_dt_ssm_step_gated_offset,
        launch_mamba2_ssm_step_gated, launch_mamba2_ssm_step_gated_f16_offset,
        launch_mamba2_ssm_step_gated_offset,
    };
    use gorgon_kernels::w4_gemv::gpu::launch_w4_in_proj_conv1d_silu;

    use super::{BurnMambaReplay, CpuMambaBlock, HostMambaState};
    use crate::engine::burn_engine::quant::gpu::{
        read_f16_packed_as_f32, read_f32, upload_f32, upload_f32_as_f16_packed, zeros_f16_packed,
        zeros_f32, GemvEpilogue, GpuLinear,
    };
    use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear};
    use crate::engine::config::ModelConfig;
    use crate::error::{Result, ServeError};

    /// Ping-pong GPU-resident Mamba-2 state: zero tensor allocations per `step()`.
    pub struct GpuMambaState<R: CubeRuntime> {
        pub conv_cur: CubeTensor<R>,
        pub conv_alt: CubeTensor<R>,
        pub ssm_cur: CubeTensor<R>,
        pub ssm_alt: CubeTensor<R>,
        pub conv_len: usize,
        pub ssm_len: usize,
        pub f16_state: bool,
    }

    impl<R: CubeRuntime> GpuMambaState<R> {
        pub fn zeros(d_conv: usize, d_inner: usize, d_state: usize, dev: &R::Device) -> Self {
            Self::zeros_with_precision(d_conv, d_inner, d_state, false, dev)
        }

        pub fn zeros_with_precision(
            d_conv: usize,
            d_inner: usize,
            d_state: usize,
            f16_state: bool,
            dev: &R::Device,
        ) -> Self {
            let conv_len = (d_conv - 1) * d_inner;
            let ssm_len = d_inner * d_state;
            let use_f16 = f16_state && d_state.is_multiple_of(2);
            let (ssm_cur, ssm_alt) = if use_f16 {
                (
                    zeros_f16_packed(ssm_len, dev),
                    zeros_f16_packed(ssm_len, dev),
                )
            } else {
                (zeros_f32(ssm_len, dev), zeros_f32(ssm_len, dev))
            };
            Self {
                conv_cur: zeros_f32(conv_len, dev),
                conv_alt: zeros_f32(conv_len, dev),
                ssm_cur,
                ssm_alt,
                conv_len,
                ssm_len,
                f16_state: use_f16,
            }
        }

        pub fn from_host(host: &HostMambaState, dev: &R::Device) -> Self {
            Self::from_host_with_precision(host, false, dev)
        }

        pub fn from_host_with_precision(
            host: &HostMambaState,
            f16_state: bool,
            dev: &R::Device,
        ) -> Self {
            let conv_len = host.conv_state.len();
            let ssm_len = host.ssm_state.len();
            let use_f16 = f16_state && ssm_len.is_multiple_of(2);
            let (ssm_cur, ssm_alt) = if use_f16 {
                (
                    upload_f32_as_f16_packed(&host.ssm_state, dev),
                    zeros_f16_packed(ssm_len, dev),
                )
            } else {
                (upload_f32(&host.ssm_state, dev), zeros_f32(ssm_len, dev))
            };
            Self {
                conv_cur: if conv_len > 0 {
                    upload_f32(&host.conv_state, dev)
                } else {
                    zeros_f32(1, dev)
                },
                conv_alt: zeros_f32(conv_len, dev),
                ssm_cur,
                ssm_alt,
                conv_len,
                ssm_len,
                f16_state: use_f16,
            }
        }

        pub fn to_host(&self) -> Result<HostMambaState> {
            let conv_state = if self.conv_len > 0 {
                read_f32(&self.conv_cur, self.conv_len)?
            } else {
                Vec::new()
            };
            let ssm_state = if self.f16_state {
                read_f16_packed_as_f32(&self.ssm_cur, self.ssm_len)?
            } else {
                read_f32(&self.ssm_cur, self.ssm_len)?
            };
            Ok(HostMambaState {
                conv_state,
                ssm_state,
            })
        }

        /// Deep-copy GPU state buffers into fresh non-aliased GPU handles.
        pub fn deep_clone(&self) -> Self {
            let dev = &self.ssm_cur.device;
            let conv_cur = zeros_f32(self.conv_len, dev);
            if self.conv_len > 0 {
                launch_vec_slice_copy(&self.conv_cur, &conv_cur, 0, self.conv_len);
            }
            let (ssm_cur, ssm_alt) = if self.f16_state {
                let sc = zeros_f16_packed(self.ssm_len, dev);
                launch_vec_slice_copy_u32(&self.ssm_cur, &sc, 0, self.ssm_len / 2);
                (sc, zeros_f16_packed(self.ssm_len, dev))
            } else {
                let sc = zeros_f32(self.ssm_len, dev);
                launch_vec_slice_copy(&self.ssm_cur, &sc, 0, self.ssm_len);
                (sc, zeros_f32(self.ssm_len, dev))
            };
            Self {
                conv_cur,
                conv_alt: zeros_f32(self.conv_len, dev),
                ssm_cur,
                ssm_alt,
                conv_len: self.conv_len,
                ssm_len: self.ssm_len,
                f16_state: self.f16_state,
            }
        }
    }

    /// GPU-resident ReplaySSM buffer for one Mamba-2 layer (ZERO GPU->CPU state snapshots).
    pub struct GpuMambaReplay<R: CubeRuntime> {
        pub pre_conv_state: CubeTensor<R>,
        pub pre_ssm_state: CubeTensor<R>,
        pub x_main_buf: CubeTensor<R>,
        pub xc_buf: CubeTensor<R>,
        pub d_inner: usize,
        pub len: usize,
        pub cap: usize,
        pub conv_len: usize,
        pub ssm_len: usize,
        pub f16_state: bool,
    }

    impl<R: CubeRuntime> Clone for GpuMambaReplay<R> {
        fn clone(&self) -> Self {
            Self {
                pre_conv_state: self.pre_conv_state.clone(),
                pre_ssm_state: self.pre_ssm_state.clone(),
                x_main_buf: self.x_main_buf.clone(),
                xc_buf: self.xc_buf.clone(),
                d_inner: self.d_inner,
                len: self.len,
                cap: self.cap,
                conv_len: self.conv_len,
                ssm_len: self.ssm_len,
                f16_state: self.f16_state,
            }
        }
    }

    impl<R: CubeRuntime> GpuMambaReplay<R> {
        pub fn capture_pre_state(st: &GpuMambaState<R>, d_inner: usize, max_tokens: usize) -> Self {
            let dev = &st.ssm_cur.device;
            let cap = max_tokens.max(1);
            let pre_conv_state = zeros_f32(st.conv_len, dev);
            if st.conv_len > 0 {
                launch_vec_slice_copy(&st.conv_cur, &pre_conv_state, 0, st.conv_len);
            }
            let pre_ssm_state = if st.f16_state {
                let ps = zeros_f16_packed(st.ssm_len, dev);
                launch_vec_slice_copy_u32(&st.ssm_cur, &ps, 0, st.ssm_len / 2);
                ps
            } else {
                let ps = zeros_f32(st.ssm_len, dev);
                launch_vec_slice_copy(&st.ssm_cur, &ps, 0, st.ssm_len);
                ps
            };
            Self {
                pre_conv_state,
                pre_ssm_state,
                x_main_buf: zeros_f32(cap * d_inner, dev),
                xc_buf: zeros_f32(cap * d_inner, dev),
                d_inner,
                len: 0,
                cap,
                conv_len: st.conv_len,
                ssm_len: st.ssm_len,
                f16_state: st.f16_state,
            }
        }

        pub fn push_step_offset(
            &mut self,
            in_proj_buf: &CubeTensor<R>,
            in_proj_offset: usize,
            xc_buf: &CubeTensor<R>,
            xc_offset: usize,
            d_inner: usize,
            scratch_tmp: &CubeTensor<R>,
        ) {
            assert!(
                self.len < self.cap,
                "GpuMambaReplay capacity overflow: len={} >= cap={}",
                self.len,
                self.cap
            );
            let dst_off = self.len * d_inner;
            if in_proj_offset == 0 {
                gorgon_kernels::common::gpu::launch_vec_copy_to_offset(
                    in_proj_buf,
                    &self.x_main_buf,
                    dst_off,
                    d_inner,
                );
            } else {
                launch_vec_slice_copy(in_proj_buf, scratch_tmp, in_proj_offset, d_inner);
                gorgon_kernels::common::gpu::launch_vec_copy_to_offset(
                    scratch_tmp,
                    &self.x_main_buf,
                    dst_off,
                    d_inner,
                );
            }
            if xc_offset == 0 {
                gorgon_kernels::common::gpu::launch_vec_copy_to_offset(
                    xc_buf,
                    &self.xc_buf,
                    dst_off,
                    d_inner,
                );
            } else {
                launch_vec_slice_copy(xc_buf, scratch_tmp, xc_offset, d_inner);
                gorgon_kernels::common::gpu::launch_vec_copy_to_offset(
                    scratch_tmp,
                    &self.xc_buf,
                    dst_off,
                    d_inner,
                );
            }
            self.len += 1;
        }

        pub fn push_step(
            &mut self,
            in_proj_buf: &CubeTensor<R>,
            xc_buf: &CubeTensor<R>,
            d_inner: usize,
            scratch_tmp: &CubeTensor<R>,
        ) {
            self.push_step_offset(in_proj_buf, 0, xc_buf, 0, d_inner, scratch_tmp);
        }
    }

    /// Reusable GPU scratch buffers for zero-allocation Mamba-2 `M=1` step.
    pub struct MambaGpuScratch<R: CubeRuntime> {
        pub norm_buf: CubeTensor<R>,
        pub in_proj_buf: CubeTensor<R>,
        pub xc_buf: CubeTensor<R>,
        pub x_proj_buf: CubeTensor<R>,
        pub dt_raw_buf: CubeTensor<R>,
        pub y_buf: CubeTensor<R>,
        pub out_buf: CubeTensor<R>,
        pub dummy_bias: CubeTensor<R>,
    }

    /// GPU-resident Mamba-2 block executing `M=1` step with ZERO mid-layer host syncs.
    pub struct GpuMambaBlock<R: CubeRuntime> {
        pub norm_w: CubeTensor<R>,
        pub in_proj: GpuLinear<R>,
        pub conv_w: CubeTensor<R>,
        pub conv_b: CubeTensor<R>,
        pub x_proj: GpuLinear<R>,
        pub dt_proj: GpuLinear<R>,
        pub a_log: CubeTensor<R>,
        pub d_skip: CubeTensor<R>,
        pub out_proj: GpuLinear<R>,
        pub d_model: usize,
        pub d_inner: usize,
        pub d_conv: usize,
        pub d_state: usize,
        pub n_heads: usize,
        pub head_dim: usize,
        pub dt_rank: usize,
        pub long_ctx_factor: f32,
        /// Retained CPU copy of tiny `x_proj` / `dt_proj` / `a_log` / `d_skip` for fast ReplaySSM rollback.
        pub cpu_rollback_helper: CpuMambaRollbackHelper,
    }

    pub struct CpuMambaRollbackHelper {
        pub x_proj: CpuLinear,
        pub dt_proj: CpuLinear,
        pub a_log: Vec<f32>,
        pub d_skip: Vec<f32>,
        pub d_inner: usize,
        pub d_conv: usize,
        pub d_state: usize,
        pub n_heads: usize,
        pub head_dim: usize,
        pub dt_rank: usize,
        pub long_ctx_factor: f32,
    }

    impl CpuMambaRollbackHelper {
        pub fn rollback_state(&self, replay: &BurnMambaReplay, accepted: usize) -> HostMambaState {
            let mut st = replay.pre_state.clone();
            if accepted == 0 {
                return st;
            }
            let hist = self.d_conv - 1;
            if hist > 0 {
                let mut next_conv = st.conv_state.clone();
                for xm in replay.x_main_seq.iter().take(accepted) {
                    for tap in 0..hist.saturating_sub(1) {
                        let dst_start = tap * self.d_inner;
                        let src_start = (tap + 1) * self.d_inner;
                        next_conv.copy_within(src_start..src_start + self.d_inner, dst_start);
                    }
                    next_conv[(hist - 1) * self.d_inner..hist * self.d_inner].copy_from_slice(xm);
                }
                st.conv_state = next_conv;
            }
            let zeros_z = vec![0.0_f32; self.d_inner];
            for xc in replay.xc_seq.iter().take(accepted) {
                let proj = self.x_proj.gemv(xc);
                let dt_pre = &proj[..self.dt_rank];
                let b_vec = &proj[self.dt_rank..self.dt_rank + self.d_state];
                let c_vec = &proj[self.dt_rank + self.d_state..self.dt_rank + 2 * self.d_state];
                let dt_raw = self.dt_proj.gemv(dt_pre);
                let (_, next_ssm) = gorgon_kernels::mamba2_step::mamba2_ssm_step_gated_cpu(
                    xc,
                    &zeros_z,
                    &dt_raw,
                    b_vec,
                    c_vec,
                    &self.a_log,
                    &self.d_skip,
                    &st.ssm_state,
                    self.n_heads,
                    self.head_dim,
                    self.d_state,
                    self.long_ctx_factor,
                );
                st.ssm_state = next_ssm;
            }
            st
        }
    }

    impl<R: CubeRuntime> GpuMambaBlock<R> {
        pub fn load(
            store: &BurnWeightStore,
            prefix: &str,
            config: &ModelConfig,
            dev: &R::Device,
        ) -> Result<Self> {
            let cpu = CpuMambaBlock::load(store, prefix, config)?;
            let norm_w = upload_f32(&cpu.norm_w, dev);
            let in_proj = GpuLinear::from_cpu(&cpu.in_proj, dev);
            let conv_w = upload_f32(&cpu.conv_w, dev);
            let conv_b = upload_f32(&cpu.conv_b, dev);
            let x_proj_gpu = GpuLinear::from_cpu(&cpu.x_proj, dev);
            let dt_proj_gpu = GpuLinear::from_cpu(&cpu.dt_proj, dev);
            let a_log = upload_f32(&cpu.a_log, dev);
            let d_skip = upload_f32(&cpu.d_skip, dev);
            let out_proj = GpuLinear::from_cpu(&cpu.out_proj, dev);
            let cpu_rollback_helper = CpuMambaRollbackHelper {
                x_proj: cpu.x_proj,
                dt_proj: cpu.dt_proj,
                a_log: cpu.a_log,
                d_skip: cpu.d_skip,
                d_inner: cpu.d_inner,
                d_conv: cpu.d_conv,
                d_state: cpu.d_state,
                n_heads: cpu.n_heads,
                head_dim: cpu.head_dim,
                dt_rank: cpu.dt_rank,
                long_ctx_factor: cpu.long_ctx_factor,
            };
            Ok(Self {
                norm_w,
                in_proj,
                conv_w,
                conv_b,
                x_proj: x_proj_gpu,
                dt_proj: dt_proj_gpu,
                a_log,
                d_skip,
                out_proj,
                d_model: cpu.d_model,
                d_inner: cpu.d_inner,
                d_conv: cpu.d_conv,
                d_state: cpu.d_state,
                n_heads: cpu.n_heads,
                head_dim: cpu.head_dim,
                dt_rank: cpu.dt_rank,
                long_ctx_factor: cpu.long_ctx_factor,
                cpu_rollback_helper,
            })
        }

        /// Zero-host-sync, zero-allocation `M=1` Mamba-2 step on GPU with fused epilogue and
        /// optional pre-normalized input (`pre_normed == true` reuses `scratch.norm_buf`).
        /// When `record_x_main` is `true` (ReplaySSM capture), uses unfused `in_proj` + `conv1d`
        /// so `scratch.in_proj_buf[0..d_inner]` holds `x_main`.
        #[allow(clippy::too_many_arguments)]
        pub fn step_gpu_epilogue(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuMambaState<R>,
            scratch: &MambaGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            pre_normed: bool,
            record_x_main: bool,
            epilogue: GemvEpilogue<'_, R>,
        ) {
            if !pre_normed {
                launch_rms_norm(x, &self.norm_w, &scratch.norm_buf, 1, self.d_model, 1e-5);
            }
            if !record_x_main {
                if let GpuLinear::W4G64 {
                    ref packed,
                    ref sb_packed,
                    bias: None,
                    ..
                } = self.in_proj
                {
                    launch_w4_in_proj_conv1d_silu(
                        &scratch.norm_buf,
                        packed,
                        sb_packed,
                        &state.conv_cur,
                        &self.conv_w,
                        &self.conv_b,
                        &scratch.xc_buf,
                        &state.conv_alt,
                        &scratch.in_proj_buf,
                        self.d_inner,
                        self.d_model,
                        self.d_conv,
                    );
                } else {
                    self.in_proj
                        .gemv(&scratch.norm_buf, &scratch.in_proj_buf, &scratch.dummy_bias);
                    launch_conv1d_silu_step(
                        &scratch.in_proj_buf,
                        &state.conv_cur,
                        &self.conv_w,
                        &self.conv_b,
                        &scratch.xc_buf,
                        &state.conv_alt,
                        self.d_inner,
                        self.d_conv,
                    );
                }
            } else {
                self.in_proj
                    .gemv(&scratch.norm_buf, &scratch.in_proj_buf, &scratch.dummy_bias);
                launch_conv1d_silu_step(
                    &scratch.in_proj_buf,
                    &state.conv_cur,
                    &self.conv_w,
                    &self.conv_b,
                    &scratch.xc_buf,
                    &state.conv_alt,
                    self.d_inner,
                    self.d_conv,
                );
            }
            std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);

            self.x_proj
                .gemv(&scratch.xc_buf, &scratch.x_proj_buf, &scratch.dummy_bias);
            if let GpuLinear::Dense {
                ref weight,
                ref bias,
                ..
            } = self.dt_proj
            {
                if self.d_state.is_multiple_of(4) && self.dt_rank.is_multiple_of(4) {
                    let (dt_b_ct, has_dt_bias) = match bias {
                        Some(b) => (b, true),
                        None => (&scratch.dummy_bias, false),
                    };
                    if state.f16_state {
                        launch_mamba2_dt_ssm_step_gated_f16_offset(
                            &scratch.xc_buf,
                            &scratch.in_proj_buf,
                            &scratch.x_proj_buf,
                            weight,
                            dt_b_ct,
                            &self.a_log,
                            &self.d_skip,
                            &state.ssm_cur,
                            &scratch.y_buf,
                            &state.ssm_alt,
                            0,
                            self.d_inner,
                            0,
                            self.dt_rank,
                            self.dt_rank + self.d_state,
                            0,
                            self.n_heads,
                            self.head_dim,
                            self.d_state,
                            self.dt_rank,
                            has_dt_bias,
                            self.long_ctx_factor,
                        );
                    } else {
                        launch_mamba2_dt_ssm_step_gated_offset(
                            &scratch.xc_buf,
                            &scratch.in_proj_buf,
                            &scratch.x_proj_buf,
                            weight,
                            dt_b_ct,
                            &self.a_log,
                            &self.d_skip,
                            &state.ssm_cur,
                            &scratch.y_buf,
                            &state.ssm_alt,
                            0,
                            self.d_inner,
                            0,
                            self.dt_rank,
                            self.dt_rank + self.d_state,
                            0,
                            self.n_heads,
                            self.head_dim,
                            self.d_state,
                            self.dt_rank,
                            has_dt_bias,
                            self.long_ctx_factor,
                        );
                    }
                } else {
                    self.dt_proj.gemv(
                        &scratch.x_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.dummy_bias,
                    );
                    if state.f16_state {
                        launch_mamba2_ssm_step_gated_f16_offset(
                            &scratch.xc_buf,
                            &scratch.in_proj_buf,
                            &scratch.dt_raw_buf,
                            &scratch.x_proj_buf,
                            &self.a_log,
                            &self.d_skip,
                            &state.ssm_cur,
                            &scratch.y_buf,
                            &state.ssm_alt,
                            0,
                            self.d_inner,
                            0,
                            self.dt_rank,
                            self.dt_rank + self.d_state,
                            0,
                            self.n_heads,
                            self.head_dim,
                            self.d_state,
                            self.long_ctx_factor,
                        );
                    } else {
                        launch_mamba2_ssm_step_gated(
                            &scratch.xc_buf,
                            &scratch.in_proj_buf,
                            &scratch.dt_raw_buf,
                            &scratch.x_proj_buf,
                            &self.a_log,
                            &self.d_skip,
                            &state.ssm_cur,
                            &scratch.y_buf,
                            &state.ssm_alt,
                            self.n_heads,
                            self.head_dim,
                            self.d_state,
                            self.d_inner,
                            self.dt_rank,
                            self.dt_rank + self.d_state,
                            self.long_ctx_factor,
                        );
                    }
                }
            } else {
                self.dt_proj.gemv(
                    &scratch.x_proj_buf,
                    &scratch.dt_raw_buf,
                    &scratch.dummy_bias,
                );
                if state.f16_state {
                    launch_mamba2_ssm_step_gated_f16_offset(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        0,
                        self.d_inner,
                        0,
                        self.dt_rank,
                        self.dt_rank + self.d_state,
                        0,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.long_ctx_factor,
                    );
                } else {
                    launch_mamba2_ssm_step_gated(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.d_inner,
                        self.dt_rank,
                        self.dt_rank + self.d_state,
                        self.long_ctx_factor,
                    );
                }
            }
            std::mem::swap(&mut state.ssm_cur, &mut state.ssm_alt);

            self.out_proj
                .gemv_epilogue(&scratch.y_buf, out_dst, &scratch.dummy_bias, epilogue);
        }

        /// Batched `M`-token (`batch_m in 2..=4`) Mamba-2 GPU forward: reads `in_proj`, `x_proj`,
        /// `dt_proj`, and `out_proj` weights ONCE across all `M` tokens and runs `M` tiny
        /// coalesced conv1d + SSM steps in sequence.
        #[allow(clippy::too_many_arguments)]
        pub fn step_batch_m_gpu(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuMambaState<R>,
            scratch: &MambaGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            batch_m: usize,
            pre_normed: bool,
            out_stride: usize,
            accum_stride: usize,
            epilogue: GemvEpilogue<'_, R>,
            mut replay: Option<&mut GpuMambaReplay<R>>,
        ) {
            if !pre_normed {
                launch_rms_norm(
                    x,
                    &self.norm_w,
                    &scratch.norm_buf,
                    batch_m,
                    self.d_model,
                    1e-5,
                );
            }
            let in_proj_stride = 2 * self.d_inner;
            self.in_proj.gemm_m_epilogue(
                &scratch.norm_buf,
                &scratch.in_proj_buf,
                &scratch.dummy_bias,
                self.d_model,
                in_proj_stride,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );

            for t in 0..batch_m {
                launch_conv1d_silu_step_offset(
                    &scratch.in_proj_buf,
                    &state.conv_cur,
                    &self.conv_w,
                    &self.conv_b,
                    &scratch.xc_buf,
                    &state.conv_alt,
                    t * in_proj_stride,
                    t * self.d_inner,
                    self.d_inner,
                    self.d_conv,
                );
                std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);
                if let Some(ref mut rep) = replay {
                    rep.push_step_offset(
                        &scratch.in_proj_buf,
                        t * in_proj_stride,
                        &scratch.xc_buf,
                        t * self.d_inner,
                        self.d_inner,
                        &scratch.y_buf,
                    );
                }
            }

            let xp_stride = self.dt_rank + 2 * self.d_state;
            self.x_proj.gemm_m_epilogue(
                &scratch.xc_buf,
                &scratch.x_proj_buf,
                &scratch.dummy_bias,
                self.d_inner,
                xp_stride,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );
            self.dt_proj.gemm_m_epilogue(
                &scratch.x_proj_buf,
                &scratch.dt_raw_buf,
                &scratch.dummy_bias,
                xp_stride,
                self.n_heads,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );

            for t in 0..batch_m {
                if state.f16_state {
                    launch_mamba2_ssm_step_gated_f16_offset(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        t * self.d_inner,
                        t * in_proj_stride + self.d_inner,
                        t * self.n_heads,
                        t * xp_stride + self.dt_rank,
                        t * xp_stride + self.dt_rank + self.d_state,
                        t * self.d_inner,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.long_ctx_factor,
                    );
                } else {
                    launch_mamba2_ssm_step_gated_offset(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        t * self.d_inner,
                        t * in_proj_stride + self.d_inner,
                        t * self.n_heads,
                        t * xp_stride + self.dt_rank,
                        t * xp_stride + self.dt_rank + self.d_state,
                        t * self.d_inner,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.long_ctx_factor,
                    );
                }
                std::mem::swap(&mut state.ssm_cur, &mut state.ssm_alt);
            }

            self.out_proj.gemm_m_epilogue(
                &scratch.y_buf,
                out_dst,
                &scratch.dummy_bias,
                self.d_inner,
                out_stride,
                accum_stride,
                batch_m,
                epilogue,
            );
        }

        /// GPU-resident ReplaySSM rollback: reconstruct exact `(conv_cur, ssm_cur)` after
        /// `accepted` tokens with ZERO host syncs and ZERO GPU<->CPU transfers.
        pub fn rollback_state_gpu(
            &self,
            state: &mut GpuMambaState<R>,
            replay: &GpuMambaReplay<R>,
            accepted: usize,
            scratch: &MambaGpuScratch<R>,
        ) -> Result<()> {
            if state.f16_state != replay.f16_state {
                return Err(ServeError::State(format!(
                    "rollback_state_gpu precision mismatch: state.f16_state={} != replay.f16_state={}",
                    state.f16_state, replay.f16_state
                )));
            }
            if replay.conv_len > 0 {
                launch_vec_slice_copy(&replay.pre_conv_state, &state.conv_cur, 0, replay.conv_len);
            }
            if state.f16_state {
                launch_vec_slice_copy_u32(
                    &replay.pre_ssm_state,
                    &state.ssm_cur,
                    0,
                    replay.ssm_len / 2,
                );
            } else {
                launch_vec_slice_copy(&replay.pre_ssm_state, &state.ssm_cur, 0, replay.ssm_len);
            }
            if accepted == 0 {
                return Ok(());
            }
            for t in 0..accepted {
                let t_off = t * self.d_inner;
                if replay.conv_len > 0 {
                    launch_conv1d_silu_step_offset(
                        &replay.x_main_buf,
                        &state.conv_cur,
                        &self.conv_w,
                        &self.conv_b,
                        &scratch.xc_buf,
                        &state.conv_alt,
                        t_off,
                        0,
                        self.d_inner,
                        self.d_conv,
                    );
                    std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);
                }
                launch_vec_slice_copy(&replay.xc_buf, &scratch.xc_buf, t_off, self.d_inner);
                self.x_proj
                    .gemv(&scratch.xc_buf, &scratch.x_proj_buf, &scratch.dummy_bias);
                self.dt_proj.gemv(
                    &scratch.x_proj_buf,
                    &scratch.dt_raw_buf,
                    &scratch.dummy_bias,
                );
                if state.f16_state {
                    launch_mamba2_ssm_step_gated_f16_offset(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        0,
                        self.d_inner,
                        0,
                        self.dt_rank,
                        self.dt_rank + self.d_state,
                        0,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.long_ctx_factor,
                    );
                } else {
                    launch_mamba2_ssm_step_gated(
                        &scratch.xc_buf,
                        &scratch.in_proj_buf,
                        &scratch.dt_raw_buf,
                        &scratch.x_proj_buf,
                        &self.a_log,
                        &self.d_skip,
                        &state.ssm_cur,
                        &scratch.y_buf,
                        &state.ssm_alt,
                        self.n_heads,
                        self.head_dim,
                        self.d_state,
                        self.d_inner,
                        self.dt_rank,
                        self.dt_rank + self.d_state,
                        self.long_ctx_factor,
                    );
                }
                std::mem::swap(&mut state.ssm_cur, &mut state.ssm_alt);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BurnMambaReplay, CpuMambaBlock};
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

    fn toy_mamba_config() -> ModelConfig {
        serde_json::from_str(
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
                "n_experts": 2,
                "top_k": 1,
                "n_shared_experts": 0,
                "moe_d_ff": 64
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn cpu_mamba2_step_with_trace_rollback_and_return_delta_parity() {
        for quantize_w4 in [false, true] {
            let mut cfg = toy_mamba_config();
            let bytes = build_random_safetensors_for_test(&mut cfg, quantize_w4, 4242);
            let store = BurnWeightStore::from_bytes(bytes, cfg.quant.clone()).unwrap();
            let block = CpuMambaBlock::load(&store, "layers.0.mixer", &cfg).unwrap();

            let make_x = |t: usize| -> Vec<f32> {
                (0..cfg.d_model)
                    .map(|i| (((t * 17 + i * 3 + 1) as f32) * 0.07).sin() * 0.5)
                    .collect()
            };

            let mut base_state = block.init_state();
            for t in 0..2 {
                let _ = block.step(&make_x(t), &mut base_state, false);
            }

            // return_delta == true + x matches return_delta == false
            let x_probe = make_x(99);
            let mut st_full = base_state.clone();
            let mut st_delta = base_state.clone();
            let y_full = block.step(&x_probe, &mut st_full, false);
            let delta = block.step(&x_probe, &mut st_delta, true);
            let y_reconstructed: Vec<f32> = delta
                .iter()
                .zip(x_probe.iter())
                .map(|(d, x)| d + x)
                .collect();
            assert!(
                max_rel_err(&y_reconstructed, &y_full) <= 1e-5,
                "return_delta mismatch (w4={quantize_w4})"
            );

            // Capture M=4 ReplaySSM trace from base_state
            let seq_xs: Vec<Vec<f32>> = (2..6).map(make_x).collect();
            let pre_state = base_state.clone();
            let mut trace_state = base_state.clone();
            let mut x_main_seq = Vec::with_capacity(seq_xs.len());
            let mut xc_seq = Vec::with_capacity(seq_xs.len());
            for x in &seq_xs {
                let (_, xm, xc) = block.step_with_trace(x, &mut trace_state, false);
                x_main_seq.push(xm);
                xc_seq.push(xc);
            }
            let replay = BurnMambaReplay {
                pre_state,
                x_main_seq,
                xc_seq,
            };

            // Verify rollback_state for accepted = 0, 2, M
            let follow_x = make_x(20);
            for accepted in [0usize, 2, seq_xs.len()] {
                let mut rolled = block.rollback_state(&replay, accepted);
                let mut seq_ref = base_state.clone();
                for x in seq_xs.iter().take(accepted) {
                    let _ = block.step(x, &mut seq_ref, false);
                }

                assert!(
                    max_rel_err(&rolled.conv_state, &seq_ref.conv_state) <= 1e-5,
                    "conv_state rollback mismatch at accepted={accepted} (w4={quantize_w4})"
                );
                assert!(
                    max_rel_err(&rolled.ssm_state, &seq_ref.ssm_state) <= 1e-5,
                    "ssm_state rollback mismatch at accepted={accepted} (w4={quantize_w4})"
                );

                let y_rolled = block.step(&follow_x, &mut rolled, false);
                let y_ref = block.step(&follow_x, &mut seq_ref, false);
                assert!(
                    max_rel_err(&y_rolled, &y_ref) <= 1e-5,
                    "post-rollback step mismatch at accepted={accepted} (w4={quantize_w4})"
                );
            }
        }
    }
}
