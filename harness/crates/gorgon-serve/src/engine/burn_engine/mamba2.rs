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
    use gorgon_kernels::common::gpu::{launch_rms_norm, launch_vec_add, launch_vec_slice_copy};
    use gorgon_kernels::mamba2_step::gpu::{launch_conv1d_silu_step, launch_mamba2_ssm_step_gated};

    use super::{BurnMambaReplay, CpuMambaBlock, HostMambaState};
    use crate::engine::burn_engine::quant::gpu::{read_f32, upload_f32, zeros_f32, GpuLinear};
    use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear};
    use crate::engine::config::ModelConfig;
    use crate::error::Result;

    /// Ping-pong GPU-resident Mamba-2 state: zero tensor allocations per `step()`.
    pub struct GpuMambaState<R: CubeRuntime> {
        pub conv_cur: CubeTensor<R>,
        pub conv_alt: CubeTensor<R>,
        pub ssm_cur: CubeTensor<R>,
        pub ssm_alt: CubeTensor<R>,
        pub conv_len: usize,
        pub ssm_len: usize,
    }

    impl<R: CubeRuntime> GpuMambaState<R> {
        pub fn zeros(d_conv: usize, d_inner: usize, d_state: usize, dev: &R::Device) -> Self {
            let conv_len = (d_conv - 1) * d_inner;
            let ssm_len = d_inner * d_state;
            Self {
                conv_cur: zeros_f32(conv_len, dev),
                conv_alt: zeros_f32(conv_len, dev),
                ssm_cur: zeros_f32(ssm_len, dev),
                ssm_alt: zeros_f32(ssm_len, dev),
                conv_len,
                ssm_len,
            }
        }

        pub fn from_host(host: &HostMambaState, dev: &R::Device) -> Self {
            let conv_len = host.conv_state.len();
            let ssm_len = host.ssm_state.len();
            Self {
                conv_cur: if conv_len > 0 {
                    upload_f32(&host.conv_state, dev)
                } else {
                    zeros_f32(1, dev)
                },
                conv_alt: zeros_f32(conv_len, dev),
                ssm_cur: upload_f32(&host.ssm_state, dev),
                ssm_alt: zeros_f32(ssm_len, dev),
                conv_len,
                ssm_len,
            }
        }

        pub fn to_host(&self) -> Result<HostMambaState> {
            let conv_state = if self.conv_len > 0 {
                read_f32(&self.conv_cur, self.conv_len)?
            } else {
                Vec::new()
            };
            let ssm_state = read_f32(&self.ssm_cur, self.ssm_len)?;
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
            let ssm_cur = zeros_f32(self.ssm_len, dev);
            launch_vec_slice_copy(&self.ssm_cur, &ssm_cur, 0, self.ssm_len);
            Self {
                conv_cur,
                conv_alt: zeros_f32(self.conv_len, dev),
                ssm_cur,
                ssm_alt: zeros_f32(self.ssm_len, dev),
                conv_len: self.conv_len,
                ssm_len: self.ssm_len,
            }
        }
    }

    /// Reusable GPU scratch buffers for zero-allocation Mamba-2 `M=1` step.
    pub struct MambaGpuScratch<R: CubeRuntime> {
        pub norm_buf: CubeTensor<R>,
        pub in_proj_buf: CubeTensor<R>,
        pub x_main_buf: CubeTensor<R>,
        pub z_buf: CubeTensor<R>,
        pub xc_buf: CubeTensor<R>,
        pub x_proj_buf: CubeTensor<R>,
        pub dt_pre_buf: CubeTensor<R>,
        pub b_buf: CubeTensor<R>,
        pub c_buf: CubeTensor<R>,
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

        /// Zero-host-sync, zero-allocation `M=1` Mamba-2 step on GPU.
        /// Writes output (or delta when `return_delta == true`) into `out_dst`.
        pub fn step_gpu(
            &self,
            x: &CubeTensor<R>,
            state: &mut GpuMambaState<R>,
            scratch: &MambaGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            return_delta: bool,
        ) {
            launch_rms_norm(x, &self.norm_w, &scratch.norm_buf, 1, self.d_model, 1e-5);
            self.in_proj
                .gemv(&scratch.norm_buf, &scratch.in_proj_buf, &scratch.dummy_bias);
            launch_vec_slice_copy(&scratch.in_proj_buf, &scratch.x_main_buf, 0, self.d_inner);
            launch_vec_slice_copy(
                &scratch.in_proj_buf,
                &scratch.z_buf,
                self.d_inner,
                self.d_inner,
            );

            launch_conv1d_silu_step(
                &scratch.x_main_buf,
                &state.conv_cur,
                &self.conv_w,
                &self.conv_b,
                &scratch.xc_buf,
                &state.conv_alt,
                self.d_inner,
                self.d_conv,
            );
            std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);

            self.x_proj
                .gemv(&scratch.xc_buf, &scratch.x_proj_buf, &scratch.dummy_bias);
            launch_vec_slice_copy(&scratch.x_proj_buf, &scratch.dt_pre_buf, 0, self.dt_rank);
            launch_vec_slice_copy(
                &scratch.x_proj_buf,
                &scratch.b_buf,
                self.dt_rank,
                self.d_state,
            );
            launch_vec_slice_copy(
                &scratch.x_proj_buf,
                &scratch.c_buf,
                self.dt_rank + self.d_state,
                self.d_state,
            );
            self.dt_proj.gemv(
                &scratch.dt_pre_buf,
                &scratch.dt_raw_buf,
                &scratch.dummy_bias,
            );

            launch_mamba2_ssm_step_gated(
                &scratch.xc_buf,
                &scratch.z_buf,
                &scratch.dt_raw_buf,
                &scratch.b_buf,
                &scratch.c_buf,
                &self.a_log,
                &self.d_skip,
                &state.ssm_cur,
                &scratch.y_buf,
                &state.ssm_alt,
                self.n_heads,
                self.head_dim,
                self.d_state,
                self.long_ctx_factor,
            );
            std::mem::swap(&mut state.ssm_cur, &mut state.ssm_alt);

            if return_delta {
                self.out_proj
                    .gemv(&scratch.y_buf, out_dst, &scratch.dummy_bias);
            } else {
                self.out_proj
                    .gemv(&scratch.y_buf, &scratch.out_buf, &scratch.dummy_bias);
                launch_vec_add(x, &scratch.out_buf, out_dst, self.d_model);
            }
        }
    }
}
