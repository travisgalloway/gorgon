//! Engram conditional N-gram memory for `BurnGorgonEngine` (SplitMix64 + INT8/fp32 tables).

use gorgon_kernels::common::rms_norm_cpu;
use gorgon_kernels::mamba2_step::conv1d_silu_step_cpu;

use crate::engine::burn_engine::quant::{BurnWeightStore, CpuLinear, EngramTable};
use crate::engine::config::ModelConfig;
use crate::error::Result;

/// Fixed SplitMix64 seed (`"GORGON_E"` in ASCII) matching `src/model/engram.py`.
pub const ENGRAM_HASH_SEED: u64 = 0x474F_5247_4F4E_5F45;

#[inline]
fn splitmix64_next(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (s, z)
}

/// Deterministic odd `u64` hash multipliers of shape `(n_heads, max_order)`
/// bit-identical to `src/model/engram.py::engram_hash_multipliers`.
pub fn engram_hash_multipliers(n_heads: usize, max_order: usize) -> Vec<Vec<u64>> {
    let mut state = ENGRAM_HASH_SEED;
    let mut out = vec![vec![0u64; max_order]; n_heads];
    for row in &mut out {
        for cell in row.iter_mut() {
            let (next_state, val) = splitmix64_next(state);
            state = next_state;
            *cell = val | 1;
        }
    }
    out
}

/// Compute Engram table indices `(n_tables, tokens.len())` for a sequence with optional
/// prior token history `(max_order - 1)` and return `(indices, new_history)`.
///
/// Bit-identical to `src/model/engram.py::compute_engram_indices_np` and
/// `compute_engram_step_indices_np`.
pub fn compute_engram_indices(
    tokens: &[u32],
    history: &[u32],
    orders: &[usize],
    n_heads: usize,
    table_size: usize,
) -> (Vec<Vec<usize>>, Vec<u32>) {
    let max_order = orders.iter().copied().max().unwrap_or(2);
    let hist_len = max_order.saturating_sub(1);
    let mult = engram_hash_multipliers(n_heads, max_order);
    let p = table_size as u64;

    // Build combined buffer: [history (padded left with 0 to hist_len), tokens]
    let mut full = Vec::with_capacity(hist_len + tokens.len());
    if history.len() < hist_len {
        full.resize(hist_len - history.len(), 0u32);
        full.extend_from_slice(history);
    } else {
        full.extend_from_slice(&history[history.len() - hist_len..]);
    }
    full.extend_from_slice(tokens);

    let l = tokens.len();
    let n_tables = orders.len() * n_heads;
    let mut out = vec![vec![0usize; l]; n_tables];

    let mut t_idx = 0;
    for &order in orders {
        for mult_k in mult.iter().take(n_heads) {
            for (pos, slot) in out[t_idx].iter_mut().enumerate() {
                let cur_idx = hist_len + pos;
                let mut acc = (full[cur_idx] as u64).wrapping_mul(mult_k[0]);
                for (m, &mul) in mult_k.iter().enumerate().take(order).skip(1) {
                    let lag_tok = full[cur_idx - m] as u64;
                    acc ^= lag_tok.wrapping_mul(mul);
                }
                *slot = (acc % p) as usize;
            }
            t_idx += 1;
        }
    }

    let new_history = full[full.len() - hist_len..].to_vec();
    (out, new_history)
}

#[derive(Debug, Clone)]
pub struct BurnEngramState {
    pub conv_state: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct BurnEngramReplay {
    pub pre_conv_state: Option<Vec<f32>>,
    pub un_seq: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct CpuEngramBlock {
    pub tables: Vec<EngramTable>,
    pub w_k: CpuLinear,
    pub w_v: CpuLinear,
    pub norm_h_w: Vec<f32>,
    pub norm_k_w: Vec<f32>,
    pub norm_u_w: Option<Vec<f32>>,
    pub conv_w: Option<Vec<f32>>,
    pub conv_b: Option<Vec<f32>>,
    pub conv_width: usize,
    pub d_model: usize,
    pub head_dim: usize,
    pub inv_sqrt_d: f32,
}

impl CpuEngramBlock {
    pub fn load(store: &BurnWeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let n_tables = config.engram_n_tables();
        let mut tables = Vec::with_capacity(n_tables);
        for t in 0..n_tables {
            tables.push(store.get_engram_table(&format!("{prefix}.engram_tables.{t}"))?);
        }
        let w_k = store.get_linear_cpu(&format!("{prefix}.w_k"), false)?;
        let w_v = store.get_linear_cpu(&format!("{prefix}.w_v"), false)?;
        let norm_h_w = store.get_f32_vec(&format!("{prefix}.norm_h.weight"))?.0;
        let norm_k_w = store.get_f32_vec(&format!("{prefix}.norm_k.weight"))?.0;
        let conv_width = config.engram_conv_width;
        let (norm_u_w, conv_w, conv_b) = if conv_width > 0 {
            (
                Some(store.get_f32_vec(&format!("{prefix}.norm_u.weight"))?.0),
                Some(store.get_conv1d_weight(
                    &format!("{prefix}.conv.weight"),
                    config.d_model,
                    conv_width,
                )?),
                Some(store.get_f32_vec(&format!("{prefix}.conv.bias"))?.0),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            tables,
            w_k,
            w_v,
            norm_h_w,
            norm_k_w,
            norm_u_w,
            conv_w,
            conv_b,
            conv_width,
            d_model: config.d_model,
            head_dim: config.engram_head_dim,
            inv_sqrt_d: (1.0_f64 / (config.d_model as f64).sqrt()) as f32,
        })
    }

    pub fn init_state(&self) -> BurnEngramState {
        if self.conv_width == 0 {
            return BurnEngramState { conv_state: None };
        }
        BurnEngramState {
            conv_state: Some(vec![0.0_f32; (self.conv_width - 1) * self.d_model]),
        }
    }

    pub fn gather_single(&self, indices: &[usize]) -> Result<Vec<f32>> {
        let mut e = Vec::with_capacity(self.tables.len() * self.head_dim);
        for (t, table) in self.tables.iter().enumerate() {
            let row = table.gather_rows_f32(&[indices[t]])?;
            e.extend_from_slice(&row);
        }
        Ok(e)
    }

    /// Single-token Engram step, returning `(output_or_delta, optional_un_for_replay)`.
    pub fn step_with_trace(
        &self,
        h: &[f32],
        indices: &[usize],
        state: &mut BurnEngramState,
        return_delta: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let e = self.gather_single(indices)?;
        let k = self.w_k.gemv(&e);
        let v = self.w_v.gemv(&e);
        let nh = rms_norm_cpu(h, &self.norm_h_w, 1, self.d_model, 1e-5);
        let nk = rms_norm_cpu(&k, &self.norm_k_w, 1, self.d_model, 1e-5);
        let mut dot = 0.0_f32;
        for d in 0..self.d_model {
            dot += nh[d] * nk[d];
        }
        let alpha = 1.0_f32 / (1.0_f32 + (-(dot * self.inv_sqrt_d)).exp());
        let mut u: Vec<f32> = v.iter().map(|&vv| alpha * vv).collect();

        let un_trace = if self.conv_width > 0 {
            let un = rms_norm_cpu(
                &u,
                self.norm_u_w.as_ref().expect("norm_u_w"),
                1,
                self.d_model,
                1e-5,
            );
            let prev_conv = state.conv_state.as_ref().expect("engram conv_state");
            let (uc_silu, next_conv) = conv1d_silu_step_cpu(
                &un,
                prev_conv,
                self.conv_w.as_ref().expect("conv_w"),
                self.conv_b.as_ref().expect("conv_b"),
                self.d_model,
                self.conv_width,
            );
            state.conv_state = Some(next_conv);
            for (uv, &ucv) in u.iter_mut().zip(uc_silu.iter()) {
                *uv += ucv;
            }
            Some(un)
        } else {
            None
        };

        if !return_delta {
            for (dv, &hv) in u.iter_mut().zip(h.iter()) {
                *dv += hv;
            }
        }
        Ok((u, un_trace))
    }

    pub fn rollback_state(&self, replay: &BurnEngramReplay, accepted: usize) -> BurnEngramState {
        if self.conv_width == 0 {
            return BurnEngramState { conv_state: None };
        }
        let hist = self.conv_width - 1;
        let mut conv = replay
            .pre_conv_state
            .clone()
            .unwrap_or_else(|| vec![0.0_f32; hist * self.d_model]);
        if hist > 0 {
            for un in replay.un_seq.iter().take(accepted) {
                for tap in 0..hist.saturating_sub(1) {
                    let dst = tap * self.d_model;
                    let src = (tap + 1) * self.d_model;
                    conv.copy_within(src..src + self.d_model, dst);
                }
                conv[(hist - 1) * self.d_model..hist * self.d_model].copy_from_slice(un);
            }
        }
        BurnEngramState {
            conv_state: Some(conv),
        }
    }
}

#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use gorgon_kernels::common::gpu::{
        launch_engram_gate, launch_rms_norm, launch_vec_add, launch_vec_slice_copy,
    };
    use gorgon_kernels::mamba2_step::gpu::launch_conv1d_silu_step;

    use super::{BurnEngramReplay, BurnEngramState, CpuEngramBlock};
    use crate::engine::burn_engine::quant::gpu::{read_f32, upload_f32, zeros_f32, GpuLinear};
    use crate::engine::burn_engine::quant::{BurnWeightStore, EngramTable};
    use crate::engine::config::ModelConfig;
    use crate::error::Result;

    /// Ping-pong GPU-resident Engram depthwise conv1d state (zero allocations per `step()`).
    pub struct GpuEngramState<R: CubeRuntime> {
        pub conv_cur: Option<CubeTensor<R>>,
        pub conv_alt: Option<CubeTensor<R>>,
        pub conv_len: usize,
    }

    impl<R: CubeRuntime> GpuEngramState<R> {
        pub fn zeros(conv_width: usize, d_model: usize, dev: &R::Device) -> Self {
            if conv_width == 0 {
                return Self {
                    conv_cur: None,
                    conv_alt: None,
                    conv_len: 0,
                };
            }
            let conv_len = (conv_width - 1) * d_model;
            Self {
                conv_cur: Some(zeros_f32(conv_len, dev)),
                conv_alt: Some(zeros_f32(conv_len, dev)),
                conv_len,
            }
        }

        pub fn from_host(host: &BurnEngramState, dev: &R::Device) -> Self {
            match &host.conv_state {
                None => Self {
                    conv_cur: None,
                    conv_alt: None,
                    conv_len: 0,
                },
                Some(v) => {
                    let conv_len = v.len();
                    Self {
                        conv_cur: Some(if conv_len > 0 {
                            upload_f32(v, dev)
                        } else {
                            zeros_f32(1, dev)
                        }),
                        conv_alt: Some(zeros_f32(conv_len, dev)),
                        conv_len,
                    }
                }
            }
        }

        pub fn to_host(&self) -> Result<BurnEngramState> {
            let conv_state = match &self.conv_cur {
                None => None,
                Some(cur) => {
                    if self.conv_len > 0 {
                        Some(read_f32(cur, self.conv_len)?)
                    } else {
                        Some(Vec::new())
                    }
                }
            };
            Ok(BurnEngramState { conv_state })
        }

        /// Deep-copy GPU conv state into fresh non-aliased GPU handles.
        pub fn deep_clone(&self) -> Self {
            match &self.conv_cur {
                None => Self {
                    conv_cur: None,
                    conv_alt: None,
                    conv_len: 0,
                },
                Some(cur) => {
                    let dev = &cur.device;
                    let next_cur = zeros_f32(self.conv_len, dev);
                    if self.conv_len > 0 {
                        launch_vec_slice_copy(cur, &next_cur, 0, self.conv_len);
                    }
                    Self {
                        conv_cur: Some(next_cur),
                        conv_alt: Some(zeros_f32(self.conv_len, dev)),
                        conv_len: self.conv_len,
                    }
                }
            }
        }
    }

    /// GPU-resident ReplaySSM buffer for one Engram layer (ZERO GPU->CPU state snapshots).
    pub struct GpuEngramReplay<R: CubeRuntime> {
        pub pre_conv_state: Option<CubeTensor<R>>,
        pub un_seq: Vec<CubeTensor<R>>,
        pub conv_len: usize,
    }

    impl<R: CubeRuntime> Clone for GpuEngramReplay<R> {
        fn clone(&self) -> Self {
            Self {
                pre_conv_state: self.pre_conv_state.clone(),
                un_seq: self.un_seq.clone(),
                conv_len: self.conv_len,
            }
        }
    }

    impl<R: CubeRuntime> GpuEngramReplay<R> {
        pub fn capture_pre_state(st: &GpuEngramState<R>) -> Self {
            let pre_conv_state = st.conv_cur.as_ref().map(|cur| {
                let dst = zeros_f32(st.conv_len, &cur.device);
                if st.conv_len > 0 {
                    launch_vec_slice_copy(cur, &dst, 0, st.conv_len);
                }
                dst
            });
            Self {
                pre_conv_state,
                un_seq: Vec::new(),
                conv_len: st.conv_len,
            }
        }

        pub fn push_un(&mut self, un_buf: &CubeTensor<R>, d_model: usize) {
            let dst = zeros_f32(d_model, &un_buf.device);
            launch_vec_slice_copy(un_buf, &dst, 0, d_model);
            self.un_seq.push(dst);
        }
    }

    /// Reusable GPU scratch buffers for zero-allocation Engram `M=1` step.
    pub struct EngramGpuScratch<R: CubeRuntime> {
        pub k_buf: CubeTensor<R>,
        pub v_buf: CubeTensor<R>,
        pub u_buf: CubeTensor<R>,
        pub un_buf: CubeTensor<R>,
        pub uc_buf: CubeTensor<R>,
        pub dummy_bias: CubeTensor<R>,
    }

    /// GPU-accelerated Engram block: CPU INT8 table gather (token-only) + 100% GPU projections,
    /// scalar gating, causal depthwise conv1d + SiLU, and residual add (ZERO `read_f32` calls).
    pub struct GpuEngramBlock<R: CubeRuntime> {
        pub tables: Vec<EngramTable>,
        pub w_k: GpuLinear<R>,
        pub w_v: GpuLinear<R>,
        pub norm_h_w: CubeTensor<R>,
        pub norm_k_w: CubeTensor<R>,
        pub norm_u_w: Option<CubeTensor<R>>,
        pub conv_w: Option<CubeTensor<R>>,
        pub conv_b: Option<CubeTensor<R>>,
        pub conv_width: usize,
        pub d_model: usize,
        pub head_dim: usize,
        pub inv_sqrt_d: f32,
    }

    impl<R: CubeRuntime> GpuEngramBlock<R> {
        pub fn load(
            store: &BurnWeightStore,
            prefix: &str,
            config: &ModelConfig,
            dev: &R::Device,
        ) -> Result<Self> {
            let cpu = CpuEngramBlock::load(store, prefix, config)?;
            Ok(Self {
                tables: cpu.tables,
                w_k: GpuLinear::from_cpu(&cpu.w_k, dev),
                w_v: GpuLinear::from_cpu(&cpu.w_v, dev),
                norm_h_w: upload_f32(&cpu.norm_h_w, dev),
                norm_k_w: upload_f32(&cpu.norm_k_w, dev),
                norm_u_w: cpu.norm_u_w.as_ref().map(|w| upload_f32(w, dev)),
                conv_w: cpu.conv_w.as_ref().map(|w| upload_f32(w, dev)),
                conv_b: cpu.conv_b.as_ref().map(|b| upload_f32(b, dev)),
                conv_width: cpu.conv_width,
                d_model: cpu.d_model,
                head_dim: cpu.head_dim,
                inv_sqrt_d: cpu.inv_sqrt_d,
            })
        }

        pub fn gather_single(&self, indices: &[usize]) -> Result<Vec<f32>> {
            let mut e = Vec::with_capacity(self.tables.len() * self.head_dim);
            for (t, table) in self.tables.iter().enumerate() {
                let row = table.gather_rows_f32(&[indices[t]])?;
                e.extend_from_slice(&row);
            }
            Ok(e)
        }

        /// Zero-flush GPU Engram step: uploads tiny token-only `e_vec` without reading `h_ct`,
        /// executes `w_k`, `w_v`, scalar gate, optional conv1d+SiLU, and writes `out_dst`.
        #[allow(clippy::too_many_arguments)]
        pub fn step_gpu(
            &self,
            h_ct: &CubeTensor<R>,
            indices: &[usize],
            state: &mut GpuEngramState<R>,
            scratch: &EngramGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            return_delta: bool,
        ) -> Result<()> {
            let e = self.gather_single(indices)?;
            let e_ct = upload_f32(&e, &h_ct.device);
            self.w_k.gemv(&e_ct, &scratch.k_buf, &scratch.dummy_bias);
            self.w_v.gemv(&e_ct, &scratch.v_buf, &scratch.dummy_bias);

            launch_engram_gate(
                h_ct,
                &scratch.k_buf,
                &scratch.v_buf,
                &self.norm_h_w,
                &self.norm_k_w,
                &scratch.u_buf,
                self.inv_sqrt_d,
                self.d_model,
            );

            if self.conv_width > 0 {
                let norm_u_w = self.norm_u_w.as_ref().expect("norm_u_w");
                let conv_w = self.conv_w.as_ref().expect("conv_w");
                let conv_b = self.conv_b.as_ref().expect("conv_b");
                launch_rms_norm(
                    &scratch.u_buf,
                    norm_u_w,
                    &scratch.un_buf,
                    1,
                    self.d_model,
                    1e-5,
                );
                {
                    let conv_cur = state.conv_cur.as_ref().expect("engram conv_cur");
                    let conv_alt = state.conv_alt.as_ref().expect("engram conv_alt");
                    launch_conv1d_silu_step(
                        &scratch.un_buf,
                        conv_cur,
                        conv_w,
                        conv_b,
                        &scratch.uc_buf,
                        conv_alt,
                        self.d_model,
                        self.conv_width,
                    );
                }
                std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);

                if return_delta {
                    launch_vec_add(&scratch.u_buf, &scratch.uc_buf, out_dst, self.d_model);
                } else {
                    launch_vec_add(
                        &scratch.u_buf,
                        &scratch.uc_buf,
                        &scratch.k_buf,
                        self.d_model,
                    );
                    launch_vec_add(&scratch.k_buf, h_ct, out_dst, self.d_model);
                }
            } else if return_delta {
                launch_vec_slice_copy(&scratch.u_buf, out_dst, 0, self.d_model);
            } else {
                launch_vec_add(&scratch.u_buf, h_ct, out_dst, self.d_model);
            }
            Ok(())
        }

        /// GPU-resident ReplaySSM rollback for Engram conv1d state (ZERO host syncs).
        pub fn rollback_state_gpu(
            &self,
            state: &mut GpuEngramState<R>,
            replay: &GpuEngramReplay<R>,
            accepted: usize,
            scratch: &EngramGpuScratch<R>,
        ) {
            if self.conv_width == 0 || replay.conv_len == 0 {
                return;
            }
            if let (Some(pre), Some(cur)) = (&replay.pre_conv_state, &state.conv_cur) {
                launch_vec_slice_copy(pre, cur, 0, replay.conv_len);
            }
            if accepted == 0 {
                return;
            }
            let conv_w = self.conv_w.as_ref().expect("conv_w");
            let conv_b = self.conv_b.as_ref().expect("conv_b");
            for un in replay.un_seq.iter().take(accepted) {
                {
                    let conv_cur = state.conv_cur.as_ref().expect("engram conv_cur");
                    let conv_alt = state.conv_alt.as_ref().expect("engram conv_alt");
                    launch_conv1d_silu_step(
                        un,
                        conv_cur,
                        conv_w,
                        conv_b,
                        &scratch.uc_buf,
                        conv_alt,
                        self.d_model,
                        self.conv_width,
                    );
                }
                std::mem::swap(&mut state.conv_cur, &mut state.conv_alt);
            }
        }

        pub fn rollback_state(
            &self,
            replay: &BurnEngramReplay,
            accepted: usize,
        ) -> BurnEngramState {
            if self.conv_width == 0 {
                return BurnEngramState { conv_state: None };
            }
            let hist = self.conv_width - 1;
            let mut conv = replay
                .pre_conv_state
                .clone()
                .unwrap_or_else(|| vec![0.0_f32; hist * self.d_model]);
            if hist > 0 {
                for un in replay.un_seq.iter().take(accepted) {
                    for tap in 0..hist.saturating_sub(1) {
                        let dst = tap * self.d_model;
                        let src = (tap + 1) * self.d_model;
                        conv.copy_within(src..src + self.d_model, dst);
                    }
                    conv[(hist - 1) * self.d_model..hist * self.d_model].copy_from_slice(un);
                }
            }
            BurnEngramState {
                conv_state: Some(conv),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_engram_indices_match_step_by_step() {
        let orders = [2usize, 3];
        let n_heads = 4;
        let table_size = 127;
        let tokens = [11u32, 42, 7, 99, 13, 255];

        let (seq_idx, seq_hist) =
            compute_engram_indices(&tokens, &[], &orders, n_heads, table_size);
        let mut hist = vec![0u32; 2];
        for (pos, &tok) in tokens.iter().enumerate() {
            let (step_idx, next_hist) =
                compute_engram_indices(&[tok], &hist, &orders, n_heads, table_size);
            hist = next_hist;
            for t in 0..seq_idx.len() {
                assert_eq!(
                    seq_idx[t][pos], step_idx[t][0],
                    "table {t} pos {pos} mismatch"
                );
            }
        }
        assert_eq!(seq_hist, hist);
    }

    #[test]
    fn splitmix64_engram_handles_edge_tokens_and_len_one() {
        let orders = [2usize, 3];
        let n_heads = 4;
        let table_size = 127;
        let vocab_max = 65535u32;

        // Single-token sequences at bounds 0 and vocab_size - 1
        for tok in [0u32, vocab_max] {
            let (idx, hist) = compute_engram_indices(&[tok], &[], &orders, n_heads, table_size);
            assert_eq!(idx.len(), orders.len() * n_heads);
            assert_eq!(hist, vec![0, tok]);
            for table_idx in &idx {
                assert_eq!(table_idx.len(), 1);
                assert!(table_idx[0] < table_size);
            }
        }

        // Edge-token sequence prefill == step parity
        let edge_tokens = [0u32, vocab_max, 0, vocab_max, 1, 0];
        let (seq_idx, seq_hist) =
            compute_engram_indices(&edge_tokens, &[], &orders, n_heads, table_size);
        let mut hist = vec![0u32; 2];
        for (pos, &tok) in edge_tokens.iter().enumerate() {
            let (step_idx, next_hist) =
                compute_engram_indices(&[tok], &hist, &orders, n_heads, table_size);
            hist = next_hist;
            for t in 0..seq_idx.len() {
                assert_eq!(seq_idx[t][pos], step_idx[t][0]);
            }
        }
        assert_eq!(seq_hist, hist);
    }
}
