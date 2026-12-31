//! Fused Mamba-2 `M=1` recurrent decode kernels (`conv1d_silu_step` + `mamba2_ssm_step_gated`).

/// Portable CPU reference for causal depthwise 1D conv single-token step + SiLU.
///
/// - `x_main`: `[d_inner]`
/// - `conv_state`: `[(d_conv - 1) * d_inner]` (row-major `[lag_slot, channel]`, oldest at slot `0`)
/// - `conv_w`: `[d_inner * d_conv]` (row-major `[channel, tap]`, tap `d_conv - 1` multiplies `x_main`)
/// - `conv_b`: `[d_inner]`
///
/// Returns `(xc_out: [d_inner], next_conv_state: [(d_conv - 1) * d_inner])`.
pub fn conv1d_silu_step_cpu(
    x_main: &[f32],
    conv_state: &[f32],
    conv_w: &[f32],
    conv_b: &[f32],
    d_inner: usize,
    d_conv: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hist = d_conv - 1;
    assert_eq!(x_main.len(), d_inner);
    assert_eq!(conv_state.len(), hist * d_inner);
    assert_eq!(conv_w.len(), d_inner * d_conv);
    assert_eq!(conv_b.len(), d_inner);

    let mut xc = vec![0.0_f32; d_inner];
    let mut next_state = vec![0.0_f32; hist * d_inner];

    for c in 0..d_inner {
        let mut acc = conv_b[c];
        for tap in 0..hist {
            acc += conv_state[tap * d_inner + c] * conv_w[c * d_conv + tap];
        }
        acc += x_main[c] * conv_w[c * d_conv + hist];
        let sig = 1.0_f32 / (1.0_f32 + (-acc).exp());
        xc[c] = acc * sig;

        // Shift conv_state left by 1 and append x_main at the newest slot
        for tap in 0..hist.saturating_sub(1) {
            next_state[tap * d_inner + c] = conv_state[(tap + 1) * d_inner + c];
        }
        if hist > 0 {
            next_state[(hist - 1) * d_inner + c] = x_main[c];
        }
    }
    (xc, next_state)
}

/// Portable CPU reference for fused Mamba-2 `M=1` SSM state update + `D` skip + `SiLU(z)` gate.
///
/// - `xc`: `[n_heads * head_dim]`
/// - `z`: `[n_heads * head_dim]` (pre-SiLU output gate branch from `in_proj`)
/// - `dt_raw`: `[n_heads]` (pre-softplus output of `dt_proj`)
/// - `b_vec`: `[d_state]`
/// - `c_vec`: `[d_state]`
/// - `a_log`: `[n_heads]`
/// - `d_skip`: `[n_heads]`
/// - `ssm_state`: `[n_heads * head_dim * d_state]`
///
/// Returns `(y_gated: [n_heads * head_dim], next_ssm_state: [n_heads * head_dim * d_state])`.
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssm_step_gated_cpu(
    xc: &[f32],
    z: &[f32],
    dt_raw: &[f32],
    b_vec: &[f32],
    c_vec: &[f32],
    a_log: &[f32],
    d_skip: &[f32],
    ssm_state: &[f32],
    n_heads: usize,
    head_dim: usize,
    d_state: usize,
    long_ctx_factor: f32,
) -> (Vec<f32>, Vec<f32>) {
    let d_inner = n_heads * head_dim;
    assert_eq!(xc.len(), d_inner);
    assert_eq!(z.len(), d_inner);
    assert_eq!(dt_raw.len(), n_heads);
    assert_eq!(b_vec.len(), d_state);
    assert_eq!(c_vec.len(), d_state);
    assert_eq!(a_log.len(), n_heads);
    assert_eq!(d_skip.len(), n_heads);
    assert_eq!(ssm_state.len(), d_inner * d_state);

    let mut y_out = vec![0.0_f32; d_inner];
    let mut next_state = vec![0.0_f32; d_inner * d_state];

    for h in 0..n_heads {
        let dr = dt_raw[h];
        // Numerically stable softplus(dr)
        let sp = if dr > 20.0 {
            dr
        } else {
            (1.0_f32 + dr.exp()).ln()
        };
        let delta = sp / long_ctx_factor;
        let da = (-a_log[h].exp() * delta).exp();
        let d_h = d_skip[h];

        for p in 0..head_dim {
            let hp = h * head_dim + p;
            let xh = xc[hp];
            let dx = xh * delta;
            let s_base = hp * d_state;
            let mut y_ssm = 0.0_f32;
            for n in 0..d_state {
                let h_new = ssm_state[s_base + n] * da + dx * b_vec[n];
                next_state[s_base + n] = h_new;
                y_ssm += h_new * c_vec[n];
            }
            let y_un = y_ssm + xh * d_h;
            let zv = z[hp];
            let z_gate = zv / (1.0_f32 + (-zv).exp());
            y_out[hp] = y_un * z_gate;
        }
    }
    (y_out, next_state)
}

#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use cubecl::prelude::*;

    /// Single-launch causal depthwise 1D conv step + SiLU + conv_state shift (`M=1`, with
    /// runtime `x_offset` and `xc_offset` for zero-copy batched `verify_block` / prefill).
    #[cube(launch)]
    pub fn conv1d_silu_step_kernel(
        x_main: &Tensor<f32>,
        conv_state: &Tensor<f32>,
        conv_w: &Tensor<f32>,
        conv_b: &Tensor<f32>,
        xc_out: &mut Tensor<f32>,
        next_conv_state: &mut Tensor<f32>,
        x_offset: u32,
        xc_offset: u32,
        #[comptime] d_inner: u32,
        #[comptime] d_conv: u32,
    ) {
        let c = ABSOLUTE_POS;
        let d_u = d_inner as usize;
        if c >= d_u {
            terminate!();
        }
        let k_u = d_conv as usize;
        let hist = k_u - 1usize;
        let x_val = x_main[(x_offset as usize) + c];

        let mut acc = conv_b[c];
        let w_base = c * k_u;
        #[unroll]
        for tap in 0..hist {
            acc += conv_state[tap * d_u + c] * conv_w[w_base + tap];
        }
        acc += x_val * conv_w[w_base + hist];

        let sig = 1.0_f32 / (1.0_f32 + f32::exp(-acc));
        xc_out[(xc_offset as usize) + c] = acc * sig;

        #[unroll]
        for tap in 0..hist {
            if tap + 1usize < hist {
                next_conv_state[tap * d_u + c] = conv_state[(tap + 1usize) * d_u + c];
            } else {
                next_conv_state[tap * d_u + c] = x_val;
            }
        }
    }

    /// Single-launch coalesced Mamba-2 `M=1` SSM state recurrence + `D` skip + `SiLU(z)` gate.
    ///
    /// Uses `CubeDim::new_2d(32, 4)` (4 `(h, p)` channels per workgroup, 32 threads per channel
    /// striding along `d_state`) so `ssm_state[hp * d_state + n]` reads/writes are 100% coalesced
    /// across SIMD lanes and reduced via `plane_sum`. Runtime offsets (`xc_offset`, `z_offset`,
    /// `dt_offset`, `b_offset`, `c_offset`, `y_offset`) support zero-copy batched `M <= 4` runs.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_ssm_step_gated_kernel(
        xc: &Tensor<f32>,
        z_buf: &Tensor<f32>,
        dt_raw: &Tensor<f32>,
        bc_buf: &Tensor<f32>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state: &Tensor<f32>,
        y_out: &mut Tensor<f32>,
        next_ssm_state: &mut Tensor<f32>,
        xc_offset: u32,
        z_offset: u32,
        dt_offset: u32,
        b_offset: u32,
        c_offset: u32,
        y_offset: u32,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        long_ctx_factor: f32,
    ) {
        let tid = UNIT_POS_X as usize; // 0..32 along d_state
        let hp = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_u = d_state as usize;
        let xc_off = xc_offset as usize;
        let z_off = z_offset as usize;
        let dt_off = dt_offset as usize;
        let b_off = b_offset as usize;
        let c_off = c_offset as usize;
        let y_off = y_offset as usize;
        let h = hp / p_u;

        let dr = dt_raw[dt_off + h];
        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = f32::exp(-f32::exp(a_log[h]) * delta);
        let d_h = d_skip[h];

        let xh = xc[xc_off + hp];
        let dx = xh * delta;
        let s_base = hp * n_u;

        let mut y_ssm = 0.0_f32;
        let mut n = tid;
        while n < n_u {
            let h_new = ssm_state[s_base + n] * da + dx * bc_buf[b_off + n];
            next_ssm_state[s_base + n] = h_new;
            y_ssm += h_new * bc_buf[c_off + n];
            n += 32usize;
        }

        let y_ssm_sum = plane_sum(y_ssm);
        if tid == 0usize {
            let y_un = y_ssm_sum + xh * d_h;
            let zv = z_buf[z_off + hp];
            let z_gate = zv / (1.0_f32 + f32::exp(-zv));
            y_out[y_off + hp] = y_un * z_gate;
        }
    }

    /// Vectorized (`Vector<f32, Const<4>>` = 128-bit coalesced load/store) Mamba-2 SSM step:
    /// For `d_state = 128`, each of the 32 lanes executes exact 1 `float4` read + 1 `float4` write.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_ssm_step_gated_vec4_kernel(
        xc: &Tensor<f32>,
        z_buf: &Tensor<f32>,
        dt_raw: &Tensor<f32>,
        bc_buf: &Tensor<Vector<f32, Const<4>>>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state: &Tensor<Vector<f32, Const<4>>>,
        y_out: &mut Tensor<f32>,
        next_ssm_state: &mut Tensor<Vector<f32, Const<4>>>,
        xc_offset: u32,
        z_offset: u32,
        dt_offset: u32,
        b_offset_v4: u32,
        c_offset_v4: u32,
        y_offset: u32,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        long_ctx_factor: f32,
    ) {
        let tid = UNIT_POS_X as usize;
        let hp = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_v4 = (d_state / 4u32) as usize;
        let h = hp / p_u;

        let dr = dt_raw[(dt_offset as usize) + h];
        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = Vector::new(f32::exp(-f32::exp(a_log[h]) * delta));
        let d_h = d_skip[h];

        let xh = xc[(xc_offset as usize) + hp];
        let dx = Vector::new(xh * delta);
        let s_base = hp * n_v4;
        let b_off = b_offset_v4 as usize;
        let c_off = c_offset_v4 as usize;

        let mut y_ssm = 0.0_f32;
        let mut n = tid;
        while n < n_v4 {
            let h_new = ssm_state[s_base + n] * da + dx * bc_buf[b_off + n];
            next_ssm_state[s_base + n] = h_new;
            let cv = bc_buf[c_off + n];
            let p = h_new * cv;
            y_ssm += (p[0] + p[1]) + (p[2] + p[3]);
            n += 32usize;
        }

        let y_ssm_sum = plane_sum(y_ssm);
        if tid == 0usize {
            let y_un = y_ssm_sum + xh * d_h;
            let zv = z_buf[(z_offset as usize) + hp];
            let z_gate = zv / (1.0_f32 + f32::exp(-zv));
            y_out[(y_offset as usize) + hp] = y_un * z_gate;
        }
    }

    /// Fused `dt_proj` (dense `[n_heads, dt_rank]` + optional bias) + vectorized `float4`
    /// Mamba-2 SSM step + SiLU gate (`-24` kernel launches/tok on Gorgon 0.1.0).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_dt_ssm_step_gated_vec4_kernel(
        xc: &Tensor<f32>,
        z_buf: &Tensor<f32>,
        x_proj_buf: &Tensor<Vector<f32, Const<4>>>,
        dt_w: &Tensor<Vector<f32, Const<4>>>,
        dt_b: &Tensor<f32>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state: &Tensor<Vector<f32, Const<4>>>,
        y_out: &mut Tensor<f32>,
        next_ssm_state: &mut Tensor<Vector<f32, Const<4>>>,
        xc_offset: u32,
        z_offset: u32,
        dt_pre_offset_v4: u32,
        b_offset_v4: u32,
        c_offset_v4: u32,
        y_offset: u32,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        #[comptime] dt_rank: u32,
        #[comptime] has_dt_bias: bool,
        long_ctx_factor: f32,
    ) {
        let tid = UNIT_POS_X as usize;
        let hp = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_v4 = (d_state / 4u32) as usize;
        let dtr_v4 = (dt_rank / 4u32) as usize;
        let h = hp / p_u;

        // Compute dt_raw[h] = dot(dt_w[h, 0..dt_rank], x_proj_buf[dt_pre_off..]) + dt_b[h]
        // across the 32-lane warp in 1 iteration (for dt_rank <= 128).
        let mut dt_acc = 0.0_f32;
        let w_base = h * dtr_v4;
        let dt_pre_off = dt_pre_offset_v4 as usize;
        let mut k = tid;
        while k < dtr_v4 {
            let p = dt_w[w_base + k] * x_proj_buf[dt_pre_off + k];
            dt_acc += (p[0] + p[1]) + (p[2] + p[3]);
            k += 32usize;
        }
        let mut dr = plane_sum(dt_acc);
        if has_dt_bias {
            dr += dt_b[h];
        }

        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = Vector::new(f32::exp(-f32::exp(a_log[h]) * delta));
        let d_h = d_skip[h];

        let xh = xc[(xc_offset as usize) + hp];
        let dx = Vector::new(xh * delta);
        let s_base = hp * n_v4;
        let b_off = b_offset_v4 as usize;
        let c_off = c_offset_v4 as usize;

        let mut y_ssm = 0.0_f32;
        let mut n = tid;
        while n < n_v4 {
            let h_new = ssm_state[s_base + n] * da + dx * x_proj_buf[b_off + n];
            next_ssm_state[s_base + n] = h_new;
            let cv = x_proj_buf[c_off + n];
            let p = h_new * cv;
            y_ssm += (p[0] + p[1]) + (p[2] + p[3]);
            n += 32usize;
        }

        let y_ssm_sum = plane_sum(y_ssm);
        if tid == 0usize {
            let y_un = y_ssm_sum + xh * d_h;
            let zv = z_buf[(z_offset as usize) + hp];
            let z_gate = zv / (1.0_f32 + f32::exp(-zv));
            y_out[(y_offset as usize) + hp] = y_un * z_gate;
        }
    }

    use crate::common::gpu::{pack_f16_lo, unpack_f16_lo};

    /// Fused `dt_proj` + packed `f16x2` (`u32`) Mamba-2 SSM state load/store with `f32`
    /// recurrence math and SiLU gate (halves `ssm_state` DRAM traffic on Metal/CUDA).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_dt_ssm_step_gated_f16_vec4_kernel(
        xc: &Tensor<f32>,
        z_buf: &Tensor<f32>,
        x_proj_buf: &Tensor<Vector<f32, Const<4>>>,
        dt_w: &Tensor<Vector<f32, Const<4>>>,
        dt_b: &Tensor<f32>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state_u32: &Tensor<u32>,
        y_out: &mut Tensor<f32>,
        next_ssm_state_u32: &mut Tensor<u32>,
        xc_offset: u32,
        z_offset: u32,
        dt_pre_offset_v4: u32,
        b_offset_v4: u32,
        c_offset_v4: u32,
        y_offset: u32,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        #[comptime] dt_rank: u32,
        #[comptime] has_dt_bias: bool,
        long_ctx_factor: f32,
    ) {
        let tid = UNIT_POS_X as usize;
        let hp = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_u32 = (d_state / 2u32) as usize;
        let n_v4 = (d_state / 4u32) as usize;
        let dtr_v4 = (dt_rank / 4u32) as usize;
        let h = hp / p_u;

        let mut dt_acc = 0.0_f32;
        let w_base = h * dtr_v4;
        let dt_pre_off = dt_pre_offset_v4 as usize;
        let mut k = tid;
        while k < dtr_v4 {
            let p = dt_w[w_base + k] * x_proj_buf[dt_pre_off + k];
            dt_acc += (p[0] + p[1]) + (p[2] + p[3]);
            k += 32usize;
        }
        let mut dr = plane_sum(dt_acc);
        if has_dt_bias {
            dr += dt_b[h];
        }

        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = f32::exp(-f32::exp(a_log[h]) * delta);
        let d_h = d_skip[h];

        let xh = xc[(xc_offset as usize) + hp];
        let dx = xh * delta;
        let s_base = hp * n_u32;
        let b_off = b_offset_v4 as usize;
        let c_off = c_offset_v4 as usize;

        let mut y_ssm = 0.0_f32;
        let mut n = tid;
        while n < n_v4 {
            let su = s_base + n * 2usize;
            let p01 = ssm_state_u32[su];
            let p23 = ssm_state_u32[su + 1usize];
            let bv = x_proj_buf[b_off + n];
            let cv = x_proj_buf[c_off + n];
            let h0 = unpack_f16_lo(p01 & 0xFFFFu32) * da + dx * bv[0];
            let h1 = unpack_f16_lo((p01 >> 16u32) & 0xFFFFu32) * da + dx * bv[1];
            let h2 = unpack_f16_lo(p23 & 0xFFFFu32) * da + dx * bv[2];
            let h3 = unpack_f16_lo((p23 >> 16u32) & 0xFFFFu32) * da + dx * bv[3];
            next_ssm_state_u32[su] = pack_f16_lo(h0) | (pack_f16_lo(h1) << 16u32);
            next_ssm_state_u32[su + 1usize] = pack_f16_lo(h2) | (pack_f16_lo(h3) << 16u32);
            y_ssm += (h0 * cv[0] + h1 * cv[1]) + (h2 * cv[2] + h3 * cv[3]);
            n += 32usize;
        }

        let y_ssm_sum = plane_sum(y_ssm);
        if tid == 0usize {
            let y_un = y_ssm_sum + xh * d_h;
            let zv = z_buf[(z_offset as usize) + hp];
            let z_gate = zv / (1.0_f32 + f32::exp(-zv));
            y_out[(y_offset as usize) + hp] = y_un * z_gate;
        }
    }

    /// Scalar packed `f16x2` (`u32`) Mamba-2 SSM step + SiLU gate (`f32` recurrence math),
    /// used by non-fused `dt_proj` paths and GPU ReplaySSM rollback when `f16_state == true`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_ssm_step_gated_f16_kernel(
        xc: &Tensor<f32>,
        z_buf: &Tensor<f32>,
        dt_raw: &Tensor<f32>,
        bc_buf: &Tensor<f32>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state_u32: &Tensor<u32>,
        y_out: &mut Tensor<f32>,
        next_ssm_state_u32: &mut Tensor<u32>,
        xc_offset: u32,
        z_offset: u32,
        dt_offset: u32,
        b_offset: u32,
        c_offset: u32,
        y_offset: u32,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        long_ctx_factor: f32,
    ) {
        let tid = UNIT_POS_X as usize;
        let hp = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_u32 = (d_state / 2u32) as usize;
        let h = hp / p_u;

        let dr = dt_raw[(dt_offset as usize) + h];
        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = f32::exp(-f32::exp(a_log[h]) * delta);
        let d_h = d_skip[h];

        let xh = xc[(xc_offset as usize) + hp];
        let dx = xh * delta;
        let s_base = hp * n_u32;
        let b_off = b_offset as usize;
        let c_off = c_offset as usize;

        let mut y_ssm = 0.0_f32;
        let mut n2 = tid;
        while n2 < n_u32 {
            let pair = ssm_state_u32[s_base + n2];
            let n0 = n2 * 2usize;
            let h0 = unpack_f16_lo(pair & 0xFFFFu32) * da + dx * bc_buf[b_off + n0];
            let h1 =
                unpack_f16_lo((pair >> 16u32) & 0xFFFFu32) * da + dx * bc_buf[b_off + n0 + 1usize];
            next_ssm_state_u32[s_base + n2] = pack_f16_lo(h0) | (pack_f16_lo(h1) << 16u32);
            y_ssm += h0 * bc_buf[c_off + n0] + h1 * bc_buf[c_off + n0 + 1usize];
            n2 += 32usize;
        }

        let y_ssm_sum = plane_sum(y_ssm);
        if tid == 0usize {
            let y_un = y_ssm_sum + xh * d_h;
            let zv = z_buf[(z_offset as usize) + hp];
            let z_gate = zv / (1.0_f32 + f32::exp(-zv));
            y_out[(y_offset as usize) + hp] = y_un * z_gate;
        }
    }

    /// Launch `conv1d_silu_step_kernel` with explicit `x_offset` and `xc_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv1d_silu_step_offset<R: CubeRuntime>(
        x_main: &CubeTensor<R>,
        conv_state: &CubeTensor<R>,
        conv_w: &CubeTensor<R>,
        conv_b: &CubeTensor<R>,
        xc_out: &CubeTensor<R>,
        next_conv_state: &CubeTensor<R>,
        x_offset: usize,
        xc_offset: usize,
        d_inner: usize,
        d_conv: usize,
    ) {
        let cubes = d_inner.div_ceil(256) as u32;
        conv1d_silu_step_kernel::launch::<R>(
            &x_main.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            x_main.clone().into_tensor_arg(),
            conv_state.clone().into_tensor_arg(),
            conv_w.clone().into_tensor_arg(),
            conv_b.clone().into_tensor_arg(),
            xc_out.clone().into_tensor_arg(),
            next_conv_state.clone().into_tensor_arg(),
            x_offset as u32,
            xc_offset as u32,
            d_inner as u32,
            d_conv as u32,
        );
    }

    /// Launch `conv1d_silu_step_kernel` on a CubeCL runtime (zero offsets).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv1d_silu_step<R: CubeRuntime>(
        x_main: &CubeTensor<R>,
        conv_state: &CubeTensor<R>,
        conv_w: &CubeTensor<R>,
        conv_b: &CubeTensor<R>,
        xc_out: &CubeTensor<R>,
        next_conv_state: &CubeTensor<R>,
        d_inner: usize,
        d_conv: usize,
    ) {
        launch_conv1d_silu_step_offset(
            x_main,
            conv_state,
            conv_w,
            conv_b,
            xc_out,
            next_conv_state,
            0,
            0,
            d_inner,
            d_conv,
        );
    }

    /// Launch `mamba2_ssm_step_gated_kernel` with full runtime buffer offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_ssm_step_gated_offset<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z_buf: &CubeTensor<R>,
        dt_raw: &CubeTensor<R>,
        bc_buf: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        xc_offset: usize,
        z_offset: usize,
        dt_offset: usize,
        b_offset: usize,
        c_offset: usize,
        y_offset: usize,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        long_ctx_factor: f32,
    ) {
        let d_inner = n_heads * head_dim;
        let cubes = d_inner.div_ceil(4) as u32;
        if d_state.is_multiple_of(4) && b_offset.is_multiple_of(4) && c_offset.is_multiple_of(4) {
            mamba2_ssm_step_gated_vec4_kernel::launch::<R>(
                &xc.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 4),
                xc.clone().into_tensor_arg(),
                z_buf.clone().into_tensor_arg(),
                dt_raw.clone().into_tensor_arg(),
                bc_buf.clone().into_tensor_arg(),
                a_log.clone().into_tensor_arg(),
                d_skip.clone().into_tensor_arg(),
                ssm_state.clone().into_tensor_arg(),
                y_out.clone().into_tensor_arg(),
                next_ssm_state.clone().into_tensor_arg(),
                xc_offset as u32,
                z_offset as u32,
                dt_offset as u32,
                (b_offset / 4) as u32,
                (c_offset / 4) as u32,
                y_offset as u32,
                n_heads as u32,
                head_dim as u32,
                d_state as u32,
                long_ctx_factor,
            );
            return;
        }
        mamba2_ssm_step_gated_kernel::launch::<R>(
            &xc.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            xc.clone().into_tensor_arg(),
            z_buf.clone().into_tensor_arg(),
            dt_raw.clone().into_tensor_arg(),
            bc_buf.clone().into_tensor_arg(),
            a_log.clone().into_tensor_arg(),
            d_skip.clone().into_tensor_arg(),
            ssm_state.clone().into_tensor_arg(),
            y_out.clone().into_tensor_arg(),
            next_ssm_state.clone().into_tensor_arg(),
            xc_offset as u32,
            z_offset as u32,
            dt_offset as u32,
            b_offset as u32,
            c_offset as u32,
            y_offset as u32,
            n_heads as u32,
            head_dim as u32,
            d_state as u32,
            long_ctx_factor,
        );
    }

    /// Launch `mamba2_ssm_step_gated_kernel` on a CubeCL runtime (`xc/dt/y` offsets = 0).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_ssm_step_gated<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z_buf: &CubeTensor<R>,
        dt_raw: &CubeTensor<R>,
        bc_buf: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        z_offset: usize,
        b_offset: usize,
        c_offset: usize,
        long_ctx_factor: f32,
    ) {
        launch_mamba2_ssm_step_gated_offset(
            xc,
            z_buf,
            dt_raw,
            bc_buf,
            a_log,
            d_skip,
            ssm_state,
            y_out,
            next_ssm_state,
            0,
            z_offset,
            0,
            b_offset,
            c_offset,
            0,
            n_heads,
            head_dim,
            d_state,
            long_ctx_factor,
        );
    }

    /// Launch fused `dt_proj` + `float4` Mamba-2 SSM step + SiLU gate (`d_state % 4 == 0`,
    /// `dt_rank % 4 == 0`, `dt_pre_offset % 4 == 0`, `b_offset % 4 == 0`, `c_offset % 4 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_dt_ssm_step_gated_offset<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z_buf: &CubeTensor<R>,
        x_proj_buf: &CubeTensor<R>,
        dt_w: &CubeTensor<R>,
        dt_b: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        xc_offset: usize,
        z_offset: usize,
        dt_pre_offset: usize,
        b_offset: usize,
        c_offset: usize,
        y_offset: usize,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        dt_rank: usize,
        has_dt_bias: bool,
        long_ctx_factor: f32,
    ) {
        assert!(
            d_state.is_multiple_of(4)
                && dt_rank.is_multiple_of(4)
                && dt_pre_offset.is_multiple_of(4)
                && b_offset.is_multiple_of(4)
                && c_offset.is_multiple_of(4),
            "launch_mamba2_dt_ssm_step_gated_offset requires d_state, dt_rank, and dt_pre/b/c offsets divisible by 4"
        );
        let d_inner = n_heads * head_dim;
        let cubes = d_inner.div_ceil(4) as u32;
        mamba2_dt_ssm_step_gated_vec4_kernel::launch::<R>(
            &xc.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            xc.clone().into_tensor_arg(),
            z_buf.clone().into_tensor_arg(),
            x_proj_buf.clone().into_tensor_arg(),
            dt_w.clone().into_tensor_arg(),
            dt_b.clone().into_tensor_arg(),
            a_log.clone().into_tensor_arg(),
            d_skip.clone().into_tensor_arg(),
            ssm_state.clone().into_tensor_arg(),
            y_out.clone().into_tensor_arg(),
            next_ssm_state.clone().into_tensor_arg(),
            xc_offset as u32,
            z_offset as u32,
            (dt_pre_offset / 4) as u32,
            (b_offset / 4) as u32,
            (c_offset / 4) as u32,
            y_offset as u32,
            n_heads as u32,
            head_dim as u32,
            d_state as u32,
            dt_rank as u32,
            has_dt_bias,
            long_ctx_factor,
        );
    }

    /// Launch `mamba2_dt_ssm_step_gated_f16_vec4_kernel` (`f16` `ssm_state`, `f32` recurrence math).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_dt_ssm_step_gated_f16_offset<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z_buf: &CubeTensor<R>,
        x_proj_buf: &CubeTensor<R>,
        dt_w: &CubeTensor<R>,
        dt_b: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        xc_offset: usize,
        z_offset: usize,
        dt_pre_offset: usize,
        b_offset: usize,
        c_offset: usize,
        y_offset: usize,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        dt_rank: usize,
        has_dt_bias: bool,
        long_ctx_factor: f32,
    ) {
        assert!(
            d_state.is_multiple_of(4)
                && dt_rank.is_multiple_of(4)
                && dt_pre_offset.is_multiple_of(4)
                && b_offset.is_multiple_of(4)
                && c_offset.is_multiple_of(4),
            "launch_mamba2_dt_ssm_step_gated_f16_offset requires d_state, dt_rank, and dt_pre/b/c offsets divisible by 4"
        );
        let d_inner = n_heads * head_dim;
        let cubes = d_inner.div_ceil(4) as u32;
        mamba2_dt_ssm_step_gated_f16_vec4_kernel::launch::<R>(
            &xc.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            xc.clone().into_tensor_arg(),
            z_buf.clone().into_tensor_arg(),
            x_proj_buf.clone().into_tensor_arg(),
            dt_w.clone().into_tensor_arg(),
            dt_b.clone().into_tensor_arg(),
            a_log.clone().into_tensor_arg(),
            d_skip.clone().into_tensor_arg(),
            ssm_state.clone().into_tensor_arg(),
            y_out.clone().into_tensor_arg(),
            next_ssm_state.clone().into_tensor_arg(),
            xc_offset as u32,
            z_offset as u32,
            (dt_pre_offset / 4) as u32,
            (b_offset / 4) as u32,
            (c_offset / 4) as u32,
            y_offset as u32,
            n_heads as u32,
            head_dim as u32,
            d_state as u32,
            dt_rank as u32,
            has_dt_bias,
            long_ctx_factor,
        );
    }

    /// Launch `mamba2_ssm_step_gated_f16_kernel` (packed `f16x2` `u32` `ssm_state`, `f32` recurrence math).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_ssm_step_gated_f16_offset<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z_buf: &CubeTensor<R>,
        dt_raw: &CubeTensor<R>,
        bc_buf: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        xc_offset: usize,
        z_offset: usize,
        dt_offset: usize,
        b_offset: usize,
        c_offset: usize,
        y_offset: usize,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        long_ctx_factor: f32,
    ) {
        assert!(
            d_state.is_multiple_of(2),
            "launch_mamba2_ssm_step_gated_f16_offset requires even d_state, got {d_state}"
        );
        let d_inner = n_heads * head_dim;
        let cubes = d_inner.div_ceil(4) as u32;
        mamba2_ssm_step_gated_f16_kernel::launch::<R>(
            &xc.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_2d(32, 4),
            xc.clone().into_tensor_arg(),
            z_buf.clone().into_tensor_arg(),
            dt_raw.clone().into_tensor_arg(),
            bc_buf.clone().into_tensor_arg(),
            a_log.clone().into_tensor_arg(),
            d_skip.clone().into_tensor_arg(),
            ssm_state.clone().into_tensor_arg(),
            y_out.clone().into_tensor_arg(),
            next_ssm_state.clone().into_tensor_arg(),
            xc_offset as u32,
            z_offset as u32,
            dt_offset as u32,
            b_offset as u32,
            c_offset as u32,
            y_offset as u32,
            n_heads as u32,
            head_dim as u32,
            d_state as u32,
            long_ctx_factor,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv1d_step_matches_parallel_conv1d_cpu() {
        let (seq_len, d_inner, d_conv) = (6, 32, 4);
        let x_seq: Vec<f32> = (0..seq_len * d_inner)
            .map(|i| ((i as f32) * 0.037).sin())
            .collect();
        let conv_w: Vec<f32> = (0..d_inner * d_conv)
            .map(|i| ((i as f32) * 0.071).cos() * 0.3)
            .collect();
        let conv_b: Vec<f32> = (0..d_inner).map(|i| -0.05 + (i as f32) * 0.004).collect();

        let parallel = crate::common::causal_conv1d_silu_cpu(
            &x_seq, &conv_w, &conv_b, 1, seq_len, d_inner, d_conv,
        );

        let mut state = vec![0.0_f32; (d_conv - 1) * d_inner];
        let mut stepped = Vec::with_capacity(seq_len * d_inner);
        for t in 0..seq_len {
            let xt = &x_seq[t * d_inner..(t + 1) * d_inner];
            let (yc, ns) = conv1d_silu_step_cpu(xt, &state, &conv_w, &conv_b, d_inner, d_conv);
            stepped.extend_from_slice(&yc);
            state = ns;
        }
        let scale = parallel.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = stepped
            .iter()
            .zip(parallel.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel < 1e-6,
            "conv1d step vs parallel mismatch: {max_rel}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_mamba2_step_kernels_parity() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        // Gorgon 0.1.0 Mamba-2 dimensions: d_inner=3072, n_heads=48, head_dim=64, d_state=64, d_conv=4
        let (n_heads, head_dim, d_state, d_conv) = (48usize, 64usize, 64usize, 4usize);
        let d_inner = n_heads * head_dim;

        let x_main: Vec<f32> = (0..d_inner).map(|i| ((i as f32) * 0.019).sin()).collect();
        let conv_state: Vec<f32> = (0..(d_conv - 1) * d_inner)
            .map(|i| ((i as f32) * 0.011).cos() * 0.5)
            .collect();
        let conv_w: Vec<f32> = (0..d_inner * d_conv)
            .map(|i| ((i as f32) * 0.05).sin() * 0.25)
            .collect();
        let conv_b: Vec<f32> = (0..d_inner)
            .map(|i| -0.02 + (i % 13) as f32 * 0.005)
            .collect();

        let to_f32_ct = |v: &[f32]| {
            Tensor::<RawMetal, 1>::from_data(TensorData::new(v.to_vec(), [v.len()]), &dev)
                .into_primitive()
                .tensor()
        };

        // 1. conv1d_silu_step Metal parity
        let xm_ct = to_f32_ct(&x_main);
        let cs_ct = to_f32_ct(&conv_state);
        let cw_ct = to_f32_ct(&conv_w);
        let cb_ct = to_f32_ct(&conv_b);
        let xc_ct = Tensor::<RawMetal, 1>::zeros([d_inner], &dev)
            .into_primitive()
            .tensor();
        let ncs_ct = Tensor::<RawMetal, 1>::zeros([(d_conv - 1) * d_inner], &dev)
            .into_primitive()
            .tensor();
        gpu::launch_conv1d_silu_step(
            &xm_ct, &cs_ct, &cw_ct, &cb_ct, &xc_ct, &ncs_ct, d_inner, d_conv,
        );

        let (exp_xc, exp_ncs) =
            conv1d_silu_step_cpu(&x_main, &conv_state, &conv_w, &conv_b, d_inner, d_conv);
        let got_xc_b = xc_ct
            .client
            .read_one(xc_ct.handle.clone())
            .expect("read xc");
        let got_xc = f32::from_bytes(&got_xc_b);
        let scale = exp_xc.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let max_rel = got_xc
            .iter()
            .zip(exp_xc.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel < 1e-4,
            "conv1d_silu_step Metal parity failed: {max_rel}"
        );

        let got_ncs_b = ncs_ct
            .client
            .read_one(ncs_ct.handle.clone())
            .expect("read ncs");
        let got_ncs = f32::from_bytes(&got_ncs_b);
        assert_eq!(got_ncs, exp_ncs.as_slice());

        // 2. mamba2_ssm_step_gated Metal parity (using fused in_proj / x_proj offsets)
        let z: Vec<f32> = (0..d_inner).map(|i| ((i as f32) * 0.023).cos()).collect();
        let mut xz_packed = x_main.clone();
        xz_packed.extend_from_slice(&z);
        let dt_raw: Vec<f32> = (0..n_heads).map(|i| -2.0 + (i as f32) * 0.08).collect();
        let dt_rank = 96usize;
        let b_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();
        let c_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.11).cos() * 0.3)
            .collect();
        let mut x_proj_packed = vec![0.123_f32; dt_rank];
        x_proj_packed.extend_from_slice(&b_vec);
        x_proj_packed.extend_from_slice(&c_vec);
        let a_log: Vec<f32> = (0..n_heads).map(|i| 0.5 + (i as f32) * 0.04).collect();
        let d_skip: Vec<f32> = (0..n_heads).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
        let ssm_state: Vec<f32> = (0..d_inner * d_state)
            .map(|i| ((i as f32) * 0.007).sin() * 0.2)
            .collect();

        let xz_ct = to_f32_ct(&xz_packed);
        let dt_ct = to_f32_ct(&dt_raw);
        let x_proj_ct = to_f32_ct(&x_proj_packed);
        let al_ct = to_f32_ct(&a_log);
        let ds_ct = to_f32_ct(&d_skip);
        let ss_ct = to_f32_ct(&ssm_state);
        let y_ct = Tensor::<RawMetal, 1>::zeros([d_inner], &dev)
            .into_primitive()
            .tensor();
        let nss_ct = Tensor::<RawMetal, 1>::zeros([d_inner * d_state], &dev)
            .into_primitive()
            .tensor();

        gpu::launch_mamba2_ssm_step_gated(
            &xc_ct,
            &xz_ct,
            &dt_ct,
            &x_proj_ct,
            &al_ct,
            &ds_ct,
            &ss_ct,
            &y_ct,
            &nss_ct,
            n_heads,
            head_dim,
            d_state,
            d_inner,
            dt_rank,
            dt_rank + d_state,
            1.0,
        );

        let (exp_y, exp_nss) = mamba2_ssm_step_gated_cpu(
            &exp_xc, &z, &dt_raw, &b_vec, &c_vec, &a_log, &d_skip, &ssm_state, n_heads, head_dim,
            d_state, 1.0,
        );
        let got_y_b = y_ct.client.read_one(y_ct.handle.clone()).expect("read y");
        let got_y = f32::from_bytes(&got_y_b);
        let y_scale = exp_y.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let y_rel = got_y
            .iter()
            .zip(exp_y.iter())
            .map(|(a, b)| (a - b).abs() / y_scale)
            .fold(0.0_f32, f32::max);
        assert!(
            y_rel < 1e-4,
            "mamba2_ssm_step_gated Metal y parity failed: {y_rel}"
        );

        let got_nss_b = nss_ct
            .client
            .read_one(nss_ct.handle.clone())
            .expect("read nss");
        let got_nss = f32::from_bytes(&got_nss_b);
        let s_scale = exp_nss.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let s_rel = got_nss
            .iter()
            .zip(exp_nss.iter())
            .map(|(a, b)| (a - b).abs() / s_scale)
            .fold(0.0_f32, f32::max);
        assert!(
            s_rel < 1e-4,
            "mamba2_ssm_step_gated Metal state parity failed: {s_rel}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_mamba2_f16_state_kernels_match_f32_reference() {
        use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
        use burn::tensor::{Int, Tensor, TensorData};
        use burn_cubecl::CubeBackend;
        use cubecl::prelude::CubeElement;

        use crate::{pack_f16_pair, unpack_f16_pair};

        type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;
        let dev = WgpuDevice::DefaultDevice;

        let (n_heads, head_dim, d_state, dt_rank) = (4usize, 16usize, 32usize, 16usize);
        let d_inner = n_heads * head_dim;

        let xc: Vec<f32> = (0..d_inner)
            .map(|i| ((i as f32) * 0.05).sin() * 0.5)
            .collect();
        let z: Vec<f32> = (0..d_inner)
            .map(|i| ((i as f32) * 0.07).cos() * 0.6)
            .collect();
        let dt_pre: Vec<f32> = (0..dt_rank)
            .map(|i| ((i as f32) * 0.11).sin() * 0.3)
            .collect();
        let dt_w: Vec<f32> = (0..n_heads * dt_rank)
            .map(|i| ((i as f32) * 0.13).cos() * 0.15)
            .collect();
        let dt_b: Vec<f32> = (0..n_heads).map(|h| -1.2 + (h as f32) * 0.1).collect();
        let b_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.17).sin() * 0.25)
            .collect();
        let c_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.19).cos() * 0.25)
            .collect();
        let a_log: Vec<f32> = (0..n_heads).map(|h| -0.3 + (h as f32) * 0.05).collect();
        let d_skip: Vec<f32> = vec![1.0; n_heads];
        let ssm_f32: Vec<f32> = (0..d_inner * d_state)
            .map(|i| ((i as f32) * 0.03).sin() * 0.4)
            .collect();
        let ssm_u32: Vec<i32> = ssm_f32
            .chunks_exact(2)
            .map(|c| pack_f16_pair(half::f16::from_f32(c[0]), half::f16::from_f32(c[1])) as i32)
            .collect();

        let mut dt_raw = vec![0.0_f32; n_heads];
        for h in 0..n_heads {
            let mut acc = dt_b[h];
            for k in 0..dt_rank {
                acc += dt_w[h * dt_rank + k] * dt_pre[k];
            }
            dt_raw[h] = acc;
        }
        let mut x_proj = Vec::with_capacity(dt_rank + 2 * d_state);
        x_proj.extend_from_slice(&dt_pre);
        x_proj.extend_from_slice(&b_vec);
        x_proj.extend_from_slice(&c_vec);

        let to_f32 = |v: &[f32]| {
            Tensor::<RawMetal, 1>::from_data(TensorData::new(v.to_vec(), [v.len()]), &dev)
                .into_primitive()
                .tensor()
        };
        let ssm_ct = Tensor::<RawMetal, 1, Int>::from_data(
            TensorData::new(ssm_u32.clone(), [ssm_u32.len()]),
            &dev,
        )
        .into_primitive();
        let next_ssm_ct = Tensor::<RawMetal, 1, Int>::zeros([ssm_u32.len()], &dev).into_primitive();
        let y_ct = Tensor::<RawMetal, 1>::zeros([d_inner], &dev)
            .into_primitive()
            .tensor();

        let xc_ct = to_f32(&xc);
        let z_ct = to_f32(&z);
        let x_proj_ct = to_f32(&x_proj);
        let dt_w_ct = to_f32(&dt_w);
        let dt_b_ct = to_f32(&dt_b);
        let a_log_ct = to_f32(&a_log);
        let d_skip_ct = to_f32(&d_skip);

        gpu::launch_mamba2_dt_ssm_step_gated_f16_offset(
            &xc_ct,
            &z_ct,
            &x_proj_ct,
            &dt_w_ct,
            &dt_b_ct,
            &a_log_ct,
            &d_skip_ct,
            &ssm_ct,
            &y_ct,
            &next_ssm_ct,
            0,
            0,
            0,
            dt_rank,
            dt_rank + d_state,
            0,
            n_heads,
            head_dim,
            d_state,
            dt_rank,
            true,
            1.0,
        );

        let (exp_y, exp_nss) = mamba2_ssm_step_gated_cpu(
            &xc, &z, &dt_raw, &b_vec, &c_vec, &a_log, &d_skip, &ssm_f32, n_heads, head_dim,
            d_state, 1.0,
        );
        let got_y = f32::from_bytes(&y_ct.client.read_one(y_ct.handle.clone()).unwrap()).to_vec();
        let y_scale = exp_y.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let y_rel = got_y
            .iter()
            .zip(exp_y.iter())
            .map(|(a, b)| (a - b).abs() / y_scale)
            .fold(0.0_f32, f32::max);
        assert!(y_rel < 2e-3, "mamba2 f16 fused y rel={y_rel}");

        let got_nss_b = next_ssm_ct
            .client
            .read_one(next_ssm_ct.handle.clone())
            .unwrap();
        let mut got_nss = Vec::with_capacity(exp_nss.len());
        for &w in u32::from_bytes(&got_nss_b) {
            let (a, b) = unpack_f16_pair(w);
            got_nss.push(a);
            got_nss.push(b);
        }
        let s_scale = exp_nss.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let s_rel = got_nss
            .iter()
            .zip(exp_nss.iter())
            .map(|(a, b)| (a - b).abs() / s_scale)
            .fold(0.0_f32, f32::max);
        assert!(s_rel < 2e-3, "mamba2 f16 fused state rel={s_rel}");

        // Also verify scalar f16 kernel
        let dt_raw_ct = to_f32(&dt_raw);
        let y_sc_ct = Tensor::<RawMetal, 1>::zeros([d_inner], &dev)
            .into_primitive()
            .tensor();
        let nss_sc_ct = Tensor::<RawMetal, 1, Int>::zeros([ssm_u32.len()], &dev).into_primitive();
        gpu::launch_mamba2_ssm_step_gated_f16_offset(
            &xc_ct,
            &z_ct,
            &dt_raw_ct,
            &x_proj_ct,
            &a_log_ct,
            &d_skip_ct,
            &ssm_ct,
            &y_sc_ct,
            &nss_sc_ct,
            0,
            0,
            0,
            dt_rank,
            dt_rank + d_state,
            0,
            n_heads,
            head_dim,
            d_state,
            1.0,
        );
        let got_y_sc =
            f32::from_bytes(&y_sc_ct.client.read_one(y_sc_ct.handle.clone()).unwrap()).to_vec();
        let y_sc_rel = got_y_sc
            .iter()
            .zip(exp_y.iter())
            .map(|(a, b)| (a - b).abs() / y_scale)
            .fold(0.0_f32, f32::max);
        assert!(y_sc_rel < 2e-3, "mamba2 f16 scalar y rel={y_sc_rel}");
    }
}
