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

    /// Single-launch causal depthwise 1D conv step + SiLU + conv_state shift (`M=1`).
    #[cube(launch)]
    pub fn conv1d_silu_step_kernel(
        x_main: &Tensor<f32>,
        conv_state: &Tensor<f32>,
        conv_w: &Tensor<f32>,
        conv_b: &Tensor<f32>,
        xc_out: &mut Tensor<f32>,
        next_conv_state: &mut Tensor<f32>,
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

        let mut acc = conv_b[c];
        let w_base = c * k_u;
        #[unroll]
        for tap in 0..hist {
            acc += conv_state[tap * d_u + c] * conv_w[w_base + tap];
        }
        acc += x_main[c] * conv_w[w_base + hist];

        let sig = 1.0_f32 / (1.0_f32 + f32::exp(-acc));
        xc_out[c] = acc * sig;

        #[unroll]
        for tap in 0..hist {
            if tap + 1usize < hist {
                next_conv_state[tap * d_u + c] = conv_state[(tap + 1usize) * d_u + c];
            } else {
                next_conv_state[tap * d_u + c] = x_main[c];
            }
        }
    }

    /// Single-launch fused Mamba-2 `M=1` SSM state recurrence + `D` skip + `SiLU(z)` output gate.
    ///
    /// 1 thread per `(h, p)` element (`n_heads * head_dim` threads total); loops over `d_state` in
    /// registers with coalesced state reads/writes.
    #[cube(launch)]
    pub fn mamba2_ssm_step_gated_kernel(
        xc: &Tensor<f32>,
        z: &Tensor<f32>,
        dt_raw: &Tensor<f32>,
        b_vec: &Tensor<f32>,
        c_vec: &Tensor<f32>,
        a_log: &Tensor<f32>,
        d_skip: &Tensor<f32>,
        ssm_state: &Tensor<f32>,
        y_out: &mut Tensor<f32>,
        next_ssm_state: &mut Tensor<f32>,
        #[comptime] n_heads: u32,
        #[comptime] head_dim: u32,
        #[comptime] d_state: u32,
        long_ctx_factor: f32,
    ) {
        let hp = ABSOLUTE_POS;
        let d_inner = (n_heads * head_dim) as usize;
        if hp >= d_inner {
            terminate!();
        }
        let p_u = head_dim as usize;
        let n_u = d_state as usize;
        let h = hp / p_u;

        let dr = dt_raw[h];
        let mut sp = dr;
        if dr <= 20.0_f32 {
            sp = f32::ln(1.0_f32 + f32::exp(dr));
        }
        let delta = sp / long_ctx_factor;
        let da = f32::exp(-f32::exp(a_log[h]) * delta);
        let d_h = d_skip[h];

        let xh = xc[hp];
        let dx = xh * delta;
        let s_base = hp * n_u;

        let mut y_ssm = 0.0_f32;
        let mut n = 0usize;
        while n < n_u {
            let h_new = ssm_state[s_base + n] * da + dx * b_vec[n];
            next_ssm_state[s_base + n] = h_new;
            y_ssm += h_new * c_vec[n];
            n += 1usize;
        }

        let y_un = y_ssm + xh * d_h;
        let zv = z[hp];
        let z_gate = zv / (1.0_f32 + f32::exp(-zv));
        y_out[hp] = y_un * z_gate;
    }

    /// Launch `conv1d_silu_step_kernel` on a CubeCL runtime.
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
            d_inner as u32,
            d_conv as u32,
        );
    }

    /// Launch `mamba2_ssm_step_gated_kernel` on a CubeCL runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mamba2_ssm_step_gated<R: CubeRuntime>(
        xc: &CubeTensor<R>,
        z: &CubeTensor<R>,
        dt_raw: &CubeTensor<R>,
        b_vec: &CubeTensor<R>,
        c_vec: &CubeTensor<R>,
        a_log: &CubeTensor<R>,
        d_skip: &CubeTensor<R>,
        ssm_state: &CubeTensor<R>,
        y_out: &CubeTensor<R>,
        next_ssm_state: &CubeTensor<R>,
        n_heads: usize,
        head_dim: usize,
        d_state: usize,
        long_ctx_factor: f32,
    ) {
        let d_inner = n_heads * head_dim;
        let cubes = d_inner.div_ceil(256) as u32;
        mamba2_ssm_step_gated_kernel::launch::<R>(
            &xc.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            xc.clone().into_tensor_arg(),
            z.clone().into_tensor_arg(),
            dt_raw.clone().into_tensor_arg(),
            b_vec.clone().into_tensor_arg(),
            c_vec.clone().into_tensor_arg(),
            a_log.clone().into_tensor_arg(),
            d_skip.clone().into_tensor_arg(),
            ssm_state.clone().into_tensor_arg(),
            y_out.clone().into_tensor_arg(),
            next_ssm_state.clone().into_tensor_arg(),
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

        // 2. mamba2_ssm_step_gated Metal parity
        let z: Vec<f32> = (0..d_inner).map(|i| ((i as f32) * 0.023).cos()).collect();
        let dt_raw: Vec<f32> = (0..n_heads).map(|i| -2.0 + (i as f32) * 0.08).collect();
        let b_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();
        let c_vec: Vec<f32> = (0..d_state)
            .map(|i| ((i as f32) * 0.11).cos() * 0.3)
            .collect();
        let a_log: Vec<f32> = (0..n_heads).map(|i| 0.5 + (i as f32) * 0.04).collect();
        let d_skip: Vec<f32> = (0..n_heads).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
        let ssm_state: Vec<f32> = (0..d_inner * d_state)
            .map(|i| ((i as f32) * 0.007).sin() * 0.2)
            .collect();

        let z_ct = to_f32_ct(&z);
        let dt_ct = to_f32_ct(&dt_raw);
        let b_ct = to_f32_ct(&b_vec);
        let c_ct = to_f32_ct(&c_vec);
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
            &xc_ct, &z_ct, &dt_ct, &b_ct, &c_ct, &al_ct, &ds_ct, &ss_ct, &y_ct, &nss_ct, n_heads,
            head_dim, d_state, 1.0,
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
}
