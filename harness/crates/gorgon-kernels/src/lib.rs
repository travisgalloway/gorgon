//! Shared zero-unsafe CubeCL 0.10 GPU kernels and portable CPU fallbacks for Gorgon.
//!
//! Modules:
//! - [`common`]: `rms_norm`, `causal_conv1d_silu`, `block_attn_res_read`, and `engram_gate` forward kernels
//! - [`w4_gemv`]: 4-row-reusing `plane_sum` W4A16 `group_size=64` GEMV with packed `u32` `f16` `(scale, bias)`
//! - [`moe_gemv`]: GPU-indexed batched top-k active-expert MoE GEMV (zero host syncs)
//! - [`mamba2_step`]: single-launch fused Mamba-2 `M=1` recurrent decode step
//! - [`attention_step`]: single-launch fused GQA QK-Norm/RoPE/KV-cache + gated online-softmax decode attention

pub mod attention_step;
pub mod common;
pub mod mamba2_step;
pub mod moe_gemv;
pub mod w4_gemv;

/// Pack two `half::f16` values (`scale` in low 16 bits, `bias` in high 16 bits) into a single `u32`.
#[inline]
pub fn pack_f16_pair(scale: half::f16, bias: half::f16) -> u32 {
    (scale.to_bits() as u32) | ((bias.to_bits() as u32) << 16)
}

/// Unpack `(scale, bias)` from a packed `u32` created by [`pack_f16_pair`].
#[inline]
pub fn unpack_f16_pair(packed: u32) -> (f32, f32) {
    let s = half::f16::from_bits((packed & 0xFFFF) as u16).to_f32();
    let b = half::f16::from_bits(((packed >> 16) & 0xFFFF) as u16).to_f32();
    (s, b)
}

#[cfg(all(test, feature = "metal"))]
mod bench_metal {
    use std::time::Instant;

    use burn::backend::wgpu::{WgpuDevice, WgpuRuntime};
    use burn::tensor::{Int, Tensor, TensorData};
    use burn_cubecl::CubeBackend;

    use crate::common::gpu::{launch_block_attn_res_read_rms_norm, launch_rms_norm};
    use crate::mamba2_step::gpu::{launch_conv1d_silu_step, launch_mamba2_ssm_step_gated};
    use crate::moe_gemv::gpu::{launch_indexed_w4_moe_epilogue, launch_moe_router_topk};
    use crate::w4_gemv::gpu::{
        launch_dense_f32_gemv, launch_w4_affine_g64_gemv, launch_w8_affine_g64_gemv,
    };

    type RawMetal = CubeBackend<WgpuRuntime, f32, i32, u32>;

    #[test]
    #[ignore]
    fn metal_gorgon_010_latency_breakdown() {
        let dev = WgpuDevice::DefaultDevice;
        let zf = |n: usize| {
            Tensor::<RawMetal, 1>::zeros([n], &dev)
                .into_primitive()
                .tensor()
        };
        let zi = |n: usize| Tensor::<RawMetal, 1, Int>::zeros([n], &dev).into_primitive();

        let (d_model, d_inner, d_state, n_heads, head_dim, dt_rank) = (1536, 3072, 128, 48, 64, 96);
        let (n_experts, top_k, n_shared, moe_d_ff, vocab) = (32, 4, 1, 1024, 49152);
        let k_active = top_k + n_shared;
        let iters = 20usize;

        let x_dm = zf(d_model);
        let x_di = zf(d_inner);
        let x_in_proj = zf(2 * d_inner);
        let x_proj_out = zf(dt_rank + 2 * d_state);
        let dt_raw = zf(n_heads);
        let w_in_p = zi(2 * d_inner * (d_model / 8));
        let w_in_sb = zi(2 * d_inner * (d_model / 64));
        let w_out_p = zi(d_model * (d_inner / 8));
        let w_out_sb = zi(d_model * (d_inner / 64));
        let w_xp_p = zi((dt_rank + 2 * d_state) * (d_inner / 4));
        let w_xp_sb = zi((dt_rank + 2 * d_state) * (d_inner / 64));
        let w_dt = zf(n_heads * dt_rank);
        let b_dt = zf(n_heads);
        let conv_s = zf(3 * d_inner);
        let conv_s2 = zf(3 * d_inner);
        let conv_w = zf(4 * d_inner);
        let conv_b = zf(d_inner);
        let ssm_s = zf(d_inner * d_state);
        let ssm_s2 = zf(d_inner * d_state);
        let a_log = zf(n_heads);
        let d_skip = zf(n_heads);
        let out_dm = zf(d_model);
        let norm_w = zf(d_model);

        // MoE
        let n_tot = n_experts + n_shared;
        let moe_gp = zi(n_tot * moe_d_ff * (d_model / 8));
        let moe_gsb = zi(n_tot * moe_d_ff * (d_model / 64));
        let moe_up = zi(n_tot * moe_d_ff * (d_model / 8));
        let moe_usb = zi(n_tot * moe_d_ff * (d_model / 64));
        let moe_dp = zi(n_tot * d_model * (moe_d_ff / 8));
        let moe_dsb = zi(n_tot * d_model * (moe_d_ff / 64));
        let router_w = zf(n_experts * d_model);
        let router_b = zf(n_experts);
        let ids_ct = Tensor::<RawMetal, 1, Int>::from_data(
            TensorData::new(vec![0i32, 1, 2, 3, 32], [k_active]),
            &dev,
        )
        .into_primitive();
        let ws_ct = zf(k_active);
        let moe_hid = zf(k_active * moe_d_ff);

        // BlockAttnRes
        let bank = zf(10 * d_model);
        let ar_q = zf(d_model);

        // lm_head W8
        let lm_p = zi(vocab * (d_model / 4));
        let lm_sb = zi(vocab * (d_model / 64));
        let logits = zf(vocab);

        let sync = || {
            let _ = out_dm.client.read_one(out_dm.handle.clone());
        };

        let router_logits = zf(n_experts);
        let measure = |name: &str, count_per_tok: usize, mut f: Box<dyn FnMut()>| {
            // Warmup
            f();
            sync();
            let t0 = Instant::now();
            for _ in 0..iters {
                for _ in 0..count_per_tok {
                    f();
                }
            }
            sync();
            let ms_per_tok = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!("{name:32} (x{count_per_tok:2}): {ms_per_tok:6.3} ms/tok");
        };

        measure(
            "mamba in_proj W4 (6144x1536)",
            24,
            Box::new(|| {
                launch_w4_affine_g64_gemv(
                    &x_dm,
                    &w_in_p,
                    &w_in_sb,
                    &x_in_proj,
                    2 * d_inner,
                    d_model,
                );
            }),
        );
        measure(
            "mamba conv1d_silu_step",
            24,
            Box::new(|| {
                launch_conv1d_silu_step(
                    &x_in_proj, &conv_s, &conv_w, &conv_b, &x_di, &conv_s2, d_inner, 4,
                );
            }),
        );
        measure(
            "mamba x_proj W8 (352x3072)",
            24,
            Box::new(|| {
                launch_w8_affine_g64_gemv(
                    &x_di,
                    &w_xp_p,
                    &w_xp_sb,
                    &x_proj_out,
                    dt_rank + 2 * d_state,
                    d_inner,
                );
            }),
        );
        measure(
            "mamba dt_proj F32 (48x96)",
            24,
            Box::new(|| {
                launch_dense_f32_gemv(&x_proj_out, &w_dt, &b_dt, &dt_raw, n_heads, dt_rank, true);
            }),
        );
        measure(
            "mamba ssm_step_gated (d_s=128)",
            24,
            Box::new(|| {
                launch_mamba2_ssm_step_gated(
                    &x_di,
                    &x_in_proj,
                    &dt_raw,
                    &x_proj_out,
                    &a_log,
                    &d_skip,
                    &ssm_s,
                    &x_di,
                    &ssm_s2,
                    n_heads,
                    head_dim,
                    d_state,
                    d_inner,
                    dt_rank,
                    dt_rank + d_state,
                    1.0,
                );
            }),
        );
        measure(
            "mamba out_proj W4 (1536x3072)",
            24,
            Box::new(|| {
                launch_w4_affine_g64_gemv(&x_di, &w_out_p, &w_out_sb, &out_dm, d_model, d_inner);
            }),
        );
        measure(
            "moe rms_norm",
            28,
            Box::new(|| {
                launch_rms_norm(&x_dm, &norm_w, &out_dm, 1, d_model, 1e-5);
            }),
        );
        measure(
            "moe router gemv ONLY",
            28,
            Box::new(|| {
                launch_dense_f32_gemv(
                    &x_dm,
                    &router_w,
                    &router_b,
                    &router_logits,
                    n_experts,
                    d_model,
                    false,
                );
            }),
        );
        measure(
            "moe router topk ONLY",
            28,
            Box::new(|| {
                launch_moe_router_topk(
                    &router_logits,
                    &router_b,
                    &ids_ct,
                    &ws_ct,
                    n_experts,
                    top_k,
                    n_shared,
                    true,
                );
            }),
        );
        measure(
            "upload_f32 (d_model=1536)",
            3,
            Box::new(|| {
                let _ = Tensor::<RawMetal, 1>::from_data(
                    TensorData::new(vec![0.1_f32; d_model], [d_model]),
                    &dev,
                );
            }),
        );
        measure(
            "moe gate_up+down W4 (k=5)",
            28,
            Box::new(|| {
                launch_indexed_w4_moe_epilogue(
                    &x_dm, &moe_gp, &moe_gsb, &moe_up, &moe_usb, &moe_dp, &moe_dsb, &ids_ct,
                    &ws_ct, &moe_hid, &x_dm, &out_dm, 0, d_model, moe_d_ff, d_model, k_active, 2,
                );
            }),
        );
        measure(
            "block_attn_res_read_rms (m=6)",
            29,
            Box::new(|| {
                launch_block_attn_res_read_rms_norm(
                    &bank, &norm_w, &ar_q, &norm_w, &out_dm, &x_dm, 6, d_model,
                );
            }),
        );
        measure(
            "lm_head W8 (49152x1536)",
            1,
            Box::new(|| {
                launch_w8_affine_g64_gemv(&x_dm, &lm_p, &lm_sb, &logits, vocab, d_model);
            }),
        );
    }
}
