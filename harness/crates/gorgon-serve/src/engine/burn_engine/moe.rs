//! SwiGLU Mixture-of-Experts (MoE) for `BurnGorgonEngine` (CPU + zero-host-sync GPU).

use std::collections::HashSet;

use gorgon_kernels::common::rms_norm_cpu;
use gorgon_kernels::moe_gemv::{indexed_w4_moe_cpu, moe_router_topk_cpu};

use crate::engine::burn_engine::quant::{BurnWeightStore, CpuExpert, CpuLinear, CpuMoEExperts};
use crate::engine::config::ModelConfig;
use crate::error::Result;

#[derive(Debug, Clone)]
pub struct CpuLatentMoEProj {
    pub down: CpuLinear,
    pub norm_w: Vec<f32>,
    pub up: CpuLinear,
    pub latent_dim: usize,
}

/// Portable CPU MoE block supporting 3D-packed W4A16 (`indexed_w4_moe_cpu`) and dense fallback.
#[derive(Debug, Clone)]
pub struct CpuMoEBlock {
    pub norm_w: Vec<f32>,
    pub router: CpuLinear,
    pub latent: Option<CpuLatentMoEProj>,
    pub experts: CpuMoEExperts,
    pub route_bias: Option<Vec<f32>>,
    pub d_model: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_shared: usize,
}

fn eval_cpu_expert(expert: &CpuExpert, x: &[f32]) -> Vec<f32> {
    let g = expert.gate.gemv(x);
    let u = expert.up.gemv(x);
    let h: Vec<f32> = g
        .iter()
        .zip(u.iter())
        .map(|(&gv, &uv)| (gv / (1.0_f32 + (-gv).exp())) * uv)
        .collect();
    expert.down.gemv(&h)
}

impl CpuMoEBlock {
    pub fn load(
        store: &BurnWeightStore,
        prefix: &str,
        config: &ModelConfig,
        route_bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let norm_w = store.get_f32_vec(&format!("{prefix}.norm.weight"))?.0;
        let router = store.get_linear_cpu(&format!("{prefix}.router"), false)?;
        let latent = if let Some(ldim) = config.moe_latent_dim {
            Some(CpuLatentMoEProj {
                down: store.get_linear_cpu(&format!("{prefix}.latent_down"), false)?,
                norm_w: store
                    .get_f32_vec(&format!("{prefix}.latent_norm.weight"))?
                    .0,
                up: store.get_linear_cpu(&format!("{prefix}.latent_up"), false)?,
                latent_dim: ldim,
            })
        } else {
            None
        };
        let merge_shared = latent.is_none();
        let experts = store.get_moe_experts_cpu(
            prefix,
            config.n_experts,
            config.n_shared_experts,
            merge_shared,
        )?;
        Ok(Self {
            norm_w,
            router,
            latent,
            experts,
            route_bias,
            d_model: config.d_model,
            n_experts: config.n_experts,
            top_k: config.top_k,
            n_shared: config.n_shared_experts,
        })
    }

    /// Single-token MoE forward on CPU. Returns `(output_or_delta, routed_topk_ids_u16)`.
    pub fn step(&self, x: &[f32], return_delta: bool) -> (Vec<f32>, Vec<u16>) {
        let xn = rms_norm_cpu(x, &self.norm_w, 1, self.d_model, 1e-5);
        let logits = self.router.gemv(&xn);
        let n_shared_merged = match &self.experts {
            CpuMoEExperts::PackedW4 { .. } => self.n_shared,
            CpuMoEExperts::PerExpert { .. } => 0,
        };
        let (ids, weights) = moe_router_topk_cpu(
            &logits,
            self.route_bias.as_deref(),
            self.top_k,
            n_shared_merged,
        );
        let k_routed = self.top_k.min(self.n_experts);
        let routed_u16: Vec<u16> = ids[..k_routed].iter().map(|&id| id as u16).collect();

        let mut delta = self.eval_with_routes(&xn, &ids, &weights);
        if !return_delta {
            for (dv, &xv) in delta.iter_mut().zip(x.iter()) {
                *dv += xv;
            }
        }
        (delta, routed_u16)
    }

    fn eval_with_routes(&self, xn: &[f32], ids: &[u32], weights: &[f32]) -> Vec<f32> {
        match &self.experts {
            CpuMoEExperts::PackedW4 {
                gate_packed,
                gate_sb,
                up_packed,
                up_sb,
                down_packed,
                down_sb,
                d_in,
                d_ff,
                d_out,
                ..
            } => {
                // Note: PackedW4 is only built when `latent.is_none()` (or `n_shared == 0`).
                if let Some(ref lat) = self.latent {
                    let xr = lat.down.gemv(xn);
                    let y = indexed_w4_moe_cpu(
                        &xr,
                        gate_packed,
                        gate_sb,
                        up_packed,
                        up_sb,
                        down_packed,
                        down_sb,
                        ids,
                        weights,
                        *d_in,
                        *d_ff,
                        *d_out,
                    );
                    let yn = rms_norm_cpu(&y, &lat.norm_w, 1, lat.latent_dim, 1e-5);
                    lat.up.gemv(&yn)
                } else {
                    indexed_w4_moe_cpu(
                        xn,
                        gate_packed,
                        gate_sb,
                        up_packed,
                        up_sb,
                        down_packed,
                        down_sb,
                        ids,
                        weights,
                        *d_in,
                        *d_ff,
                        *d_out,
                    )
                }
            }
            CpuMoEExperts::PerExpert {
                experts,
                shared_experts,
            } => {
                let x_routed = match &self.latent {
                    Some(lat) => lat.down.gemv(xn),
                    None => xn.to_vec(),
                };
                let d_routed = x_routed.len();
                let mut y = vec![0.0_f32; d_routed];
                for (&eid, &w) in ids.iter().zip(weights.iter()) {
                    let e_out = eval_cpu_expert(&experts[eid as usize], &x_routed);
                    for (yv, &ev) in y.iter_mut().zip(e_out.iter()) {
                        *yv += w * ev;
                    }
                }
                let mut out = if let Some(ref lat) = self.latent {
                    let yn = rms_norm_cpu(&y, &lat.norm_w, 1, lat.latent_dim, 1e-5);
                    lat.up.gemv(&yn)
                } else {
                    y
                };
                for se in shared_experts {
                    let se_out = eval_cpu_expert(se, xn);
                    for (ov, &sv) in out.iter_mut().zip(se_out.iter()) {
                        *ov += sv;
                    }
                }
                out
            }
        }
    }

    /// Multi-token forward with optional `MoE-Spec` expert-union budget cap (used by `verify_block`).
    /// Returns `(outputs, active_unique_experts, per_token_routed_u16)`.
    pub fn forward_seq_with_budget(
        &self,
        xs: &[Vec<f32>],
        return_delta: bool,
        moe_budget: Option<usize>,
    ) -> (Vec<Vec<f32>>, usize, Vec<Vec<u16>>) {
        let n_tokens = xs.len();
        let e = self.n_experts;
        let k = self.top_k.min(e);
        let mut xns = Vec::with_capacity(n_tokens);
        let mut logits_2d = Vec::with_capacity(n_tokens);
        let mut probs_2d = Vec::with_capacity(n_tokens);

        for x in xs {
            let xn = rms_norm_cpu(x, &self.norm_w, 1, self.d_model, 1e-5);
            let logits = self.router.gemv(&xn);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&v| v / sum_e).collect();
            xns.push(xn);
            logits_2d.push(logits);
            probs_2d.push(probs);
        }

        let mut per_token_ids: Vec<Vec<usize>> = Vec::with_capacity(n_tokens);
        let mut union: HashSet<usize> = HashSet::new();
        for t in 0..n_tokens {
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| {
                let sa = match &self.route_bias {
                    Some(bias) => logits_2d[t][a] + bias[a],
                    None => probs_2d[t][a],
                };
                let sb = match &self.route_bias {
                    Some(bias) => logits_2d[t][b] + bias[b],
                    None => probs_2d[t][b],
                };
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            let mut topk: Vec<usize> = order.into_iter().take(k).collect();
            topk.sort_unstable();
            for &id in &topk {
                union.insert(id);
            }
            per_token_ids.push(topk);
        }

        if let Some(budget) = moe_budget {
            let cap = budget.max(k).min(e);
            if n_tokens > 1 && union.len() > cap {
                let mut scores = vec![0.0_f32; e];
                for p in &probs_2d {
                    for (idx, &val) in p.iter().enumerate() {
                        scores[idx] += val;
                    }
                }
                let mut all_ids: Vec<usize> = (0..e).collect();
                all_ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
                let allowed: HashSet<usize> = all_ids.into_iter().take(cap).collect();
                union.clear();
                for t in 0..n_tokens {
                    let mut order: Vec<usize> = allowed.iter().copied().collect();
                    order.sort_by(|&a, &b| {
                        let sa = match &self.route_bias {
                            Some(bias) => logits_2d[t][a] + bias[a],
                            None => probs_2d[t][a],
                        };
                        let sb = match &self.route_bias {
                            Some(bias) => logits_2d[t][b] + bias[b],
                            None => probs_2d[t][b],
                        };
                        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
                    });
                    let mut topk: Vec<usize> = order.into_iter().take(k).collect();
                    topk.sort_unstable();
                    for &id in &topk {
                        union.insert(id);
                    }
                    per_token_ids[t] = topk;
                }
            }
        }

        let n_shared_merged = match &self.experts {
            CpuMoEExperts::PackedW4 { .. } => self.n_shared,
            CpuMoEExperts::PerExpert { .. } => 0,
        };

        let mut outs = Vec::with_capacity(n_tokens);
        let mut routes_u16 = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let ids_usize = &per_token_ids[t];
            let denom: f32 = ids_usize.iter().map(|&id| probs_2d[t][id]).sum();
            let denom = if denom > 1e-12 { denom } else { 1.0 };
            let mut ids_u32: Vec<u32> = ids_usize.iter().map(|&id| id as u32).collect();
            let mut ws: Vec<f32> = ids_usize
                .iter()
                .map(|&id| probs_2d[t][id] / denom)
                .collect();
            routes_u16.push(ids_u32.iter().map(|&id| id as u16).collect());
            for s in 0..n_shared_merged {
                ids_u32.push((e + s) as u32);
                ws.push(1.0_f32);
            }
            let mut delta = self.eval_with_routes(&xns[t], &ids_u32, &ws);
            if !return_delta {
                for (dv, &xv) in delta.iter_mut().zip(xs[t].iter()) {
                    *dv += xv;
                }
            }
            outs.push(delta);
        }
        (outs, union.len(), routes_u16)
    }
}

#[cfg(any(feature = "burn-metal", feature = "burn-cuda"))]
pub mod gpu {
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeRuntime;
    use gorgon_kernels::common::gpu::{launch_rms_norm, launch_vec_add, launch_vec_copy_to_offset};
    use gorgon_kernels::moe_gemv::gpu::{
        launch_indexed_w4_moe, launch_indexed_w4_moe_batch_m, launch_indexed_w4_moe_epilogue,
        launch_indexed_w4_moe_topk_epilogue, launch_moe_router_topk,
    };
    use gorgon_kernels::moe_gemv::moe_router_topk_cpu;

    use super::CpuMoEBlock;
    use crate::engine::burn_engine::quant::gpu::{
        read_f32, read_i32, upload_f32, upload_i32, GemvEpilogue, GpuExpert, GpuLinear,
        GpuMoEExperts,
    };
    use crate::engine::burn_engine::quant::BurnWeightStore;
    use crate::engine::config::ModelConfig;
    use crate::error::Result;

    pub struct GpuLatentMoEProj<R: CubeRuntime> {
        pub down: GpuLinear<R>,
        pub norm_w: CubeTensor<R>,
        pub up: GpuLinear<R>,
        pub latent_dim: usize,
    }

    pub struct MoEGpuScratch<R: CubeRuntime> {
        pub norm_buf: CubeTensor<R>,
        pub router_logits_buf: CubeTensor<R>,
        pub expert_ids_buf: CubeTensor<R>,
        pub expert_weights_buf: CubeTensor<R>,
        pub moe_hidden_buf: CubeTensor<R>,
        pub out_buf: CubeTensor<R>,
        pub dummy_bias: CubeTensor<R>,
    }

    /// GPU-resident MoE block executing W4A16 top-k + shared experts in 3 launches with ZERO host syncs.
    pub struct GpuMoEBlock<R: CubeRuntime> {
        pub norm_w: CubeTensor<R>,
        pub router: GpuLinear<R>,
        pub latent: Option<GpuLatentMoEProj<R>>,
        pub experts: GpuMoEExperts<R>,
        pub route_bias: Option<CubeTensor<R>>,
        pub d_model: usize,
        pub n_experts: usize,
        pub top_k: usize,
        pub n_shared: usize,
    }

    fn eval_gpu_expert_fallback<R: CubeRuntime>(
        expert: &GpuExpert<R>,
        x: &CubeTensor<R>,
        dummy_bias: &CubeTensor<R>,
        dev: &R::Device,
    ) -> Result<Vec<f32>> {
        let d_ff = expert.gate.out_features();
        let d_out = expert.down.out_features();
        let g_buf = crate::engine::burn_engine::quant::gpu::zeros_f32(d_ff, dev);
        let u_buf = crate::engine::burn_engine::quant::gpu::zeros_f32(d_ff, dev);
        expert.gate.gemv(x, &g_buf, dummy_bias);
        expert.up.gemv(x, &u_buf, dummy_bias);
        let gv = read_f32(&g_buf, d_ff)?;
        let uv = read_f32(&u_buf, d_ff)?;
        let hidden: Vec<f32> = gv
            .iter()
            .zip(uv.iter())
            .map(|(&g, &u)| (g / (1.0_f32 + (-g).exp())) * u)
            .collect();
        let h_ct = upload_f32(&hidden, dev);
        let o_buf = crate::engine::burn_engine::quant::gpu::zeros_f32(d_out, dev);
        expert.down.gemv(&h_ct, &o_buf, dummy_bias);
        read_f32(&o_buf, d_out)
    }

    impl<R: CubeRuntime> GpuMoEBlock<R> {
        pub fn load(
            store: &BurnWeightStore,
            prefix: &str,
            config: &ModelConfig,
            route_bias: Option<Vec<f32>>,
            dev: &R::Device,
        ) -> Result<Self> {
            let cpu = CpuMoEBlock::load(store, prefix, config, route_bias)?;
            let norm_w = upload_f32(&cpu.norm_w, dev);
            let router = GpuLinear::from_cpu(&cpu.router, dev);
            let latent = cpu.latent.as_ref().map(|l| GpuLatentMoEProj {
                down: GpuLinear::from_cpu(&l.down, dev),
                norm_w: upload_f32(&l.norm_w, dev),
                up: GpuLinear::from_cpu(&l.up, dev),
                latent_dim: l.latent_dim,
            });
            let experts = GpuMoEExperts::from_cpu(&cpu.experts, dev);
            let route_bias = cpu.route_bias.as_ref().map(|b| upload_f32(b, dev));
            Ok(Self {
                norm_w,
                router,
                latent,
                experts,
                route_bias,
                d_model: cpu.d_model,
                n_experts: cpu.n_experts,
                top_k: cpu.top_k,
                n_shared: cpu.n_shared,
            })
        }

        /// Deduplicated batched `M`-token (`batch_m in 2..=4`) W4A16 MoE GPU forward:
        /// reads every active expert weight AT MOST ONCE across all `M` tokens.
        #[allow(clippy::too_many_arguments)]
        pub fn step_batch_m_gpu(
            &self,
            x: &CubeTensor<R>,
            scratch: &MoEGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            batch_m: usize,
            pre_normed: bool,
            out_stride: usize,
            epilogue: GemvEpilogue<'_, R>,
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
            self.router.gemm_m_epilogue(
                &scratch.norm_buf,
                &scratch.router_logits_buf,
                &scratch.dummy_bias,
                self.d_model,
                self.n_experts,
                0,
                batch_m,
                GemvEpilogue::Store { out_offset: 0 },
            );
            let (rb_ref, has_bias) = match &self.route_bias {
                Some(b) => (b, true),
                None => (&scratch.dummy_bias, false),
            };
            let k_routed = self.top_k.min(self.n_experts);
            let GpuMoEExperts::PackedW4(pw4) = &self.experts else {
                unreachable!("step_batch_m_gpu requires PackedW4 experts");
            };
            let (res_ref, out_off, ep_mode) = match epilogue {
                GemvEpilogue::Store { out_offset } => (&scratch.norm_buf, out_offset, 0u32),
                GemvEpilogue::AddResidual {
                    residual,
                    out_offset,
                } => (residual, out_offset, 1u32),
                GemvEpilogue::AccumInplace { out_offset } => (&scratch.norm_buf, out_offset, 2u32),
                GemvEpilogue::AddResidualAndStoreAccum { .. }
                | GemvEpilogue::AddResidualAndAccumInplace { .. } => {
                    unreachable!("MoE does not use dual-output epilogue")
                }
            };
            launch_indexed_w4_moe_batch_m(
                &scratch.norm_buf,
                &scratch.router_logits_buf,
                rb_ref,
                &pw4.gate_packed,
                &pw4.gate_sb,
                &pw4.up_packed,
                &pw4.up_sb,
                &pw4.down_packed,
                &pw4.down_sb,
                &scratch.expert_ids_buf,
                &scratch.expert_weights_buf,
                &scratch.moe_hidden_buf,
                res_ref,
                out_dst,
                out_off,
                out_stride,
                self.n_experts,
                k_routed,
                self.n_shared,
                pw4.d_in,
                pw4.d_ff,
                pw4.d_out,
                batch_m,
                has_bias,
                ep_mode,
            );
        }

        /// Zero-host-sync `M=1` MoE step on GPU when experts are 3D-packed W4A16 (fast path)
        /// with fused router GEMV+topk, fused residual/BlockAttnRes epilogue, and optional
        /// pre-normalized input (`pre_normed == true` reuses `scratch.norm_buf`).
        #[allow(clippy::too_many_arguments)]
        pub fn step_gpu_epilogue(
            &self,
            x: &CubeTensor<R>,
            scratch: &MoEGpuScratch<R>,
            out_dst: &CubeTensor<R>,
            pre_normed: bool,
            epilogue: GemvEpilogue<'_, R>,
            capture_routing: bool,
        ) -> Result<Option<Vec<u16>>> {
            if !pre_normed {
                launch_rms_norm(x, &self.norm_w, &scratch.norm_buf, 1, self.d_model, 1e-5);
            }
            let (rb_ref, has_bias) = match &self.route_bias {
                Some(b) => (b, true),
                None => (&scratch.dummy_bias, false),
            };
            let k_routed = self.top_k.min(self.n_experts);
            let n_shared_merged = match &self.experts {
                GpuMoEExperts::PackedW4(_) => self.n_shared,
                GpuMoEExperts::PerExpert { .. } => 0,
            };

            // Zero-host-sync GPU top-k kernel supports 1 <= n_experts <= 128 and top_k <= 16.
            // Keep router GEMV multi-workgroup so all GPU cores participate on `[n_experts, d_model]`.
            self.router.gemv(
                &scratch.norm_buf,
                &scratch.router_logits_buf,
                &scratch.dummy_bias,
            );
            if !capture_routing
                && (1..=32).contains(&self.n_experts)
                && k_routed <= 16
                && k_routed + n_shared_merged <= 24
            {
                if let (GpuMoEExperts::PackedW4(pw4), None) = (&self.experts, &self.latent) {
                    let (res_ref, out_off, ep_mode) = match epilogue {
                        GemvEpilogue::Store { out_offset } => (&scratch.norm_buf, out_offset, 0u32),
                        GemvEpilogue::AddResidual {
                            residual,
                            out_offset,
                        } => (residual, out_offset, 1u32),
                        GemvEpilogue::AccumInplace { out_offset } => {
                            (&scratch.norm_buf, out_offset, 2u32)
                        }
                        GemvEpilogue::AddResidualAndStoreAccum { .. }
                        | GemvEpilogue::AddResidualAndAccumInplace { .. } => {
                            unreachable!("MoE does not use dual-output epilogue")
                        }
                    };
                    launch_indexed_w4_moe_topk_epilogue(
                        &scratch.norm_buf,
                        &scratch.router_logits_buf,
                        rb_ref,
                        &pw4.gate_packed,
                        &pw4.gate_sb,
                        &pw4.up_packed,
                        &pw4.up_sb,
                        &pw4.down_packed,
                        &pw4.down_sb,
                        &scratch.expert_ids_buf,
                        &scratch.expert_weights_buf,
                        &scratch.moe_hidden_buf,
                        res_ref,
                        out_dst,
                        out_off,
                        self.n_experts,
                        k_routed,
                        n_shared_merged,
                        has_bias,
                        pw4.d_in,
                        pw4.d_ff,
                        pw4.d_out,
                        ep_mode,
                    );
                    return Ok(None);
                }
            }
            let (ids_ct_fallback, ws_ct_fallback, captured) = if (1..=128).contains(&self.n_experts)
                && k_routed <= 16
            {
                launch_moe_router_topk(
                    &scratch.router_logits_buf,
                    rb_ref,
                    &scratch.expert_ids_buf,
                    &scratch.expert_weights_buf,
                    self.n_experts,
                    k_routed,
                    n_shared_merged,
                    has_bias,
                );
                let cap = if capture_routing {
                    let ids = read_i32(&scratch.expert_ids_buf, k_routed)?;
                    Some(ids.into_iter().map(|v| v as u16).collect())
                } else {
                    None
                };
                (None, None, cap)
            } else {
                let logits_h = read_f32(&scratch.router_logits_buf, self.n_experts)?;
                let bias_h = match &self.route_bias {
                    Some(b) => Some(read_f32(b, self.n_experts)?),
                    None => None,
                };
                let (ids_u32, ws_f32) =
                    moe_router_topk_cpu(&logits_h, bias_h.as_deref(), k_routed, n_shared_merged);
                let cap = if capture_routing {
                    Some(ids_u32[..k_routed].iter().map(|&id| id as u16).collect())
                } else {
                    None
                };
                let ids_i32: Vec<i32> = ids_u32.iter().map(|&id| id as i32).collect();
                let dev = &x.device;
                (
                    Some(upload_i32(&ids_i32, dev)),
                    Some(upload_f32(&ws_f32, dev)),
                    cap,
                )
            };
            let expert_ids_ref = ids_ct_fallback.as_ref().unwrap_or(&scratch.expert_ids_buf);
            let expert_weights_ref = ws_ct_fallback
                .as_ref()
                .unwrap_or(&scratch.expert_weights_buf);

            match (&self.experts, &self.latent) {
                (GpuMoEExperts::PackedW4(pw4), None) => {
                    let k_active = k_routed + n_shared_merged;
                    let (res_ref, out_off, ep_mode) = match epilogue {
                        GemvEpilogue::Store { out_offset } => (&scratch.norm_buf, out_offset, 0u32),
                        GemvEpilogue::AddResidual {
                            residual,
                            out_offset,
                        } => (residual, out_offset, 1u32),
                        GemvEpilogue::AccumInplace { out_offset } => {
                            (&scratch.norm_buf, out_offset, 2u32)
                        }
                        GemvEpilogue::AddResidualAndStoreAccum { .. }
                        | GemvEpilogue::AddResidualAndAccumInplace { .. } => {
                            unreachable!("MoE does not use dual-output epilogue")
                        }
                    };
                    launch_indexed_w4_moe_epilogue(
                        &scratch.norm_buf,
                        &pw4.gate_packed,
                        &pw4.gate_sb,
                        &pw4.up_packed,
                        &pw4.up_sb,
                        &pw4.down_packed,
                        &pw4.down_sb,
                        expert_ids_ref,
                        expert_weights_ref,
                        &scratch.moe_hidden_buf,
                        res_ref,
                        out_dst,
                        out_off,
                        pw4.d_in,
                        pw4.d_ff,
                        pw4.d_out,
                        k_active,
                        ep_mode,
                    );
                }
                (GpuMoEExperts::PackedW4(pw4), Some(lat)) => {
                    let dev = &x.device;
                    let xr_buf =
                        crate::engine::burn_engine::quant::gpu::zeros_f32(lat.latent_dim, dev);
                    lat.down
                        .gemv(&scratch.norm_buf, &xr_buf, &scratch.dummy_bias);
                    let y_lat = crate::engine::burn_engine::quant::gpu::zeros_f32(pw4.d_out, dev);
                    launch_indexed_w4_moe(
                        &xr_buf,
                        &pw4.gate_packed,
                        &pw4.gate_sb,
                        &pw4.up_packed,
                        &pw4.up_sb,
                        &pw4.down_packed,
                        &pw4.down_sb,
                        expert_ids_ref,
                        expert_weights_ref,
                        &scratch.moe_hidden_buf,
                        &y_lat,
                        pw4.d_in,
                        pw4.d_ff,
                        pw4.d_out,
                        k_routed,
                    );
                    let y_norm =
                        crate::engine::burn_engine::quant::gpu::zeros_f32(lat.latent_dim, dev);
                    launch_rms_norm(&y_lat, &lat.norm_w, &y_norm, 1, lat.latent_dim, 1e-5);
                    lat.up
                        .gemv_epilogue(&y_norm, out_dst, &scratch.dummy_bias, epilogue);
                }
                (
                    GpuMoEExperts::PerExpert {
                        experts,
                        shared_experts,
                    },
                    lat_opt,
                ) => {
                    let dev = &x.device;
                    let ids = read_i32(expert_ids_ref, k_routed)?;
                    let ws = read_f32(expert_weights_ref, k_routed)?;
                    let (x_routed_ct, d_routed) = if let Some(lat) = lat_opt {
                        let xr =
                            crate::engine::burn_engine::quant::gpu::zeros_f32(lat.latent_dim, dev);
                        lat.down.gemv(&scratch.norm_buf, &xr, &scratch.dummy_bias);
                        (xr, lat.latent_dim)
                    } else {
                        (scratch.norm_buf.clone(), self.d_model)
                    };
                    let mut y = vec![0.0_f32; d_routed];
                    for (&eid, &w) in ids.iter().zip(ws.iter()) {
                        let e_out = eval_gpu_expert_fallback(
                            &experts[eid as usize],
                            &x_routed_ct,
                            &scratch.dummy_bias,
                            dev,
                        )?;
                        for (yv, &ev) in y.iter_mut().zip(e_out.iter()) {
                            *yv += w * ev;
                        }
                    }
                    let mut out_host = if let Some(lat) = lat_opt {
                        let y_ct = upload_f32(&y, dev);
                        let yn_ct =
                            crate::engine::burn_engine::quant::gpu::zeros_f32(lat.latent_dim, dev);
                        launch_rms_norm(&y_ct, &lat.norm_w, &yn_ct, 1, lat.latent_dim, 1e-5);
                        let up_ct =
                            crate::engine::burn_engine::quant::gpu::zeros_f32(self.d_model, dev);
                        lat.up.gemv(&yn_ct, &up_ct, &scratch.dummy_bias);
                        read_f32(&up_ct, self.d_model)?
                    } else {
                        y
                    };
                    for se in shared_experts {
                        let se_out = eval_gpu_expert_fallback(
                            se,
                            &scratch.norm_buf,
                            &scratch.dummy_bias,
                            dev,
                        )?;
                        for (ov, &sv) in out_host.iter_mut().zip(se_out.iter()) {
                            *ov += sv;
                        }
                    }
                    let delta_ct = upload_f32(&out_host, dev);
                    match epilogue {
                        GemvEpilogue::Store { out_offset } => {
                            launch_vec_copy_to_offset(&delta_ct, out_dst, out_offset, self.d_model);
                        }
                        GemvEpilogue::AddResidual {
                            residual,
                            out_offset,
                        } => {
                            if out_offset == 0 {
                                launch_vec_add(residual, &delta_ct, out_dst, self.d_model);
                            } else {
                                launch_vec_add(residual, &delta_ct, &scratch.out_buf, self.d_model);
                                launch_vec_copy_to_offset(
                                    &scratch.out_buf,
                                    out_dst,
                                    out_offset,
                                    self.d_model,
                                );
                            }
                        }
                        GemvEpilogue::AccumInplace { out_offset } => {
                            gorgon_kernels::common::gpu::launch_vec_slice_copy(
                                out_dst,
                                &scratch.out_buf,
                                out_offset,
                                self.d_model,
                            );
                            gorgon_kernels::common::gpu::launch_vec_add_inplace(
                                &delta_ct,
                                &scratch.out_buf,
                                self.d_model,
                            );
                            launch_vec_copy_to_offset(&delta_ct, out_dst, out_offset, self.d_model);
                        }
                        GemvEpilogue::AddResidualAndStoreAccum { .. }
                        | GemvEpilogue::AddResidualAndAccumInplace { .. } => {
                            unreachable!("MoE does not use dual-output epilogue")
                        }
                    }
                }
            }
            Ok(captured)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CpuMoEBlock;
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

    fn toy_moe_config(n_shared: usize, latent_dim: Option<usize>) -> ModelConfig {
        let latent_json = match latent_dim {
            Some(d) => d.to_string(),
            None => "null".to_string(),
        };
        serde_json::from_str(&format!(
            r#"{{
                "d_model": 64,
                "n_layers": 1,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 64,
                "chunk_size": 4,
                "block_mode": "paired",
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": {n_shared},
                "moe_d_ff": 64,
                "moe_latent_dim": {latent_json}
            }}"#
        ))
        .unwrap()
    }

    #[test]
    fn cpu_moe_dense_w4_latent_step_vs_seq_and_budget_cap() {
        let cases = [
            (
                "dense_shared1",
                false,
                1usize,
                None,
                Some(vec![0.1, -0.2, 0.05, 0.15]),
            ),
            (
                "w4_shared1",
                true,
                1usize,
                None,
                Some(vec![-0.1, 0.2, -0.05, 0.0]),
            ),
            ("w4_shared0", true, 0usize, None, None),
            (
                "latent_shared1",
                false,
                1usize,
                Some(32usize),
                Some(vec![0.05, -0.1, 0.2, -0.05]),
            ),
        ];

        for (label, quantize_w4, n_shared, latent_dim, route_bias) in cases {
            let mut cfg = toy_moe_config(n_shared, latent_dim);
            let bytes = build_random_safetensors_for_test(&mut cfg, quantize_w4, 6262);
            let store = BurnWeightStore::from_bytes(bytes, cfg.quant.clone()).unwrap();
            let block = CpuMoEBlock::load(&store, "layers.0.moe", &cfg, route_bias).unwrap();

            let xs: Vec<Vec<f32>> = (0..6usize)
                .map(|t| {
                    (0..cfg.d_model)
                        .map(|i| (((t * 31 + i * 7 + 3) as f32) * 0.11).sin() * 0.8)
                        .collect()
                })
                .collect();

            // Unbudgeted forward_seq_with_budget matches single-token step
            let (seq_outs, active_unbudgeted, seq_routes) =
                block.forward_seq_with_budget(&xs, false, None);
            assert!(active_unbudgeted >= cfg.top_k && active_unbudgeted <= cfg.n_experts);
            assert_eq!(seq_outs.len(), xs.len());
            assert_eq!(seq_routes.len(), xs.len());

            for (t, x) in xs.iter().enumerate() {
                let (step_out, step_route) = block.step(x, false);
                let (step_delta, _) = block.step(x, true);
                let recon: Vec<f32> = step_delta
                    .iter()
                    .zip(x.iter())
                    .map(|(d, v)| d + v)
                    .collect();
                assert!(
                    max_rel_err(&recon, &step_out) <= 1e-5,
                    "{label}: return_delta mismatch at t={t}"
                );
                assert!(
                    max_rel_err(&seq_outs[t], &step_out) <= 1e-4,
                    "{label}: step vs forward_seq_with_budget mismatch at t={t}"
                );
                assert_eq!(step_route.len(), cfg.top_k);
                assert!(step_route.iter().all(|&id| (id as usize) < cfg.n_experts));
                let mut sorted_step = step_route.clone();
                sorted_step.sort_unstable();
                assert_eq!(
                    seq_routes[t], sorted_step,
                    "{label}: captured u16 route IDs mismatch at t={t}"
                );
            }

            // Setting moe_budget < n_experts caps active unique routed experts
            let budget = 2usize;
            assert!(
                active_unbudgeted > budget,
                "{label}: active_unbudgeted={active_unbudgeted} did not exceed budget={budget}; budget cap would be vacuous"
            );
            let (budget_outs, active_budgeted, budget_routes) =
                block.forward_seq_with_budget(&xs, false, Some(budget));
            assert!(
                active_budgeted <= budget,
                "{label}: active_budgeted={active_budgeted} exceeded budget={budget}"
            );
            assert!(budget_outs
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite())));
            assert!(
                budget_routes
                    .iter()
                    .all(|r| r.len() == cfg.top_k
                        && r.iter().all(|&id| (id as usize) < cfg.n_experts))
            );
        }
    }
}
