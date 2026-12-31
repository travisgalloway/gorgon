//! Burn + CubeCL inference engine (`BurnGorgonEngine`) for Gorgon `0.1.0`.
//!
//! Executes W4A16/W8A16 `group_size=64` GEMVs, GPU-indexed batched active-expert MoE, and fused
//! Mamba-2 `M=1` recurrent decode steps via `gorgon-kernels` under `unsafe_code = "forbid"`.

pub mod attention;
pub mod engram;
pub mod gdn2;
pub mod mamba2;
pub mod model;
pub mod moe;
pub mod quant;

pub use model::{
    BurnEngineState, BurnGorgonEngine, BurnLayerReplay, BurnLayerState, BurnReplayBuffer,
};
pub use quant::BurnDevice;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use safetensors::tensor::{Dtype as StDtype, TensorView};

    use super::*;
    use crate::engine::burn_engine::quant::BurnWeightStore;
    use crate::engine::config::ModelConfig;
    use crate::engine::quant::{mlx_affine_quantize, EngramTable, WeightStore};
    use crate::engine::{CandleGorgonEngine, Engine, RolloutGroupRequest};

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    }

    fn u32_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Deterministic PRNG for building portable safetensors fixtures shared by Candle and Burn.
    struct FixtureRng(u64);
    impl FixtureRng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    struct FixtureBuilder {
        rng: FixtureRng,
        quantize_w4: bool,
        raw_f32: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        raw_u32: BTreeMap<String, (Vec<usize>, Vec<u32>)>,
        raw_f16: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        raw_i8: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
        quant_targets: BTreeMap<String, u8>,
    }

    impl FixtureBuilder {
        fn new(quantize_w4: bool, seed: u64) -> Self {
            Self {
                rng: FixtureRng(seed),
                quantize_w4,
                raw_f32: BTreeMap::new(),
                raw_u32: BTreeMap::new(),
                raw_f16: BTreeMap::new(),
                raw_i8: BTreeMap::new(),
                quant_targets: BTreeMap::new(),
            }
        }

        fn add_linear(&mut self, name: &str, rows: usize, cols: usize, scale: f32, allow_q4: bool) {
            let w = self.rng.vec(rows * cols, scale);
            if self.quantize_w4 && allow_q4 && cols.is_multiple_of(64) {
                let (packed, scales, biases) = mlx_affine_quantize(&w, rows, cols, 4, 64).unwrap();
                self.raw_u32
                    .insert(format!("{name}.weight"), (vec![rows, cols / 8], packed));
                self.raw_f16
                    .insert(format!("{name}.scales"), (vec![rows, cols / 64], scales));
                self.raw_f16
                    .insert(format!("{name}.biases"), (vec![rows, cols / 64], biases));
                self.quant_targets.insert(name.to_string(), 4u8);
            } else {
                self.raw_f32
                    .insert(format!("{name}.weight"), (vec![rows, cols], w));
            }
        }
    }

    /// Build a complete portable safetensors checkpoint (optionally W4A16 quantized for linears)
    /// matching `ModelConfig` so both `CandleGorgonEngine` and `BurnGorgonEngine` load the exact
    /// same weights.
    fn build_fixture_safetensors(
        config: &mut ModelConfig,
        quantize_w4: bool,
        seed: u64,
    ) -> Vec<u8> {
        let mut fb = FixtureBuilder::new(quantize_w4, seed);

        let d = config.d_model;
        let d_inner = config.d_inner();
        let d_state = config.d_state;
        let dt_rank = config.dt_rank_resolved();
        let n_heads = config.n_heads();

        // Embedding (dense or W8A16 if quantize_w4)
        let emb = fb.rng.vec(config.vocab_size * d, 1.0 / (d as f32).sqrt());
        if quantize_w4 && d.is_multiple_of(64) {
            let (packed, scales, biases) =
                mlx_affine_quantize(&emb, config.vocab_size, d, 8, 64).unwrap();
            fb.raw_u32.insert(
                "embedding.weight".to_string(),
                (vec![config.vocab_size, d / 4], packed),
            );
            fb.raw_f16.insert(
                "embedding.scales".to_string(),
                (vec![config.vocab_size, d / 64], scales),
            );
            fb.raw_f16.insert(
                "embedding.biases".to_string(),
                (vec![config.vocab_size, d / 64], biases),
            );
            fb.quant_targets.insert("embedding".to_string(), 8u8);
        } else {
            fb.raw_f32.insert(
                "embedding.weight".to_string(),
                (vec![config.vocab_size, d], emb),
            );
        }

        for i in 0..config.n_layers {
            let prefix = format!("layers.{i}");
            let mixer_prefix = if config.block_mode == "paired" {
                format!("{prefix}.mixer")
            } else {
                prefix.clone()
            };
            if config.is_attention_layer(i) {
                let n_ah = config.n_attn_heads_resolved();
                let n_kv = config.n_kv_heads_resolved();
                let hd = config.attn_head_dim();
                fb.raw_f32.insert(
                    format!("{mixer_prefix}.norm.weight"),
                    (vec![d], vec![1.0; d]),
                );
                fb.add_linear(
                    &format!("{mixer_prefix}.qkv_proj"),
                    (n_ah + 2 * n_kv) * hd,
                    d,
                    0.08,
                    true,
                );
                if config.attn_qk_norm {
                    fb.raw_f32.insert(
                        format!("{mixer_prefix}.q_norm.weight"),
                        (vec![hd], vec![1.0; hd]),
                    );
                    fb.raw_f32.insert(
                        format!("{mixer_prefix}.k_norm.weight"),
                        (vec![hd], vec![1.0; hd]),
                    );
                }
                if config.attn_output_gate {
                    fb.add_linear(&format!("{mixer_prefix}.g_proj"), n_ah * hd, d, 0.08, true);
                }
                fb.add_linear(&format!("{mixer_prefix}.o_proj"), d, n_ah * hd, 0.08, true);
            } else {
                fb.raw_f32.insert(
                    format!("{mixer_prefix}.norm.weight"),
                    (vec![d], vec![1.0; d]),
                );
                fb.add_linear(
                    &format!("{mixer_prefix}.in_proj"),
                    2 * d_inner,
                    d,
                    0.08,
                    true,
                );
                let cw = fb.rng.vec(d_inner * config.d_conv, 0.15);
                let cb = fb.rng.vec(d_inner, 0.05);
                fb.raw_f32.insert(
                    format!("{mixer_prefix}.conv.weight"),
                    (vec![d_inner, 1, config.d_conv], cw),
                );
                fb.raw_f32
                    .insert(format!("{mixer_prefix}.conv.bias"), (vec![d_inner], cb));
                fb.add_linear(
                    &format!("{mixer_prefix}.ssm.x_proj"),
                    dt_rank + 2 * d_state,
                    d_inner,
                    0.08,
                    true,
                );
                fb.add_linear(
                    &format!("{mixer_prefix}.ssm.dt_proj"),
                    n_heads,
                    dt_rank,
                    0.08,
                    false,
                );
                fb.raw_f32.insert(
                    format!("{mixer_prefix}.ssm.dt_proj.bias"),
                    (vec![n_heads], vec![-1.5; n_heads]),
                );
                let alog = fb.rng.vec(n_heads, 0.2);
                fb.raw_f32
                    .insert(format!("{mixer_prefix}.ssm.A_log"), (vec![n_heads], alog));
                fb.raw_f32.insert(
                    format!("{mixer_prefix}.ssm.D"),
                    (vec![n_heads], vec![1.0; n_heads]),
                );
                fb.add_linear(&format!("{mixer_prefix}.out_proj"), d, d_inner, 0.08, true);
            }

            if config.block_mode == "paired" || config.is_moe_layer(i) {
                let moe_prefix = if config.block_mode == "paired" {
                    format!("{prefix}.moe")
                } else {
                    prefix.clone()
                };
                let d_ff = config.moe_d_ff_resolved();
                let d_exp = config.moe_expert_dim();
                fb.raw_f32
                    .insert(format!("{moe_prefix}.norm.weight"), (vec![d], vec![1.0; d]));
                fb.add_linear(
                    &format!("{moe_prefix}.router"),
                    config.n_experts,
                    d,
                    0.1,
                    false,
                );
                if let Some(ldim) = config.moe_latent_dim {
                    fb.add_linear(&format!("{moe_prefix}.latent_down"), ldim, d, 0.08, false);
                    fb.raw_f32.insert(
                        format!("{moe_prefix}.latent_norm.weight"),
                        (vec![ldim], vec![1.0; ldim]),
                    );
                    fb.add_linear(&format!("{moe_prefix}.latent_up"), d, ldim, 0.08, false);
                }
                for e in 0..config.n_experts {
                    fb.add_linear(
                        &format!("{moe_prefix}.experts.{e}.gate"),
                        d_ff,
                        d_exp,
                        0.08,
                        true,
                    );
                    fb.add_linear(
                        &format!("{moe_prefix}.experts.{e}.up"),
                        d_ff,
                        d_exp,
                        0.08,
                        true,
                    );
                    fb.add_linear(
                        &format!("{moe_prefix}.experts.{e}.down"),
                        d_exp,
                        d_ff,
                        0.08,
                        true,
                    );
                }
                for s in 0..config.n_shared_experts {
                    fb.add_linear(
                        &format!("{moe_prefix}.shared_experts.{s}.gate"),
                        d_ff,
                        d,
                        0.08,
                        true,
                    );
                    fb.add_linear(
                        &format!("{moe_prefix}.shared_experts.{s}.up"),
                        d_ff,
                        d,
                        0.08,
                        true,
                    );
                    fb.add_linear(
                        &format!("{moe_prefix}.shared_experts.{s}.down"),
                        d,
                        d_ff,
                        0.08,
                        true,
                    );
                }
            }
        }

        if config.use_engram {
            if let Some(ref elayers) = config.engram_layers {
                for (e_idx, _) in elayers.iter().enumerate() {
                    let ep = format!("engram_blocks.{e_idx}");
                    for t in 0..config.engram_n_tables() {
                        let w = fb
                            .rng
                            .vec(config.engram_table_size * config.engram_head_dim, 0.1);
                        let tbl = EngramTable::quantize_rowwise_int8(
                            &w,
                            config.engram_table_size,
                            config.engram_head_dim,
                        )
                        .unwrap();
                        if let EngramTable::Int8 {
                            weights, scales, ..
                        } = tbl
                        {
                            fb.raw_i8.insert(
                                format!("{ep}.engram_tables.{t}.weight"),
                                (
                                    vec![config.engram_table_size, config.engram_head_dim],
                                    weights.into_iter().map(|x| x as u8).collect(),
                                ),
                            );
                            fb.raw_f16.insert(
                                format!("{ep}.engram_tables.{t}.scales"),
                                (vec![config.engram_table_size], scales),
                            );
                        }
                    }
                    let d_eng = config.engram_d_engram();
                    fb.add_linear(&format!("{ep}.w_k"), d, d_eng, 0.08, false);
                    fb.add_linear(&format!("{ep}.w_v"), d, d_eng, 0.08, false);
                    fb.raw_f32
                        .insert(format!("{ep}.norm_h.weight"), (vec![d], vec![1.0; d]));
                    fb.raw_f32
                        .insert(format!("{ep}.norm_k.weight"), (vec![d], vec![1.0; d]));
                    if config.engram_conv_width > 0 {
                        fb.raw_f32
                            .insert(format!("{ep}.norm_u.weight"), (vec![d], vec![1.0; d]));
                        let ecw = fb.rng.vec(d * config.engram_conv_width, 0.15);
                        fb.raw_f32.insert(
                            format!("{ep}.conv.weight"),
                            (vec![d, 1, config.engram_conv_width], ecw),
                        );
                        fb.raw_f32
                            .insert(format!("{ep}.conv.bias"), (vec![d], vec![0.0; d]));
                    }
                }
            }
        }

        if config.use_block_attn_res {
            fb.raw_f32.insert(
                "attn_res.key_norm.weight".to_string(),
                (vec![d], vec![1.0; d]),
            );
            for r in 0..config.attn_res_n_reads() {
                let q = fb.rng.vec(d, 0.05);
                fb.raw_f32
                    .insert(format!("attn_res.queries.{r}.weight"), (vec![d], q));
            }
        }

        fb.raw_f32
            .insert("norm_f.weight".to_string(), (vec![d], vec![1.0; d]));
        if !config.tie_embeddings {
            fb.add_linear("lm_head", config.vocab_size, d, 0.08, true);
        }

        if !fb.quant_targets.is_empty() {
            config.quant = Some(crate::engine::config::QuantConfig {
                mode: "affine".to_string(),
                group_size: 64,
                targets: fb.quant_targets,
                engram_int8: None,
            });
        }

        let mut owned_bytes: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for (k, (sh, v)) in fb.raw_f32 {
            owned_bytes.insert(k, (StDtype::F32, sh, f32_bytes(&v)));
        }
        for (k, (sh, v)) in fb.raw_u32 {
            owned_bytes.insert(k, (StDtype::U32, sh, u32_bytes(&v)));
        }
        for (k, (sh, v)) in fb.raw_f16 {
            owned_bytes.insert(k, (StDtype::F16, sh, f16_bytes(&v)));
        }
        for (k, (sh, v)) in fb.raw_i8 {
            owned_bytes.insert(k, (StDtype::I8, sh, v));
        }

        let views: BTreeMap<String, TensorView<'_>> = owned_bytes
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (k.clone(), TensorView::new(*dt, sh.clone(), bytes).unwrap())
            })
            .collect();
        safetensors::serialize(&views, &None).unwrap()
    }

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

    fn full_arch_config(use_block_attn_res: bool) -> ModelConfig {
        serde_json::from_str(&format!(
            r#"{{
                "d_model": 64,
                "n_layers": 4,
                "d_state": 16,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "chunk_size": 4,
                "block_mode": "paired",
                "attn_layers": [3],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "rope_base": 1000000.0,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1,
                "moe_d_ff": 64,
                "use_engram": true,
                "engram_layers": [1],
                "engram_orders": [2, 3],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 61,
                "engram_conv_width": 4,
                "use_block_attn_res": {use_block_attn_res},
                "attn_res_block_size": 2,
                "attn_res_granularity": "sublayer"
            }}"#
        ))
        .unwrap()
    }

    fn assert_burn_vs_candle_parity(device: BurnDevice, quantize_w4: bool, use_attn_res: bool) {
        let mut cfg = full_arch_config(use_attn_res);
        let st_bytes = build_fixture_safetensors(&mut cfg, quantize_w4, 4242);

        let candle_store = WeightStore::from_bytes(
            st_bytes.clone(),
            cfg.quant.clone(),
            candle_core::Device::Cpu,
        )
        .unwrap();
        let mut candle = CandleGorgonEngine::load_from_store(cfg.clone(), &candle_store).unwrap();

        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut burn = BurnGorgonEngine::load_from_store(cfg, &burn_store, device).unwrap();

        let tokens = [5u32, 17, 42, 3, 88, 12];

        // 1. Burn prefill vs Candle prefill
        let (c_pre, _) = candle.prefill(&tokens).unwrap();
        let (b_pre, _) = burn.prefill(&tokens).unwrap();
        let pre_err = max_rel_err(b_pre.as_slice(), c_pre.as_slice());
        assert!(
            pre_err <= 1e-4,
            "Burn({device:?}, q4={quantize_w4}, attn_res={use_attn_res}) vs Candle prefill rel_err={pre_err}"
        );

        // 2. Burn forward == step
        let mut b_st = burn.init_state().unwrap();
        let mut b_step_all = Vec::new();
        for &tok in &tokens {
            let l = burn.step(tok, &mut b_st).unwrap();
            b_step_all.extend_from_slice(l.as_slice());
        }
        let fwd_step_err = max_rel_err(&b_step_all, b_pre.as_slice());
        assert!(
            fwd_step_err <= 1e-4,
            "Burn({device:?}) forward == step rel_err={fwd_step_err}"
        );

        // 3. Snapshot / restore + suffix prefill + ReplaySSM rollback parity vs Candle
        let (_, c_st0) = candle.prefill(&tokens[..3]).unwrap();
        let c_snap = candle.snapshot(&c_st0);
        let mut c_restored = candle.restore(&c_snap);
        let c_suf = candle
            .prefill_with_state(&tokens[3..], &mut c_restored)
            .unwrap();

        let (_, b_st0) = burn.prefill(&tokens[..3]).unwrap();
        let b_snap = burn.snapshot(&b_st0);
        let mut b_restored = burn.restore(&b_snap);
        let b_suf = burn
            .prefill_with_state(&tokens[3..], &mut b_restored)
            .unwrap();
        let suf_err = max_rel_err(b_suf.as_slice(), c_suf.as_slice());
        assert!(suf_err <= 1e-4, "suffix prefill parity rel_err={suf_err}");

        let draft = [11u32, 22, 33, 44];
        let c_vo = candle.verify_block(&draft, &mut c_restored, None).unwrap();
        candle
            .commit_verify_block(&mut c_restored, &c_vo.replay, 2)
            .unwrap();
        let c_next = candle.step(7, &mut c_restored).unwrap();

        let b_vo = burn.verify_block(&draft, &mut b_restored, None).unwrap();
        burn.commit_verify_block(&mut b_restored, &b_vo.replay, 2)
            .unwrap();
        let b_next = burn.step(7, &mut b_restored).unwrap();
        let rb_err = max_rel_err(b_next.as_slice(), c_next.as_slice());
        assert!(rb_err <= 1e-4, "ReplaySSM rollback parity rel_err={rb_err}");

        // 4. Grouped RLVR rollout_group parity
        let req = RolloutGroupRequest {
            prompt_ids: tokens[..4].to_vec(),
            group_size: 2,
            max_new_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            eos_ids: vec![],
            seeds: vec![101, 202],
            return_logprobs: true,
            return_routing: true,
        };
        let c_rg = candle.rollout_group(&req, None).unwrap();
        let b_rg = burn.rollout_group(&req, None).unwrap();
        assert_eq!(b_rg.lanes.len(), 2);
        assert_eq!(b_rg.lanes[0].token_ids, c_rg.lanes[0].token_ids);
        assert_eq!(
            b_rg.routing.as_ref().unwrap().data,
            c_rg.routing.as_ref().unwrap().data
        );
    }

    #[test]
    fn cpu_burn_vs_candle_parity_dense_and_w4_and_attn_res() {
        assert_burn_vs_candle_parity(BurnDevice::Cpu, false, false);
        assert_burn_vs_candle_parity(BurnDevice::Cpu, true, false);
        assert_burn_vs_candle_parity(BurnDevice::Cpu, false, true);
    }

    #[test]
    fn cpu_burn_verify_block_with_budget_and_block_attn_res_parity() {
        let mut cfg = full_arch_config(true);
        let st_bytes = build_fixture_safetensors(&mut cfg, false, 5151);

        let candle_store = WeightStore::from_bytes(
            st_bytes.clone(),
            cfg.quant.clone(),
            candle_core::Device::Cpu,
        )
        .unwrap();
        let mut candle = CandleGorgonEngine::load_from_store(cfg.clone(), &candle_store).unwrap();

        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut burn =
            BurnGorgonEngine::load_from_store(cfg.clone(), &burn_store, BurnDevice::Cpu).unwrap();

        let prefix = [5u32, 17, 42];
        let draft = [11u32, 22, 33, 44];
        let budget = Some(cfg.n_experts);

        // Reference: Candle verify_block with BlockAttnRes + Some(budget)
        let (_, mut c_state) = candle.prefill(&prefix).unwrap();
        let c_vo = candle.verify_block(&draft, &mut c_state, budget).unwrap();

        // Reference: Burn unbudgeted prefill_with_state (and step-by-step)
        let (_, mut b_ref_state) = burn.prefill(&prefix).unwrap();
        let b_ref_logits = burn.prefill_with_state(&draft, &mut b_ref_state).unwrap();

        // Subject: Burn verify_block with BlockAttnRes + Some(budget)
        let (_, mut b_state) = burn.prefill(&prefix).unwrap();
        let b_vo = burn.verify_block(&draft, &mut b_state, budget).unwrap();

        assert!(
            b_vo.max_active_experts > 0 && b_vo.max_active_experts <= cfg.n_experts,
            "expected tracked max_active_experts in 1..={}, got {}",
            cfg.n_experts,
            b_vo.max_active_experts
        );

        let vs_prefill_err = max_rel_err(b_vo.logits.as_slice(), b_ref_logits.as_slice());
        assert!(
            vs_prefill_err <= 1e-4,
            "verify_block(..., Some(budget)) with BlockAttnRes vs prefill rel_err={vs_prefill_err}"
        );

        let vs_candle_err = max_rel_err(b_vo.logits.as_slice(), c_vo.logits.as_slice());
        assert!(
            vs_candle_err <= 1e-4,
            "verify_block(..., Some(budget)) with BlockAttnRes vs Candle rel_err={vs_candle_err}"
        );

        // Verify rollback + subsequent step also matches Candle
        candle
            .commit_verify_block(&mut c_state, &c_vo.replay, 2)
            .unwrap();
        burn.commit_verify_block(&mut b_state, &b_vo.replay, 2)
            .unwrap();
        let c_next = candle.step(7, &mut c_state).unwrap();
        let b_next = burn.step(7, &mut b_state).unwrap();
        let rb_err = max_rel_err(b_next.as_slice(), c_next.as_slice());
        assert!(
            rb_err <= 1e-4,
            "verify_block(..., Some(budget)) BlockAttnRes rollback rel_err={rb_err}"
        );
    }

    #[test]
    fn burn_moe_zero_shared_experts_and_routing_capture_parity() {
        let mut cfg = full_arch_config(false);
        cfg.n_shared_experts = 0;
        let st_bytes = build_fixture_safetensors(&mut cfg, true, 9091);

        let candle_store = WeightStore::from_bytes(
            st_bytes.clone(),
            cfg.quant.clone(),
            candle_core::Device::Cpu,
        )
        .unwrap();
        let candle = CandleGorgonEngine::load_from_store(cfg.clone(), &candle_store).unwrap();

        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let burn_cpu =
            BurnGorgonEngine::load_from_store(cfg.clone(), &burn_store, BurnDevice::Cpu).unwrap();

        let req = RolloutGroupRequest {
            prompt_ids: vec![2, 9, 15, 21],
            group_size: 2,
            max_new_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            eos_ids: vec![],
            seeds: vec![7, 13],
            return_logprobs: true,
            return_routing: true,
        };
        let c_rg = candle.rollout_group(&req, None).unwrap();
        let b_rg = burn_cpu.rollout_group(&req, None).unwrap();
        assert_eq!(b_rg.lanes[0].token_ids, c_rg.lanes[0].token_ids);
        let b_r = b_rg.routing.as_ref().expect("routing capture");
        let c_r = c_rg.routing.as_ref().expect("candle routing capture");
        assert_eq!(b_r.top_k, cfg.top_k);
        assert_eq!(b_r.data, c_r.data);
        assert!(b_r.data.iter().all(|&id| (id as usize) < cfg.n_experts));

        #[cfg(feature = "burn-metal")]
        {
            let burn_metal =
                BurnGorgonEngine::load_from_store(cfg.clone(), &burn_store, BurnDevice::Metal)
                    .unwrap();
            let bm_rg = burn_metal.rollout_group(&req, None).unwrap();
            assert_eq!(bm_rg.lanes[0].token_ids, c_rg.lanes[0].token_ids);
            assert_eq!(bm_rg.routing.as_ref().unwrap().data, c_r.data);
        }
    }

    #[cfg(feature = "burn-metal")]
    #[test]
    fn metal_burn_vs_candle_parity_dense_and_w4_and_attn_res() {
        assert_burn_vs_candle_parity(BurnDevice::Metal, false, false);
        assert_burn_vs_candle_parity(BurnDevice::Metal, true, false);
        assert_burn_vs_candle_parity(BurnDevice::Metal, false, true);
    }

    #[tokio::test]
    async fn burn_engine_http_sse_and_rlvr_integration() {
        use std::sync::Arc;

        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        use crate::http::build_router_with_rlvr;
        use crate::http::rlvr::RlvrState;
        use crate::scheduler::{SchedulerConfig, SchedulerHandle};
        use crate::tokenizer::ServeTokenizer;

        let mut cfg = full_arch_config(false);
        let st_bytes = build_fixture_safetensors(&mut cfg, true, 7777);
        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let engine =
            Arc::new(BurnGorgonEngine::load_from_store(cfg, &burn_store, BurnDevice::Cpu).unwrap());

        let tok = ServeTokenizer::byte_fallback(128);
        let rlvr_state = Arc::new(
            RlvrState::new_burn(Some(Arc::clone(&engine)), 4, BurnDevice::Cpu, None, None)
                .with_admin_lifecycle(false),
        );
        let handle = SchedulerHandle::spawn(
            Box::new(engine),
            tok,
            SchedulerConfig {
                model_id: "gorgon-burn-test".to_string(),
                ..Default::default()
            },
        );
        let app = build_router_with_rlvr(handle, Some(rlvr_state));

        // 1. OpenAI non-streaming chat completion
        let req_body = serde_json::json!({
            "model": "gorgon-burn-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": false
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["model"], "gorgon-burn-test");
        assert!(json["choices"][0]["message"]["content"].is_string());

        // 2. OpenAI SSE streaming chat completion
        let sse_body = serde_json::json!({
            "model": "gorgon-burn-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": true
        });
        let sse_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(sse_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_bytes = sse_resp.into_body().collect().await.unwrap().to_bytes();
        let sse_text = String::from_utf8_lossy(&sse_bytes);
        assert!(
            sse_text.contains("data: [DONE]"),
            "missing SSE [DONE]: {sse_text}"
        );

        // 3. RLVR grouped rollout endpoint backed by BurnGorgonEngine
        let rlvr_body = serde_json::json!({
            "prompt_ids": [1, 2, 3],
            "group_size": 2,
            "max_new_tokens": 3,
            "temperature": 0.0
        });
        let rlvr_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/rlvr/rollout_group")
                    .header("content-type", "application/json")
                    .body(Body::from(rlvr_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rlvr_resp.status(), StatusCode::OK);
        let rlvr_bytes = rlvr_resp.into_body().collect().await.unwrap().to_bytes();
        let rlvr_json: serde_json::Value = serde_json::from_slice(&rlvr_bytes).unwrap();
        assert_eq!(rlvr_json["lanes"].as_array().unwrap().len(), 2);
    }
}
