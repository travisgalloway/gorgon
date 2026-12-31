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

        for k in 0..config.mtp_depth {
            let mp = format!("mtp_blocks.{k}");
            fb.raw_f32
                .insert(format!("{mp}.norm_h.weight"), (vec![d], vec![1.0; d]));
            fb.raw_f32
                .insert(format!("{mp}.norm_e.weight"), (vec![d], vec![1.0; d]));
            fb.add_linear(&format!("{mp}.proj"), d, 2 * d, 0.08, true);
            let lp = format!("{mp}.layer");
            fb.raw_f32
                .insert(format!("{lp}.norm.weight"), (vec![d], vec![1.0; d]));
            fb.add_linear(&format!("{lp}.in_proj"), 2 * d_inner, d, 0.08, true);
            let cw = fb.rng.vec(d_inner * config.d_conv, 0.15);
            let cb = fb.rng.vec(d_inner, 0.05);
            fb.raw_f32.insert(
                format!("{lp}.conv.weight"),
                (vec![d_inner, 1, config.d_conv], cw),
            );
            fb.raw_f32
                .insert(format!("{lp}.conv.bias"), (vec![d_inner], cb));
            fb.add_linear(
                &format!("{lp}.ssm.x_proj"),
                dt_rank + 2 * d_state,
                d_inner,
                0.08,
                true,
            );
            fb.add_linear(&format!("{lp}.ssm.dt_proj"), n_heads, dt_rank, 0.08, false);
            fb.raw_f32.insert(
                format!("{lp}.ssm.dt_proj.bias"),
                (vec![n_heads], vec![-1.5; n_heads]),
            );
            let alog = fb.rng.vec(n_heads, 0.2);
            fb.raw_f32
                .insert(format!("{lp}.ssm.A_log"), (vec![n_heads], alog));
            fb.raw_f32
                .insert(format!("{lp}.ssm.D"), (vec![n_heads], vec![1.0; n_heads]));
            fb.add_linear(&format!("{lp}.out_proj"), d, d_inner, 0.08, true);
            fb.raw_f32
                .insert(format!("{mp}.norm_f.weight"), (vec![d], vec![1.0; d]));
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

        // 1. Burn prefill vs Candle prefill (including 20-token M=16 + M=4 tiled prefill)
        let (c_pre, _) = candle.prefill(&tokens).unwrap();
        let (b_pre, _) = burn.prefill(&tokens).unwrap();
        let pre_err = max_rel_err(b_pre.as_slice(), c_pre.as_slice());
        assert!(
            pre_err <= 1e-4,
            "Burn({device:?}, q4={quantize_w4}, attn_res={use_attn_res}) vs Candle prefill rel_err={pre_err}"
        );

        let long_tokens: Vec<u32> = (0..20u32).map(|i| (i * 11 + 5) % 128).collect();
        let (c_long, _) = candle.prefill(&long_tokens).unwrap();
        let (b_long, _) = burn.prefill(&long_tokens).unwrap();
        let long_err = max_rel_err(b_long.as_slice(), c_long.as_slice());
        assert!(
            long_err <= 1e-4,
            "Burn({device:?}, q4={quantize_w4}, attn_res={use_attn_res}) vs Candle 20-tok prefill rel_err={long_err}"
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

        // Also verify 20-token M=16 + M=4 prefill with layer-granularity BlockAttnRes + W4
        let mut cfg = full_arch_config(true);
        cfg.attn_res_granularity = "layer".to_string();
        let st_bytes = build_fixture_safetensors(&mut cfg, true, 16161);
        let candle_store = WeightStore::from_bytes(
            st_bytes.clone(),
            cfg.quant.clone(),
            candle_core::Device::Cpu,
        )
        .unwrap();
        let mut candle = CandleGorgonEngine::load_from_store(cfg.clone(), &candle_store).unwrap();
        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut burn =
            BurnGorgonEngine::load_from_store(cfg, &burn_store, BurnDevice::Metal).unwrap();
        let long_tokens: Vec<u32> = (0..20u32).map(|i| (i * 13 + 7) % 128).collect();
        let (c_long, _) = candle.prefill(&long_tokens).unwrap();
        let (b_long, _) = burn.prefill(&long_tokens).unwrap();
        let err = max_rel_err(b_long.as_slice(), c_long.as_slice());
        assert!(
            err <= 1e-4,
            "Metal W4 layer-BlockAttnRes 20-tok M=16 prefill rel_err={err}"
        );

        // Boundary lengths M=5, 15, 16, 17 (16+1 split) prefill parity
        for m in [5usize, 15, 16, 17] {
            let toks: Vec<u32> = (0..m as u32).map(|i| (i * 17 + 3) % 128).collect();
            let (c_m, _) = candle.prefill(&toks).unwrap();
            let (b_m, _) = burn.prefill(&toks).unwrap();
            let m_err = max_rel_err(b_m.as_slice(), c_m.as_slice());
            assert!(
                m_err <= 1e-4,
                "Metal W4 layer-BlockAttnRes M={m} prefill rel_err={m_err}"
            );
        }

        // Suffix prefill (prefill_with_state) with M=7 and M=17 (16+1) after an existing prefix
        let prefix = [9u32, 21, 33, 45];
        for suf_len in [7usize, 17] {
            let suffix: Vec<u32> = (0..suf_len as u32).map(|i| (i * 19 + 11) % 128).collect();
            let (_, mut c_st) = candle.prefill(&prefix).unwrap();
            let (_, mut b_st) = burn.prefill(&prefix).unwrap();
            let c_suf = candle.prefill_with_state(&suffix, &mut c_st).unwrap();
            let b_suf = burn.prefill_with_state(&suffix, &mut b_st).unwrap();
            let suf_err = max_rel_err(b_suf.as_slice(), c_suf.as_slice());
            assert!(
                suf_err <= 1e-4,
                "Metal W4 prefill_with_state suffix M={suf_len} rel_err={suf_err}"
            );
            // Follow-up single-token decode must also stay in sync
            let c_next = candle.step(55, &mut c_st).unwrap();
            let b_next = burn.step(55, &mut b_st).unwrap();
            let next_err = max_rel_err(b_next.as_slice(), c_next.as_slice());
            assert!(
                next_err <= 1e-4,
                "Metal W4 post-suffix step M={suf_len} rel_err={next_err}"
            );
        }

        // capture_replay == true (verify_block) with M=6 (> MAX_BATCH_M=4 -> chunks 4+2)
        // + partial rollback parity vs Candle
        let (_, mut c_vr_st) = candle.prefill(&prefix).unwrap();
        let (_, mut b_vr_st) = burn.prefill(&prefix).unwrap();
        let draft6 = [12u32, 24, 36, 48, 60, 72];
        let c_vo6 = candle.verify_block(&draft6, &mut c_vr_st, None).unwrap();
        let b_vo6 = burn.verify_block(&draft6, &mut b_vr_st, None).unwrap();
        let vo6_err = max_rel_err(b_vo6.logits.as_slice(), c_vo6.logits.as_slice());
        assert!(
            vo6_err <= 1e-4,
            "Metal W4 verify_block M=6 (4+2 chunked) rel_err={vo6_err}"
        );
        candle
            .commit_verify_block(&mut c_vr_st, &c_vo6.replay, 5)
            .unwrap();
        burn.commit_verify_block(&mut b_vr_st, &b_vo6.replay, 5)
            .unwrap();
        let c_after5 = candle.step(81, &mut c_vr_st).unwrap();
        let b_after5 = burn.step(81, &mut b_vr_st).unwrap();
        let rb5_err = max_rel_err(b_after5.as_slice(), c_after5.as_slice());
        assert!(
            rb5_err <= 1e-4,
            "Metal W4 verify_block M=6 accepted=5 rollback rel_err={rb5_err}"
        );
    }

    #[cfg(feature = "burn-metal")]
    #[test]
    fn metal_burn_gpu_soft_mtp_and_verify_block_greedy_parity() {
        use std::time::Instant;

        use crate::speculative::{SpeculativeConfig, SpeculativeDecoder};

        let mut cfg = full_arch_config(true);
        cfg.mtp_depth = 2;
        let st_bytes = build_fixture_safetensors(&mut cfg, true, 65601);

        let candle_store = WeightStore::from_bytes(
            st_bytes.clone(),
            cfg.quant.clone(),
            candle_core::Device::Cpu,
        )
        .unwrap();
        let mut candle = CandleGorgonEngine::load_from_store(cfg.clone(), &candle_store).unwrap();

        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut burn_cpu =
            BurnGorgonEngine::load_from_store(cfg.clone(), &burn_store, BurnDevice::Cpu).unwrap();
        let mut burn_metal =
            BurnGorgonEngine::load_from_store(cfg.clone(), &burn_store, BurnDevice::Metal).unwrap();

        let prompt = [3u32, 11, 27, 45, 61, 14];
        let (c_pre, mut c_st) = candle.prefill(&prompt).unwrap();
        let (_, b_cpu_st) = burn_cpu.prefill(&prompt).unwrap();
        let (bm_pre, mut bm_st) = burn_metal.prefill(&prompt).unwrap();

        let pre_err = max_rel_err(bm_pre.as_slice(), c_pre.as_slice());
        assert!(pre_err <= 1e-4, "MTP prefill parity rel_err={pre_err}");

        let first_tok = bm_pre
            .last_row()
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32);

        // 1. GPU draft_mtp matches Candle and CPU Burn token-for-token
        let c_drafts = candle.draft_mtp(&c_st, first_tok, 2).unwrap();
        let cpu_drafts = burn_cpu.draft_mtp(&b_cpu_st, first_tok, 2).unwrap();
        let gpu_drafts = burn_metal.draft_mtp(&bm_st, first_tok, 2).unwrap();
        assert_eq!(gpu_drafts.len(), 2);
        assert_eq!(gpu_drafts, c_drafts, "GPU draft_mtp vs Candle mismatch");
        assert_eq!(gpu_drafts, cpu_drafts, "GPU draft_mtp vs CPU Burn mismatch");

        // 2. Snapshot + restore preserves GPU last_trunk_hidden for draft_mtp
        let snap = burn_metal.snapshot(&bm_st);
        let restored = burn_metal.restore(&snap);
        assert_eq!(
            burn_metal.draft_mtp(&restored, first_tok, 2).unwrap(),
            gpu_drafts,
            "draft_mtp after snapshot/restore mismatch"
        );

        // 3. verify_block_greedy matches verify_block + Candle, and partial rollback restores GPU last_trunk_hidden
        let block = [first_tok, gpu_drafts[0], gpu_drafts[1]];
        let mut bm_full_st = burn_metal.restore(&snap);
        let v_full = burn_metal
            .verify_block(&block, &mut bm_full_st, None)
            .unwrap();
        let v_greedy = burn_metal
            .verify_block_greedy(&block, &mut bm_st, None)
            .unwrap();
        let expected_argmax: Vec<u32> = (0..block.len())
            .map(|r| {
                v_full
                    .logits
                    .row(r)
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(idx, _)| idx as u32)
            })
            .collect();
        assert_eq!(v_greedy.argmax_tokens, expected_argmax);

        // Partial rollback (accepted = 1) must match Candle rollback + draft_mtp
        let c_vo = candle.verify_block(&block, &mut c_st, None).unwrap();
        candle
            .commit_verify_block(&mut c_st, &c_vo.replay, 1)
            .unwrap();
        burn_metal
            .commit_verify_block(&mut bm_st, &v_greedy.replay, 1)
            .unwrap();
        assert_eq!(
            burn_metal.draft_mtp(&bm_st, 19, 2).unwrap(),
            candle.draft_mtp(&c_st, 19, 2).unwrap(),
            "draft_mtp after accepted=1 rollback mismatch"
        );

        // Zero-accept rollback (accepted = 0) restores pre_last_trunk_hidden
        let v_zero = burn_metal
            .verify_block_greedy(&block, &mut bm_st, None)
            .unwrap();
        burn_metal
            .commit_verify_block(&mut bm_st, &v_zero.replay, 0)
            .unwrap();
        assert_eq!(
            burn_metal.draft_mtp(&bm_st, 19, 2).unwrap(),
            candle.draft_mtp(&c_st, 19, 2).unwrap(),
            "draft_mtp after accepted=0 rollback mismatch"
        );

        // 4. Edge cases: draft_mtp (max_k==0, max_k>mtp_depth, last_trunk_hidden==None),
        //    verify_block_greedy (empty, M=1, M=5 > MAX_BATCH_M, moe_budget=Some(2), full accept),
        //    and snapshot/restore -> verify_block_greedy -> partial rollback -> draft_mtp.
        assert!(burn_metal
            .draft_mtp(&bm_st, first_tok, 0)
            .unwrap()
            .is_empty());
        assert_eq!(
            burn_metal.draft_mtp(&bm_st, first_tok, 8).unwrap(),
            burn_metal.draft_mtp(&bm_st, first_tok, 2).unwrap(),
            "max_k > mtp_blocks.len() should clamp to mtp_blocks.len()"
        );
        let fresh_st = burn_metal.init_state().unwrap();
        assert!(
            burn_metal
                .draft_mtp(&fresh_st, first_tok, 2)
                .unwrap()
                .is_empty(),
            "draft_mtp with last_trunk_hidden == None must return empty"
        );
        assert!(
            burn_metal
                .verify_block_greedy(&[], &mut bm_st, None)
                .is_err(),
            "verify_block_greedy on empty slice must return Err"
        );

        // Single-token verify_block_greedy (M=1) + full acceptance (accepted == block.len())
        let mut st_m1 = burn_metal.restore(&snap);
        let mut st_m1_ref = burn_metal.restore(&snap);
        let v_m1 = burn_metal
            .verify_block_greedy(&[first_tok], &mut st_m1, Some(2))
            .unwrap();
        let ref_m1_tok = burn_metal.step_greedy(first_tok, &mut st_m1_ref).unwrap();
        assert_eq!(v_m1.argmax_tokens, vec![ref_m1_tok]);
        burn_metal
            .commit_verify_block(&mut st_m1, &v_m1.replay, 1)
            .unwrap();
        assert_eq!(
            burn_metal.draft_mtp(&st_m1, ref_m1_tok, 2).unwrap(),
            burn_metal.draft_mtp(&st_m1_ref, ref_m1_tok, 2).unwrap(),
            "full acceptance (M=1) must leave last_trunk_hidden matching sequential step"
        );

        // Multi-chunk verify_block_greedy (M=5 > MAX_BATCH_M=4) with moe_budget=Some(2)
        // + full acceptance and partial rollback from a snapshot/restore state
        let long_block = [first_tok, gpu_drafts[0], gpu_drafts[1], 7u32, 13u32];
        let mut st_long = burn_metal.restore(&snap);
        let mut st_long_ref = burn_metal.restore(&snap);
        let v_long = burn_metal
            .verify_block_greedy(&long_block, &mut st_long, Some(2))
            .unwrap();
        let mut expected_long = Vec::with_capacity(long_block.len());
        for &tok in &long_block {
            expected_long.push(burn_metal.step_greedy(tok, &mut st_long_ref).unwrap());
        }
        assert_eq!(
            v_long.argmax_tokens, expected_long,
            "verify_block_greedy M=5 (> MAX_BATCH_M) mismatch vs sequential step_greedy"
        );
        burn_metal
            .commit_verify_block(&mut st_long, &v_long.replay, long_block.len())
            .unwrap();
        assert_eq!(
            burn_metal.draft_mtp(&st_long, 23, 2).unwrap(),
            burn_metal.draft_mtp(&st_long_ref, 23, 2).unwrap(),
            "full acceptance on M=5 block must preserve GPU last_trunk_hidden"
        );

        // Snapshot -> restore -> verify_block_greedy (M=5) -> partial rollback (accepted=2)
        let mut st_snap_rb = burn_metal.restore(&snap);
        let mut st_snap_ref = burn_metal.restore(&snap);
        let v_snap_rb = burn_metal
            .verify_block_greedy(&long_block, &mut st_snap_rb, None)
            .unwrap();
        burn_metal
            .commit_verify_block(&mut st_snap_rb, &v_snap_rb.replay, 2)
            .unwrap();
        let _ = burn_metal
            .step_greedy(long_block[0], &mut st_snap_ref)
            .unwrap();
        let _ = burn_metal
            .step_greedy(long_block[1], &mut st_snap_ref)
            .unwrap();
        assert_eq!(
            burn_metal.draft_mtp(&st_snap_rb, 29, 2).unwrap(),
            burn_metal.draft_mtp(&st_snap_ref, 29, 2).unwrap(),
            "snapshot/restore -> verify_block_greedy -> partial rollback draft_mtp mismatch"
        );

        // CPU Burn verify_block_greedy with moe_budget=Some(2) vs None
        let mut cpu_st_a = burn_cpu.prefill(&prompt).unwrap().1;
        let mut cpu_st_b = burn_cpu.prefill(&prompt).unwrap().1;
        let cpu_v_full = burn_cpu
            .verify_block(&block, &mut cpu_st_a, Some(2))
            .unwrap();
        let cpu_v_greedy = burn_cpu
            .verify_block_greedy(&block, &mut cpu_st_b, Some(2))
            .unwrap();
        let cpu_expected: Vec<u32> = (0..block.len())
            .map(|r| crate::engine::greedy_argmax_f32(cpu_v_full.logits.row(r)))
            .collect();
        assert_eq!(cpu_v_greedy.argmax_tokens, cpu_expected);

        // 5. End-to-end SpeculativeDecoder::decode_round_greedy matches --spec-max-k 0 token-for-token
        let (_, mut ref_st) = burn_metal.prefill(&prompt).unwrap();
        let mut ref_tokens = vec![first_tok];
        let mut cur = first_tok;
        for _ in 0..11 {
            cur = burn_metal.step_greedy(cur, &mut ref_st).unwrap();
            ref_tokens.push(cur);
        }

        let (_, mut spec_st) = burn_metal.prefill(&prompt).unwrap();
        let mut spec = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 2,
            min_k: 1,
            moe_spec_budget: None,
            ..Default::default()
        });
        let mut history = prompt.to_vec();
        history.push(first_tok);
        let mut spec_tokens = vec![first_tok];
        let mut last_tok = first_tok;
        while spec_tokens.len() < ref_tokens.len() {
            let out = spec
                .decode_round_greedy(&mut burn_metal, &mut spec_st, last_tok, &history)
                .unwrap();
            for tok in out.emitted_tokens {
                spec_tokens.push(tok);
                history.push(tok);
                last_tok = tok;
                if spec_tokens.len() >= ref_tokens.len() {
                    break;
                }
            }
        }
        assert_eq!(
            spec_tokens, ref_tokens,
            "decode_round_greedy with GPU Soft-MTP diverged from --spec-max-k 0"
        );
        assert!(
            spec.stats().mtp_drafted > 0,
            "expected Soft-MTP drafts to fire during greedy speculative decode"
        );

        // 6. Microbenchmark: confirm warm GPU draft_mtp latency
        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = burn_metal.draft_mtp(&spec_st, last_tok, 2).unwrap();
        }
        let ms_per_draft = t0.elapsed().as_secs_f64() * 1000.0 / ((iters * 2) as f64);
        let max_ms = if cfg!(debug_assertions) { 25.0 } else { 1.2 };
        assert!(
            ms_per_draft <= max_ms,
            "GPU draft_mtp too slow: {ms_per_draft:.3} ms/draft (limit {max_ms:.1} ms/draft)"
        );
    }

    #[cfg(feature = "burn-metal")]
    #[test]
    fn metal_burn_optin_f16_state_parity_rollback_and_snapshot() {
        use crate::engine::quant::WeightPrecision;

        let mut cfg = full_arch_config(true);
        cfg.attn_res_granularity = "layer".to_string();
        let st_bytes = build_fixture_safetensors(&mut cfg, true, 16016);
        let burn_store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();

        let mut burn_f32 = BurnGorgonEngine::load_from_store_with_precision(
            cfg.clone(),
            &burn_store,
            BurnDevice::Metal,
            WeightPrecision::F32,
        )
        .unwrap();
        let mut burn_f16 = BurnGorgonEngine::load_from_store_with_precision(
            cfg,
            &burn_store,
            BurnDevice::Metal,
            WeightPrecision::F16,
        )
        .unwrap();

        let prompt: Vec<u32> = (0..18u32).map(|i| (i * 7 + 3) % 128).collect();
        let (l32, mut st32) = burn_f32.prefill(&prompt).unwrap();
        let (l16, mut st16) = burn_f16.prefill(&prompt).unwrap();
        assert!(l16.as_slice().iter().all(|v| v.is_finite()));
        let pre_rel = max_rel_err(l16.as_slice(), l32.as_slice());
        assert!(
            pre_rel < 5e-3,
            "Metal F16-state prefill vs F32 rel_err={pre_rel}"
        );

        // Step decode parity
        for &tok in &[9u32, 23, 41, 67] {
            let s32 = burn_f32.step(tok, &mut st32).unwrap();
            let s16 = burn_f16.step(tok, &mut st16).unwrap();
            let s_rel = max_rel_err(s16.as_slice(), s32.as_slice());
            assert!(s_rel < 5e-3, "Metal F16-state step vs F32 rel_err={s_rel}");
        }

        // Snapshot -> restore -> verify_block + partial ReplaySSM rollback -> step
        let snap16 = burn_f16.snapshot(&st16);
        let mut restored16 = burn_f16.restore(&snap16);
        let draft = [11u32, 22, 33, 44];

        let mut seq16 = burn_f16.restore(&snap16);
        for &tok in &draft[..2] {
            let _ = burn_f16.step(tok, &mut seq16).unwrap();
        }
        let exp_next = burn_f16.step(7, &mut seq16).unwrap();

        let vo16 = burn_f16
            .verify_block(&draft, &mut restored16, None)
            .unwrap();
        burn_f16
            .commit_verify_block(&mut restored16, &vo16.replay, 2)
            .unwrap();
        let got_next = burn_f16.step(7, &mut restored16).unwrap();
        let rb_rel = max_rel_err(got_next.as_slice(), exp_next.as_slice());
        assert!(
            rb_rel < 5e-4,
            "Metal F16-state ReplaySSM rollback rel_err={rb_rel}"
        );

        // Verify f16_state flags on GPU layer states
        let assert_all_f16 = |es: &crate::engine::EngineState, expected: bool, label: &str| {
            let bst = es.as_burn().unwrap();
            for (idx, ls) in bst.layer_states.iter().enumerate() {
                match ls {
                    model::BurnLayerState::Mamba2Metal(s) => {
                        assert_eq!(s.f16_state, expected, "{label}: layer {idx} Mamba2Metal");
                    }
                    model::BurnLayerState::AttentionMetal(s) => {
                        assert_eq!(s.f16_state, expected, "{label}: layer {idx} AttentionMetal");
                    }
                    _ => {}
                }
            }
        };
        assert_all_f16(&st16, true, "f16_engine_active");
        assert_all_f16(&st32, false, "f32_engine_active");
        assert_all_f16(&restored16, true, "f16_restored_after_commit");

        // Deep-clone of f16 GPU state preserves f16_state and exact outputs
        let mut cloned16 = st16.clone();
        assert_all_f16(&cloned16, true, "f16_deep_clone");
        let c_out = burn_f16.step(19, &mut cloned16).unwrap();
        let s_out = burn_f16.step(19, &mut st16).unwrap();
        assert!(
            max_rel_err(c_out.as_slice(), s_out.as_slice()) < 1e-5,
            "Metal F16-state deep_clone diverged"
        );

        // accepted == 0 rollback and accepted == M full accept on f16_state
        let snap_edge = burn_f16.snapshot(&st16);
        let mut st_zero = burn_f16.restore(&snap_edge);
        let vo_zero = burn_f16.verify_block(&draft, &mut st_zero, None).unwrap();
        burn_f16
            .commit_verify_block(&mut st_zero, &vo_zero.replay, 0)
            .unwrap();
        let after_zero = burn_f16.step(13, &mut st_zero).unwrap();
        let mut st_base = burn_f16.restore(&snap_edge);
        let exp_base = burn_f16.step(13, &mut st_base).unwrap();
        assert!(
            max_rel_err(after_zero.as_slice(), exp_base.as_slice()) < 5e-4,
            "Metal F16-state accepted==0 rollback diverged"
        );

        let mut st_full = burn_f16.restore(&snap_edge);
        let vo_full = burn_f16.verify_block(&draft, &mut st_full, None).unwrap();
        burn_f16
            .commit_verify_block(&mut st_full, &vo_full.replay, draft.len())
            .unwrap();
        let after_full = burn_f16.step(13, &mut st_full).unwrap();
        let mut st_seq_full = burn_f16.restore(&snap_edge);
        for &tok in &draft {
            let _ = burn_f16.step(tok, &mut st_seq_full).unwrap();
        }
        let exp_full = burn_f16.step(13, &mut st_seq_full).unwrap();
        assert!(
            max_rel_err(after_full.as_slice(), exp_full.as_slice()) < 5e-4,
            "Metal F16-state accepted==M full accept diverged"
        );

        // snapshot -> restore -> step_greedy / verify_block_greedy on f16_state
        let mut st_greedy = burn_f16.restore(&snap_edge);
        let g_tok = burn_f16.step_greedy(13, &mut st_greedy).unwrap();
        let exp_g_tok = crate::engine::greedy_argmax_f32(exp_base.as_slice());
        assert_eq!(g_tok, exp_g_tok, "Metal F16-state step_greedy mismatch");

        let mut st_vg = burn_f16.restore(&snap_edge);
        let vg = burn_f16
            .verify_block_greedy(&draft, &mut st_vg, None)
            .unwrap();
        assert_eq!(vg.argmax_tokens.len(), draft.len());
        burn_f16
            .commit_verify_block(&mut st_vg, &vg.replay, 2)
            .unwrap();
        assert_all_f16(&st_vg, true, "f16_verify_block_greedy");

        // commit_verify_block on a BurnEngineState restored from Host snapshot preserves f16_state
        let mut st_before_host_commit = burn_f16.restore(&snap16);
        let vo_hc = burn_f16
            .verify_block(&draft, &mut st_before_host_commit, None)
            .unwrap();
        let snap_mid = burn_f16.snapshot(&st_before_host_commit);
        let mut host_restored = burn_f16.restore(&snap_mid);
        burn_f16
            .commit_verify_block(&mut host_restored, &vo_hc.replay, 2)
            .unwrap();
        let hc_next = burn_f16.step(7, &mut host_restored).unwrap();
        assert_all_f16(&host_restored, true, "f16_commit_on_host_restored");
        assert!(
            max_rel_err(hc_next.as_slice(), exp_next.as_slice()) < 5e-4,
            "Metal F16-state commit_verify_block on host-restored state diverged"
        );

        // WeightPrecision::BF16 falls back to f16_state == false
        let mut burn_bf16 = BurnGorgonEngine::load_from_store_with_precision(
            burn_f16.config().clone(),
            &burn_store,
            BurnDevice::Metal,
            WeightPrecision::BF16,
        )
        .unwrap();
        let (_, st_bf16) = burn_bf16.prefill(&[1, 2, 3]).unwrap();
        assert_all_f16(&st_bf16, false, "bf16_fallback_to_f32");

        // Odd d_state guard: WeightPrecision::F16 with odd d_state falls back to f16_state == false
        let mut odd_cfg = full_arch_config(false);
        odd_cfg.d_state = 3;
        let odd_bytes = build_fixture_safetensors(&mut odd_cfg, false, 16099);
        let odd_store = BurnWeightStore::from_bytes(odd_bytes, odd_cfg.quant.clone()).unwrap();
        let mut burn_odd = BurnGorgonEngine::load_from_store_with_precision(
            odd_cfg,
            &odd_store,
            BurnDevice::Metal,
            WeightPrecision::F16,
        )
        .unwrap();
        let (odd_logits, st_odd) = burn_odd.prefill(&[1, 2, 3, 4]).unwrap();
        assert!(odd_logits.as_slice().iter().all(|v| v.is_finite()));
        assert_all_f16(&st_odd, false, "odd_d_state_guard");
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
