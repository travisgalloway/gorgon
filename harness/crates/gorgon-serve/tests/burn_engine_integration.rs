#![forbid(unsafe_code)]

use std::time::Instant;

use gorgon_config::ModelConfig;
use gorgon_serve::engine::burn_engine::build_random_safetensors_for_test;
use gorgon_serve::engine::burn_engine::quant::BurnWeightStore;
use gorgon_serve::engine::VerifyBlockGreedyOutput;
use gorgon_serve::{
    BurnDevice, BurnGorgonEngine, Engine, EngineLogits, EngineState, ReplayBuffer, ServeTokenizer,
    SpeculativeConfig, SpeculativeDecoder, SpeculativeMode, StateSnapshot, VerifyBlockOutput,
    WeightPrecision,
};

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

fn argmax_f32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn full_arch_config(use_block_attn_res: bool, attn_res_granularity: &str) -> ModelConfig {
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
            "attn_res_granularity": "{attn_res_granularity}"
        }}"#
    ))
    .expect("valid full_arch_config")
}

fn step_by_step_logits(engine: &mut BurnGorgonEngine, tokens: &[u32]) -> (Vec<f32>, EngineState) {
    let (first, mut st) = engine.prefill(&tokens[..1]).expect("prefill 1 token");
    let mut all = first.as_slice().to_vec();
    for &tok in &tokens[1..] {
        let row = engine.step(tok, &mut st).expect("step token");
        all.extend_from_slice(row.as_slice());
    }
    (all, st)
}

#[test]
fn cpu_burn_soft_mtp_verify_block_greedy_rollback_and_spec_decoder_equivalence() {
    for (quantize_w4, seed) in [(false, 65611u64), (true, 65612u64)] {
        let mut cfg = full_arch_config(true, "sublayer");
        cfg.mtp_depth = 2;
        let st_bytes = build_random_safetensors_for_test(&mut cfg, quantize_w4, seed);
        let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut engine = BurnGorgonEngine::load_from_store(cfg, &store, BurnDevice::Cpu).unwrap();

        let prompt = [3u32, 11, 27, 45, 61, 14];
        let (pre_logits, mut st) = engine.prefill(&prompt).unwrap();
        let first_tok = argmax_f32(pre_logits.last_row());

        // Edge cases on draft_mtp and empty verify_block
        assert!(engine.draft_mtp(&st, first_tok, 0).unwrap().is_empty());
        assert!(engine
            .draft_mtp(&EngineState::empty(), first_tok, 2)
            .unwrap()
            .is_empty());
        let clamped = engine.draft_mtp(&st, first_tok, 8).unwrap();
        assert_eq!(
            clamped.len(),
            2,
            "max_k > mtp_depth must clamp to mtp_depth"
        );

        let mut empty_st = engine.restore(&engine.snapshot(&st));
        assert!(
            engine.verify_block(&[], &mut empty_st, None).is_err(),
            "empty verify_block must error"
        );
        assert!(
            engine
                .verify_block_greedy(&[], &mut empty_st, None)
                .is_err(),
            "empty verify_block_greedy must error"
        );

        // Snapshot / restore preserves last_trunk_hidden and produces identical drafts & step
        let snap = engine.snapshot(&st);
        let mut restored = engine.restore(&snap);
        let drafts_orig = engine.draft_mtp(&st, first_tok, 2).unwrap();
        let drafts_restored = engine.draft_mtp(&restored, first_tok, 2).unwrap();
        assert_eq!(drafts_orig, drafts_restored);

        // verify_block_greedy matches verify_block argmax token-for-token
        let block = [first_tok, drafts_orig[0], drafts_orig[1]];
        let mut st_full = engine.restore(&snap);
        let mut st_greedy = engine.restore(&snap);
        let v_full = engine.verify_block(&block, &mut st_full, Some(2)).unwrap();
        let v_greedy = engine
            .verify_block_greedy(&block, &mut st_greedy, Some(2))
            .unwrap();
        let expected_argmax: Vec<u32> = (0..block.len())
            .map(|r| argmax_f32(v_full.logits.row(r)))
            .collect();
        assert_eq!(v_greedy.argmax_tokens, expected_argmax);

        // commit_verify_block rollback for accepted = 0, 1, M restores state & last_trunk_hidden
        let follow_tok = 19u32;
        for accepted in [0usize, 1, block.len()] {
            let mut st_rb = engine.restore(&snap);
            let vo = engine.verify_block(&block, &mut st_rb, None).unwrap();
            engine
                .commit_verify_block(&mut st_rb, &vo.replay, accepted)
                .unwrap();

            let mut st_seq = engine.restore(&snap);
            for &tok in block.iter().take(accepted) {
                let _ = engine.step(tok, &mut st_seq).unwrap();
            }

            let rb_drafts = engine.draft_mtp(&st_rb, follow_tok, 2).unwrap();
            let seq_drafts = engine.draft_mtp(&st_seq, follow_tok, 2).unwrap();
            assert_eq!(
                rb_drafts, seq_drafts,
                "post-rollback draft_mtp mismatch at accepted={accepted} (w4={quantize_w4})"
            );

            let rb_logits = engine.step(follow_tok, &mut st_rb).unwrap();
            let seq_logits = engine.step(follow_tok, &mut st_seq).unwrap();
            let err = max_rel_err(rb_logits.as_slice(), seq_logits.as_slice());
            assert!(
                err <= 1e-4,
                "post-rollback step logits mismatch at accepted={accepted} (w4={quantize_w4}): rel_err={err}"
            );
        }

        // End-to-end SpeculativeDecoder::decode_round_greedy matches --spec-max-k 0 token-for-token
        let (_, mut ref_st) = engine.prefill(&prompt).unwrap();
        let mut ref_tokens = vec![first_tok];
        let mut cur = first_tok;
        for _ in 0..10 {
            cur = engine.step_greedy(cur, &mut ref_st).unwrap();
            ref_tokens.push(cur);
        }

        let (_, mut spec_st) = engine.prefill(&prompt).unwrap();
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
                .decode_round_greedy(&mut engine, &mut spec_st, last_tok, &history)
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
            "CPU SpeculativeDecoder::decode_round_greedy diverged from greedy decode (w4={quantize_w4})"
        );
        assert!(
            spec.stats().mtp_drafted > 0,
            "expected Soft-MTP drafts to fire on CPU (w4={quantize_w4})"
        );

        let restored_logits = engine.step(first_tok, &mut restored).unwrap();
        let live_logits = engine.step(first_tok, &mut st).unwrap();
        assert!(
            max_rel_err(restored_logits.as_slice(), live_logits.as_slice()) <= 1e-5,
            "restored snapshot step diverged from live state (w4={quantize_w4})"
        );
    }
}

#[test]
fn cpu_burn_m16_prefill_boundaries_suffix_and_m6_verify_match_step_fp32() {
    for (quantize_w4, seed) in [(false, 16161u64), (true, 16162u64)] {
        let mut cfg = full_arch_config(true, "layer");
        let st_bytes = build_random_safetensors_for_test(&mut cfg, quantize_w4, seed);
        let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut engine = BurnGorgonEngine::load_from_store(cfg, &store, BurnDevice::Cpu).unwrap();

        // 1. Boundary prefill lengths M in [5, 15, 16, 17, 20] vs M=1 token-by-token step
        for m in [5usize, 15, 16, 17, 20] {
            let toks: Vec<u32> = (0..m as u32).map(|i| (i * 17 + 3) % 128).collect();
            let (pre_logits, mut pre_st) = engine.prefill(&toks).unwrap();
            let (step_logits, mut step_st) = step_by_step_logits(&mut engine, &toks);
            let err = max_rel_err(pre_logits.as_slice(), &step_logits);
            assert!(
                err <= 1e-4,
                "CPU M={m} prefill vs M=1 step rel_err={err} (w4={quantize_w4})"
            );
            let next_pre = engine.step(77, &mut pre_st).unwrap();
            let next_step = engine.step(77, &mut step_st).unwrap();
            let next_err = max_rel_err(next_pre.as_slice(), next_step.as_slice());
            assert!(
                next_err <= 1e-4,
                "CPU M={m} post-prefill step rel_err={next_err} (w4={quantize_w4})"
            );
        }

        // 2. Suffix prefill (prefill_with_state) for M in [7, 17]
        let prefix = [9u32, 21, 33, 45];
        for suf_len in [7usize, 17] {
            let suffix: Vec<u32> = (0..suf_len as u32).map(|i| (i * 19 + 11) % 128).collect();
            let (_, mut suf_st) = engine.prefill(&prefix).unwrap();
            let suf_logits = engine.prefill_with_state(&suffix, &mut suf_st).unwrap();

            let (_, mut seq_st) = engine.prefill(&prefix).unwrap();
            let mut seq_logits = Vec::with_capacity(suf_logits.as_slice().len());
            for &tok in &suffix {
                let row = engine.step(tok, &mut seq_st).unwrap();
                seq_logits.extend_from_slice(row.as_slice());
            }

            let err = max_rel_err(suf_logits.as_slice(), &seq_logits);
            assert!(
                err <= 1e-4,
                "CPU prefill_with_state suffix M={suf_len} rel_err={err} (w4={quantize_w4})"
            );

            let next_suf = engine.step(55, &mut suf_st).unwrap();
            let next_seq = engine.step(55, &mut seq_st).unwrap();
            let next_err = max_rel_err(next_suf.as_slice(), next_seq.as_slice());
            assert!(
                next_err <= 1e-4,
                "CPU post-suffix step M={suf_len} rel_err={next_err} (w4={quantize_w4})"
            );
        }

        // 3. M=6 verify_block + partial rollback (accepted=5) vs M=1 sequential step
        let draft6 = [12u32, 24, 36, 48, 60, 72];
        let (_, mut vr_st) = engine.prefill(&prefix).unwrap();
        let vo6 = engine.verify_block(&draft6, &mut vr_st, None).unwrap();

        let (_, mut seq_st) = engine.prefill(&prefix).unwrap();
        let mut seq_draft_logits = Vec::with_capacity(vo6.logits.as_slice().len());
        for &tok in &draft6 {
            let row = engine.step(tok, &mut seq_st).unwrap();
            seq_draft_logits.extend_from_slice(row.as_slice());
        }
        let vo_err = max_rel_err(vo6.logits.as_slice(), &seq_draft_logits);
        assert!(
            vo_err <= 1e-4,
            "CPU verify_block M=6 vs step rel_err={vo_err} (w4={quantize_w4})"
        );

        engine
            .commit_verify_block(&mut vr_st, &vo6.replay, 5)
            .unwrap();
        let after_rb = engine.step(81, &mut vr_st).unwrap();

        let (_, mut seq5_st) = engine.prefill(&prefix).unwrap();
        for &tok in &draft6[..5] {
            let _ = engine.step(tok, &mut seq5_st).unwrap();
        }
        let after_seq5 = engine.step(81, &mut seq5_st).unwrap();
        let rb_err = max_rel_err(after_rb.as_slice(), after_seq5.as_slice());
        assert!(
            rb_err <= 1e-4,
            "CPU verify_block M=6 accepted=5 rollback rel_err={rb_err} (w4={quantize_w4})"
        );
    }
}

/// On `BurnDevice::Cpu`, `CpuGorgonModel` executes in fp32, so this test verifies
/// `WeightPrecision::F16` API acceptance and fp32 fallback parity (loading, rollback,
/// snapshot/restore, and greedy decode). Real `f16` SSM/KV state quantization is
/// verified on Metal (`burn_engine/mod.rs::metal_burn_optin_f16_state_parity_rollback_and_snapshot`)
/// and CUDA (`cuda_burn_soft_mtp_and_f16_state_parity`).
#[test]
fn cpu_burn_weight_precision_f16_vs_f32_loading_rollback_and_greedy_parity() {
    let mut cfg = full_arch_config(true, "layer");
    let st_bytes = build_random_safetensors_for_test(&mut cfg, true, 16016);
    let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();

    let mut eng_f32 = BurnGorgonEngine::load_from_store_with_precision(
        cfg.clone(),
        &store,
        BurnDevice::Cpu,
        WeightPrecision::F32,
    )
    .unwrap();
    let mut eng_f16 = BurnGorgonEngine::load_from_store_with_precision(
        cfg,
        &store,
        BurnDevice::Cpu,
        WeightPrecision::F16,
    )
    .unwrap();

    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 7 + 3) % 128).collect();
    let (l32, mut st32) = eng_f32.prefill(&prompt).unwrap();
    let (l16, mut st16) = eng_f16.prefill(&prompt).unwrap();
    assert!(l16.as_slice().iter().all(|v| v.is_finite()));
    assert_eq!(
        argmax_f32(l16.last_row()),
        argmax_f32(l32.last_row()),
        "F16 prefill greedy token diverged from F32"
    );

    // Step decode parity
    for &tok in &[9u32, 23, 41, 67] {
        let s32 = eng_f32.step(tok, &mut st32).unwrap();
        let s16 = eng_f16.step(tok, &mut st16).unwrap();
        assert!(s16.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(
            argmax_f32(s16.as_slice()),
            argmax_f32(s32.as_slice()),
            "F16 step greedy token diverged from F32"
        );
    }

    // Snapshot -> restore -> verify_block -> commit_verify_block -> step
    let snap32 = eng_f32.snapshot(&st32);
    let snap16 = eng_f16.snapshot(&st16);
    let mut r32 = eng_f32.restore(&snap32);
    let mut r16 = eng_f16.restore(&snap16);

    let draft = [11u32, 22, 33, 44];
    let vo32 = eng_f32.verify_block(&draft, &mut r32, None).unwrap();
    let vo16 = eng_f16.verify_block(&draft, &mut r16, None).unwrap();
    assert!(vo16.logits.as_slice().iter().all(|v| v.is_finite()));
    for row in 0..draft.len() {
        assert_eq!(
            argmax_f32(vo16.logits.row(row)),
            argmax_f32(vo32.logits.row(row))
        );
    }

    eng_f32
        .commit_verify_block(&mut r32, &vo32.replay, 2)
        .unwrap();
    eng_f16
        .commit_verify_block(&mut r16, &vo16.replay, 2)
        .unwrap();
    let next32 = eng_f32.step(7, &mut r32).unwrap();
    let next16 = eng_f16.step(7, &mut r16).unwrap();
    assert!(next16.as_slice().iter().all(|v| v.is_finite()));
    assert_eq!(argmax_f32(next16.as_slice()), argmax_f32(next32.as_slice()));

    // Verify F32 engine maintains strict <= 1e-4 rel parity against unbranched step sequence
    let mut seq32 = eng_f32.restore(&snap32);
    for &tok in &draft[..2] {
        let _ = eng_f32.step(tok, &mut seq32).unwrap();
    }
    let exp32 = eng_f32.step(7, &mut seq32).unwrap();
    assert!(
        max_rel_err(next32.as_slice(), exp32.as_slice()) <= 1e-4,
        "F32 rollback parity drifted above 1e-4"
    );
}

#[cfg(feature = "burn-cuda")]
#[test]
fn cuda_burn_m16_prefill_suffix_and_verify_block_parity() {
    let mut cfg = full_arch_config(true, "layer");
    let st_bytes = build_random_safetensors_for_test(&mut cfg, true, 16161);
    let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
    let mut cpu_ref =
        BurnGorgonEngine::load_from_store(cfg.clone(), &store, BurnDevice::Cpu).unwrap();
    let mut cuda = BurnGorgonEngine::load_from_store(cfg, &store, BurnDevice::Cuda).unwrap();

    for m in [5usize, 15, 16, 17, 20] {
        let toks: Vec<u32> = (0..m as u32).map(|i| (i * 17 + 3) % 128).collect();
        let (c_m, _) = cpu_ref.prefill(&toks).unwrap();
        let (g_m, _) = cuda.prefill(&toks).unwrap();
        let err = max_rel_err(g_m.as_slice(), c_m.as_slice());
        assert!(err <= 1e-4, "CUDA M={m} prefill rel_err={err}");
    }

    let prefix = [9u32, 21, 33, 45];
    for suf_len in [7usize, 17] {
        let suffix: Vec<u32> = (0..suf_len as u32).map(|i| (i * 19 + 11) % 128).collect();
        let (_, mut c_st) = cpu_ref.prefill(&prefix).unwrap();
        let (_, mut g_st) = cuda.prefill(&prefix).unwrap();
        let c_suf = cpu_ref.prefill_with_state(&suffix, &mut c_st).unwrap();
        let g_suf = cuda.prefill_with_state(&suffix, &mut g_st).unwrap();
        assert!(
            max_rel_err(g_suf.as_slice(), c_suf.as_slice()) <= 1e-4,
            "CUDA suffix M={suf_len} prefill_with_state drift"
        );
    }

    let draft6 = [12u32, 24, 36, 48, 60, 72];
    let (_, mut c_vr) = cpu_ref.prefill(&prefix).unwrap();
    let (_, mut g_vr) = cuda.prefill(&prefix).unwrap();
    let c_vo = cpu_ref.verify_block(&draft6, &mut c_vr, None).unwrap();
    let g_vo = cuda.verify_block(&draft6, &mut g_vr, None).unwrap();
    assert!(
        max_rel_err(g_vo.logits.as_slice(), c_vo.logits.as_slice()) <= 1e-4,
        "CUDA verify_block M=6 drift"
    );
    cpu_ref
        .commit_verify_block(&mut c_vr, &c_vo.replay, 5)
        .unwrap();
    cuda.commit_verify_block(&mut g_vr, &g_vo.replay, 5)
        .unwrap();
    let c_next = cpu_ref.step(81, &mut c_vr).unwrap();
    let g_next = cuda.step(81, &mut g_vr).unwrap();
    assert!(
        max_rel_err(g_next.as_slice(), c_next.as_slice()) <= 1e-4,
        "CUDA verify_block M=6 rollback drift"
    );
}

#[cfg(feature = "burn-cuda")]
#[test]
fn cuda_burn_soft_mtp_and_f16_state_parity() {
    let mut cfg = full_arch_config(true, "layer");
    cfg.mtp_depth = 2;
    let st_bytes = build_random_safetensors_for_test(&mut cfg, true, 65601);
    let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();

    let mut cpu = BurnGorgonEngine::load_from_store(cfg.clone(), &store, BurnDevice::Cpu).unwrap();
    let mut cuda_f32 = BurnGorgonEngine::load_from_store_with_precision(
        cfg.clone(),
        &store,
        BurnDevice::Cuda,
        WeightPrecision::F32,
    )
    .unwrap();
    let mut cuda_f16 = BurnGorgonEngine::load_from_store_with_precision(
        cfg,
        &store,
        BurnDevice::Cuda,
        WeightPrecision::F16,
    )
    .unwrap();

    let prompt = [3u32, 11, 27, 45, 61, 14];
    let (c_pre, mut c_st) = cpu.prefill(&prompt).unwrap();
    let (g32_pre, mut g32_st) = cuda_f32.prefill(&prompt).unwrap();
    let (g16_pre, mut g16_st) = cuda_f16.prefill(&prompt).unwrap();

    assert!(max_rel_err(g32_pre.as_slice(), c_pre.as_slice()) <= 1e-4);
    assert!(g16_pre.as_slice().iter().all(|v| v.is_finite()));
    assert!(max_rel_err(g16_pre.as_slice(), g32_pre.as_slice()) < 5e-3);

    let first_tok = argmax_f32(g32_pre.last_row());
    let c_drafts = cpu.draft_mtp(&c_st, first_tok, 2).unwrap();
    let g_drafts = cuda_f32.draft_mtp(&g32_st, first_tok, 2).unwrap();
    assert_eq!(g_drafts, c_drafts);

    let block = [first_tok, g_drafts[0], g_drafts[1]];
    let c_vg = cpu.verify_block_greedy(&block, &mut c_st, None).unwrap();
    let g32_vg = cuda_f32
        .verify_block_greedy(&block, &mut g32_st, None)
        .unwrap();
    let g16_vg = cuda_f16
        .verify_block_greedy(&block, &mut g16_st, None)
        .unwrap();
    assert_eq!(g32_vg.argmax_tokens, c_vg.argmax_tokens);
    assert_eq!(g16_vg.argmax_tokens, c_vg.argmax_tokens);
}

#[test]
fn cpu_burn_pld_replay_ssm_greedy_parity_across_hybrid_layers() {
    let mut gdn2_cfg = full_arch_config(true, "sublayer");
    gdn2_cfg.recurrent_mixer = "gdn2".to_string();
    gdn2_cfg.gdn_head_dim = 16;

    let arch_cases = [
        (
            "mamba2+gqa+engram+moe",
            full_arch_config(true, "sublayer"),
            59801u64,
        ),
        ("gdn2+gqa+engram+moe", gdn2_cfg, 59802u64),
    ];

    for (label, mut cfg, seed) in arch_cases {
        cfg.mtp_depth = 2;
        let st_bytes = build_random_safetensors_for_test(&mut cfg, false, seed);
        let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();
        let mut engine = BurnGorgonEngine::load_from_store(cfg, &store, BurnDevice::Cpu).unwrap();

        // 1. Explicit ReplaySSM verify_block_greedy + commit_verify_block rollback parity for:
        //    - full hit (accepted == block.len())
        //    - partial rejection rollback (accepted == 2 of 5)
        //    - full rejection rollback (accepted == 1 of 5, i.e., 0 drafts accepted)
        let prompt_rb = [4u32, 9, 17, 25, 33, 41];
        let (pf_logits, base_st) = engine.prefill(&prompt_rb).unwrap();
        let first_tok = argmax_f32(pf_logits.last_row());
        let snap = engine.snapshot(&base_st);
        let block = [first_tok, 12, 24, 36, 48];
        let follow_tok = 63u32;

        for accepted in [1usize, 2, block.len()] {
            let mut st_rb = engine.restore(&snap);
            let vg = engine
                .verify_block_greedy(&block, &mut st_rb, None)
                .unwrap();
            assert_eq!(vg.argmax_tokens.len(), block.len());
            engine
                .commit_verify_block(&mut st_rb, &vg.replay, accepted)
                .unwrap();

            let mut st_seq = engine.restore(&snap);
            for &tok in block.iter().take(accepted) {
                let _ = engine.step(tok, &mut st_seq).unwrap();
            }

            let rb_logits = engine.step(follow_tok, &mut st_rb).unwrap();
            let seq_logits = engine.step(follow_tok, &mut st_seq).unwrap();
            let err = max_rel_err(rb_logits.as_slice(), seq_logits.as_slice());
            assert!(
                err <= 1e-4,
                "{label}: ReplaySSM rollback parity failed at accepted={accepted}: rel_err={err}"
            );
            assert_eq!(
                argmax_f32(rb_logits.as_slice()),
                argmax_f32(seq_logits.as_slice()),
                "{label}: greedy argmax diverged after rollback at accepted={accepted}"
            );
        }

        // 2. End-to-end greedy decode parity: SpeculativeMode::Pld (max_k = 4, 8, 16) vs SpeculativeMode::Off
        //    covering both zero-match fallback (unique prompt) and suffix-match rounds (repeating prompt).
        let unique_prompt: Vec<u32> = (1..=12).collect();
        let repeating_prompt: Vec<u32> =
            vec![5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 99, 5, 10, 15, 20, 25];
        let gen_len = 14usize;

        for (prompt_kind, prompt) in [
            ("unique_zero_match", &unique_prompt),
            ("repeating", &repeating_prompt),
        ] {
            // Baseline: SpeculativeMode::Off
            let (off_pf, mut off_st) = engine.prefill(prompt).unwrap();
            let off_first = argmax_f32(off_pf.last_row());
            let mut off_dec = SpeculativeDecoder::new(SpeculativeConfig {
                mode: SpeculativeMode::Off,
                max_k: 8,
                moe_spec_budget: None,
                ..Default::default()
            });
            let mut off_tokens = vec![off_first];
            let mut off_history = prompt.clone();
            off_history.push(off_first);
            let mut off_last = off_first;
            while off_tokens.len() < gen_len {
                let out = off_dec
                    .decode_round_greedy(&mut engine, &mut off_st, off_last, &off_history)
                    .unwrap();
                for tok in out.emitted_tokens {
                    off_tokens.push(tok);
                    off_history.push(tok);
                    off_last = tok;
                    if off_tokens.len() >= gen_len {
                        break;
                    }
                }
            }
            assert_eq!(off_dec.stats().suffix_drafted, 0);
            assert_eq!(off_dec.stats().mtp_drafted, 0);

            for max_k in [4usize, 8usize, 16usize] {
                let (pld_pf, mut pld_st) = engine.prefill(prompt).unwrap();
                let pld_first = argmax_f32(pld_pf.last_row());
                let mut pld_dec = SpeculativeDecoder::new(SpeculativeConfig {
                    mode: SpeculativeMode::Pld,
                    prompt_lookup_min: 2,
                    prompt_lookup_max: 8,
                    max_k,
                    min_k: 1,
                    moe_spec_budget: None,
                    ..Default::default()
                });
                let mut pld_tokens = vec![pld_first];
                let mut pld_history = prompt.clone();
                pld_history.push(pld_first);
                let mut pld_last = pld_first;
                while pld_tokens.len() < gen_len {
                    let out = pld_dec
                        .decode_round_greedy(&mut engine, &mut pld_st, pld_last, &pld_history)
                        .unwrap();
                    for tok in out.emitted_tokens {
                        pld_tokens.push(tok);
                        pld_history.push(tok);
                        pld_last = tok;
                        if pld_tokens.len() >= gen_len {
                            break;
                        }
                    }
                }

                assert_eq!(
                    pld_tokens, off_tokens,
                    "{label} ({prompt_kind}, max_k={max_k}): PLD greedy output diverged from --spec-mode off"
                );
                assert_eq!(
                    pld_dec.stats().mtp_drafted,
                    0,
                    "{label}: SpeculativeMode::Pld must never invoke Soft-MTP"
                );
            }
        }
    }
}

#[test]
fn deterministic_multiturn_file_edit_pld_benchmark() {
    /// Wraps a real `BurnGorgonEngine` so `prefill`, `step_greedy`, `verify_block_greedy`,
    /// and `commit_verify_block` execute real hybrid Mamba-2/GQA/Engram/MoE compute and
    /// ReplaySSM rollback, while steering greedy argmax along a deterministic ground-truth
    /// multi-turn code-edit completion for reproducible acceptance-rate and throughput testing.
    struct GuidedEditBurnEngine {
        inner: BurnGorgonEngine,
        prompt_len: usize,
        target: Vec<u32>,
    }

    impl GuidedEditBurnEngine {
        fn expected_next(&self, pos_after_input: usize) -> u32 {
            let idx = pos_after_input.saturating_sub(self.prompt_len);
            self.target
                .get(idx)
                .copied()
                .unwrap_or_else(|| *self.target.last().unwrap_or(&0))
        }
    }

    impl Engine for GuidedEditBurnEngine {
        fn init_state(&self) -> gorgon_serve::Result<EngineState> {
            self.inner.init_state()
        }
        fn prefill(&mut self, tokens: &[u32]) -> gorgon_serve::Result<(EngineLogits, EngineState)> {
            let (mut logits, state) = self.inner.prefill(tokens)?;
            let first = self.target[0] as usize;
            let v = self.inner.vocab_size();
            let last_start = (tokens.len() - 1) * v;
            let row = &mut logits.data[last_start..last_start + v];
            row.fill(-10.0);
            row[first] = 10.0;
            Ok((logits, state))
        }
        fn prefill_with_state(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
        ) -> gorgon_serve::Result<EngineLogits> {
            self.inner.prefill_with_state(tokens, state)
        }
        fn step(
            &mut self,
            token: u32,
            state: &mut EngineState,
        ) -> gorgon_serve::Result<EngineLogits> {
            let mut logits = self.inner.step(token, state)?;
            let next = self.expected_next(state.position()) as usize;
            logits.data.fill(-10.0);
            logits.data[next] = 10.0;
            Ok(logits)
        }
        fn step_greedy(
            &mut self,
            token: u32,
            state: &mut EngineState,
        ) -> gorgon_serve::Result<u32> {
            let _ = self.inner.step_greedy(token, state)?;
            Ok(self.expected_next(state.position()))
        }
        fn verify_block(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
            moe_budget: Option<usize>,
        ) -> gorgon_serve::Result<VerifyBlockOutput> {
            let start_pos = state.position();
            let mut out = self.inner.verify_block(tokens, state, moe_budget)?;
            let v = self.inner.vocab_size();
            for i in 0..tokens.len() {
                let next = self.expected_next(start_pos + i + 1) as usize;
                let row = &mut out.logits.data[i * v..(i + 1) * v];
                row.fill(-10.0);
                row[next] = 10.0;
            }
            Ok(out)
        }
        fn verify_block_greedy(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
            moe_budget: Option<usize>,
        ) -> gorgon_serve::Result<VerifyBlockGreedyOutput> {
            let start_pos = state.position();
            let mut out = self.inner.verify_block_greedy(tokens, state, moe_budget)?;
            for (i, slot) in out.argmax_tokens.iter_mut().enumerate().take(tokens.len()) {
                *slot = self.expected_next(start_pos + i + 1);
            }
            Ok(out)
        }
        fn commit_verify_block(
            &self,
            state: &mut EngineState,
            replay: &ReplayBuffer,
            accepted: usize,
        ) -> gorgon_serve::Result<()> {
            self.inner.commit_verify_block(state, replay, accepted)
        }
        fn draft_mtp(
            &self,
            state: &EngineState,
            last_token: u32,
            max_k: usize,
        ) -> gorgon_serve::Result<Vec<u32>> {
            self.inner.draft_mtp(state, last_token, max_k)
        }
        fn snapshot(&self, state: &EngineState) -> StateSnapshot {
            self.inner.snapshot(state)
        }
        fn restore(&self, snap: &StateSnapshot) -> EngineState {
            self.inner.restore(snap)
        }
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn config(&self) -> &ModelConfig {
            self.inner.config()
        }
    }

    let tok = ServeTokenizer::byte_fallback(256);
    let mut cfg = full_arch_config(true, "sublayer");
    cfg.vocab_size = 256;
    let st_bytes = build_random_safetensors_for_test(&mut cfg, false, 59899);
    let store = BurnWeightStore::from_bytes(st_bytes, cfg.quant.clone()).unwrap();

    // Multi-turn file-edit workload:
    // Turn 1: anchored edit on a Rust helper function (verbatim anchors + 1-line edit)
    // Turn 2: function rewrite reusing prior turn's file contents + signature
    let turn1_prompt = "\
File: src/math.rs\n\
pub fn clamp_window(min_len: usize, max_len: usize) -> (usize, usize) {\n\
    let lo = min_len.max(1);\n\
    let hi = max_len.max(lo);\n\
    (lo, hi)\n\
}\n\
Edit: enforce upper bound <= 16 on hi.\n";
    let turn1_target = "\
pub fn clamp_window(min_len: usize, max_len: usize) -> (usize, usize) {\n\
    let lo = min_len.max(1);\n\
    let hi = max_len.max(lo).min(16);\n\
    (lo, hi)\n\
}\n";

    let turn2_prompt = format!(
        "{turn1_prompt}Assistant:\n{turn1_target}User: Rewrite clamp_window as validate_window returning Result.\n"
    );
    let turn2_target = "\
pub fn validate_window(min_len: usize, max_len: usize) -> Result<(usize, usize), &'static str> {\n\
    let lo = min_len.max(1);\n\
    let hi = max_len.max(lo).min(16);\n\
    Ok((lo, hi))\n\
}\n";

    let workloads = [
        ("turn1_anchored_edit", turn1_prompt, turn1_target),
        (
            "turn2_function_rewrite",
            turn2_prompt.as_str(),
            turn2_target,
        ),
    ];

    for (name, prompt_str, target_str) in workloads {
        let prompt_ids = tok.encode(prompt_str).unwrap();
        let target_ids = tok.encode(target_str).unwrap();
        let n_gen = target_ids.len();

        // Run SpeculativeMode::Off baseline
        let inner_off =
            BurnGorgonEngine::load_from_store(cfg.clone(), &store, BurnDevice::Cpu).unwrap();
        let mut eng_off = GuidedEditBurnEngine {
            inner: inner_off,
            prompt_len: prompt_ids.len(),
            target: target_ids.clone(),
        };
        let t_off = Instant::now();
        let (off_pf, mut off_st) = eng_off.prefill(&prompt_ids).unwrap();
        let mut off_out = vec![argmax_f32(off_pf.last_row())];
        let mut off_hist = prompt_ids.clone();
        off_hist.push(off_out[0]);
        let mut off_last = off_out[0];
        let mut off_dec = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::Off,
            max_k: 8,
            moe_spec_budget: None,
            ..Default::default()
        });
        while off_out.len() < n_gen {
            let round = off_dec
                .decode_round_greedy(&mut eng_off, &mut off_st, off_last, &off_hist)
                .unwrap();
            for t in round.emitted_tokens {
                off_out.push(t);
                off_hist.push(t);
                off_last = t;
                if off_out.len() >= n_gen {
                    break;
                }
            }
        }
        let off_ms = t_off.elapsed().as_secs_f64() * 1000.0;

        // Run SpeculativeMode::Pld (max_k = 8, prompt_lookup_min = 2, prompt_lookup_max = 8)
        let inner_pld =
            BurnGorgonEngine::load_from_store(cfg.clone(), &store, BurnDevice::Cpu).unwrap();
        let mut eng_pld = GuidedEditBurnEngine {
            inner: inner_pld,
            prompt_len: prompt_ids.len(),
            target: target_ids.clone(),
        };
        let t_pld = Instant::now();
        let (pld_pf, mut pld_st) = eng_pld.prefill(&prompt_ids).unwrap();
        let mut pld_out = vec![argmax_f32(pld_pf.last_row())];
        let mut pld_hist = prompt_ids.clone();
        pld_hist.push(pld_out[0]);
        let mut pld_last = pld_out[0];
        let mut pld_dec = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::Pld,
            prompt_lookup_min: 2,
            prompt_lookup_max: 8,
            max_k: 8,
            min_k: 1,
            moe_spec_budget: None,
            ..Default::default()
        });
        while pld_out.len() < n_gen {
            let round = pld_dec
                .decode_round_greedy(&mut eng_pld, &mut pld_st, pld_last, &pld_hist)
                .unwrap();
            for t in round.emitted_tokens {
                pld_out.push(t);
                pld_hist.push(t);
                pld_last = t;
                if pld_out.len() >= n_gen {
                    break;
                }
            }
        }
        let pld_ms = t_pld.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            pld_out, off_out,
            "{name}: PLD multi-turn edit output must be bit-identical to --spec-mode off"
        );
        assert_eq!(pld_out, target_ids);

        let st = pld_dec.stats();
        let wall_speedup = if pld_ms > 0.0 { off_ms / pld_ms } else { 1.0 };
        println!(
            "[PLD benchmark] {name}: emitted={} rounds={} tau={:.2} suffix_drafted={} suffix_accepted={} accept_rate={:.1}% off_ms={:.1} pld_ms={:.1} wall_speedup={:.2}x",
            st.total_emitted,
            st.rounds,
            st.tau(),
            st.suffix_drafted,
            st.suffix_accepted,
            st.suffix_acceptance_rate() * 100.0,
            off_ms,
            pld_ms,
            wall_speedup,
        );

        assert!(st.suffix_drafted > 0, "{name}: expected suffix drafts");
        assert!(
            st.suffix_acceptance_rate() > 0.0,
            "{name}: expected positive suffix acceptance rate"
        );
        assert!(st.tau() > 1.0, "{name}: expected tau > 1.0");
        assert!(
            st.rounds < st.total_emitted,
            "{name}: expected fewer forward rounds than emitted tokens"
        );
        assert_eq!(
            st.mtp_drafted, 0,
            "{name}: standalone PLD must not invoke Soft-MTP"
        );
    }
}
