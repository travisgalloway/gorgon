#![forbid(unsafe_code)]

use gorgon_config::ModelConfig;
use gorgon_serve::engine::burn_engine::build_random_safetensors_for_test;
use gorgon_serve::engine::burn_engine::quant::BurnWeightStore;
use gorgon_serve::{
    BurnDevice, BurnGorgonEngine, Engine, EngineState, SpeculativeConfig, SpeculativeDecoder,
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
