//! Cross-language Python -> Rust fp32 numerical parity checker.
//!
//! Reads a fixture directory exported by `tests/test_gorgon_serve_parity.py`:
//! - `model.safetensors` + `model.safetensors.config.json`
//! - `fixture.json`: `{ "tokens": [...], "split_at": N, "draft_tokens": [...], "accept_count": M, "tol": 1e-4 }`
//! - `ref_logits.safetensors`: `"prefill"`, `"step"`, `"suffix_prefill"`, `"rollback_next"`

use std::path::Path;

use candle_core::Device;
use serde::Deserialize;

use crate::engine::quant::{view_to_f32_vec, WeightStore};
use crate::engine::{CandleGorgonEngine, Engine};
use crate::error::{Result, ServeError};

#[derive(Debug, Deserialize)]
pub struct ParityFixtureSpec {
    pub tokens: Vec<u32>,
    pub split_at: usize,
    pub draft_tokens: Vec<u32>,
    pub accept_count: usize,
    #[serde(default = "default_tol")]
    pub tol: f32,
}

fn default_tol() -> f32 {
    1e-4
}

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub prefill_rel_err: f32,
    pub step_rel_err: f32,
    pub suffix_prefill_rel_err: f32,
    pub rollback_rel_err: f32,
}

fn max_rel_err(got: &[f32], expected: &[f32]) -> Result<f32> {
    if got.len() != expected.len() {
        return Err(ServeError::State(format!(
            "parity length mismatch: got {} vs expected {}",
            got.len(),
            expected.len()
        )));
    }
    let mut max_diff = 0.0f32;
    let mut max_ref = 1e-6f32;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(ServeError::State(format!(
                "non-finite value in parity comparison: got={a}, expected={b}"
            )));
        }
        max_diff = max_diff.max((a - b).abs());
        max_ref = max_ref.max(a.abs()).max(b.abs());
    }
    Ok(max_diff / max_ref)
}

/// Run the full fp32 Python-vs-Rust parity suite against an exported fixture directory
/// using the default `CandleGorgonEngine`.
pub fn run_parity_fixture(dir: &Path) -> Result<ParityReport> {
    let weights_path = dir.join("model.safetensors");
    let mut engine = CandleGorgonEngine::load_from_files(&weights_path, None, Device::Cpu)?;
    run_parity_fixture_with_engine(dir, &mut engine)
}

/// Run the full fp32 Python-vs-Rust parity suite against an exported fixture directory
/// using any backend implementing the `Engine` trait.
pub fn run_parity_fixture_with_engine(dir: &Path, engine: &mut dyn Engine) -> Result<ParityReport> {
    let spec_path = dir.join("fixture.json");
    let ref_path = dir.join("ref_logits.safetensors");

    let spec: ParityFixtureSpec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?)?;

    let ref_bytes = std::fs::read(&ref_path)?;
    let ref_st = safetensors::SafeTensors::deserialize(&ref_bytes)?;
    let (ref_prefill, _) = view_to_f32_vec("prefill", &ref_st.tensor("prefill")?)?;
    let (ref_step, _) = view_to_f32_vec("step", &ref_st.tensor("step")?)?;
    let (ref_suffix, _) = view_to_f32_vec("suffix_prefill", &ref_st.tensor("suffix_prefill")?)?;
    let (ref_rollback, _) = view_to_f32_vec("rollback_next", &ref_st.tensor("rollback_next")?)?;

    // 1. Full prefill
    let (prefill_logits, _) = engine.prefill(&spec.tokens)?;
    let prefill_rel_err = max_rel_err(prefill_logits.as_slice(), &ref_prefill)?;

    // 2. Step-by-step decode
    let mut step_state = engine.init_state()?;
    let mut step_vec = Vec::with_capacity(ref_step.len());
    for &tok in &spec.tokens {
        let l = engine.step(tok, &mut step_state)?;
        step_vec.extend_from_slice(l.as_slice());
    }
    let step_rel_err = max_rel_err(&step_vec, &ref_step)?;

    // 3. Prefix snapshot + stateful suffix prefill
    let prefix = &spec.tokens[..spec.split_at];
    let suffix = &spec.tokens[spec.split_at..];
    let (_, pre_st) = engine.prefill(prefix)?;
    let snap = engine.snapshot(&pre_st);
    let mut restored = engine.restore(&snap);
    let suffix_logits = engine.prefill_with_state(suffix, &mut restored)?;
    let suffix_prefill_rel_err = max_rel_err(suffix_logits.as_slice(), &ref_suffix)?;

    // 4. ReplaySSM verify_block + partial rollback + next step
    let (_, mut rb_state) = engine.prefill(&spec.tokens)?;
    let vout = engine.verify_block(&spec.draft_tokens, &mut rb_state, None)?;
    engine.commit_verify_block(&mut rb_state, &vout.replay, spec.accept_count)?;
    let probe_tok = spec.tokens[0];
    let next_logits = engine.step(probe_tok, &mut rb_state)?;
    let rollback_rel_err = max_rel_err(next_logits.as_slice(), &ref_rollback)?;

    let report = ParityReport {
        prefill_rel_err,
        step_rel_err,
        suffix_prefill_rel_err,
        rollback_rel_err,
    };

    if prefill_rel_err > spec.tol
        || step_rel_err > spec.tol
        || suffix_prefill_rel_err > spec.tol
        || rollback_rel_err > spec.tol
    {
        return Err(ServeError::State(format!(
            "parity tolerance {} exceeded: {report:?}",
            spec.tol
        )));
    }
    let _ = WeightStore::from_bytes; // keep import clean
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::ModelConfig;
    use crate::engine::{BatchedEngineState, RolloutGroupRequest};
    use crate::prefix_cache::PrefixStateCache;

    fn paired_mamba2_moe_engram_config() -> ModelConfig {
        serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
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
                "use_engram": true,
                "engram_layers": [1],
                "engram_orders": [2, 3],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 61,
                "engram_conv_width": 4
            }"#,
        )
        .unwrap()
    }

    fn gdn2_latent_moe_attn_res_config() -> ModelConfig {
        serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 4,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 128,
                "block_mode": "paired",
                "recurrent_mixer": "gdn2",
                "gdn_head_dim": 16,
                "attn_layers": [3],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "attn_qk_norm": true,
                "attn_output_gate": true,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1,
                "moe_latent_dim": 16,
                "use_block_attn_res": true,
                "attn_res_block_size": 2,
                "attn_res_granularity": "sublayer"
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn batched_grouped_decode_matches_single_sequence_fp32_parity() {
        for (cfg, seed) in [
            (paired_mamba2_moe_engram_config(), 701u64),
            (gdn2_latent_moe_attn_res_config(), 702u64),
        ] {
            let mut engine = CandleGorgonEngine::new_random_for_test(cfg, seed).unwrap();
            let prompt = vec![5u32, 17, 42, 3, 88];
            let g = 4usize;

            // Step-by-step logit parity: B = G batched step vs B = 1 single-sequence step.
            let (_, single_prefill_state) = engine.prefill(&prompt).unwrap();
            let mut batch_state =
                BatchedEngineState::from_single(&single_prefill_state, g).unwrap();
            let mut lane_states = vec![single_prefill_state; g];
            let step_tokens_seq = [[11u32, 22, 33, 44], [55, 66, 77, 88], [9, 18, 27, 36]];

            for step_toks in &step_tokens_seq {
                let (batch_logits, _) = engine
                    .step_batch_with_routing(step_toks, &mut batch_state, false)
                    .unwrap();
                let batch_rows = batch_logits.to_vec2::<f32>().unwrap();
                for lane in 0..g {
                    let single_logits = engine
                        .step(step_toks[lane], &mut lane_states[lane])
                        .unwrap();
                    let err = max_rel_err(&batch_rows[lane], single_logits.as_slice()).unwrap();
                    assert!(
                        err <= 1e-4,
                        "B={g} vs B=1 fp32 logit parity failed on lane {lane}: rel_err={err}"
                    );
                }
            }

            // Full rollout_group parity with identical deterministic seeds vs G=1 single rollouts.
            let seeds = vec![101u64, 202, 303, 404];
            let mut cache = PrefixStateCache::new(4);
            let group_req = RolloutGroupRequest {
                prompt_ids: prompt.clone(),
                group_size: g,
                max_new_tokens: 6,
                temperature: 0.9,
                top_k: 16,
                top_p: 0.95,
                eos_ids: vec![],
                seeds: seeds.clone(),
                return_logprobs: true,
                return_routing: true,
            };
            let group_out = engine.rollout_group(&group_req, Some(&mut cache)).unwrap();
            assert_eq!(group_out.prompt_prefill_count, 1);
            assert_eq!(group_out.lanes.len(), g);

            for (lane, &lane_seed) in seeds.iter().enumerate() {
                let single_req = RolloutGroupRequest {
                    prompt_ids: prompt.clone(),
                    group_size: 1,
                    max_new_tokens: 6,
                    temperature: 0.9,
                    top_k: 16,
                    top_p: 0.95,
                    eos_ids: vec![],
                    seeds: vec![lane_seed],
                    return_logprobs: true,
                    return_routing: false,
                };
                let single_out = engine.rollout_group(&single_req, None).unwrap();
                assert_eq!(
                    group_out.lanes[lane].token_ids,
                    single_out.lanes[0].token_ids
                );
                let lp_diff = (group_out.lanes[lane].seq_logp - single_out.lanes[0].seq_logp).abs();
                assert!(
                    lp_diff < 1e-4,
                    "lane {lane} seq_logp mismatch: diff={lp_diff}"
                );
                let sum_tok_lp: f64 = group_out.lanes[lane]
                    .token_logps
                    .iter()
                    .map(|&v| v as f64)
                    .sum();
                assert!(
                    (group_out.lanes[lane].seq_logp - sum_tok_lp).abs() < 1e-4,
                    "seq_logp != sum(token_logps) on lane {lane}"
                );
            }
        }
    }

    #[test]
    fn batched_grouped_decode_r3_routing_bit_identical_to_single_sequence() {
        let cfg = paired_mamba2_moe_engram_config();
        let engine = CandleGorgonEngine::new_random_for_test(cfg, 808).unwrap();
        let prompt = vec![4u32, 12, 29, 7];
        let seeds = vec![11u64, 22, 33, 44];
        let g = seeds.len();

        let group_req = RolloutGroupRequest {
            prompt_ids: prompt.clone(),
            group_size: g,
            max_new_tokens: 5,
            temperature: 0.8,
            top_k: 20,
            top_p: 1.0,
            eos_ids: vec![],
            seeds: seeds.clone(),
            return_logprobs: true,
            return_routing: true,
        };
        let group_out = engine.rollout_group(&group_req, None).unwrap();
        let group_routing = group_out.routing.expect("routing captured");
        assert_eq!(group_routing.n_layers, 4);
        assert_eq!(group_routing.group_size, g);
        assert_eq!(group_routing.seq_len, prompt.len() + 5 - 1);
        assert_eq!(group_routing.top_k, 2);

        let stride_lane = group_routing.seq_len * group_routing.top_k;
        let stride_layer = g * stride_lane;

        for (lane, &lane_seed) in seeds.iter().enumerate() {
            let single_req = RolloutGroupRequest {
                prompt_ids: prompt.clone(),
                group_size: 1,
                max_new_tokens: 5,
                temperature: 0.8,
                top_k: 20,
                top_p: 1.0,
                eos_ids: vec![],
                seeds: vec![lane_seed],
                return_logprobs: true,
                return_routing: true,
            };
            let single_out = engine.rollout_group(&single_req, None).unwrap();
            let single_routing = single_out.routing.expect("single routing captured");
            assert_eq!(single_routing.n_layers, group_routing.n_layers);
            assert_eq!(single_routing.seq_len, group_routing.seq_len);
            assert_eq!(single_routing.top_k, group_routing.top_k);

            for layer in 0..group_routing.n_layers {
                let g_start = layer * stride_layer + lane * stride_lane;
                let s_start = layer * stride_lane;
                assert_eq!(
                    &group_routing.data[g_start..g_start + stride_lane],
                    &single_routing.data[s_start..s_start + stride_lane],
                    "R3 routing mismatch at layer={layer} lane={lane}"
                );
            }
        }
    }

    #[test]
    fn batched_grouped_decode_per_lane_early_eos_masking() {
        let cfg = paired_mamba2_moe_engram_config();
        let engine = CandleGorgonEngine::new_random_for_test(cfg, 909).unwrap();
        let prompt = vec![2u32, 8, 15];

        // First run without EOS to discover lane 0's 2nd generated token and lane 1's tokens.
        let probe = engine
            .rollout_group(
                &RolloutGroupRequest {
                    prompt_ids: prompt.clone(),
                    group_size: 2,
                    max_new_tokens: 6,
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    eos_ids: vec![],
                    seeds: vec![1001, 2002],
                    return_logprobs: true,
                    return_routing: false,
                },
                None,
            )
            .unwrap();
        let early_eos = probe.lanes[0].token_ids[1];
        // Ensure lane 1 doesn't hit the same token on step 0/1 (if it did, pick token[2]).
        let eos_tok = if probe.lanes[1].token_ids.contains(&early_eos) {
            probe.lanes[0]
                .token_ids
                .iter()
                .copied()
                .find(|t| !probe.lanes[1].token_ids.contains(t))
                .unwrap_or(early_eos)
        } else {
            early_eos
        };
        let expected_lane0_len = probe.lanes[0]
            .token_ids
            .iter()
            .position(|&t| t == eos_tok)
            .unwrap()
            + 1;

        let masked = engine
            .rollout_group(
                &RolloutGroupRequest {
                    prompt_ids: prompt,
                    group_size: 2,
                    max_new_tokens: 6,
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    eos_ids: vec![eos_tok],
                    seeds: vec![1001, 2002],
                    return_logprobs: true,
                    return_routing: false,
                },
                None,
            )
            .unwrap();

        assert_eq!(masked.lanes[0].finish_reason, "stop");
        assert_eq!(masked.lanes[0].token_ids.len(), expected_lane0_len);
        assert_eq!(masked.lanes[0].token_logps.len(), expected_lane0_len);
        let expected_lp0: f64 = probe.lanes[0].token_logps[..expected_lane0_len]
            .iter()
            .map(|&v| v as f64)
            .sum();
        assert!((masked.lanes[0].seq_logp - expected_lp0).abs() < 1e-4);

        if !probe.lanes[1].token_ids.contains(&eos_tok) {
            assert_eq!(masked.lanes[1].finish_reason, "length");
            assert_eq!(masked.lanes[1].token_ids, probe.lanes[1].token_ids);
            assert!((masked.lanes[1].seq_logp - probe.lanes[1].seq_logp).abs() < 1e-4);
        }
    }
}
