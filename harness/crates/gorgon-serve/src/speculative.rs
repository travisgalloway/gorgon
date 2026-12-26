//! Cascaded speculative decoding:
//! - Zero-weight `SuffixDecoding` n-gram/suffix matcher over active prompt + turn history
//! - Optional `Soft-MTP` sequential draft head fallback (`mtp_depth > 0`)
//! - `MoE-Spec` unique routed-expert union budgeting (`B = 8..10` for `K >= 3`)
//! - ReplaySSM batched `verify_block` rollback
//! - Dynamic `K` backoff (`3 -> 2 -> 1`) on low rolling acceptance.

use std::collections::VecDeque;

use candle_core::IndexOp;

use crate::engine::{Engine, EngineState};
use crate::error::Result;

/// Zero-weight `SuffixDecoding` drafter matching repeated code spans and tool schemas
/// in the active prompt and generation history.
#[derive(Debug, Clone)]
pub struct SuffixDecoder {
    pub max_match_len: usize,
    pub min_match_len: usize,
}

impl Default for SuffixDecoder {
    fn default() -> Self {
        Self {
            max_match_len: 16,
            min_match_len: 2,
        }
    }
}

impl SuffixDecoder {
    /// Propose up to `max_k` continuation tokens by finding the longest recent suffix
    /// of `history` that appeared earlier in `history`.
    pub fn draft(&self, history: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || history.len() <= self.min_match_len {
            return Vec::new();
        }
        let max_len = self.max_match_len.min(history.len() - 1);
        for match_len in (self.min_match_len..=max_len).rev() {
            let needle = &history[history.len() - match_len..];
            // Search backwards for the most recent earlier occurrence with at least 1 continuation token.
            let search_end = history.len() - match_len;
            for start in (0..search_end).rev() {
                if history[start..start + match_len] == *needle {
                    let cont_start = start + match_len;
                    let avail = (history.len() - cont_start).min(max_k);
                    if avail > 0 {
                        return history[cont_start..cont_start + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Default maximum prompt+context length (tokens) for `Soft-MTP` drafting.
pub const DEFAULT_MTP_MAX_CTX: usize = 32768;

/// Configuration for the cascaded speculative decoder.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    pub max_k: usize,
    pub min_k: usize,
    /// `MoE-Spec` expert-union budget applied when drafting `K >= 3` tokens.
    pub moe_spec_budget: Option<usize>,
    /// Maximum prompt+context length (tokens) where `Soft-MTP` drafting remains active.
    /// Zero-weight `SuffixDecoding` remains active above this threshold.
    pub mtp_max_ctx: usize,
    /// Number of verification rounds in the rolling acceptance window.
    pub backoff_window: usize,
    /// Drop `K` by 1 when rolling acceptance ratio falls below this threshold.
    pub backoff_threshold: f32,
    /// Increase `K` by 1 (up to `max_k`) when rolling acceptance ratio meets or exceeds this threshold.
    pub recover_threshold: f32,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            max_k: 3,
            min_k: 1,
            moe_spec_budget: Some(8),
            mtp_max_ctx: DEFAULT_MTP_MAX_CTX,
            backoff_window: 8,
            backoff_threshold: 0.45,
            recover_threshold: 0.70,
        }
    }
}

/// Outcome of one speculative decode round.
#[derive(Debug, Clone)]
pub struct SpecRoundOutcome {
    /// Tokens newly emitted in this round (`[accepted_drafts..., bonus_token]`).
    pub emitted_tokens: Vec<u32>,
    /// Number of draft tokens proposed in this round.
    pub drafted: usize,
    /// Number of draft tokens accepted in this round.
    pub accepted_drafts: usize,
    /// Maximum unique routed experts activated across any MoE layer during `verify_block`.
    pub max_active_experts: usize,
}

/// Per-session cascaded speculative decoder with dynamic `K` backoff.
#[derive(Debug, Clone)]
pub struct SpeculativeDecoder {
    cfg: SpeculativeConfig,
    suffix: SuffixDecoder,
    current_k: usize,
    acceptance_history: VecDeque<f32>,
}

impl SpeculativeDecoder {
    pub fn new(cfg: SpeculativeConfig) -> Self {
        let initial_k = if cfg.max_k == 0 {
            0
        } else {
            cfg.max_k.max(cfg.min_k).max(1)
        };
        Self {
            cfg,
            suffix: SuffixDecoder::default(),
            current_k: initial_k,
            acceptance_history: VecDeque::new(),
        }
    }

    pub fn current_k(&self) -> usize {
        self.current_k
    }

    /// Record the outcome of a verification round and adjust `current_k` dynamically.
    pub fn record_acceptance(&mut self, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        let ratio = (accepted as f32) / (drafted as f32);
        if self.acceptance_history.len() >= self.cfg.backoff_window.max(1) {
            self.acceptance_history.pop_front();
        }
        self.acceptance_history.push_back(ratio);

        if self.acceptance_history.len() >= self.cfg.backoff_window.max(1) {
            let avg: f32 = self.acceptance_history.iter().sum::<f32>()
                / (self.acceptance_history.len() as f32);
            if avg < self.cfg.backoff_threshold && self.current_k > self.cfg.min_k {
                self.current_k -= 1;
                self.acceptance_history.clear();
            } else if avg >= self.cfg.recover_threshold && self.current_k < self.cfg.max_k {
                self.current_k += 1;
                self.acceptance_history.clear();
            }
        }
    }

    /// Propose up to `current_k` draft tokens using `SuffixDecoding` first, then `Soft-MTP` fallback
    /// when `history.len() <= mtp_max_ctx`.
    pub fn propose(
        &self,
        engine: &dyn Engine,
        state: &EngineState,
        last_token: u32,
        history: &[u32],
    ) -> Result<Vec<u32>> {
        if self.current_k == 0 {
            return Ok(Vec::new());
        }
        let mut drafts = self.suffix.draft(history, self.current_k);
        if drafts.is_empty() && self.cfg.mtp_max_ctx > 0 && history.len() <= self.cfg.mtp_max_ctx {
            drafts = engine.draft_mtp(state, last_token, self.current_k)?;
        }
        Ok(drafts)
    }

    /// Execute one speculative decode round (or 1-token step when no drafts are proposed).
    ///
    /// `last_token` is the most recently emitted token NOT yet fed into `state`.
    /// `sampler` maps a raw `(vocab_size,)` fp32 logit slice to a sampled token ID.
    pub fn decode_round<F>(
        &mut self,
        engine: &mut dyn Engine,
        state: &mut EngineState,
        last_token: u32,
        history: &[u32],
        mut sampler: F,
    ) -> Result<SpecRoundOutcome>
    where
        F: FnMut(&[f32]) -> u32,
    {
        let drafts = self.propose(engine, state, last_token, history)?;
        if drafts.is_empty() {
            let logits = engine.step(last_token, state)?;
            let logits_vec = logits.squeeze(0)?.to_vec1::<f32>()?;
            let next_tok = sampler(&logits_vec);
            return Ok(SpecRoundOutcome {
                emitted_tokens: vec![next_tok],
                drafted: 0,
                accepted_drafts: 0,
                max_active_experts: 0,
            });
        }

        let k = drafts.len();
        let mut block = Vec::with_capacity(k + 1);
        block.push(last_token);
        block.extend_from_slice(&drafts);

        let budget = if k >= 3 {
            self.cfg.moe_spec_budget
        } else {
            None
        };
        let vout = engine.verify_block(&block, state, budget)?;

        let mut emitted = Vec::with_capacity(k + 1);
        let mut accepted = 0usize;
        for (i, &draft_tok) in drafts.iter().enumerate() {
            let row = vout.logits.i((0, i, ..))?.to_vec1::<f32>()?;
            let sampled = sampler(&row);
            if sampled == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(sampled);
                break;
            }
        }
        if accepted == k {
            let bonus_row = vout.logits.i((0, k, ..))?.to_vec1::<f32>()?;
            let bonus = sampler(&bonus_row);
            emitted.push(bonus);
        }

        // Commit strictly the `accepted + 1` consumed tokens (`last_token` + `drafts[..accepted]`).
        engine.commit_verify_block(state, &vout.replay, accepted + 1)?;
        self.record_acceptance(accepted, k);

        Ok(SpecRoundOutcome {
            emitted_tokens: emitted,
            drafted: k,
            accepted_drafts: accepted,
            max_active_experts: vout.max_active_experts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::ModelConfig;
    use crate::engine::CandleGorgonEngine;

    fn test_config() -> ModelConfig {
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
                "n_experts": 12,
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

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32)
    }

    #[test]
    fn suffix_decoding_drafts_repeated_span_from_history() {
        let sd = SuffixDecoder::default();
        let history = vec![10, 20, 30, 40, 50, 99, 10, 20, 30];
        let drafts = sd.draft(&history, 3);
        assert_eq!(drafts, vec![40, 50, 99]);
    }

    #[test]
    fn dynamic_k_backs_off_and_recovers() {
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 3,
            min_k: 1,
            moe_spec_budget: Some(8),
            backoff_window: 4,
            backoff_threshold: 0.45,
            recover_threshold: 0.70,
            ..Default::default()
        });
        assert_eq!(dec.current_k(), 3);
        for _ in 0..4 {
            dec.record_acceptance(0, 3);
        }
        assert_eq!(dec.current_k(), 2);
        for _ in 0..4 {
            dec.record_acceptance(0, 2);
        }
        assert_eq!(dec.current_k(), 1);
        for _ in 0..4 {
            dec.record_acceptance(1, 1);
        }
        assert_eq!(dec.current_k(), 2);
    }

    #[test]
    fn replay_ssm_partial_acceptance_matches_exact_sequential_decode() {
        let mut engine = CandleGorgonEngine::new_random_for_test(test_config(), 55).unwrap();
        let prompt = [3u32, 11, 29, 7, 15];

        let (prefill_logits, mut spec_state) = engine.prefill(&prompt).unwrap();
        let first_tok = argmax(
            &prefill_logits
                .i((0, prompt.len() - 1, ..))
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );

        // Force a 4-token verify_block where drafts are intentionally wrong after the first token.
        let block = [first_tok, 127, 126, 125];
        let vout = engine.verify_block(&block, &mut spec_state, None).unwrap();
        // Roll back to accept 2 tokens (`first_tok` + `127`) and reject the rest.
        engine
            .commit_verify_block(&mut spec_state, &vout.replay, 2)
            .unwrap();
        let probe_tok = 42u32;
        let after_rb = engine
            .step(probe_tok, &mut spec_state)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // Oracle: exact unspeculated sequential decode of prompt + [first_tok, 127, probe_tok].
        let (_, mut seq_state) = engine.prefill(&prompt).unwrap();
        let _ = engine.step(first_tok, &mut seq_state).unwrap();
        let _ = engine.step(127, &mut seq_state).unwrap();
        let oracle = engine
            .step(probe_tok, &mut seq_state)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let max_diff = after_rb
            .iter()
            .zip(oracle.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = after_rb
            .iter()
            .zip(oracle.iter())
            .map(|(a, b)| a.abs().max(b.abs()))
            .fold(1e-6f32, f32::max);
        assert!(
            max_diff / max_ref < 1e-4,
            "ReplaySSM rollback parity failed: rel_err={}",
            max_diff / max_ref
        );
    }

    #[test]
    fn moe_spec_budget_caps_active_routed_experts() {
        let mut engine = CandleGorgonEngine::new_random_for_test(test_config(), 66).unwrap();
        let (_, mut state) = engine.prefill(&[1, 2, 3]).unwrap();
        let vout = engine
            .verify_block(&[4, 5, 6, 7, 8, 9], &mut state, Some(4))
            .unwrap();
        assert!(
            vout.max_active_experts <= 4,
            "MoE-Spec budget cap violated: active={}",
            vout.max_active_experts
        );
    }

    #[test]
    fn replay_ssm_partial_acceptance_zero_one_full_and_v2_plus_variants() {
        let configs = [
            // Default Mamba-2 + GQA + MoE + Engram (conv_width = 4)
            test_config(),
            // Engram with conv_width = 0
            serde_json::from_str::<ModelConfig>(
                r#"{
                    "d_model": 32, "n_layers": 4, "d_state": 8, "expand": 2, "d_conv": 4,
                    "head_dim": 16, "vocab_size": 128, "chunk_size": 4, "block_mode": "paired",
                    "attn_layers": [3], "n_attn_heads": 4, "n_kv_heads": 2,
                    "attn_qk_norm": true, "attn_output_gate": true,
                    "n_experts": 4, "top_k": 2, "n_shared_experts": 1,
                    "use_engram": true, "engram_layers": [1], "engram_orders": [2, 3],
                    "engram_n_heads": 2, "engram_head_dim": 8, "engram_table_size": 61,
                    "engram_conv_width": 0
                }"#,
            )
            .unwrap(),
            // v2+: GDN-2 + Block AttnRes + LatentMoE + Soft-MTP
            serde_json::from_str::<ModelConfig>(
                r#"{
                    "d_model": 32, "n_layers": 4, "d_state": 8, "expand": 2, "d_conv": 4,
                    "head_dim": 16, "vocab_size": 128, "block_mode": "paired",
                    "recurrent_mixer": "gdn2", "gdn_head_dim": 16,
                    "attn_layers": [3], "n_attn_heads": 4, "n_kv_heads": 2,
                    "attn_qk_norm": true, "attn_output_gate": true,
                    "n_experts": 4, "top_k": 2, "n_shared_experts": 1,
                    "moe_latent_dim": 16, "use_block_attn_res": true,
                    "attn_res_block_size": 2, "attn_res_granularity": "sublayer",
                    "mtp_depth": 2
                }"#,
            )
            .unwrap(),
        ];

        let prompt = [3u32, 11, 29, 7, 15];
        let block = [21u32, 42, 63, 84];
        let probe_tok = 9u32;

        for (cfg_idx, cfg) in configs.into_iter().enumerate() {
            let mut engine =
                CandleGorgonEngine::new_random_for_test(cfg, 700 + cfg_idx as u64).unwrap();
            for accepted in [0usize, 1, block.len()] {
                let (_, mut spec_state) = engine.prefill(&prompt).unwrap();
                let pre_mtp = engine.draft_mtp(&spec_state, prompt[4], 2).unwrap();

                let vout = engine.verify_block(&block, &mut spec_state, None).unwrap();
                engine
                    .commit_verify_block(&mut spec_state, &vout.replay, accepted)
                    .unwrap();

                if accepted == 0 {
                    let post_mtp = engine.draft_mtp(&spec_state, prompt[4], 2).unwrap();
                    assert_eq!(
                        pre_mtp, post_mtp,
                        "cfg {cfg_idx}: accepted=0 mutated last_trunk_hidden"
                    );
                }

                let after_rb = engine
                    .step(probe_tok, &mut spec_state)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();

                // Oracle: fresh prefill + sequential steps for block[..accepted] + probe_tok
                let (_, mut seq_state) = engine.prefill(&prompt).unwrap();
                for &tok in &block[..accepted] {
                    let _ = engine.step(tok, &mut seq_state).unwrap();
                }
                let oracle = engine
                    .step(probe_tok, &mut seq_state)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();

                let max_diff = after_rb
                    .iter()
                    .zip(oracle.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_ref = after_rb
                    .iter()
                    .zip(oracle.iter())
                    .map(|(a, b)| a.abs().max(b.abs()))
                    .fold(1e-6f32, f32::max);
                assert!(
                    max_diff / max_ref < 1e-4,
                    "cfg {cfg_idx} accepted={accepted} rollback parity failed: rel_err={}",
                    max_diff / max_ref
                );
            }
        }
    }

    #[test]
    fn decode_round_recovers_k_from_one_when_acceptance_recovers() {
        let mut engine = CandleGorgonEngine::new_random_for_test(test_config(), 777).unwrap();
        let (_, mut state) = engine.prefill(&[10, 20, 30, 10, 20]).unwrap();
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 2,
            min_k: 1,
            moe_spec_budget: None,
            backoff_window: 2,
            backoff_threshold: 0.45,
            recover_threshold: 0.70,
            ..Default::default()
        });
        // Force backoff to K = 1
        dec.record_acceptance(0, 2);
        dec.record_acceptance(0, 2);
        assert_eq!(dec.current_k(), 1);

        // With repeating history, K=1 must still propose 1 draft token and recover to K=2 on acceptance.
        let history = vec![10u32, 20, 30, 10, 20];
        let out1 = dec
            .decode_round(&mut engine, &mut state, 20, &history, |_| 30)
            .unwrap();
        assert_eq!(out1.drafted, 1);
        assert_eq!(out1.accepted_drafts, 1);

        let out2 = dec
            .decode_round(&mut engine, &mut state, 20, &history, |_| 30)
            .unwrap();
        assert_eq!(out2.drafted, 1);
        assert_eq!(out2.accepted_drafts, 1);
        assert_eq!(dec.current_k(), 2);
    }

    #[test]
    fn propose_skips_draft_mtp_above_mtp_max_ctx_while_keeping_suffix_active() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingMtpEngine {
            cfg: ModelConfig,
            mtp_calls: AtomicUsize,
        }

        impl Engine for CountingMtpEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState {
                    layer_states: Vec::new(),
                    engram_states: Vec::new(),
                    engram_token_history: Vec::new(),
                    position: 0,
                    last_trunk_hidden: None,
                })
            }
            fn prefill(&mut self, _tokens: &[u32]) -> Result<(candle_core::Tensor, EngineState)> {
                unreachable!()
            }
            fn prefill_with_state(
                &mut self,
                _tokens: &[u32],
                _state: &mut EngineState,
            ) -> Result<candle_core::Tensor> {
                unreachable!()
            }
            fn step(
                &mut self,
                _token: u32,
                _state: &mut EngineState,
            ) -> Result<candle_core::Tensor> {
                unreachable!()
            }
            fn verify_block(
                &mut self,
                _tokens: &[u32],
                _state: &mut EngineState,
                _moe_budget: Option<usize>,
            ) -> Result<crate::engine::VerifyBlockOutput> {
                unreachable!()
            }
            fn commit_verify_block(
                &self,
                _state: &mut EngineState,
                _replay: &crate::engine::ReplayBuffer,
                _accepted: usize,
            ) -> Result<()> {
                unreachable!()
            }
            fn draft_mtp(
                &self,
                _state: &EngineState,
                _last_token: u32,
                k: usize,
            ) -> Result<Vec<u32>> {
                self.mtp_calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![99; k])
            }
            fn snapshot(&self, _state: &EngineState) -> crate::engine::StateSnapshot {
                unreachable!()
            }
            fn restore(&self, _snap: &crate::engine::StateSnapshot) -> EngineState {
                unreachable!()
            }
            fn vocab_size(&self) -> usize {
                self.cfg.vocab_size
            }
            fn config(&self) -> &ModelConfig {
                &self.cfg
            }
        }

        let engine = CountingMtpEngine {
            cfg: test_config(),
            mtp_calls: AtomicUsize::new(0),
        };
        let state = engine.init_state().unwrap();
        let dec = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 3,
            mtp_max_ctx: 8,
            ..Default::default()
        });

        // 1. At/below mtp_max_ctx with no suffix match -> falls back to draft_mtp.
        let short_unique: Vec<u32> = (1..=8).collect();
        let drafts_short = dec.propose(&engine, &state, 8, &short_unique).unwrap();
        assert_eq!(drafts_short, vec![99, 99, 99]);
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);

        // 2. Above mtp_max_ctx with no suffix match -> skips draft_mtp completely.
        let long_unique: Vec<u32> = (1..=9).collect();
        let drafts_long = dec.propose(&engine, &state, 9, &long_unique).unwrap();
        assert!(drafts_long.is_empty());
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);

        // 3. Above mtp_max_ctx WITH a repeating suffix -> SuffixDecoding remains active.
        let long_repeating = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20];
        let drafts_suffix = dec.propose(&engine, &state, 20, &long_repeating).unwrap();
        assert_eq!(drafts_suffix, vec![30, 40, 50]);
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);

        // 4. mtp_max_ctx == 0 disables draft_mtp even on empty or short history while keeping SuffixDecoding active.
        let dec_zero = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 3,
            mtp_max_ctx: 0,
            ..Default::default()
        });
        assert!(dec_zero
            .propose(&engine, &state, 1, &[])
            .unwrap()
            .is_empty());
        assert!(dec_zero
            .propose(&engine, &state, 1, &[1, 2, 3])
            .unwrap()
            .is_empty());
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            dec_zero
                .propose(&engine, &state, 20, &long_repeating)
                .unwrap(),
            vec![30, 40, 50]
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);
    }
}
