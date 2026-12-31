//! Cascaded speculative decoding:
//! - Zero-weight `SuffixDecoding` n-gram/suffix matcher over active prompt + turn history
//! - Optional `Soft-MTP` sequential draft head fallback (`mtp_depth > 0`)
//! - `MoE-Spec` unique routed-expert union budgeting (`B = 8..10` for `K >= 3`)
//! - ReplaySSM batched `verify_block` rollback
//! - Dynamic `K` backoff (`3 -> 2 -> 1`) on low rolling acceptance.

use std::collections::VecDeque;

use crate::engine::{Engine, EngineState};
use crate::error::Result;

/// Default minimum n-gram match length for Prompt Lookup Decoding (`SuffixDecoding`).
pub const DEFAULT_PROMPT_LOOKUP_MIN: usize = 2;
/// Default maximum n-gram match length for Prompt Lookup Decoding (`SuffixDecoding`).
pub const DEFAULT_PROMPT_LOOKUP_MAX: usize = 8;
/// Maximum supported speculative draft length (`--spec-max-k` / `--num-speculative-tokens`).
pub const MAX_SPECULATIVE_TOKENS: usize = 16;

/// Zero-weight `SuffixDecoding` drafter (Prompt Lookup Decoding) matching repeated code spans
/// and tool schemas in the active prompt and generation history.
#[derive(Debug, Clone)]
pub struct SuffixDecoder {
    pub max_match_len: usize,
    pub min_match_len: usize,
}

/// Public alias reconciling Prompt Lookup Decoding (`#598`) with `SuffixDecoder` (`#593`/`#607`).
pub type PromptLookupProposer = SuffixDecoder;

impl Default for SuffixDecoder {
    fn default() -> Self {
        Self::new(DEFAULT_PROMPT_LOOKUP_MIN, DEFAULT_PROMPT_LOOKUP_MAX)
    }
}

impl SuffixDecoder {
    /// Construct a bounded n-gram proposer, clamping `min_match_len >= 1` and
    /// `max_match_len >= min_match_len`.
    pub fn new(min_match_len: usize, max_match_len: usize) -> Self {
        let min_match_len = min_match_len.max(1);
        let max_match_len = max_match_len.max(min_match_len);
        Self {
            max_match_len,
            min_match_len,
        }
    }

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

/// Speculative proposer selection mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeculativeMode {
    /// Disable speculative decoding completely (always 1-token step).
    Off,
    /// Standalone draft-free n-gram Prompt Lookup Decoding (never invokes `draft_mtp`).
    Pld,
    /// Cascaded hybrid: Prompt Lookup Decoding first, falling back to `Soft-MTP`
    /// when `mtp_max_ctx > 0 && history.len() <= mtp_max_ctx`.
    #[default]
    PldThenMtp,
    /// Neural `Soft-MTP` drafting only (bypasses Prompt Lookup Decoding, respects `mtp_max_ctx`).
    MtpOnly,
}

/// Default maximum prompt+context length (tokens) for `Soft-MTP` drafting.
pub const DEFAULT_MTP_MAX_CTX: usize = 32768;

/// Configuration for the cascaded speculative decoder.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Proposer selection mode (`Off`, `Pld`, `PldThenMtp`, `MtpOnly`).
    pub mode: SpeculativeMode,
    /// Minimum n-gram suffix length for Prompt Lookup Decoding.
    pub prompt_lookup_min: usize,
    /// Maximum n-gram suffix length for Prompt Lookup Decoding.
    pub prompt_lookup_max: usize,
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
            mode: SpeculativeMode::PldThenMtp,
            prompt_lookup_min: DEFAULT_PROMPT_LOOKUP_MIN,
            prompt_lookup_max: DEFAULT_PROMPT_LOOKUP_MAX,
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

/// Source of speculative draft tokens for a decode round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    None,
    Suffix,
    SoftMtp,
}

/// Cumulative per-source speculative decoding telemetry (#595).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    pub rounds: usize,
    pub total_emitted: usize,
    pub suffix_drafted: usize,
    pub suffix_accepted: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
}

impl SpeculativeStats {
    /// Mean emitted tokens per decode round (`tau >= 1.0`).
    pub fn tau(&self) -> f64 {
        if self.rounds == 0 {
            1.0
        } else {
            (self.total_emitted as f64) / (self.rounds as f64)
        }
    }

    /// Fraction of Prompt Lookup (`SuffixDecoding`) drafted tokens accepted (`0.0` if none drafted).
    pub fn suffix_acceptance_rate(&self) -> f64 {
        if self.suffix_drafted == 0 {
            0.0
        } else {
            (self.suffix_accepted as f64) / (self.suffix_drafted as f64)
        }
    }

    /// Fraction of `Soft-MTP` drafted tokens accepted (`0.0` if none drafted).
    pub fn mtp_acceptance_rate(&self) -> f64 {
        if self.mtp_drafted == 0 {
            0.0
        } else {
            (self.mtp_accepted as f64) / (self.mtp_drafted as f64)
        }
    }

    /// Combined acceptance rate across both `SuffixDecoding` and `Soft-MTP` (`0.0` if none drafted).
    pub fn overall_acceptance_rate(&self) -> f64 {
        let total_drafted = self.suffix_drafted + self.mtp_drafted;
        if total_drafted == 0 {
            0.0
        } else {
            ((self.suffix_accepted + self.mtp_accepted) as f64) / (total_drafted as f64)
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
    /// Which drafter produced the proposed tokens for this round.
    pub draft_source: DraftSource,
}

/// Per-session cascaded speculative decoder with dynamic `K` backoff.
#[derive(Debug, Clone)]
pub struct SpeculativeDecoder {
    cfg: SpeculativeConfig,
    suffix: SuffixDecoder,
    current_k: usize,
    acceptance_history: VecDeque<f32>,
    stats: SpeculativeStats,
}

impl SpeculativeDecoder {
    pub fn new(cfg: SpeculativeConfig) -> Self {
        let initial_k = if cfg.mode == SpeculativeMode::Off || cfg.max_k == 0 {
            0
        } else {
            cfg.max_k.max(cfg.min_k).max(1)
        };
        let suffix = SuffixDecoder::new(cfg.prompt_lookup_min, cfg.prompt_lookup_max);
        Self {
            cfg,
            suffix,
            current_k: initial_k,
            acceptance_history: VecDeque::new(),
            stats: SpeculativeStats::default(),
        }
    }

    pub fn mode(&self) -> SpeculativeMode {
        self.cfg.mode
    }

    pub fn current_k(&self) -> usize {
        self.current_k
    }

    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }

    /// Subtract un-emitted tail tokens discarded from the latest speculative round
    /// due to early termination (EOS, stop sequence, JSON completion, or `max_tokens`)
    /// so `stats.total_emitted` and `stats.tau()` reflect only actually emitted tokens.
    pub fn record_discarded_tokens(&mut self, discarded: usize) {
        self.stats.total_emitted = self.stats.total_emitted.saturating_sub(discarded);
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

    /// Propose up to `current_k` draft tokens along with the active `DraftSource`.
    pub fn propose_with_source(
        &self,
        engine: &dyn Engine,
        state: &EngineState,
        last_token: u32,
        history: &[u32],
    ) -> Result<(Vec<u32>, DraftSource)> {
        if self.cfg.mode == SpeculativeMode::Off || self.current_k == 0 {
            return Ok((Vec::new(), DraftSource::None));
        }

        match self.cfg.mode {
            SpeculativeMode::Off => Ok((Vec::new(), DraftSource::None)),
            SpeculativeMode::Pld => {
                let drafts = self.suffix.draft(history, self.current_k);
                if !drafts.is_empty() {
                    Ok((drafts, DraftSource::Suffix))
                } else {
                    Ok((Vec::new(), DraftSource::None))
                }
            }
            SpeculativeMode::PldThenMtp => {
                let drafts = self.suffix.draft(history, self.current_k);
                if !drafts.is_empty() {
                    return Ok((drafts, DraftSource::Suffix));
                }
                if self.cfg.mtp_max_ctx > 0 && history.len() <= self.cfg.mtp_max_ctx {
                    let mtp_drafts = engine.draft_mtp(state, last_token, self.current_k)?;
                    if !mtp_drafts.is_empty() {
                        return Ok((mtp_drafts, DraftSource::SoftMtp));
                    }
                }
                Ok((Vec::new(), DraftSource::None))
            }
            SpeculativeMode::MtpOnly => {
                if self.cfg.mtp_max_ctx > 0 && history.len() <= self.cfg.mtp_max_ctx {
                    let mtp_drafts = engine.draft_mtp(state, last_token, self.current_k)?;
                    if !mtp_drafts.is_empty() {
                        return Ok((mtp_drafts, DraftSource::SoftMtp));
                    }
                }
                Ok((Vec::new(), DraftSource::None))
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
        let (drafts, _) = self.propose_with_source(engine, state, last_token, history)?;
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
        let (drafts, draft_source) =
            self.propose_with_source(engine, state, last_token, history)?;
        if drafts.is_empty() {
            let logits = engine.step(last_token, state)?;
            let next_tok = sampler(logits.as_slice());
            self.stats.rounds += 1;
            self.stats.total_emitted += 1;
            return Ok(SpecRoundOutcome {
                emitted_tokens: vec![next_tok],
                drafted: 0,
                accepted_drafts: 0,
                max_active_experts: 0,
                draft_source: DraftSource::None,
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
            let sampled = sampler(vout.logits.row(i));
            if sampled == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(sampled);
                break;
            }
        }
        if accepted == k {
            let bonus = sampler(vout.logits.row(k));
            emitted.push(bonus);
        }

        // Commit strictly the `accepted + 1` consumed tokens (`last_token` + `drafts[..accepted]`).
        engine.commit_verify_block(state, &vout.replay, accepted + 1)?;
        self.record_acceptance(accepted, k);
        self.stats.rounds += 1;
        self.stats.total_emitted += emitted.len();
        match draft_source {
            DraftSource::Suffix => {
                self.stats.suffix_drafted += k;
                self.stats.suffix_accepted += accepted;
            }
            DraftSource::SoftMtp => {
                self.stats.mtp_drafted += k;
                self.stats.mtp_accepted += accepted;
            }
            DraftSource::None => {}
        }

        Ok(SpecRoundOutcome {
            emitted_tokens: emitted,
            drafted: k,
            accepted_drafts: accepted,
            max_active_experts: vout.max_active_experts,
            draft_source,
        })
    }

    /// Execute one greedy speculative decode round using `step_greedy` / `verify_block_greedy`
    /// (allowing GPU engines to run batched argmax on-device and read back `4 * M` bytes
    /// instead of full `(M, vocab_size)` `f32` logits).
    pub fn decode_round_greedy(
        &mut self,
        engine: &mut dyn Engine,
        state: &mut EngineState,
        last_token: u32,
        history: &[u32],
    ) -> Result<SpecRoundOutcome> {
        let (drafts, draft_source) =
            self.propose_with_source(engine, state, last_token, history)?;
        if drafts.is_empty() {
            let next_tok = engine.step_greedy(last_token, state)?;
            self.stats.rounds += 1;
            self.stats.total_emitted += 1;
            return Ok(SpecRoundOutcome {
                emitted_tokens: vec![next_tok],
                drafted: 0,
                accepted_drafts: 0,
                max_active_experts: 0,
                draft_source: DraftSource::None,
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
        let vout = engine.verify_block_greedy(&block, state, budget)?;
        if vout.argmax_tokens.len() != block.len() {
            return Err(crate::error::ServeError::State(format!(
                "verify_block_greedy returned {} tokens for block of length {}",
                vout.argmax_tokens.len(),
                block.len()
            )));
        }

        let mut emitted = Vec::with_capacity(k + 1);
        let mut accepted = 0usize;
        for (i, &draft_tok) in drafts.iter().enumerate() {
            let sampled = vout.argmax_tokens[i];
            if sampled == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(sampled);
                break;
            }
        }
        if accepted == k {
            emitted.push(vout.argmax_tokens[k]);
        }

        // Commit strictly the `accepted + 1` consumed tokens (`last_token` + `drafts[..accepted]`).
        engine.commit_verify_block(state, &vout.replay, accepted + 1)?;
        self.record_acceptance(accepted, k);
        self.stats.rounds += 1;
        self.stats.total_emitted += emitted.len();
        match draft_source {
            DraftSource::Suffix => {
                self.stats.suffix_drafted += k;
                self.stats.suffix_accepted += accepted;
            }
            DraftSource::SoftMtp => {
                self.stats.mtp_drafted += k;
                self.stats.mtp_accepted += accepted;
            }
            DraftSource::None => {}
        }

        Ok(SpecRoundOutcome {
            emitted_tokens: emitted,
            drafted: k,
            accepted_drafts: accepted,
            max_active_experts: vout.max_active_experts,
            draft_source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::ModelConfig;
    use crate::engine::BurnGorgonEngine;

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
        let mut engine = BurnGorgonEngine::new_random_for_test(test_config(), 55).unwrap();
        let prompt = [3u32, 11, 29, 7, 15];

        let (prefill_logits, mut spec_state) = engine.prefill(&prompt).unwrap();
        let first_tok = argmax(prefill_logits.last_row());

        // Force a 4-token verify_block where drafts are intentionally wrong after the first token.
        let block = [first_tok, 127, 126, 125];
        let vout = engine.verify_block(&block, &mut spec_state, None).unwrap();
        // Roll back to accept 2 tokens (`first_tok` + `127`) and reject the rest.
        engine
            .commit_verify_block(&mut spec_state, &vout.replay, 2)
            .unwrap();
        let probe_tok = 42u32;
        let after_rb = engine.step(probe_tok, &mut spec_state).unwrap();

        // Oracle: exact unspeculated sequential decode of prompt + [first_tok, 127, probe_tok].
        let (_, mut seq_state) = engine.prefill(&prompt).unwrap();
        let _ = engine.step(first_tok, &mut seq_state).unwrap();
        let _ = engine.step(127, &mut seq_state).unwrap();
        let oracle = engine.step(probe_tok, &mut seq_state).unwrap();

        let max_diff = after_rb
            .as_slice()
            .iter()
            .zip(oracle.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = after_rb
            .as_slice()
            .iter()
            .zip(oracle.as_slice().iter())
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
        let mut engine = BurnGorgonEngine::new_random_for_test(test_config(), 66).unwrap();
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
                BurnGorgonEngine::new_random_for_test(cfg, 700 + cfg_idx as u64).unwrap();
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

                let after_rb = engine.step(probe_tok, &mut spec_state).unwrap();

                // Oracle: fresh prefill + sequential steps for block[..accepted] + probe_tok
                let (_, mut seq_state) = engine.prefill(&prompt).unwrap();
                for &tok in &block[..accepted] {
                    let _ = engine.step(tok, &mut seq_state).unwrap();
                }
                let oracle = engine.step(probe_tok, &mut seq_state).unwrap();

                let max_diff = after_rb
                    .as_slice()
                    .iter()
                    .zip(oracle.as_slice().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_ref = after_rb
                    .as_slice()
                    .iter()
                    .zip(oracle.as_slice().iter())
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
        let mut engine = BurnGorgonEngine::new_random_for_test(test_config(), 777).unwrap();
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
                Ok(EngineState::empty())
            }
            fn prefill(
                &mut self,
                _tokens: &[u32],
            ) -> Result<(crate::engine::EngineLogits, EngineState)> {
                unreachable!()
            }
            fn prefill_with_state(
                &mut self,
                _tokens: &[u32],
                _state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                unreachable!()
            }
            fn step(
                &mut self,
                _token: u32,
                _state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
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

    fn mtp_test_config() -> ModelConfig {
        let mut cfg = test_config();
        cfg.mtp_depth = 2;
        cfg
    }

    fn deterministic_sampled(logits: &[f32], temp: f32, rng_state: &mut u64) -> u32 {
        // Xorshift64* deterministic PRNG shared between speculated and baseline decode.
        let mut x = *rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *rng_state = x;
        let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);

        let inv_t = 1.0f64 / (temp as f64);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut probs = Vec::with_capacity(logits.len());
        let mut sum = 0.0f64;
        for &v in logits {
            let p = (((v as f64) - max_l) * inv_t).exp();
            probs.push(p);
            sum += p;
        }
        let mut acc = 0.0f64;
        let target = u * sum;
        for (idx, p) in probs.iter().enumerate() {
            acc += *p;
            if acc >= target {
                return idx as u32;
            }
        }
        (logits.len().saturating_sub(1)) as u32
    }

    #[test]
    fn stage6_cascade_lossless_greedy_and_sampled_with_source_counters() {
        let mut engine = BurnGorgonEngine::new_random_for_test(mtp_test_config(), 77).unwrap();
        // Prompt includes both a repeating suffix and unique continuation so both SuffixDecoding and Soft-MTP fire.
        let prompt = [4u32, 8, 15, 16, 23, 42, 4, 8];
        let target_new = 10usize;

        for sampled_mode in [false, true] {
            let mut rng_spec = 0x9E37_79B9_7F4A_7C15u64;
            let mut rng_base = 0x9E37_79B9_7F4A_7C15u64;

            let (pf_logits, mut spec_state) = engine.prefill(&prompt).unwrap();
            let first_row = pf_logits.last_row();
            let first_tok = if sampled_mode {
                deterministic_sampled(first_row, 0.8, &mut rng_spec)
            } else {
                argmax(first_row)
            };

            let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
                max_k: 2,
                min_k: 1,
                moe_spec_budget: None,
                mtp_max_ctx: 128,
                ..Default::default()
            });
            assert_eq!(dec.stats().rounds, 0);
            assert_eq!(dec.stats().tau(), 1.0);
            let mut spec_emitted = vec![first_tok];
            let mut history = prompt.to_vec();
            history.push(first_tok);
            let mut last_tok = first_tok;

            while spec_emitted.len() < target_new {
                let outcome = dec
                    .decode_round(&mut engine, &mut spec_state, last_tok, &history, |row| {
                        if sampled_mode {
                            deterministic_sampled(row, 0.8, &mut rng_spec)
                        } else {
                            argmax(row)
                        }
                    })
                    .unwrap();
                for tok in outcome.emitted_tokens {
                    spec_emitted.push(tok);
                    history.push(tok);
                    last_tok = tok;
                    if spec_emitted.len() >= target_new {
                        break;
                    }
                }
            }

            // Unspeculated baseline with identical sampler stream.
            let (base_pf, mut base_state) = engine.prefill(&prompt).unwrap();
            let base_first_row = base_pf.last_row();
            let base_first = if sampled_mode {
                deterministic_sampled(base_first_row, 0.8, &mut rng_base)
            } else {
                argmax(base_first_row)
            };
            let mut base_emitted = vec![base_first];
            let mut prev = base_first;
            while base_emitted.len() < target_new {
                let logits = engine.step(prev, &mut base_state).unwrap();
                let next_tok = if sampled_mode {
                    deterministic_sampled(logits.as_slice(), 0.8, &mut rng_base)
                } else {
                    argmax(logits.as_slice())
                };
                base_emitted.push(next_tok);
                prev = next_tok;
            }

            assert_eq!(
                spec_emitted, base_emitted,
                "Stage 6 cascade must be 100% token-for-token lossless (sampled_mode={sampled_mode})"
            );
            let st = dec.stats();
            assert!(st.rounds > 0);
            assert!(st.tau() >= 1.0);
            assert!(
                st.suffix_drafted + st.mtp_drafted > 0,
                "expected at least one speculative draft from SuffixDecoding or Soft-MTP"
            );
            assert!(
                st.mtp_drafted > 0,
                "expected Soft-MTP fallback to draft once suffix no longer matches"
            );
        }
    }

    #[test]
    fn stage6_replay_ssm_mtp_fp32_parity_within_1e4() {
        let mut engine = BurnGorgonEngine::new_random_for_test(mtp_test_config(), 91).unwrap();
        let prompt = [5u32, 13, 21, 34, 55];

        let (pf_logits, mut spec_state) = engine.prefill(&prompt).unwrap();
        let first_tok = argmax(pf_logits.last_row());
        let mtp_drafts = engine.draft_mtp(&spec_state, first_tok, 2).unwrap();
        assert_eq!(mtp_drafts.len(), 2);

        let mut block = vec![first_tok];
        block.extend_from_slice(&mtp_drafts);
        let vout = engine.verify_block(&block, &mut spec_state, None).unwrap();
        engine
            .commit_verify_block(&mut spec_state, &vout.replay, 2)
            .unwrap();
        let probe = 19u32;
        let spec_after = engine.step(probe, &mut spec_state).unwrap();

        let (_, mut seq_state) = engine.prefill(&prompt).unwrap();
        let _ = engine.step(first_tok, &mut seq_state).unwrap();
        let _ = engine.step(mtp_drafts[0], &mut seq_state).unwrap();
        let seq_after = engine.step(probe, &mut seq_state).unwrap();

        let mut max_rel = 0.0f32;
        for (a, b) in spec_after
            .as_slice()
            .iter()
            .zip(seq_after.as_slice().iter())
        {
            let denom = b.abs().max(1e-5);
            max_rel = max_rel.max((a - b).abs() / denom);
        }
        assert!(
            max_rel <= 1e-4,
            "ReplaySSM + Soft-MTP rollback fp32 max_rel={max_rel:.3e} exceeded 1e-4"
        );
    }

    #[test]
    fn decode_round_greedy_and_default_argmax_ties_nan_and_full_accept() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::engine::{greedy_argmax_f32, EngineLogits, ReplayBuffer, VerifyBlockOutput};

        // 1. Host greedy_argmax_f32 matches GPU argmax_f32_kernel on ties, NaNs, and empty slices.
        assert_eq!(greedy_argmax_f32(&[]), 0);
        assert_eq!(greedy_argmax_f32(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(greedy_argmax_f32(&[f32::NAN, -2.0, -5.0]), 1);
        assert_eq!(greedy_argmax_f32(&[1.0, 5.0, 5.0, 2.0]), 1);

        struct TieNanMockEngine {
            cfg: ModelConfig,
            drafts: Vec<u32>,
            verify_logits: Vec<f32>,
            step_calls: AtomicUsize,
            commit_accepted: AtomicUsize,
        }

        impl Engine for TieNanMockEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(&mut self, _tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
                unreachable!()
            }
            fn prefill_with_state(
                &mut self,
                _tokens: &[u32],
                _state: &mut EngineState,
            ) -> Result<EngineLogits> {
                unreachable!()
            }
            fn step(&mut self, _token: u32, _state: &mut EngineState) -> Result<EngineLogits> {
                self.step_calls.fetch_add(1, Ordering::SeqCst);
                let mut row = vec![-1.0_f32; self.cfg.vocab_size];
                row[0] = f32::NAN;
                row[7] = 4.0;
                row[9] = 4.0;
                Ok(EngineLogits::new(row, 1, self.cfg.vocab_size))
            }
            fn verify_block(
                &mut self,
                tokens: &[u32],
                _state: &mut EngineState,
                _moe_budget: Option<usize>,
            ) -> Result<VerifyBlockOutput> {
                Ok(VerifyBlockOutput {
                    logits: EngineLogits::new(
                        self.verify_logits.clone(),
                        tokens.len(),
                        self.cfg.vocab_size,
                    ),
                    replay: ReplayBuffer::empty(0, tokens.to_vec()),
                    max_active_experts: 2,
                })
            }
            fn commit_verify_block(
                &self,
                _state: &mut EngineState,
                _replay: &ReplayBuffer,
                accepted: usize,
            ) -> Result<()> {
                self.commit_accepted.store(accepted, Ordering::SeqCst);
                Ok(())
            }
            fn draft_mtp(
                &self,
                _state: &EngineState,
                _last_token: u32,
                max_k: usize,
            ) -> Result<Vec<u32>> {
                Ok(self.drafts.iter().copied().take(max_k).collect())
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

        let cfg = test_config();
        let v = cfg.vocab_size;

        // 2. Empty drafts route through step_greedy with tie-to-smallest-index & NaN-skip.
        let mut eng_empty = TieNanMockEngine {
            cfg: cfg.clone(),
            drafts: Vec::new(),
            verify_logits: Vec::new(),
            step_calls: AtomicUsize::new(0),
            commit_accepted: AtomicUsize::new(0),
        };
        let mut st = eng_empty.init_state().unwrap();
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig {
            max_k: 2,
            min_k: 1,
            ..Default::default()
        });
        let out = dec
            .decode_round_greedy(&mut eng_empty, &mut st, 1, &[1])
            .unwrap();
        assert_eq!(out.emitted_tokens, vec![7]);
        assert_eq!(eng_empty.step_calls.load(Ordering::SeqCst), 1);

        // 3. Full acceptance (accepted == k) via default verify_block_greedy:
        // row 0 ties at 3 & 8 -> picks 3 (matches draft[0]);
        // row 1 has NaN at 0 and max at 5 -> picks 5 (matches draft[1]);
        // row 2 (bonus) ties at 11 & 12 -> picks 11.
        let mut logits = vec![-5.0_f32; 3 * v];
        logits[3] = 2.0;
        logits[8] = 2.0;
        logits[v] = f32::NAN;
        logits[v + 5] = 1.0;
        logits[2 * v + 11] = 3.0;
        logits[2 * v + 12] = 3.0;

        let mut eng_full = TieNanMockEngine {
            cfg,
            drafts: vec![3, 5],
            verify_logits: logits,
            step_calls: AtomicUsize::new(0),
            commit_accepted: AtomicUsize::new(0),
        };
        let mut st2 = eng_full.init_state().unwrap();
        let out2 = dec
            .decode_round_greedy(&mut eng_full, &mut st2, 1, &[1])
            .unwrap();
        assert_eq!(out2.emitted_tokens, vec![3, 5, 11]);
        assert_eq!(out2.accepted_drafts, 2);
        assert_eq!(out2.drafted, 2);
        assert_eq!(eng_full.commit_accepted.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn prompt_lookup_proposer_configurable_bounds_clamping_and_long_spans() {
        // Clamping: min >= 1, max >= min
        let clamped_zero = PromptLookupProposer::new(0, 0);
        assert_eq!(clamped_zero.min_match_len, 1);
        assert_eq!(clamped_zero.max_match_len, 1);

        let clamped_inv = PromptLookupProposer::new(6, 3);
        assert_eq!(clamped_inv.min_match_len, 6);
        assert_eq!(clamped_inv.max_match_len, 6);

        // Default bounds match recommended 2..=8
        let def = PromptLookupProposer::default();
        assert_eq!(def.min_match_len, DEFAULT_PROMPT_LOOKUP_MIN);
        assert_eq!(def.max_match_len, DEFAULT_PROMPT_LOOKUP_MAX);

        // 2..=5 vs 4..=8 sensitivity:
        // History has a 2-token repeat [10, 20] followed by [30, 31, 32, 33, 34, 35, 36, 37]
        // and no 4-token repeat at the tail.
        let history_short_match = vec![10, 20, 30, 31, 32, 33, 34, 35, 36, 37, 99, 10, 20];
        let pld_2_5 = PromptLookupProposer::new(2, 5);
        assert_eq!(pld_2_5.draft(&history_short_match, 4), vec![30, 31, 32, 33]);
        let pld_4_8 = PromptLookupProposer::new(4, 8);
        assert!(pld_4_8.draft(&history_short_match, 4).is_empty());

        // Longer standalone PLD spans (max_k in 4..=16)
        let mut long_history = vec![1, 2, 3, 4];
        let expected_span: Vec<u32> = (100..116).collect();
        long_history.extend_from_slice(&expected_span);
        long_history.extend_from_slice(&[77, 1, 2, 3, 4]);
        for k in [4usize, 8, 12, 16] {
            let drafts = pld_4_8.draft(&long_history, k);
            assert_eq!(drafts.len(), k);
            assert_eq!(drafts, expected_span[..k]);
        }
    }

    #[test]
    fn speculative_modes_dispatch_correctly_and_respect_mtp_max_ctx() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ModeProbeEngine {
            cfg: ModelConfig,
            mtp_calls: AtomicUsize,
        }

        impl Engine for ModeProbeEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(
                &mut self,
                _tokens: &[u32],
            ) -> Result<(crate::engine::EngineLogits, EngineState)> {
                unreachable!()
            }
            fn prefill_with_state(
                &mut self,
                _tokens: &[u32],
                _state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                unreachable!()
            }
            fn step(
                &mut self,
                _token: u32,
                _state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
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
                Ok(vec![88; k])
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

        let engine = ModeProbeEngine {
            cfg: test_config(),
            mtp_calls: AtomicUsize::new(0),
        };
        let state = engine.init_state().unwrap();
        let repeating = vec![10, 20, 30, 40, 50, 60, 10, 20];
        let unique_short = vec![1, 2, 3, 4, 5, 6];
        let unique_long: Vec<u32> = (1..=12).collect();

        // 1. Off: current_k == 0, empty drafts, never calls draft_mtp.
        let dec_off = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::Off,
            max_k: 8,
            mtp_max_ctx: 128,
            ..Default::default()
        });
        assert_eq!(dec_off.mode(), SpeculativeMode::Off);
        assert_eq!(dec_off.current_k(), 0);
        assert_eq!(
            dec_off
                .propose_with_source(&engine, &state, 20, &repeating)
                .unwrap(),
            (Vec::new(), DraftSource::None)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 0);

        // 2. Pld: drafts from suffix when matched; returns empty and NEVER calls draft_mtp on miss,
        // even when history.len() <= mtp_max_ctx.
        let dec_pld = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::Pld,
            prompt_lookup_min: 2,
            prompt_lookup_max: 6,
            max_k: 4,
            mtp_max_ctx: 128,
            ..Default::default()
        });
        assert_eq!(
            dec_pld
                .propose_with_source(&engine, &state, 20, &repeating)
                .unwrap(),
            (vec![30, 40, 50, 60], DraftSource::Suffix)
        );
        assert_eq!(
            dec_pld
                .propose_with_source(&engine, &state, 6, &unique_short)
                .unwrap(),
            (Vec::new(), DraftSource::None)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 0);

        // 3. PldThenMtp: prefers suffix, falls back to MTP when history.len() <= mtp_max_ctx,
        // and skips MTP above mtp_max_ctx.
        let dec_hybrid = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::PldThenMtp,
            max_k: 3,
            mtp_max_ctx: 8,
            ..Default::default()
        });
        assert_eq!(
            dec_hybrid
                .propose_with_source(&engine, &state, 20, &repeating)
                .unwrap(),
            (vec![30, 40, 50], DraftSource::Suffix)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            dec_hybrid
                .propose_with_source(&engine, &state, 6, &unique_short)
                .unwrap(),
            (vec![88, 88, 88], DraftSource::SoftMtp)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            dec_hybrid
                .propose_with_source(&engine, &state, 12, &unique_long)
                .unwrap(),
            (Vec::new(), DraftSource::None)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 1);

        // 4. MtpOnly: bypasses suffix lookup even on repeating history, respects mtp_max_ctx.
        let dec_mtp = SpeculativeDecoder::new(SpeculativeConfig {
            mode: SpeculativeMode::MtpOnly,
            max_k: 2,
            mtp_max_ctx: 8,
            ..Default::default()
        });
        assert_eq!(
            dec_mtp
                .propose_with_source(&engine, &state, 20, &repeating)
                .unwrap(),
            (vec![88, 88], DraftSource::SoftMtp)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            dec_mtp
                .propose_with_source(&engine, &state, 12, &unique_long)
                .unwrap(),
            (Vec::new(), DraftSource::None)
        );
        assert_eq!(engine.mtp_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn speculative_stats_acceptance_rate_edge_cases() {
        let empty = SpeculativeStats::default();
        assert_eq!(empty.tau(), 1.0);
        assert_eq!(empty.suffix_acceptance_rate(), 0.0);
        assert_eq!(empty.mtp_acceptance_rate(), 0.0);
        assert_eq!(empty.overall_acceptance_rate(), 0.0);

        let partial = SpeculativeStats {
            rounds: 4,
            total_emitted: 10,
            suffix_drafted: 8,
            suffix_accepted: 6,
            mtp_drafted: 4,
            mtp_accepted: 0,
        };
        assert!((partial.tau() - 2.5).abs() < 1e-9);
        assert!((partial.suffix_acceptance_rate() - 0.75).abs() < 1e-9);
        assert_eq!(partial.mtp_acceptance_rate(), 0.0);
        assert!((partial.overall_acceptance_rate() - 0.5).abs() < 1e-9);

        let full = SpeculativeStats {
            rounds: 2,
            total_emitted: 10,
            suffix_drafted: 8,
            suffix_accepted: 8,
            mtp_drafted: 0,
            mtp_accepted: 0,
        };
        assert!((full.suffix_acceptance_rate() - 1.0).abs() < 1e-9);
        assert_eq!(full.mtp_acceptance_rate(), 0.0);
        assert!((full.overall_acceptance_rate() - 1.0).abs() < 1e-9);
    }
}
