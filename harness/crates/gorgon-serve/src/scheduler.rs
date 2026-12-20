//! Tier 1 single-worker token-quantum interleaving scheduler.
//!
//! Interleaves active concurrent HTTP/SSE sessions on a dedicated blocking inference
//! worker in fixed token quanta (`4..=8` tokens or 1 `verify_block` round per quantum),
//! eliminating head-of-line blocking with zero state cross-contamination.

use std::collections::VecDeque;
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread;
use std::time::Duration;

use candle_core::IndexOp;
use tokio::sync::mpsc as tokio_mpsc;

use crate::engine::{Engine, EngineState};
use crate::error::{Result, ServeError};
use crate::json_mask::JsonLogitMask;
use crate::prefix_cache::PrefixStateCache;
use crate::speculative::{SpeculativeConfig, SpeculativeDecoder};
use crate::tokenizer::ServeTokenizer;

/// Sampling parameters for a generation request.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub stop_sequences: Vec<String>,
    pub json_mode: bool,
    pub json_schema: Option<serde_json::Value>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            json_mode: false,
            json_schema: None,
            seed: 42,
        }
    }
}

/// Request submitted to the Tier 1 scheduler.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
}

/// Incremental generation event streamed back to an HTTP/SSE handler.
#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Token {
        token_id: u32,
        text: String,
    },
    Finished {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

/// Configuration for the Tier 1 quantum scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub model_id: String,
    pub cache_entries: usize,
    pub quantum_tokens: usize,
    pub speculative: SpeculativeConfig,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            model_id: "gorgon-v2".to_string(),
            cache_entries: 64,
            quantum_tokens: 6,
            speculative: SpeculativeConfig::default(),
        }
    }
}

struct SubmittedJob {
    req: GenerationRequest,
    tx: tokio_mpsc::Sender<GenerationEvent>,
}

/// Async-friendly, cloneable handle to the dedicated inference worker.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: std_mpsc::Sender<SubmittedJob>,
    tokenizer: Arc<ServeTokenizer>,
    model_id: Arc<String>,
}

impl SchedulerHandle {
    /// Spawn the dedicated blocking inference worker thread and return a handle.
    pub fn spawn(engine: Box<dyn Engine>, tokenizer: ServeTokenizer, cfg: SchedulerConfig) -> Self {
        let (tx, rx) = std_mpsc::channel::<SubmittedJob>();
        let tok_arc = Arc::new(tokenizer);
        let tok_worker = Arc::clone(&tok_arc);
        let model_id = Arc::new(cfg.model_id.clone());

        thread::Builder::new()
            .name("gorgon-serve-worker".to_string())
            .spawn(move || {
                run_worker(engine, tok_worker, cfg, rx);
            })
            .expect("failed to spawn gorgon-serve worker thread");

        Self {
            tx,
            tokenizer: tok_arc,
            model_id,
        }
    }

    pub fn tokenizer(&self) -> &ServeTokenizer {
        &self.tokenizer
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Submit a generation job and receive a stream of `GenerationEvent`s.
    pub fn submit(&self, req: GenerationRequest) -> Result<tokio_mpsc::Receiver<GenerationEvent>> {
        if req.prompt_tokens.is_empty() {
            return Err(ServeError::BadRequest(
                "prompt tokenized to 0 tokens".to_string(),
            ));
        }
        let (ev_tx, ev_rx) = tokio_mpsc::channel(64);
        self.tx
            .send(SubmittedJob { req, tx: ev_tx })
            .map_err(|_| ServeError::SchedulerClosed)?;
        Ok(ev_rx)
    }
}

struct ActiveSession {
    prompt_tokens: Vec<u32>,
    all_tokens: Vec<u32>,
    utf8_anchor: usize,
    anchor_emitted: usize,
    generated_text: String,
    sampling: SamplingParams,
    state: Option<EngineState>,
    pending_token: Option<u32>,
    completion_tokens: usize,
    spec: SpeculativeDecoder,
    json_mask: Option<JsonLogitMask>,
    rng_state: u64,
    tx: tokio_mpsc::Sender<GenerationEvent>,
}

impl ActiveSession {
    fn new(
        job: SubmittedJob,
        spec_cfg: SpeculativeConfig,
        tokenizer: &ServeTokenizer,
        vocab_size: usize,
    ) -> Self {
        let json_mask = if job.req.sampling.json_mode {
            Some(JsonLogitMask::new(
                tokenizer,
                vocab_size,
                job.req.sampling.json_schema.clone(),
            ))
        } else {
            None
        };
        let seed = job.req.sampling.seed.max(1);
        let prompt_len = job.req.prompt_tokens.len();
        Self {
            all_tokens: job.req.prompt_tokens.clone(),
            prompt_tokens: job.req.prompt_tokens,
            utf8_anchor: prompt_len,
            anchor_emitted: 0,
            generated_text: String::new(),
            sampling: job.req.sampling,
            state: None,
            pending_token: None,
            completion_tokens: 0,
            spec: SpeculativeDecoder::new(spec_cfg),
            json_mask,
            rng_state: seed,
            tx: job.tx,
        }
    }

    /// Decode the accumulated tail `all_tokens[utf8_anchor..]` and emit only the
    /// newly completed UTF-8 delta (holding back trailing `\u{FFFD}` until the
    /// multi-byte sequence completes, or flushing everything when `flush` is true).
    fn decode_utf8_delta(&mut self, tokenizer: &ServeTokenizer, flush: bool) -> String {
        if self.utf8_anchor >= self.all_tokens.len() {
            return String::new();
        }
        let decoded = tokenizer
            .decode(&self.all_tokens[self.utf8_anchor..], true)
            .unwrap_or_default();
        let stable = if flush {
            decoded.as_str()
        } else {
            decoded.trim_end_matches('\u{FFFD}')
        };
        let delta = if stable.len() >= self.anchor_emitted
            && stable.is_char_boundary(self.anchor_emitted)
        {
            stable[self.anchor_emitted..].to_string()
        } else {
            String::new()
        };
        if flush || !decoded.ends_with('\u{FFFD}') {
            self.utf8_anchor = self.all_tokens.len();
            self.anchor_emitted = 0;
        } else {
            self.anchor_emitted = stable.len();
        }
        delta
    }

    fn sample_logits(&mut self, logits: &[f32]) -> u32 {
        let mut masked: Vec<f32> = logits.to_vec();
        if let Some(ref mask) = self.json_mask {
            mask.apply_to_logits(&mut masked);
        }

        if self.sampling.temperature <= 1e-5 {
            return masked
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
        }

        let inv_t = 1.0 / self.sampling.temperature;
        let max_v = masked
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = masked
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if v.is_finite() {
                    (i, ((v - max_v) * inv_t).exp())
                } else {
                    (i, 0.0)
                }
            })
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        if self.sampling.top_p < 1.0 {
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= self.sampling.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }

        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.rng_state >> 40) as f32) / ((1u32 << 24) as f32);
        let mut acc = 0.0f32;
        for &(idx, p) in &probs {
            acc += p;
            if u <= acc {
                return idx as u32;
            }
        }
        probs.last().map_or(0, |&(idx, _)| idx as u32)
    }

    fn is_stop_token(&self, tok: u32, tokenizer: &ServeTokenizer) -> bool {
        if tok == tokenizer.eos_token_id() {
            return true;
        }
        if let Some(chat_eos) = tokenizer.chat_eos_token_id() {
            if tok == chat_eos {
                return true;
            }
        }
        false
    }

    fn hits_stop_sequence(&self) -> bool {
        self.sampling
            .stop_sequences
            .iter()
            .any(|s| !s.is_empty() && self.generated_text.ends_with(s))
    }
}

fn run_worker(
    mut engine: Box<dyn Engine>,
    tokenizer: Arc<ServeTokenizer>,
    cfg: SchedulerConfig,
    rx: std_mpsc::Receiver<SubmittedJob>,
) {
    let mut cache = PrefixStateCache::new(cfg.cache_entries);
    let mut queue: VecDeque<ActiveSession> = VecDeque::new();
    let quantum = cfg.quantum_tokens.max(1);
    let vocab_size = engine.vocab_size();

    loop {
        // If idle, block until a job arrives or channel closes.
        if queue.is_empty() {
            match rx.recv() {
                Ok(job) => queue.push_back(ActiveSession::new(
                    job,
                    cfg.speculative.clone(),
                    &tokenizer,
                    vocab_size,
                )),
                Err(_) => break,
            }
        }

        // Drain any additional waiting jobs so concurrent sessions interleave immediately.
        while let Ok(job) = rx.try_recv() {
            queue.push_back(ActiveSession::new(
                job,
                cfg.speculative.clone(),
                &tokenizer,
                vocab_size,
            ));
        }

        // Select the next session whose outbound channel has capacity for a full quantum
        // plus terminal events, re-queuing backpressured sessions without blocking the worker.
        let q_len = queue.len();
        let mut selected: Option<ActiveSession> = None;
        for _ in 0..q_len {
            let Some(sess) = queue.pop_front() else {
                break;
            };
            if sess.tx.is_closed() {
                continue;
            }
            let min_cap =
                (quantum.max(sess.spec.current_k() + 1) + 2).min(sess.tx.max_capacity().max(1));
            if sess.tx.capacity() < min_cap {
                queue.push_back(sess);
                continue;
            }
            selected = Some(sess);
            break;
        }

        let Some(mut sess) = selected else {
            if !queue.is_empty() {
                // All queued sessions are backpressured; yield briefly to avoid busy-spinning.
                thread::sleep(Duration::from_millis(1));
            }
            continue;
        };

        let finished = execute_quantum(engine.as_mut(), &mut cache, &tokenizer, &mut sess, quantum);

        if !finished && !sess.tx.is_closed() {
            queue.push_back(sess);
        }
    }
}

/// Execute at most one token quantum (`quantum` tokens or 1 prefill) for `sess`.
/// Returns `true` if the session has finished, errored, or its receiver closed.
fn execute_quantum(
    engine: &mut dyn Engine,
    cache: &mut PrefixStateCache,
    tokenizer: &ServeTokenizer,
    sess: &mut ActiveSession,
    quantum: usize,
) -> bool {
    // Phase A: Initial prefill (with turn-boundary prefix cache lookup).
    if sess.state.is_none() {
        let prompt = &sess.prompt_tokens;
        let res = if let Some((matched, snap)) =
            cache.longest_prefix_up_to(prompt, prompt.len().saturating_sub(1))
        {
            let mut st = engine.restore(&snap);
            engine
                .prefill_with_state(&prompt[matched..], &mut st)
                .map(|l| (l, st))
        } else {
            engine.prefill(prompt)
        };

        let (logits, state) = match res {
            Ok(v) => v,
            Err(e) => {
                let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                return true;
            }
        };

        // Cache turn-boundary prompt snapshot.
        cache.insert(prompt.clone(), engine.snapshot(&state));
        sess.state = Some(state);

        let last_idx = logits.dim(1).unwrap_or(1).saturating_sub(1);
        let last_logits = match logits.i((0, last_idx, ..)).and_then(|t| t.to_vec1::<f32>()) {
            Ok(v) => v,
            Err(e) => {
                let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                return true;
            }
        };

        if sess.sampling.max_tokens == 0 {
            let _ = sess.tx.try_send(GenerationEvent::Finished {
                finish_reason: FinishReason::Length,
                prompt_tokens: sess.prompt_tokens.len(),
                completion_tokens: 0,
            });
            return true;
        }

        let next_tok = sess.sample_logits(&last_logits);
        return emit_and_advance(engine, cache, tokenizer, sess, next_tok);
    }

    // Phase B: Incremental decode for up to `quantum` tokens (or 1 speculative round).
    let mut produced = 0usize;
    while produced < quantum {
        if sess.tx.capacity() < 2 {
            break;
        }
        let Some(last_tok) = sess.pending_token else {
            break;
        };
        let mut state = sess.state.take().expect("state present");
        let use_spec = sess.json_mask.is_none() && sess.spec.current_k() >= 1;

        let emitted_tokens = if use_spec {
            let mut spec = sess.spec.clone();
            let history = sess.all_tokens.clone();
            let round = spec.decode_round(engine, &mut state, last_tok, &history, |logits| {
                sess.sample_logits(logits)
            });
            sess.spec = spec;
            match round {
                Ok(out) => out.emitted_tokens,
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        } else {
            match engine.step(last_tok, &mut state) {
                Ok(logits) => match logits.squeeze(0).and_then(|t| t.to_vec1::<f32>()) {
                    Ok(v) => vec![sess.sample_logits(&v)],
                    Err(e) => {
                        let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                        return true;
                    }
                },
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        };

        sess.state = Some(state);
        for tok in emitted_tokens {
            produced += 1;
            if emit_and_advance(engine, cache, tokenizer, sess, tok) {
                return true;
            }
            if use_spec {
                // One verify_block round counts as a full quantum yield point.
                produced = quantum;
            }
        }
    }
    false
}

fn cache_turn_snapshot(engine: &dyn Engine, cache: &mut PrefixStateCache, sess: &ActiveSession) {
    if let Some(ref st) = sess.state {
        if st.position > 0 && st.position <= sess.all_tokens.len() {
            cache.insert(sess.all_tokens[..st.position].to_vec(), engine.snapshot(st));
        }
    }
}

fn emit_and_advance(
    engine: &mut dyn Engine,
    cache: &mut PrefixStateCache,
    tokenizer: &ServeTokenizer,
    sess: &mut ActiveSession,
    tok: u32,
) -> bool {
    let is_eos = sess.is_stop_token(tok, tokenizer);
    if is_eos {
        let flushed = sess.decode_utf8_delta(tokenizer, true);
        if !flushed.is_empty() {
            sess.generated_text.push_str(&flushed);
            let _ = sess.tx.try_send(GenerationEvent::Token {
                token_id: sess.pending_token.unwrap_or(tok),
                text: flushed,
            });
        }
        cache_turn_snapshot(engine, cache, sess);
        let _ = sess.tx.try_send(GenerationEvent::Finished {
            finish_reason: FinishReason::Stop,
            prompt_tokens: sess.prompt_tokens.len(),
            completion_tokens: sess.completion_tokens,
        });
        return true;
    }

    sess.all_tokens.push(tok);
    sess.pending_token = Some(tok);
    sess.completion_tokens += 1;

    let hit_max_tokens = sess.completion_tokens >= sess.sampling.max_tokens;
    let piece = sess.decode_utf8_delta(tokenizer, hit_max_tokens);
    if !piece.is_empty() {
        if let Some(ref mut jm) = sess.json_mask {
            jm.advance(&piece);
        }
        sess.generated_text.push_str(&piece);
    }

    if sess
        .tx
        .try_send(GenerationEvent::Token {
            token_id: tok,
            text: piece,
        })
        .is_err()
    {
        return true;
    }

    let json_done = sess
        .json_mask
        .as_ref()
        .is_some_and(|jm| jm.is_root_done() && jm.is_complete());
    if json_done || sess.hits_stop_sequence() {
        let flushed = sess.decode_utf8_delta(tokenizer, true);
        if !flushed.is_empty() {
            sess.generated_text.push_str(&flushed);
            let _ = sess.tx.try_send(GenerationEvent::Token {
                token_id: tok,
                text: flushed,
            });
        }
        cache_turn_snapshot(engine, cache, sess);
        let _ = sess.tx.try_send(GenerationEvent::Finished {
            finish_reason: FinishReason::Stop,
            prompt_tokens: sess.prompt_tokens.len(),
            completion_tokens: sess.completion_tokens,
        });
        return true;
    }

    if hit_max_tokens {
        cache_turn_snapshot(engine, cache, sess);
        let _ = sess.tx.try_send(GenerationEvent::Finished {
            finish_reason: FinishReason::Length,
            prompt_tokens: sess.prompt_tokens.len(),
            completion_tokens: sess.completion_tokens,
        });
        return true;
    }

    false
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
                "n_layers": 2,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "vocab_size": 256,
                "chunk_size": 4,
                "block_mode": "paired",
                "attn_layers": [1],
                "n_attn_heads": 4,
                "n_kv_heads": 2,
                "n_experts": 4,
                "top_k": 2,
                "n_shared_experts": 1
            }"#,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn scheduler_interleaves_concurrent_sessions_without_contamination() {
        let cfg = test_config();
        let engine_a = CandleGorgonEngine::new_random_for_test(cfg.clone(), 909).unwrap();
        let engine_b = CandleGorgonEngine::new_random_for_test(cfg, 909).unwrap();
        let tok = ServeTokenizer::byte_fallback(256);

        // Baseline isolated runs on separate handle.
        let iso_handle = SchedulerHandle::spawn(
            Box::new(engine_a),
            tok.clone(),
            SchedulerConfig {
                quantum_tokens: 4,
                ..Default::default()
            },
        );
        let p1 = vec![65u32, 66, 67, 68];
        let p2 = vec![97u32, 98, 99, 100, 101];
        let params = SamplingParams {
            max_tokens: 16,
            temperature: 0.0,
            ..Default::default()
        };

        let mut iso1 = Vec::new();
        let mut rx1 = iso_handle
            .submit(GenerationRequest {
                prompt_tokens: p1.clone(),
                sampling: params.clone(),
            })
            .unwrap();
        while let Some(ev) = rx1.recv().await {
            if let GenerationEvent::Token { token_id, .. } = ev {
                iso1.push(token_id);
            }
        }
        let mut iso2 = Vec::new();
        let mut rx2 = iso_handle
            .submit(GenerationRequest {
                prompt_tokens: p2.clone(),
                sampling: params.clone(),
            })
            .unwrap();
        while let Some(ev) = rx2.recv().await {
            if let GenerationEvent::Token { token_id, .. } = ev {
                iso2.push(token_id);
            }
        }

        // Concurrent interleaved run on shared handle.
        let shared_handle = SchedulerHandle::spawn(
            Box::new(engine_b),
            tok,
            SchedulerConfig {
                quantum_tokens: 4,
                ..Default::default()
            },
        );
        let mut c1 = shared_handle
            .submit(GenerationRequest {
                prompt_tokens: p1,
                sampling: params.clone(),
            })
            .unwrap();
        let mut c2 = shared_handle
            .submit(GenerationRequest {
                prompt_tokens: p2,
                sampling: params,
            })
            .unwrap();

        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        let mut arrival_order = Vec::new();
        let mut done1 = false;
        let mut done2 = false;

        while !done1 || !done2 {
            tokio::select! {
                ev = c1.recv(), if !done1 => {
                    match ev {
                        Some(GenerationEvent::Token { token_id, .. }) => {
                            out1.push(token_id);
                            arrival_order.push(1u8);
                        }
                        Some(GenerationEvent::Finished { .. }) | None => done1 = true,
                        Some(GenerationEvent::Error(e)) => panic!("session 1 error: {e}"),
                    }
                }
                ev = c2.recv(), if !done2 => {
                    match ev {
                        Some(GenerationEvent::Token { token_id, .. }) => {
                            out2.push(token_id);
                            arrival_order.push(2u8);
                        }
                        Some(GenerationEvent::Finished { .. }) | None => done2 = true,
                        Some(GenerationEvent::Error(e)) => panic!("session 2 error: {e}"),
                    }
                }
            }
        }

        // Exact zero cross-contamination: concurrent outputs match isolated outputs token-for-token.
        assert_eq!(out1, iso1);
        assert_eq!(out2, iso2);

        // Interleaving proof: session 2 receives tokens before session 1 finishes (and vice versa).
        let first_2 = arrival_order.iter().position(|&s| s == 2).unwrap();
        let last_1 = arrival_order.iter().rposition(|&s| s == 1).unwrap();
        assert!(
            first_2 < last_1,
            "expected interleaved arrivals, got order={arrival_order:?}"
        );
    }

    #[tokio::test]
    async fn prefix_cache_after_max_tokens_stop_matches_fresh_turn2() {
        let cfg = test_config();
        let engine_cached = CandleGorgonEngine::new_random_for_test(cfg.clone(), 919).unwrap();
        let engine_fresh = CandleGorgonEngine::new_random_for_test(cfg, 919).unwrap();
        let tok = ServeTokenizer::byte_fallback(256);

        let cached_handle = SchedulerHandle::spawn(
            Box::new(engine_cached),
            tok.clone(),
            SchedulerConfig {
                cache_entries: 8,
                quantum_tokens: 4,
                ..Default::default()
            },
        );
        let fresh_handle = SchedulerHandle::spawn(
            Box::new(engine_fresh),
            tok,
            SchedulerConfig {
                cache_entries: 0,
                quantum_tokens: 4,
                ..Default::default()
            },
        );

        let turn1_prompt = vec![10u32, 20, 30, 40];
        let mut turn1_gen = Vec::new();
        let mut rx1 = cached_handle
            .submit(GenerationRequest {
                prompt_tokens: turn1_prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 3,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();
        while let Some(ev) = rx1.recv().await {
            if let GenerationEvent::Token { token_id, .. } = ev {
                turn1_gen.push(token_id);
            }
        }
        assert_eq!(turn1_gen.len(), 3);

        // Turn 2 shares turn1_prompt + turn1_gen + new user suffix.
        let mut turn2_prompt = turn1_prompt;
        turn2_prompt.extend_from_slice(&turn1_gen);
        turn2_prompt.extend_from_slice(&[55, 66, 77]);

        let params2 = SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            ..Default::default()
        };
        let mut cached_out = Vec::new();
        let mut rx_c = cached_handle
            .submit(GenerationRequest {
                prompt_tokens: turn2_prompt.clone(),
                sampling: params2.clone(),
            })
            .unwrap();
        while let Some(ev) = rx_c.recv().await {
            if let GenerationEvent::Token { token_id, .. } = ev {
                cached_out.push(token_id);
            }
        }

        let mut fresh_out = Vec::new();
        let mut rx_f = fresh_handle
            .submit(GenerationRequest {
                prompt_tokens: turn2_prompt,
                sampling: params2,
            })
            .unwrap();
        while let Some(ev) = rx_f.recv().await {
            if let GenerationEvent::Token { token_id, .. } = ev {
                fresh_out.push(token_id);
            }
        }

        assert_eq!(
            cached_out, fresh_out,
            "prefix cache hit after max_tokens stop diverged from fresh prefill"
        );
    }

    #[tokio::test]
    async fn backpressured_slow_client_does_not_block_fast_client() {
        let cfg = test_config();
        let engine = CandleGorgonEngine::new_random_for_test(cfg, 929).unwrap();
        let tok = ServeTokenizer::byte_fallback(256);
        let handle = SchedulerHandle::spawn(
            Box::new(engine),
            tok,
            SchedulerConfig {
                quantum_tokens: 4,
                ..Default::default()
            },
        );

        // Submit a slow client requesting far more tokens than the 64-slot channel buffer
        // and intentionally NEVER drain `slow_rx` so its channel fills up.
        let _slow_rx = handle
            .submit(GenerationRequest {
                prompt_tokens: vec![1, 2, 3, 4],
                sampling: SamplingParams {
                    max_tokens: 200,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();

        // Give the worker time to fill the slow client's buffer.
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Submit a fast client and ensure it completes promptly without head-of-line blocking.
        let mut fast_rx = handle
            .submit(GenerationRequest {
                prompt_tokens: vec![5, 6, 7, 8],
                sampling: SamplingParams {
                    max_tokens: 8,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();

        let fast_count = tokio::time::timeout(Duration::from_secs(5), async {
            let mut n = 0usize;
            while let Some(ev) = fast_rx.recv().await {
                match ev {
                    GenerationEvent::Token { .. } => n += 1,
                    GenerationEvent::Finished { .. } => break,
                    GenerationEvent::Error(e) => panic!("fast client error: {e}"),
                }
            }
            n
        })
        .await
        .expect("fast client timed out because slow client blocked worker");
        assert_eq!(fast_count, 8);
    }

    struct ScriptedByteEngine {
        cfg: ModelConfig,
        output_tokens: Vec<u32>,
    }

    impl ScriptedByteEngine {
        fn logits_for(&self, tok: u32, shape: &[usize]) -> Result<candle_core::Tensor> {
            let v = self.cfg.vocab_size;
            let n_rows: usize = shape[..shape.len() - 1].iter().product();
            let mut buf = vec![-10.0f32; n_rows * v];
            let last_row = (n_rows - 1) * v;
            buf[last_row + (tok as usize)] = 10.0;
            Ok(candle_core::Tensor::from_vec(
                buf,
                shape,
                &candle_core::Device::Cpu,
            )?)
        }
    }

    impl Engine for ScriptedByteEngine {
        fn init_state(&self) -> Result<EngineState> {
            Ok(EngineState {
                layer_states: Vec::new(),
                engram_states: Vec::new(),
                engram_token_history: Vec::new(),
                position: 0,
                last_trunk_hidden: None,
            })
        }

        fn prefill(&mut self, tokens: &[u32]) -> Result<(candle_core::Tensor, EngineState)> {
            let mut st = self.init_state()?;
            st.position = tokens.len();
            let next = *self.output_tokens.first().unwrap_or(&0);
            Ok((
                self.logits_for(next, &[1, tokens.len(), self.cfg.vocab_size])?,
                st,
            ))
        }

        fn prefill_with_state(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
        ) -> Result<candle_core::Tensor> {
            state.position += tokens.len();
            let next = *self.output_tokens.first().unwrap_or(&0);
            self.logits_for(next, &[1, tokens.len(), self.cfg.vocab_size])
        }

        fn step(&mut self, _token: u32, state: &mut EngineState) -> Result<candle_core::Tensor> {
            state.position += 1;
            // `position` starts at prompt_len (1); first step produces output_tokens[1], etc.
            let idx = state.position - 1;
            let next = self.output_tokens.get(idx).copied().unwrap_or(0);
            self.logits_for(next, &[1, self.cfg.vocab_size])
        }

        fn verify_block(
            &mut self,
            _tokens: &[u32],
            _state: &mut EngineState,
            _moe_budget: Option<usize>,
        ) -> Result<crate::engine::VerifyBlockOutput> {
            unreachable!("speculative decoding disabled in ScriptedByteEngine test")
        }

        fn commit_verify_block(
            &self,
            _state: &mut EngineState,
            _replay: &crate::engine::ReplayBuffer,
            _accepted: usize,
        ) -> Result<()> {
            Ok(())
        }

        fn draft_mtp(
            &self,
            _state: &EngineState,
            _last_token: u32,
            _max_k: usize,
        ) -> Result<Vec<u32>> {
            Ok(Vec::new())
        }

        fn snapshot(&self, state: &EngineState) -> crate::engine::StateSnapshot {
            crate::engine::StateSnapshot {
                state: state.clone(),
            }
        }

        fn restore(&self, snapshot: &crate::engine::StateSnapshot) -> EngineState {
            snapshot.state.clone()
        }

        fn config(&self) -> &ModelConfig {
            &self.cfg
        }

        fn vocab_size(&self) -> usize {
            self.cfg.vocab_size
        }
    }

    #[tokio::test]
    async fn incremental_utf8_decode_reassembles_multibyte_sequences_without_replacement_char() {
        let mut expected_bytes: Vec<u32> = "hi🦀!".as_bytes().iter().map(|&b| b as u32).collect();
        expected_bytes.push(0); // EOS
        let engine = ScriptedByteEngine {
            cfg: test_config(),
            output_tokens: expected_bytes,
        };
        let handle = SchedulerHandle::spawn(
            Box::new(engine),
            ServeTokenizer::byte_fallback(256),
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    max_k: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        );

        let mut rx = handle
            .submit(GenerationRequest {
                prompt_tokens: vec![b'>' as u32],
                sampling: SamplingParams {
                    max_tokens: 16,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();

        let mut assembled = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text, .. } => {
                    assert!(
                        !text.contains('\u{FFFD}'),
                        "emitted bogus replacement char in piece: {text:?}"
                    );
                    assembled.push_str(&text);
                }
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(assembled, "hi🦀!");
    }
}
