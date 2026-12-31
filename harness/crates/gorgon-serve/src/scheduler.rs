//! Tier 1 single-worker token-quantum interleaving scheduler.
//!
//! Interleaves active concurrent HTTP/SSE sessions on a dedicated blocking inference
//! worker in fixed token quanta (`4..=8` tokens or 1 `verify_block` round per quantum),
//! eliminating head-of-line blocking with zero state cross-contamination.

use std::collections::VecDeque;
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread;
use std::time::Duration;

use tokio::sync::mpsc as tokio_mpsc;

use crate::engine::{Engine, EngineState};
use crate::error::{Result, ServeError};
use crate::json_mask::JsonLogitMask;
use crate::prefix_cache::PrefixStateCache;
use crate::speculative::{SpeculativeConfig, SpeculativeDecoder};
use crate::think_guard::{ReasoningEffort, ServeTelemetryEvent, ThinkLoopGuard};
use crate::tokenizer::{ServeTokenizer, ThinkMaskTable};

/// Maximum allowed generation length per request (`max_tokens` / `maxOutputTokens`).
pub const MAX_GENERATION_TOKENS: usize = 32_768;

/// Sampling parameters for a generation request.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub stop_sequences: Vec<String>,
    pub json_mode: bool,
    pub json_schema: Option<serde_json::Value>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub thinking_budget: Option<usize>,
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
            reasoning_effort: None,
            thinking_budget: None,
            seed: 42,
        }
    }
}

impl SamplingParams {
    /// Validate sampling bounds before enqueueing work on the inference worker.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(ServeError::BadRequest(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ServeError::BadRequest(format!(
                "top_p must be finite and in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if self.max_tokens == 0 || self.max_tokens > MAX_GENERATION_TOKENS {
            return Err(ServeError::BadRequest(format!(
                "max_tokens must be in 1..={MAX_GENERATION_TOKENS}, got {}",
                self.max_tokens
            )));
        }
        Ok(())
    }

    /// Resolve the active thinking token budget (`Some(0)` disables `<think>`,
    /// `Some(n)` enforces deterministic `</think>` wrap-up after `n` thought tokens,
    /// `None` leaves thinking unbounded while still running the loop circuit breaker).
    pub fn effective_thinking_budget(&self) -> Option<usize> {
        if self.thinking_budget.is_some() {
            return self.thinking_budget;
        }
        self.reasoning_effort
            .and_then(ReasoningEffort::default_thinking_budget)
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
    Telemetry(ServeTelemetryEvent),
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
            model_id: "gorgon-0.1.0".to_string(),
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

    #[doc(hidden)]
    pub fn closed_for_test(tokenizer: ServeTokenizer, model_id: impl Into<String>) -> Self {
        let (tx, rx) = std_mpsc::channel::<SubmittedJob>();
        drop(rx);
        Self {
            tx,
            tokenizer: Arc::new(tokenizer),
            model_id: Arc::new(model_id.into()),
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
        req.sampling.validate()?;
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
    thinking_budget: Option<usize>,
    think_disabled: bool,
    in_think: bool,
    think_tokens: usize,
    think_tag_cursor: usize,
    think_open_token_id: Option<u32>,
    think_mask_table: Option<Arc<ThinkMaskTable>>,
    think_guard: ThinkLoopGuard,
    forced_tokens: VecDeque<u32>,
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
        let thinking_budget = job.req.sampling.effective_thinking_budget();
        let think_disabled = thinking_budget == Some(0);
        let think_open_token_id = tokenizer.think_open_token_id();
        let think_mask_table = if think_disabled || thinking_budget.is_some() {
            Some(tokenizer.think_mask_table())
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
            thinking_budget,
            think_disabled,
            in_think: false,
            think_tokens: 0,
            think_tag_cursor: 0,
            think_open_token_id,
            think_mask_table,
            think_guard: ThinkLoopGuard::new(),
            forced_tokens: VecDeque::new(),
            rng_state: seed,
            tx: job.tx,
        }
    }

    fn enqueue_think_wrapup(&mut self, tokenizer: &ServeTokenizer) {
        if let Some(close_id) = tokenizer.think_close_token_id() {
            self.forced_tokens.push_back(close_id);
            if let Ok(nl) = tokenizer.encode("\n") {
                for id in nl {
                    self.forced_tokens.push_back(id);
                }
            }
        } else if let Ok(ids) = tokenizer.encode("\n</think>\n") {
            for id in ids {
                self.forced_tokens.push_back(id);
            }
        }
    }

    fn apply_think_mask(&self, masked: &mut [f32]) {
        if !self.think_disabled {
            return;
        }
        if let Some(tid) = self.think_open_token_id {
            if (tid as usize) < masked.len() {
                masked[tid as usize] = f32::NEG_INFINITY;
            }
        }
        if let Some(ref table) = self.think_mask_table {
            for &idx in &table.contains_think {
                if idx < masked.len() {
                    masked[idx] = f32::NEG_INFINITY;
                }
            }
            // Find any non-empty proper prefix of `"<think>"` at the tail of `generated_text`
            // so multi-token BPE splits like `"<th"` + `"ink>"` or `"<"` + `"think>"` are masked.
            if let Some(prefix_len) = (1.."<think>".len())
                .rev()
                .find(|&n| self.generated_text.ends_with(&"<think>"[..n]))
            {
                for &idx in &table.suffix_starters[prefix_len - 1] {
                    if idx < masked.len() {
                        masked[idx] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    /// Decode the accumulated tail `all_tokens[utf8_anchor..end]` and emit only the
    /// newly completed UTF-8 delta (holding back trailing `\u{FFFD}` until the
    /// multi-byte sequence completes, or flushing everything when `flush` is true).
    fn decode_utf8_delta_up_to(
        &mut self,
        tokenizer: &ServeTokenizer,
        end: usize,
        flush: bool,
    ) -> String {
        if self.utf8_anchor >= end {
            return String::new();
        }
        let decoded = tokenizer
            .decode(&self.all_tokens[self.utf8_anchor..end], true)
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
            self.utf8_anchor = end;
            self.anchor_emitted = 0;
        } else {
            self.anchor_emitted = stable.len();
        }
        delta
    }

    fn decode_utf8_delta(&mut self, tokenizer: &ServeTokenizer, flush: bool) -> String {
        let end = self.all_tokens.len();
        self.decode_utf8_delta_up_to(tokenizer, end, flush)
    }

    fn sample_logits(&mut self, logits: &[f32]) -> u32 {
        let mut masked: Vec<f32> = logits.to_vec();
        if let Some(ref mask) = self.json_mask {
            mask.apply_to_logits(&mut masked);
        }
        self.apply_think_mask(&mut masked);

        if self.sampling.temperature <= 1e-5 {
            return crate::engine::greedy_argmax_f32(&masked);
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
        let mut last_nonzero = None;
        for &(idx, p) in &probs {
            if p <= 0.0 {
                continue;
            }
            last_nonzero = Some(idx as u32);
            acc += p;
            if u <= acc {
                return idx as u32;
            }
        }
        last_nonzero.unwrap_or(0)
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
                (quantum.max(sess.spec.current_k() + 1) + 5).min(sess.tx.max_capacity().max(1));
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

        if sess.sampling.max_tokens == 0 {
            let _ = sess.tx.try_send(GenerationEvent::Finished {
                finish_reason: FinishReason::Length,
                prompt_tokens: sess.prompt_tokens.len(),
                completion_tokens: 0,
            });
            return true;
        }

        let next_tok = sess.sample_logits(logits.last_row());
        return emit_and_advance(engine, cache, tokenizer, sess, next_tok, 0);
    }

    // Phase B: Incremental decode for up to `quantum` tokens (or 1 speculative round).
    let mut produced = 0usize;
    while produced < quantum {
        if sess.tx.capacity() < 5 {
            break;
        }
        let Some(last_tok) = sess.pending_token else {
            break;
        };
        let mut state = sess.state.take().expect("state present");
        let use_spec = sess.forced_tokens.is_empty()
            && sess.json_mask.is_none()
            && !sess.in_think
            && !sess.think_disabled
            && sess.thinking_budget.is_none()
            && sess.spec.current_k() >= 1;

        let emitted_tokens = if let Some(forced_tok) = sess.forced_tokens.pop_front() {
            match engine.step(last_tok, &mut state) {
                Ok(_) => vec![forced_tok],
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        } else if use_spec {
            let mut spec = sess.spec.clone();
            let history = sess.all_tokens.clone();
            let round = if sess.sampling.temperature <= 1e-5 {
                spec.decode_round_greedy(engine, &mut state, last_tok, &history)
            } else {
                spec.decode_round(engine, &mut state, last_tok, &history, |logits| {
                    sess.sample_logits(logits)
                })
            };
            sess.spec = spec;
            match round {
                Ok(out) => out.emitted_tokens,
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        } else if sess.json_mask.is_none()
            && !sess.think_disabled
            && sess.thinking_budget.is_none()
            && sess.sampling.temperature <= 1e-5
        {
            match engine.step_greedy(last_tok, &mut state) {
                Ok(tok) => vec![tok],
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        } else {
            match engine.step(last_tok, &mut state) {
                Ok(logits) => vec![sess.sample_logits(logits.as_slice())],
                Err(e) => {
                    let _ = sess.tx.try_send(GenerationEvent::Error(e.to_string()));
                    return true;
                }
            }
        };

        sess.state = Some(state);
        let round_len = emitted_tokens.len();
        for (idx, tok) in emitted_tokens.into_iter().enumerate() {
            produced += 1;
            let discarded_tail = if use_spec {
                round_len.saturating_sub(idx + 1)
            } else {
                0
            };
            if emit_and_advance(engine, cache, tokenizer, sess, tok, discarded_tail) {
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
        let pos = st.position();
        if pos > 0 && pos <= sess.all_tokens.len() {
            cache.insert(sess.all_tokens[..pos].to_vec(), engine.snapshot(st));
        }
    }
}

fn emit_speculative_summary(sess: &ActiveSession) {
    let stats = sess.spec.stats();
    if stats.rounds > 0 {
        tracing::debug!(
            event = "speculative_summary",
            rounds = stats.rounds,
            total_emitted = stats.total_emitted,
            tau = stats.tau(),
            suffix_drafted = stats.suffix_drafted,
            suffix_accepted = stats.suffix_accepted,
            suffix_acceptance_rate = stats.suffix_acceptance_rate(),
            mtp_drafted = stats.mtp_drafted,
            mtp_accepted = stats.mtp_accepted,
            mtp_acceptance_rate = stats.mtp_acceptance_rate(),
            overall_acceptance_rate = stats.overall_acceptance_rate(),
            "gorgon-serve session speculative decoding summary"
        );
        let _ = sess.tx.try_send(GenerationEvent::Telemetry(
            ServeTelemetryEvent::SpeculativeSummary(stats.clone()),
        ));
    }
}

fn emit_and_advance(
    engine: &mut dyn Engine,
    cache: &mut PrefixStateCache,
    tokenizer: &ServeTokenizer,
    sess: &mut ActiveSession,
    tok: u32,
    discarded_tail: usize,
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
        if discarded_tail > 0 {
            sess.spec.record_discarded_tokens(discarded_tail);
        }
        cache_turn_snapshot(engine, cache, sess);
        emit_speculative_summary(sess);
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
    let piece = if let Some(tag) = tokenizer.structural_tag_for_token(tok) {
        let mut out = sess.decode_utf8_delta_up_to(tokenizer, sess.all_tokens.len() - 1, true);
        sess.utf8_anchor = sess.all_tokens.len();
        sess.anchor_emitted = 0;
        out.push_str(tag);
        out
    } else {
        sess.decode_utf8_delta(tokenizer, hit_max_tokens)
    };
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

    // Track `<think>...</think>` state, thinking budget, and streaming loop circuit breaker.
    let was_in_think = sess.in_think;
    if sess.think_open_token_id == Some(tok) && !sess.in_think {
        sess.in_think = true;
        sess.think_tag_cursor = sess.generated_text.len();
    } else if tokenizer.think_close_token_id() == Some(tok) && sess.in_think {
        sess.in_think = false;
        sess.think_tag_cursor = sess.generated_text.len();
    } else {
        loop {
            let tail = &sess.generated_text[sess.think_tag_cursor..];
            if !sess.in_think {
                if let Some(pos) = tail.find("<think>") {
                    sess.in_think = true;
                    sess.think_tag_cursor += pos + "<think>".len();
                } else {
                    let keep = tail.len().min("<think>".len() - 1);
                    let mut advance = tail.len() - keep;
                    while advance > 0 && !tail.is_char_boundary(advance) {
                        advance -= 1;
                    }
                    sess.think_tag_cursor += advance;
                    break;
                }
            } else if let Some(pos) = tail.find("</think>") {
                sess.in_think = false;
                sess.think_tag_cursor += pos + "</think>".len();
            } else {
                let keep = tail.len().min("</think>".len() - 1);
                let mut advance = tail.len() - keep;
                while advance > 0 && !tail.is_char_boundary(advance) {
                    advance -= 1;
                }
                if advance > 0 {
                    let thought_chunk = tail[..advance].to_string();
                    sess.think_tag_cursor += advance;
                    if sess.forced_tokens.is_empty() && !hit_max_tokens {
                        if let Some(reason) = sess.think_guard.push(&thought_chunk) {
                            tracing::warn!(
                                event = "thinking_loop_detected",
                                reason = reason.as_str(),
                                think_tokens = sess.think_tokens,
                                "gorgon-serve thinking-loop circuit breaker triggered"
                            );
                            let _ = sess.tx.try_send(GenerationEvent::Telemetry(
                                ServeTelemetryEvent::ThinkingLoopBreak {
                                    reason,
                                    think_tokens: sess.think_tokens,
                                },
                            ));
                            if sess.think_mask_table.is_none() {
                                sess.think_mask_table = Some(tokenizer.think_mask_table());
                            }
                            sess.think_disabled = true;
                            sess.in_think = false;
                            sess.enqueue_think_wrapup(tokenizer);
                        }
                    }
                }
                break;
            }
        }
    }

    if was_in_think && sess.in_think && sess.forced_tokens.is_empty() && !hit_max_tokens {
        sess.think_tokens += 1;
        if let Some(budget) = sess.thinking_budget {
            if budget > 0 && sess.think_tokens >= budget {
                tracing::info!(
                    event = "thinking_budget_wrapup",
                    budget,
                    think_tokens = sess.think_tokens,
                    "gorgon-serve thinking budget exhausted; injecting </think>"
                );
                let _ = sess.tx.try_send(GenerationEvent::Telemetry(
                    ServeTelemetryEvent::ThinkingBudgetWrapUp {
                        budget,
                        think_tokens: sess.think_tokens,
                    },
                ));
                if sess.think_mask_table.is_none() {
                    sess.think_mask_table = Some(tokenizer.think_mask_table());
                }
                sess.think_disabled = true;
                sess.in_think = false;
                sess.enqueue_think_wrapup(tokenizer);
            }
        }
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
        if discarded_tail > 0 {
            sess.spec.record_discarded_tokens(discarded_tail);
        }
        cache_turn_snapshot(engine, cache, sess);
        emit_speculative_summary(sess);
        let _ = sess.tx.try_send(GenerationEvent::Finished {
            finish_reason: FinishReason::Stop,
            prompt_tokens: sess.prompt_tokens.len(),
            completion_tokens: sess.completion_tokens,
        });
        return true;
    }

    if hit_max_tokens {
        if discarded_tail > 0 {
            sess.spec.record_discarded_tokens(discarded_tail);
        }
        cache_turn_snapshot(engine, cache, sess);
        emit_speculative_summary(sess);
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
    use crate::engine::BurnGorgonEngine;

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
        let engine_a = BurnGorgonEngine::new_random_for_test(cfg.clone(), 909).unwrap();
        let engine_b = BurnGorgonEngine::new_random_for_test(cfg, 909).unwrap();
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
                        Some(GenerationEvent::Telemetry(_)) => {}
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
                        Some(GenerationEvent::Telemetry(_)) => {}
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
        let engine_cached = BurnGorgonEngine::new_random_for_test(cfg.clone(), 919).unwrap();
        let engine_fresh = BurnGorgonEngine::new_random_for_test(cfg, 919).unwrap();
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
        let engine = BurnGorgonEngine::new_random_for_test(cfg, 929).unwrap();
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
                    GenerationEvent::Telemetry(_) => {}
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
        fn logits_for(&self, tok: u32, seq_len: usize) -> crate::engine::EngineLogits {
            let v = self.cfg.vocab_size;
            let mut buf = vec![-10.0f32; seq_len * v];
            let last_row = (seq_len - 1) * v;
            buf[last_row + (tok as usize)] = 10.0;
            crate::engine::EngineLogits::new(buf, seq_len, v)
        }
    }

    impl Engine for ScriptedByteEngine {
        fn init_state(&self) -> Result<EngineState> {
            Ok(EngineState::empty())
        }

        fn prefill(
            &mut self,
            tokens: &[u32],
        ) -> Result<(crate::engine::EngineLogits, EngineState)> {
            let mut st = self.init_state()?;
            st.as_burn_mut()?.position = tokens.len();
            let next = *self.output_tokens.first().unwrap_or(&0);
            Ok((self.logits_for(next, tokens.len()), st))
        }

        fn prefill_with_state(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
        ) -> Result<crate::engine::EngineLogits> {
            state.as_burn_mut()?.position += tokens.len();
            let next = *self.output_tokens.first().unwrap_or(&0);
            Ok(self.logits_for(next, tokens.len()))
        }

        fn step(
            &mut self,
            _token: u32,
            state: &mut EngineState,
        ) -> Result<crate::engine::EngineLogits> {
            let st = state.as_burn_mut()?;
            st.position += 1;
            // `position` starts at prompt_len (1); first step produces output_tokens[1], etc.
            let idx = st.position - 1;
            let next = self.output_tokens.get(idx).copied().unwrap_or(0);
            Ok(self.logits_for(next, 1))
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
                GenerationEvent::Telemetry(_) => {}
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(assembled, "hi🦀!");
    }

    /// Scripted engine that switches to `after_close_tokens` as soon as `>` (closing `</think>`)
    /// is fed into `step`, simulating a model answering after a forced `</think>` transition.
    struct ThinkWrapUpEngine {
        cfg: ModelConfig,
        think_tokens: Vec<u32>,
        answer_tokens: Vec<u32>,
    }

    impl Engine for ThinkWrapUpEngine {
        fn init_state(&self) -> Result<EngineState> {
            Ok(EngineState::empty())
        }

        fn prefill(
            &mut self,
            _tokens: &[u32],
        ) -> Result<(crate::engine::EngineLogits, EngineState)> {
            let mut st = self.init_state()?;
            // engram_token_history[0] = mode (0 = think stream, 1 = answer stream), position = idx
            {
                let cst = st.as_burn_mut()?;
                cst.engram_token_history = vec![0];
                cst.position = 1;
            }
            let first = self.think_tokens.first().copied().unwrap_or(0);
            let mut v = vec![-10.0f32; self.cfg.vocab_size];
            v[first as usize] = 10.0;
            Ok((crate::engine::EngineLogits::from_step_vec(v), st))
        }

        fn prefill_with_state(
            &mut self,
            tokens: &[u32],
            state: &mut EngineState,
        ) -> Result<crate::engine::EngineLogits> {
            let (l, new_st) = self.prefill(tokens)?;
            *state = new_st;
            Ok(l)
        }

        fn step(
            &mut self,
            token: u32,
            state: &mut EngineState,
        ) -> Result<crate::engine::EngineLogits> {
            let st = state.as_burn_mut()?;
            let mode = st.engram_token_history.first().copied().unwrap_or(0);
            if mode == 0 && token == b'>' as u32 && st.position > "<think>".len() {
                // Saw closing `>` of `</think>`, wait for trailing `\n` to start answer stream.
                st.engram_token_history[0] = 2;
            } else if mode == 2 && token == b'\n' as u32 {
                st.engram_token_history[0] = 1;
                st.position = 0;
            }
            let tok = if st.engram_token_history.first().copied().unwrap_or(0) == 1 {
                let t = self.answer_tokens.get(st.position).copied().unwrap_or(0);
                st.position += 1;
                t
            } else {
                let t = self.think_tokens.get(st.position).copied().unwrap_or(0);
                st.position += 1;
                t
            };
            let mut v = vec![-10.0f32; self.cfg.vocab_size];
            v[tok as usize] = 10.0;
            Ok(crate::engine::EngineLogits::from_step_vec(v))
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
    async fn thinking_budget_exhaustion_injects_close_think_and_continues_to_answer() {
        let mut think_tokens: Vec<u32> = "<think>long reasoning chain that never closes"
            .bytes()
            .map(u32::from)
            .collect();
        think_tokens.push(0);
        let mut answer_tokens: Vec<u32> = "Final answer.".bytes().map(u32::from).collect();
        answer_tokens.push(0);

        let engine = ThinkWrapUpEngine {
            cfg: test_config(),
            think_tokens,
            answer_tokens,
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
                prompt_tokens: vec![b'?' as u32],
                sampling: SamplingParams {
                    max_tokens: 128,
                    thinking_budget: Some(10),
                    ..Default::default()
                },
            })
            .unwrap();

        let mut text = String::new();
        let mut telemetry = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text: piece, .. } => text.push_str(&piece),
                GenerationEvent::Telemetry(t) => telemetry.push(t),
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(
            text.contains("</think>"),
            "expected injected </think>: {text:?}"
        );
        assert!(
            text.contains("Final answer."),
            "expected answer after </think>: {text:?}"
        );
        assert!(
            telemetry.iter().any(|t| matches!(
                t,
                ServeTelemetryEvent::ThinkingBudgetWrapUp { budget: 10, .. }
            )),
            "expected ThinkingBudgetWrapUp telemetry, got {telemetry:?}"
        );
    }

    #[tokio::test]
    async fn thinking_loop_circuit_breaker_closes_think_and_emits_telemetry() {
        let loop_text = "<think>Step 1: check src/main.rs\nStep 1: check src/main.rs\nStep 1: check src/main.rs\nStep 1: check src/main.rs\n";
        let mut think_tokens: Vec<u32> = loop_text.bytes().map(u32::from).collect();
        think_tokens.push(0);
        let mut answer_tokens: Vec<u32> = "Recovered answer.".bytes().map(u32::from).collect();
        answer_tokens.push(0);

        let engine = ThinkWrapUpEngine {
            cfg: test_config(),
            think_tokens,
            answer_tokens,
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
                prompt_tokens: vec![b'?' as u32],
                sampling: SamplingParams {
                    max_tokens: 256,
                    reasoning_effort: Some(ReasoningEffort::High),
                    ..Default::default()
                },
            })
            .unwrap();

        let mut text = String::new();
        let mut telemetry = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text: piece, .. } => text.push_str(&piece),
                GenerationEvent::Telemetry(t) => telemetry.push(t),
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(
            text.contains("</think>"),
            "expected injected </think>: {text:?}"
        );
        assert!(
            text.contains("Recovered answer."),
            "expected final answer after loop break: {text:?}"
        );
        assert!(
            telemetry.iter().any(|t| matches!(
                t,
                ServeTelemetryEvent::ThinkingLoopBreak {
                    reason: crate::think_guard::ThinkLoopReason::RepeatedLine,
                    ..
                }
            )),
            "expected ThinkingLoopBreak telemetry, got {telemetry:?}"
        );
    }

    #[tokio::test]
    async fn thinking_budget_zero_masks_think_open_token_on_hf_tokenizer() {
        use gorgon_tok::format::DEFAULT_SPECIAL_TOKENS;
        use gorgon_tok::trainer::train;

        let corpus: Vec<String> = (0..20)
            .map(|_| "answer ok done hello world".to_string())
            .collect();
        let specials: Vec<String> = DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let fmt = train(&corpus, 512, &specials, 1);
        let tmp = tempfile::NamedTempFile::new().unwrap();
        fmt.save(tmp.path()).unwrap();
        let tok = ServeTokenizer::from_file(tmp.path()).unwrap();
        let think_id = tok.think_open_token_id().expect("special <think> token");
        let ok_ids = tok.encode("ok").unwrap();
        let fallback_id = ok_ids[0];
        let eos_id = tok.eos_token_id();

        struct PreferThinkThenFallbackEngine {
            cfg: ModelConfig,
            think_id: u32,
            fallback_id: u32,
            eos_id: u32,
        }

        impl Engine for PreferThinkThenFallbackEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(
                &mut self,
                _tokens: &[u32],
            ) -> Result<(crate::engine::EngineLogits, EngineState)> {
                let mut st = self.init_state()?;
                st.as_burn_mut()?.position = 1;
                let mut v = vec![-10.0f32; self.cfg.vocab_size];
                v[self.think_id as usize] = 10.0;
                v[self.fallback_id as usize] = 5.0;
                Ok((crate::engine::EngineLogits::from_step_vec(v), st))
            }
            fn prefill_with_state(
                &mut self,
                tokens: &[u32],
                state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                let (l, new_st) = self.prefill(tokens)?;
                *state = new_st;
                Ok(l)
            }
            fn step(
                &mut self,
                _token: u32,
                _state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                let mut v = vec![-10.0f32; self.cfg.vocab_size];
                v[self.eos_id as usize] = 10.0;
                Ok(crate::engine::EngineLogits::from_step_vec(v))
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

        let mut cfg = test_config();
        cfg.vocab_size = tok.vocab_size();
        let engine = PreferThinkThenFallbackEngine {
            cfg,
            think_id,
            fallback_id,
            eos_id,
        };
        let handle = SchedulerHandle::spawn(
            Box::new(engine),
            tok,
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
                prompt_tokens: vec![fallback_id],
                sampling: SamplingParams {
                    max_tokens: 8,
                    reasoning_effort: Some(ReasoningEffort::None),
                    ..Default::default()
                },
            })
            .unwrap();

        let mut emitted_ids = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { token_id, .. } => emitted_ids.push(token_id),
                GenerationEvent::Telemetry(_) => {}
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(emitted_ids, vec![fallback_id]);
        assert!(!emitted_ids.contains(&think_id));
    }

    #[tokio::test]
    async fn natural_close_before_budget_and_near_max_tokens_and_hf_special_tags() {
        use crate::stream_fsm::{StreamFsmEvent, StreamTagFsm};
        use gorgon_tok::format::DEFAULT_SPECIAL_TOKENS;
        use gorgon_tok::trainer::train;

        // 1. Model emits `</think>` on its own before budget expiry -> no duplicate `</think>` and no wrap-up telemetry.
        let mut natural_tokens: Vec<u32> = "<think>short</think>Natural answer."
            .bytes()
            .map(u32::from)
            .collect();
        natural_tokens.push(0);
        let engine = ThinkWrapUpEngine {
            cfg: test_config(),
            think_tokens: natural_tokens,
            answer_tokens: vec![0],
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
                prompt_tokens: vec![b'?' as u32],
                sampling: SamplingParams {
                    max_tokens: 64,
                    thinking_budget: Some(20),
                    ..Default::default()
                },
            })
            .unwrap();
        let mut text = String::new();
        let mut telemetry = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text: p, .. } => text.push_str(&p),
                GenerationEvent::Telemetry(t) => telemetry.push(t),
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(text.matches("</think>").count(), 1, "text={text:?}");
        assert!(
            telemetry.is_empty(),
            "expected no wrap-up telemetry: {telemetry:?}"
        );

        // 2. Forced `</think>` injected right near `max_tokens` never exceeds `max_tokens`.
        let mut long_think: Vec<u32> = "<think>1234567890abcdef".bytes().map(u32::from).collect();
        long_think.push(0);
        let engine2 = ThinkWrapUpEngine {
            cfg: test_config(),
            think_tokens: long_think,
            answer_tokens: b"Answer".iter().map(|&b| u32::from(b)).collect(),
        };
        let handle2 = SchedulerHandle::spawn(
            Box::new(engine2),
            ServeTokenizer::byte_fallback(256),
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    max_k: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx2 = handle2
            .submit(GenerationRequest {
                prompt_tokens: vec![b'?' as u32],
                sampling: SamplingParams {
                    max_tokens: 15, // `<think>` (7) + 5 thought tokens (12) -> 3 tokens left for forced wrap-up
                    thinking_budget: Some(5),
                    ..Default::default()
                },
            })
            .unwrap();
        let mut finish_reason = None;
        let mut completion_tokens = 0usize;
        while let Some(ev) = rx2.recv().await {
            match ev {
                GenerationEvent::Finished {
                    finish_reason: fr,
                    completion_tokens: ct,
                    ..
                } => {
                    finish_reason = Some(fr);
                    completion_tokens = ct;
                    break;
                }
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
                _ => {}
            }
        }
        assert_eq!(finish_reason, Some(FinishReason::Length));
        assert_eq!(completion_tokens, 15);

        // 3. Real HF tokenizer with special `<think>` / `</think>` tokens emits literal tags to `StreamTagFsm`.
        let corpus: Vec<String> = (0..20)
            .map(|_| "thought step one two three final answer ok".to_string())
            .collect();
        let specials: Vec<String> = DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let fmt = train(&corpus, 512, &specials, 1);
        let tmp = tempfile::NamedTempFile::new().unwrap();
        fmt.save(tmp.path()).unwrap();
        let tok = ServeTokenizer::from_file(tmp.path()).unwrap();
        let think_open = tok.think_open_token_id().unwrap();
        let think_close = tok.think_close_token_id().unwrap();
        let eos_id = tok.eos_token_id();
        let thought_word = tok.encode("thought").unwrap()[0];
        let answer_word = tok.encode("answer").unwrap()[0];
        let expected_thought = tok.decode(&[thought_word], true).unwrap();
        let expected_answer = tok.decode(&[answer_word], true).unwrap();

        struct HfThinkBudgetEngine {
            cfg: ModelConfig,
            think_open: u32,
            think_close: u32,
            thought_word: u32,
            answer_word: u32,
            eos_id: u32,
        }

        impl Engine for HfThinkBudgetEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(
                &mut self,
                _tokens: &[u32],
            ) -> Result<(crate::engine::EngineLogits, EngineState)> {
                let mut st = self.init_state()?;
                {
                    let cst = st.as_burn_mut()?;
                    cst.engram_token_history = vec![0]; // 0 = think, 1 = saw close, 2 = answer emitted
                    cst.position = 1;
                }
                let mut v = vec![-10.0f32; self.cfg.vocab_size];
                v[self.think_open as usize] = 10.0;
                Ok((crate::engine::EngineLogits::from_step_vec(v), st))
            }
            fn prefill_with_state(
                &mut self,
                tokens: &[u32],
                state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                let (l, s) = self.prefill(tokens)?;
                *state = s;
                Ok(l)
            }
            fn step(
                &mut self,
                token: u32,
                state: &mut EngineState,
            ) -> Result<crate::engine::EngineLogits> {
                let st = state.as_burn_mut()?;
                if token == self.think_close {
                    st.engram_token_history[0] = 1;
                } else if st.engram_token_history[0] == 1 {
                    st.engram_token_history[0] = 2;
                } else if st.engram_token_history[0] == 2 {
                    st.engram_token_history[0] = 3;
                }
                let next = match st.engram_token_history[0] {
                    0 => self.thought_word,
                    1 | 2 => self.answer_word,
                    _ => self.eos_id,
                };
                let mut v = vec![-10.0f32; self.cfg.vocab_size];
                v[next as usize] = 10.0;
                Ok(crate::engine::EngineLogits::from_step_vec(v))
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

        let mut hf_cfg = test_config();
        hf_cfg.vocab_size = tok.vocab_size();
        let hf_handle = SchedulerHandle::spawn(
            Box::new(HfThinkBudgetEngine {
                cfg: hf_cfg,
                think_open,
                think_close,
                thought_word,
                answer_word,
                eos_id,
            }),
            tok,
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    max_k: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx3 = hf_handle
            .submit(GenerationRequest {
                prompt_tokens: vec![answer_word],
                sampling: SamplingParams {
                    max_tokens: 16,
                    thinking_budget: Some(3),
                    ..Default::default()
                },
            })
            .unwrap();
        let mut fsm = StreamTagFsm::new();
        let mut thoughts = String::new();
        let mut answer = String::new();
        while let Some(ev) = rx3.recv().await {
            match ev {
                GenerationEvent::Token { text: p, .. } => {
                    for fev in fsm.push(&p) {
                        match fev {
                            StreamFsmEvent::ThoughtDelta(d) => thoughts.push_str(&d),
                            StreamFsmEvent::TextDelta(d) => answer.push_str(&d),
                            StreamFsmEvent::ToolCall(_) => {}
                        }
                    }
                }
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
                _ => {}
            }
        }
        for fev in fsm.finish() {
            match fev {
                StreamFsmEvent::ThoughtDelta(d) => thoughts.push_str(&d),
                StreamFsmEvent::TextDelta(d) => answer.push_str(&d),
                StreamFsmEvent::ToolCall(_) => {}
            }
        }
        assert!(
            thoughts.contains(&expected_thought),
            "expected HF special <think> to route thought deltas, got thoughts={thoughts:?} answer={answer:?}"
        );
        assert!(
            answer.contains(&expected_answer),
            "expected HF forced </think> to route answer deltas, got thoughts={thoughts:?} answer={answer:?}"
        );
    }

    #[tokio::test]
    async fn scheduler_routes_greedy_spec_vs_sampled_and_constrained_paths() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        use crate::engine::{
            EngineLogits, ReplayBuffer, VerifyBlockGreedyOutput, VerifyBlockOutput,
        };

        #[derive(Default)]
        struct RouteCounts {
            verify_block: AtomicUsize,
            verify_block_greedy: AtomicUsize,
            step: AtomicUsize,
            step_greedy: AtomicUsize,
        }

        struct RoutingSpyEngine {
            cfg: ModelConfig,
            counts: Arc<RouteCounts>,
        }

        impl RoutingSpyEngine {
            fn logits_for(&self, tok: u32, rows: usize) -> EngineLogits {
                let mut data = vec![-5.0_f32; rows * self.cfg.vocab_size];
                for r in 0..rows {
                    data[r * self.cfg.vocab_size + (tok as usize)] = 5.0;
                }
                EngineLogits::new(data, rows, self.cfg.vocab_size)
            }
        }

        impl Engine for RoutingSpyEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
                let mut st = self.init_state()?;
                st.as_burn_mut()?.position = tokens.len();
                Ok((self.logits_for(b'a' as u32, tokens.len()), st))
            }
            fn prefill_with_state(
                &mut self,
                tokens: &[u32],
                state: &mut EngineState,
            ) -> Result<EngineLogits> {
                state.as_burn_mut()?.position += tokens.len();
                Ok(self.logits_for(b'a' as u32, tokens.len()))
            }
            fn step(&mut self, _token: u32, state: &mut EngineState) -> Result<EngineLogits> {
                self.counts.step.fetch_add(1, Ordering::SeqCst);
                state.as_burn_mut()?.position += 1;
                Ok(self.logits_for(b'b' as u32, 1))
            }
            fn step_greedy(&mut self, _token: u32, state: &mut EngineState) -> Result<u32> {
                self.counts.step_greedy.fetch_add(1, Ordering::SeqCst);
                state.as_burn_mut()?.position += 1;
                Ok(b'b' as u32)
            }
            fn verify_block(
                &mut self,
                tokens: &[u32],
                state: &mut EngineState,
                _moe_budget: Option<usize>,
            ) -> Result<VerifyBlockOutput> {
                self.counts.verify_block.fetch_add(1, Ordering::SeqCst);
                state.as_burn_mut()?.position += tokens.len();
                Ok(VerifyBlockOutput {
                    logits: self.logits_for(b'b' as u32, tokens.len()),
                    replay: ReplayBuffer::empty(0, tokens.to_vec()),
                    max_active_experts: 0,
                })
            }
            fn verify_block_greedy(
                &mut self,
                tokens: &[u32],
                state: &mut EngineState,
                _moe_budget: Option<usize>,
            ) -> Result<VerifyBlockGreedyOutput> {
                self.counts
                    .verify_block_greedy
                    .fetch_add(1, Ordering::SeqCst);
                state.as_burn_mut()?.position += tokens.len();
                Ok(VerifyBlockGreedyOutput {
                    argmax_tokens: vec![b'b' as u32; tokens.len()],
                    replay: ReplayBuffer::empty(0, tokens.to_vec()),
                    max_active_experts: 0,
                })
            }
            fn commit_verify_block(
                &self,
                _state: &mut EngineState,
                _replay: &ReplayBuffer,
                _accepted: usize,
            ) -> Result<()> {
                Ok(())
            }
            fn draft_mtp(
                &self,
                _state: &EngineState,
                _last_token: u32,
                max_k: usize,
            ) -> Result<Vec<u32>> {
                Ok(vec![b'b' as u32; max_k.min(2)])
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

        async fn run_case(max_k: usize, sampling: SamplingParams) -> (usize, usize, usize, usize) {
            let counts = Arc::new(RouteCounts::default());
            let engine = RoutingSpyEngine {
                cfg: test_config(),
                counts: Arc::clone(&counts),
            };
            let handle = SchedulerHandle::spawn(
                Box::new(engine),
                ServeTokenizer::byte_fallback(256),
                SchedulerConfig {
                    speculative: SpeculativeConfig {
                        max_k,
                        min_k: 1,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            let mut rx = handle
                .submit(GenerationRequest {
                    prompt_tokens: vec![b'>' as u32],
                    sampling,
                })
                .unwrap();
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenerationEvent::Finished { .. } => break,
                    GenerationEvent::Error(e) => panic!("unexpected error: {e}"),
                    _ => {}
                }
            }
            (
                counts.verify_block_greedy.load(Ordering::SeqCst),
                counts.verify_block.load(Ordering::SeqCst),
                counts.step_greedy.load(Ordering::SeqCst),
                counts.step.load(Ordering::SeqCst),
            )
        }

        // 1. Greedy + use_spec -> verify_block_greedy only
        let (vbg, vb, sg, st) = run_case(
            2,
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .await;
        assert!(
            vbg > 0 && vb == 0 && sg == 0 && st == 0,
            "greedy spec: ({vbg},{vb},{sg},{st})"
        );

        // 2. Non-greedy (temperature > 1e-5) + use_spec -> verify_block only
        let (vbg, vb, sg, st) = run_case(
            2,
            SamplingParams {
                max_tokens: 4,
                temperature: 0.8,
                ..Default::default()
            },
        )
        .await;
        assert!(
            vb > 0 && vbg == 0 && sg == 0 && st == 0,
            "sampled spec: ({vbg},{vb},{sg},{st})"
        );

        // 3. JSON constraint + greedy -> step only (disables spec and step_greedy)
        let (vbg, vb, sg, st) = run_case(
            2,
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                json_mode: true,
                ..Default::default()
            },
        )
        .await;
        assert!(
            st > 0 && vbg == 0 && vb == 0 && sg == 0,
            "json_mode: ({vbg},{vb},{sg},{st})"
        );

        // 4. thinking_budget + greedy -> step only
        let (vbg, vb, sg, st) = run_case(
            2,
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                thinking_budget: Some(2),
                ..Default::default()
            },
        )
        .await;
        assert!(
            st > 0 && vbg == 0 && vb == 0 && sg == 0,
            "thinking_budget: ({vbg},{vb},{sg},{st})"
        );

        // 5. use_spec == false (max_k == 0) + greedy -> step_greedy only
        let (vbg, vb, sg, st) = run_case(
            0,
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .await;
        assert!(
            sg > 0 && vbg == 0 && vb == 0 && st == 0,
            "no spec greedy: ({vbg},{vb},{sg},{st})"
        );
    }

    #[test]
    fn sampling_params_validate_enforces_bounds_and_default_model_id_is_semver() {
        assert_eq!(SchedulerConfig::default().model_id, "gorgon-0.1.0");

        // Valid boundaries
        assert!(SamplingParams::default().validate().is_ok());
        assert!(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 1,
            ..Default::default()
        }
        .validate()
        .is_ok());
        assert!(SamplingParams {
            temperature: 1.5,
            top_p: 0.01,
            max_tokens: MAX_GENERATION_TOKENS,
            ..Default::default()
        }
        .validate()
        .is_ok());

        // Invalid temperature: negative, NaN, +Inf, -Inf
        for bad_temp in [-0.01, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = SamplingParams {
                temperature: bad_temp,
                ..Default::default()
            }
            .validate()
            .expect_err("expected invalid temperature error");
            assert!(matches!(err, ServeError::BadRequest(_)));
        }

        // Invalid top_p: <= 0.0, > 1.0, NaN, Inf
        for bad_top_p in [0.0, -0.1, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = SamplingParams {
                top_p: bad_top_p,
                ..Default::default()
            }
            .validate()
            .expect_err("expected invalid top_p error");
            assert!(matches!(err, ServeError::BadRequest(_)));
        }

        // Invalid max_tokens: 0 or > MAX_GENERATION_TOKENS
        for bad_max in [0, MAX_GENERATION_TOKENS + 1, usize::MAX] {
            let err = SamplingParams {
                max_tokens: bad_max,
                ..Default::default()
            }
            .validate()
            .expect_err("expected invalid max_tokens error");
            assert!(matches!(err, ServeError::BadRequest(_)));
        }

        // SchedulerHandle::submit rejects invalid sampling with BadRequest before checking closed channel.
        let closed =
            SchedulerHandle::closed_for_test(ServeTokenizer::byte_fallback(64), "gorgon-0.1.0");
        let res = closed.submit(GenerationRequest {
            prompt_tokens: vec![1, 2],
            sampling: SamplingParams {
                temperature: f32::NAN,
                ..Default::default()
            },
        });
        assert!(matches!(res, Err(ServeError::BadRequest(_))));
    }

    #[tokio::test]
    async fn scheduler_emits_speculative_summary_on_eos_and_max_tokens_and_omits_when_off() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::engine::{EngineLogits, ReplayBuffer, StateSnapshot, VerifyBlockOutput};
        use crate::speculative::SpeculativeMode;

        struct ScriptedEosEngine {
            cfg: ModelConfig,
            eos_after: usize,
            eos_token: u32,
            repeat_token: u32,
            pos: AtomicUsize,
            block_start: AtomicUsize,
        }

        impl Engine for ScriptedEosEngine {
            fn init_state(&self) -> Result<EngineState> {
                Ok(EngineState::empty())
            }
            fn prefill(&mut self, _tokens: &[u32]) -> Result<(EngineLogits, EngineState)> {
                self.pos.store(0, Ordering::SeqCst);
                let mut row = vec![-10.0_f32; self.cfg.vocab_size];
                row[self.repeat_token as usize] = 10.0;
                Ok((
                    EngineLogits::new(row, 1, self.cfg.vocab_size),
                    EngineState::empty(),
                ))
            }
            fn prefill_with_state(
                &mut self,
                tokens: &[u32],
                _state: &mut EngineState,
            ) -> Result<EngineLogits> {
                let mut logits = vec![-10.0_f32; tokens.len() * self.cfg.vocab_size];
                for r in 0..tokens.len() {
                    logits[r * self.cfg.vocab_size + self.repeat_token as usize] = 10.0;
                }
                Ok(EngineLogits::new(logits, tokens.len(), self.cfg.vocab_size))
            }
            fn step(&mut self, _token: u32, _state: &mut EngineState) -> Result<EngineLogits> {
                let pos = self.pos.fetch_add(1, Ordering::SeqCst);
                let mut row = vec![-10.0_f32; self.cfg.vocab_size];
                let tok = if pos >= self.eos_after {
                    self.eos_token
                } else {
                    self.repeat_token
                };
                row[tok as usize] = 10.0;
                Ok(EngineLogits::new(row, 1, self.cfg.vocab_size))
            }
            fn verify_block(
                &mut self,
                tokens: &[u32],
                _state: &mut EngineState,
                _moe_budget: Option<usize>,
            ) -> Result<VerifyBlockOutput> {
                let start_pos = self.pos.load(Ordering::SeqCst);
                self.block_start.store(start_pos, Ordering::SeqCst);
                let mut logits = vec![-10.0_f32; tokens.len() * self.cfg.vocab_size];
                for r in 0..tokens.len() {
                    let tok = if start_pos + r >= self.eos_after {
                        self.eos_token
                    } else {
                        self.repeat_token
                    };
                    logits[r * self.cfg.vocab_size + tok as usize] = 10.0;
                }
                self.pos.store(start_pos + tokens.len(), Ordering::SeqCst);
                Ok(VerifyBlockOutput {
                    logits: EngineLogits::new(logits, tokens.len(), self.cfg.vocab_size),
                    replay: ReplayBuffer::empty(start_pos, tokens.to_vec()),
                    max_active_experts: 0,
                })
            }
            fn commit_verify_block(
                &self,
                _state: &mut EngineState,
                _replay: &ReplayBuffer,
                accepted: usize,
            ) -> Result<()> {
                let start_pos = self.block_start.load(Ordering::SeqCst);
                self.pos.store(start_pos + accepted, Ordering::SeqCst);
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
            fn snapshot(&self, state: &EngineState) -> StateSnapshot {
                StateSnapshot {
                    state: state.clone(),
                }
            }
            fn restore(&self, snap: &StateSnapshot) -> EngineState {
                snap.state.clone()
            }
            fn vocab_size(&self) -> usize {
                self.cfg.vocab_size
            }
            fn config(&self) -> &ModelConfig {
                &self.cfg
            }
        }

        let tok = ServeTokenizer::byte_fallback(256);
        let eos = tok.eos_token_id();
        let cfg = test_config();

        // 1. max_tokens (FinishReason::Length) with SpeculativeMode::Pld emits SpeculativeSummary
        //    before Finished and trims discarded tail tokens from total_emitted / tau().
        let handle_len = SchedulerHandle::spawn(
            Box::new(ScriptedEosEngine {
                cfg: cfg.clone(),
                eos_after: 100,
                eos_token: eos,
                repeat_token: 65,
                pos: AtomicUsize::new(0),
                block_start: AtomicUsize::new(0),
            }),
            tok.clone(),
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    mode: SpeculativeMode::Pld,
                    prompt_lookup_min: 2,
                    prompt_lookup_max: 4,
                    max_k: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx_len = handle_len
            .submit(GenerationRequest {
                prompt_tokens: vec![65, 65, 65, 65, 65, 65],
                sampling: SamplingParams {
                    max_tokens: 4,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();
        let mut summary_len = None;
        let mut finished_len = None;
        while let Some(ev) = rx_len.recv().await {
            match ev {
                GenerationEvent::Telemetry(ServeTelemetryEvent::SpeculativeSummary(st)) => {
                    assert!(
                        finished_len.is_none(),
                        "SpeculativeSummary must arrive before Finished"
                    );
                    summary_len = Some(st);
                }
                GenerationEvent::Finished {
                    finish_reason,
                    completion_tokens,
                    ..
                } => {
                    finished_len = Some((finish_reason, completion_tokens));
                }
                _ => {}
            }
        }
        assert_eq!(finished_len, Some((FinishReason::Length, 4)));
        let st_len = summary_len.expect("expected SpeculativeSummary on max_tokens finish");
        // Rightmost suffix match in `[65; N]` drafts 1 token/round (2 emitted/round):
        // prefill emits 1 token, round 1 emits 2 (total 3), round 2 emits 2 and discards 1 tail token.
        assert_eq!(st_len.rounds, 2);
        assert_eq!(st_len.total_emitted, 3);
        assert!((st_len.tau() - 1.5).abs() < 1e-9);
        assert!(st_len.suffix_drafted > 0);
        assert!(st_len.suffix_acceptance_rate() > 0.0);

        // 2. Stop sequence (FinishReason::Stop) with SpeculativeMode::Pld emits SpeculativeSummary
        //    before Finished and trims discarded tail tokens from total_emitted / tau().
        let handle_stop = SchedulerHandle::spawn(
            Box::new(ScriptedEosEngine {
                cfg: cfg.clone(),
                eos_after: 100,
                eos_token: eos,
                repeat_token: 65,
                pos: AtomicUsize::new(0),
                block_start: AtomicUsize::new(0),
            }),
            tok.clone(),
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    mode: SpeculativeMode::Pld,
                    prompt_lookup_min: 2,
                    prompt_lookup_max: 4,
                    max_k: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx_stop = handle_stop
            .submit(GenerationRequest {
                prompt_tokens: vec![65, 65, 65, 65, 65, 65],
                sampling: SamplingParams {
                    max_tokens: 16,
                    temperature: 0.0,
                    stop_sequences: vec!["AA".to_string()],
                    ..Default::default()
                },
            })
            .unwrap();
        let mut summary_stop = None;
        let mut finished_stop = None;
        while let Some(ev) = rx_stop.recv().await {
            match ev {
                GenerationEvent::Telemetry(ServeTelemetryEvent::SpeculativeSummary(st)) => {
                    assert!(
                        finished_stop.is_none(),
                        "SpeculativeSummary must arrive before Finished"
                    );
                    summary_stop = Some(st);
                }
                GenerationEvent::Finished {
                    finish_reason,
                    completion_tokens,
                    ..
                } => {
                    finished_stop = Some((finish_reason, completion_tokens));
                }
                _ => {}
            }
        }
        assert_eq!(finished_stop, Some((FinishReason::Stop, 2)));
        let st_stop = summary_stop.expect("expected SpeculativeSummary on stop-sequence finish");
        assert_eq!(st_stop.rounds, 1);
        // 1 token ("A") from prefill + 1 token ("A") from round 1 (1 tail token discarded on stop).
        assert_eq!(st_stop.total_emitted, 1);
        assert!((st_stop.tau() - 1.0).abs() < 1e-9);
        assert!(st_stop.suffix_drafted > 0);

        // 3. EOS (FinishReason::Stop) with SpeculativeMode::Pld emits SpeculativeSummary before Finished
        let handle_eos = SchedulerHandle::spawn(
            Box::new(ScriptedEosEngine {
                cfg: cfg.clone(),
                eos_after: 3,
                eos_token: eos,
                repeat_token: 65,
                pos: AtomicUsize::new(0),
                block_start: AtomicUsize::new(0),
            }),
            tok.clone(),
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    mode: SpeculativeMode::Pld,
                    prompt_lookup_min: 2,
                    prompt_lookup_max: 4,
                    max_k: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx_eos = handle_eos
            .submit(GenerationRequest {
                prompt_tokens: vec![65, 65, 65, 65, 65, 65],
                sampling: SamplingParams {
                    max_tokens: 16,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();
        let mut summary_eos = None;
        let mut finished_reason_eos = None;
        while let Some(ev) = rx_eos.recv().await {
            match ev {
                GenerationEvent::Telemetry(ServeTelemetryEvent::SpeculativeSummary(st)) => {
                    assert!(
                        finished_reason_eos.is_none(),
                        "SpeculativeSummary must arrive before Finished"
                    );
                    summary_eos = Some(st);
                }
                GenerationEvent::Finished { finish_reason, .. } => {
                    finished_reason_eos = Some(finish_reason);
                }
                _ => {}
            }
        }
        assert_eq!(finished_reason_eos, Some(FinishReason::Stop));
        let st_eos = summary_eos.expect("expected SpeculativeSummary on EOS finish");
        assert!(st_eos.rounds > 0);
        assert!(st_eos.suffix_drafted > 0);

        // 4. SpeculativeMode::Off emits no SpeculativeSummary
        let handle_off = SchedulerHandle::spawn(
            Box::new(ScriptedEosEngine {
                cfg,
                eos_after: 100,
                eos_token: eos,
                repeat_token: 65,
                pos: AtomicUsize::new(0),
                block_start: AtomicUsize::new(0),
            }),
            tok,
            SchedulerConfig {
                speculative: SpeculativeConfig {
                    mode: SpeculativeMode::Off,
                    max_k: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let mut rx_off = handle_off
            .submit(GenerationRequest {
                prompt_tokens: vec![65, 65, 65, 65],
                sampling: SamplingParams {
                    max_tokens: 4,
                    temperature: 0.0,
                    ..Default::default()
                },
            })
            .unwrap();
        let mut saw_summary_off = false;
        let mut finished_off = false;
        while let Some(ev) = rx_off.recv().await {
            match ev {
                GenerationEvent::Telemetry(ServeTelemetryEvent::SpeculativeSummary(_)) => {
                    saw_summary_off = true;
                }
                GenerationEvent::Finished { .. } => {
                    finished_off = true;
                }
                _ => {}
            }
        }
        assert!(finished_off);
        assert!(
            !saw_summary_off,
            "SpeculativeMode::Off must not emit SpeculativeSummary"
        );
    }
}
