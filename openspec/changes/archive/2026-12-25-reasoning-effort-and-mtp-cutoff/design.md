# Design: Reasoning Effort Budgets, Thinking-Loop Circuit Breaker, and `--mtp-max-ctx` Cutoff

## Context

See [proposal.md](proposal.md) for motivation (`#593`). All changes live strictly in the cross-platform Rust `harness/` workspace (`gorgon-serve`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`) with zero Python or live LSP coupling.

```mermaid
flowchart LR
    CLI["gorgon-cli<br/>--effort / /effort"] --> Agent["gorgon-agent<br/>AgentConfig.reasoning_effort<br/>AntiSpin (3 warn / 5 wrap-up)"]
    Agent --> Client["gorgon-client<br/>OpenAiCompatClient<br/>reasoning_effort JSON"]
    Client --> HTTP["gorgon-serve HTTP Shims<br/>GenAI / Anthropic / OpenAI"]
    HTTP --> Sched["gorgon-serve Scheduler<br/>ActiveSession + ThinkGuard"]
    Sched --> Spec["SpeculativeDecoder<br/>SuffixDecoding -> Soft-MTP (<= --mtp-max-ctx)"]
    Sched --> Eng["CandleGorgonEngine"]
```

## Goals / Non-Goals

**Goals:**
- Uniform `ReasoningEffort` (`none | low | medium | high | xhigh`) and explicit `thinking_budget` resolution across GenAI, Anthropic, and OpenAI HTTP adapters.
- Deterministic `<think>` suppression (`thinking_budget == 0`) that works on both HuggingFace tokenizers (single special token `<think>`) and byte-fallback test tokenizers (multi-token `<think>`).
- Deterministic `</think>\n` forced wrap-up when `thinking_budget` expires or `ThinkLoopGuard` detects a repetition loop inside `<think>`, keeping `EngineState` and streamed output synchronized.
- Zero-overhead `--mtp-max-ctx` (default `32768`) cutoff in `SpeculativeDecoder::propose`.
- Tightened `(tool, args, result)` anti-spin thresholds (`3` warn / `5` forced wrap-up final-answer turn) in `gorgon-agent`.

**Non-Goals:**
- Modifying `src/serve/server.py` (Python stateful server) or model weights.
- Introducing new external crates or platform-specific syscalls.

## Decisions

1. **Unified `ReasoningEffort` & budget resolution (`harness/crates/gorgon-serve/src/think_guard.rs`):**
   - `ReasoningEffort` maps `none -> Some(0)`, `low -> Some(2048)`, `medium -> Some(4096)`, `high -> Some(12288)`, `xhigh -> None`.
   - Explicit per-protocol budgets (`generationConfig.thinkingConfig.thinkingBudget` in GenAI, `thinking.budget_tokens` or `thinking.type == "disabled"` in Anthropic, `thinking_budget` in OpenAI) take precedence over `reasoning_effort` when both are provided.
   - *Alternative considered:* Rewriting prompt text to ask the model to think less. Rejected because prompt-only hints do not guarantee zero `<think>` tokens or prevent runaway loops.

2. **Tokenizer-agnostic `<think>` masking & forced `</think>\n` injection (`harness/crates/gorgon-serve/src/scheduler.rs`, `src/tokenizer.rs`):**
   - When `think_mask_active` is true (`thinking_budget == Some(0)`, or after a forced `</think>` wrap-up), `sample_logits` masks both any single-token `<think>` ID AND any token that would complete a trailing partial prefix of `<think>` in `generated_text`.
   - When `thinking_budget` (> 0) expires or `ThinkLoopGuard` fires while `in_think == true`, `ActiveSession` enqueues the tokenized `"\n</think>\n"` sequence into `forced_tokens`. `execute_quantum` steps `engine.step(last_tok, &mut state)` and emits each forced token in order (bypassing speculative decoding while `forced_tokens` is non-empty) so `EngineState` stays 100% consistent with the emitted stream, then resumes normal sampling.

3. **Lightweight streaming `ThinkLoopGuard` (`harness/crates/gorgon-serve/src/think_guard.rs`):**
   - Tracks three O(1)-amortized signals strictly while inside `<think>`:
     - **Repeated n-gram:** 6-word n-gram appearing `>= 3` times in a bounded 128-word window (or consecutive 3-word repeat `>= 4` times).
     - **Repeated line:** identical normalized line (`>= 12` chars) appearing `>= 3` times.
     - **Oscillating reconsideration:** `>= 4` reconsideration phrases (`"wait,"`, `"actually,"`, `"hold on"`, `"let me reconsider"`, `"on second thought"`, `"no, wait"`, `"wait a second"`) within the last 80 words.
   - On trigger: logs a structured `tracing::warn!` event (`event = "thinking_loop_detected"`, `reason`, `think_tokens`) and emits `GenerationEvent::Telemetry(ServeTelemetryEvent::ThinkingLoopBreak { reason, think_tokens })`.

4. **`--mtp-max-ctx` cutoff (`harness/crates/gorgon-serve/src/speculative.rs`, `src/main.rs`):**
   - `SpeculativeConfig::mtp_max_ctx` defaults to `32768`, wired to `--mtp-max-ctx` CLI flag.
   - `SpeculativeDecoder::propose` checks `history.len() <= self.cfg.mtp_max_ctx` before calling `engine.draft_mtp`; `SuffixDecoder::draft` runs unconditionally before that check.

5. **Identical `(tool, args, result)` anti-spin wrap-up (`harness/crates/gorgon-agent/src/runtime.rs`):**
   - `AntiSpinCircuitBreaker` adds `identical_result_warn_threshold` (default `3`) and `identical_result_wrapup_threshold` (default `5`), plus `CircuitBreakerAction::ForceWrapUp(String)` and `record_call_with_result(...)`.
   - Existing `record_call` behavior and `redirection_threshold`/`termination_threshold` remain intact for callers/tests that do not pass tool results, while `AgentRuntime::run` calls `record_call_with_result` on every executed tool call.
   - On `ForceWrapUp(reason)`, `AgentRuntime::run` stops executing remaining tool calls, records telemetry, appends a forced final-answer directive to `messages`, runs one final `backend.generate_turn(...)`, ignores any tool calls returned in that wrap-up turn, and returns `RunStatus::Completed` (or falls back to `CircuitBreakerTerminated` if the wrap-up generation itself errors/times out).

## Risks / Trade-offs

- **Tokenization of `"\n</think>\n"` on arbitrary tokenizers** → Prefer `tokenizer.encode("\n</think>\n")` so both HF special-token tokenizers and byte-fallback tokenizers emit exact `</think>` boundaries recognized by `StreamTagFsm`.
- **False positives in `ThinkLoopGuard` on legitimate structured reasoning** → Require `>= 3` repetitions of 6-word n-grams / `>= 12`-char lines or `>= 4` reconsideration clauses within 80 words; keep thresholds unit-tested against both benign reasoning and synthetic loops.
- **Forced wrap-up turn when `max_turns` is already reached** → Execute the wrap-up turn immediately inside the triggering turn without consuming an extra loop iteration so it never silently fails with `MaxTurnsExceeded`.
