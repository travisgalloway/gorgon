# Design

## Context

See `proposal.md` for motivation and GitHub issue `#598` scope.

`harness/crates/gorgon-serve/src/speculative.rs` already implements `SuffixDecoder`, `SpeculativeConfig`, `SpeculativeDecoder`, `SpeculativeStats`, `DraftSource`, and `decode_round` / `decode_round_greedy` backed by `Engine::verify_block`, `Engine::verify_block_greedy`, and `ReplayBuffer` rollback (`#593`, `#607`). However:
- `SpeculativeDecoder::new` hardcodes `SuffixDecoder::default()` (`min_match_len: 2, max_match_len: 16`) instead of wiring configurable bounds from `SpeculativeConfig`.
- There is no `SpeculativeMode` enum or `--spec-mode` CLI flag to run draft-free Prompt Lookup Decoding (`pld`) independently of `Soft-MTP`, nor CLI flags for `--prompt-lookup-min`, `--prompt-lookup-max`, or `--num-speculative-tokens`.
- `SpeculativeStats` is updated inside `SpeculativeDecoder`, but never surfaced by `scheduler.rs` on session completion, and lacks acceptance-rate helper methods.
- No deterministic multi-turn code-edit benchmark/test harness exists to measure PLD acceptance rate, `tau`, and wall-clock/synthetic speedup alongside ReplaySSM greedy parity across Mamba-2, GDN-2, Gated GQA, and Engram layers.

## Architecture Overview

```mermaid
flowchart LR
  CLI["main.rs CLI<br/>--spec-mode · --prompt-lookup-min/max<br/>--spec-max-k / --num-speculative-tokens<br/>--mtp-max-ctx"] --> CFG["SpeculativeConfig"]
  CFG --> DEC["SpeculativeDecoder<br/>mode: Off | Pld | PldThenMtp | MtpOnly"]
  DEC -->|Pld / PldThenMtp| PLD["PromptLookupProposer (SuffixDecoder)<br/>min..=max n-gram scan over history"]
  DEC -->|PldThenMtp fallback / MtpOnly<br/>if history.len <= mtp_max_ctx| MTP["Engine::draft_mtp"]
  PLD --> VER["Engine::verify_block / verify_block_greedy<br/>+ ReplayBuffer rollback"]
  MTP --> VER
  VER --> STATS["SpeculativeStats<br/>tau · suffix/mtp acceptance rates"]
  STATS --> SCHED["scheduler.rs<br/>ServeTelemetryEvent::SpeculativeSummary<br/>+ tracing::debug!"]
```

## Goals / Non-Goals

**Goals:**
- Reconcile `SuffixDecoder` and `PromptLookupProposer` into a single implementation in `harness/crates/gorgon-serve/src/speculative.rs` with zero duplicated code and zero breaking changes to existing callers.
- Support standalone draft-free PLD (`--spec-mode pld`) with configurable n-gram bounds (`prompt_lookup_min`, `prompt_lookup_max`) and draft spans (`4..=16`), as well as cascaded hybrid (`--spec-mode pld-then-mtp`, default), MTP-only (`--spec-mode mtp-only`), and disabled (`--spec-mode off`).
- Preserve `--mtp-max-ctx` cutoff semantics and lossless `ReplayBuffer` rollback across all hybrid layers (Mamba-2, GDN-2, Gated GQA, Engram) with bit-identical greedy output.
- Surface per-session acceptance-rate and `tau` telemetry via `ServeTelemetryEvent::SpeculativeSummary` and `tracing::debug!` without modifying HTTP/SSE response schemas.
- Provide deterministic multi-turn file-edit (anchored edit + function rewrite) parity and throughput verification tests that run cleanly on Linux, Windows, and macOS under `cargo test --workspace`.

**Non-Goals:**
- Adding a separate draft model or external speculative decoding worker.
- Building a suffix-automaton or heap-heavy global index across sessions (history scan per session is bounded and allocation-free on the hot path; see Risks).
- Changing OpenAI, Anthropic, or Google GenAI wire schemas.

## Decisions

### 1. Reconcile `PromptLookupProposer` as a public alias of `SuffixDecoder`
- **Decision**: Keep `pub struct SuffixDecoder` as the canonical struct in `harness/crates/gorgon-serve/src/speculative.rs`, add `pub type PromptLookupProposer = SuffixDecoder;`, export both from `harness/crates/gorgon-serve/src/lib.rs`, and add `SuffixDecoder::new(min_match_len: usize, max_match_len: usize) -> Self` (clamping `min >= 1` and `max >= min`). Update `SuffixDecoder::default()` to `min_match_len: 2, max_match_len: 8` (within the `#598` recommended ranges `2..=5` and `4..=8`; all existing unit tests match 3-token spans and continue passing).
- **Alternatives considered**: Creating a separate `PromptLookupProposer` struct alongside `SuffixDecoder` would duplicate scanning logic and fragment configuration. Renaming `SuffixDecoder` outright would break existing callers and tests (`#593`, `#607`).

### 2. Explicit `SpeculativeMode` enum and CLI flag surface
- **Decision**: Add `pub enum SpeculativeMode { Off, Pld, PldThenMtp, MtpOnly }` (default `PldThenMtp`) to `speculative.rs` and `SpeculativeConfig`:
  - `mode: SpeculativeMode` (default `SpeculativeMode::PldThenMtp`)
  - `prompt_lookup_min: usize` (default `2`)
  - `prompt_lookup_max: usize` (default `8`)
  - `max_k: usize` (default `3`; configurable up to `16` for standalone PLD)
  - Wire CLI flags in `harness/crates/gorgon-serve/src/main.rs`:
    - `--spec-mode` (`off | pld | pld-then-mtp | mtp-only`, default `pld-then-mtp`, with clap value aliases `pld_then_mtp`, `mtp_fallback`, `mtp-fallback` -> `PldThenMtp`, `mtp_only` -> `MtpOnly`)
    - `--prompt-lookup-min` (default `2`)
    - `--prompt-lookup-max` (default `8`)
    - `--spec-max-k` (default `3`, with `#[arg(long, alias = "num-speculative-tokens")]`)
    - Validate `prompt_lookup_min >= 1`, `prompt_lookup_min <= prompt_lookup_max`, and `spec_max_k <= 16` at CLI startup before binding/loading weights.
- **Behavior in `SpeculativeDecoder`**:
  - When `cfg.mode == SpeculativeMode::Off || cfg.max_k == 0`: `current_k = 0`, `propose_with_source` returns `(Vec::new(), DraftSource::None)`.
  - When `cfg.mode == SpeculativeMode::Pld`: calls `self.suffix.draft(history, self.current_k)` only; never calls `engine.draft_mtp`.
  - When `cfg.mode == SpeculativeMode::PldThenMtp`: calls `self.suffix.draft(history, self.current_k)` first; on empty match, calls `engine.draft_mtp` iff `cfg.mtp_max_ctx > 0 && history.len() <= cfg.mtp_max_ctx`.
  - When `cfg.mode == SpeculativeMode::MtpOnly`: skips `self.suffix.draft`; calls `engine.draft_mtp` iff `cfg.mtp_max_ctx > 0 && history.len() <= cfg.mtp_max_ctx`.
- **Alternatives considered**: Using `--mtp-max-ctx 0` as an implicit PLD-only switch was rejected because it conflates long-context cutoff with proposer selection and makes intent opaque to operators.

### 3. Per-Session Speculative Telemetry via `ServeTelemetryEvent`
- **Decision**:
  - Add acceptance-rate accessors on `SpeculativeStats` in `speculative.rs`:
    - `suffix_acceptance_rate(&self) -> f64` (`suffix_accepted / suffix_drafted`, `0.0` if `0` drafted)
    - `mtp_acceptance_rate(&self) -> f64` (`mtp_accepted / mtp_drafted`, `0.0` if `0` drafted)
    - `overall_acceptance_rate(&self) -> f64` (`(suffix_accepted + mtp_accepted) / (suffix_drafted + mtp_drafted)`, `0.0` if `0` drafted)
  - Add `ServeTelemetryEvent::SpeculativeSummary(SpeculativeStats)` in `harness/crates/gorgon-serve/src/think_guard.rs` (preserves `PartialEq, Eq` since `SpeculativeStats` already derives them; all HTTP adapters match `GenerationEvent::Telemetry(_) => {}`, so zero wire breakage).
  - In `harness/crates/gorgon-serve/src/scheduler.rs`, before emitting `GenerationEvent::Finished` (both EOS and `max_tokens` / stop-sequence paths), if `sess.spec.stats().rounds > 0`, log a structured `tracing::debug!` summary and send `GenerationEvent::Telemetry(ServeTelemetryEvent::SpeculativeSummary(sess.spec.stats().clone()))`. Reserve `+ 3` capacity in `run_worker`'s `min_cap` check so `SpeculativeSummary` + `Finished` never drop on a full channel.
- **Alternatives considered**: Adding custom fields to OpenAI/Anthropic/GenAI SSE frames was rejected to keep external harness compatibility (`#668`) strictly wire-compatible.

### 4. Deterministic Multi-Turn Edit Parity & Throughput Benchmark Harness
- **Decision**: Extend `harness/crates/gorgon-serve/tests/burn_engine_integration.rs` (and unit tests in `speculative.rs` / `scheduler.rs` / `main.rs`) with:
  - A full hybrid-layer (`Mamba-2` + `GDN-2` + `Gated GQA` + `Engram` + `MoE`) `BurnGorgonEngine` test verifying bit-identical greedy output for `--spec-mode pld` (`max_k = 4, 8`) vs `--spec-mode off` across partial and full acceptances through `verify_block_greedy` + `ReplayBuffer` rollback.
  - A deterministic multi-turn code-edit workload test/benchmark (anchored file edit + function rewrite prompts sharing repeated code blocks) measuring and asserting `suffix_drafted > 0`, `suffix_acceptance_rate > 0`, `tau > 1.0`, and `rounds < total_emitted` (fewer forward verification passes than unspeculated `step()`), plus wall-clock timing reporting in test output for reproducible local profiling.
- **Alternatives considered**: Relying only on manual GPU benchmarks with materialized 3.14 GiB weights would leave CI blind on Linux/Windows/macOS CPU runners.

## Risks / Trade-offs

- **[Reverse scan latency on very long histories (e.g., 32k+ tokens)]** → `SuffixDecoder::draft` scans backwards over `history` for `match_len` in `(min..=max).rev()`. Because matching stops on the first (most recent, longest) hit and compares small slices (`2..=8` `u32`s), typical edit prompts hit in microseconds. If profiling on 64k+ prompts ever shows scan overhead, bound the lookback window (e.g., optional `max_scan_window`) without changing the public API.
- **[Large `max_k` (e.g., `12..=16`) increasing `verify_block` cost when acceptance is low]** → Dynamic `K` backoff (`backoff_window`, `backoff_threshold`, `recover_threshold`) already reduces `current_k` step-by-step on low acceptance, and `MoE-Spec` expert budgeting caps routed expert union when `K >= 3`.
- **[Channel backpressure dropping final telemetry event]** → Increasing `run_worker`'s `min_cap` margin from `+ 2` to `+ 3` ensures room for the final token, `SpeculativeSummary`, and `Finished` events.
