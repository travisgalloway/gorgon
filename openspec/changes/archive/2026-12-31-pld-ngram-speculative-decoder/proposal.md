# Proposal

## Why

Code-editing and multi-turn agent workflows repeat large verbatim spans from the prompt and prior turns (file contents, function signatures, anchored edit blocks, and tool schemas). `gorgon-serve` already implements a fixed-parameter `SuffixDecoder` inside `SpeculativeDecoder` (`#593`, `#607`), but lacks explicit Prompt Lookup Decoding (PLD) mode selection (`--spec-mode pld` vs. cascaded `pld-then-mtp`), tunable n-gram match bounds (`prompt_lookup_min` / `prompt_lookup_max`), higher standalone draft spans (`4..=16`), structured acceptance/speedup telemetry in the scheduler, and a deterministic multi-turn file-edit benchmark suite validating throughput and bit-identical greedy parity (`#598`).

## What Changes

- Reconcile and extend `SuffixDecoder` in `harness/crates/gorgon-serve/src/speculative.rs` (exposing `PromptLookupProposer` as a public type alias alongside `SuffixDecoder::new(min_match_len, max_match_len)` with validated/clamped n-gram bounds) rather than duplicating greenfield code.
- Add `SpeculativeMode` (`Off`, `Pld`, `PldThenMtp` [default], `MtpOnly`) and configurable `prompt_lookup_min` (default `2`), `prompt_lookup_max` (default `8`), and draft length `max_k` (supporting `4..=16` in standalone PLD mode) to `SpeculativeConfig`.
- Add CLI flags to `harness/crates/gorgon-serve/src/main.rs`: `--spec-mode`, `--prompt-lookup-min`, `--prompt-lookup-max`, and alias `--num-speculative-tokens` on `--spec-max-k`, with startup validation and preservation of `--mtp-max-ctx` cutoffs.
- Extend `SpeculativeStats` with acceptance-rate accessors (`suffix_acceptance_rate`, `mtp_acceptance_rate`, `overall_acceptance_rate`) and surface per-session `ServeTelemetryEvent::SpeculativeSummary(SpeculativeStats)` plus `tracing::debug!` telemetry on session completion in `scheduler.rs` without changing wire-level HTTP/SSE schemas.
- Add deterministic ReplaySSM parity tests (bit-identical greedy output vs. `--spec-mode off` across Mamba-2, GDN-2, Gated GQA, and Engram layers) and a multi-turn file-edit benchmark/test harness (anchored edits + function rewrites) measuring acceptance rate, `tau` (mean tokens/round), and synthetic/wall-clock speedup.
- Update living docs (`docs/design/03-local-serving.md`, `docs/feature-matrix.md`, `docs/test-plan.md`) to reflect the reconciled PLD proposer, CLI flags, telemetry, and verification coverage.

### Scope & Non-Goals

- **In Scope (`#598`)**: Reconciling and extending `gorgon-serve`'s `SuffixDecoder` / `PromptLookupProposer`, `SpeculativeMode` selection, CLI flags, ReplaySSM greedy parity verification, scheduler telemetry, deterministic multi-turn edit benchmarks, and living docs.
- **Non-Goals**:
  - No separate draft model weights or external speculative-decoding server.
  - No changes to the deprecated Python serving/training harness (`src/serve/`, `src/train/`).
  - No changes to wire-level OpenAI, Anthropic, or Google GenAI HTTP/SSE response schemas.
  - No live LSP integration in `gorgon-serve`.

## Capabilities

### New Capabilities

<!-- None: all behavioral additions extend the existing serving speculative decoding capability. -->

### Modified Capabilities

- `serving/prefix-cache-and-speculative-decode`: Add configurable Prompt Lookup Decoding (`PromptLookupProposer` / `SuffixDecoder` n-gram bounds `prompt_lookup_min`..`prompt_lookup_max` and draft length `4..=16`), explicit `--spec-mode` selection (`off`, `pld`, `pld-then-mtp`, `mtp-only`), per-session speculative telemetry (`ServeTelemetryEvent::SpeculativeSummary`), and deterministic multi-turn file-edit parity/throughput verification.

## Impact

- **Affected GitHub Issues**: `#598` (reconciling existing `#593` / `#607` `SuffixDecoder` work).
- **Affected Code**:
  - `harness/crates/gorgon-serve/src/speculative.rs`
  - `harness/crates/gorgon-serve/src/think_guard.rs`
  - `harness/crates/gorgon-serve/src/scheduler.rs`
  - `harness/crates/gorgon-serve/src/main.rs`
  - `harness/crates/gorgon-serve/src/lib.rs`
  - `harness/crates/gorgon-serve/tests/burn_engine_integration.rs` (or dedicated integration test in `harness/crates/gorgon-serve/tests/`)
- **Affected Docs**:
  - `docs/design/03-local-serving.md` (consolidates legacy `26-local-candle-serving-harness.md`)
  - `docs/feature-matrix.md`
  - `docs/test-plan.md`
- **Cross-Platform**: Pure Rust (`unsafe_code = "forbid"`), verified across Linux, Windows, and macOS via `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
