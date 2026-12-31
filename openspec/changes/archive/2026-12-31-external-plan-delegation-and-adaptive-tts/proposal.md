# Proposal

## Why

External orchestrators (such as frontier planning agents or CI workflows) increasingly delegate well-scoped implementation steps to local Gorgon models, yet `gorgon-agent` and `gorgon-cli` currently lack a deterministic contract to lock an externally supplied plan, bound file writes to an allowlist, prevent test tampering, and emit a machine-readable step result envelope (`#600`). At the same time, `S*` execution-grounded test-time scaling (`TtsOrchestrator`) unconditionally pays `N`x compute and latency even on straightforward tasks where the first candidate already passes verification, rather than starting at `N = 1` and escalating to `N > 1` only on verification failure (`#601`).

## What Changes

### Issue `#600` — External Plan Delegation Contract (`gorgon-agent` + `gorgon-cli`)
- **Locked external planning policy (`PlanningPolicy::ExternalLocked`)**: Add an `external_locked` variant to `PlanningPolicy` in `harness/crates/gorgon-agent/src/planning.rs` that pre-seeds `PlanManager` from an external checklist (skipping Turn-1 plan creation), preserves out-of-history `{PLAN}` injection and the completion exit-gate, and locks checklist structure in `execute_update_plan` so `plan`/`steps` replacements are rejected while `step`/`completed`/`updates` check-offs on existing indices remain allowed.
- **3-tier deterministic scope & anti-tampering guard (`harness/crates/gorgon-agent/src/safety.rs`)**:
  - Reuse workspace `globset` (adding `globset.workspace = true` to `gorgon-agent/Cargo.toml`) to enforce `allowed_write_globs` and `readonly_files` on every `write` and `edit` mutation, returning structured `BLOCKED_SCOPE_DENIED` errors for out-of-scope paths.
  - Enforce that existing test files *not* listed in `target_files` are strictly read-only.
  - For test files explicitly listed in `target_files`, enforce a per-file non-destructive diff ratchet before committing bytes to disk that rejects edits deleting/modifying existing test bodies (`#[test]`, `def test_*`, `it(`, `test(`), lowering per-file assertion counts (`assert*`, `expect(`), or injecting skip/bypass markers (`#[ignore]`, `@pytest.mark.skip`, `@pytest.mark.xfail`, `.skip(`, `.only(`, `assert True`, bare `except: pass`, `exit(0)`) unless `allow_test_modification: true`.
- **Structured CLI step-executor envelope (`harness/crates/gorgon-cli/src/main.rs`)**:
  - Add `--step-file <path.json>` / `--plan-file <path>` (accepting `goal`, `steps`, `target_files`, `readonly_files`, `invariants`, `verify_cmd`, `max_turns`, `allow_test_modification`) and `--json-result` to `gorgon run`.
  - Emit a machine-readable JSON terminal envelope containing `status` (`DONE`, `BLOCKED_TEST_FAIL`, `BLOCKED_SCOPE_DENIED`, `BLOCKED_SPEC_MISMATCH`, `MAX_TURNS`, `TIMEOUT`), `plan_progress`, `touched_files`, `git_diff`, `verify_exit_code`, and `verify_stderr_tail`.

### Issue `#601` — Adaptive `N=1 -> N=4` Escalation in `S*` `TtsOrchestrator` (`gorgon-agent` + `gorgon-cli`)
- **Adaptive escalation mode (`harness/crates/gorgon-agent/src/tts.rs`, `harness/crates/gorgon-cli/src/main.rs`)**:
  - Add `adaptive_escalate: bool` (default `false`) to `TtsConfig` and `--tts-adaptive` to `gorgon run`.
  - When `adaptive_escalate` is enabled and `candidates > 1`, execute Candidate 0 (`N = 1`) first with up to `max_debug_rounds` against `public_test_cmd` (`verify_cmd`).
  - If Candidate 0 passes `public_test_cmd` cleanly (and passes `#600` scope/anti-tamper guards), accept and apply its patch immediately at `1x` latency without cloning extra workspaces, spawning `N - 1` candidates, synthesizing distinguishing tests, or invoking the critic.
  - Only if Candidate 0 fails verification after its debug rounds, escalate by spawning the remaining `N - 1` isolated candidates, running pairwise distinguishing tests on survivors, and tie-breaking via the critic while preserving the shared `per_task_timeout` wall-clock budget.
- **Structured adaptive telemetry & integration coverage**:
  - Record `escalated: bool`, `candidates_executed: usize`, and `debug_rounds_used: usize` in `TtsTelemetry` / `TtsRunResult` and JSONL transcripts.
  - Add integration tests in `harness/crates/gorgon-agent/tests/tts_selection.rs` covering both fast-path early accept (`candidates_executed == 1`, `escalated == false`) and failure-triggered escalation (`candidates_executed == N`, `escalated == true`).

### Scope & Non-Goals
- **In scope**: Cross-platform Rust implementation across `harness/crates/gorgon-agent` and `harness/crates/gorgon-cli` (Linux, macOS, Windows), unit and integration tests, and living documentation updates (`docs/feature-matrix.md`, `docs/test-plan.md`, `docs/usage.md` if CLI flags are documented).
- **Affected GitHub issues**: `#600`, `#601`.
- **Non-goals**:
  - No live LSP primitives (`tsserver`, `tsc`, `diagnostics`, `VocabTrie`, `CompletionMasker`) anywhere in `harness/`.
  - No changes to the deprecated Python training harness (`src/train/`, `scripts/train*.py`), model weights, or `gorgon-serve` wire protocol.
  - No AST-level parser dependency (e.g. `tree-sitter`) for the test ratchet; deterministic line/pattern-based heuristics cover Rust, Python, and JS/TS test files with zero heavy native build dependencies across Linux, macOS, and Windows.

## Capabilities

### New Capabilities

### Modified Capabilities
- `harness/agent-runtime-and-cli`: Add `ExternalLocked` planning policy, 3-tier deterministic write-scope and non-destructive test-ratchet safety guard, and `--step-file`/`--plan-file` + `--json-result` structured step-executor CLI envelope (`#600`).
- `harness/execution-grounded-tts`: Add adaptive `N=1 -> N=N` escalation mode (`adaptive_escalate` / `--tts-adaptive`) with fast-path early accept on Candidate 0 verification pass, anti-tamper guard alignment, shared timeout budget, and escalation telemetry (`#601`).

## Impact

- **Crates & dependencies**:
  - `harness/crates/gorgon-agent/Cargo.toml`: add `globset.workspace = true` (already pinned in `harness/Cargo.toml`).
  - `harness/crates/gorgon-agent/src/{planning.rs,safety.rs,runtime.rs,tts.rs,lib.rs}`: extend planning, safety, tool dispatch, and `TtsOrchestrator` APIs (all new config fields default cleanly to preserve backwards compatibility).
  - `harness/crates/gorgon-cli/src/main.rs`: add `--step-file`, `--plan-file`, `--json-result`, and `--tts-adaptive` flags to `gorgon run`.
- **Tests**: Unit tests in `planning.rs`, `safety.rs`, `runtime.rs`, and `main.rs`; integration tests in `harness/crates/gorgon-agent/tests/tts_selection.rs` and CLI/step-file integration tests.
- **Cross-platform compatibility**: All path normalization (POSIX `/` separators for glob matching), temp workspace cloning, and command execution preserve Linux, macOS, and Windows compatibility with `#![forbid(unsafe_code)]` and zero live LSP coupling.
