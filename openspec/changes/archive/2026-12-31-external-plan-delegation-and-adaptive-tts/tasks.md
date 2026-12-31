# Tasks

## 1. ExternalLocked Planning Policy (`#600`)

- [x] 1.1 Add `PlanningPolicy::ExternalLocked` (`external_locked` / `external-locked`), `PlanManager::with_external_steps` / `with_external_markdown`, structural lock enforcement in `execute_update_plan` (rejecting `plan`/`steps` replacements while permitting `step`/`completed`/`updates` check-offs on existing indices), out-of-history `{PLAN}` injection, and completion exit-gating in `harness/crates/gorgon-agent/src/planning.rs`; wire `initial_plan_steps` into `AgentConfig` / `AgentRuntime` in `harness/crates/gorgon-agent/src/runtime.rs` and re-export in `lib.rs`. Verify with `(cd harness && cargo test -p gorgon-agent planning::tests)`.

## 2. 3-Tier Deterministic Write Scope & Anti-Tampering Test Ratchet (`#600`)

- [x] 2.1 Add `globset.workspace = true` to `harness/crates/gorgon-agent/Cargo.toml` and expose an in-memory edit preview helper (`preview_edit`) in `harness/crates/gorgon-tools/src/edit.rs` (and re-export in `gorgon-tools/src/lib.rs`) so candidate post-edit bytes can be inspected prior to disk commit across exact, fuzzy, and Hashline edits. Verify with `(cd harness && cargo test -p gorgon-tools)`.
- [x] 2.2 Implement `WriteScopePolicy`, `WriteScopeGuard`, `ScopeViolation`, and the pre-disk non-destructive test diff ratchet (Tier 1: `allowed_write_globs` & `readonly_files` -> `BLOCKED_SCOPE_DENIED`; Tier 2: existing test files outside `target_files` read-only; Tier 3: existing test body preservation for Rust `#[test]`/`#[tokio::test]`, Python `def test_*`, JS/TS `it(`/`test(`, non-decreasing assertion counts, and skip/bypass marker rejection unless `allow_test_modification: true`) in `harness/crates/gorgon-agent/src/safety.rs` with unit tests covering POSIX/Windows path normalization and all 3 tiers. Verify with `(cd harness && cargo test -p gorgon-agent safety::tests)`.
- [x] 2.3 Wire `WriteScopePolicy` into `AgentConfig`, `WorkspaceToolDispatcher` (`exec_write`, `exec_edit`), `TrajectoryTelemetry` (recording `scope_violations` and `touched_files`), and `AgentRunResult` (exposing `plan_items` / `touched_files`) in `harness/crates/gorgon-agent/src/runtime.rs` with unit tests verifying `BLOCKED_SCOPE_DENIED` and pre-disk ratchet rejection without mutating disk bytes. Verify with `(cd harness && cargo test -p gorgon-agent runtime::tests)`.

## 3. Structured CLI Step-Executor Envelope (`#600`)

- [x] 3.1 Add `--step-file <path.json>`, `--plan-file <path>`, and `--json-result` to `gorgon run` in `harness/crates/gorgon-cli/src/main.rs`, implementing `StepSpec` parsing (`goal`, `steps`, `target_files`, `readonly_files`, `invariants`, `verify_cmd`, `max_turns`, `allow_test_modification`), `ExternalLocked` plan seeding, scope-guard wiring, post-run `verify_cmd` execution, `git diff` capture, and `StepResultEnvelope` JSON output (`status`: `DONE`, `BLOCKED_TEST_FAIL`, `BLOCKED_SCOPE_DENIED`, `BLOCKED_SPEC_MISMATCH`, `MAX_TURNS`, `TIMEOUT`, `plan_progress`, `touched_files`, `git_diff`, `verify_exit_code`, `verify_stderr_tail`). Add unit/CLI integration tests for step-file loading, envelope serialization, and status mapping. Verify with `(cd harness && cargo test -p gorgon-cli)`.

## 4. Adaptive `N=1 -> N=N` Escalation in `S*` `TtsOrchestrator` (`#601`)

- [x] 4.1 Add `adaptive_escalate: bool` (default `false`) to `TtsConfig` and `escalated: bool`, `candidates_executed: usize`, and `debug_rounds_used: usize` to `TtsTelemetry` in `harness/crates/gorgon-agent/src/tts.rs`; implement adaptive `N=1 -> N=N` escalation in both `TtsOrchestrator::run_parallel` and `TtsOrchestrator::run_stateful` (fast-path early accept on Candidate 0 passing `public_test_cmd` cleanly with zero scope/anti-tamper violations, and escalation to remaining `N - 1` candidates on failure within the shared `per_task_timeout` budget). Verify with `(cd harness && cargo test -p gorgon-agent --test tts_selection)`.
- [x] 4.2 Add `--tts-adaptive` flag to `TtsArgs` in `harness/crates/gorgon-cli/src/main.rs` forwarding to `TtsConfig::adaptive_escalate`, and add integration tests in `harness/crates/gorgon-agent/tests/tts_selection.rs` verifying both fast-path early accept (`candidates_executed == 1`, `escalated == false`, zero extra clones/critic calls) and failure-triggered escalation (`candidates_executed == N`, `escalated == true`, winning patch selected and applied) plus anti-tamper guard alignment. Verify with `(cd harness && cargo test -p gorgon-agent --test tts_selection && cargo test -p gorgon-cli)`.

## 5. Living Documentation & Cross-Workspace Verification

- [x] 5.1 Update `docs/feature-matrix.md` and `docs/test-plan.md` to record external plan delegation (`#600`) and adaptive `S*` TTS escalation (`#601`) coverage, and run full Rust workspace gates (formatting, clippy with `-D warnings`, zero-LSP boundary check, and all workspace tests). Verify with `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.

## Workflow follow-up

- Sync delta specs and archive `external-plan-delegation-and-adaptive-tts` after implementation, QA, and code review pass.
