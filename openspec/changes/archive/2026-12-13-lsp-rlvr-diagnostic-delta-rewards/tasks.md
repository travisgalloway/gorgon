# Tasks: RLCSF-Style Content-Hashed Diagnostic-Delta Process Rewards (#497)

## 1. Content-Hashed Diagnostic Snapshots & Anti-Reward-Hacking Process Rewards

- [x] 1.1 Create `src/lsp/process_reward.py` (portable above the hardware seam, stdlib + `src/lsp/diagnostics.py` only) implementing `DiagnosticEntry`, `DiagnosticSnapshot`, `hash_source_content` (single-file and multi-file normalized SHA-256), `build_diagnostic_snapshot`, JSON serialization (`to_dict`/`from_dict`), and bounded `SnapshotCache`.
- [x] 1.2 Add anti-reward-hacking edit-safety guards in `src/lsp/process_reward.py`: `EditSafetyReport`, `extract_declared_symbols` (TS/JS, Python, Rust), multi-language `CLI_ESCAPE_HATCH_PATTERNS`, and `assess_edit_safety` (degenerate output, newly introduced escape hatches, caller anchors via `deletion_of_target`, declared symbol deletion, and excessive code shrinkage).
- [x] 1.3 Add `ProcessRewardConfig`, `StepProcessReward`, `compute_diagnostic_delta_reward` (bounded in `[-1.0, 1.0]`, asymmetric regression penalty `regress_scale >= resolve_scale > 0`, exact `0.0` no-op reward, clean-resolution bonus, safety hard-floor override), and `aggregate_rollout_process_rewards` in `src/lsp/process_reward.py`.
- [x] 1.4 Update `src/lsp/__init__.py` docstring to document `process_reward.py` and `cli_diagnostics.py`.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_process_reward.py -k "snapshot or safety or delta"`

## 2. CLI Compiler Diagnostic Alignment (`execute_bash`)

- [x] 2.1 Create `src/lsp/cli_diagnostics.py` (portable stdlib + `src/lsp/diagnostics.py` only) implementing pure parsers `parse_tsc_cli_output`, `parse_cargo_check_output` (short and multi-line rustc formats), `parse_ruff_output`, `parse_pytest_output`, unified `parse_cli_diagnostics`, canonical `CLI_DIAGNOSTIC_COMMANDS`, and `format_execute_bash_observation` matching `src/agent/runtime.py`'s `execute_bash` schema.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_process_reward.py -k "cli or execute_bash"`

## 3. RLVR `LspVerifier` Integration & Telemetry

- [x] 3.1 Extend `LspVerifier` in `src/train/verifiers/core.py` with optional `process_config`, `snapshot_cache_size`, and `guard_symbol_deletion` parameters (defaulting to full backward compatibility for `LspVerifier.reward(...)`), plus `snapshot(...)`, `step_reward(...)`, `step_reward_from_cli(...)`, and process-reward telemetry fields (`n_steps`, `n_safety_blocked`, `cache_hits`, `cache_misses`, `mean_error_delta`, `mean_step_reward`).
- [x] 3.2 Export process-reward helpers cleanly from `src/train/verifiers/__init__.py` without introducing circular imports or top-level `src.lsp` eager imports.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_verifier.py tests/test_lsp_process_reward.py`

## 4. Portable Seam & Strict RLVR-Only Isolation Guards

- [x] 4.1 Register `src.lsp.process_reward` and `src.lsp.cli_diagnostics` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] 4.2 Add `test_inference_and_agent_modules_do_not_import_lsp` in `tests/test_import_guard.py` verifying in a fresh subprocess that importing all `src.serve.*`, `src.agent.*`, and `src.runtime.*` modules never loads `src.lsp` into `sys.modules`.
  - Verify: `.venv/bin/python -m pytest tests/test_import_guard.py`

## 5. Comprehensive Unit Tests

- [x] 5.1 Create `tests/test_lsp_process_reward.py` covering:
  - Deterministic `content_hash`, `diagnostics_hash`, and `bundle_hash` across line-ending normalization, diagnostic list permutations, and multi-file key insertion orders.
  - `SnapshotCache` hit/miss accounting, eviction bound, and identical cached vs uncached results.
  - Step-level diagnostic-delta scoring: positive reward on safe error resolution, clean-resolution bonus, asymmetric regression penalty (`regress_scale > resolve_scale`), oscillation net-negative property, exact `0.0` no-op reward, bounded `[-1.0, 1.0]` clamping, invalid config rejection, and `aggregate_rollout_process_rewards` + `execution_gated_reward` composition.
  - Anti-reward-hacking guards: deleting a failing function (`deleted_symbol`), commenting out a failing function, deleting caller `anchors`, introducing TS/Python/Rust escape hatches (`@ts-ignore`, `as any`, `empty_body`, `# type: ignore`, `todo!()`), pre-existing prompt hatches not falsely penalized, excessive code deletion, and empty/comment-only degenerate output.
  - CLI output parsers (`tsc --noEmit`, `cargo check` short + human, `ruff check`, `pytest`) and `format_execute_bash_observation` schema alignment.
  - `LspVerifier.step_reward(...)`, `LspVerifier.step_reward_from_cli(...)`, and telemetry counters using `FakeOracle`.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_process_reward.py tests/test_lsp_verifier.py tests/test_lsp_diagnostics.py tests/test_import_guard.py`

## 6. Living Documentation & Feature Matrix Updates

- [x] 6.1 Update `docs/design/12-lsp-in-the-loop.md` with a dedicated section for #497 documenting RLCSF-style content-hashed diagnostic snapshots, bounded diagnostic-delta process rewards, anti-reward-hacking invariants, `execute_bash` CLI compiler diagnostic alignment, and the strict RLVR-only isolation boundary.
- [x] 6.2 Update `docs/feature-matrix.md` (add `LSP-12` row for #497) and `docs/test-plan.md` (add `LSP-12` row and update `POST-3` with `test_lsp_process_reward.py` and the `test_import_guard.py` LSP isolation guard).
  - Verify: `.venv/bin/python -m pytest -q tests/test_lsp_process_reward.py tests/test_lsp_verifier.py tests/test_lsp_diagnostics.py tests/test_import_guard.py tests/test_grpo.py`
