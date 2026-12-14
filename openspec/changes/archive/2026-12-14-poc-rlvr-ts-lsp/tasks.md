# Tasks: Compiler-Guided POC RLVR/GRPO with TypeScript LSP Feedback (`#425`)

## 1. Canonical TypeScript Diagnostic Taxonomy (`src/lsp/diagnostics.py`)
- [x] 1.1 Add `HALLUCINATED_IMPORT_CODES` (`TS2307`, `TS2305`, `TS2614`, `TS2792`, `TS2306`), `SYMBOL_RESOLUTION_CODES` (`TS2304`, `TS2552`, `TS2339`, `TS2503`, `TS2551`, `TS2693`, `TS2749`), `is_syntax_diagnostic(d)`, and `classify_ts_diagnostic(d)` to `src/lsp/diagnostics.py`, keeping `MODULE_RESOLUTION_CODES` unchanged for backward compatibility.
- [x] 1.2 Extend `tests/test_lsp_diagnostics.py` to test syntax, hallucinated-import, symbol-resolution, `TS6133` non-hallucination, and generic diagnostic classification.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_diagnostics.py`

## 2. Binary, Graded, and Hybrid TypeScript LSP Rewards (`src/train/verifiers/core.py`)
- [x] 2.1 Extend `diagnostics_to_reward()` in `src/train/verifiers/core.py` with `reward_mode` (`"graded"` default, `"binary"`, `"hybrid"`), explicit `syntax_penalty`, `hallucinated_import_penalty`, `symbol_resolution_penalty`, `binary_fail_reward`, and `clean_bonus`, preserving `hack_reward (-1.0) < diag_floor (-0.5) <= honest_error < zero_diag (+1.0)` across all modes.
- [x] 2.2 Extend `LspVerifier` in `src/train/verifiers/core.py` to accept `reward_mode` and category penalty weights, and report `n_syntax_errors`, `n_hallucinated_imports`, `n_symbol_errors`, `n_zero_diag_clean`, `clean_rate`, `hack_rate`, and `degenerate_rate` in `telemetry()`.
- [x] 2.3 Extend `tests/test_lsp_verifier.py` to cover `binary`, `graded`, and `hybrid` reward modes, syntax/import/symbol penalties with `ignore_module_resolution=False`, strict hack-floor dominance over honest errors, and new category telemetry counters.
  - Verify: `.venv/bin/python -m pytest tests/test_lsp_verifier.py`

## 3. Cross-Backend `scripts/rlvr.py` Wiring and KL-Stability Telemetry
- [x] 3.1 Update `scripts/rlvr.py` to support `--backend {auto,mlx,cuda}` (removing hardcoded `mlx.core` / `mlx_train_step` imports via backend-dispatched batch-tensor and `_masked_seq_logprob` helpers) and `--tokenizer m12` (`load_m12_tokenizer`).
- [x] 3.2 Wire `--lsp-reward-mode {graded,binary,hybrid}`, `--lsp-syntax-penalty`, `--lsp-hallucinated-import-penalty`, `--lsp-symbol-resolution-penalty`, and `--max-kl-threshold` into `scripts/rlvr.py`, and record per-step KL history and stability fields (`kl_history`, `max_kl`, `mean_kl_over_run`, `kl_spike_count`, `kl_threshold`, `kl_stable`) in `telemetry.json`.
  - Verify: `.venv/bin/python -m pytest tests/test_rlvr_math.py tests/test_rlvr_concurrency.py`

## 4. Portable POC RLVR Orchestrator and Statistical Verification Gate (`src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`)
- [x] 4.1 Create `src/train/poc_rlvr.py` (strictly above the seam — zero top-level `mlx`/`torch` imports) implementing:
  - `POCRLVRPlan` targeting `config/code-small-moe.yaml`, validating GRPO/GSPO/SAPO + R3 + KL (`beta > 0`) + TS LSP (`--no-lsp-ignore-module-resolution`, `--lsp-reward-mode hybrid`, `--lsp-hatches superset`) and emitting deterministic `scripts/rlvr.py` commands.
  - `DEFAULT_TS_HELD_OUT_PROMPTS` (16 clean-license TypeScript prompts across typed functions, syntax constructs, import grounding, and symbol resolution) and `build_ts_rlvr_problem_set()`.
  - `evaluate_ts_rlvr_gate()` with pure-numpy paired permutation p-value (`p < alpha`), paired bootstrap 95% CI, per-category diagnostic reduction breakdown, and `check_kl_and_hacking_stability()` (bounded finite KL, bounded `hack_rate` and `degenerate_rate`).
  - Hermetic `TsRlvrStubModel` and `FakeTsDiagnosticOracle` with fault-injection modes (`sft_baseline`, `rlvr_improved`, `rlvr_regressed`, `rlvr_hacked`).
- [x] 4.2 Register `"src.train.poc_rlvr"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] 4.3 Create `scripts/poc_rlvr.py` CLI with `plan`, `build-prompts`, and `verify` (`--stub-model`, `--strict`, `--json-out`) subcommands.
  - Verify: `.venv/bin/python -m pytest tests/test_import_guard.py`

## 5. Comprehensive Unit, Statistical Gate, and E2E Tests (`tests/test_poc_rlvr.py`)
- [x] 5.1 Create `tests/test_poc_rlvr.py` covering:
  - `POCRLVRPlan` validation and deterministic `scripts/rlvr.py` command emission (valid Small MoE plan + invalid `beta`, `group_size`, `reward_mode`, `hatches="none"`, mutually exclusive GSPO/SAPO rejections).
  - `evaluate_ts_rlvr_gate()` passing on improved RLVR stub with statistically significant diagnostic reduction (`p_value < 0.05`, positive bootstrap CI), stable KL, and zero hacks.
  - Fault-injection failures: unimproved/regressed policy (`statistically_significant == False`), escape-hatch reward hacking (`reward_hacking_passed == False` even with 0 diagnostics), and KL explosion / non-finite KL (`kl_stable == False`).
  - `scripts/poc_rlvr.py` CLI (`plan`, `build-prompts`, `verify --stub-model --strict` exit 0 on pass and exit 1 on fault-injected fail).
  - Real `scripts/rlvr.py` E2E GRPO step on a toy MoE model with `--reward lsp --no-lsp-ignore-module-resolution --lsp-reward-mode hybrid --beta 0.04 --track-kl` (using an injected fake TS oracle) verifying finite loss, updated weights, and `telemetry.json` containing `kl_history`, `kl_stable`, and LSP category counts.
  - Verify: `.venv/bin/python -m pytest tests/test_poc_rlvr.py tests/test_lsp_verifier.py tests/test_lsp_diagnostics.py tests/test_import_guard.py`

## 6. Living Documentation Updates
- [x] 6.1 Update `docs/design/11-post-training.md` with the POC TypeScript LSP RLVR/GRPO section (`#425`), reward modes, diagnostic category penalties, KL-stability telemetry, and `scripts/poc_rlvr.py` workflow.
- [x] 6.2 Update `docs/feature-matrix.md` and `docs/test-plan.md` with row `POST-7` tracking `#425` (status, verification suites, and CI scope note).
  - Verify: `.venv/bin/python -m pytest -q -rs tests/test_poc_rlvr.py tests/test_lsp_verifier.py tests/test_lsp_diagnostics.py tests/test_import_guard.py`
