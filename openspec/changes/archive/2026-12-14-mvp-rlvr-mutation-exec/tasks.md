# Tasks: MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward (#434)

## 1. Composite Mutation + Execution + LSP Diagnostic Verifier
- [x] 1.1 Implement `CompositeRewardBreakdown`, `analyze_python_static_diagnostics()`, `find_python_escape_hatches()`, `compute_composite_rlvr_reward()`, and `MutationExecutionLspVerifier` in `src/train/verifiers/execution.py` with binary execution pass, fail-fast AST mutation scoring (`MutationEngine`), Python/TS syntax & hallucinated-import diagnostics, anti-reward-hacking dominance (`-1.0 < -0.5`), and unified telemetry.
- [x] 1.2 Re-export `CompositeRewardBreakdown`, `MutationExecutionLspVerifier`, `SandboxedCodeVerifier`, `analyze_python_static_diagnostics`, `compute_composite_rlvr_reward`, `resolve_execution_toolchain`, `MutationEngine`, `Mutant`, `MutationScoreResult`, and `score_mutation` from `src/train/verifiers/__init__.py` without introducing eager `src.lsp` or hardware backend imports.
- [x] 1.3 Verify composite reward hierarchy, Python AST syntax/import detection, TS `FakeTsDiagnosticOracle` integration, escape-hatch/degeneracy short-circuiting, and real Python `pytest` + AST mutation execution in `tests/test_mvp_rlvr.py`:
  `.venv/bin/python -m pytest tests/test_mvp_rlvr.py -k "composite or verifier"`

## 2. Portable MVP RLVR Orchestrator, Benchmark Battery, and Verification Gate
- [x] 2.1 Create `src/train/mvp_rlvr.py` with `apply_rlvr_config_overrides()`, `MVPRLVRPlan` (targeting `config/code-large-v2.yaml` with KL and anti-hacking validation + deterministic `scripts/rlvr.py --reward mutation-exec-lsp` command builder), `DEFAULT_MVP_RLVR_BENCHMARK` (12 clean-license Python + TypeScript coding tasks with `>= 5` assertions each), `build_mvp_rlvr_problem_set()`, `MvpRlvrStubModel`, and `evaluate_mvp_rlvr_gate()` enforcing `pass@1` improvement (`p < alpha`), mutation score non-regression, zero syntax errors, zero hallucinated imports, bounded finite KL, and zero reward hacking.
- [x] 2.2 Register `"src.train.mvp_rlvr"` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify the single hardware seam and LSP isolation guard:
  `.venv/bin/python -m pytest tests/test_import_guard.py`

## 3. Single RLVR Driver Wiring & MVP CLI
- [x] 3.1 Extend `scripts/rlvr.py` with `--reward mutation-exec-lsp`, composite verifier flags (`--mutation-gamma`, `--mutation-max-mutants`, `--exec-timeout-s`, `--exec-memory-mb`, `--diag-clean-bonus`, `--require-lsp-oracle/--no-require-lsp-oracle`), optional `--seq-len`/`--rope-base` overrides via `src.train.mvp_rlvr.apply_rlvr_config_overrides()`, pre-load toolchain/flag preflight, `allowed_imports` forwarding, and mutation/diagnostic telemetry logging.
- [x] 3.2 Create `scripts/mvp_rlvr.py` (`plan`, `build-prompts`, `verify`) importing exclusively from `src.*` (zero `from scripts.*` imports), supporting `--stub-model`, fault-injection modes, `--real-python-exec`, `--json-out`, and `--strict`.
- [x] 3.3 Add unit, CLI, fault-injection, and backend-guarded (`importlib.util.find_spec`) E2E tests in `tests/test_mvp_rlvr.py` and run:
  `.venv/bin/python -m pytest tests/test_mvp_rlvr.py tests/test_execution_verifier.py tests/test_poc_rlvr.py`

## 4. Living Documentation & Final Verification
- [x] 4.1 Update `docs/design/11-post-training.md` (add MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward `#434` section), `docs/feature-matrix.md` (add `POST-9` row for `#434`), and `docs/test-plan.md` (add `POST-9` row for `#434`) in the same commit.
- [x] 4.2 Run CLI smoke checks and full targeted test suite + seam guard:
  `.venv/bin/python scripts/mvp_rlvr.py plan --config config/code-large-v2.yaml`
  `.venv/bin/python scripts/mvp_rlvr.py verify --stub-model --byte-fallback --strict`
  `.venv/bin/python -m pytest tests/test_mvp_rlvr.py tests/test_import_guard.py tests/test_execution_verifier.py tests/test_poc_rlvr.py`
