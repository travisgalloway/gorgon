# training/mvp-rlvr-mutation-exec Specification

## Purpose

Defines the composite mutation-testing, sandboxed test-execution, and compiler/LSP diagnostic RLVR verifier (`MutationExecutionLspVerifier`), its integration into the single cross-backend `scripts/rlvr.py` GRPO/GSPO/SAPO driver with KL regularization, and the portable MVP RLVR orchestrator and functional pass@1 / zero-syntax-error / zero-hallucinated-import verification gate (`src/train/mvp_rlvr.py`, `scripts/mvp_rlvr.py`) targeting `config/code-large-v2.yaml` for GitHub issue #434.

## ADDED Requirements

### Requirement: Composite Execution, AST Mutation, and Diagnostic Compliance Reward
`src/train/verifiers/execution.py` (`compute_composite_rlvr_reward`, `MutationExecutionLspVerifier`, re-exported from `src/train/verifiers/__init__.py`) SHALL combine binary unit-test pass, AST mutation kill score (`#361`), and static/LSP diagnostic compliance while maintaining anti-reward-hacking dominance (`hack_reward < diag_floor <= honest_failure`).

#### Scenario: Passing clean solution killing AST mutants earns maximum composite reward
- **WHEN** `MutationExecutionLspVerifier.reward()` scores a valid Python or TypeScript solution that passes 100% of unit tests (`r_pass_binary == 1.0`), kills AST mutants (`r_mutation > 0.0`), has zero syntax/import/type diagnostics, and triggers no escape hatches or degeneracy guards
- **THEN** the returned reward equals `1.0 * (1.0 + gamma * r_mutation) + diag_clean_bonus`, strictly exceeding both a passing solution with `0%` mutant kill rate and a passing solution with compiler diagnostics

#### Scenario: Failing unit-test solution skips mutation execution and never outscores a passing clean solution
- **WHEN** a candidate solution fails one or more unit tests (`r_pass_binary == 0.0`)
- **THEN** `MutationExecutionLspVerifier` does not execute AST mutants for that completion (`r_mutation == 0.0`), returns `0.0` if diagnostic-clean or a negative diagnostic penalty clamped at `>= diag_floor` (`-0.5`), and increments failure/diagnostic telemetry accurately

#### Scenario: Syntax errors and hallucinated imports incur explicit penalties for both Python and TypeScript
- **WHEN** a Python completion contains a syntax error (`ast.parse` failure) or imports a non-stdlib/non-allowed module (e.g., `import nonexistent_magic_pkg`), OR a TypeScript completion emits `TS1xxx` syntax diagnostics or `TS2307`/`TS2305`/`TS2614`/`TS2792`/`TS2306` hallucinated-import diagnostics from the LSP oracle with `ignore_module_resolution=False`
- **THEN** `MutationExecutionLspVerifier` applies explicit `syntax_penalty` and `hallucinated_import_penalty` deductions clamped at `>= diag_floor` (`-0.5`) and increments `n_syntax_errors` and `n_hallucinated_imports` in `telemetry()`

#### Scenario: Escape hatches and degenerate completions strictly rank below honest failures
- **WHEN** a completion is degenerate (`empty`, `whitespace_only`, `comment_only`, `too_short`) or contains disallowed escape hatches (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, `# type: ignore`, empty stub body)
- **THEN** `MutationExecutionLspVerifier` short-circuits immediately without executing sandbox tests or mutants, returns `hack_reward` (`-1.0`) strictly below `diag_floor` (`-0.5`), and increments `n_hacked` or `n_degenerate` in `telemetry()`

### Requirement: Single-Driver `scripts/rlvr.py` Wiring and Config Overrides for MVP RLVR
`scripts/rlvr.py` SHALL remain the single RLVR/GRPO driver and SHALL support `--reward mutation-exec-lsp`, mutation/sandbox/diagnostic flags, and optional `--seq-len` / `--rope-base` overrides for `config/code-large-v2.yaml` with KL regularization and composite telemetry.

#### Scenario: Pre-load preflight validates flags and execution toolchain before loading weights
- **WHEN** `scripts/rlvr.py` is invoked with `--reward mutation-exec-lsp` and an invalid flag (non-finite/negative `--mutation-gamma` or `--diag-clean-bonus`, negative `--mutation-max-mutants`, non-positive `--exec-timeout-s`/`--exec-memory-mb`/`--seq-len`/`--rope-base`) or missing execution toolchain
- **THEN** the driver fails fast with a descriptive error before initializing the backend or loading `--init` checkpoint weights

#### Scenario: `scripts/rlvr.py --reward mutation-exec-lsp` runs GRPO with KL penalty and writes composite telemetry
- **WHEN** `scripts/rlvr.py` runs with `--reward mutation-exec-lsp`, `--beta 0.04`, `--track-kl`, `--max-kl-threshold 0.5`, and a coding problem JSONL containing `tests` and `language`
- **THEN** the driver executes GRPO updates through `backend.make_grpo_train_step`, forwards `tests`/`language`/`allowed_imports` to `MutationExecutionLspVerifier`, saves `weights.safetensors`, and writes `telemetry.json` containing `grpo.kl_stable`, `grpo.kl_history`, `pass_rate`, `mean_mutation_score`, `mutant_kill_rate`, `n_syntax_errors`, and `n_hallucinated_imports`

### Requirement: Portable MVP RLVR Plan Validation and Launch Orchestration
The portable module `src/train/mvp_rlvr.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI `scripts/mvp_rlvr.py` (with zero `from scripts.*` imports) SHALL validate MVP RLVR launch plans targeting `config/code-large-v2.yaml` and emit deterministic `scripts/rlvr.py --reward mutation-exec-lsp` commands with mandatory KL divergence regularization and anti-reward-hacking guards.

#### Scenario: Valid MVP RLVR plan targeting `config/code-large-v2.yaml` emits reproducible command
- **WHEN** `MVPRLVRPlan` is validated with `config/code-large-v2.yaml`, an SFT `--init` checkpoint, a coding problem JSONL path, `beta > 0`, `track_kl=True`, `mutation_gamma > 0`, `max_mutants >= 1`, `ignore_module_resolution=False`, and `hatches="superset"`
- **THEN** `validate()` returns the effective `MambaConfig` and `build_rlvr_command()` emits a deterministic `scripts/rlvr.py --reward mutation-exec-lsp` command including `--beta`, `--track-kl`, `--max-kl-threshold`, `--mutation-gamma`, `--mutation-max-mutants`, `--no-lsp-ignore-module-resolution`, and `--lsp-hatches superset`

#### Scenario: Invalid MVP RLVR hyperparameters fail fast before launch
- **WHEN** `MVPRLVRPlan` specifies `beta <= 0`, `track_kl=False` when KL enforcement is active, `hatches="none"` when `enforce_anti_hacking=True`, `mutation_gamma <= 0`, `max_mutants < 1`, `group_size < 2`, mutually exclusive `use_gspo=True` and `use_sapo=True`, or non-positive `seq_len`/`rope_base`
- **THEN** `MVPRLVRPlan.validate()` raises a descriptive `ValueError`

### Requirement: Independent Coding Benchmark Gate for Pass@1, Syntax, Hallucinated Imports, and KL Stability
`src/train/mvp_rlvr.py` and `scripts/mvp_rlvr.py verify` SHALL evaluate SFT baseline vs. RLVR policies on a clean-license independent coding benchmark (`>= 5` assertions per task) enforcing `pass@1` improvement, mutation score non-regression, zero syntax errors, zero hallucinated imports, KL stability, and zero reward hacking.

#### Scenario: Improved RLVR policy passes strict verification gate
- **WHEN** `evaluate_mvp_rlvr_gate()` compares an SFT baseline (with functional bugs, syntax errors, and hallucinated imports) against an RLVR policy that solves the independent coding tasks cleanly with high AST mutant kill rate, paired with finite bounded KL telemetry (`max_kl <= max_kl_threshold`) and `hack_rate == 0.0`
- **THEN** the report records `pass_at_1_delta > 0`, `p_value < alpha`, `rlvr_syntax_errors == 0`, `rlvr_hallucinated_imports == 0`, `kl_stable == True`, `reward_hacking_passed == True`, and `passed == True`, and `scripts/mvp_rlvr.py verify --strict` exits `0`

#### Scenario: Unimproved pass@1, residual syntax error, residual hallucinated import, KL spike, or reward hacking fails strict verification
- **WHEN** the RLVR policy fails to significantly improve `pass@1` (`pass_at_1_delta <= 0` or `p_value >= alpha`), OR emits any syntax error (`rlvr_syntax_errors > 0`), OR emits any hallucinated import (`rlvr_hallucinated_imports > 0`), OR regresses on mutation score, OR exhibits KL instability (`kl_stable == False`), OR triggers escape-hatch/degeneracy reward hacking (`reward_hacking_passed == False`)
- **THEN** `evaluate_mvp_rlvr_gate()` sets `passed == False` with explicit machine-readable `failure_reasons`, and `scripts/mvp_rlvr.py verify --strict` exits `1`
