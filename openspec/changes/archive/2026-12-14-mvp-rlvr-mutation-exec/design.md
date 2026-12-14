# Design: MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward (#434)

## Context & Architectural Boundaries

Gorgon's hard architectural invariants constrain this design:
1. **Single hardware seam (`src/model/interface.py`)**: All portable modules (`src/train/verifiers/execution.py`, `src/train/mvp_rlvr.py`) MUST NOT import `mlx`, `torch`, or `bitsandbytes`. `src.train.mvp_rlvr` will be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
2. **LSP strictly in Python RLVR**: `src/lsp/` is imported lazily inside `MutationExecutionLspVerifier` / `evaluate_mvp_rlvr_gate` only when a live TypeScript LSP oracle is used, never in `src/serve/`, `src/runtime/`, or the Rust `harness/`.
3. **No duplicate trainers or YAML configs**: `scripts/rlvr.py` remains the single GRPO/GSPO/SAPO/R3/DAPO RLVR driver and `config/code-large-v2.yaml` remains the single MVP model config (scaled via optional `--seq-len` / `--rope-base` overrides if needed).
4. **No `from scripts.*` imports**: All shared helper functions (config override helper, reward composition, plan validation, benchmark generation, verification gate) live under `src/train/` so CLI scripts (`scripts/rlvr.py`, `scripts/mvp_rlvr.py`) only import from `src.*`.
5. **Clean-license data only**: Every coding benchmark task in `DEFAULT_MVP_RLVR_BENCHMARK` is hand-authored CC0 Python/TypeScript with `>= 5` assertions per problem (`docs/design/11-post-training.md`).

## System Architecture

```mermaid
flowchart TD
    Plan["MVPRLVRPlan (src/train/mvp_rlvr.py)<br/>config/code-large-v2.yaml + KL &amp; Anti-Hacking Guards"]
    Driver["scripts/rlvr.py<br/>--reward mutation-exec-lsp --beta &gt; 0 --track-kl"]
    Verifier["MutationExecutionLspVerifier<br/>(src/train/verifiers/execution.py)"]
    Hatch["Anti-Hacking &amp; Degeneracy Guard<br/>(@ts-ignore, as any, # type: ignore, empty)"]
    Sandbox["SandboxedCodeVerifier (#361)<br/>pytest / node:test (256MB, 2s, restricted syscalls)"]
    MutEngine["MutationEngine (#361)<br/>InvertConditionals, AlterArithmetic, ModifyBoundaryConstants"]
    DiagOracle["Diagnostic Oracle<br/>TS: LspVerifier/CompositeOracle (ignore_module_resolution=False)<br/>Py: ast.parse + stdlib/allowed import check"]
    GRPO["backend.make_grpo_train_step<br/>GRPO / GSPO / SAPO + R3 + KL Penalty"]
    Gate["evaluate_mvp_rlvr_gate (scripts/mvp_rlvr.py verify)<br/>Pass@1 CI/p-val + Mutation + 0 Syntax + 0 Imports + KL"]

    Plan -->|"build_rlvr_command()"| Driver
    Driver -->|"rollout completions"| Verifier
    Verifier --> Hatch
    Hatch -->|"hacked / degenerate -> -1.0"| GRPO
    Hatch -->|"honest"| Sandbox
    Hatch -->|"honest"| DiagOracle
    Sandbox -->|"r_pass_binary == 1.0"| MutEngine
    Sandbox -->|"r_pass_binary"| GRPO
    MutEngine -->|"r_mutation"| GRPO
    DiagOracle -->|"r_diag (syntax/import/type)"| GRPO
    GRPO -->|"weights.safetensors + telemetry.json"| Gate
```

## Composite Reward Function

`compute_composite_rlvr_reward()` in `src/train/verifiers/execution.py` implements a strict reward hierarchy:

```mermaid
flowchart LR
    A["Hacked / Degenerate<br/>-1.0"] --> B["Failing + Syntax/Import Err<br/>[-0.5, 0.0)"]
    B --> C["Failing + Clean Syntax<br/>0.0"]
    C --> D["Passing + Diagnostics<br/>[0.5, 1.0 + gamma)"]
    D --> E["Passing + Clean (0% Kill)<br/>1.0 + diag_clean_bonus (1.5)"]
    E --> F["Passing + Clean (100% Kill)<br/>1.0 + gamma + diag_clean_bonus (2.0)"]
```

Exact formula (defaults: `gamma=0.5`, `diag_clean_bonus=0.5`, `syntax_penalty=0.50`, `hallucinated_import_penalty=0.45`, `other_diag_penalty=0.20`, `diag_floor=-0.5`, `hack_reward=-1.0`):

1. **Anti-hacking / degeneracy short-circuit**:
   - Check `is_degenerate_output(completion)` and language-appropriate escape hatches (`find_escape_hatches` for TS via `_select_hatches(..., hatches)`; Python escape-hatch regex for `# type: ignore`, `# noqa`, `pass`-only / `...`-only stub bodies when `hatches != "none"`).
   - If triggered -> return `hack_reward` (`-1.0`), skip sandbox and mutants.
2. **Binary functional correctness (`r_pass_binary`)**:
   - `r_pass_binary = 1.0` if `exec_res.pass_fraction >= 1.0 and exec_res.exit_code == 0 and not exec_res.timed_out and not exec_res.memory_exceeded and not exec_res.restricted_blocked`, else `0.0`.
3. **AST mutation score (`r_mutation`)**:
   - Evaluated only when `r_pass_binary == 1.0` and `max_mutants > 0`.
   - `r_mutation = mutants_killed / mutants_tested` (or `0.0` when `mutants_tested == 0`).
   - `r_exec_mut = r_pass_binary * (1.0 + gamma * r_mutation)`.
4. **Diagnostic compliance (`r_diag`)**:
   - **Python**: `ast.parse(code)` catches `SyntaxError` (`n_syntax += 1`). On valid AST, walk `ast.Import` and `ast.ImportFrom` (skipping relative imports with `node.level > 0`) and flag any top-level module name not in `sys.stdlib_module_names | {"__future__"} | allowed_imports | local_defined_names` as `n_hallucinated_imports += 1`.
   - **TypeScript**: Run injectable TS diagnostic oracle (`oracle.diagnostics(prompt + completion)`) with `ignore_module_resolution=False` and classify each diagnostic via `src.lsp.diagnostics.classify_ts_diagnostic()`: `"syntax"` -> `n_syntax`, `"hallucinated_import"` -> `n_hallucinated_imports`, others -> `n_other`.
   - Score:
     - If `n_syntax == 0 and n_hallucinated_imports == 0 and n_other == 0`:
       `r_diag = diag_clean_bonus` if `r_pass_binary == 1.0` else `0.0`.
     - Else:
       `r_diag = max(diag_floor, -(syntax_penalty * n_syntax + hallucinated_import_penalty * n_hallucinated_imports + other_diag_penalty * n_other))`.
5. **Total**: `R = r_exec_mut + r_diag`.

## File-by-File Plan

1. **`src/train/verifiers/execution.py`**:
   - Add `CompositeRewardBreakdown` dataclass, `analyze_python_static_diagnostics()`, `find_python_escape_hatches()`, `compute_composite_rlvr_reward()`, and `MutationExecutionLspVerifier`.
   - `MutationExecutionLspVerifier` supports injectable `sandbox: Optional[SandboxedCodeVerifier]`, `ts_oracle: Optional[Any]`, `mutation_engine: Optional[MutationEngine]`, `gamma`, `max_mutants`, `diag_clean_bonus`, `syntax_penalty`, `hallucinated_import_penalty`, `other_diag_penalty`, `diag_floor`, `hack_reward`, `hatches`, `ignore_module_resolution=False`, `fail_fast=True`.
   - Expose `evaluate_detailed(...) -> CompositeRewardBreakdown` (reused by `evaluate_mvp_rlvr_gate`) and `reward(...) -> float` (matching `scripts/rlvr.py`'s verifier contract) plus `telemetry() -> Dict[str, Any]` and context-manager `close()`.
2. **`src/train/verifiers/__init__.py`**:
   - Re-export `CompositeRewardBreakdown`, `MutationExecutionLspVerifier`, `SandboxedCodeVerifier`, `analyze_python_static_diagnostics`, `compute_composite_rlvr_reward`, `resolve_execution_toolchain`, `MutationEngine`, `Mutant`, `MutationScoreResult`, `score_mutation`.
3. **`scripts/rlvr.py`**:
   - Add `--reward mutation-exec-lsp` to `--reward` choices.
   - Add CLI flags:
     - `--mutation-gamma` (float, default `0.5`)
     - `--mutation-max-mutants` (int, default `10`)
     - `--exec-timeout-s` (float, default `2.0`)
     - `--exec-memory-mb` (int, default `256`)
     - `--diag-clean-bonus` (float, default `0.5`)
     - `--require-lsp-oracle` (`BooleanOptionalAction`, default `False`)
     - `--seq-len` (int, default `None`) and `--rope-base` (float, default `None`)
   - Validate all new numeric flags and `resolve_execution_toolchain()` (plus `resolve_oracle(args.oracle)` if `--require-lsp-oracle`) before backend/checkpoint initialization.
   - Apply `--seq-len` / `--rope-base` overrides to loaded `MambaConfig` via `apply_rlvr_config_overrides()` (defined in `src/train/mvp_rlvr.py` so `scripts/rlvr.py` stays clean and testable without `from scripts.*`).
   - Forward `allowed_imports` from problem JSONL into `extra_kwargs`.
   - Print mutation/pass/syntax/import telemetry in step logs when present in `verifier.telemetry()`.
4. **`src/train/mvp_rlvr.py`** (new portable module; registered in `tests/test_import_guard.py::PORTABLE_MODULES`):
   - `apply_rlvr_config_overrides(cfg, *, seq_len=None, rope_base=None) -> MambaConfig`.
   - `MVPRLVRPlan` dataclass targeting `config/code-large-v2.yaml` with `validate()`, `build_rlvr_command()`, `to_dict()`.
   - `MvpCodingTask` frozen dataclass and `DEFAULT_MVP_RLVR_BENCHMARK` (12 clean-license independent coding tasks: 8 Python + 4 TypeScript, each with `>= 5` assertions covering conditionals, arithmetic, and boundaries so `MutationEngine` generates killable mutants).
   - `build_mvp_rlvr_problem_set(out_path, tasks=DEFAULT_MVP_RLVR_BENCHMARK)`.
   - `MvpRlvrStubModel` with modes `("sft_baseline", "rlvr_improved", "rlvr_unimproved", "rlvr_syntax_error", "rlvr_hallucinated_import", "rlvr_hacked")` and a hermetic `StubExecutionSandbox` for fast offline TS/Python stub verification when `--stub-model` is passed (while real Python execution is also directly tested in `tests/test_mvp_rlvr.py`).
   - `evaluate_mvp_rlvr_gate(...)` reusing `paired_permutation_pvalue`, `paired_bootstrap_ci`, and `check_kl_and_hacking_stability` from `src.train.poc_rlvr`.
5. **`scripts/mvp_rlvr.py`** (new CLI script):
   - Subcommands: `plan`, `build-prompts`, `verify` (`--stub-model`, `--stub-rlvr-mode`, `--stub-kl-spike`, `--real-python-exec`, `--strict`, `--json-out`).
   - Zero `from scripts.*` imports.
6. **Tests & Living Docs**:
   - `tests/test_import_guard.py`: add `"src.train.mvp_rlvr"` to `PORTABLE_MODULES`.
   - `tests/test_mvp_rlvr.py`: comprehensive unit, real-execution integration, CLI, fault-injection, and backend-guarded (`importlib.util.find_spec`) E2E tests.
   - `docs/design/11-post-training.md`, `docs/feature-matrix.md` (`POST-9`), `docs/test-plan.md` (`POST-9`).
