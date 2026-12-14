# Proposal: MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward

- **GitHub Issue**: `#434` (`[MVP Post-Train] Large-scale RLVR with mutation testing & execution verifier reward`)
- **Depends On**: `#361` (mutation testing engine & sandboxed execution verifier), `#425` (compiler-guided TS LSP RLVR & KL-stability telemetry), `#433` (MVP 32k scaled SFT checkpoint & `config/code-large-v2.yaml`)

## Why

Phase 3 (`#433`) scales Gorgon's MVP backbone (`config/code-large-v2.yaml`, ~4.84B total / ~1.14B active paired `[Mixer + MoE]` with Engram memory) through 32k dual-mode SFT, establishing ChatML, reasoning-trace, and tool-calling adherence. However, SFT alone does not optimize for **functional correctness under execution**, **regression resilience against subtle semantic bugs**, or **zero syntax and hallucinated-import defects** on unseen coding tasks.

Existing components already exist separately in the repository:
- `src/train/verifiers/mutations.py` and `src/train/verifiers/execution.py` (`#361`) provide deterministic AST mutation operators (`InvertConditionals`, `AlterArithmetic`, `ModifyBoundaryConstants`) and sandboxed `pytest` / `node:test` execution.
- `src/train/verifiers/core.py` (`LspVerifier`, `#230` / `#425`) and `src/lsp/diagnostics.py` provide compiler-guided diagnostic classification (syntax `TS1xxx`, hallucinated imports `TS2307`/`TS2305`/`TS2614`/`TS2792`/`TS2306`, symbol resolution) and anti-reward-hacking dominance.
- `scripts/rlvr.py` provides the single cross-backend (`mlx`/`cuda`) GRPO/GSPO/SAPO/R3/DAPO RLVR driver with KL divergence tracking (`--beta`, `--track-kl`, `--max-kl-threshold`).

What is missing for `#434` is:
1. A **composite verifier** (`MutationExecutionLspVerifier`) that fuses binary test-suite execution pass, AST mutation kill score, and static/LSP diagnostic compliance (eliminating syntax errors and hallucinated imports) under strict anti-reward-hacking dominance.
2. **Single-driver wiring** in `scripts/rlvr.py` (`--reward mutation-exec-lsp`, mutation/sandbox/diagnostic flags, and optional `--seq-len`/`--rope-base` overrides for `config/code-large-v2.yaml`) with zero duplicate GRPO trainers.
3. A **portable MVP RLVR orchestrator and verification gate** (`src/train/mvp_rlvr.py` + `scripts/mvp_rlvr.py`) targeting `config/code-large-v2.yaml` that validates KL-regularized launch plans, builds a clean-license independent coding benchmark battery (`>= 5` assertions per task), and strictly gates functional `pass@1` improvement, AST mutation score non-regression, zero syntax errors, zero hallucinated imports, KL stability, and zero reward hacking.

## What Changes

### In Scope
1. **Composite Mutation + Execution + LSP Diagnostic Verifier (`src/train/verifiers/execution.py`, `src/train/verifiers/__init__.py`)**:
   - Add `compute_composite_rlvr_reward()` and `MutationExecutionLspVerifier` combining:
     1. Binary unit test execution pass (`r_pass_binary` in `{0.0, 1.0}`) via `SandboxedCodeVerifier` (`pytest` / `node:test`, 256 MB memory limit, 2s timeout, restricted syscalls).
     2. AST mutation kill score (`r_mutation` in `[0.0, 1.0]`) via `MutationEngine` (#361), evaluated fail-fast only when `r_pass_binary == 1.0`, yielding `r_exec_mut = r_pass_binary * (1.0 + gamma * r_mutation)`.
     3. Diagnostic error absence (`r_diag`): TypeScript LSP oracle (`ignore_module_resolution=False`) for TS completions and deterministic Python `ast.parse` + stdlib/allowed-import grounding for Python completions, awarding `+diag_clean_bonus` on clean passing code and penalizing syntax errors and hallucinated imports (clamped at `diag_floor = -0.5`), strictly above the anti-reward-hacking/degeneracy floor (`hack_reward = -1.0`).
   - Aggregate unified telemetry (`n_samples`, `n_pass`, `pass_rate`, `mean_mutation_score`, `mutant_kill_rate`, `n_syntax_errors`, `n_hallucinated_imports`, `n_zero_diag_clean`, `clean_rate`, `hack_rate`, `degenerate_rate`, `wall_s`).
2. **Single RLVR Driver Extension (`scripts/rlvr.py`)**:
   - Wire `--reward mutation-exec-lsp` into `scripts/rlvr.py` with pre-load toolchain/flag preflight and CLI parameters (`--mutation-gamma`, `--mutation-max-mutants`, `--exec-timeout-s`, `--exec-memory-mb`, `--diag-clean-bonus`, `--require-lsp-oracle/--no-require-lsp-oracle`, plus optional `--seq-len` and `--rope-base` config overrides matching `scripts/sft.py`).
   - Forward per-problem `allowed_imports` into `extra_kwargs` and log pass rate, mutation kill rate, syntax errors, and hallucinated imports in step output and `telemetry.json`.
3. **Portable MVP RLVR Orchestrator & Verification Gate (`src/train/mvp_rlvr.py`, `scripts/mvp_rlvr.py`)**:
   - `MVPRLVRPlan`: validates MVP RLVR plans targeting `config/code-large-v2.yaml` with mandatory KL penalty (`beta > 0`, `track_kl=True`, `max_kl_threshold > 0`), anti-hacking (`hatches != "none"`), `ignore_module_resolution=False`, positive `mutation_gamma` and `max_mutants`, and emits deterministic `scripts/rlvr.py --reward mutation-exec-lsp ...` commands.
   - `DEFAULT_MVP_RLVR_BENCHMARK` + `build_mvp_rlvr_problem_set()`: clean-license (CC0/hand-authored) independent coding tasks across Python and TypeScript with `>= 5` assertions per task covering functional logic, boundary/arithmetic mutant killing, syntax validity, and import grounding.
   - `evaluate_mvp_rlvr_gate()`: compares SFT baseline vs. RLVR policy on the independent coding benchmark battery, verifying statistically significant functional `pass@1` improvement (`pass_at_1_delta > 0`, paired permutation `p_value < alpha`, seeded 95% paired bootstrap CI), mutation score non-regression, zero residual syntax errors (`rlvr_syntax_errors == 0`), zero residual hallucinated imports (`rlvr_hallucinated_imports == 0`), finite bounded KL (`kl_stable == True`), and zero reward hacking (`reward_hacking_passed == True`).
   - `MvpRlvrStubModel` + `scripts/mvp_rlvr.py` (`plan`, `build-prompts`, `verify --strict`) for hermetic offline CI verification.
4. **Seam Guard, Tests, and Living Docs**:
   - Register `src.train.mvp_rlvr` in `tests/test_import_guard.py::PORTABLE_MODULES`.
   - Add `tests/test_mvp_rlvr.py` covering composite reward math, real Python pytest + AST mutation execution, plan validation, verification gate pass/fail fault-injection cases, CLI subcommands, and a backend-guarded (`find_spec`) E2E `scripts/rlvr.py --reward mutation-exec-lsp` smoke test.
   - Update `docs/design/11-post-training.md`, `docs/feature-matrix.md` (`POST-9`), and `docs/test-plan.md` (`POST-9`) in the same commit.

### Non-Goals
- No duplicate RLVR/GRPO training loop or duplicate `config/code-large-v2.yaml` file.
- No live LSP (`src/lsp/`) imports in `src/serve/`, `src/runtime/`, or the Rust `harness/`.
- No multi-day live GPU training execution inside CI (verified via hermetic stubs, real local sandboxed Python pytest + mutation execution, and backend-guarded E2E smoke tests).
- No Claude-generated text in any prompt or benchmark fixture.

## Impact

- **Modified**: `src/train/verifiers/execution.py`, `src/train/verifiers/__init__.py`, `scripts/rlvr.py`, `tests/test_import_guard.py`, `docs/design/11-post-training.md`, `docs/feature-matrix.md`, `docs/test-plan.md`
- **Created**: `src/train/mvp_rlvr.py`, `scripts/mvp_rlvr.py`, `tests/test_mvp_rlvr.py`
- **Hard Boundaries Preserved**: Single hardware seam (`tests/test_import_guard.py`), LSP strictly confined to Python RLVR, clean-license data only, no `from scripts.*` imports in CLI scripts.
