# training/poc-rlvr-ts-lsp Specification

## Purpose

Defines compiler-guided TypeScript LSP verifiable reward shaping (binary, graded, and hybrid modes with explicit syntax, hallucinated-import, and symbol-resolution penalties), cross-backend `scripts/rlvr.py` GRPO/GSPO/SAPO KL-stability telemetry, and the portable POC RLVR orchestrator and statistical held-out diagnostic-reduction verification gate for GitHub issue #425.

## ADDED Requirements

### Requirement: Canonical TypeScript Diagnostic Taxonomy for RLVR
`src/lsp/diagnostics.py` SHALL expose pure stdlib TypeScript diagnostic classifiers (`is_syntax_diagnostic`, `HALLUCINATED_IMPORT_CODES`, `SYMBOL_RESOLUTION_CODES`, and `classify_ts_diagnostic`) without altering `MODULE_RESOLUTION_CODES`.

#### Scenario: Syntax, hallucinated-import, and symbol-resolution codes classify deterministically
- **WHEN** `classify_ts_diagnostic` receives diagnostics with codes `TS1005`, `TS2307`, `TS2305`, `TS2304`, `TS2339`, `TS2552`, and `TS2322`
- **THEN** `TS1005` classifies as `"syntax"`, `TS2307` and `TS2305` classify as `"hallucinated_import"`, `TS2304`/`TS2339`/`TS2552` classify as `"symbol_resolution"`, and `TS2322` classifies as `"type_or_other"`

#### Scenario: Unused-local lint code TS6133 is not misclassified as a hallucinated import
- **WHEN** `classify_ts_diagnostic` receives `TS6133`
- **THEN** it is NOT classified as `"hallucinated_import"` (preserving distinction from `MODULE_RESOLUTION_CODES`)

### Requirement: Binary, Graded, and Hybrid TypeScript LSP Verifier Rewards
`src/train/verifiers/core.py` (`diagnostics_to_reward` and `LspVerifier`) SHALL support `reward_mode` in `{"graded", "binary", "hybrid"}` (default `"graded"` for backward compatibility), providing a zero-diagnostics clean reward, explicit syntax penalties, and explicit hallucinated-import and symbol-resolution penalties while strictly maintaining anti-reward-hacking dominance (`diag_floor > hack_reward == degenerate_reward`) and reporting per-category telemetry counters.

#### Scenario: Zero-diagnostics clean completion earns maximum reward across all modes
- **WHEN** `diagnostics_to_reward` is called with zero diagnostics and `hacked=False, degenerate=False` under `reward_mode="binary"`, `"graded"`, or `"hybrid"`
- **THEN** the returned reward equals `base_clean` (`+1.0`)

#### Scenario: Binary mode distinguishes clean vs syntax-error vs non-syntax-error completions
- **WHEN** `diagnostics_to_reward` runs with `reward_mode="binary"` on a completion with zero diagnostics, a completion with a non-syntax type error (`TS2322`), and a completion with a syntax error (`TS1005`)
- **THEN** zero diagnostics returns `+1.0`, a non-syntax error returns `0.0` (or `binary_fail_reward`), and a syntax error applies the syntax penalty strictly below `0.0` yet strictly above `hack_reward` (`-1.0`)

#### Scenario: Hybrid and graded modes penalize syntax, hallucinated imports, and symbol-resolution errors more heavily than generic errors
- **WHEN** `LspVerifier` is configured with `ignore_module_resolution=False`, `reward_mode="hybrid"`, and explicit `syntax_penalty`, `hallucinated_import_penalty`, and `symbol_resolution_penalty` weights
- **THEN** completions with `TS1005` (syntax), `TS2307`/`TS2305` (hallucinated import), or `TS2304`/`TS2339` (symbol resolution) score strictly lower than an equivalent single generic warning/error, stay clamped at `>= diag_floor` (`-0.5`), and increment `n_syntax_errors`, `n_hallucinated_imports`, and `n_symbol_errors` in `LspVerifier.telemetry()`

#### Scenario: Escape hatches and degenerate completions strictly rank below honest compiler errors in every mode
- **WHEN** a completion triggers any active escape hatch (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, empty body) or degeneracy guard (`empty`, `whitespace_only`, `comment_only`, `too_short`)
- **THEN** `diagnostics_to_reward` returns `min(hack_reward, degenerate_reward)` (`-1.0`) strictly below `diag_floor` (`-0.5`) regardless of `reward_mode` or diagnostic count

### Requirement: Cross-Backend `scripts/rlvr.py` TypeScript LSP Wiring and KL-Stability Telemetry
`scripts/rlvr.py` SHALL support `--backend {auto,mlx,cuda}`, `--tokenizer m12`, `--lsp-reward-mode {graded,binary,hybrid}`, `--lsp-syntax-penalty`, `--lsp-hallucinated-import-penalty`, `--lsp-symbol-resolution-penalty`, and `--max-kl-threshold`, and SHALL record per-step KL history and KL-stability telemetry (`kl_history`, `max_kl`, `kl_spike_count`, `kl_stable`, `kl_threshold`) in `telemetry.json` without introducing a duplicate RLVR trainer.

#### Scenario: `scripts/rlvr.py` runs GRPO with `--reward lsp` and KL tracking on either backend
- **WHEN** `scripts/rlvr.py` is invoked with `--backend auto`, `--reward lsp`, `--no-lsp-ignore-module-resolution`, `--lsp-reward-mode hybrid`, `--beta 0.04`, `--track-kl`, and `--max-kl-threshold 0.5`
- **THEN** the driver executes GRPO updates through `backend.make_grpo_train_step` without hardcoding `mlx`, logs per-step KL and LSP category telemetry, and writes `telemetry.json` containing finite `grpo.kl_history`, `grpo.max_kl`, `grpo.kl_stable`, and LSP verifier category counts

### Requirement: Portable POC RLVR Plan Validation and Launch Orchestration
The portable module `src/train/poc_rlvr.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI `scripts/poc_rlvr.py` SHALL validate POC TypeScript RLVR plans targeting `config/code-small-moe.yaml` (or any valid hybrid/MoE YAML config) and emit deterministic `scripts/rlvr.py` launch commands with GRPO/GSPO/SAPO, KL regularization (`beta > 0`, `--track-kl`), `--reward lsp --oracle ts --no-lsp-ignore-module-resolution`, and `--lsp-hatches superset` enabled.

#### Scenario: Valid Small MoE POC RLVR plan emits reproducible `scripts/rlvr.py` command
- **WHEN** `POCRLVRPlan` is validated with `config/code-small-moe.yaml`, an SFT `--init` checkpoint, a TypeScript problem JSONL path, `beta > 0`, `reward_mode="hybrid"`, and `ignore_module_resolution=False`
- **THEN** validation succeeds and `build_rlvr_command()` returns a reproducible `scripts/rlvr.py` command including `--reward lsp`, `--oracle ts`, `--no-lsp-ignore-module-resolution`, `--lsp-reward-mode hybrid`, `--lsp-hatches superset`, `--beta`, and `--track-kl`

#### Scenario: Invalid RLVR plan parameters fail fast before launch
- **WHEN** `POCRLVRPlan` specifies `beta <= 0`, `group_size < 2`, `steps < 1`, mutually exclusive `use_gspo=True` and `use_sapo=True`, `hatches="none"` when anti-hacking is enforced, or an unsupported `reward_mode`
- **THEN** `POCRLVRPlan.validate()` raises a descriptive `ValueError`

### Requirement: Statistical Held-Out Diagnostic-Reduction and KL-Stability Verification Gate
`src/train/poc_rlvr.py::evaluate_ts_rlvr_gate()` and `scripts/poc_rlvr.py verify` SHALL compare a baseline SFT policy against an RLVR policy on `DEFAULT_TS_HELD_OUT_PROMPTS` via a TypeScript LSP oracle, verifying statistically significant diagnostic reduction (`p_value < alpha` with paired bootstrap 95% CI), non-regression on hallucinated imports and symbol errors, and stable KL without reward hacking.

#### Scenario: Improved RLVR policy with stable KL and zero hacks passes strict verification
- **WHEN** `evaluate_ts_rlvr_gate()` compares an SFT baseline that produces syntax, hallucinated-import, and symbol-resolution errors on the held-out TypeScript prompt battery against an RLVR policy that resolves those errors cleanly, paired with telemetry showing finite bounded KL (`max_kl <= max_kl_threshold`) and `hack_rate == 0.0`
- **THEN** the report records `mean_diag_reduction > 0`, `p_value < 0.05`, `statistically_significant == True`, `kl_stable == True`, `reward_hacking_passed == True`, and `passed == True`, and `scripts/poc_rlvr.py verify --strict` exits `0`

#### Scenario: Unimproved policy or non-significant reduction fails strict verification
- **WHEN** the RLVR policy fails to achieve a statistically significant diagnostic reduction over the SFT baseline (`mean_diag_reduction <= 0` or `p_value >= alpha`)
- **THEN** `evaluate_ts_rlvr_gate()` sets `statistically_significant == False` and `passed == False`, and `scripts/poc_rlvr.py verify --strict` exits `1`

#### Scenario: KL explosion or reward hacking fails strict verification even when diagnostics drop to zero
- **WHEN** the RLVR policy achieves zero diagnostics by emitting `@ts-ignore`/`as any`/empty stubs (`hack_rate > max_hack_rate`) OR the run telemetry exhibits non-finite or excessive KL divergence (`max_kl > max_kl_threshold`)
- **THEN** `evaluate_ts_rlvr_gate()` sets `passed == False` with explicit failure reasons (`reward_hacking_passed == False` or `kl_stable == False`), and `scripts/poc_rlvr.py verify --strict` exits `1`
