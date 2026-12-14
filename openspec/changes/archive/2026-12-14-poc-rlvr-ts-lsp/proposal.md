# Proposal: Compiler-Guided POC RLVR/GRPO with TypeScript LSP Feedback (`#425`)

## Why

Phase 1 (`#424`) established dual-mode Instruction & Code SFT on the Small MoE checkpoint (`config/code-small-moe.yaml`) with strict ChatML / FIM format compliance. To close the POC post-training loop (`#425`), we need verifiable compiler-guided reinforcement learning (RLVR/GRPO) driven by TypeScript LSP diagnostics so the SFT policy measurably reduces compilation errors — specifically syntax errors, hallucinated imports, and unresolved symbol/property references — while preserving stable policy KL divergence and resisting reward hacking.

Note on `gorgon-lsp`: per `docs/design/20-cross-platform-harness.md` and `#467`, the legacy Swift `gorgon-lsp` binary was retired so the shipping Rust harness stays strictly zero-LSP. All LSP verification in Gorgon lives exclusively in Python/Linux RLVR (`src/lsp/` via `CompositeOracle` / `TsLspClient` / `TsServerDirect` / `TscRunner` wrapped by `src/train/verifiers/core.py::LspVerifier`).

## What Changes

1. **Canonical TypeScript Diagnostic Taxonomy (`src/lsp/diagnostics.py`)**
   - Define `HALLUCINATED_IMPORT_CODES` (`TS2307`, `TS2305`, `TS2614`, `TS2792`, `TS2306`), `SYMBOL_RESOLUTION_CODES` (`TS2304`, `TS2552`, `TS2339`, `TS2503`, `TS2551`, `TS2693`, `TS2749`), `is_syntax_diagnostic()` (`TS1xxx`), and `classify_ts_diagnostic()`.
   - Keep `MODULE_RESOLUTION_CODES` backward-compatible for existing `#201`/`#230` callers while allowing RLVR runs to penalize hallucinated imports explicitly (`--no-lsp-ignore-module-resolution`).

2. **Binary, Graded, and Hybrid TypeScript LSP Rewards (`src/train/verifiers/core.py`)**
   - Extend `diagnostics_to_reward()` and `LspVerifier` with `reward_mode` (`"graded"` default for full backward compatibility, `"binary"`, and `"hybrid"`):
     - **Zero-diagnostics reward**: clean completions receive `+1.0` (binary) or `base_clean + clean_bonus` (hybrid, clamped to `<= 1.0`).
     - **Syntax penalty**: explicit higher penalty weight for `TS1xxx` syntax errors (`syntax_penalty`, default `0.50` when enabled).
     - **Hallucinated import & symbol-resolution penalties**: explicit penalty weights for `HALLUCINATED_IMPORT_CODES` (`hallucinated_import_penalty`, default `0.45`) and `SYMBOL_RESOLUTION_CODES` (`symbol_resolution_penalty`, default `0.40`).
     - **Anti-reward-hacking dominance**: `diag_floor` (default `-0.5`) stays strictly above `hack_reward` / `degenerate_reward` (`-1.0`) across all modes so escape hatches (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, empty stubs) and degenerate outputs always rank strictly below honest compiler errors.
   - Extend `LspVerifier.telemetry()` with per-category counts (`n_syntax_errors`, `n_hallucinated_imports`, `n_symbol_errors`, `n_zero_diag_clean`, `clean_rate`, `hack_rate`, `degenerate_rate`).

3. **Cross-Backend `scripts/rlvr.py` Wiring & KL-Stability Telemetry (`scripts/rlvr.py`)**
   - Add `--backend auto|mlx|cuda` and `--tokenizer m12` (matching `config/code-small-moe.yaml`'s 49,152-vocab M12 tokenizer) so `scripts/rlvr.py` runs seamlessly on both Linux CUDA hosts and macOS MLX without duplicating the GRPO trainer.
   - Expose `--lsp-reward-mode {graded,binary,hybrid}`, `--lsp-syntax-penalty`, `--lsp-hallucinated-import-penalty`, `--lsp-symbol-resolution-penalty`, and `--max-kl-threshold`.
   - Record per-step KL history and stability metrics (`kl_history`, `max_kl`, `kl_spike_count`, `kl_stable`, `kl_threshold`) in `telemetry.json`.

4. **Portable POC RLVR Orchestrator & Statistical Verification Gate (`src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`)**
   - Mirror Phase 1's `src/train/poc_sft.py` / `scripts/poc_sft.py` pattern without duplicating the trainer:
     - `POCRLVRPlan`: validates `config/code-small-moe.yaml` (or any valid hybrid/MoE YAML config), SFT `--init` checkpoint, TS problems JSONL, GRPO/GSPO/SAPO + R3 + KL (`beta > 0`, `--track-kl`) + `--reward lsp --oracle ts --no-lsp-ignore-module-resolution --lsp-reward-mode hybrid --lsp-hatches superset`, and emits the deterministic `scripts/rlvr.py` launch command.
     - `DEFAULT_TS_HELD_OUT_PROMPTS` + `build_ts_rlvr_problem_set()`: clean-license held-out TypeScript generation prompt battery covering typed functions, syntax-sensitive constructs, import grounding, and symbol resolution.
     - `evaluate_ts_rlvr_gate()`: compares SFT baseline vs. RLVR policy on the held-out prompt battery, computing per-category diagnostic counts, paired bootstrap 95% CI + exact/Monte-Carlo paired permutation p-value (`p < alpha`, default `0.05`) for statistically significant diagnostic error reduction, plus KL stability (`finite`, `max_kl <= threshold`) and anti-reward-hacking (`hack_rate <= max_hack_rate`, `degenerate_rate <= max_degenerate_rate`) checks.
     - Hermetic `TsRlvrStubModel` + `FakeTsDiagnosticOracle` with fault injection for CI verification.
   - Register `src.train.poc_rlvr` in `tests/test_import_guard.py::PORTABLE_MODULES`.

## Non-Goals

- **No duplicate GRPO trainer**: `scripts/rlvr.py` remains the single RLVR driver.
- **No live inference or Rust harness LSP**: `src/lsp/` stays strictly confined to Python/Linux RLVR training and evaluation (`src/serve/`, `src/agent/`, `harness/` never touch LSP).
- **No live cloud GPU sweep in CI**: multi-hour GPU RLVR runs on the 685M Small MoE checkpoint are validated via `POCRLVRPlan` + hermetic stub/toy-MoE E2E tests in CI; real GPU runs execute on Linux cloud hosts using the emitted command.
- **No Claude-generated training or prompt data**: all curated TypeScript prompts are original clean-license test fixtures.

## Capabilities

### New Capabilities
- `training/poc-rlvr-ts-lsp`: Compiler-guided TypeScript LSP RLVR/GRPO reward shaping (binary/graded/hybrid with syntax, hallucinated-import, and symbol-resolution penalties), cross-backend `scripts/rlvr.py` KL-stability telemetry, and portable POC RLVR orchestration + statistical held-out diagnostic-reduction verification gate (`#425`).

## Impact

- **Affected GitHub Issues**: `#425` (builds on `#230`, `#424`, `#460`, `#488`, `#497`).
- **Modified Files**: `src/lsp/diagnostics.py`, `src/train/verifiers/core.py`, `scripts/rlvr.py`, `tests/test_import_guard.py`, `tests/test_lsp_diagnostics.py`, `tests/test_lsp_verifier.py`, `docs/design/11-post-training.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **New Files**: `src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`, `tests/test_poc_rlvr.py`.
- **Seam & Compatibility**: All new/modified modules above `src/model/interface.py` stay strictly free of top-level `mlx`/`torch` imports; default `LspVerifier()` and `scripts/rlvr.py` arguments remain backward-compatible.
