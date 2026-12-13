# Proposal: RLCSF-Style Content-Hashed Diagnostic-Delta Process Rewards for `src/lsp/` RLVR Verifier (#497)

## Why

Gorgon's existing `LspVerifier` (`src/train/verifiers/core.py`) computes single-shot, final-state diagnostic cleanliness rewards over a single completion artifact (`prompt + completion`). In multi-step coding RLVR rollouts, final-state-only static scoring has three concrete limitations:

1. **No step-level credit assignment:** Intermediate edits that resolve type errors or introduce regressions receive no localized signal, and repeated identical states re-invoke expensive LSP/compiler checks without content-addressed deduplication.
2. **Incomplete anti-reward-hacking coverage on edit steps:** Existing single-turn guards catch empty completions and lexical escape hatches (`@ts-ignore`, `as any`), but multi-step edit rollouts can still game diagnostic counts by deleting failing functions, commenting out broken blocks, or gutting code bodies so diagnostic counts drop to zero.
3. **Train/inference diagnostic modality mismatch:** Live user-facing inference and the planned cross-platform Rust harness (`gorgon-agent`, `docs/design/20-cross-platform-rust-harness.md`) strictly forbid live LSP coupling (`AGENTS.md` hard boundary). RLVR rollouts must therefore align the model's observed diagnostics with standard CLI compiler/linter outputs returned via `execute_bash` (`tsc --noEmit`, `cargo check`, `pytest`, `ruff check`) while keeping `src/lsp/` strictly isolated to Python/Linux RLVR reward verification.

Inspired by RLCSF / Lanser-CLI (`arXiv:2510.22907`), this change upgrades `src/lsp/` and `LspVerifier` with deterministic, content-hashed diagnostic snapshots, bounded step-level diagnostic-delta process rewards with structural anti-reward-hacking guards, and unified CLI compiler diagnostic parsing for `execute_bash` rollouts.

## Scope

Affected GitHub Issue: **#497** (`[RLVR / P1] Upgrade src/lsp/ RLVR verifier with RLCSF-style content-hashed diagnostic-delta process rewards (arXiv:2510.22907)`).

1. **Content-Hashed Diagnostic Snapshots (`src/lsp/process_reward.py`):**
   - Canonical `DiagnosticEntry` and `DiagnosticSnapshot` data structures with deterministic SHA-256 `content_hash` (normalized source text or multi-file map), `diagnostics_hash` (canonically sorted diagnostics), and `bundle_hash`.
   - Severity histograms (`error_count`, `warning_count`, `info_count`, `hint_count`), diagnostic code counts, active source provenance, JSON serialization, and a bounded deterministic `SnapshotCache` keyed by `(content_hash, active_sources)`.
2. **Shaped Step-Level Process Rewards & Anti-Reward-Hacking Guards (`src/lsp/process_reward.py`, `src/train/verifiers/core.py`):**
   - Bounded, deterministic step-level reward function `compute_diagnostic_delta_reward(...)` over before/after `DiagnosticSnapshot` pairs with asymmetric regression penalties (`regress_scale > resolve_scale`), bounded `[-1.0, 1.0]` output, exact `0.0` no-op reward for unchanged content hashes, and clean-resolution bonus.
   - Structural and lexical edit-safety guard (`assess_edit_safety`) rejecting code deletion / failing-function removal (`deleted_symbol`, `deleted_anchor`), excessive code shrinkage, comment-only/degenerate outputs, and newly introduced suppression/stub escape hatches (`@ts-ignore`, `as any`, `empty_body`, `throw_not_implemented`, `# type: ignore`, `# noqa`, `#[allow(...)]`, `todo!()`, `unimplemented!()`). Unsafe edits are clamped to the hard penalty floor (`-1.0`), strictly dominating any diagnostic reduction.
   - Multi-step rollout reward aggregation (`aggregate_rollout_process_rewards`) compatible with `src/train/grpo.py::execution_gated_reward`.
   - Backward-compatible `LspVerifier.step_reward(...)` method and process-reward telemetry counters.
3. **CLI Compiler Diagnostic Alignment (`src/lsp/cli_diagnostics.py`):**
   - Pure parsers normalizing standard CLI outputs from `execute_bash` (`tsc --noEmit`, `cargo check`, `pytest`, `ruff check`) into the same `Diagnostic` / `DiagnosticSnapshot` contract so RLVR rollouts expose raw CLI tool outputs identical to the Rust harness while scoring diagnostic deltas internally.
4. **Strict Isolation & Seam Guards (`tests/test_import_guard.py`, `tests/test_lsp_process_reward.py`):**
   - Register all new portable modules in `tests/test_import_guard.py::PORTABLE_MODULES` (zero `mlx`/`torch`/`bitsandbytes` imports).
   - Add a fresh-subprocess boundary test in `tests/test_import_guard.py` verifying that `src.serve.*`, `src.agent.*`, and `src.runtime.*` never import `src.lsp`.
5. **Living Documentation (`docs/design/12-lsp-in-the-loop.md`, `docs/feature-matrix.md`, `docs/test-plan.md`):**
   - Document the RLCSF diagnostic-delta process reward contract, anti-reward-hacking invariants, CLI alignment, and boundary guarantees.

## Non-Goals

- **No live LSP in user-facing inference or the Rust harness:** `src/lsp/` remains strictly isolated to Python/Linux RLVR verification. No changes to `src/serve/`, `src/agent/`, or `harness/` to call `src/lsp/`.
- **No changes to GPU/MLX training step kernels or GRPO/GSPO/SAPO math:** `src/train/grpo.py` and backend training steps remain untouched; process rewards compose cleanly with `execution_gated_reward`.
- **No external binary requirements in CI:** All snapshot hashing, delta scoring, edit-safety guards, and CLI output parsers are pure Python/stdlib and unit-tested without requiring live `tsserver`, `tsc`, `cargo`, `opengrep`, or `ruff` binaries.
- **No breaking changes to `LspVerifier.reward(...)`:** Existing single-turn RLVR drivers (`scripts/rlvr.py`, `scripts/cache_critic_features.py`) continue to work unchanged.

## Capabilities

### New Capabilities

- `lsp-rlvr-process-rewards`: Deterministic content-hashed diagnostic snapshots, bounded step-level diagnostic-delta process rewards with anti-reward-hacking edit-safety guards, CLI compiler diagnostic alignment for `execute_bash` rollouts, and strict RLVR-only isolation verification.

### Modified Capabilities

- `portable-seam-hygiene`: Extends import-guard coverage to enforce both the hardware seam (new `src/lsp/` modules import zero `mlx`/`torch`/`bitsandbytes`) and the LSP isolation boundary (`src.serve.*`, `src.agent.*`, `src.runtime.*` never import `src.lsp`).
