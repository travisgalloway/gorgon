# Proposal: Wire Blast-Radius Verifier Reward into GRPO/RLVR Driver

## Why

`BlastRadiusVerifier` (`src/train/verifiers/repository_context.py`, introduced in #345) computes compiler-grounded precision, recall, and F1 rewards for repository-scale call-site impact prediction, but it is currently only reachable from offline evaluation (`src/eval/code_suite.py::evaluate_blast_radius`). Meanwhile, `scripts/rlvr.py` exposes ~50 `--reward` choices covering every sibling verifier family from #342 to #348, leaving POST-3 incomplete for blast-radius RLVR training (#439).

## What Changes

- Add `--reward blast-radius` (plus optional `--blast-radius-toolchain {auto,tsc,pyright}` and `--blast-radius-timeout-s`) to `scripts/rlvr.py`.
- Add `resolve_blast_radius_toolchain(toolchain="auto")` in `src/train/verifiers/repository_context.py` (and re-export `BlastRadiusVerifier` and `resolve_blast_radius_toolchain` from `src/train/verifiers/__init__.py`) so `scripts/rlvr.py` performs a fast toolchain preflight before any backend initialization or checkpoint load, exiting nonzero with a clear message naming `tsc` / `pyright` when absent.
- Forward blast-radius problem fields (`repo`, `mutated_file`, `mutated_content`, `ground_truth`) through `extra_kwargs` in `scripts/rlvr.py`, and handle empty `reference=""` fallthrough and timeout exceptions cleanly in `BlastRadiusVerifier.evaluate` without changing core precision/recall/F1 scoring.
- Add dedicated unit and E2E tests in `tests/test_rlvr_blast_radius.py` covering preflight failure before checkpoint load, precision/recall-derived rewards + GRPO group advantages on a fixture repo, all three #439 edge cases (empty prediction list, out-of-repo file prediction, toolchain timeout), and a backend-guarded `scripts/rlvr.py` E2E run.
- Update `docs/design/11-post-training.md` (#345 section), `docs/feature-matrix.md` (POST-3), and `docs/test-plan.md` (POST-3).

## Explicit Scope

- **In scope**:
  - `--reward blast-radius` CLI wiring, optional `--blast-radius-toolchain` / `--blast-radius-timeout-s` flags, and pre-load toolchain preflight in `scripts/rlvr.py`.
  - `resolve_blast_radius_toolchain()` helper and minimal call-path hardening (empty `reference=""` fallthrough to `repo`/`mutated_file`/`mutated_content`, timeout guard in `BlastRadiusVerifier.evaluate`) in `src/train/verifiers/repository_context.py`.
  - Unit and backend-guarded E2E tests in `tests/test_rlvr_blast_radius.py`.
  - Living documentation updates (`docs/design/11-post-training.md`, `docs/feature-matrix.md`, `docs/test-plan.md`).
- **Non-goals (Out of scope)**:
  - Changing `BlastRadiusVerifier`'s precision/recall/F1 scoring formula or anti-Goodhart escape-hatch rules.
  - Adding new benchmark blast-radius fixtures or corpora beyond what `tests/test_rlvr_blast_radius.py` requires.
  - Modifying the Rust harness (`harness/`) or live inference paths (`src/serve/`, `src/runtime/`).

## Capabilities

### New Capabilities

- `training/rlvr-blast-radius-reward`: CLI wiring, pre-load compiler toolchain preflight, GRPO reward/advantage integration, and edge-case resilience for `BlastRadiusVerifier` in `scripts/rlvr.py`.

### Modified Capabilities

- None.

## Affected Issues & Impact

- **GitHub issues**: Closes #439 (builds on #345, POST-3).
- **Affected code**: `scripts/rlvr.py`, `src/train/verifiers/repository_context.py`, `src/train/verifiers/__init__.py`, `tests/test_rlvr_blast_radius.py`, `docs/design/11-post-training.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Architectural invariants**: Preserves the single hardware seam (`tests/test_import_guard.py`) and strict `src.lsp` isolation from `src.serve.*` / `src.runtime.*`.
