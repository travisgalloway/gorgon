# Proposal: Add Integration & Engine Test Suites for `gorgon-train` and Burn/CubeCL `gorgon-serve`

- **Audit Finding IDs:** `TRAIN-20`, `HARNESS-9`, `HARNESS-10`
- **Feature Matrix / Test Plan Rows:** `TRAIN-20`, `HARNESS-9`, `HARNESS-10`

## Scope
Close test-coverage gaps on the primary Rust Burn/CubeCL training and serving crates:
1. Add integration tests under `harness/crates/gorgon-train/tests/` covering `inspect`, `smoke`, `train`, `soup`, and checkpoint save/resume exactness.
2. Add unit/integration tests for the untested submodules of `harness/crates/gorgon-serve/src/engine/burn_engine/` (GPU Soft-MTP, `M=16` prefill tiling, opt-in `f16` SSM/KV state, and `<= 1e-4` fp32 parity).
3. Update `docs/test-plan.md` rows `TRAIN-20`, `HARNESS-9`, and `HARNESS-10` with the new test file names.

## Non-Goals
- New Python training tests (Python training harness is deprecated and parity-only).
