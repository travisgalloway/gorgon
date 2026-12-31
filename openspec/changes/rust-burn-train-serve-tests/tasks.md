# Tasks: `rust-burn-train-serve-tests`

- [ ] Add `harness/crates/gorgon-train/tests/` integration tests covering toy-config forward/backward step, checkpoint round-trip resume, `soup`, and `smoke` subcommands.
- [ ] Add unit/integration tests for `harness/crates/gorgon-serve/src/engine/burn_engine/` covering `M=16` prefill tiling parity vs `M=1`, GPU Soft-MTP drafting/verification, and opt-in `f16` SSM/KV state.
- [ ] Verify `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.
- [ ] Update `docs/test-plan.md` rows `TRAIN-20`, `HARNESS-9`, `HARNESS-10`.
