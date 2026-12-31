# Tasks

## 1. Zero-Unsafe `CollectiveBackend`, `CubeNcclBackend`, and Static `BucketPlan` (`Cargo.toml`, `dist.rs`)

- [x] 1.1 Enable `"burn/distributed"` and optional `burn-backend` under the `cuda` feature in `harness/crates/gorgon-train/Cargo.toml`, and implement `CommReduceOp`, `CollectiveBackend<B>`, `LocalHostBackend`, `CubeNcclBackend` (`#[cfg(feature = "cuda")]`), `BucketPlan::from_model`, and `all_reduce_grads_bucketed` (with optional synchronized stage timing) in `harness/crates/gorgon-train/src/dist.rs`; verify with `(cd harness && cargo test -p gorgon-train dist::tests::)`.

## 2. Unified Training Step in `optim.rs` & DDP Delegation (`optim.rs`, `dist.rs`)

- [x] 2.1 Extend `optim.rs::train_step_active_accum_with_mtp` (via `train_step_active_unified`) to accept `comm: Option<&dyn CollectiveBackend<B::InnerBackend>>`, `bucket_plan: Option<&BucketPlan>`, and optional stage timing (`sync_stages: bool`), packing `[loss_sum, layer_0..L-1 loads]` into one deferred `all_reduce_host_f32` call after optimizer enqueue, and delegate `dist.rs::ddp_train_step` through it; verify existing and new DDP parity tests (including hybrid 3D MoE 2-rank DDP vs 1-rank `grad_accum=2`) pass with `(cd harness && cargo test -p gorgon-train dist::tests:: && cargo test -p gorgon-train optim::tests::)`.

## 3. 2×GPU DDP Benchmark Harness & CLI (`bench.rs`, `main.rs`)

- [x] 3.1 Implement `DdpBenchConfig`, `DdpBenchReport` (`Serialize`/`Deserialize`), `CommBackendChoice`, and `run_ddp_benchmark` (with synchronized stage breakdown, `p50`/`p95` step latency, `algbw_gbps`/`busbw_gbps`, `--verify-parity`, and `--json-out`) in `harness/crates/gorgon-train/src/bench.rs`, and wire the new CLI flags (`--world-size`, `--grad-accum`, `--comm-backend`, `--bucket-mb`, `--verify-parity`, `--json-out`) in `harness/crates/gorgon-train/src/main.rs`; verify with `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo clippy -p gorgon-train --features metal --all-targets -- -D warnings && cargo test -p gorgon-train --features metal)`.

## Workflow follow-up

- Run Stage 3 adversarial verification and update operator workflow docs (`docs/usage.md`).
- Run `/code-review` and remediate all findings.
- Sync delta specs to `openspec/specs/` and archive the change.
