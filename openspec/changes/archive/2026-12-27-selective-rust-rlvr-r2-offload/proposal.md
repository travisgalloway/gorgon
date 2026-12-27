# Proposal

## Why

Stage 4 RLVR (GSPO + R3 + AZR/SDPO) spends 70%–85% of GPU wall-clock time on autoregressive rollout generation (`G = 4–16` completions per prompt, up to `16k` tokens), which currently executes token-by-token in Python (`src/serve/generate.py`) despite `harness/crates/gorgon-serve` already implementing the full Gorgon `0.1.0` forward architecture and `PrefixStateCache` in pure Rust/Candle. Simultaneously, Stage 3 spot pretraining and `SIGTERM` emergency flushes rely on synchronous Python `fsspec`/`s3fs`/`boto3` I/O (`src/data/r2_sync.py`, `src/data/r2_shard_stream.py`), leaving R2 bandwidth underutilized during multi-GB checkpoint uploads and shard prefetching.

## What Changes

- **Workstream 1 (`#608`) — `gorgon-serve` RLVR Rollout Offload:**
  - Eliminate per-layer `to_vec2` GPU→CPU syncs in `harness/crates/gorgon-serve/src/engine/moe.rs` and add batched `B = G` grouped decoding initialized from a single `PrefixStateCache` prompt snapshot.
  - Capture per-token/sequence `old_logp` (`f32`/`f64`) and per-layer MoE top-k `rollout_routing` (`u16`) directly in `gorgon-serve` for GSPO/SAPO/TIS and R3 Rollout Routing Replay (`#488`, `#533`).
  - Add `/v1/rlvr/rollout_group` and admin routes (`/v1/admin/reload_weights`, `/v1/admin/sleep`, `/v1/admin/wake`) backed by `tmpfs`/ephemeral-NVMe `safetensors` swap and mandatory `PrefixStateCache` eviction on policy version bump.
  - Add a portable Python `src/train/rollout_client.py` (zero `torch`/`mlx` imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`) wired into `scripts/rlvr.py` (`--rollout-server`) and `src/train/mvp_rlvr.py` with fallback to `src/serve/generate.py`.
  - Clean up legacy `"Gorgon v2"` metadata/doc comments in `harness/crates/gorgon-serve/Cargo.toml` and `src/engine/model.rs` to `Gorgon 0.1.0`.
- **Workstream 2 (`#609`) — `gorgon-io` Rust R2 Streaming & Checkpoint Accelerator:**
  - Add a standalone `extensions/gorgon-io/` Rust crate (`PyO3` + Apache Arrow `object_store` + `tokio` + `memmap2` + `sha2`, built with `maturin` `abi3-py310`) isolated outside `harness/` so `harness/Cargo.toml` retains workspace-wide `unsafe_code = "forbid"`.
  - Auto-detect `gorgon_io` behind `src/data/r2_sync.py` (concurrent multipart payload uploads + strict `#440` `LATEST`-last pointer ordering + split `R2_*` vs `AWS_*` credentials) and `src/data/r2_shard_stream.py` (parallel HTTP/2 range GET prefetching + streaming SHA-256 + zero-copy `memmap2` NumPy batching + elastic cursor parity), gated by `GORGON_DISABLE_RUST_IO=1` with full `fsspec` fallback.

### Non-Goals

- Do **not** rewrite PyTorch/`FLA`/`torchao`/`FSDP2` GPU backward passes, `src/model/cuda_muon.py`, or `src/train/loop.py` to Rust (pretraining host dispatch overhead is `< 1–3%` under `torch.compile`).
- Do **not** add `unsafe` CUDA IPC handles in Phase 1 (defer unless `/dev/shm` or NVMe reload latency exceeds `5%` of live H100 RLVR step wall-clock).
- Do **not** import `src/lsp/` into `gorgon-serve` or `harness/`, and do **not** offload `src/runtime/sandbox.py` unless Wave 3b (`#574`) GPU verifier-wait exceeds `10%`.

## Capabilities

### New Capabilities

- `serving/rlvr-rollout-offload`: Batched grouped-prompt decoding, on-device MoE routing with `old_logp` + `R3` top-k routing capture, hot weight reload + colocated sleep/wake admin routes in `gorgon-serve`, and portable Python `RolloutClient` integration (`#608`).
- `cloud-ops/rust-r2-io-accelerator`: Standalone `PyO3` + `object_store` + `tokio` Cloudflare R2 multipart upload and parallel shard prefetching accelerator behind `r2_sync.py` and `r2_shard_stream.py` with `GORGON_DISABLE_RUST_IO=1` fallback (`#609`).

### Modified Capabilities

- *(None — existing `serving/candle-v2-engine`, `serving/prefix-cache-and-speculative-decode`, and `cloud-ops/r2-checkpoint-sync` requirements remain intact and unmodified; new capabilities extend them additively.)*

## Impact

- **Affected GitHub Issues:** `#608` (RLVR rollout offload), `#609` (`gorgon-io` R2 accelerator); supports `#573` (Stage 3 spot pretraining) and `#574` (Stage 4 staged RLVR).
- **Affected Rust Crates:** `harness/crates/gorgon-serve/` (Linux/macOS/Windows, `unsafe_code = "forbid"`), new standalone `extensions/gorgon-io/` (`maturin` wheel).
- **Affected Python Modules:** `src/train/rollout_client.py` (new, portable), `scripts/rlvr.py`, `src/train/mvp_rlvr.py`, `src/data/r2_sync.py`, `src/data/r2_shard_stream.py`, `tests/test_import_guard.py`.
- **Affected Design & Living Docs:** `docs/design/26-local-candle-serving-harness.md`, `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/design/08-corpus-pipeline.md`, `docs/design/README.md`, `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Expected Compute Impact:** `35%–65%` Stage 4 RLVR GPU-hour reduction (`>= 2×` rollout tok/s vs Python `generate.py`) and `2×–5×` R2 checkpoint/shard I/O throughput.
