# Tasks

## 1. Workstream 1A (`#608`): `gorgon-serve` On-Device MoE, Batched `B = G` Decode & R3/Logp Capture

- [x] 1.1 Refactor `harness/crates/gorgon-serve/src/engine/moe.rs` to eliminate per-layer `to_vec2::<f32>()` host syncs during routing, add optional `top_k` `u16` routing capture, and update stale `"Gorgon v2"` metadata/doc comments in `harness/crates/gorgon-serve/Cargo.toml` and `src/engine/model.rs` to `Gorgon 0.1.0`; verify with `(cd harness && cargo test -p gorgon-serve moe -- --nocapture)`.
- [x] 1.2 Extend `CandleGorgonEngine` (`harness/crates/gorgon-serve/src/engine/model.rs`, `prefix_cache.rs`) to prefill a prompt once (`B = 1`), broadcast/clone `StateSnapshot` to `B = G`, decode `G` lanes with per-lane deterministic seeding and EOS masking, and compute `fp32`/`fp64` `token_logps` + `seq_logp` + `rollout_routing`; verify `B = G` vs `B = 1` logits within `<= 1e-4` fp32 rel and R3 routing bit-identity via `(cd harness && cargo test -p gorgon-serve parity)`.

## 2. Workstream 1B (`#608`): `gorgon-serve` Admin Weight Reload / Sleep-Wake & Portable Python `RolloutClient`

- [x] 2.1 Add `harness/crates/gorgon-serve/src/http/rlvr.rs` exposing `POST /v1/rlvr/rollout_group`, `POST /v1/admin/reload_weights`, `POST /v1/admin/sleep`, and `POST /v1/admin/wake` over Unix domain socket / localhost HTTP with `RwLock<Option<Arc<CandleGorgonEngine>>>` and mandatory `PrefixStateCache` eviction on reload; verify with `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.
- [x] 2.2 Implement portable `src/train/rollout_client.py` (zero `torch`/`mlx` imports, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and wire `--rollout-server`, `--rollout-colocated-sleep`, and `--rollout-weight-dir` into `scripts/rlvr.py` (`collate_rollouts`) and `src/train/mvp_rlvr.py` with fallback to `src/serve/generate.py`; add unit + synthetic local-server tests in `tests/test_rollout_client.py` and verify with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_rollout_client.py tests/test_grpo.py tests/test_mvp_rlvr.py`.
- [x] 2.3 Update `docs/design/26-local-candle-serving-harness.md`, `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/design/README.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, and `docs/infrastructure.md` for `#608` RLVR rollout offload contracts (`--rollout-server`, `/v1/rlvr/rollout_group`, `/v1/admin/{reload_weights,sleep,wake}`); verify doc links and formatting.

## 3. Workstream 2A (`#609`): Standalone `extensions/gorgon-io/` Crate (`PyO3` + `object_store` + `tokio`)

- [x] 3.1 Scaffold standalone `extensions/gorgon-io/` (`Cargo.toml`, `pyproject.toml` with `maturin` `abi3-py310`, `src/lib.rs`, `src/r2.rs`, `src/shard.rs`) outside `harness/` with shared `tokio` runtime, `py.allow_threads`, `object_store` (`aws`, `region = "auto"`), streaming `sha2`, `memmap2`, and `pyo3-numpy`; verify Rust tests and wheel build with `(cd extensions/gorgon-io && cargo test && maturin build --release)` and confirm `harness/Cargo.toml` retains `unsafe_code = "forbid"`.
- [x] 3.2 Implement concurrent multipart payload uploads with strict `#440` pointer-last ordering (`manifest.json` → `consolidation_manifest.json` → `dcp_meta.json` → `COMMIT` → `LATEST`), split `R2_*` vs `AWS_*` credential resolution, and parallel range-GET shard prefetching with single-pass SHA-256 verification; verify fault-injection (failed payload blocks `LATEST`) and credential isolation in `(cd extensions/gorgon-io && cargo test)`.

## 4. Workstream 2B (`#609`): Wire `gorgon-io` Behind `r2_sync.py` and `r2_shard_stream.py`

- [x] 4.1 Wire lazy `gorgon_io` auto-detection behind `src/data/r2_sync.py` (`upload_dir`, `download_dir`) and `src/data/r2_shard_stream.py` (`R2ShardStreamLoader`) with `GORGON_DISABLE_RUST_IO=1` kill-switch and transparent `fsspec` fallback for non-`s3://` URIs; extend `tests/test_r2_sync.py` and `tests/test_r2_shard_stream.py` to test both paths and bit-identical elastic cursor resume, verifying with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_r2_sync.py tests/test_r2_shard_stream.py`.
- [x] 4.2 Update `docs/design/08-corpus-pipeline.md`, `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/design/README.md`, `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md` for `#609` (`extensions/gorgon-io/`, `GORGON_DISABLE_RUST_IO=1`, wheel build/install, and R2 multipart tuning); verify full portable + Rust test gates with `.venv/bin/python -m pytest -q -rs` and `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.

## Workflow follow-up

- Run live CUDA/H100 benchmarks during Wave 2/3b (`#532`, `#574`) to confirm `>= 2×` rollout tok/s, `bf16` `KL(rollout || train) < 0.02`, and `>= 2×` R2 transfer throughput.
- Archive the OpenSpec change (`openspec-archive-change`) once `#608` and `#609` are implemented and verified.
