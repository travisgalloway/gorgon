# Design

## Context

See `proposal.md` for motivation and scope (`#608`, `#609`). Gorgon's Stage 3 pretraining and Stage 4 policy updates already run efficiently on PyTorch + `FLA` + `torchao` SM90 FP8 + `Liger`/CCE + `FSDP2`/`EP` + `cuda_muon.py` (`< 1–3%` host overhead under `torch.compile`). The two genuine Python/CPU/decode bottlenecks are:
1. Stage 4 RLVR rollout generation (`scripts/rlvr.py` and `src/train/mvp_rlvr.py` calling Python `src/serve/generate.py`), which accounts for `70%–85%` of RLVR GPU wall-clock time.
2. Cloudflare R2 checkpoint uploads (`src/data/r2_sync.py`) and shard streaming (`src/data/r2_shard_stream.py`) during Stage 3 spot pretraining and `SIGTERM` preemption flushes (`src/train/preemption.py`).

`harness/crates/gorgon-serve` already implements the full Gorgon `0.1.0` forward architecture (`model.rs`, `mamba2.rs`, `gdn2.rs`, `attention.rs`, `moe.rs`, `engram.rs`, `prefix_cache.rs`), but currently executes `B = 1` with per-layer GPU→CPU `to_vec2` syncs in `moe.rs:199-226` and static startup weights.

```mermaid
flowchart TB
    subgraph Trainer["Python Trainer (PyTorch / FSDP2 / FLA / Muon)"]
        RLVR["scripts/rlvr.py + src/train/mvp_rlvr.py<br/>--rollout-server unix:///tmp/gorgon-serve.sock"]
        Client["src/train/rollout_client.py<br/>(Portable, zero torch/mlx)"]
        R2Py["src/data/r2_sync.py & r2_shard_stream.py<br/>(Auto-detect gorgon_io; GORGON_DISABLE_RUST_IO=1)"]
    end

    subgraph Serve["harness/crates/gorgon-serve (Rust/Candle, unsafe_code=forbid)"]
        Admin["src/http/rlvr.rs<br/>/v1/admin/reload_weights | sleep | wake"]
        Group["src/http/rlvr.rs<br/>/v1/rlvr/rollout_group (B=G)"]
        Engine["src/engine/model.rs + moe.rs<br/>PrefixStateCache + On-Device MoE Top-k + R3 + old_logp"]
    end

    subgraph ExtIO["extensions/gorgon-io (Standalone PyO3 + maturin)"]
        Obj["object_store (aws, region='auto') + tokio<br/>Concurrent Multipart Push / Range GET Pull"]
        Mmap["memmap2 + sha2 + pyo3-numpy<br/>Zero-Copy Batch Materialization"]
    end

    RLVR -->|"save_file bf16 safetensors (/dev/shm or /tmp)"| Admin
    RLVR --> Client
    Client <-->|"UDS / HTTP JSON + packed u16 routing"| Group
    Admin --> Engine
    Group --> Engine
    R2Py -->|"lazy import gorgon_io"| Mmap
    Mmap <--> Obj
```

## Goals / Non-Goals

**Goals:**
- Achieve `>= 2×` Stage 4 RLVR rollout decode throughput vs. Python `src/serve/generate.py` while preserving `<= 1e-4` fp32 parity (`parity.rs`), `R3` top-k routing identity, and `KL(rollout || train) < 0.02` in `bf16`.
- Support both disaggregated rollout GPUs and colocated `1×–2×` GPU spot pods via `/v1/admin/sleep` and `/v1/admin/wake`.
- Achieve `>= 2×` R2 checkpoint upload and shard download throughput via `extensions/gorgon-io/` while preserving `#440` `LATEST`-last atomic ordering, split `R2_*` credentials, and bit-identical elastic cursor resume.
- Keep `harness/` at `unsafe_code = "forbid"` (3-OS Linux/macOS/Windows CI) and keep `tests/test_import_guard.py::PORTABLE_MODULES` strictly free of `torch`/`mlx`/`bitsandbytes`.

**Non-Goals:**
- Rewriting GPU autograd, FSDP2/EP, `cuda_muon.py`, or `src/train/loop.py` to Rust.
- Adding `unsafe` CUDA IPC handles before measuring `/dev/shm` / NVMe `safetensors` reload latency on live H100 hardware.
- Offloading `src/runtime/sandbox.py` to `gorgon-tools` (deferred unless Wave 3b GPU verifier wait exceeds `10%`).

## Decisions

1. **On-Device MoE Top-k + Batched `B = G` Grouped Decode in `gorgon-serve` (`#608`)**
   - *Choice:* Refactor `harness/crates/gorgon-serve/src/engine/moe.rs` to compute top-k selection on-device without per-layer `to_vec2::<f32>()` host syncs, and extend `CandleGorgonEngine` (`src/engine/model.rs`) to prefill a prompt once (`B = 1`), clone/stack `StateSnapshot` to `B = G`, and decode `G` lanes in lockstep with per-lane EOS masks and deterministic seeds.
   - *Rationale:* Eliminates 28 CUDA stream stalls per token and amortizes prompt prefill + weight HBM reads across `G = 4–16` GRPO/GSPO completions.
   - *Alternative considered:* Serving `G` parallel `B = 1` requests via `scheduler.rs` — rejected because `B = 1` decode remains memory-bandwidth starved on H100/L40S.

2. **`/dev/shm` (`tmpfs`) / Ephemeral NVMe `safetensors` Atomic Weight Reload (`#608`)**
   - *Choice:* Export consolidated `bf16` weights (~10.2 GB for `config/code-large-v2.yaml`) via atomic `safetensors` rename and trigger `POST /v1/admin/reload_weights` (or `/v1/admin/wake`), swapping `RwLock<Option<Arc<CandleGorgonEngine>>>` and clearing `PrefixStateCache`.
   - *Rationale:* Zero `unsafe` code, preserves `harness/` lints, supports colocated sleep/wake (`~0.5–2s` reload), and reuses existing `WeightStore`.
   - *Alternative considered:* Bucketed `cudaIpcGetMemHandle` — deferred to Phase 2 only if reload exceeds `5%` of live H100 RLVR step time.

3. **Portable `RolloutClient` Behind `--rollout-server` (`#608`)**
   - *Choice:* Add `src/train/rollout_client.py` (stdlib `http.client`/Unix-socket + `numpy` only, registered in `PORTABLE_MODULES`) wired into `scripts/rlvr.py` (`--rollout-server`, `--rollout-colocated-sleep`, `--rollout-weight-dir`) and `src/train/mvp_rlvr.py`.
   - *Rationale:* Keeps `src/train/` portable above `src/model/interface.py` and makes rollout offload strictly opt-in with instant fallback to `src/serve/generate.py`.

4. **Standalone `extensions/gorgon-io/` Crate Outside `harness/` (`#609`)**
   - *Choice:* Create `extensions/gorgon-io/` (`Cargo.toml` + `pyproject.toml` with `maturin`, `pyo3 = "0.23"` `abi3-py310`, `object_store = "0.11"` `aws`, `tokio`, `memmap2`, `sha2`, `numpy`) outside the `harness/` Cargo workspace. Import lazily in `src/data/r2_sync.py` and `src/data/r2_shard_stream.py` with `GORGON_DISABLE_RUST_IO=1` fallback.
   - *Rationale:* `PyO3` proc-macros expand to `unsafe` FFI glue; isolating `gorgon-io` preserves `harness/`'s `unsafe_code = "forbid"` and avoids coupling 3-OS harness CLI builds to Python wheel toolchains.
   - *Alternative considered:* Adding `gorgon-io` inside `harness/crates/` with crate-level `#[allow(unsafe_code)]` — rejected to keep the shipping `harness/` workspace strictly zero-unsafe.

## Risks / Trade-offs

- **[Candle default CUDA ops lag `torch.compile` on Mamba-2/MoE]** → Benchmark `B = 8` `bf16` decode on `1× L40S`/`H100` before Stage 4 cutover; keep `--rollout-server` optional so Python fallback remains available and evaluate targeted Candle CUDA kernels if needed.
- **[`bf16` rollout-vs-train logit drift between Candle and PyTorch]** → Gate on `parity.rs` `<= 1e-4` fp32 rel, reuse `rollout_routing` for R3 replay (`#488`), and monitor `r3_kl_delta < 0.02` + Kish ESS (`#533`).
- **[RunPod container `/dev/shm` size limit (< 21 GB for two `5.11B` `bf16` snapshots)]** → Default `--rollout-weight-dir` to auto-select `/dev/shm` when free space `>= 25 GB`, falling back cleanly to ephemeral NVMe (`/tmp/gorgon-policy-sync`).
- **[`maturin` wheel glibc mismatch in Spot Docker images]** → Build `abi3-py310` wheel inside the Spot Docker image build stage (`#576`) and keep `GORGON_DISABLE_RUST_IO=1` / `fsspec` fallback tested on every PR.

## Migration Plan

1. Implement Workstream 1 (`#608`) in two vertical slices (engine batched decode + routing/logp → admin reload/sleep/wake + `RolloutClient`), verified on 3-OS CPU CI + synthetic Python↔Rust RLVR tests.
2. Implement Workstream 2 (`#609`) behind `GORGON_DISABLE_RUST_IO=1`, verified against `tests/test_r2_sync.py` and `tests/test_r2_shard_stream.py` before baking the wheel into the RunPod spot image.
3. Rollback for either workstream is a single runtime flag (`--rollout-server` omitted; `GORGON_DISABLE_RUST_IO=1`).
