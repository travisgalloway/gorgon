# CUDA Training Performance & Ops Enhancements Report (Post-`0.1.0` Pretraining)

**Date:** `2026-12-29`
**Scope:** Performance bottlenecks, unused tuning knobs, Hopper SM90+ kernel upgrades, and training-ops reliability fixes observed during `0.1.0` Stage 1 (`8k`), Stage 2 (`32k`), and Stage 3 (`64k`) pretraining on `8× A100-SXM4-80GB` and `8× NVIDIA H200-141GB`.
**Target:** Land before the next multi-hour pretraining or continuation run (e.g., `0.4.0` `65B+` continuation `#577`, `#619`).

---

## 1. Observed `0.1.0` Hardware Baselines

| Stage / Config | Hardware | Seq Len | Peak VRAM / GPU | Steady Throughput | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Stage 2 baseline (`full`, `chunk=128`, no FA2) | `8× A100 80GB` | `32k` | `80.1 GiB` | `60–62k tok/s` | No `flash-attn`; fallback to SDPA/FlexAttention |
| Stage 2 baseline (`every_2`, `chunk=256`, FA2) | `8× H200 141GB` | `32k` | `133.7 GiB` | `153.3k tok/s` | `qk_clip_threshold=100.0` active |
| Stage 2 tuned (`01cadaf`, `K=8`, `qk_clip=null`, `chunk=256`, FA2) | `8× H200 141GB` | `32k` | `124.2 GiB` | **`171.7k tok/s`** | `+12.0%` vs H200 baseline (`2.73×` A100); `01cadaf` freed `27.2 GiB` HBM |
| Stage 3 WSD anneal (`01cadaf`, `K=20`, `qk_clip=null`, `chunk=256`, FA2) | `8× H200 141GB` | `64k` | `108.6 GiB` | **`141.7k tok/s`** | `35 GiB` HBM headroom; `every_2` (`K=14`) OOMed at `137 GiB` |

---

## 2. Enhancement Roadmap

```mermaid
flowchart LR
    T0["Tier 0 (Landed on feat branch)<br/>01cadaf: BlockAttnRes & Engram ckpt<br/>+ pinned H2D (-27.2 GiB HBM)"]
    T1["Tier 1 (<50-Line Patches)<br/>MambaBlock BF16 FSDP2,<br/>sampled QK-clip, compile attn_res/engram,<br/>AttentionBlock BF16"]
    T2["Tier 2 (Env & CLI Knobs)<br/>PyTorch 2.7/2.8 + Triton 3.3+,<br/>Chrome trace profile, SAC/K sweep,<br/>max-autotune, FP8"]
    T3["Tier 3 (Multi-File Hopper #619)<br/>Mamba custom_op, SonicMoE,<br/>DeepGEMM FP8, FA3,<br/>overlapped Muon, 2D EP"]
    T4["Tier 4 (Ops Reliability)<br/>Fix r2-cache-shared flock deadlock,<br/>final-step R2/NCCL timeout,<br/>Vast v1/v0 & RunPod v2 APIs"]

    T0 --> T1 --> T2 --> T3
    T1 --> T4
```

---

## 3. Tier 0 — Already Landed (`feat/cuda-attnres-engram-ckpt-h2d` @ `01cadaf`)

Merge to `main` before the next run:
1. **Checkpointed `BlockAttnRes.read` on CUDA** (`src/model/cuda_backend.py`): Avoids retaining `M=8` stacked activation tensors per layer through backward.
2. **Extended `EngramBlock` checkpointing to `every_2` and `sac`** (`src/model/cuda_backend.py`): Previously only checkpointed under `full`.
3. **Pinned `non_blocking=True` H2D transfers in `_to_tensor`** (`src/model/cuda_backend.py`).
- **Measured Impact:** Freed **`27.2 GiB` HBM/GPU** at `32k` (`133.7 → 106.5 GiB` under `every_2`), unlocking `--grad-checkpoint-layers 8` and **`171.7k tok/s`** (`+12%`).

---

## 4. Tier 1 — High-ROI `<50-Line` Code Patches (Apply Before Fresh Runs)

> **DCP Resume Note:** Items marked **DCP-breaking** alter FSDP2 `DTensor` vs plain-tensor parameter layouts and must be landed before starting a fresh run (or initialized from portable `weights.safetensors`), not mid-DCP-resume.

| # | Enhancement | File(s) | DCP-Resume Safe? | Est. Impact | Implementation Summary |
| :-: | :--- | :--- | :-: | :--- | :--- |
| **1.1** | **`MambaBlock` BF16 FSDP2 sharding** | `src/model/cuda_distributed.py` (`_wrap_mixer`) | **No** | `-3–4 GiB` VRAM; `+3–8%` on PCIe/inter-node (`~0.1%` on `414 GB/s` NVLink) | Currently all 24 `MambaBlock`s wrap in `fsdp_fp32_kw`, causing `in_proj`/`out_proj`/`x_proj`/`conv` to all-gather and reduce-scatter in FP32. Mirror `_wrap_moe_block`: pass `dt_proj`/`A_log`/`D` via `ignored_params` and shard heavy linears under `fsdp_bf16_kw`. |
| **1.2** | **Sampled `qk_clip_threshold` (`qk_clip_every_n_steps`)** | `src/model/cuda_backend.py`, `src/model/cuda_muon.py`, `config/*.yaml` | Yes | **`+5–15%` tok/s** & `-2 GiB/chunk` at `64k` (vs every-step `100.0`) | Every-step QK-clip runs eager `O(L²)` `QK^T` chunks, 4× KV `repeat_interleave`, 4 `@_dynamo_disable` graph breaks, 4 `.tolist()` syncs, and `all_reduce(MAX)`. Add `qk_clip_every_n_steps: 50` (or `100`) so safety monitoring stays active at `<0.2%` overhead instead of setting `null`. |
| **1.3** | **Regional-compile `attn_res` & `engram_blocks`** | `src/model/cuda_backend.py` (`CUDAMambaModel.__init__`) | Yes | `+1–3%` tok/s | `self.attn_res` and `self.engram_blocks` live outside `self.layers` and are skipped by `torch_compile_regional`. Apply regional compile to both. |
| **1.4** | **Gate `pop_moe_routing_stats()` `.tolist()` syncs** | `src/model/cuda_backend.py`, `src/model/cuda_train_step.py` | Yes | Minor (`~0.2 ms`/step; larger at small `seq_len`) | `pop_moe_routing_stats()` executes 2 device→host `.tolist()` syncs every step even when not logging and when router bias is frozen (`--freeze-router-bias-at-decay`). Skip host sync on non-logging steps when bias updates are disabled. |
| **1.5** | **`AttentionBlock` BF16 QK-Norm/RoPE/gate + non-packed FA2 probe** | `src/model/cuda_backend.py` (`_qkv`, `_apply_output_gate`) | Yes | `+0.5–1.5%` packed; `+10–20%` non-packed | Keep `_qkv` and `_apply_output_gate` in BF16 (preserving FP32 reduction inside `LigerRMSNorm` and RoPE trig) and probe installed `flash_attn.flash_attn_func` for non-packed (`seg_ids is None`) sequences instead of falling through to SDPA. |
| **1.6** | **Pinned H2D in `make_train_step` + BF16 tied embedding cast** | `src/model/cuda_train_step.py` | Yes | `+0.5–1%` tok/s | Pin batch tensors before `.to(device, non_blocking=True)` in `make_train_step`; avoid redundant `151 MB` FP32→BF16 cast of tied `embedding.weight` on every microbatch inside `LigerFusedLinearCrossEntropyLoss`. |
| **1.7** | **Guard `FSDP2 + regional compile + full(all 28L)` deadlock** | `src/model/cuda_backend.py` / `scripts/train_dist.py` | Yes | Prevents `100%` cold-compile hang on `torch 2.6.0` | On `torch 2.6.0`, `--grad-checkpoint-mode full` with `grad_checkpoint_layers=None` (all 28L identically checkpointed) hangs indefinitely during cold compile on `8× H200`. Warn or default `grad_checkpoint_layers` to `n_layers - 1` when `torch < 2.7` + `fsdp2` + `compile`. |

---

## 5. Tier 2 — Container & Zero-Code CLI/YAML Knobs (Profile-First)

Apply at the start of a fresh multi-day run so one-time compile/setup overhead amortizes cleanly:

| Knob / Upgrade | Current (`0.1.0`) | Recommended Next Run | Est. Gain | Notes / Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Base Container (`PyTorch 2.7/2.8` + `CUDA 12.8` + `Triton 3.3+`)** | `torch 2.6.0+cu124`, `Triton 3.2.0` | `torch 2.7+` / `2.8+`, `Triton 3.3+` | `+5–12%` tok/s | Eliminates Triton `3.2.0` deprecation warnings, improves `torch._grouped_mm` & Inductor TMA/WGMMA Hopper codegen. Verify matching ABI wheels for `causal-conv1d`, `mamba-ssm`, and `flash-attn` before provisioning full fleet. |
| **Rank-0 Chrome Trace (`--profile-steps 3 --profile-trace`)** | Off | Run once on step 5–8 of trial | Diagnostic | Measure exact `%` wall-time split across Mamba-2 SSD, MoE grouped GEMM, GQA, FSDP2 comm, `BlockAttnRes`, and Muon before tuning further. |
| **`--compile-mode max-autotune-no-cudagraphs`** | `default` | Enable on runs `> 12h` | `+3–8%` tok/s | Adds `~8–12 min` one-time cold compile; worthwhile on multi-day runs (`0.4.0`), negative ROI on short runs. |
| **`--grad-checkpoint-mode sac` / `moe_only` / `--grad-checkpoint-layers K`** | `K=8` (`32k`), `K=20` (`64k`) | 8-step VRAM sweep per `seq_len` | `+3–15%` tok/s | Target `~15–20 GiB` HBM headroom on `141 GB` H200 (enough for async DCP double-buffering without OOM). Test `sac` and `moe_only` at `8k`/`32k`/`64k` with `Triton 3.3+`. |
| **`--fp8` (`torchao` `Float8Linear` + `_scaled_grouped_mm`)** | Off | Benchmark on Hopper SM90+ w/ `torch 2.7+` | `+8–20%` tok/s | Previously regressed under `torch 2.6` eager; re-benchmark compiled with `enable_fsdp_float8_all_gather=True` and verify fp32/bf16 loss parity over 200 steps before committing. |
| **`muon_ns_steps: 4`** (YAML) | `5` | Keep `5` unless Muon `> 8%` of step time | `+1–3%` tok/s | Alters Polar Express orthogonalization dynamics; only adjust if Chrome trace shows Muon is a top bottleneck. |

---

## 6. Tier 3 — Multi-File Hopper Kernels & Scaling (`#619` / `0.4.0` `65B+`)

Highest payoff on `0.4.0` (`65B+` tokens `#577`) and multi-node / `ep_size > 1` runs:

1. **Dynamo `torch.library.custom_op` for Mamba-2 (`48` graph breaks/fwd):**
   - `_call_causal_conv1d`, `_parallel_fused_cuda`, and `SelectiveSSM.parallel` (`src/model/cuda_backend.py`) currently use `@_dynamo_disable`, splitting each compiled `MambaBlock` into ~3 graph fragments. Wrapping them as `torch.library.custom_op` with fake-tensor registrations allows full-block Inductor fusion.
2. **Hopper SM90+ Kernel Stack (`#619`):**
   - **`SonicMoE`** (IO-aware ping-pong warpgroups & tile-aware rounding for MoE permute + grouped GEMM; up to `~1.86×` MoE speed and `-45%` activation HBM).
   - **`DeepGEMM`** (`128×128` blockwise FP8 grouped GEMM) replacing eager `torchao` FP8 on H100/H200.
   - **`FlashAttention-3`** (`flash_attn_interface`) for the 4 Gated GQA layers at `32k`/`64k`/`128k`.
3. **Overlapped Muon `all_to_all_single` (`src/model/cuda_muon.py`):**
   - Bucketed `all_to_all_single` calls currently run sequentially without async compute/comm overlap; overlap Polar Express matmuls on bucket `i` with `all_to_all_single(..., async_op=True)` for bucket `i+1`.
4. **2D `DeviceMesh` Expert Parallelism (`dp_mesh × ep_mesh`):**
   - Avoids replicating the 24 Mamba-2 + 4 GQA layers when `ep_size > 1` (eliminating the `-64%` 1D-EP penalty when scaling beyond single-node H200 or to `128k` context).

---

## 7. Tier 4 — Training Ops & Cloud Reliability Fixes (Zero-Waste Spend)

Concrete production bugs hit during Stages 2–3 that burned GPU minutes and should be fixed before the next run:

1. **`--r2-cache-shared` AB-BA `flock` + NCCL Deadlock:**
   - **Observed (`2026-12-29` Stage 3 launch):** Ranks 0/1/3/7 held `.part-00092.lock` and entered FSDP2 NCCL all-gather while Ranks 2/4/5/6 blocked indefinitely in `locks_lock_inode_wait` on `/tmp/gorgon-cache/stage3-64k/shared/.part-00092.lock` (`--r2-cache-max-shards 4`).
   - **Fix:** Release `flock` immediately after download/rename (never hold a lock across a step or collective), or default `--r2-cache-shared` off when local NVMe headroom `>= 50 GB` (per-rank caches have zero cross-rank lock contention and use only `~5 GB` total).
2. **Final-Step `63.7 GB` R2 Upload Tripping 600s NCCL Watchdog:**
   - **Observed (`2026-12-29` Stage 2 final step `6866`):** Rank 0 uploaded `43.27 GB` DCP + `20.43 GB` `weights.safetensors` while Ranks 1–7 waited at a collective; Rank 6 aborted with `SIGABRT` at PyTorch's default 600s heartbeat timeout right before `weights.safetensors` finished.
   - **Fix:** Set `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800` alongside `GORGON_DIST_TIMEOUT_SEC=1800` in launcher scripts, and destroy/skip post-upload collectives on final step (or upload `weights.safetensors` in parallel via 16-way `boto3` multipart).
3. **Vast.ai API v0/v1 Endpoint Split (`src/ops/cloud/vast.py`):**
   - `GET /api/v0/instances/` returns HTTP `410 Gone` (must use `GET /api/v1/instances/`), whereas `DELETE /api/v1/instances/{id}/` returns HTTP `404` (must use `DELETE /api/v0/instances/{id}/` for teardown and in-pod `self_terminate`). Update `vast.py` and add unit test coverage.
4. **RunPod REST v2 Provisioning Schema (`src/ops/cloud/runpod.py` / `scripts/cloud_pod.py`):**
   - `POST https://api.runpod.io/v2/pods` returned HTTP `422` (`image` vs `imageName`, `ports` array format). Align payload schema with RunPod REST v2 docs and keep GraphQL fallback tested.
5. **Known-Bad Host Blacklist (`scripts/fleet_runner.py`):**
   - Persist verified bad machines in default denylist config: Vast `mach=140139` (`0.68 GB/s` NCCL), Vast `mach=161177` (`100 W / 210 MHz` power cap), Vast `mach=162125` (unannounced container restarts every ~6h + `526 Mbps` link), RunPod `caamjkifeh6u` (broken `nvidia-fabricmanager`, CUDA Error 802).

---

## 8. Pre-Run Checklist for Next Multi-Hour Run

- [ ] Merge `feat/cuda-attnres-engram-ckpt-h2d` (`01cadaf`) + Tier 1 patches (`1.1–1.7`) and Tier 4 ops fixes (`r2-cache-shared`, `vast.py`, `runpod.py`, `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800`) to `main`.
- [ ] Run `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_train_step.py tests/test_block_attn_res.py tests/test_engram.py`.
- [ ] Verify fused CUDA wheels (`causal-conv1d`, `mamba-ssm`, `flash-attn`) against the target PyTorch/CUDA container ABI before provisioning.
- [ ] Run `#622` 15s GPU pre-flight gate (`>= 350 W`, `NCCL busbw >= 15 GB/s`, NVMe headroom, `-devel` `gcc`).
- [ ] Capture one 3-step `--profile-steps 3 --profile-trace` + 8-step `K` / `sac` VRAM sweep targeting `15–20 GiB` HBM headroom before committing to multi-day training.
