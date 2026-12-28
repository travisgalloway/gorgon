# Proposal

## Why

In Stage 1 (`#573`) on 8× H200:
1. `_Fp8RowwiseGroupedMM` re-transposed and re-quantized unchanged MoE expert weights on every micro-batch across `grad_accum` steps, contributing to `--fp8` running slower than BF16 (`216–232k` vs `248k tok/s`).
2. `ParallelConfig` tied `dp_size = world_size // ep_size`, so `--ep-size > 1` duplicated all 24 Mamba-2 + 4 GQA layers across EP ranks and dropped throughput `-64%`.

This change implements the software infrastructure for `#619` (cached FP8 expert weight quantization, lazy Hopper `DeepGEMM` / `FlashAttention-3` probes, and opt-in decoupled 2D DP×EP `ParallelConfig` + `train_dist.py` wiring), while keeping hardware-gated Hopper benchmarking behind the `--profile-steps 5` trace gate.

## What Changes

- Add per-weight-version FP8 quantization cache (`_quantize_fp8_weight_cached`) in `src/model/cuda_backend.py::_Fp8RowwiseGroupedMM` so unchanged expert weights are quantized once per optimizer step instead of every micro-batch.
- Add lazy probes `_deepgemm_grouped_mm_fn()` and `_flash_attn_3_fn()` in `src/model/cuda_backend.py` (graceful no-op fallback when absent).
- Add opt-in `decoupled_dp: bool = False` to `src/train/parallel.py::ParallelConfig` (`dense_dp_size`, `moe_dp_size`, `dense_dp_rank(rank)`) and wire `--ep-decoupled-dp` into `scripts/train_dist.py` so non-MoE layers shard across all `world_size` ranks while routed MoE experts shard across `ep_size`.

## Capabilities

### New Capabilities
- `training/hopper-fp8-sonicmoe-2d-ep`: Per-step cached FP8 MoE weight quantization, lazy Hopper `DeepGEMM`/`FlashAttention-3` kernel probes, and decoupled 2D dense-DP × MoE-EP topology (`ParallelConfig.decoupled_dp`).

### Modified Capabilities
<!-- None -->

## Impact

- **Code:** `src/train/parallel.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`, `tests/test_cuda_distributed.py`, `tests/test_cuda_moe.py`.
- **Scope / Non-goals:** Keeps portable seam intact; preserves default `decoupled_dp=False` backwards compatibility; Hopper kernel throughput validation remains gated on live H100/H200 `--profile-steps 5` traces.
- **Issue:** Refs `#619`.
