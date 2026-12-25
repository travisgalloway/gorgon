# Proposal: CUDA Wave 1 — FSDP2 Coarsening/Prefetch, Foreach Optimizer, and Hot-Path Fusion

## Why

Profiler audits of Gorgon 0.1.0 (`config/gorgon-0.1.0.yaml`) show that distributed CUDA BF16 training achieves only ~15% MFU due to four low-risk, high-impact bottlenecks: (1) `115` fine-grained `fully_shard` units with zero explicit prefetching, (2) `18.4%` of CUDA step time spent in unfused per-parameter Python loops in `Muon.step`, `_global_grad_norm`, and non-fused `AdamW`, (3) `56+` per-step GPU→CPU host syncs in `pop_moe_routing_stats`, and (4) redundant casts/allocations in `MambaBlock` (`z` gate unfused, `B`/`C` BF16→FP32→BF16 round-trip), `AttentionBlock` (FP32 `repeat_interleave` instead of SDPA `enable_gqa`), and `BlockAttnRes` (re-normalizing completed block summaries on all 29 reads). Fixing these in Wave 1 delivers a 1.45×–1.75× speedup across Hopper (H100/H200) and Blackwell (RTX PRO 6000) with zero architectural or numerical-parity changes.

## What Changes

- **Coarsened FSDP2 wrapping + explicit prefetch (`src/model/cuda_distributed.py`):**
  - Collapse per-`MoEBlock` `fully_shard` wrapping from 3 units (`moe.router`, `moe.experts`, `moe.shared_experts`) to 1 BF16 unit per `MoEBlock` using `ignored_params` for FP32 `moe.router` and `moe.norm` (replicated and synced once per step via coalesced `sync_unsharded_dp_grads`), cutting total `fully_shard` units on `gorgon-0.1.0.yaml` from `115` to `59`.
  - Wire `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch` (2 units ahead) across the ordered FSDP2 module list.
- **Foreach optimizer & grad-norm (`src/model/cuda_muon.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`):**
  - Vectorize `Muon.step()` weight decay, momentum update, and parameter apply loops with `torch._foreach_mul_`, `torch._foreach_add_`, and `torch._foreach_addcdiv_` / `_foreach_add_` where tensors share device/dtype.
  - Vectorize `_global_grad_norm` and gradient clipping in `_accumulate_and_step` with `torch._foreach_norm` and `torch._foreach_mul_`.
  - Pass `fused=True` to `torch.optim.AdamW` on CUDA when supported.
- **Batched routing stats sync (`src/model/cuda_backend.py`):**
  - Replace 56 per-layer `.tolist()` / `.item()` calls in `CUDAMambaModel.pop_moe_routing_stats` with at most 2 stacked GPU→CPU transfers across all MoE layers.
- **Mamba-2, Attention, and BlockAttnRes hot-path cleanup (`src/model/cuda_backend.py`):**
  - Avoid the `B`/`C` BF16→FP32→BF16 round-trip in `SelectiveSSM._project` / `_parallel_fused_cuda` on BF16 CUDA runs, and fuse `z=z` into `mamba_chunk_scan_combined` when `z` is supported by the installed `mamba_ssm` build.
  - Use `F.scaled_dot_product_attention(..., enable_gqa=True)` on `seg_ids is None` when `n_rep > 1` instead of materializing 4× duplicated FP32 KV heads via `repeat_interleave`.
  - Cache `RMSNorm` outputs for completed blocks in `_run_layers_attn_res` / `BlockAttnRes.read` so only the active `partial` tensor is normalized on each layer read.

## Capabilities

### New Capabilities
*(None)*

### Modified Capabilities
- `training/cuda-bf16-hotpath`: Add requirements for coarsened FSDP2 wrapping with explicit forward/backward prefetch, foreach Muon/grad-norm + fused CUDA AdamW, batched MoE routing-stats host transfer, fused Mamba-2 `z` gating & zero-roundtrip `B`/`C` projection, native SDPA GQA, and cached `BlockAttnRes` key normalization.

## Impact

- Affected files: `src/model/cuda_distributed.py`, `src/model/cuda_muon.py`, `src/model/cuda_train_step.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`, `tests/test_cuda_distributed.py`, `tests/test_cuda_moe.py`.
- Non-goals: No changes to `config/gorgon-0.1.0.yaml` architecture, portable `safetensors` key layout, FP32 `~1e-4` numerical conformance, or Rust `harness/`. `torch.library.custom_op` compile unbreaking (Wave 2) and Hopper FP8 (Wave 3) are separate downstream changes.
- Affected GitHub issue: `#573` (Gorgon 0.1.0 Stage 1 Pretraining).
