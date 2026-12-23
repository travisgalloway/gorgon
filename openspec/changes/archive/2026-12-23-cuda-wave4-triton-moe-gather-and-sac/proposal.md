# Proposal: CUDA Wave 4 — Zero-Atomic Triton MoE Gather/Weighted-Unpermute, `_record_qk_max` VRAM Fix, and Op-Level SAC

## Why

Live `8× H100 SXM` profiler traces (`189,400 tok/s`, `Self CUDA = 2.759s`) pinpoint three remaining high-impact bottlenecks: (1) `AttentionBlock._record_qk_max` allocates `320–512 MiB` O(L²) chunk buffers inside TorchInductor on every microbatch, causing `every_2` at `bs=2` to OOM by 320 MiB on 80 GB H100 and forcing full-layer recomputation; (2) the two `index_select` calls in `MoEBlock._moe_gather` emit `194.7ms` (`7.06%` Self CUDA) of atomic BF16 `aten::index_add` in backward and materialize `192 MiB`/layer of intermediate `out_dispatch` tensors; and (3) `grad_checkpoint_mode` lacks op-level Selective Activation Checkpointing (`sac` via `create_selective_checkpoint_contexts`) to save heavy GEMMs while recomputing cheap memory-bloating pointwise/norm/gather ops. Fixing all three targets `240k–300k+ tok/s` on `8× H100 SXM`.

## What Changes

- **`AttentionBlock._record_qk_max` Dynamo isolation & microbatch gating (`src/model/cuda_backend.py`, `src/model/cuda_train_step.py`):**
  - Decorate `_record_qk_max` with `@_dynamo_disable` so chunk buffers are immediately freed instead of retained in Inductor's buffer pool.
  - Gate `_record_qk_max` on `is_last` microbatch during multi-microbatch `_accumulate_and_step` (via `model._track_qk_max_now`, defaulting `True` for direct single-batch callers), reclaiming `~0.5–1.0 GiB` VRAM and cutting 75% of O(L²) QK-max `bmm` FLOPs at `ga=4`.
- **Fused zero-atomic Triton MoE gather & weighted-unpermute custom ops (`src/model/cuda_backend.py`):**
  - Register `gorgon::triton_moe_gather` (forward: coalesced gather `flat_x[perm // k]`; backward: deterministic 1-CTA-per-token register reduction over `k` slots via `inv_perm`, zero atomics) and `gorgon::triton_moe_weighted_unpermute` (forward: fused unpermute + FP32 weighted sum directly into `(N, D)`, eliminating the `(N, k, D)` `out_dispatch` buffer; backward: coalesced zero-atomic `d_out_sorted` scatter + register dot-product `d_gate_kept`) via `torch.library.custom_op` with `register_fake` and `register_autograd`.
  - Activate automatically in `MoEBlock._moe_gather` on CUDA BF16 training when Triton is available (opt-out via `GORGON_DISABLE_TRITON_MOE_PERMUTE=1`).
- **Op-level SAC (`--grad-checkpoint-mode sac`) (`src/model/blocks.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`):**
  - Add `"sac"` to `grad_checkpoint_mode` using `torch.utils.checkpoint.create_selective_checkpoint_contexts` saving heavy matmuls (`aten.mm`, `aten.bmm`, `aten.addmm`, `aten._grouped_mm`, `gorgon.triton_grouped_mm`) while recomputing cheap pointwise/norm/gather ops.

## Capabilities

### New Capabilities
*(None)*

### Modified Capabilities
- `training/cuda-bf16-hotpath`: Add requirements for Dynamo-isolated last-microbatch `_record_qk_max`, zero-atomic Triton MoE gather/weighted-unpermute custom ops, and op-level `sac` activation checkpointing mode.

## Impact

- Affected files: `src/model/blocks.py`, `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`, `tests/test_cuda_moe.py`.
- Non-goals: No changes to `config/gorgon-0.1.0.yaml` architecture, portable `safetensors` weights, or FP32 `~1e-4` numerical conformance.
- Affected GitHub issue: `#573` (Gorgon 0.1.0 Stage 1 Pretraining).
