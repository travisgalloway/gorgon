# training/hopper-fp8-sonicmoe-2d-ep Specification

## Purpose

Provide cached per-step FP8 expert weight quantization, lazy Hopper `DeepGEMM`/`FlashAttention-3` kernel probes, and decoupled 2D dense-DP × MoE-EP topology so non-MoE layers do not duplicate compute across Expert Parallel ranks.

## ADDED Requirements

### Requirement: Decoupled 2D dense-DP × MoE-EP topology in `ParallelConfig`
`ParallelConfig` in `src/train/parallel.py` SHALL support `decoupled_dp: bool = False`; when `decoupled_dp=True`, `dense_dp_size` SHALL equal `world_size`, `moe_dp_size` SHALL equal `world_size // ep_size`, and `dense_dp_rank(rank)` SHALL equal `rank` so every rank processes distinct tokens through non-MoE layers while MoE experts shard across `ep_size`.

#### Scenario: Decoupled 2D topology assigns full world_size to dense DP
- **WHEN** `ParallelConfig(world_size=8, ep_size=4, n_experts=32, decoupled_dp=True)` is constructed
- **THEN** `dense_dp_size == 8`, `moe_dp_size == 2`, and `dense_dp_rank(r) == r` for all `r in 0..7`
- **AND** when `decoupled_dp=False` (default), `dense_dp_size == dp_size == 2` and `dense_dp_rank(r) == r // 4`

### Requirement: Per-weight-version FP8 expert weight quantization cache
`_Fp8RowwiseGroupedMM` in `src/model/cuda_backend.py` SHALL cache transposed FP8-quantized expert weights `(b_q, scale_b)` keyed by `(id(b), b._version, b.shape, device)` so repeated micro-batches within one gradient-accumulation step reuse the quantized weight without re-transposing or re-quantizing, invalidating automatically whenever `b._version` increments on `optimizer.step()`.

#### Scenario: Weight version change invalidates cached FP8 quantization
- **WHEN** `_quantize_fp8_weight_cached(b)` is called twice on an unchanged tensor `b` and once after an in-place update `b.add_(1.0)`
- **THEN** the first two calls return the exact same cached `(b_q, scale_b)` objects
- **AND** the third call after `b._version` increments recomputes fresh `(b_q, scale_b)`

### Requirement: Lazy Hopper `DeepGEMM` and `FlashAttention-3` probes
`src/model/cuda_backend.py` SHALL expose lazy, warn-free probes `_deepgemm_grouped_mm_fn()` and `_flash_attn_3_fn()` that return `None` cleanly when the optional Hopper packages are not installed and wire `FlashAttention-3` into non-packed CUDA `AttentionBlock.forward` when available.

#### Scenario: Missing Hopper packages degrade cleanly to `None`
- **WHEN** `_deepgemm_grouped_mm_fn()` or `_flash_attn_3_fn()` is called on a host without `deep_gemm` or `flash_attn_interface`
- **THEN** each returns `None` without raising `ImportError`
