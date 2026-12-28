# Design: Hopper FP8 Weight Cache, FA3/DeepGEMM Probes & Decoupled 2D EP (`#619`)

## Architecture

```mermaid
flowchart LR
    Ranks["8 Ranks (world_size=8)"] --> DenseDP["Non-MoE Layers (Mamba-2, GQA, Engram)\ndense_dp_size=8, dense_dp_rank=rank"]
    Ranks --> MoEEP["MoE Experts (32 routed)\nmoe_dp_size=world_size/ep_size, ep_size=E"]
    FP8W["Expert Weight b (version v)"] --> Cache{"(id(b), v) in _FP8_WEIGHT_CACHE?"}
    Cache -- Hit --> Reuse["Reuse (b_q, scale_b) across grad_accum"]
    Cache -- Miss --> Quant["Transpose + E4M3 quantize + store"]
```

## Key File Changes

1. **`src/train/parallel.py`**
   - Add `decoupled_dp: bool = False` to `ParallelConfig` with properties `dense_dp_size`, `moe_dp_size`, and method `dense_dp_rank(rank: int) -> int`.
2. **`scripts/train_dist.py`**
   - Add `--ep-decoupled-dp` (`action="store_true"`), pass `decoupled_dp=args.ep_decoupled_dp` to `ParallelConfig`, use `pcfg.dense_dp_rank(rank)` and `pcfg.dense_dp_size` for the dataloader when `decoupled_dp=True`, and pass `dp_mesh = build_mesh(dp_size=world_size, ep_size=1)["dp"]` for dense layers when `decoupled_dp=True`.
3. **`src/model/cuda_backend.py`**
   - Add `_FP8_WEIGHT_CACHE` + `_quantize_fp8_weight_cached(b)` used by `_Fp8RowwiseGroupedMM.forward`.
   - Add `_deepgemm_grouped_mm_fn()` and `_flash_attn_3_fn()` lazy probes, and dispatch non-packed SM90+ BF16/FP16 attention in `AttentionBlock.forward` to FA3 when installed.
4. **`tests/test_cuda_moe.py` & `tests/test_cuda_distributed.py`**
   - Add unit tests for `ParallelConfig.decoupled_dp`, `_quantize_fp8_weight_cached` version-bump invalidation, and lazy `_deepgemm_grouped_mm_fn()` / `_flash_attn_3_fn()` probes.
