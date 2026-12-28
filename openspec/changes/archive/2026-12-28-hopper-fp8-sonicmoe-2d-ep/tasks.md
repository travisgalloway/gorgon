# Tasks: Hopper FP8 Weight Cache, FA3/DeepGEMM Probes & Decoupled 2D EP (`#619`)

- [x] 1. Add `decoupled_dp`, `dense_dp_size`, `moe_dp_size`, and `dense_dp_rank()` to `ParallelConfig` in `src/train/parallel.py` and wire `--ep-decoupled-dp` in `scripts/train_dist.py`.
- [x] 2. Add `_quantize_fp8_weight_cached` (keyed by weight `_version`) in `_Fp8RowwiseGroupedMM` plus lazy `_deepgemm_grouped_mm_fn()` and `_flash_attn_3_fn()` probes in `src/model/cuda_backend.py`.
- [x] 3. Add unit tests in `tests/test_cuda_moe.py` covering `ParallelConfig.decoupled_dp`, `_quantize_fp8_weight_cached` version invalidation, and lazy Hopper probes.
- [x] 4. Verify `pytest tests/test_import_guard.py tests/test_cuda_moe.py tests/test_cuda_distributed.py` passes with 0 failures.
