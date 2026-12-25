# Tasks

## 1. Persistent Triton Grouped-GEMM Kernel & Dispatch

- [x] 1.1 Implement `_triton_grouped_mm(a, b, *, offs)` (`_TritonGroupedMM` `torch.autograd.Function` + persistent `fwd/dA` and `dB` Triton kernels) in `src/model/cuda_backend.py`, wire automatic fallback and `GORGON_FORCE_TRITON_GROUPED_MM=1` in `_grouped_mm_fn()`, bypass redundant empty-expert host filtering when `gmm_fn is _triton_grouped_mm`, and add unit tests covering dispatch precedence and CPU/CUDA contract checks (`pytest tests/test_cuda_moe.py -k triton_grouped_mm`).

## 2. Shootout Log Fixes (NCCL `device_id` & `--profile-trace`)

- [x] 2.1 Update `init_distributed()` in `src/model/cuda_distributed.py` to set the CUDA device and pass `device_id` to `dist.init_process_group` on CUDA when supported; add unit test verifying `device_id` forwarding (`pytest tests/test_cuda_moe.py -k nccl_device_id`).
- [x] 2.2 Gate `export_chrome_trace` behind `--profile-trace` (default `False`) in `scripts/train_dist.py` (`_wrap_profiled_train_step`), update `docs/usage.md` with `--profile-trace` and `GORGON_FORCE_TRITON_GROUPED_MM=1`, and verify tests (`pytest tests/test_import_guard.py tests/test_cuda_moe.py -q`).
