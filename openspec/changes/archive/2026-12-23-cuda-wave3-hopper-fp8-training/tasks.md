# Tasks: CUDA Wave 3 — Opt-In Hopper SM 9.0 FP8 Training (`torchao` + `torch._scaled_grouped_mm`)

## 1. Config & CLI Plumbing

- [x] 1.1 Add `fp8_training: bool = False` (requiring `precision == "bf16"` when `True`) to `MambaConfig` in `src/model/blocks.py` and `--fp8` to `scripts/train_dist.py`. Verify config validation in `tests/test_cuda_moe.py`.

## 2. Precision-Safe `torchao` Dense FP8 & Rowwise `_scaled_grouped_mm`

- [x] 2.1 Add `is_fp8_eligible_linear` and `apply_fp8_training` in `src/model/cuda_distributed.py`, wire `apply_fp8_training` before `wrap_backbone` in `scripts/train_dist.py` when `cfg.fp8_training` is `True`, and add `_scaled_grouped_mm_fn` + `_fp8_rowwise_grouped_mm` in `src/model/cuda_backend.py` wired into `_Fused3DExperts.forward`. Add unit tests in `tests/test_cuda_moe.py`.

## 3. Verification

- [x] 3.1 Run `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_moe.py -q -rs` and confirm all tests pass.
