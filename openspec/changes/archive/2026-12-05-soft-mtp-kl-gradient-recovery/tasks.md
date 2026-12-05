# Tasks

## 1. Configuration & Hardware Seam Contract

- [x] 1.1 Add `mtp_soft_kl_weight: float = 0.0` with finite `[0.0, 1.0]` validation (`__post_init__` and `validate()`) to `MambaConfig` in `src/model/blocks.py`, extend `ModelInterface.forward_with_mtp` in `src/model/interface.py` with optional `soft_kl_scales: Optional[Sequence[float]] = None`, and add config validation tests in `tests/test_mtp.py`; verify with `.venv/bin/python -m pytest tests/test_mtp.py -k config` and `.venv/bin/python -m pytest tests/test_import_guard.py`.

## 2. CUDA/PyTorch Soft-MTP KL Gradient Recovery

- [x] 2.1 Implement straight-through fp32 KL gradient recovery (`h_ntp = _f32(h_trunk) + sum_k pad_left(c_k * (next_h_k.detach() - next_h_k), k)`) in `CUDAMambaModel.forward_with_mtp` (`src/model/cuda_backend.py`) and wire SFT mask-adjusted `soft_kl_scales` in `make_sft_train_step` (`src/model/cuda_train_step.py`).
- [x] 2.2 Add CUDA/PyTorch unit tests in `tests/test_mtp.py` verifying forward bit-exactness, zero extra vocab-sized logit matrices, exact KL gradient recovery against explicit `KL(sg(q) || p_k)` in pretraining and masked SFT, and finite gradients without fp16 loss-scale collapse; verify with `.venv/bin/python -m pytest tests/test_mtp.py -k cuda`.

## 3. MLX Soft-MTP KL Gradient Recovery & Cross-Backend Parity

- [x] 3.1 Implement straight-through fp32 KL gradient recovery (`h_ntp = _f32(h_trunk) + sum_k pad_left(c_k * (mx.stop_gradient(next_h_k) - next_h_k), k)`) in `MLXMambaModel.forward_with_mtp` (`src/model/mlx_backend.py`) and wire SFT mask-adjusted `soft_kl_scales` in `make_sft_train_step` (`src/model/mlx_train_step.py`).
- [x] 3.2 Add MLX unit tests and CUDA-vs-MLX fp32 Soft-MTP gradient parity tests in `tests/test_mtp.py`; verify with `.venv/bin/python -m pytest tests/test_mtp.py`.

## 4. Living Docs & Full Verification

- [x] 4.1 Update `docs/feature-matrix.md` (`MODEL-18`) and `docs/test-plan.md` to record shipped Soft-MTP KL gradient recovery, then run `.venv/bin/python -m pytest tests/test_mtp.py tests/test_import_guard.py tests/test_forward_step_parity.py -q` and `.venv/bin/python -m pytest -q -rs`.
