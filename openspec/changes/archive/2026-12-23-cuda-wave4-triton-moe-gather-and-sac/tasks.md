# Tasks: CUDA Wave 4 — Zero-Atomic Triton MoE Gather/Weighted-Unpermute, `_record_qk_max` VRAM Fix, and Op-Level SAC

## 1. `_record_qk_max` Dynamo Isolation & Last-Microbatch Gating

- [x] 1.1 Decorate `AttentionBlock._record_qk_max` with `@_dynamo_disable` in `src/model/cuda_backend.py`, gate calls on `getattr(self, "_track_qk_max_now", True)` (synced from `model._track_qk_max_now` in `_accumulate_and_step` on `is_last`), and add a unit test in `tests/test_cuda_moe.py`.

## 2. Zero-Atomic Triton MoE Gather & Fused Weighted-Unpermute Custom Ops

- [x] 2.1 Implement and register `gorgon::triton_moe_gather` and `gorgon::triton_moe_weighted_unpermute` (with `register_fake` and `register_autograd`) in `src/model/cuda_backend.py`, wire into `MoEBlock._moe_gather` on CUDA BF16 training (opt-out via `GORGON_DISABLE_TRITON_MOE_PERMUTE=1`), and add fake-tensor + CUDA parity tests in `tests/test_cuda_moe.py`.

## 3. Op-Level SAC (`--grad-checkpoint-mode sac`)

- [x] 3.1 Add `"sac"` to `MambaConfig.grad_checkpoint_mode` (`src/model/blocks.py`), `scripts/train_dist.py`, and `_layer_forward` / `_layer_forward_delta*` (`src/model/cuda_backend.py`) using `create_selective_checkpoint_contexts`. Add unit tests in `tests/test_cuda_moe.py` and verify with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_moe.py`.
