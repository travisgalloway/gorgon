# Tasks

## 1. FSDP2 ZeRO-2 `set_reshard_after_backward` Deferral

- [x] 1.1 Record `model._fsdp_reshard_after_forward = bool(reshard_after_forward)` in `wrap_backbone` (`src/model/cuda_distributed.py`) and update `_accumulate_and_step` (`src/model/cuda_train_step.py`) to call `set_reshard_after_backward(is_last)` across `n > 1` microbatches when `not getattr(model, "_fsdp_reshard_after_forward", True)` (restoring `True` in `finally:`); add unit tests for both ZeRO-2 and ZeRO-3 (`pytest tests/test_cuda_moe.py -k reshard_after_backward`).

## 2. Opt-In `--dp-mode ddp` with Coalesced Bucketed Gradient Sync

- [x] 2.1 Add `dp_mode: str = "fsdp2"` (`"fsdp2" | "ddp"`) to `wrap_backbone`, upgrade `sync_unsharded_dp_grads` to coalesce gradients by `(device, dtype)` into `<= 64 MiB` flat buckets in `src/model/cuda_distributed.py`, expose `--dp-mode {fsdp2,ddp}` in `scripts/train_dist.py`, update `docs/usage.md`, and verify with unit tests (`pytest tests/test_import_guard.py tests/test_cuda_moe.py tests/test_cuda_distributed.py -q`).
