# Proposal

## Why

The `4× H200 NV18` and `8× RTX PRO 6000` shootouts (`d4f60e7`) exposed an ~8s/step multi-GPU FSDP2 bottleneck: `wrap_backbone` creates ~115 fine-grained `fully_shard` units per model, and during `grad_accum > 1` `_accumulate_and_step` only defers `set_requires_gradient_sync(is_last)` without deferring `set_reshard_after_backward(is_last)`. As a result, FSDP2 reshards and re-all-gathers all 115 units on every single microbatch (`920 FSDP::all_gather` calls/step at `ga=8`), cutting per-GPU throughput on `4× H200 NV18` from `19,866` down to `5,780 tok/s/GPU` (3.4× regression). Deferring FSDP2 backward resharding across `grad_accum` microbatches in ZeRO-2 mode and adding an opt-in `--dp-mode ddp` (bucketed once-per-step gradient `all_reduce`, zero `all_gather`s) eliminates this multi-GPU communication tax for Stage 1 (#573).

## What Changes

- **Defer FSDP2 `set_reshard_after_backward(is_last)` across `grad_accum` (`src/model/cuda_distributed.py`, `src/model/cuda_train_step.py`)**:
  - Record `model._fsdp_reshard_after_forward = reshard_after_forward` in `wrap_backbone`.
  - In `_accumulate_and_step`, when `n > 1` and `not getattr(model, "_fsdp_reshard_after_forward", True)` (ZeRO-2 default), call `m.set_reshard_after_backward(is_last)` alongside `m.set_requires_gradient_sync(is_last)` (restoring `True` in `finally:`), keeping BF16 unsharded weights resident across microbatches `0..n-2` and cutting `FSDP::all_gather` calls by `ga`× while retaining 8-way sharded Muon optimizer updates.
- **Opt-in `--dp-mode ddp` with coalesced bucketed gradient `all_reduce` (`src/model/cuda_distributed.py`, `scripts/train_dist.py`)**:
  - Add `dp_mode: str = "fsdp2"` (`"fsdp2" | "ddp"`) to `wrap_backbone` and `--dp-mode {fsdp2,ddp}` to `scripts/train_dist.py`.
  - Under `dp_mode="ddp"`, skip `fully_shard` completely (zero `FSDP::all_gather` / `DTensor` overhead) and synchronize gradients via coalesced flat-buffer bucketed `all_reduce` in `sync_unsharded_dp_grads` once per optimizer step.
  - Validate `dp_mode` and document both modes in `docs/usage.md`.

### Non-Goals

- Changing model architecture, portable `safetensors` weight layout, or FP32 parity.
- Changing the default `dp_mode="fsdp2"` for existing configs and tests.

### Affected GitHub Issues

- `#573` (Gorgon 0.1.0 Stage 1 Pretraining)

## Capabilities

### New Capabilities

*(None — extends `training/cuda-bf16-hotpath`.)*

### Modified Capabilities

- `training/cuda-bf16-hotpath`: Add requirements for FSDP2 ZeRO-2 `set_reshard_after_backward` deferral across `grad_accum` microbatches and opt-in `--dp-mode ddp` with coalesced bucketed gradient `all_reduce`.

## Impact

- **Code:** `src/model/cuda_distributed.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`.
- **Tests:** `tests/test_cuda_moe.py`, `tests/test_cuda_distributed.py`, `tests/test_import_guard.py`.
- **Docs:** `docs/usage.md`.
