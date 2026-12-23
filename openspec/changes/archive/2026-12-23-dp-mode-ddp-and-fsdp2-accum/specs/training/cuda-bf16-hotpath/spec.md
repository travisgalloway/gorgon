## ADDED Requirements

### Requirement: FSDP2 ZeRO-2 Reshard Deferral Across Gradient Accumulation
When `wrap_backbone` wraps a model in ZeRO-2 mode (`reshard_after_forward=False`), `_accumulate_and_step` with `len(micro_batches) > 1` MUST call `set_reshard_after_backward(is_last)` on every FSDP2 module supporting it (restoring `True` in `finally:`) so unsharded weights stay resident across microbatches `0..n-2` instead of re-running `all_gather` on every microbatch. Under ZeRO-3 (`reshard_after_forward=True`), `set_reshard_after_backward` MUST NOT be disabled.

#### Scenario: ZeRO-2 grad_accum defers reshard until final microbatch
- **WHEN** `_accumulate_and_step` runs `n=3` microbatches on a ZeRO-2 FSDP2 model (`_fsdp_reshard_after_forward == False`)
- **THEN** `set_reshard_after_backward` is called with `[False, False, True]` (and restored to `True` in `finally:`), matching `set_requires_gradient_sync`.

#### Scenario: ZeRO-3 grad_accum preserves per-microbatch reshard
- **WHEN** `_accumulate_and_step` runs `n=3` microbatches on a ZeRO-3 FSDP2 model (`_fsdp_reshard_after_forward == True`)
- **THEN** `set_reshard_after_backward` is NOT called with `False`.

### Requirement: Opt-In Replicated DDP Mode with Coalesced Bucketed Gradient Sync
`wrap_backbone` MUST accept `dp_mode: str = "fsdp2"` (`"fsdp2"` or `"ddp"`) and `scripts/train_dist.py` MUST expose `--dp-mode {fsdp2,ddp}` (default `"fsdp2"`). Under `dp_mode="ddp"`, `wrap_backbone` MUST skip `fully_shard` and register all trainable parameters for deferred coalesced bucketed `all_reduce` averaging in `sync_unsharded_dp_grads` once per optimizer step.

#### Scenario: DDP mode skips FSDP2 wrapping and averages gradients in buckets
- **WHEN** `wrap_backbone(model, mesh, dp_mode="ddp")` runs with `mesh.size() > 1`
- **THEN** no parameter is converted to `DTensor`, all trainable parameters are registered in `model._unsharded_dp_sync`, and `sync_unsharded_dp_grads(model)` averages gradients across DP ranks via bucketed flat `all_reduce`.

#### Scenario: Invalid dp_mode raises ValueError
- **WHEN** `wrap_backbone(model, mesh, dp_mode="invalid")` is called
- **THEN** a `ValueError` is raised listing the supported modes (`"fsdp2"`, `"ddp"`).
