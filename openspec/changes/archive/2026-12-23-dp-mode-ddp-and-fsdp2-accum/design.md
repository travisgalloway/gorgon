# Design

## Context

See `proposal.md` for motivation. Multi-GPU FSDP2 wrapping lives in `src/model/cuda_distributed.py`, gradient accumulation in `src/model/cuda_train_step.py`, and CLI flags in `scripts/train_dist.py`. All three are CUDA-only backend/entry-point files, keeping portable modules above `src/model/interface.py` untouched.

```mermaid
flowchart LR
    CLI["scripts/train_dist.py<br/>--dp-mode {fsdp2,ddp}"] --> WRAP["wrap_backbone(model, mesh, dp_mode=...)"]
    WRAP -->|fsdp2 ZeRO-2| ACCUM_FSDP["_accumulate_and_step<br/>set_requires_gradient_sync(is_last)<br/>set_reshard_after_backward(is_last)"]
    WRAP -->|ddp| ACCUM_DDP["_accumulate_and_step<br/>0 all_gathers + bucketed all_reduce once/step"]
```

## Goals / Non-Goals

**Goals:**
- Reduce FSDP2 ZeRO-2 `all_gather` calls by `ga`× (e.g., `8×` at `ga=8`) while preserving 8-way sharded Muon optimizer updates and DCP checkpointing.
- Provide `--dp-mode ddp` for 96–141 GB GPUs with zero FSDP2 hooks, zero `all_gather`s, and bucketed flat-buffer `all_reduce` once per optimizer step.
- Preserve exact gradient averaging parity (`sum / dp_size`), DCP save/load, and portable weight export under both modes.

**Non-Goals:**
- Wrapping with `torch.nn.parallel.DistributedDataParallel` (which introduces `.module` indirection and breaks `model.forward_hidden` / `model.layers` / `Muon` / `DCP` assumptions).

## Decisions

1. **FSDP2 `set_reshard_after_backward(is_last)` deferral** (`src/model/cuda_train_step.py`):
   - *Decision:* Store `model._fsdp_reshard_after_forward = bool(reshard_after_forward)` in `wrap_backbone`. In `_accumulate_and_step`, when `n > 1` and `not getattr(model, "_fsdp_reshard_after_forward", True)`, call `m.set_reshard_after_backward(is_last)` on all FSDP2 modules supporting it and restore `True` in `finally:`.
   - *Rationale:* Keeps unsharded BF16 parameters resident across microbatches `0..n-2` so only microbatch `0` executes `all_gather`, while microbatch `n-1` runs `reduce_scatter` + `reshard` for the sharded optimizer step.

2. **Flat-buffer bucketed `sync_unsharded_dp_grads` + `dp_mode="ddp"`** (`src/model/cuda_distributed.py`):
   - *Decision:* Under `dp_mode="ddp"`, skip all `fully_shard` calls and attach all trainable parameters (`p.requires_grad`) to `model._unsharded_dp_sync` (preserving `_muon_transposed` / `_muon_split_last_dim` attributes on `_Fused3DExperts` naturally). Upgrade `sync_unsharded_dp_grads` to group gradients by `(device, dtype)` into ~64 MiB flat contiguous buckets, run async `dist.all_reduce(bucket, SUM, async_op=True)`, scale by `1 / dp_size`, and copy back into each `p.grad`.
   - *Rationale:* Avoids launching 350+ individual tiny `all_reduce` collectives (critical on PCIe Gen5 8× nodes) while keeping exact `model` object identity and full compatibility with `save_resume_dcp` / `load_resume_dcp` / `Muon`.

## Risks / Trade-offs

- [DDP VRAM footprint on 96 GB GPUs] → Static DDP state for 5.1B params is ~60–72 GB, leaving ~24–36 GB for activations (`ckpt=every_2` or `full` fits cleanly; `fsdp2` ZeRO-2 with reshard deferral remains the default and shards optimizer state 8 ways).
- [Temporary flat bucket memory in `sync_unsharded_dp_grads`] → Cap bucket size at 64 MiB (`16M` fp32 elements) and process sequentially or in small waves so peak extra VRAM is `<= 128 MiB`.
