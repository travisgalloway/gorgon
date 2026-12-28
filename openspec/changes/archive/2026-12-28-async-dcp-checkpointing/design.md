# Design: Async DCP Checkpointing & Double-Buffered Slots (`#616`)

## Architecture

```mermaid
flowchart LR
    Step["Training Step (on_checkpoint)"] --> Drain["Drain prior AsyncDCPCheckpointer future"]
    Drain --> Slot{"Select inactive slot\ndcp-slot-a / dcp-slot-b"}
    Slot --> Stage["dcp.async_save + DefaultSavePlanner(enable_plan_caching=True)"]
    Stage --> Train["Resume training immediately"]
    Stage -.-> BgWrite["Background DCP write"]
    BgWrite --> Meta["Write dcp_meta.json + atomic os.replace(DCP_LATEST)"]
    Meta --> R2["BackgroundCheckpointSync.submit(resume_root)"]
```

## Key File Changes

1. **`src/model/cuda_distributed.py`**
   - Remove `torch.cuda.empty_cache()` from `save_resume_dcp` (eliminates full GPU sync and caching allocator flush).
   - Add `_resolve_dcp_slot(path: str) -> str`: if `<path>/DCP_LATEST` exists and points to a valid subdirectory (`dcp-slot-a` or `dcp-slot-b`), return that slot directory; otherwise return `path` (legacy flat layout).
   - Update `has_resume_dcp(path)` and `load_resume_dcp(...)` to use `_resolve_dcp_slot(path)`.
   - Add `AsyncDCPCheckpointer`:
     - Tracks `_pending_future`, `_pending_commit` (`slot_dir`, `meta`, `on_committed` callback), `_next_slot_idx`, and an optional cached `DefaultSavePlanner(enable_plan_caching=True)` (probed via `inspect.signature` for PyTorch version safety).
     - `save(model, optimizer, resume_root, *, step, world_size, ep_size, extra=None, on_committed=None)`:
       1. Drains any prior pending future via `wait()` (committing its `dcp_meta.json` + atomic `DCP_LATEST` + invoking `on_committed`).
       2. Selects target slot (`dcp-slot-a` / `dcp-slot-b` when `double_buffer=True`, else `resume_root`).
       3. Calls `dcp.async_save(state, checkpoint_id=target_dir, save_planner=planner)` when `async_save=True` and `hasattr(dcp, "async_save")`, else `dcp.save(...)`.
       4. If synchronous, commits immediately; if asynchronous, stores the future and returns immediately so training resumes.
     - `wait()` / `drain()`: awaits `_pending_future.result()`, writes `<target_dir>/dcp_meta.json` atomically on rank 0, atomically updates `<resume_root>/DCP_LATEST` on rank 0 when `double_buffer=True`, and invokes `on_committed`.
2. **`scripts/train_dist.py`**
   - Add CLI flags `--async-dcp` (`action=argparse.BooleanOptionalAction, default=False` for backwards compat) and `--dcp-double-buffer` (`action=argparse.BooleanOptionalAction, default=False`).
   - Instantiate `AsyncDCPCheckpointer(async_save=args.async_dcp, double_buffer=args.dcp_double_buffer)` when either flag is enabled; drain it in `finally` before teardown/emergency sync and before final portable consolidation.
3. **`tests/test_cuda_distributed.py`**
   - Add gloo/single-rank unit tests verifying `AsyncDCPCheckpointer` async save + drain, double-buffered slot rotation (`dcp-slot-a` -> `dcp-slot-b`), atomic `DCP_LATEST` pointer updates, backwards-compatible legacy flat DCP load, and `ep_size` mismatch rejection.
