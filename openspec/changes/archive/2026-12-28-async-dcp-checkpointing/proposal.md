# Proposal

## Why

`save_resume_dcp` in `src/model/cuda_distributed.py` currently flushes the CUDA caching allocator (`torch.cuda.empty_cache()`) and executes a blocking `dcp.save(...)` while `scripts/train_dist.py` blocks all ranks on `bg_sync.wait_idle()` because DCP writes directly into a single `resume_root` directory. Switching to asynchronous DCP checkpointing (`dcp.async_save` with cached save plans and pinned staging) paired with double-buffered DCP slots eliminates multi-minute GPU pauses every checkpoint interval (+2–10% wall-clock throughput; issue `#616`).

## What Changes

- Replace blocking `dcp.save` and `torch.cuda.empty_cache()` in `src/model/cuda_distributed.py` with an opt-in async DCP saver (`save_resume_dcp_async` / `AsyncDCPCheckpointer`) using `torch.distributed.checkpoint.async_save`, `DefaultSavePlanner(enable_plan_caching=True)` (when supported), and pinned-memory `DefaultStager` (when available), with clean fallback to synchronous `dcp.save` on older PyTorch builds or when disabled.
- Add double-buffered DCP slot rotation (`dcp-slot-a` / `dcp-slot-b` with an atomic `DCP_LATEST` pointer file) so `BackgroundCheckpointSync` can upload slot A while the next async DCP save writes into slot B without blocking on `bg_sync.wait_idle()`.
- Update `load_resume_dcp` and `has_resume_dcp` to resolve both double-buffered `DCP_LATEST` slots and legacy flat `resume_root/dcp_meta.json` bundles seamlessly (100% backwards-compatible).
- Wire `--async-dcp` (and `--dcp-double-buffer`) into `scripts/train_dist.py`, draining any in-flight async save future before emergency `SIGTERM` teardown and normal run completion.

## Capabilities

### New Capabilities
- `training/async-dcp-checkpointing`: Asynchronous PyTorch DCP checkpointing with cached save plans, double-buffered slot rotation (`dcp-slot-a`/`dcp-slot-b` + atomic `DCP_LATEST`), clean future draining on exit/preemption, and backwards-compatible resume resolution.

### Modified Capabilities
<!-- None -->

## Impact

- **Code:** `src/model/cuda_distributed.py`, `scripts/train_dist.py`, `tests/test_cuda_distributed.py`, `docs/infrastructure.md`.
- **Scope / Non-goals:** Keeps portable seam (`tests/test_import_guard.py`) intact; does not alter portable `weights.safetensors` layout or `src/train/checkpoint.py::CheckpointStore`.
- **Issue:** Closes `#616`.
