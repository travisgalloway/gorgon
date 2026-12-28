# Tasks: Async DCP Checkpointing (`#616`)

- [x] 1. Implement `_resolve_dcp_slot`, atomic `dcp_meta.json` / `DCP_LATEST` commit helpers, remove `torch.cuda.empty_cache()` in `save_resume_dcp`, and add `AsyncDCPCheckpointer` (with `dcp.async_save`, cached `DefaultSavePlanner`, double-buffered `dcp-slot-a`/`dcp-slot-b` rotation, and clean `wait()`/`drain()`) in `src/model/cuda_distributed.py`.
- [x] 2. Wire `--async-dcp` and `--dcp-double-buffer` CLI flags and clean `drain()` on exit/preemption into `scripts/train_dist.py`.
- [x] 3. Add unit tests in `tests/test_cuda_distributed.py` covering async save + drain, double-buffered slot rotation, atomic `DCP_LATEST` resume, legacy flat resume compatibility, and `ep_size` guard.
- [x] 4. Verify `pytest tests/test_import_guard.py tests/test_cuda_distributed.py` passes with 0 failures.
