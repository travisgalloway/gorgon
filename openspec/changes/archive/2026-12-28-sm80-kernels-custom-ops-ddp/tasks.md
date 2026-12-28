# Tasks: SM80 Kernels, Pipelined DDP Sync & Sharded DDP Muon (`#618`)

- [x] 1. Add `_get_sm_count` cache and `_triton_gmm_tile_config` (`128x128x64` for large MoE GEMMs) in `src/model/cuda_backend.py`.
- [x] 2. Pipeline `sync_unsharded_dp_grads` with `async_op=True` in `src/model/cuda_distributed.py`.
- [x] 3. Add DP-sharded plain-DDP Polar Express (`dp_group` + `all_gather_into_tensor`) in `src/model/cuda_muon.py` and wire in `scripts/train_dist.py`.
- [x] 4. Add 2-rank gloo parity test in `tests/test_cuda_distributed.py` and verify `pytest tests/test_import_guard.py tests/test_cuda_distributed.py tests/test_cuda_muon.py` passes.
