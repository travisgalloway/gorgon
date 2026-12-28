# Proposal

## Why

On 8× A100 SXM4 (`sm_80`), `_launch_triton_gmm_fwd` queries `torch.cuda.get_device_properties().multi_processor_count` on every MoE GEMM launch and hardcodes `64x64x64` tiles; meanwhile `--dp-mode ddp` / `sync_unsharded_dp_grads` blocks serially on every 64 MB `dist.all_reduce` bucket, and plain-DDP `Muon` duplicates Polar Express orthogonalization on all 8 ranks (issue `#618`).

## What Changes

- Cache `multi_processor_count` per CUDA device and select higher-throughput `128x128x64` (`num_warps=8`) tiles for large MoE GEMMs (`K >= 128, N >= 128`) in `src/model/cuda_backend.py::_launch_triton_gmm_fwd` and `_launch_triton_gmm_db`.
- Pipeline `sync_unsharded_dp_grads` in `src/model/cuda_distributed.py` using `dist.all_reduce(..., async_op=True)` across buckets so collective launches overlap with bucket packing and prior reductions.
- Add optional DP-sharded Polar Express orthogonalization (`dp_group` + `dist.all_gather_into_tensor`) for plain-DDP 2D parameters in `src/model/cuda_muon.py` and wire it in `scripts/train_dist.py` when `--dp-mode ddp` and `dp_size > 1`.

## Capabilities

### New Capabilities
- `training/sm80-kernels-custom-ops-ddp`: Cached SM80 Triton grouped-GEMM tile selection, async-pipelined unsharded/DDP bucketed gradient sync, and DP-sharded plain-DDP Muon orthogonalization.

### Modified Capabilities
<!-- None -->

## Impact

- **Code:** `src/model/cuda_backend.py`, `src/model/cuda_distributed.py`, `src/model/cuda_muon.py`, `scripts/train_dist.py`, `tests/test_cuda_muon.py`, `tests/test_cuda_distributed.py`.
- **Issue:** Closes `#618`.
