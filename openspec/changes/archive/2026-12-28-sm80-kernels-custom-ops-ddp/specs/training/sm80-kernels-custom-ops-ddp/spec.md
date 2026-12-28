# training/sm80-kernels-custom-ops-ddp Specification

## Purpose

Improve SM80 A100 MoE Triton grouped-GEMM dispatch, overlap bucketed DDP/unsharded gradient synchronization, and shard plain-DDP Muon Polar Express orthogonalization across data-parallel ranks while preserving exact numerical parity.

## ADDED Requirements

### Requirement: Cached device SM count and shape-aware Triton grouped-GEMM tiles
`_launch_triton_gmm_fwd` and `_launch_triton_gmm_db` in `src/model/cuda_backend.py` SHALL cache `multi_processor_count` per CUDA device and select `128x128x64` (`num_warps=8`) tiles for large MoE matrices (`K >= 128` and `N >= 128`), falling back to `64x64x64` (`num_warps=4`) for smaller shapes.

#### Scenario: Tile selector picks larger tiles for production MoE shapes
- **WHEN** `_triton_gmm_tile_config(k_dim, n_dim)` is queried for `K=1536, N=2048` vs `K=32, N=64`
- **THEN** it returns `(128, 128, 64, 8)` for `K=1536, N=2048` and `(64, 64, 64, 4)` for `K=32, N=64`

### Requirement: Async-pipelined bucketed DDP/unsharded gradient sync
`sync_unsharded_dp_grads` in `src/model/cuda_distributed.py` SHALL launch `dist.all_reduce(..., async_op=True)` across all prepared buckets before awaiting handles, scaling by `1 / dp_size`, and copying gradients back, matching synchronous all-reduce bit-for-bit.

#### Scenario: Pipelined bucket sync matches synchronous average
- **WHEN** `sync_unsharded_dp_grads` runs across 2 gloo ranks with multiple gradient buckets
- **THEN** every parameter gradient equals the exact mean across ranks

### Requirement: DP-sharded plain-DDP Muon orthogonalization
`Muon` in `src/model/cuda_muon.py` SHALL accept an optional `dp_group` process group; when `dp_group` has `world_size > 1`, plain 2D parameter buckets SHALL shard Polar Express orthogonalization evenly across DP ranks and synchronize updates via `dist.all_gather_into_tensor`, matching single-rank Muon updates within fp32 tolerance.

#### Scenario: DP-sharded plain-DDP Muon matches unsharded Muon
- **WHEN** `Muon(..., dp_group=dp_group)` steps across 2 gloo ranks on replicated 2D parameters
- **THEN** updated weights on both ranks match a single-rank `Muon` step within `<= 1e-5`
