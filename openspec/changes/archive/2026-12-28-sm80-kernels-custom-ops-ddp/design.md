# Design: SM80 Kernels, Pipelined DDP Sync & Sharded DDP Muon (`#618`)

## Architecture

```mermaid
flowchart LR
    MoE["SM80 MoE Grouped GEMM"] --> Tile["_triton_gmm_tile_config + cached sm_count"]
    DDP["DDP / Unsharded Grads"] --> AsyncAR["Pipelined dist.all_reduce(async_op=True) per bucket"]
    AsyncAR --> Wait["Wait FIFO + mul_(1/dp) + copy_"]
    Muon["Plain-DDP Muon (dp_group)"] --> Shard["Each rank runs Polar Express on ceil(C/S) matrices"]
    Shard --> Gather["dist.all_gather_into_tensor"]
```

## Key File Changes

1. **`src/model/cuda_backend.py`**
   - Add `_SM_COUNT_CACHE: dict[str, int]` and `_get_sm_count(device)` + `_triton_gmm_tile_config(k_dim, n_dim)`.
   - Use `_get_sm_count` and `_triton_gmm_tile_config` in `_launch_triton_gmm_fwd` and `_launch_triton_gmm_db`.
2. **`src/model/cuda_distributed.py`**
   - Refactor `sync_unsharded_dp_grads` to issue `dist.all_reduce(..., op=dist.ReduceOp.SUM, group=dp_group, async_op=True)` for each bucket as it fills, appending `(work, items, flat)` to `pending`, then draining `pending` in order.
3. **`src/model/cuda_muon.py` & `scripts/train_dist.py`**
   - Add `dp_group=None` to `Muon.__init__`.
   - In `Muon.step()` `plain_buckets`, when `self._dp_group is not None` and `dist.is_initialized()` and `dist.get_world_size(self._dp_group) > 1`, shard each chunk of `C` matrices across `S` ranks (`c_per_rank = (C + S - 1) // S`), compute `_polar_express_batched` on only `owned`, and `dist.all_gather_into_tensor` across `self._dp_group`.
   - Pass `dp_group=(mesh["dp"].get_group() if args.dp_mode == "ddp" and pcfg.dp_size > 1 else None)` in `scripts/train_dist.py`.
4. **`tests/test_cuda_distributed.py`**
   - Add 2-rank gloo parity test for DP-sharded plain-DDP `Muon` and tile config unit assertions.
