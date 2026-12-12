# Design

## Context

See `proposal.md` for motivation and scope (GitHub Issue `#480`, `docs/design/23-model-verification-strategy.md` Stage 1 / Priority 1).

Static audit of `src/model/cuda_backend.py`, `src/model/cuda_distributed.py`, `src/model/cuda_train_step.py`, and `tests/test_cuda_distributed.py` revealed three concrete technical gaps:

1. **Non-differentiable EP all-to-all (`src/model/cuda_backend.py:1782-1813`)**: `MoEBlock._moe_gather_ep` calls raw `dist.all_to_all_single` for both the token-dispatch hop (`sorted_x -> recv_x`) and the output-combine hop (`out_recv_order -> out_sorted`). Raw `dist.all_to_all_single` is an in-place collective outside PyTorch autograd, so `out_sorted.requires_grad` is `False` — routed expert parameters receive `grad=None` and input activations lose expert-path gradients.
2. **Unreduced `model.norm_f` gradients under FSDP2 (`src/model/cuda_distributed.py:130-147`)**: `wrap_backbone` wraps `model.layers`, `model.engram_blocks`, `model.embedding`, and `model.lm_head` with `fully_shard`, but leaves `model.norm_f` unsharded and unwrapped (no root `fully_shard(model)` is possible because `CUDAMambaModel` inherits `ABC`). Under `dp_size > 1` with split micro-batches, `model.norm_f.weight.grad` is never all-reduced across `mesh["dp"]`, causing rank divergence.
3. **EP expert gradient scaling & global grad norm under combined FSDP2 + EP (`src/model/cuda_distributed.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`)**:
   - In `scripts/train_dist.py`, `ParallelConfig(world_size, ep_size)` assigns `dp_rank = rank // ep_size`, so all `ep_size` ranks in the same EP group process the identical `dp_rank` batch. Through `_moe_gather_ep`, each local routed expert receives `ep_size` copies of that batch's tokens, inflating local routed expert gradients by a factor of `ep_size` relative to non-expert gradients.
   - `_global_grad_norm(params)` in `src/model/cuda_train_step.py:34-37` calls `torch.stack([g.detach().float().pow(2).sum() for g in leaves])`, which (a) can mix `DTensor` scalars with plain `Tensor` scalars if any param is unsharded, and (b) under `ep_size > 1`, only sums local routed experts rather than all `E` experts across `ep_group`, causing `grad_clip` to compute a smaller norm than the 1-rank reference.

All changes stay strictly below the hardware seam (`src/model/cuda_*.py`) and in `tests/test_cuda_distributed.py` + `docs/test-plan.md`, keeping `tests/test_import_guard.py` untouched and green.

## Goals / Non-Goals

**Goals:**
- Restore exact autograd backward propagation through both EP `all_to_all_single` exchanges in `MoEBlock._moe_gather_ep`.
- Ensure every trainable parameter (including `model.norm_f`) has matching full-tensor gradients between 2-rank FSDP2 and 1-rank reference on split global batches.
- Ensure combined FSDP2 + EP + `HybridOptimizer` (Muon + AdamW) multi-step training (with `grad_clip`) matches a 1-rank reference on identical global batches in fp32 (`rtol=1e-4, atol=1e-5`).
- Close the V5 and V6 verification gaps in `tests/test_cuda_distributed.py` so regressions fail loudly on Linux `cuda-cpu` CI.

**Non-Goals:**
- Changing the `ParallelConfig` / `dp_rank = rank // ep_size` data-sharding layout in `scripts/train_dist.py` (keep existing DP-replica-per-EP-group contract and scale routed expert gradients cleanly).
- Modifying portable modules above `src/model/interface.py`.
- Re-enabling `tests/test_cuda_distributed.py` on macOS CI (`#322`).

## Architecture & Dataflow

```mermaid
flowchart LR
    subgraph Forward["EP Forward (_moe_gather_ep)"]
        X["sorted_x (N*k, D)"] --> A1["_AllToAllSingle.apply<br/>in=send_list, out=recv_list"]
        A1 --> E["Local Experts<br/>self.experts[gid]"]
        E --> A2["_AllToAllSingle.apply<br/>in=recv_list, out=send_list"]
        A2 --> OUT["out_sorted -> gate combine"]
    end

    subgraph Backward["EP Backward (Autograd)"]
        GOUT["dL/dout_sorted"] --> B2["dist.all_to_all_single<br/>in=send_list, out=recv_list"]
        B2 --> BE["Expert weight grads + dL/drecv_x"]
        BE --> B1["dist.all_to_all_single<br/>in=recv_list, out=send_list"]
        B1 --> GX["dL/dsorted_x -> dL/dxn"]
    end
```

```mermaid
flowchart TD
    subgraph Mesh["2D DeviceMesh (dp_size=2, ep_size=2)"]
        R0["Rank 0 (dp=0, ep=0)<br/>Experts 0,1"]
        R1["Rank 1 (dp=0, ep=1)<br/>Experts 2,3"]
        R2["Rank 2 (dp=1, ep=0)<br/>Experts 0,1"]
        R3["Rank 3 (dp=1, ep=1)<br/>Experts 2,3"]
        R0 <-->|"EP all-to-all"| R1
        R2 <-->|"EP all-to-all"| R3
        R0 <-->|"FSDP2 dp shard"| R2
        R1 <-->|"FSDP2 dp shard"| R3
    end
```

## Decisions

### Decision 1: Custom `_AllToAllSingle(torch.autograd.Function)` in `src/model/cuda_backend.py`
- **Choice**: Implement a minimal `_AllToAllSingle(torch.autograd.Function)` helper in `src/model/cuda_backend.py` and call it for both the dispatch (`sorted_x -> recv_x`) and combine (`out_recv_order -> out_sorted`) exchanges in `MoEBlock._moe_gather_ep`. Metadata exchanges (`send_counts -> recv_counts` and `sorted_expert -> recv_expert`) remain non-differentiable `dist.all_to_all_single` calls.
- **Forward**: Allocates `out = inp.new_empty((sum(out_splits), *inp.shape[1:]))`, runs `dist.all_to_all_single(out, inp.contiguous(), output_split_sizes=out_splits, input_split_sizes=in_splits, group=group)`, saves `in_splits`, `out_splits`, `group`.
- **Backward**: Allocates `grad_inp = grad_out.new_empty((sum(in_splits), *grad_out.shape[1:]))`, runs `dist.all_to_all_single(grad_inp, grad_out.contiguous(), output_split_sizes=in_splits, input_split_sizes=out_splits, group=group)`, returns `(grad_inp, None, None, None)`.
- **Alternative considered**: `torch.distributed.nn.functional.all_to_all_single`. Rejected because its API signature and empty-split / Gloo behavior vary across PyTorch 2.x minor versions, whereas a 20-line explicit `torch.autograd.Function` guarantees `.contiguous()`, zero-row safety, and deterministic transpose behavior on both Gloo CPU and NCCL CUDA.

### Decision 2: DP gradient synchronization for `model.norm_f` in `src/model/cuda_distributed.py`
- **Choice**: In `wrap_backbone(model, mesh, ...)`, synchronize `model.norm_f` across `mesh["dp"]` either by wrapping `fully_shard(model.norm_f, mesh=mesh, reshard_after_forward=False)` (when `model.norm_f.weight.numel() % mesh.size() == 0`, or unconditionally via a post-accumulate grad hook that runs `dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=mesh.get_group())` on `model.norm_f.parameters()`). Using a post-accumulate grad hook (`p.register_post_accumulate_grad_hook`) works for **any** `d_model` and `dp_size` (no divisibility constraint), keeps `norm_f` unsharded as documented, and works identically on Gloo and NCCL (note: Gloo does not support `ReduceOp.AVG` on all versions — use `ReduceOp.SUM` followed by `div_(mesh.size())` for universal Gloo + NCCL compatibility!).
- **Alternative considered**: `fully_shard(model.norm_f, ...)`. Rejected as primary mechanism because 1D `RMSNorm` sharding requires `d_model % dp_size == 0` and adds unnecessary all-gather overhead for a 1D vector; a `SUM` + `div_(dp_size)` post-accumulate hook has zero shape constraints and is Gloo-safe.

### Decision 3: DTensor-safe and EP-aware `_global_grad_norm` in `src/model/cuda_train_step.py` and routed-expert grad scaling
- **Choice**:
  1. In `src/model/cuda_train_step.py::_global_grad_norm(params, ep_group=None, ep_param_ids=None)`:
     - Materialize each per-parameter squared norm scalar cleanly to a plain float32 scalar (`val = g.detach().float().pow(2).sum(); if isinstance(val, DTensor): val = val.full_tensor()`), avoiding any mixed `DTensor` / `Tensor` `torch.stack` error.
     - When `ep_group` is provided (and `dist.get_world_size(ep_group) > 1`), separate the squared norm of EP-partitioned local expert parameters from replicated/DP-sharded parameters, `all_reduce(ep_sq_sum, SUM, group=ep_group)` on the group's backend device (`cuda` for NCCL, `cpu` for Gloo), and return `sqrt(non_ep_sq + ep_sq_sum)`.
  2. For routed expert gradient scaling when EP ranks replicate the `dp_rank` batch (the `scripts/train_dist.py` / `ParallelConfig` contract):
     - In `CUDAMambaModel.set_ep_group(group)` (or via a helper called by `cuda_distributed` / `cuda_train_step`), document and support scaling local routed expert gradients by `1 / ep_size` when EP ranks process the same `dp_rank` batch (e.g., inside `make_train_step(..., ep_group=..., scale_ep_grads=...)` or a dedicated helper `scale_ep_expert_grads(model, ep_size)` applied right after backward and before `_global_grad_norm` & `optimizer.step()`).
     - Crucially, `MoEBlock._moe_gather_ep` itself does **NOT** scale gradients by `1 / ep_size` — keeping raw `MoEBlock` mathematically exact when EP ranks process *distinct* micro-batches (as in the V5b unit backward test against the dense oracle).
     - `scripts/train_dist.py` passes `ep_group=ep_group(mesh)` when `pcfg.ep_size > 1` into `make_train_step` so production runs automatically get exact expert gradient scaling and exact global grad-norm clipping.
- **Alternative considered**: Changing `scripts/train_dist.py` to shard data over `world_size` instead of `dp_size` and wrapping non-expert params over `world_mesh` while wrapping experts over `mesh["dp"]`. Rejected as out of scope for `#480` (would alter `ParallelConfig` and `PackedLoader` DP semantics and DCP checkpoint layout).

### Decision 4: Test structure and CI runtime budget in `tests/test_cuda_distributed.py`
- **Choice**:
  - **V5 (`test_v5_ep_dispatch_matches_dense_oracle`)**: Keep forward parity check and add V5b (`test_v5b_ep_dispatch_backward_matches_dense_oracle`) running `world_size=2` Gloo without `torch.no_grad()` on asymmetric per-rank inputs (`xn_0` shape `(2, 5, D)`, `xn_1` shape `(3, 5, D)` from `xn_global` shape `(5, 5, D)`) with sum loss, asserting:
    - Forward outputs match dense oracle slices (`rtol=1e-5, atol=1e-5`).
    - Every local routed expert's parameter `.grad` is non-None and matches the dense oracle's corresponding expert `.grad` (`rtol=1e-4, atol=1e-5`).
    - Router `.weight.grad` summed across ranks matches dense oracle router `.weight.grad` (`rtol=1e-4, atol=1e-5`).
    - Input `xn.grad` on each rank matches the dense oracle's corresponding slice of `xn_global.grad` (`rtol=1e-4, atol=1e-5`).
  - **V6 (`test_v6_fsdp_backbone_shards_params_and_trains`)**: Upgrade to split a global batch `tokens` of shape `(4, 8)` evenly across 2 ranks (`rank 0: tokens[:2]`, `rank 1: tokens[2:]`), compute mean loss (`logits.float().mean()` or cross-entropy), run `loss.backward()`, materialize `p.grad.full_tensor()` (or `p.grad` for unsharded `norm_f`) for **every** named parameter (collectively across all ranks before rank 0 saves), and compare against a 1-rank unsharded reference on the full `(4, 8)` batch — asserting matching loss and per-parameter gradients within `rtol=1e-4, atol=1e-5` (in addition to existing `DTensor` global/local shape checks).
  - **V7b (`test_v7b_combined_fsdp2_ep_muon_adamw_multistep_parity`)**: Run a 3-step training loop on a tiny MoE model (`d_model=32, n_layers=2, moe_every=1, n_experts=4, top_k=2, optimizer="muon"`) under combined FSDP2 + EP (`world_size=4, dp_size=2, ep_size=2`) with `HybridOptimizer(AdamW, Muon)`, `make_train_step` (with `grad_clip=1.0` and `ep_group`), and compare step-by-step losses and final `gather_portable_state_dict` weights against a 1-rank reference trained on the identical global batches (`rtol=1e-4, atol=1e-5`).

## Risks / Trade-offs

- **[Risk] Deadlock on `.full_tensor()` in distributed tests** → **Mitigation**: Every rank must call `p.grad.full_tensor()` (and `gather_portable_state_dict`) in identical deterministic parameter order before only rank 0 writes to `tmp_path`, matching the existing V8 pattern (`tests/test_cuda_distributed.py:393-398`).
- **[Risk] Gloo `ReduceOp.AVG` unsupported on CPU** → **Mitigation**: Always use `dist.ReduceOp.SUM` followed by explicit `.div_(group_size)` on CPU/Gloo (and works identically on NCCL).
- **[Risk] `world_size=4` Gloo spawn runtime in `cuda-cpu` CI** → **Mitigation**: Use tiny toy config (`d_model=32, n_layers=2, n_experts=4, seq_len=8, 3 steps`) so the 4-rank test completes in a few seconds on Linux `cuda-cpu` (and remains ignored on `full-macos` per `#322`).
- **[Risk] Zero-token local expert split in `_AllToAllSingle` backward** → **Mitigation**: Test asymmetric batches and ensure `_AllToAllSingle` handles `0` entries in `in_splits`/`out_splits` cleanly without NaN or shape errors.
