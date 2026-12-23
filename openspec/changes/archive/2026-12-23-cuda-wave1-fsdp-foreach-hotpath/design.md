# Design: CUDA Wave 1 — FSDP2 Coarsening/Prefetch, Foreach Optimizer, and Hot-Path Fusion

## Context

See [proposal.md](./proposal.md) for profiler evidence and motivation. All edits stay inside the 4 CUDA backend/training modules (`src/model/cuda_distributed.py`, `src/model/cuda_muon.py`, `src/model/cuda_train_step.py`, `src/model/cuda_backend.py`) and `scripts/train_dist.py`, preserving the single hardware seam (`tests/test_import_guard.py`) and FP32 `~1e-4` numerical conformance.

```mermaid
flowchart LR
  subgraph FSDP2["wrap_backbone (59 units vs 115)"]
    M["Mixer unit (Mamba FP32 / Attn BF16)"]
    E["MoE unit (BF16 experts+shared, ignored_params=router+norm)"]
    M -->|"forward prefetch +2"| E
    E -->|"backward prefetch -2"| M
  end
  subgraph Step["cuda_train_step + Muon"]
    G["_foreach_norm + _foreach_mul_"]
    O["Muon _foreach_* + AdamW(fused=True)"]
    S["Batched pop_moe_routing_stats (<=2 syncs)"]
    G --> O --> S
  end
  FSDP2 --> Step
```

## Goals / Non-Goals

**Goals:**
- Cut FSDP2 `fully_shard` module count on `config/gorgon-0.1.0.yaml` from `115` to `59` and wire explicit 2-step forward/backward prefetch.
- Eliminate per-parameter Python loops in `Muon.step()`, `_global_grad_norm()`, and grad clipping via `torch._foreach_*`, plus `AdamW(fused=True)` on CUDA.
- Reduce `pop_moe_routing_stats()` host syncs from `2 × n_layers` (56) to `<= 2` per step.
- Eliminate avoidable kernel launches and HBM round-trips in `MambaBlock` (`z=z` fusion, zero-roundtrip `B`/`C`), `AttentionBlock` (SDPA `enable_gqa=True`), and `BlockAttnRes` (cached completed-block `key_norm`).

**Non-Goals:**
- Changing `torch.compile` graph breaks (`@_dynamo_disable` → `torch.library.custom_op`) — deferred to Wave 2.
- Adding Hopper FP8 (`torchao` / `_scaled_grouped_mm`) — deferred to Wave 3.
- Modifying `config/gorgon-0.1.0.yaml` model architecture or `safetensors` key names.

## Decisions

1. **Coarsening `MoEBlock` via `fully_shard(..., ignored_params=...)` (`src/model/cuda_distributed.py`):**
   - For `ep_size == 1` with `mp_policy is not None`: collect `{p for p in moe.router.parameters()} | {p for p in moe.norm.parameters()} | ({p for p in moe.latent_norm.parameters()} if present)` into `ignored_params`, wrap `moe` in a single `fully_shard(moe, ignored_params=ignored_params, **fsdp_bf16_kw)` call, and append `moe.router`, `moe.norm`, and `moe.latent_norm` to `unsharded_modules` (only `~5.5 MB` total across all 28 layers, synced once per step via coalesced 64 MiB `sync_unsharded_dp_grads`).
   - Guard with `if "ignored_params" in inspect.signature(fully_shard).parameters` so older PyTorch builds fall back cleanly to the previous per-submodule wrapping.
   - Collect all wrapped FSDP2 modules in forward execution order (`fsdp_ordered`) and call `mod.set_modules_to_forward_prefetch(fsdp_ordered[i+1 : i+3])` and `mod.set_modules_to_backward_prefetch(list(reversed(fsdp_ordered[max(0, i-2) : i])))` when those methods exist.
   - *Alternative considered:* Wrapping the entire `PairedBlock` as 1 unit. Rejected for Mamba-2 layers because `MambaBlock` requires FP32 `param_dtype` while `MoEBlock.experts` requires BF16 `param_dtype`, and `fully_shard` takes a single `mp_policy` per call.

2. **Foreach vectorization in `Muon.step()` and `_global_grad_norm()` (`src/model/cuda_muon.py`, `src/model/cuda_train_step.py`):**
   - Group plain tensors and `DTensor.to_local()` tensors by `(device, dtype)` and apply `torch._foreach_mul_` (weight decay, momentum decay, grad clipping) and `torch._foreach_add_` (grad accumulation, parameter update).
   - For `_global_grad_norm`, group local float/bf16/fp16 gradient shards by `(bucket_key, device, dtype)` and use `torch._foreach_norm(tensors, 2.0)` → square and sum on device (zero per-param Python kernel launches), preserving exact EP and DTensor `Shard`/`Replicate` semantics.
   - In `scripts/train_dist.py`, pass `fused=True` to `torch.optim.AdamW` when `torch.cuda.is_available()` and `"fused"` is supported (falling back silently on CPU or unsupported devices).

3. **Batched `pop_moe_routing_stats()` (`src/model/cuda_backend.py`):**
   - Add a GPU-local `pop_routing_stats_tensors()` helper on `MoEBlock` returning `(counts_tensor, entropy_sum_tensor, token_count_int)` while resetting counters.
   - `CUDAMambaModel.pop_moe_routing_stats()` stacks all layers' `counts` tensors into `(L_moe, E)` and `entropy_sum` tensors into `(L_moe,)` on device, issuing at most 2 `.tolist()` transfers total.

4. **Mamba-2, Attention, and BlockAttnRes hot-path cleanups (`src/model/cuda_backend.py`):**
   - `SelectiveSSM._project(x, keep_bc_compute_dtype=False)`: when `keep_bc_compute_dtype=True` and `cd != torch.float32`, keep `B` and `C` in `cd` (avoiding BF16→FP32→BF16).
   - `SelectiveSSM.parallel(xc, seg_ids, z=None)` / `_parallel_fused_cuda(..., z=None)`: when `z is not None` and `"z" in _fn_params(fn)`, pass `z=z.reshape(B_, L, H, P)` directly into `mamba_chunk_scan_combined` and return a flag or handle gating inside `parallel` so `MambaBlock.forward` skips `y * _silu(z)`.
   - `AttentionBlock.forward`: when `seg_ids is None` and `self.n_rep > 1`, pass `k.to(cd), v.to(cd)` directly to `F.scaled_dot_product_attention(..., is_causal=True, scale=scale, enable_gqa=True)` (only expanding `k_attn` if `_track_qk_max and self.training` needs it, or broadcasting `k` inside `_record_qk_max`!).
   - `BlockAttnRes`: accept optional `bank_keys: Optional[List[Array]]` in `read(...)` and maintain `bank_keys` alongside `bank` in `_run_layers_attn_res`, normalizing each completed block once when appended to `bank` and normalizing only `partial` on each read.

## Risks / Trade-offs

- [Risk] `ignored_params` in `fully_shard` interacting with `DTensor` parameter checks in `Muon` or `checkpoint.py` → Mitigation: `moe.router` and `moe.norm` are AdamW params (not Muon) and already supported unsharded by `checkpoint.py` and `sync_unsharded_dp_grads`; verify with `tests/test_cuda_distributed.py`.
- [Risk] `mamba_chunk_scan_combined(..., z=z)` numerical difference vs `y * _silu(z)` → Mitigation: Verify in FP32 and BF16 on live GPU during the 5-min smoke test; `mamba_ssm 2.3.2` computes `y * silu(z)` natively in the chunk scan epilogue.
- [Risk] `torch._foreach_norm` on mixed dtypes or `DTensor` → Mitigation: Always unwrap `.to_local()` first and bucket by `(device, dtype)`, casting each scalar norm to FP32 before squaring.
