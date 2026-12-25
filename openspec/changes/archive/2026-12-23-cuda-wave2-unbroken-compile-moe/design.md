# Design: CUDA Wave 2 — Unbroken `torch.compile` for `MoEBlock` and `torch.library.custom_op` Grouped GEMM

## Context

See [proposal.md](./proposal.md). Under `torch_compile_regional: true`, `CUDAMambaModel` calls `layer.compile(**compile_kw)` on each `PairedBlock`. Removing `@_dynamo_disable` from `MoEBlock.forward` and `_run_grouped_mm_3d` lets TorchInductor fuse the entire MoE routing + SwiGLU + scatter + shared-expert pipeline into compiled Triton kernels.

```mermaid
flowchart LR
  IN["PairedBlock(h)"] --> MIX["Mixer (MambaBlock / AttentionBlock)"]
  MIX --> MOE["MoEBlock (compiled 1 graph)"]
  subgraph MOE_G["TorchInductor Compiled MoE Graph"]
    R["RMSNorm + Router + topk + argsort + bincount"] --> G1["grouped_mm (ATen or gorgon::triton_grouped_mm)"]
    G1 --> SW["Fused SwiGLU"]
    SW --> G2["grouped_mm"]
    G2 --> UN["scatter_ + combine + shared_experts"]
  end
  MOE --> MOE_G
```

## Goals / Non-Goals

**Goals:**
- Register `gorgon::triton_grouped_mm` and `gorgon::triton_grouped_mm_db` as `torch.library.custom_op` with `register_fake` and `register_autograd`.
- Replace Python `int` mutation `self._n_routed += n` with a non-persistent 0-d `int64` buffer `_n_routed_t` so Dynamo traces counter updates cleanly without graph breaks or recompiles.
- Remove `@_dynamo_disable` from `MoEBlock.forward` and `_run_grouped_mm_3d` (keeping `@_dynamo_disable` only on fallback paths with Python loops / host syncs).

**Non-Goals:**
- Re-implementing `causal_conv1d` or `mamba_chunk_scan_combined` backward kernels (those remain single fused CUDA/Triton kernels).
- Hopper FP8 (`torchao` / `_scaled_grouped_mm`) — handled in Wave 3.

## Decisions

1. **`torch.library.custom_op` for `_triton_grouped_mm`:**
   - Define `gorgon::triton_grouped_mm(a, b, offs) -> Tensor` (forward + `dA` via `b.transpose(1, 2)`), and `gorgon::triton_grouped_mm_db(a, dy, offs) -> Tensor` (`dB` wgrad).
   - Register `register_fake` returning `a.new_empty((a.shape[0], b.shape[2]))` and `a.new_empty((offs.shape[0], a.shape[1], dy.shape[1]))` respectively.
   - Register `register_autograd` calling `gorgon::triton_grouped_mm` for `dA` and `gorgon::triton_grouped_mm_db` for `dB`.
   - `_triton_grouped_mm(a, b, *, offs)` simply delegates to `torch.ops.gorgon.triton_grouped_mm(a, b, offs)`.
2. **Tensor buffer `_n_routed_t` instead of Python `int` `_n_routed`:**
   - `self.register_buffer("_n_routed_t", torch.zeros((), dtype=torch.int64), persistent=False)`
   - Inside `MoEBlock._moe`: `self._n_routed_t.add_(n_tok)` (pure tensor op, zero graph break).
   - `pop_routing_stats_tensors()` returns `(counts, ent, n_routed_t)` and `CUDAMambaModel.pop_moe_routing_stats()` stacks all three (still `<= 3` tiny transfers, zero per-layer syncs).
3. **Resolving `_grouped_mm_fn()` cleanly for Dynamo:**
   - Cache `_grouped_mm_fn()` once on `MoEBlock` construction (`self._cached_gmm_fn` or via a small helper probed eagerly before compile) and keep `@_dynamo_disable` ONLY on the one-time probe helper if `_GROUPED_MM_FN is None`, so once probed, `_grouped_mm_fn()` returns the cached callable with zero graph break.
   - In `_run_grouped_mm_3d`, when `gmm_fn is _triton_grouped_mm` or `_should_guard_empty_experts(...)` is `False` (the common Hopper `L=8192` case), there is zero host sync (`bool(active.all())` is never executed), so `_run_grouped_mm_3d` traces cleanly! When the empty-expert guard IS needed on native `torch._grouped_mm`, dispatch to a small `@_dynamo_disable` helper `_run_grouped_mm_3d_guarded(...)`.

## Risks / Trade-offs

- [Risk] `MoEBlock` fallback loop (`gmm_fn is None`, CPU tests) still uses `counts.tolist()` → Mitigation: Keep `@_dynamo_disable` on the fallback loop helper `_moe_gather_loop_fallback`, so CPU/fallback never crashes under `torch.compile`.
- [Risk] `self._record_routing` (RLVR rollout recording) calls `.cpu().numpy()` → Mitigation: Guard with `if self._record_routing:` (static bool attribute, false during pretraining — Dynamo specializes cleanly).
