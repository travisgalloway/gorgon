# Design: CUDA Wave 4 — Zero-Atomic Triton MoE Gather/Weighted-Unpermute, `_record_qk_max` VRAM Fix, and Op-Level SAC

## Context

See [proposal.md](./proposal.md). All changes stay inside the CUDA backend/training modules (`src/model/blocks.py`, `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`), preserving FP32 `~1e-4` numerical parity and the single hardware seam.

```mermaid
flowchart LR
  IN["flat_x (N,D), perm, inv_perm, gate (N,k)"] --> G["gorgon::triton_moe_gather (zero-atomic bwd)"]
  G --> GMM["grouped_mm + SwiGLU + grouped_mm"]
  GMM --> U["gorgon::triton_moe_weighted_unpermute (no out_dispatch buf, zero-atomic bwd)"]
  U --> OUT["y (N,D) fp32"]
```

## Goals / Non-Goals

**Goals:**
- Reclaim `~0.5–1.0 GiB` peak VRAM by isolating `_record_qk_max` with `@_dynamo_disable` and running it only on the final microbatch of `_accumulate_and_step`.
- Eliminate `194.7ms` (`7.06%` CUDA) of atomic `aten::index_add` and `192 MiB`/layer of `out_dispatch` buffers via `gorgon::triton_moe_gather` and `gorgon::triton_moe_weighted_unpermute`.
- Add `--grad-checkpoint-mode sac` via `torch.utils.checkpoint.create_selective_checkpoint_contexts`.

**Non-Goals:**
- Changing FP32/CPU deterministic `expand` + `index_select` parity path.
- Modifying `config/gorgon-0.1.0.yaml` default settings.

## Decisions

1. **Zero-atomic Triton MoE Gather (`gorgon::triton_moe_gather`):**
   - Forward kernel: grid `(N * k, cdiv(D, BLOCK_D))` with `BLOCK_D=256`; reads `tok = perm[row] // k` and copies `flat_x[tok, d]` → `sorted_x[row, d]`.
   - Backward kernel: grid `(N, cdiv(D, BLOCK_D))`; for token `n`, loops over `j in 0..k-1`, loads `slot = inv_perm[n * k + j]`, accumulates `d_sorted_x[slot, d]` in FP32 registers, and writes `d_flat_x[n, d]`. Zero atomics, 100% deterministic.
2. **Fused Weighted-Unpermute (`gorgon::triton_moe_weighted_unpermute`):**
   - Forward kernel: grid `(N, cdiv(D, BLOCK_D))`; for token `n`, loops over `j in 0..k-1`, loads `slot = inv_perm[n * k + j]` and `g = gate[n, j]` (fp32), accumulates `g * out_sorted[slot, d]` in FP32 registers, writes `y[n, d]` (fp32). Eliminates the entire `(N, k, D)` `out_dispatch` tensor.
   - Backward kernel:
     - `d_out_sorted`: grid `(N, cdiv(D, BLOCK_D))`; for token `n`, loads `dy[n, d]` once, loops `j in 0..k-1`, writes `d_out_sorted[inv_perm[n*k+j], d] = dy[n, d] * gate[n, j]` (each slot is written by exactly one `(n, j)` — zero atomics!).
     - `d_gate`: grid `(N, k)` with `BLOCK_D=256` loop over `D`; accumulates `sum_d(dy[n, d] * out_sorted[inv_perm[n*k+j], d])` in FP32 registers and writes `d_gate[n, j]`.
3. **Op-level SAC (`--grad-checkpoint-mode sac`):**
   - `create_selective_checkpoint_contexts(policy_fn)` with `MUST_SAVE` for `aten.mm.default`, `aten.bmm.default`, `aten.addmm.default`, `aten._grouped_mm.default`, and `gorgon.triton_grouped_mm.default` (when registered), `PREFER_RECOMPUTE` otherwise.

## Risks / Trade-offs

- [Risk] `inv_perm` needed by `triton_moe_gather` backward before unpermute → Mitigation: compute `inv_perm = _invert_perm(perm)` right after `perm = torch.argsort(...)` once per layer and pass to both `triton_moe_gather` and `triton_moe_weighted_unpermute` (same 1 `scatter_` call, zero extra cost).
- [Risk] `torch.utils.checkpoint` `context_fn` with `torch.compile` on PyTorch 2.8 → Mitigation: Verify live on `8× H100 SXM` in the 5-min test right after implementation.
