# Proposal

## Why

Audit of `tests/test_cuda_distributed.py` (GitHub Issue `#480`, `docs/design/23-model-verification-strategy.md` Stage 1 / Priority 1) uncovered two silent P0 verification gaps in Gorgon's distributed training stack before cloud multi-GPU runs:

1. `test_v6_fsdp_backbone_shards_params_and_trains` asserts only finiteness and `DTensor` shapes despite its comment claiming *"2-rank loss matches 1-rank on the same data"*, leaving FSDP2 loss and `p.grad.full_tensor()` parity unverified (and hiding unreduced gradients on unsharded `model.norm_f`).
2. `test_v5_ep_dispatch_matches_dense_oracle` runs under `torch.no_grad()`, hiding a real production autograd break: `MoEBlock._moe_gather_ep` calls raw `torch.distributed.all_to_all_single` (non-differentiable), which detaches the autograd graph so routed expert parameters receive no gradients and input activations lose expert-path gradients during EP training.

Closing both gaps and verifying combined FSDP2 + EP + Muon/AdamW multi-step parity against a single-rank reference is a pre-cloud P0 gate.

## What Changes

- **Differentiable EP all-to-all dispatch/combine (`src/model/cuda_backend.py`)**: Replace raw `dist.all_to_all_single` calls on differentiable tensors in `MoEBlock._moe_gather_ep` with a custom `torch.autograd.Function` (`_AllToAllSingle`) whose backward executes the transposed `dist.all_to_all_single` with swapped split sizes, restoring exact autograd flow to routed experts, router weights, and input activations.
- **Complete DP/EP gradient & norm parity (`src/model/cuda_distributed.py`, `src/model/cuda_train_step.py`)**:
  - Ensure `model.norm_f` gradients are reduced across `mesh["dp"]` under `wrap_backbone` so every backbone parameter matches 1-rank gradients on split global batches.
  - Ensure routed expert gradients under `ep_size > 1` are scaled consistently with the replicated-DP-batch / split-EP-batch semantics and that `_global_grad_norm` handles mixed `DTensor`/local tensors and EP-partitioned expert parameters so gradient clipping matches single-rank training.
- **Genuine distributed parity tests (`tests/test_cuda_distributed.py`)**:
  - Upgrade `test_v6_fsdp_backbone_shards_params_and_trains` (and/or add paired V6 parity check) to compare 2-rank FSDP2 against a 1-rank reference on the identical global batch and assert matching loss and `p.grad.full_tensor()` for every parameter within fp32 tolerance (`rtol=1e-4, atol=1e-5`).
  - Extend `test_v5_ep_dispatch_matches_dense_oracle` (or add paired V5b backward parity test) to run without `torch.no_grad()` on asymmetric per-rank batches and assert router, local expert, and input activation gradients match the dense MoE oracle through all-to-all dispatch/combine.
  - Add a combined multi-step FSDP2 + EP + HybridOptimizer (Muon + AdamW) parity test (`world_size=4`, `dp_size=2, ep_size=2` and/or `world_size=2, ep_size=2`) verifying multi-step loss trajectory and gathered portable weights match a single-rank reference to fp32 tolerance.
- **Living documentation (`docs/test-plan.md`, `docs/feature-matrix.md`)**: Update `TRAIN-7` in `docs/test-plan.md` to record closed FSDP2 and EP backward/gradient parity coverage and combined FSDP2+EP+Muon/AdamW multi-step parity.

### Scope

- Affected GitHub issue: `#480` (`[Verification / P0] Close FSDP2 & Expert-Parallel backward/loss parity gaps in test_cuda_distributed.py`).
- Design reference: `docs/design/23-model-verification-strategy.md` (Section 3 Stage 1, Section 4 Priority 1).
- Hardware/CI surface: `pytest tests/test_cuda_distributed.py` on Linux `cuda-cpu` CI (`gloo` process groups in fp32) and `pytest tests/test_import_guard.py`.

### Non-Goals

- Multi-GPU NCCL / hardware-cluster benchmarking (tracked separately in cloud training issues `#430`–`#432`).
- Jacobian causality, `grad_checkpoint` per-param `p.grad` exactness, or CUDA↔MLX backward parity (tracked in `#481`).
- Re-enabling `tests/test_cuda_distributed.py` on `full-macos` CI (explicitly excluded by `#322`; Linux `cuda-cpu` is its CI home).
- Supporting world-size resharding across changed `ep_size` in DCP checkpoints (remains intentionally unsupported).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `training/distributed-pretraining`: Add numerical parity requirements for FSDP2 2-rank vs. 1-rank loss and full-tensor gradient agreement, differentiable EP all-to-all dispatch/combine backward gradient parity against the dense MoE oracle, and combined FSDP2 + EP + Muon/AdamW multi-step training parity against a single-rank reference.

## Impact

- **Backend & training code (below the seam)**:
  - `src/model/cuda_backend.py` (`_AllToAllSingle` autograd function in `MoEBlock._moe_gather_ep`).
  - `src/model/cuda_distributed.py` (`wrap_backbone` DP gradient sync for `model.norm_f` and EP expert grad scaling / mesh helpers as needed).
  - `src/model/cuda_train_step.py` (`_global_grad_norm` DTensor-safe and EP-aware norm reduction).
- **Tests**:
  - `tests/test_cuda_distributed.py` (V5 backward parity, V6 2-rank vs. 1-rank loss & `p.grad.full_tensor()` parity, combined FSDP2 + EP + Muon/AdamW multi-step parity).
  - `tests/test_import_guard.py` (unchanged portable seam; verified green).
- **Docs**:
  - `docs/test-plan.md` (`TRAIN-7` row updated).
  - `docs/feature-matrix.md` (`TRAIN-7` issue reference updated to include `#480` if applicable).
