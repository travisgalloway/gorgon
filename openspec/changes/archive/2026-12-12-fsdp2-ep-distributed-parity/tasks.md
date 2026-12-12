# Tasks

## 1. Differentiable Expert-Parallel All-to-All & Backward Parity (V5 / V5b)

- [x] 1.1 Implement `_AllToAllSingle(torch.autograd.Function)` in `src/model/cuda_backend.py` (forward `dist.all_to_all_single` with `.contiguous()`, backward transposed `dist.all_to_all_single` with swapped split sizes and zero-split safety) and wire it into both the dispatch (`sorted_x -> recv_x`) and combine (`out_recv_order -> out_sorted`) exchanges in `MoEBlock._moe_gather_ep`; verify existing forward parity passes via `.venv/bin/python -m pytest tests/test_cuda_distributed.py -k test_v5`
- [x] 1.2 Add `test_v5b_ep_dispatch_backward_matches_dense_oracle` in `tests/test_cuda_distributed.py` (2-rank Gloo without `torch.no_grad()` on asymmetric per-rank inputs split from a shared global batch) asserting forward output slices, local routed expert parameter `.grad`s (non-None and matching dense oracle), EP-summed router `.weight.grad`, and per-rank input `xn.grad` slices all match the dense MoE oracle within `rtol=1e-4, atol=1e-5`; verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py -k test_v5`

## 2. FSDP2 2-Rank vs. 1-Rank Loss and Full-Tensor Gradient Parity (V6)

- [x] 2.1 Update `wrap_backbone` in `src/model/cuda_distributed.py` to register a DP gradient-averaging post-accumulate hook (`dist.all_reduce(..., SUM)` + `div_(mesh.size())`) on unsharded `model.norm_f` parameters when `mesh.size() > 1` so every trainable backbone parameter matches 1-rank gradients on split batches; verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py -k test_v6`
- [x] 2.2 Upgrade `test_v6_fsdp_backbone_shards_params_and_trains` in `tests/test_cuda_distributed.py` to run an identical global batch (split across 2 ranks for FSDP2 vs. full batch on 1-rank reference), assert mean loss parity across ranks against the 1-rank reference, and collectively materialize `p.grad.full_tensor()` (and `norm_f.weight.grad`) to assert every parameter's gradient matches the 1-rank reference within `rtol=1e-4, atol=1e-5` alongside existing DTensor shape checks; verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py -k test_v6`

## 3. Combined FSDP2 + EP + Muon/AdamW Multi-Step Parity (V7b)

- [x] 3.1 Make `_global_grad_norm` in `src/model/cuda_train_step.py` DTensor-safe (materializing `DTensor` scalar norms via `.full_tensor()` before stacking) and EP-aware (`ep_group` all-reduce `SUM` over local routed expert squared norms), add routed expert gradient scaling by `1 / ep_size` for replicated-DP-batch EP steps in `_accumulate_and_step` / `make_train_step(..., ep_group=...)`, and wire `ep_group=ep_group(mesh)` when `pcfg.ep_size > 1` in `scripts/train_dist.py`; verify existing train-step and Muon tests pass via `.venv/bin/python -m pytest tests/test_cuda_train_step.py tests/test_cuda_muon.py`
- [x] 3.2 Add `test_v7b_combined_fsdp2_ep_muon_adamw_multistep_parity` in `tests/test_cuda_distributed.py` running 3 training steps on a tiny MoE model (`world_size=4, dp_size=2, ep_size=2`) with `HybridOptimizer(AdamW, Muon)`, `make_train_step(..., grad_clip=1.0, ep_group=ep_group(mesh))`, and asserting per-step global loss and final `gather_portable_state_dict` weights match a 1-rank reference on the identical global batches within `rtol=1e-4, atol=1e-5`; verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py -k test_v7`

## 4. Living Documentation & Full Verification Gate

- [x] 4.1 Update `docs/test-plan.md` (`TRAIN-7` row) and `docs/feature-matrix.md` (`TRAIN-7` issue column with `#480`) to record closed FSDP2 2-rank vs. 1-rank loss/gradient parity, EP all-to-all backward gradient parity, and combined FSDP2 + EP + Muon/AdamW multi-step parity
- [x] 4.2 Run the full distributed test suite and portable seam guard and confirm zero failures: `.venv/bin/python -m pytest tests/test_cuda_distributed.py tests/test_import_guard.py -q -rs`
