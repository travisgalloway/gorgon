# Tasks: CUDA Wave 1 — FSDP2 Coarsening/Prefetch, Foreach Optimizer, and Hot-Path Fusion

## 1. Coarsened FSDP2 Wrapping & Explicit Prefetch

- [x] 1.1 Update `wrap_backbone` in `src/model/cuda_distributed.py` to collapse BF16 `MoEBlock` wrapping (`ep_size == 1`) into a single `fully_shard(..., ignored_params=...)` unit (keeping `moe.router`, `moe.norm`, and `moe.latent_norm` in `unsharded_modules`), and wire `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch` (2 units ahead) across ordered FSDP2 units; add unit tests in `tests/test_cuda_distributed.py` and verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py`.

## 2. Foreach Muon, Foreach Grad Norm, and Fused CUDA AdamW

- [x] 2.1 Vectorize `Muon.step()` weight decay, momentum accumulation, and parameter updates in `src/model/cuda_muon.py` using `torch._foreach_*` grouped by `(device, dtype)`, and vectorize `_global_grad_norm` and grad clipping in `src/model/cuda_train_step.py` using `torch._foreach_norm` and `torch._foreach_mul_`; pass `fused=True` to `torch.optim.AdamW` on CUDA in `scripts/train_dist.py` when supported. Add/extend parity tests in `tests/test_cuda_moe.py` and `tests/test_cuda_distributed.py` and verify with `.venv/bin/python -m pytest tests/test_cuda_moe.py tests/test_cuda_distributed.py`.

## 3. Batched MoE Routing Stats & Mixer/Attention/BlockAttnRes Cleanups

- [x] 3.1 Add `MoEBlock.pop_routing_stats_tensors()` and batch `CUDAMambaModel.pop_moe_routing_stats()` in `src/model/cuda_backend.py` to stack counts and entropy sums on device before transferring (at most 2 host transfers across all layers). Verify exact stats parity in `tests/test_cuda_moe.py`.
- [x] 3.2 Optimize `SelectiveSSM._project` / `_parallel_fused_cuda` / `MambaBlock.forward` (avoid `B`/`C` BF16→FP32→BF16 round-trip, fuse `z=z` into `mamba_chunk_scan_combined` when supported), `AttentionBlock.forward` (native SDPA `enable_gqa=True` on `seg_ids is None` without `repeat_interleave`), and `BlockAttnRes` (cache completed-block `key_norm` outputs in `_run_layers_attn_res`). Add parity tests in `tests/test_cuda_moe.py` and verify with `.venv/bin/python -m pytest tests/test_cuda_moe.py tests/test_import_guard.py`.

## 4. Integration Verification

- [x] 4.1 Run portable seam guard and full CUDA/distributed unit test subset (`.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_moe.py tests/test_cuda_distributed.py`) and confirm zero regressions.
