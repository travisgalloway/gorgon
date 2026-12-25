# Proposal: CUDA Wave 2 — Unbroken `torch.compile` for `MoEBlock` and `torch.library.custom_op` Grouped GEMM

## Why

Profiler traces of Gorgon 0.1.0 show `18,316` `cuLaunchKernel` calls/step and `11.4%` Self CPU / `11.8%` Self CUDA lost to `Command Buffer Full` stalls because `MoEBlock.forward` (`src/model/cuda_backend.py`) is decorated with `@_dynamo_disable`, leaving all 28 MoE layers completely uncompiled under `torch_compile_regional: true`. Additionally, `_grouped_mm_fn()` and `_run_grouped_mm_3d()` carry `@_dynamo_disable`, preventing TorchInductor from fusing MoE router, permutation/scatter, SwiGLU, shared experts, and residual additions into a single compiled graph per layer.

## What Changes

- **Custom-op registration for Triton grouped GEMM (`src/model/cuda_backend.py`):**
  - Register `gorgon::triton_grouped_mm` and `gorgon::triton_grouped_mm_dB` via `torch.library.custom_op` with `register_fake` and `register_autograd` so `_triton_grouped_mm` traces cleanly through TorchDynamo/Inductor without graph breaks on SM 8.0 / SM 9.0 / SM 12.0.
- **Unbroken `MoEBlock.forward` compilation (`src/model/cuda_backend.py`):**
  - Remove `@_dynamo_disable` from `MoEBlock.forward`, `_run_grouped_mm_3d`, and `_grouped_mm_fn` (resolving `_grouped_mm_fn()` cleanly without Dynamo breaks).
  - Replace Python `int` mutation `self._n_routed += n` with a non-persistent 0-d `int64` buffer `self._n_routed_t` updated via `.add_(n)` (and synced inside the batched `pop_moe_routing_stats()` transfer), eliminating Dynamo recompilation/graph breaks on counter updates.
  - Keep `@_dynamo_disable` strictly on dynamic-loop / host-sync fallback paths (`_moe_gather_ep`, `_run_grouped_mm_experts`, and the non-`grouped_mm` Python expert loop) so the `_Fused3DExperts` + grouped-GEMM fast path compiles with zero graph breaks.

## Capabilities

### New Capabilities
*(None)*

### Modified Capabilities
- `training/cuda-bf16-hotpath`: Add requirements for `torch.library.custom_op` Triton grouped-GEMM registration and unbroken `torch.compile` tracing of `MoEBlock.forward` on the `_Fused3DExperts` grouped-GEMM fast path.

## Impact

- Affected files: `src/model/cuda_backend.py`, `tests/test_cuda_moe.py`.
- Non-goals: No changes to `config/gorgon-0.1.0.yaml`, portable `safetensors` weights, FP32 `~1e-4` parity, or Hopper FP8 (Wave 3).
- Affected GitHub issue: `#573` (Gorgon 0.1.0 Stage 1 Pretraining).
