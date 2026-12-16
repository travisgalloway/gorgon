# Proposal

## Why

Local Apple Silicon decode throughput on Gorgon's MoE and v2.1 `paired_gdn2` architectures is currently bottlenecked by two unfused paths in `src/model/mlx_backend.py`: `MoEBlock._moe_gather` forces a per-layer GPU-to-CPU host synchronization (`np.bincount(np.array(dispatch_expert))`) followed by a Python loop over all `E` experts, and `GDN2Block.step` executes four separate `(B, H, D, D)` state passes plus an unfused depthwise conv per layer (causing `paired_gdn2` to decode at 0.50x the speed of `paired_mamba2` in `#489`). Adopting `mlx-lm`'s `SwitchGLU` (`mx.gather_mm`) and fused Gated DeltaNet Metal recurrence kernel patterns behind `src/model/mlx_backend.py` and `src/model/metal_kernels.py` closes this local Apple Silicon decode gap without altering portable checkpoints, training autodiff, or the single hardware seam (Issue `#535`).

## What Changes

- **Fused GDN-2 Metal decode kernel (`src/model/metal_kernels.py`, `src/model/mlx_backend.py`)**:
  - Add a lazy-compiled `mx.fast.metal_kernel` implementing Gorgon's decoupled erase/write GDN-2 single-step recurrence (`S_hat = alpha * S`, `Sk = S_hat^T @ k`, `u = w * v_bar - b * Sk`, `S_new = S_hat + k @ u^T`, `y = S_new^T @ q`) in a single fused fp32 pass per `(b, h, d_v)`.
  - Wire `fused_conv_step` and `fused_gdn2_recurrence` into `GDN2Block.step()` for Apple Silicon GPU inference, preserving the pure-MLX fallback for CPU, `head_dim > 256`, explicit `fused=False`, and `forward_seq` / `mx.value_and_grad` training paths.
- **Fused `SwitchGLU` (`mx.gather_mm`) MoE inference path (`src/model/mlx_backend.py`)**:
  - Add a zero-host-sync `_moe_switch_glu` path in `MoEBlock` using `mx.gather_mm` (mirroring `mlx-lm`'s `SwitchGLU` pattern) for `step()` and `forward_prefill()`, eliminating `np.array(...)` GPU-to-CPU stalls and per-expert Python loops.
  - Keep `self.experts` (`_Expert` modules with `gate`/`up`/`down` weights) as the sole parameter tree so portable `safetensors` keys, `num_parameters()`, and `CUDA <-> MLX` checkpoints remain byte-for-byte unchanged, caching stacked transposed expert weights under leading-underscore attributes (`_switch_*`) with automatic object-identity invalidation on weight updates.
  - Keep `_moe_gather` / `_moe_dense` on training (`forward_seq` / `forward_with_aux`) so `mx.value_and_grad` autodiff and cross-backend gradient parity remain intact.
- **Unified fast-kernel kill-switch (`src/model/metal_kernels.py`)**:
  - Support both `GORGON_DISABLE_METAL_FAST=1` and `GORGON_DISABLE_MLX_FAST_KERNELS=1` (read dynamically while preserving `_METAL_FAST_DISABLED` compatibility) so both GDN-2 Metal kernels and `SwitchGLU` fast paths can be cleanly toggled for apples-to-apples A/B benchmarking and regression tests.
- **`mlx-lm` cache snapshot audit (`docs/design/25-training-and-serving-frameworks-audit.md`)**:
  - Audit `mlx-lm`'s `MambaCache`/`ArraysCache` snapshot/deep-copy semantics against `src/serve/rewind.py` and `src/model/mlx_lm_adapter.py`, and document the findings and seam decision.
- **Apple Silicon decode benchmarks & living docs (`docs/benchmarks.md`, `docs/feature-matrix.md`, `docs/test-plan.md`)**:
  - Benchmark `config/code-small-moe.yaml`, `config/ablation-v2-paired-gdn2.yaml`, and `config/ablation-v2-paired-mamba2.yaml` on developer Apple Silicon with fast kernels OFF vs. ON and record measured decode tok/s and speedups in `docs/benchmarks.md`.

### Non-Goals

- Adding `mlx-lm` as a hard runtime dependency of the `mlx` extra (all fast paths use `mlx.core` primitives `mx.fast.metal_kernel` and `mx.gather_mm` directly).
- Importing `mlx` or `mlx_lm` anywhere above `src/model/interface.py` (including `src/serve/rewind.py`).
- Modifying CUDA backend kernels (`src/model/cuda_backend.py`) or Swift native engine (`swift/engine/`).
- Writing custom Metal backward (VJP) kernels for training (`forward_seq` retains differentiable pure-MLX ops).
- Changing portable `safetensors` weight key names or tensor layouts.

## Capabilities

### New Capabilities
- `architecture/mlx-fast-kernels`: Fused Apple Silicon MLX inference fast paths (`SwitchGLU` via `mx.gather_mm` for `MoEBlock` and fused Metal decode kernel for `GDN2Block`) behind `src/model/interface.py`, with portable weight-key preservation, training autodiff fallback, kill-switch toggling, and fp32 cross-backend parity.

### Modified Capabilities
- None (existing `architecture/gdn2-phase-hybrid` and `architecture/paired-mixer-moe-backbone` requirements remain satisfied and unchanged at the behavioral contract level).

## Impact

- **Affected code**:
  - `src/model/metal_kernels.py` — add `fused_gdn2_recurrence` Metal kernel, `is_switch_glu_available()`, and `GORGON_DISABLE_MLX_FAST_KERNELS` support.
  - `src/model/mlx_backend.py` — wire `fused_conv_step` + `fused_gdn2_recurrence` into `GDN2Block.step`, and `_moe_switch_glu` (`mx.gather_mm`) with identity-checked weight stacking cache into `MoEBlock` inference paths (`step` / `forward_prefill`).
  - `tests/test_metal_kernels.py`, `tests/test_gdn2.py`, `tests/test_backend_parity.py` — unit, parity, autodiff-isolation, and kill-switch tests.
  - `docs/benchmarks.md`, `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/feature-matrix.md`, `docs/test-plan.md` — benchmark measurements, cache audit record, and capability/test-plan updates.
- **Affected GitHub issue**: `#535`.
- **Dependencies**: No new required dependencies; relies on `mlx>=0.18` (`mx.fast.metal_kernel`, `mx.gather_mm`).
