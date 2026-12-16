# mlx-fast-kernels Specification

## Purpose

Defines Gorgon's Apple Silicon MLX fast-kernel decode paths behind `src/model/metal_kernels.py` and `src/model/mlx_backend.py` — including the fused fp32 GDN-2 Metal single-step recurrence kernel, zero-host-sync zero-copy `SwitchGLU` (`mx.gather_mm`) MoE inference with quantized fallback and weight-reload cache invalidation, autodiff training isolation, and reproducible Apple Silicon decode benchmarks.

## Requirements

### Requirement: Fused Metal GDN-2 single-step decode recurrence
On Apple Silicon GPU devices with Metal kernel support, the MLX backend MUST execute GDN-2 single-step inference using a fused depthwise causal convolution + SiLU step and a single-pass fp32 Metal recurrence kernel for the decoupled erase/write delta-rule state update, falling back cleanly to pure MLX operations when disabled, on CPU, or when `gdn_head_dim > 256`.

#### Scenario: Fused GDN-2 decode matches generic pure-MLX and CUDA in fp32
- **WHEN** a `recurrent_mixer: "gdn2"` model (including `block_mode: "paired"`, with or without RoPE phase rotation, trapezoidal blending, `conv_width=1`, or per-batch `reset_mask`) runs `step` on Apple Silicon GPU with fast kernels enabled
- **THEN** the output logits and updated recurrent state agree with both the unfused pure-MLX path and the CUDA backend within fp32 tolerance (`rtol=1e-4, atol=1e-5`), and `forward == step` and `prefill == decode` parity hold

#### Scenario: Fallback triggers cleanly when Metal fast kernels are unavailable or disabled
- **WHEN** `GORGON_DISABLE_METAL_FAST=1` or `GORGON_DISABLE_MLX_FAST_KERNELS=1` is set, or `fused=False` is passed, or `gdn_head_dim > 256`
- **THEN** GDN-2 `step` executes the pure-MLX recurrence without raising an error and matches the fused output within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

### Requirement: Zero-host-sync SwitchGLU gathered MoE inference with portable weight preservation
On MLX devices supporting `gather_mm`, MoE inference (`step` and `forward_prefill` when `top_k < n_experts` and gather mode is active) MUST dispatch selected experts via a grouped GPU `gather_mm` SwiGLU path with zero GPU-to-CPU host synchronization while preserving portable `safetensors` weight keys and parameter counts. Any internal stacked-weight cache MUST be excluded from serialized/trainable parameters and MUST invalidate automatically when expert weights are updated.

#### Scenario: SwitchGLU inference matches dense/gather MoE and CUDA in fp32
- **WHEN** an MoE model (interleaved `code-small-moe` or `block_mode: "paired"`, with or without shared experts, active Loss-Free-Balancing route bias, or rollout routing recording) runs `prefill` and `step` in fp32 with fast kernels enabled
- **THEN** logits match unfused gather/dense MLX and CUDA within fp32 tolerance (`rtol=1e-4, atol=1e-5`), and `num_parameters()` equals the exact element count of `_portable_state_dict()`

#### Scenario: Weight reload invalidates cached SwitchGLU stacked weights
- **WHEN** an MLX MoE model runs inference (populating any internal stacked-weight cache) and subsequently reloads different weights via `load()` or `update()`
- **THEN** subsequent inference immediately reflects the new weights and matches a freshly instantiated model loaded with the same checkpoint within fp32 tolerance (`rtol=1e-5, atol=1e-6`)

### Requirement: Autodiff isolation and training gradient parity
Training forward/backward passes (`forward`, `forward_with_aux`, and `mx.value_and_grad`) MUST retain fully differentiable pure-MLX fallback paths where custom Metal kernels lack VJP support, preserving exact MLX-vs-CUDA per-parameter fp32 backward gradient parity and toggle invariance.

#### Scenario: Fast-kernel toggle preserves MLX training gradients and CUDA gradient parity
- **WHEN** `mx.value_and_grad` runs on Mamba-2, MoE, and paired GDN-2 models with fast kernels enabled vs. disabled
- **THEN** all parameter gradients are finite, agree across the fast-kernel toggle, and match CUDA per-parameter gradients in fp32 conformance tests (`test_backend_parity.py`)

### Requirement: Single hardware seam preservation and Apple Silicon decode benchmark record
All MLX fast-kernel and `SwitchGLU` logic MUST remain strictly below `src/model/interface.py` (`src/model/metal_kernels.py` and `src/model/mlx_backend.py`), with zero `mlx`/`mlx_lm` imports in portable modules such as `src/serve/rewind.py`. Reproducible Apple Silicon decode benchmarks comparing fast kernels OFF vs. ON for `code-small-moe` and `paired_gdn2` vs. `paired_mamba2` MUST be recorded in `docs/benchmarks.md`.

#### Scenario: Portable import guard and benchmark record
- **WHEN** `tests/test_import_guard.py` runs and the Apple Silicon decode benchmark is executed for `code-small-moe`, `paired_gdn2`, and `paired_mamba2`
- **THEN** `tests/test_import_guard.py` passes with zero seam violations, and `docs/benchmarks.md` records measured developer Apple Silicon decode tok/s and before/after speedup ratios with hardware and MLX version provenance
