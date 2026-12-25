# Proposal

## Why

Gorgon 0.1.0's verified BF16 CUDA training stack (`0a2e4ff`) reaches `19,866 tok/s` (~15% MFU) on 1× H200, leaving significant BF16 throughput and activation-VRAM savings on the table before launching Stage 1 pretraining (#573) on lower-cost 8× GPU nodes (RTX 5090 / RTX PRO 5000 / A100 SXM4 / RTX PRO 6000). Four low-risk, zero-architecture-change fixes remove 56+ `torch.compile` graph breaks on `RMSNorm`, fuse `causal_conv1d + SiLU` across all 24 Mamba-2 layers, guard `torch._grouped_mm` against PyTorch `#152668`/`#172439` empty-expert backward hangs/NaNs on Hopper/Blackwell, and expose CLI sweep/profiling controls (`--chunk-size`, `--compile-mode`, `--profile-steps`) for systematic multi-GPU hardware shootouts.

## What Changes

- **Zero-graph-break `RMSNorm` under `torch.compile`** (`src/model/cuda_backend.py`): Skip `_call_liger_rms_norm` (`@_dynamo_disable`) when `torch.compiler.is_compiling()` is `True` (unless `GORGON_LIGER_IN_COMPILE=1`) so PyTorch Inductor fuses `RMSNorm + residual add + cast` across all 28 layers without graph breaks, while retaining `LigerRMSNormFunction` for eager CUDA execution and bit-identical FP32 paths.
- **Fused `causal_conv1d + SiLU` in `MambaBlock`** (`src/model/cuda_backend.py`): Pass `activation="silu"` directly into `causal_conv1d_fn` on CUDA when `seg_ids is None`, eliminating 24 standalone `_silu` HBM round-trips per microbatch while preserving FP32 parity and `seg_ids` boundary-aware conv behavior.
- **Zero-token expert guard on `torch._grouped_mm`** (`src/model/cuda_backend.py`): Filter zero-count experts out of `offs` and weight slices in `_run_grouped_mm_3d` and `_run_grouped_mm_experts` when empty experts are possible (small microbatches `< E * 16` tokens with zero host sync on large batches, Blackwell SM >= 10, or `GORGON_GUARD_EMPTY_EXPERTS=1`), preventing Hopper backward hangs (`#152668`) and Blackwell backward NaNs (`#172439`).
- **Throughput sweep & profiling CLI knobs** (`src/model/blocks.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`):
  - Add validated `torch_compile_mode: str = "default"` to `MambaConfig` (`default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs`) and pass it to regional/full `torch.compile`.
  - Add `--chunk-size`, `--compile-mode`, and `--profile-steps` (rank-0 `torch.profiler` operator table + optional `<out>/profiler_trace.json`) to `scripts/train_dist.py`.

### Non-Goals

- Changing Gorgon 0.1.0's locked architecture, portable `safetensors` weight layout, or FP32 parity tolerances.
- Enabling FP8/MXFP8 training or adding external kernel dependencies (e.g., `SonicMoE`, `FlashAttention-3`) prior to hardware profiling on target low-cost nodes.
- Modifying portable Python modules above `src/model/interface.py` to import `torch` or `mlx`.

### Affected GitHub Issues

- `#573` (Gorgon 0.1.0 Stage 1 Pretraining)

## Capabilities

### New Capabilities

*(None — extends the existing `training/cuda-bf16-hotpath` capability.)*

### Modified Capabilities

- `training/cuda-bf16-hotpath`: Add requirements for zero-graph-break compiled `RMSNorm`, fused `causal_conv1d + SiLU`, zero-token expert guarding on `torch._grouped_mm`, and `train_dist.py` compile-mode / chunk-size / profiling CLI controls.

## Impact

- **Code:** `src/model/blocks.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`.
- **Tests:** `tests/test_cuda_backend.py` / `tests/test_cuda_moe_fused.py` / `tests/test_train_dist.py` (extending existing test suites) plus `tests/test_import_guard.py`.
- **Docs:** `docs/usage.md` (documenting `--chunk-size`, `--compile-mode`, `--profile-steps`, and low-cost PCIe ZeRO-2 guidance).
