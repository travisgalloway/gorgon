# Proposal

## Why

Gorgon's CUDA backend (`src/model/cuda_backend.py`) currently relies on `mamba-ssm` and `causal-conv1d` custom CUDA extension builds for Mamba-2 acceleration, while Gated DeltaNet-2 (`GDN2Block`, Option C) only has an opt-in (`GORGON_ENABLE_FLA=1`) single-segment hook that lacks `cu_seqlens` varlen document-boundary masking and single-step recurrent decode acceleration. Adopting `fla-org/flash-linear-attention` (`fla`) Triton kernels behind `cuda_backend.py` provides pure-Triton fused kernels for Gated DeltaNet (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`) and Mamba-2 with native `cu_seqlens` (`IS_VARLEN`) document-boundary isolation, reducing fragile C++/CUDA extension build dependence while preserving Gorgon's single hardware seam (`src/model/interface.py`) and fp32 `~1e-4` numerical conformance.

## What Changes

- **Optional `cuda-fla` extra (`pyproject.toml`)**: Add a dedicated `cuda-fla` optional dependency group (`torch>=2.0`, `flash-linear-attention>=0.2`) so Linux/CUDA hosts can install FLA Triton kernels without breaking CPU/macOS installs (`cuda`) or existing `cuda-fast` (`mamba-ssm` + `causal-conv1d`) environments.
- **Lazy runtime auto-detection & status reporting (`src/model/cuda_backend.py`)**:
  - Replace the eager module-level `from fla.ops.gated_delta_rule import ...` import with lazy sentinel-cached probes (`_fla_chunk_gdn()`, `_fla_recurrent_gdn()`, `_fla_mamba2_scan()`), mirroring `_fused_scan()` and `_te_linear_cls()`.
  - Auto-enable FLA on CUDA tensors when installed (removing the opt-in `GORGON_ENABLE_FLA=1` requirement), while adding an explicit `GORGON_DISABLE_FLA=1` kill-switch for A/B benchmarking and fallback testing (mirroring `GORGON_DISABLE_METAL_FAST=1`).
  - Expose `fla_status()` and a one-time CUDA startup report without breaking the existing 2-tuple return contract of `fast_path_status()`.
- **Native `cu_seqlens` (`IS_VARLEN`) document-boundary packing (`src/model/cuda_backend.py`)**:
  - Add a deterministic `_seg_ids_to_cu_seqlens(seg_ids)` helper converting Gorgon's `(B, L)` `seg_ids` tensor into flattened 1D `cu_seqlens` offsets across batch rows and contiguous document spans (supporting both chunk-aligned and arbitrary mid-chunk boundaries).
  - Wire `cu_seqlens` into `GDN2Block._chunkwise_scan` (flattening `(B, L, ...)` to `(1, B*L, ...)` when `seg is not None` and reshaping outputs back to `(B, L, H, D)`) and into FLA's Mamba-2 kernel path when available, with automatic fallback to `mamba-ssm` -> pure-PyTorch when FLA is absent, disabled, on CPU, or when `b < 1e-2` in GDN-2.
- **Fused recurrent GDN-2 decode (`src/model/cuda_backend.py`)**:
  - Wire `fused_recurrent_gated_delta_rule` into `GDN2Block.step` on CUDA when FLA is available and `b >= 1e-2`, passing `initial_state=S_state`, `output_final_state=True`, and preserving `reset_mask` state zeroing and fp32 `~1e-4` parity with the pure-PyTorch step path.
- **Option C Phase-Rotated GDN-2 spike documentation**:
  - Document the mathematical and empirical verification that Gorgon's Option C RoPE phase rotation (`gdn_use_rope_phase=True`) and 2-tap trapezoidal write discretization (`gdn_use_trapezoidal=True`) factor cleanly as pre-scan real-valued transforms around FLA's real-valued `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule` (no custom Triton kernel fork required) in `docs/design/25-training-and-serving-frameworks-audit.md` and `docs/design/22-gdn2-phase-hybrid.md`.
- **Portable seam guard tightening (`tests/test_import_guard.py`)**:
  - Add `"fla"` and `"triton"` to `FORBIDDEN_ROOTS` so the subprocess seam guard guarantees zero `fla`/`triton`/`torch`/`mlx`/`bitsandbytes` imports above `src/model/`.
- **Hermetic CPU + GPU-gated conformance tests & CUDA benchmark ledger**:
  - Add hermetic CPU tests covering lazy FLA probing, `GORGON_DISABLE_FLA=1`, `_seg_ids_to_cu_seqlens` (chunk-aligned, mid-chunk, multi-batch), dispatch/fallback guards (`b < 1e-2`, CPU tensor, absent FLA), and fake-FLA kernel parity against pure-PyTorch `forward == step`, `prefill == decode`, and `doc_boundary` in fp32 (`rtol=1e-4, atol=1e-5`), alongside CUDA-gated real-FLA acceptance tests.
  - Add a benchmark harness/section in `docs/benchmarks.md` recording CUDA FLA vs. `mamba-ssm` vs. pure-PyTorch throughput and memory deltas (with honest provenance noting when real CUDA hardware measurement is pending on a Mac/CPU host).

### Scope & Non-Goals

- **Affected GitHub issue**: `#531` (`[CUDA Kernels] Adopt flash-linear-attention (FLA) Triton kernels behind cuda_backend`).
- **In scope**: `pyproject.toml`, `src/model/cuda_backend.py`, `tests/test_import_guard.py`, `tests/test_cuda_fla.py` (and extending `tests/test_gdn2.py` where appropriate), `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/design/22-gdn2-phase-hybrid.md`, `docs/benchmarks.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Non-goals**:
  - Removing `mamba-ssm` or `causal-conv1d` (`cuda-fast` remains supported as a fallback and Mamba-2 accelerator).
  - Modifying `src/model/interface.py`, `src/model/mlx_backend.py`, or any portable module above the hardware seam.
  - Implementing custom Triton kernels (the Option C spike confirms pre-scan RoPE/trapezoidal factoring suffices).
  - MoE grouped-GEMM / `SonicMoE` / `torchao` FP8 work (tracked separately in `#532`).

## Capabilities

### New Capabilities
- `architecture/cuda-fla-triton-kernels`: Optional `flash-linear-attention` (`fla`) Triton kernel acceleration behind `src/model/cuda_backend.py` for Gated DeltaNet-2 (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`) and Mamba-2, including lazy runtime auto-detection, `cu_seqlens` varlen document-boundary masking, graceful fallback, Option C phase-rotation factoring, and benchmark recording.

### Modified Capabilities
- `architecture/portable-seam-hygiene`: Expand the portable import-guard forbidden backend roots to explicitly forbid `fla` and `triton` in addition to `mlx`, `torch`, and `bitsandbytes`.

## Impact

- **Dependencies**: Adds optional `cuda-fla` extra in `pyproject.toml`; zero impact on default, `mlx`, `cuda`, or `cuda-fast` installs.
- **Runtime**: `src/model/cuda_backend.py` gains lazy FLA kernel dispatch with `GORGON_DISABLE_FLA=1` opt-out and full fallback preservation; `fast_path_status()` keeps its existing 2-tuple signature.
- **Verification**: `tests/test_import_guard.py` enforces `fla`/`triton` seam isolation; CPU hermetic tests validate varlen `cu_seqlens`, dispatch, fallback, and parity contracts on macOS/Linux CI without requiring a GPU, while real-FLA tests execute automatically on CUDA hosts with `cuda-fla` installed.
- **Docs**: Updates `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/design/22-gdn2-phase-hybrid.md`, `docs/benchmarks.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
