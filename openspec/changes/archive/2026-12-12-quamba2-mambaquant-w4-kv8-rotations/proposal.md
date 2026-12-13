# Proposal

## Why

Naive 4-bit weight quantization degrades Mamba-2 selective state-space models by >20% due to heavy-tailed projection outliers and recursive error amplification in the selective scan. Crucially, *MambaQuant* (arXiv:2501.13484) proves that plain QuaRot-style Hadamard rotations also severely degrade Mamba-2 because the parallel scan amplifies channel-wise variance heterogeneity. Before deploying Gorgon's small-rung and MVP hybrid Mamba-2/MoE checkpoints under Mixed Precision W4+KV8, we need mathematically invariant offline outlier-suppression transforms folded directly into weights (zero runtime rotation latency), expert-balanced MoE calibration sampling, explicit rejection of plain Hadamard on Mamba-2, and quantitative BPB + long-context 32k–128k state-drift gates (`#462`).

## What Changes

- **Offline Quamba2 / MambaQuant Rotation & Smoothing Core (`src/eval/quant_rotations.py`)**:
  - Implement portable, pure-NumPy offline **MambaQuant Smooth-Fused + KLT-Enhanced** transforms (arXiv:2501.13484) and **Quamba2 channel-sorting + compute-invariance rearrangement** (arXiv:2503.22879) for Mamba-2 (`in_proj`, `out_proj`, `x_proj` `B`/`C` state-space KLT), MoE expert linears (`experts.*.gate/up/down`, `shared_experts.*.gate/up/down`), and hybrid attention blocks (`qkv_proj`/`o_proj`), folded strictly offline into weights and adjacent `RMSNorm` layers with **zero runtime rotation overhead**.
  - **Explicitly forbid plain QuaRot-style Hadamard rotations on Mamba-2**: passing `method="hadamard"` (or any alias) raises a `ValueError` citing MambaQuant (arXiv:2501.13484).
  - Add **expert-balanced calibration sampling** so rare/specialized MoE experts receive bounded minimum token representation during calibration activation collection and do not clip under W4 quantization.
- **W4+KV8 Mixed-Precision Policy (`src/eval/quantize.py`, `src/model/blocks.py`, `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `scripts/quantize_checkpoint.py`)**:
  - Enforce the W4+KV8 precision policy in `quant_targets` / `w4_kv8_quant_targets`: keep `dt` (`dt_proj`, `dt_bias`), `A_log`, `D`, `conv`/`conv1d`, `router`, norms, and recurrent state `h` in FP16/FP32; keep `B`/`C` (`x_proj`), tied LM head (`embedding`), and attention KV cache in **INT8**; quantize `in_proj`, `out_proj`, and MoE expert linears in **W4** (group size 64).
  - Add optional `kv_cache_bits: Optional[int] = None` (default `None` = OFF/byte-identical; `8` = per-head symmetric INT8 KV cache quantization) to `MambaConfig` and `AttentionBlock` on both MLX and CUDA backends, and regenerate `swift/engine/Benchmarks/configs/{poc,poc-small}.config.json`.
  - Wire `--rotation-method {none,smooth_klt,quamba2}` and calibration controls into `scripts/quantize_checkpoint.py` (recording rotation metadata cleanly without breaking `QuantSpec` decoding in Swift).
- **W4+KV8 Conformance & Long-Context State-Drift Gates (`src/conformance/quant_parity.py`, `src/eval/code_needle.py`)**:
  - Extend `src/conformance/quant_parity.py` with `check_bpb_degradation` verifying `<= 2%` relative BPB degradation (`(q_bpb - fp_bpb) / fp_bpb <= 0.02`) vs FP16 on dense and MoE checkpoints.
  - Extend `src/eval/code_needle.py` with `evaluate_code_needle_state_drift` and `LONG_CONTEXT_DRIFT_LENS = (32768, 65536, 131072)` to verify bounded recurrent state drift and retrieval parity under W4+KV8 vs FP16 across 32k–128k contexts with zero runtime rotation overhead.
- **Living Documentation & Seam Guard**:
  - Register `src.eval.quant_rotations` in `tests/test_import_guard.py::PORTABLE_MODULES`.
  - Update `docs/feature-matrix.md` (`MODEL-17`) and `docs/test-plan.md` in the same change.

### Non-Goals

- **No runtime rotation kernels**: No online Hadamard, KLT, or Walsh-Hadamard Metal/CUDA kernels are added; all transforms fold offline into existing parameter shapes.
- **No W4A4 activation quantization**: Activations remain FP16/FP32 except for INT8 attention KV cache (`KV8`).
- **No Swift `QuantSpec` breaking changes**: The quantized safetensors + `.config.json` `quant` sidecar remains backward-compatible with `swift/engine/Sources/MonicaEngine/Quantization.swift`.

### Affected GitHub Issues

- `#462`: `[P1 / Quant] Quamba2 / MambaQuant KLT & Smooth-Fused rotations for W4+KV8 (forbid plain Hadamard)`

## Capabilities

### New Capabilities
- `quantization/w4-kv8-outlier-rotations`: Offline Quamba2/MambaQuant KLT & Smooth-Fused outlier rotations, plain-Hadamard prohibition on Mamba-2, expert-balanced MoE calibration sampling, W4+KV8 mixed-precision policy, <=2% relative BPB gate, and 32k–128k long-context state-drift verification.

### Modified Capabilities
<!-- No existing OpenSpec capability requirements are modified. -->

## Impact

- **Portable core (pure NumPy, above the hardware seam)**: `src/eval/quant_rotations.py` (new), `src/eval/quantize.py`, `src/eval/code_needle.py`, `src/conformance/quant_parity.py`, `src/model/blocks.py`.
- **Backends (below the seam)**: `src/model/mlx_backend.py`, `src/model/cuda_backend.py` (optional `kv_cache_bits=8` symmetric INT8 KV cache path in `AttentionBlock`, default `None` byte-identical).
- **CLI & Bench Configs**: `scripts/quantize_checkpoint.py`, `swift/engine/Benchmarks/configs/{poc,poc-small}.config.json`.
- **Tests & Docs**: `tests/test_import_guard.py`, `tests/test_quant_rotations.py` (new), `tests/test_quant_parity.py`, `tests/test_quant_checkpoint.py`, `tests/test_code_needle.py`, `docs/feature-matrix.md`, `docs/test-plan.md`.
