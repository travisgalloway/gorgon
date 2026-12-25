# Tasks

## 1. Zero-Graph-Break Compiled RMSNorm

- [x] 1.1 Update `RMSNorm.forward` in `src/model/cuda_backend.py` to skip `_call_liger_rms_norm` when `torch.compiler.is_compiling()` is `True` (unless `GORGON_LIGER_IN_COMPILE=1` is set), while keeping eager CUDA Liger dispatch and bit-identical FP32 execution; add unit tests covering compiled bypass, eager Liger dispatch, `GORGON_LIGER_IN_COMPILE=1`, and FP32 parity (`pytest tests/test_cuda_moe_fused.py -k rms_norm`).

## 2. Fused Causal Conv1D + SiLU in MambaBlock

- [x] 2.1 Update `_call_causal_conv1d`, `MambaBlock._conv_seq`, and `MambaBlock.forward` in `src/model/cuda_backend.py` to pass `activation="silu"` into `causal_conv1d_fn` when `seg_ids is None` on CUDA and skip the redundant `_silu` call, while preserving `_conv_seq_seg` + `_silu` for `seg_ids != None` and unfused CPU/fallback paths; add unit tests verifying fused `activation="silu"` dispatch, `seg_ids` isolation, and numerical parity (`pytest tests/test_cuda_moe_fused.py -k conv1d_silu`).

## 3. Zero-Token Expert Guard on `torch._grouped_mm`

- [x] 3.1 Add `_should_guard_empty_experts` and active-expert filtering (`counts > 0`) to `_run_grouped_mm_3d` and `_run_grouped_mm_experts` in `src/model/cuda_backend.py` (triggered when `total_tokens < E * 16`, Blackwell SM `>= 10`, or `GORGON_GUARD_EMPTY_EXPERTS=1`, and overridable via `GORGON_GUARD_EMPTY_EXPERTS=0`); add unit tests verifying zero-token experts are filtered out of `offs` and outputs match the loop reference (`pytest tests/test_cuda_moe_fused.py -k empty_expert`).

## 4. Config & Distributed Training CLI Sweep / Profiling Controls

- [x] 4.1 Add validated `torch_compile_mode: str = "default"` to `MambaConfig` in `src/model/blocks.py` (`default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs`) and wire it into regional/full `torch.compile` in `src/model/cuda_backend.py`; add `--chunk-size`, `--compile-mode`, and `--profile-steps` (rank-0 `torch.profiler` operator table + `<out>/profiler_trace.json` export) to `scripts/train_dist.py` and verify via unit tests (`pytest tests/test_train_dist.py tests/test_cuda_moe_fused.py -k "compile_mode or chunk_size or profile_steps"`).
- [x] 4.2 Document `--chunk-size`, `--compile-mode`, `--profile-steps`, and low-cost PCIe ZeRO-2 guidance in `docs/usage.md` and verify portable seam & full affected test suite pass (`pytest tests/test_import_guard.py tests/test_cuda_moe_fused.py tests/test_train_dist.py -q`).
