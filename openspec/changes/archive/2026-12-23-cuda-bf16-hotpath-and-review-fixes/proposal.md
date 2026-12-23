# Proposal

## Why

Live `1× H200` profiling and senior code review of the `0.1.0` CUDA throughput stack (`#573`) uncovered two blocking multi-GPU correctness bugs (FSDP2 `MixedPrecisionPolicy` casting FP32-sensitive `SelectiveSSM` and `MoEBlock.router` weights to `bf16`, and inverted/coupled `Muon.step()` update-norm scaling on `_Fused3DExperts`), five medium/low review issues, and four FP32-in-BF16 hot-path bottlenecks capping `1× H200` MFU at `10.8%` (`15,635 tok/s`). Fixing these before launching multi-GPU Stage 1 pretraining prevents distributed crashes, restores exact Muon parity on 3D fused experts, and unlocks Hopper BF16 Tensor Core throughput across all 24 Mamba-2 layers, `LigerFusedLinearCrossEntropyLoss`, MoE routing/dispatch, and `BlockAttnRes`.

## What Changes

- **Code Review Remediation (`#573`):**
  - Scope FSDP2 `MixedPrecisionPolicy(param_dtype=torch.bfloat16)` in `src/model/cuda_distributed.py::wrap_backbone` away from FP32-sensitive modules (`MambaBlock`, `MoEBlock.router`, `MTPBlock`) and add defensive `_f32(...)` casts in `SelectiveSSM._project`.
  - Fix `Muon.step()` 3D fused expert scaling and orthogonalization (`src/model/cuda_muon.py`) so `w_gate_up` (`(E, D, 2*d_ff)`) splits into independent `(D, d_ff)` matrices with `(d_ff, D)` scale and `w_down` (`(E, d_ff, D)`) uses transposed `(D, d_ff)` scale, matching `nn.ModuleDict` experts exactly.
  - Fix `fp16` overflow in `AttentionBlock._record_qk_max`, add `% 8 == 0` alignment guard to `torch._grouped_mm` dispatch, fix `--grad-checkpoint-mode` CLI override when YAML sets `grad_checkpoint: false`, wrap `GDN2Block._conv_seq` with `_call_causal_conv1d`, remove dead `_call_fused_scan`, and pass `device` into `_Fused3DExperts`.
- **BF16 Hot-Path Performance Fixes (`#573`):**
  - Pass compute-dtype (`cd`, BF16 on BF16 runs, FP32 on FP32 runs) `X`, `B`, `C` into `mamba_chunk_scan_combined` in `SelectiveSSM._parallel_fused_cuda` while keeping `delta`, `a`, and `D` in FP32.
  - Pass compute-dtype (`flat_h.dtype`) activations and weights into `LigerFusedLinearCrossEntropyLoss` in `src/model/cuda_train_step.py::fused_linear_cross_entropy`.
  - Optimize `MoEBlock` dispatch/combine (`O(N)` `scatter_` permutation inversion instead of `O(N log N)` `argsort(perm)`, `torch.topk` on CUDA BF16 training, and `flat_x.index_select(0, perm // k)` without materializing an extra `(N*k, D)` buffer).
  - Keep `BlockAttnRes.read()` residual bank `V` and `key_norm` in `cd` (hitting `LigerRMSNorm`), keeping only `(M, B, L)` logits and softmax in FP32.
- **Verification & Hardware Perf Test:**
  - Add targeted unit tests for post-step Muon weight parity (`moe_fused_3d=True` vs `False`), `fp16` QK-max safety, `--grad-checkpoint-mode` override, and multi-microbatch `grad_accum` parity.
  - Re-run the single-GPU `1× H200` Vast.ai perf test (auto-destroy on exit) to verify finite loss/grad norms and measure before/after `tok/s` and MFU.

## Capabilities

### New Capabilities
- `training/cuda-bf16-hotpath`: Precision-safe BF16 CUDA training hot paths for Mamba-2 SSD scan, Liger fused linear cross-entropy, MoE token dispatch/combine, `BlockAttnRes`, FSDP2 mixed-precision scoping, and 3D fused expert Muon parity.

### Modified Capabilities
<!-- No existing specs modified -->

## Non-Goals

- Full-corpus classifier pruning, BFD packing + `FlexAttention` varlen `seg_ids`, AST-FIM grammar expansion, and `SonicMoE` integration remain deferred to `0.2.0` (`#588`).
- `mamba_split_conv1d_scan_combined` layout refactor and multi-node FP8 recipes remain out of scope for this change.

## Impact

- **Affected files:** `src/model/cuda_backend.py`, `src/model/cuda_distributed.py`, `src/model/cuda_muon.py`, `src/model/cuda_train_step.py`, `scripts/train_dist.py`, `tests/test_cuda_moe.py`, `tests/test_cuda_muon.py`.
- **Hardware seam:** Zero changes above `src/model/interface.py`; `tests/test_import_guard.py` remains green.
- **Affected GitHub issues:** `#573` (Stage 3 `0.1.0` pretraining throughput & correctness).
