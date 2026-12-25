# training/cuda-bf16-hotpath Specification

## Purpose

Define precision-safe BF16 CUDA execution invariants across Mamba-2 SSD scans, Liger fused linear cross-entropy, MoE token routing/dispatch, `BlockAttnRes`, FSDP2 mixed-precision wrapping, and 3D fused expert Muon updates so multi-GPU training achieves high Hopper Tensor Core MFU without violating FP32 parity or numerical stability contracts.

## ADDED Requirements

### Requirement: Precision-Safe FSDP2 MixedPrecisionPolicy Scoping
`wrap_backbone` in `src/model/cuda_distributed.py` MUST NOT apply `MixedPrecisionPolicy(param_dtype=torch.bfloat16)` to modules containing FP32-sensitive parameters (`MambaBlock`, `MoEBlock.router`, `MTPBlock`, `embedding`, `lm_head`). `SelectiveSSM._project` MUST defensively cast `dt_proj` weights/bias, `A_log`, and `D` to FP32 before projection and decay computation.

#### Scenario: FSDP2 BF16 wrapping preserves FP32 router and SSM parameters
- **WHEN** `wrap_backbone` wraps a BF16 paired `[Mamba-2 + MoE]` model on CUDA
- **THEN** `MambaBlock` and `MoEBlock.router` stay FP32-unsharded without dtype mismatch crashes, while `MoEBlock.experts`, `shared_experts`, and `AttentionBlock` use BF16 `param_dtype` with FP32 `reduce_dtype`.

### Requirement: 3D Fused Expert Muon Update Parity
`Muon.step()` in `src/model/cuda_muon.py` MUST orthogonalize `w_gate_up` (`(E, D, 2*d_ff)`) as independent `(D, d_ff)` gate and up matrices with `(d_ff, D)` update-norm scaling, and scale `w_down` (`(E, d_ff, D)`) using transposed `(D, d_ff)` dimensions so post-step weights match `nn.ModuleDict` experts within `<= 1e-4` rel in FP32.

#### Scenario: Post-step weights match between fused 3D and ModuleDict experts under Muon
- **WHEN** two identical models (`moe_fused_3d=True` vs `moe_fused_3d=False`) run one `Muon` optimizer step on identical FP32 inputs
- **THEN** their exported portable `safetensors` weights match within `1e-4` relative tolerance across all routed expert matrices.

### Requirement: BF16 Mamba-2 SSD Scan and Liger Fused CE Hot Paths
On CUDA BF16 training (`config.precision == "bf16"`), `SelectiveSSM._parallel_fused_cuda` MUST pass compute-dtype `X`, `B`, and `C` into `mamba_chunk_scan_combined` while keeping `delta`, `a`, and `D` in FP32, and `fused_linear_cross_entropy` MUST pass `flat_h.dtype` weights and activations into `LigerFusedLinearCrossEntropyLoss`. FP32 runs (`config.precision == "fp32"`) MUST remain bit-faithful to FP32 reference paths.

#### Scenario: FP32 numerical parity preserved while BF16 executes on Tensor Cores
- **WHEN** `config.precision == "fp32"`
- **THEN** `SelectiveSSM._parallel_fused_cuda` and `fused_linear_cross_entropy` execute in FP32 and match all existing conformance tests.
- **WHEN** `config.precision == "bf16"` on CUDA
- **THEN** `mamba_chunk_scan_combined` receives BF16 `X, B, C` with FP32 `dt, A, D`, and Liger FLCE receives BF16 hidden states and LM head weights with finite loss and gradients.

### Requirement: Fast MoE Dispatch, Safe QK-Max, and Compute-Dtype BlockAttnRes
- `MoEBlock._moe_gather` and `_moe_gather_ep` MUST invert `perm` in `O(N)` via `scatter_` instead of `O(N log N)` `argsort(perm)`, guard `torch._grouped_mm` with `% 8 == 0` alignment on `d_in` and `d_ff`, and on CUDA BF16 training use `torch.topk` and `flat_x.index_select(0, perm // k)` while keeping `argsort(..., stable=True)` and expand-gather on FP32/CPU.
- `AttentionBlock._record_qk_max` MUST avoid `fp16` pre-scale overflow by upcasting `fp16` inputs to FP32 and pre-scaling `q` before `matmul`.
- `BlockAttnRes.read()` MUST compute `V` and `key_norm` in compute dtype `cd` while keeping `(M, B, L)` logits and softmax in FP32.
- `scripts/train_dist.py --grad-checkpoint-mode` MUST set `cfg.grad_checkpoint = (mode != "none")` so CLI overrides work even when the YAML sets `grad_checkpoint: false`.

#### Scenario: FP16 QK-max tracking stays finite on large dot products
- **WHEN** `AttentionBlock._record_qk_max` runs on `fp16` inputs whose unscaled dot product exceeds `65504`
- **THEN** `_qk_max_logits` remains finite (no `inf` overflow).
