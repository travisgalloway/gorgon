## ADDED Requirements

### Requirement: Opt-In Hopper FP8 Training Configuration and CLI
`MambaConfig` MUST expose `fp8_training: bool = False` (validated to require `precision == "bf16"` when `True`), and `scripts/train_dist.py` MUST expose `--fp8` to enable `cfg.fp8_training = True` without affecting default BF16 or FP32 runs.

#### Scenario: fp8_training with non-BF16 precision raises ValueError
- **WHEN** `MambaConfig(precision="fp32", fp8_training=True)` is constructed
- **THEN** a `ValueError` is raised requiring `precision="bf16"`.

### Requirement: Precision-Safe Dense FP8 Conversion with FSDP2 FP8 All-Gather
`apply_fp8_training(model, *, enable_fsdp_all_gather: bool = True)` in `src/model/cuda_distributed.py` MUST convert only 16-aligned dense `nn.Linear` layers outside `MambaBlock`, `MoEBlock.router`, `embedding`, `lm_head`, `mtp_blocks`, `critic_heads`, and `attn_res` via `torchao.float8.convert_to_float8_training` on Hopper+ CUDA (SM >= 9.0), and MUST gracefully return `0` without raising when `torchao` is absent or the device is pre-SM 9.0.

#### Scenario: FP8 module filter excludes MambaBlock, router, and embeddings
- **WHEN** the FP8 linear filter evaluates FQNs from a paired `[Mamba-2 + MoE]` model
- **THEN** `MambaBlock` linears, `moe.router`, `embedding`, and unaligned linears return `False`, while 16-aligned `AttentionBlock` and `shared_experts` linears return `True`.

#### Scenario: Missing torchao or non-Hopper GPU degrades gracefully
- **WHEN** `apply_fp8_training(model)` runs on CPU or without `torchao` installed
- **THEN** it returns `0` without modifying model layers or raising an exception.

### Requirement: Rowwise FP8 Scaled Grouped GEMM with BF16 Fallback
When `config.fp8_training` is `True` on SM 9.0+ CUDA with 16-aligned expert dimensions and a verified `torch._scaled_grouped_mm` probe, `_Fused3DExperts.forward` MUST execute routed expert GEMMs in FP8 via `_fp8_rowwise_grouped_mm`; when unsupported, unaligned, or disabled via `GORGON_DISABLE_FP8_GROUPED_MM=1`, it MUST fall back transparently to BF16 grouped GEMM.

#### Scenario: Disabled FP8 grouped GEMM falls back to BF16 grouped GEMM
- **WHEN** `GORGON_DISABLE_FP8_GROUPED_MM=1` is set
- **THEN** `_scaled_grouped_mm_fn()` returns `None` and `_Fused3DExperts.forward` executes on the BF16 grouped-GEMM path.
