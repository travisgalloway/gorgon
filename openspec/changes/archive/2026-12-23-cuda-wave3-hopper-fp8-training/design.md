# Design: CUDA Wave 3 — Opt-In Hopper SM 9.0 FP8 Training (`torchao` + `torch._scaled_grouped_mm`)

## Context

See [proposal.md](./proposal.md). Hopper FP8 requires keeping numerically sensitive state-space and routing layers in FP32/BF16 while moving compute-heavy 16-aligned dense linears and MoE expert GEMMs to E4M3 FP8.

```mermaid
flowchart LR
  CLI["train_dist.py --fp8"] --> CFG["cfg.fp8_training=True (requires precision=bf16)"]
  CFG --> AO["apply_fp8_training(model) via torchao"]
  AO -->|"excludes MambaBlock, router, embed, lm_head"| FSDP["wrap_backbone(FSDP2)"]
  FSDP --> COMP["PairedBlock torch.compile"]
  COMP --> MOE["_Fused3DExperts -> _fp8_rowwise_grouped_mm (fallback: BF16 grouped_mm)"]
```

## Goals / Non-Goals

**Goals:**
- Provide opt-in `MambaConfig.fp8_training` + `--fp8` CLI flag.
- Convert 16-aligned `AttentionBlock`, `shared_experts`, and `engram_blocks` `nn.Linear` layers via `torchao` `Float8LinearConfig(enable_fsdp_float8_all_gather=True)` before `wrap_backbone`.
- Support dynamic rowwise FP8 `torch._scaled_grouped_mm` in `_Fused3DExperts` with automatic startup forward+backward probing and transparent BF16 fallback.

**Non-Goals:**
- Converting `MambaBlock` SSM projections (`in_proj`, `x_proj`, `dt_proj`, `out_proj`) or `MoEBlock.router` to FP8.
- Modifying portable `safetensors` serialization (weights remain BF16/FP32 on disk).

## Decisions

1. **Strict `module_filter_fn` (`src/model/cuda_distributed.py::is_fp8_eligible_linear`):**
   - Pure helper accepting `(mod, fqn: str) -> bool` so it is directly unit-testable without `torchao` or CUDA.
   - Returns `False` unless `isinstance(mod, nn.Linear)`, `mod.in_features % 16 == 0`, `mod.out_features % 16 == 0`, and `fqn` does not match any excluded prefix/segment (`embedding`, `lm_head`, `router`, `mtp_blocks`, `critic_heads`, `attn_res`, or any `MambaBlock` submodule identified by walking `model.named_modules()`).
2. **Startup probe for `torch._scaled_grouped_mm` (`src/model/cuda_backend.py`):**
   - Dynamic E4M3 quantization helper `_quantize_fp8_rowwise(x)` clamps amax to `1e-12`, computes `scale = amax / 448.0`, casts `(x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)`, and returns `(q, scale.to(torch.float32))`.
   - `_Fp8RowwiseGroupedMM(torch.autograd.Function)` executes forward via `torch._scaled_grouped_mm(a_fp8, b_fp8_colmajor, scale_a, scale_b, offs=offs, out_dtype=a.dtype)` and backward `dA`/`dB` via BF16 `torch._grouped_mm` (guaranteed stable on PyTorch 2.8 without FP8 transpose layout bugs, while accelerating forward GEMMs at 2× Hopper FP8 speed and keeping weight-grad accumulation exact in BF16/FP32).
   - `_probe_scaled_grouped_mm_callable` verifies both forward and backward on a tiny `(16, 16) x (1, 16, 16)` CUDA tensor at init; if PyTorch 2.8 rejects any argument or layout, `_SCALED_GROUPED_MM_FN = False` and `_Fused3DExperts` seamlessly runs BF16 `torch._grouped_mm`.

## Risks / Trade-offs

- [Risk] `torchao` not pre-installed in base PyTorch 2.8 container → Mitigation: `apply_fp8_training` degrades gracefully and prints a clear install hint (`pip install torchao`), while `_fp8_rowwise_grouped_mm` uses native PyTorch 2.8 `torch._scaled_grouped_mm` with zero external dependency.
- [Risk] `torch._scaled_grouped_mm` stride/alignment restrictions on PyTorch 2.8 → Mitigation: Verified by live startup probe + 5-min Hopper smoke test with transparent BF16 fallback.
