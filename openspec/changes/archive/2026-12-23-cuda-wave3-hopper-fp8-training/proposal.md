# Proposal: CUDA Wave 3 — Opt-In Hopper SM 9.0 FP8 Training (`torchao` + `torch._scaled_grouped_mm`)

## Why

NVIDIA H100/H200 SXM (Hopper SM 9.0) provides `1,979 TFLOP/s` dense FP8 Tensor Core throughput (2× BF16), and PyTorch `torchao` (`Float8LinearConfig(enable_fsdp_float8_all_gather=True)`) plus `torch._scaled_grouped_mm` unlock an additional `1.25×–1.40×` end-to-end training speedup over BF16 while cutting FSDP2 weight all-gather bandwidth by 50%. Enabling opt-in Hopper FP8 on Gorgon's dense linear layers (excluding Mamba-2 SSM, router, norms, and embeddings) and `_Fused3DExperts` MoE GEMMs pushes 8× H100/H200 SXM throughput toward `45k–60k tok/s/GPU` with graceful BF16 fallback on non-Hopper GPUs or hosts without `torchao`.

## What Changes

- **Config & CLI (`src/model/blocks.py`, `scripts/train_dist.py`):**
  - Add `fp8_training: bool = False` to `MambaConfig` (validated to require `precision == "bf16"` when enabled).
  - Add `--fp8` CLI flag to `scripts/train_dist.py`.
- **Precision-safe `torchao` dense FP8 conversion (`src/model/cuda_distributed.py`):**
  - Add `apply_fp8_training(model, *, enable_fsdp_all_gather: bool = True) -> int` called in `scripts/train_dist.py` before `wrap_backbone`, converting only 16-aligned `nn.Linear` modules inside `AttentionBlock`, `MoEBlock.shared_experts`, and `engram_blocks` via `torchao.float8.convert_to_float8_training`, while explicitly excluding `MambaBlock`, `MoEBlock.router`, `embedding`, `lm_head`, `mtp_blocks`, `critic_heads`, and `attn_res`.
  - Gracefully return `0` (with a diagnostic warning) when `torchao` is not installed or CUDA compute capability is `< 9.0`.
- **Rowwise FP8 grouped GEMM for `_Fused3DExperts` (`src/model/cuda_backend.py`):**
  - Add `_scaled_grouped_mm_fn()` (probed once on SM 9.0 CUDA for `torch._scaled_grouped_mm` forward + backward) and `_fp8_rowwise_grouped_mm` with dynamic per-row E4M3 quantization of activations and weights and clean BF16 fallback when unsupported or disabled via `GORGON_DISABLE_FP8_GROUPED_MM=1`.
  - Route `_Fused3DExperts.forward` through `_fp8_rowwise_grouped_mm` when `config.fp8_training` is `True`, `D % 16 == 0`, `d_ff % 16 == 0`, and `_scaled_grouped_mm_fn()` is available.

## Capabilities

### New Capabilities
*(None)*

### Modified Capabilities
- `training/cuda-bf16-hotpath`: Add requirements for opt-in Hopper FP8 training config/CLI, precision-safe `torchao` dense linear conversion with FSDP2 FP8 all-gather, and rowwise `torch._scaled_grouped_mm` expert execution with graceful BF16 fallback.

## Impact

- Affected files: `src/model/blocks.py`, `src/model/cuda_distributed.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`, `tests/test_cuda_moe.py`.
- Non-goals: No changes to default `fp8_training=False` BF16/FP32 runs, portable `safetensors` keys, or Rust `harness/`.
- Affected GitHub issue: `#573` (Gorgon 0.1.0 Stage 1 Pretraining).
