# e2e-synthetic-seam-verification Specification

## Purpose

Verifies end-to-end checkpoint, quantization, and inference-serving compatibility across the full Gorgon `0.1.0` training-to-Rust-harness pipeline at zero cloud cost using a tiny synthetic `0.1.0`-schema model.

## Requirements

### Requirement: Zero-cost synthetic 0.1.0 E2E pipeline seam verification
The test suite MUST provide a deterministic, zero-cloud-cost end-to-end integration test that drives a tiny `0.1.0`-schema checkpoint (`paired` Mamba-2/MoE + `use_block_attn_res: true` + `use_engram: true`) sequentially through `mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr -> quantize_checkpoint.py (W4A16 + INT8 Engram) -> Rust/Candle gorgon-serve -> native gorgon CLI`.

#### Scenario: Full synthetic 0.1.0 pipeline executes with zero missing keys and fp32 logit parity
- **WHEN** the synthetic E2E seam test executes each stage from pretrain through quantization and serves the resulting checkpoint via `gorgon-serve` queried by the native `gorgon` CLI
- **THEN** every checkpoint handoff loads with `0` missing or unexpected weight keys, `gorgon-serve` produces fp32 unquantized reference logits within `<= 1e-4` relative tolerance of the Python model, and the W4A16 + INT8 Engram quantized checkpoint serves valid completions through the native `gorgon` CLI
