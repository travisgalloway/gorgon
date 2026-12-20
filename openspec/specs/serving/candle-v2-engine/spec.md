## Purpose

Pure-Rust, zero-unsafe Candle inference engine for Gorgon v2 (Mamba-2, optional GDN-2, Gated GQA, SwiGLU/Latent MoE, SplitMix64 INT8 Engram, optional Block AttnRes, W4A16 affine linear quantization) with Python fp32 parity.

## Requirements

### Requirement: Pure-Rust Candle Gorgon v2 Model Execution
The local serving engine SHALL execute the Gorgon v2 architecture in pure Rust without any Python runtime, supporting paired `[Mixer + MoE]` and sequential block modes across Mamba-2, optional GDN-2, Gated GQA with RoPE and KV cache, SwiGLU MoE with optional shared/latent experts, Engram conditional memory, optional Block Attention Residuals, and tied output embeddings.

#### Scenario: Paired Mamba-2, Gated GQA, MoE, and Engram forward and step execution
- **WHEN** a portable Gorgon v2 checkpoint and `.config.json` sidecar are loaded and evaluated in `fp32` on a prompt sequence via full prefill and via token-by-token step
- **THEN** both paths produce finite logits of shape `(1, vocab_size)` matching `forward == step` within `1e-4` relative tolerance

#### Scenario: Optional v2+ architectural flags
- **WHEN** the `.config.json` sidecar enables `use_block_attn_res = true`, `moe_latent_dim > 0`, or `recurrent_mixer = "gdn2"`
- **THEN** the engine constructs and executes the corresponding residual bank, latent MoE bottleneck with post-aggregation RMSNorm, or GDN-2 recurrent mixer without requiring manual CLI overrides

### Requirement: Portable Checkpoint, Quantization, and HF Tokenizer Loading
The server SHALL load model weights from standard `.safetensors` files paired with a `.config.json` sidecar (including optional `quant` metadata for W4A16 group-affine linear layers and per-row symmetric INT8 Engram tables) and SHALL load the frozen HuggingFace `tokenizer.json` without any custom tokenizer format.

#### Scenario: W4A16 quantized linear and INT8 Engram checkpoint loading
- **WHEN** a checkpoint sidecar declares `quant` targets for W4A16 group-affine linear weights and `quant.engram_int8` targets for per-row symmetric INT8 Engram tables
- **THEN** the engine loads quantized linear weights and keeps INT8 Engram tables in compact 8-bit storage, dequantizing rows on lookup without inflating them to full fp32 tables in RAM

#### Scenario: Deterministic Engram SplitMix64 hashing parity
- **WHEN** Engram indices are computed for any token sequence with `orders`, `engram_n_heads`, and prime `engram_table_size`
- **THEN** the native Rust `u64` SplitMix64 hash seeded with `0x474F52474F4E5F45` produces bit-identical table indices to `src/model/engram.py` across boundary resets and step-by-step decoding

### Requirement: Cross-Language Python Numerical Parity
The engine's `fp32` forward and step logits SHALL match the Python reference implementation (`src/model/`) within `1e-4` relative tolerance across dense, MoE, Gated GQA, and Engram layers.

#### Scenario: Python-exported checkpoint parity verification
- **WHEN** a deterministic small Gorgon v2 fixture (covering Mamba-2, Gated GQA with QK-Norm + output gate, SwiGLU MoE + shared expert, and Engram) and its reference logits are exported from Python and evaluated by `gorgon-serve`
- **THEN** the maximum relative error between Rust and Python `fp32` logits for both prefill and incremental step is at most `1e-4`

### Requirement: Safe Cross-Platform Compilation and Workspace Invariant
The `gorgon-serve` crate SHALL enforce `unsafe_code = "forbid"` inherited from the workspace lints and SHALL compile and pass all tests on Linux, macOS, and Windows CPU CI runners with default features, keeping Metal and CUDA acceleration behind optional Cargo feature flags.

#### Scenario: Default CPU build with zero unsafe code
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` are run on Linux, macOS, or Windows without Metal or CUDA toolkits
- **THEN** all checks succeed with zero warnings and zero `unsafe` blocks across the workspace
