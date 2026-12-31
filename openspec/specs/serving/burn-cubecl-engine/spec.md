# burn-cubecl-engine Specification

## Purpose

Pure-Rust, zero-unsafe Burn `0.21` + CubeCL `0.10` inference engine (`BurnGorgonEngine`) and shared `gorgon-kernels` crate executing Gorgon `0.1.0` with custom fused W4A16/W8A16 `g64` GEMV, GPU-indexed batched MoE, fused Mamba-2 `M=1` step, GPU-resident Block AttnRes, Gated GQA KV cache, and Engram across Apple Silicon Metal (`burn/wgpu`), NVIDIA CUDA (`burn/cuda`), and portable CPU (`burn/ndarray`), selectable via `--engine burn|candle`.

## Requirements

### Requirement: Selectable Burn + CubeCL Inference Engine
`gorgon-serve` SHALL expose a CLI `--engine <burn|candle>` flag (defaulting to `candle` during initial rollout and switchable to `burn` once parity and throughput gates pass) that selects the Burn + CubeCL inference engine (`BurnGorgonEngine`) behind the shared `Engine` trait without altering any HTTP/SSE (`/v1/chat/completions`, `/v1/messages`, `/v1beta/models/*`, `/v1/rlvr/rollout_group`, `/v1/admin/*`) wire contract.

#### Scenario: Serving with `--engine burn` on Metal, CUDA, or CPU
- **WHEN** `gorgon-serve` is launched with `--engine burn --device metal` (or `--device cuda` / `--device cpu`) and a portable Gorgon `0.1.0` bundle (`weights.q4.safetensors` or `fp32`/`bf16`/`fp16` `.safetensors` + `.config.json` + `tokenizer.json`)
- **THEN** the server initializes `BurnGorgonEngine`, serves OpenAI/Anthropic/Google streaming and non-streaming requests identically to `--engine candle`, and rejects `--engine burn` with a clear actionable error if compiled without the corresponding Burn backend feature

#### Scenario: Full Gorgon 0.1.0 architectural coverage
- **WHEN** a Gorgon checkpoint configures paired `[Mixer + MoE]` or sequential blocks across Mamba-2, optional GDN-2, Gated GQA with RoPE and KV cache, SwiGLU/Latent MoE with shared experts, SplitMix64 INT8 Engram conditional memory, optional Block Attention Residuals, and tied or untied output embeddings
- **THEN** `BurnGorgonEngine` executes full prefill, stateful suffix prefill, incremental step, speculative `verify_block` + `commit_verify_block` (`ReplaySSM`), `draft_mtp`, `snapshot`/`restore`, and grouped RLVR `rollout_group`

### Requirement: On-Device W4A16 Group-Affine GEMV Without Weight Materialization
`BurnGorgonEngine` SHALL keep W4A16 `group_size=64` quantized weights (`weights.q4.safetensors`) in compact packed `u32` + packed `f16` `(scale, bias)` storage on the GPU and execute `M=1` decode matrix-vector multiplications directly on-device via a fused CubeCL kernel rather than materializing full `f16`/`f32` weight matrices.

#### Scenario: Direct W4A16 GEMV parity and memory footprint
- **WHEN** `BurnGorgonEngine` loads a W4A16 `group_size=64` quantized Gorgon `0.1.0` checkpoint (`3.137 GiB`) on Metal or CUDA
- **THEN** quantized linear weights remain packed on device (~`3.2 GiB` GPU weight footprint instead of `~10+ GiB` materialized `f16`), and W4A16 GEMV outputs match the `fp32` dequantized CPU reference within `1e-4` relative tolerance

#### Scenario: Apple Silicon Metal decode throughput gate
- **WHEN** `BurnGorgonEngine` decodes `M=1` tokens on Apple Silicon Metal (`200 GB/s` M1 Pro class or faster) from `runs/releases/0.1.0/weights.q4.safetensors`
- **THEN** the W4A16 GEMV kernels sustain at least `130 GB/s` effective memory bandwidth on large projections and end-to-end greedy decode throughput reaches the `>= 80–120 tok/s` target (`>= 100 tok/s` with batched MoE + fused Mamba-2 decode)

### Requirement: GPU-Indexed Batched Active-Expert MoE Dispatch
During `M=1` decode, `BurnGorgonEngine` SHALL dispatch only the `top_k` routed experts plus shared expert(s) selected by the router using GPU-resident expert index tensors (`topk_ids`) with zero host-device synchronization per MoE layer.

#### Scenario: Zero-host-sync batched MoE decode parity
- **WHEN** an MoE layer with `n_experts > top_k` executes a single-token decode step on Metal or CUDA
- **THEN** the router's `topk_ids` remain on GPU, batched `gate_up` and `down` W4A16/dense kernels evaluate only the active experts in at most 2 kernel launches per MoE layer, and the combined output matches dense all-expert masked aggregation within `1e-4` relative tolerance in `fp32`

### Requirement: Fused Mamba-2 Single-Token Recurrent Decode Kernel
`BurnGorgonEngine` SHALL execute each Mamba-2 layer's `M=1` recurrent update (causal `conv1d` state shift + SiLU + `softplus(dt)` + `exp(-exp(A_log) * dt)` + SSM state update + gated output projection input) inside a fused GPU kernel rather than dispatching dozens of separate elementwise ops per layer.

#### Scenario: Fused Mamba-2 step matches parallel prefill
- **WHEN** a prompt sequence is evaluated via parallel `prefill` and via token-by-token `step` using the fused Mamba-2 decode kernel in `fp32`
- **THEN** `forward == step` logits match within `1e-4` relative tolerance across all Mamba-2 layers and recurrent state snapshots remain bit-compatible across `snapshot`/`restore` and `ReplaySSM` rollback

### Requirement: Cross-Engine and Cross-Language Numerical Parity
`BurnGorgonEngine` `fp32` logits for `prefill`, `prefill_with_state`, `step`, and `verify_block` SHALL match both `CandleGorgonEngine` and the Python reference implementation (`src/model/`) within `1e-4` relative tolerance.

#### Scenario: Deterministic parity fixture verification
- **WHEN** `gorgon-serve --engine burn --parity-fixture <fixture.json>` is executed against a Python-exported Gorgon fixture covering Mamba-2, Gated GQA, SwiGLU MoE + shared expert, and SplitMix64 Engram
- **THEN** the maximum relative error for both prefill and incremental step logits is at most `1e-4`

### Requirement: Shared Zero-Unsafe Cross-Platform Kernel Crate
The shared `gorgon-kernels` crate and `BurnGorgonEngine` SHALL enforce `unsafe_code = "forbid"` inherited from the workspace lints and SHALL compile and pass all tests on Linux, macOS, and Windows CPU CI runners with default features, keeping Metal (`wgpu`) and CUDA (`cuda`) GPU runtimes behind optional Cargo feature flags.

#### Scenario: Cross-platform CPU build and workspace lints
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` are run on Linux, macOS, or Windows without Metal or CUDA toolkits
- **THEN** all checks succeed with zero warnings and zero `unsafe` blocks across `gorgon-kernels` and `gorgon-serve`
