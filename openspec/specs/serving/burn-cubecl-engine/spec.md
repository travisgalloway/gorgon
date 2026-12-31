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

### Requirement: GPU-Resident Soft-MTP Sequential Drafting
When a loaded checkpoint includes Soft-MTP draft heads (`mtp_blocks`), `BurnGorgonEngine` on Metal or CUDA SHALL execute `draft_mtp` entirely on GPU using GPU-resident `mtp_blocks`, the shared GPU `lm_head`, and on-device `argmax_f32` (`4 B/draft` host readback), keeping `last_trunk_hidden` resident on GPU without retaining a CPU copy of `lm_head`.

#### Scenario: GPU Soft-MTP draft matches Candle and CPU references
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `mtp_depth = 2`, runs prefill or step, and invokes `draft_mtp(state, last_token, 2)`
- **THEN** the drafted token IDs match `CandleGorgonEngine::draft_mtp` and `CpuGorgonModel::draft_mtp` token-for-token using zero-initialized per-draft Mamba scratch state

#### Scenario: GPU Soft-MTP drafting avoids host logit readback
- **WHEN** `BurnGorgonEngine` drafts `K` tokens with `GpuMtpBlock` on Metal or CUDA
- **THEN** each draft depth computes its winning token via GPU `argmax_f32` reading back a single `i32` (`4 B`) rather than copying full `(vocab_size,)` `f32` logits to the host

### Requirement: Batched GPU Verification With Soft-MTP Enabled
`BurnGorgonEngine` on Metal or CUDA SHALL keep batched `M in 2..=4` GPU verification (`can_batch_m() == true`) enabled when `mtp_blocks` is non-empty, capturing per-token GPU trunk hidden states during `step_batch_m` and restoring `last_trunk_hidden` on GPU during `commit_verify_block` rollback.

#### Scenario: Partial acceptance restores GPU trunk hidden state for subsequent drafts
- **WHEN** `verify_block` evaluates a multi-token draft block with `mtp_blocks` enabled on Metal or CUDA and `commit_verify_block` accepts `accepted < M` tokens
- **THEN** `state.last_trunk_hidden` is restored on GPU to the trunk hidden state at `accepted - 1` (or the pre-block state when `accepted == 0`), and a subsequent `draft_mtp` produces the exact same tokens as sequential single-token decode of the accepted prefix

### Requirement: Batched On-Device Greedy Verification
`BurnGorgonEngine` on Metal or CUDA SHALL implement `verify_block_greedy` by running batched GPU `argmax_f32` across all `M` verified rows in a single kernel launch and reading back `M` `i32` token IDs (`4 * M` bytes) instead of full `(M, vocab_size)` `f32` logits.

#### Scenario: Batched GPU argmax handles ties and NaN rows safely
- **WHEN** `verify_block_greedy` runs on an `M`-token block on Metal or CUDA
- **THEN** each of the `M` returned winning token IDs matches host `total_cmp` argmax over the corresponding `verify_block` logit row, with ties broken to the smallest index and NaN entries ignored

### Requirement: Tiled M<=16 GPU Prefill Projection and MoE Batching
During non-replay prompt and suffix prefill (`capture_replay == false`), `BurnGorgonEngine` on Metal or CUDA SHALL batch up to `M = 16` tokens per chunk across W4A16/W8A16/dense linear projections and deduplicated active-expert MoE blocks (reading each weight matrix and active expert at most once per chunk) while keeping sequential per-token recurrence for `conv1d`, Mamba-2 SSM state updates, and GQA KV-cache decode.

#### Scenario: 20-token prefill across M=16 and M=4 chunks matches Candle fp32 reference
- **WHEN** `BurnGorgonEngine` on Metal or CUDA prefills a 20-token sequence (dispatched as an `M = 16` chunk followed by an `M = 4` chunk) across dense, W4A16, and Block AttnRes configurations
- **THEN** all 20 output logit rows match `CandleGorgonEngine::prefill` within `1e-4` relative tolerance in `fp32`

### Requirement: Opt-In FP16 GPU Recurrent and KV Cache State
`BurnGorgonEngine` on Metal or CUDA SHALL accept `WeightPrecision` (`--dtype f16|f32`) and store GPU-resident Mamba-2 `ssm_state` and GQA KV caches in `half::f16` when `dtype == F16` (while executing recurrence and online-softmax math in `f32` and keeping portable `StateSnapshot` values in `f32`) and in `f32` when `dtype == F32`.

#### Scenario: FP16 GPU state preserves greedy token equivalence and ReplaySSM rollback
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `WeightPrecision::F16`, runs prefill, incremental greedy decode, `verify_block` + partial `commit_verify_block`, and `snapshot`/`restore`
- **THEN** all outputs remain finite, ReplaySSM rollback and snapshot restore preserve state integrity, and greedy decoded tokens match `WeightPrecision::F32` on well-conditioned prompts

#### Scenario: FP32 mode retains strict 1e-4 parity
- **WHEN** `BurnGorgonEngine` runs with `WeightPrecision::F32` (including `--parity-fixture` and `tests/test_gorgon_serve_parity.py`)
- **THEN** `ssm_state` and KV caches remain in `f32` and match Candle and Python `fp32` references within `1e-4` relative tolerance
