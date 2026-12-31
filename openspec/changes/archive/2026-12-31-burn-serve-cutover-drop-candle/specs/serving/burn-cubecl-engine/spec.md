# Delta Specification: `serving/burn-cubecl-engine`

## MODIFIED Requirements

### Requirement: Selectable Burn + CubeCL Inference Engine
`gorgon-serve` SHALL use the Burn + CubeCL inference engine (`BurnGorgonEngine`) as its sole and default inference backend across CPU (`burn/ndarray`), Apple Silicon Metal (`--features metal` / `burn-metal`), and NVIDIA CUDA (`--features cuda` / `burn-cuda`) without any `candle-core` or `candle-nn` dependency in the Rust workspace and without altering any HTTP/SSE (`/v1/chat/completions`, `/v1/messages`, `/v1beta/models/*`, `/v1/rlvr/rollout_group`, `/v1/admin/*`) wire contract.

#### Scenario: Serving with `--engine burn` on Metal, CUDA, or CPU
- **WHEN** `gorgon-serve` is launched without `--engine` (or with `--engine burn` in any case) on `--device metal` (or `--device cuda` / `--device cpu`) with a portable Gorgon `0.1.0` bundle (`weights.q4.safetensors` or `fp32`/`bf16`/`fp16` `.safetensors` + `.config.json` + `tokenizer.json`)
- **THEN** the server initializes `BurnGorgonEngine`, serves OpenAI/Anthropic/Google streaming and non-streaming requests plus RLVR routes, and rejects `--device metal` or `--device cuda` with an actionable rebuild error if compiled without `--features metal` (`burn-metal`) or `--features cuda` (`burn-cuda`)

#### Scenario: Retired `--engine candle` flag is rejected cleanly
- **WHEN** `gorgon-serve` is invoked with `--engine candle`
- **THEN** CLI argument parsing fails immediately with a non-zero exit code indicating `candle` is not a valid engine value

#### Scenario: Full Gorgon 0.1.0 architectural coverage
- **WHEN** a Gorgon checkpoint configures paired `[Mixer + MoE]` or sequential blocks across Mamba-2, optional GDN-2, Gated GQA with RoPE and KV cache, SwiGLU/Latent MoE with shared experts, SplitMix64 INT8 Engram conditional memory, optional Block Attention Residuals, and tied or untied output embeddings
- **THEN** `BurnGorgonEngine` executes full prefill, stateful suffix prefill, incremental step, speculative `verify_block` + `commit_verify_block` (`ReplaySSM`), `draft_mtp`, `snapshot`/`restore`, and grouped RLVR `rollout_group`

### Requirement: Cross-Engine and Cross-Language Numerical Parity
`BurnGorgonEngine` `fp32` logits for `prefill`, `prefill_with_state`, `step`, and `verify_block` SHALL match the Python reference implementation (`src/model/`) and `gorgon-train` exported checkpoints within `1e-4` relative tolerance.

#### Scenario: Deterministic parity fixture verification
- **WHEN** `gorgon-serve --parity-fixture <fixture-dir>` (or `gorgon-serve --engine burn --parity-fixture <fixture-dir>`) is executed against a Python-exported Gorgon fixture covering Mamba-2, Gated GQA, SwiGLU MoE + shared expert, and SplitMix64 Engram (both unquantized `fp32` and W4A16 `group_size=64` + INT8 Engram)
- **THEN** `BurnGorgonEngine` runs in `WeightPrecision::F32` and the maximum relative error for prefill, incremental step, stateful suffix prefill, and `ReplaySSM` rollback logits is at most `1e-4`

#### Scenario: `gorgon-train` to `gorgon-serve` Burn round-trip parity
- **WHEN** `gorgon-train` exports a portable `.safetensors` + `.config.json` checkpoint in its hybrid, post-training, or smoke tests and loads it into `BurnGorgonEngine`
- **THEN** `BurnGorgonEngine` prefill and step logits match `gorgon-train` forward logits within `1e-4` relative tolerance in `fp32`

### Requirement: Shared Zero-Unsafe Cross-Platform Kernel Crate
The shared `gorgon-kernels` crate and `BurnGorgonEngine` SHALL enforce `unsafe_code = "forbid"` inherited from the workspace lints, SHALL have zero dependency on `candle-core` or `candle-nn` across `harness/Cargo.toml`, workspace member manifests, and the resolved dependency graph (`cargo tree`), and SHALL compile and pass all tests on Linux, macOS, and Windows CPU CI runners with default features while mapping `--features metal` -> `burn-metal` and `--features cuda` -> `burn-cuda`.

#### Scenario: Cross-platform CPU build and workspace lints
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` are run on Linux, macOS, or Windows without Metal or CUDA toolkits
- **THEN** all checks succeed with zero warnings, zero `unsafe` blocks, and zero `candle-core`/`candle-nn` crates in the workspace dependency graph

### Requirement: GPU-Resident Soft-MTP Sequential Drafting
When a loaded checkpoint includes Soft-MTP draft heads (`mtp_blocks`), `BurnGorgonEngine` on Metal or CUDA SHALL execute `draft_mtp` entirely on GPU using GPU-resident `mtp_blocks`, the shared GPU `lm_head`, and on-device `argmax_f32` (`4 B/draft` host readback), keeping `last_trunk_hidden` resident on GPU without retaining a CPU copy of `lm_head`.

#### Scenario: GPU Soft-MTP draft matches CPU reference
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `mtp_depth = 2`, runs prefill or step, and invokes `draft_mtp(state, last_token, 2)`
- **THEN** the drafted token IDs match CPU `BurnGorgonEngine::draft_mtp` (`CpuGorgonModel::draft_mtp`) token-for-token using zero-initialized per-draft Mamba scratch state

#### Scenario: GPU Soft-MTP drafting avoids host logit readback
- **WHEN** `BurnGorgonEngine` drafts `K` tokens with `GpuMtpBlock` on Metal or CUDA
- **THEN** each draft depth computes its winning token via GPU `argmax_f32` reading back a single `i32` (`4 B`) rather than copying full `(vocab_size,)` `f32` logits to the host

### Requirement: Tiled M<=16 GPU Prefill Projection and MoE Batching
During non-replay prompt and suffix prefill (`capture_replay == false`), `BurnGorgonEngine` on Metal or CUDA SHALL batch up to `M = 16` tokens per chunk across W4A16/W8A16/dense linear projections and deduplicated active-expert MoE blocks (reading each weight matrix and active expert at most once per chunk) while keeping sequential per-token recurrence for `conv1d`, Mamba-2 SSM state updates, and GQA KV-cache decode.

#### Scenario: 20-token prefill across M=16 and M=4 chunks matches CPU fp32 reference
- **WHEN** `BurnGorgonEngine` on Metal or CUDA prefills a 20-token sequence (dispatched as an `M = 16` chunk followed by an `M = 4` chunk) across dense, W4A16, and Block AttnRes configurations
- **THEN** all 20 output logit rows match CPU `BurnGorgonEngine::prefill` within `1e-4` relative tolerance in `fp32`

### Requirement: Opt-In FP16 GPU Recurrent and KV Cache State
`BurnGorgonEngine` on Metal or CUDA SHALL accept `WeightPrecision` (`--dtype f16|f32|bf16`) and store GPU-resident Mamba-2 `ssm_state` and GQA KV caches in `half::f16` when `dtype == F16` (while executing recurrence and online-softmax math in `f32` and keeping portable `StateSnapshot` values in `f32`) and in `f32` when `dtype == F32`.

#### Scenario: FP16 GPU state preserves greedy token equivalence and ReplaySSM rollback
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `WeightPrecision::F16`, runs prefill, incremental greedy decode, `verify_block` + partial `commit_verify_block`, and `snapshot`/`restore`
- **THEN** all outputs remain finite, ReplaySSM rollback and snapshot restore preserve state integrity, and greedy decoded tokens match `WeightPrecision::F32` on well-conditioned prompts

#### Scenario: FP32 mode retains strict 1e-4 parity
- **WHEN** `BurnGorgonEngine` runs with `WeightPrecision::F32` (including `--parity-fixture` and `tests/test_gorgon_serve_parity.py`)
- **THEN** `ssm_state` and KV caches remain in `f32` and match the Python `fp32` reference within `1e-4` relative tolerance
