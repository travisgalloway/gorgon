# Design

## Context

See `proposal.md` for motivation and scope (`#552`). `harness/` is a cross-platform Rust workspace (`gorgon-tools`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`, `gorgon-tok`) enforcing `[workspace.lints.rust] unsafe_code = "forbid"` and tested in CI across `ubuntu-latest`, `macos-latest`, and `windows-latest` with zero GPU SDKs installed. Gorgon v2 (`config/code-large-v2.yaml`) is a 28-layer paired `[Mixer + MoE]` hybrid (`24× Mamba-2` + `4× Gated GQA`, `32 top-4 + 1 shared` SwiGLU MoE, `Engram` at `[2, 14]`, `vocab_size = 49152` tied) with portable `.safetensors` + `.config.json` checkpoints (`src/train/checkpoint.py`) and a frozen HuggingFace `tokenizer.json` (`gorgon-tok`).

## Architecture Overview

```mermaid
flowchart TB
    subgraph CLIENTS["External Agents & Clients"]
        GENAI["Google GenAI / Antigravity CLI<br/>/v1beta/models/{m}:streamGenerateContent"]
        ANTH["Claude Code / Anthropic SDK<br/>/v1/messages"]
        OAI["OpenAI Clients / gorgon-client<br/>/v1/chat/completions"]
    end

    subgraph SERVE["harness/crates/gorgon-serve"]
        HTTP["axum Router & Protocol Adapters<br/>src/http/{mod,genai,anthropic,openai}.rs"]
        PROTO["ChatML Formatter + Tag FSM + JSON Mask<br/>src/chat_template.rs · src/stream_fsm.rs · src/json_mask.rs"]
        SCHED["Tier-1 Quantum Scheduler<br/>src/scheduler.rs"]
        CACHE["Turn-Boundary LRU Prefix Cache<br/>src/prefix_cache.rs"]
        SPEC["Cascaded Speculative Decoder<br/>SuffixDecoding -> Soft-MTP + MoE-Spec<br/>src/speculative.rs"]
        ENGINE["Engine Trait + Candle Gorgon v2<br/>src/engine/{mod,config,weights,model,mamba2,gdn2,attention,moe,engram,quant}.rs"]
        TOK["HF Tokenizer Adapter (gorgon-tok / tokenizers)"]

        HTTP --> PROTO
        PROTO --> TOK
        PROTO --> SCHED
        SCHED --> CACHE
        SCHED --> SPEC
        CACHE --> ENGINE
        SPEC --> ENGINE
    end

    GENAI --> HTTP
    ANTH --> HTTP
    OAI --> HTTP
```

## Goals / Non-Goals

**Goals:**
- Deliver a single-binary, zero-Python Rust crate `harness/crates/gorgon-serve` (`gorgon-serve` binary + library) with clean separation between `Engine`, prefix/speculative scheduling, and multi-protocol HTTP/SSE adapters.
- Guarantee `unsafe_code = "forbid"` across the entire `harness/` workspace and green CPU-only CI builds on Linux, macOS, and Windows.
- Achieve `<= 1e-4` relative `fp32` logit parity against Python `src/model/` across dense, MoE, Gated GQA, Engram, prefix-cache suffix prefill, and ReplaySSM rollback paths.

**Non-Goals:**
- Custom Metal/CUDA C++/ObjC kernel build scripts required during default CPU CI builds (Metal/CUDA remain optional Cargo features: `--features metal`, `--features cuda`).
- `unsafe` memory mapping (`memmap2::Mmap::map`) inside `harness/` — INT8 Engram tables use safe Rust I/O (`std::fs::File` + `Seek`/`Read` or safe `safetensors::SafeTensors::deserialize` over owned byte buffers).
- Built-in web UI, tool execution, live LSP (`src/lsp/`), NVMe MoE expert streaming, or Tier 2/3 continuous batching.

## Crate & File Layout

| Path | Responsibility |
| :--- | :--- |
| `harness/Cargo.toml` | Add `"crates/gorgon-serve"` member and workspace dependencies (`candle-core`, `candle-nn`, `safetensors`, `axum`, `tower`, `tower-http`, `tokio-stream`, `tracing`, `tracing-subscriber`, `uuid`, `half`). |
| `harness/crates/gorgon-serve/Cargo.toml` | Crate manifest inheriting `[lints] workspace = true` (`unsafe_code = "forbid"`), Cargo features `default = []`, `metal = ["candle-core/metal", "candle-nn/metal"]`, `cuda = ["candle-core/cuda", "candle-nn/cuda"]`. |
| `harness/crates/gorgon-serve/src/lib.rs` | Public library exports (`Engine`, `CandleGorgonEngine`, `PrefixStateCache`, `SpeculativeDecoder`, `QuantumScheduler`, `build_router`). |
| `harness/crates/gorgon-serve/src/main.rs` | `clap` CLI (`--weights`, `--config`, `--tokenizer`, `--host`, `--port`, `--device cpu\|metal\|cuda`, `--cache-entries`, `--quantum-tokens`, `--spec-max-k`, `--moe-spec-budget`). |
| `harness/crates/gorgon-serve/src/engine/mod.rs` | Minimal `Engine` trait (`prefill`, `prefill_with_state`, `verify_block`, `snapshot`, `restore`, `config`, `vocab_size`) and `EngineState` / `StateSnapshot` / `ReplayBuffer` types. |
| `harness/crates/gorgon-serve/src/engine/config.rs` | `ModelConfig` + `QuantConfig` deserializing `<weights>.config.json` (matching `src/model/blocks.py::MambaConfig` + `quant` / `engram_int8` sidecar blocks). |
| `harness/crates/gorgon-serve/src/engine/quant.rs` | Safe W4A16 group-affine linear (`LinearLayer::Dense` / `LinearLayer::W4Affine` matching `src/eval/quantize.py::mlx_affine_quantize` packed `u32` + `scales` + `biases`) and per-row symmetric INT8 Engram table store (`Int8EngramTable`). |
| `harness/crates/gorgon-serve/src/engine/mamba2.rs` | Mamba-2 SSD chunked scan (`prefill` / `prefill_with_state`), 1-step recurrence, and ReplaySSM input-buffer rollback (`verify_block`). |
| `harness/crates/gorgon-serve/src/engine/gdn2.rs` | Optional Phase-Rotated Trapezoidal GDN-2 mixer (`recurrent_mixer = "gdn2"`). |
| `harness/crates/gorgon-serve/src/engine/attention.rs` | Gated GQA attention with RoPE (`rope_base`), optional `attn_qk_norm`, `attn_output_gate` (`sigmoid`), and explicit KV cache + rollback truncation. |
| `harness/crates/gorgon-serve/src/engine/moe.rs` | SwiGLU MoE (`top_k`, `n_shared_experts`, optional `moe_latent_dim` + post-aggregation RMSNorm, and `MoE-Spec` expert-union cap `B` during `verify_block`). |
| `harness/crates/gorgon-serve/src/engine/engram.rs` | Native Rust `u64` SplitMix64 (`0x474F52474F4E5F45`) hashing, boundary-safe lagged N-grams, safe INT8/fp32 table lookup, RMSNorm gate, and depthwise causal `Conv1d` with step/rollback state. |
| `harness/crates/gorgon-serve/src/engine/model.rs` | Full `CandleGorgonEngine` assembling embedding, paired/sequential layers, optional `Block AttnRes` bank (`use_block_attn_res`), final `RMSNorm`, tied `lm_head`, and optional `Soft-MTP` draft heads. |
| `harness/crates/gorgon-serve/src/prefix_cache.rs` | Turn-boundary LRU prefix/radix cache keyed on token-ID blocks (`StateSnapshot` lookup, longest-prefix match, LRU eviction). |
| `harness/crates/gorgon-serve/src/speculative.rs` | `SuffixDecoding` suffix-tree drafter, `Soft-MTP` fallback drafter, `MoE-Spec` budget controller (`B = 8..10`), and dynamic `K` backoff (`3 -> 2 -> 1`). |
| `harness/crates/gorgon-serve/src/scheduler.rs` | Tier 1 single-worker token-quantum interleaving scheduler (`4–8` tokens or 1 `verify_block` round per session quantum) feeding per-request `tokio::sync::mpsc` channels. |
| `harness/crates/gorgon-serve/src/chat_template.rs` | Shared internal types (`ChatTurn`, `ToolSpec`, `SamplingParams`) and ChatML + `<think>` + `<tool_call>` + `<tool_response>` renderer matching `src/data/chat_template.py`. |
| `harness/crates/gorgon-serve/src/stream_fsm.rs` | Incremental streaming tag FSM separating `ThoughtDelta`, `TextDelta`, and parsed `ToolCall` events across arbitrary UTF-8/token boundaries (reusing `<tool_call>` validation semantics from `gorgon-client`). |
| `harness/crates/gorgon-serve/src/json_mask.rs` | Incremental JSON syntax / schema-aware logit masker for `responseMimeType = "application/json"` and `responseSchema`. |
| `harness/crates/gorgon-serve/src/http/{mod,genai,anthropic,openai}.rs` | `axum` router + Phase 1 Google GenAI (`v1beta`), Phase 2 Anthropic (`/v1/messages`), Phase 3 OpenAI (`/v1/chat/completions`, `/v1/models`), and `/healthz`. |
| `harness/crates/gorgon-serve/tests/` | Unit & integration tests: numerical parity (`parity_fixture.rs`), prefix cache & ReplaySSM exactness, speculative decoding, Tier 1 concurrent SSE interleaving, and Phase 1/2/3 protocol conformance. |
| `tests/test_gorgon_serve_parity.py` | Cross-language test exporting a deterministic tiny Gorgon v2 fixture (Mamba-2 + Gated GQA + MoE + Engram) from Python `src/model/` and invoking `gorgon-serve`'s parity check to assert `<= 1e-4` rel fp32 error. |

## Decisions

### Decision 1: Crates.io `candle-core` + `candle-nn` with Feature-Gated GPU Backends (No Git/Non-Crates Dependencies)
- **Choice:** Depend on published `candle-core` and `candle-nn` (`0.8` or latest compatible crates.io release) with `default = []` (CPU-safe everywhere), `metal = ["candle-core/metal", "candle-nn/metal"]`, and `cuda = ["candle-core/cuda", "candle-nn/cuda"]`. Implement W4A16 group-affine linear dequantization/GEMV directly in safe Candle tensor ops matching `src/eval/quantize.py::mlx_affine_quantize` (avoiding `mistralrs-quant` git dependencies that break crates.io/offline/Windows CI).
- **Rationale:** Guarantees deterministic builds on `ubuntu-latest`, `macos-latest`, and `windows-latest` CI runners while keeping the `LinearLayer` abstraction ready to swap in specialized Metal/CUDA quantized kernels behind the same trait when GPU toolkits are enabled.
- **Alternative considered:** Pulling `mistralrs-quant` directly from git. Rejected for default workspace builds because git dependencies with custom CUDA/Metal build scripts frequently fail cross-platform CPU CI and violate hermetic Cargo resolution.

### Decision 2: Safe INT8 Engram Storage Without `unsafe` `mmap`
- **Choice:** Load INT8 Engram tables (`i8` weights + `f16`/`f32` per-row scales) using safe Rust I/O: either in-memory `Vec<i8>` + `Vec<f32>` extracted via safe `safetensors::SafeTensors::deserialize` (keeping memory at `~1.07 GB` for scaled tables, 4× smaller than fp32) or safe random-access row reads via `std::fs::File` (`Seek` + `read_exact`) for host-disk streaming.
- **Rationale:** `memmap2::Mmap::map` is `unsafe` in Rust and would violate `harness/Cargo.toml`'s workspace-wide `unsafe_code = "forbid"`. Safe `Vec<i8>` / `File::read_exact` achieves identical `1.0 KB/token` row-dequantization semantics with zero `unsafe` blocks.
- **Alternative considered:** Relaxing `unsafe_code = "forbid"` in `gorgon-serve`. Rejected per hard workspace safety invariant.

### Decision 3: Minimal `Engine` Trait + ReplaySSM Ring Buffer
- **Choice:** Define `Engine` with 5 core methods:
  - `prefill(&mut self, tokens: &[u32]) -> Result<Tensor>`
  - `prefill_with_state(&mut self, tokens: &[u32], state: &mut EngineState) -> Result<Tensor>`
  - `verify_block(&mut self, draft_tokens: &[u32], state: &mut EngineState, moe_budget: Option<usize>) -> Result<VerifyBlockOutput>`
  - `snapshot(&self, state: &EngineState) -> StateSnapshot`
  - `restore(&self, snapshot: &StateSnapshot) -> EngineState`
- **Rationale:** During `verify_block`, Mamba-2 caches only the `M = K + 1` projected inputs in a lightweight `ReplayBuffer` and runs verification from a single pre-round state, then replays strictly the `m + 1` accepted inputs to advance `(ssm_state, conv_state)` and Engram `(token_history, conv_state)`, while GQA KV caches simply truncate back to `pos + m + 1`. This avoids cloning `K` full SSM states and guarantees exact rollback parity.

### Decision 4: Tier 1 Token-Quantum Interleaving on a Dedicated Inference Worker
- **Choice:** Run one dedicated blocking inference worker thread/task owning the `Engine` and `PrefixStateCache`. Incoming `axum` HTTP handlers register a `SessionJob` with a bounded `tokio::sync::mpsc::Sender<TokenEvent>` and return an SSE stream immediately. The worker round-robins across ready sessions, executing 1 quantum (`quantum_tokens` default `6`, or 1 `verify_block` round) per turn and storing each session's `EngineState` in memory between quanta.
- **Rationale:** Eliminates head-of-line blocking for 2–4 concurrent local coding agents without widening active MoE expert unions or requiring GPU context switching.

### Decision 5: Shared Protocol Pipeline with Phased `axum` Adapters
- **Choice:** Normalize Google GenAI (`v1beta`), Anthropic (`/v1/messages`), and OpenAI (`/v1/chat/completions`) requests into `CanonicalRequest { turns, tools, sampling, json_constraint, stream }` before invoking `chat_template::render_chatml`. Streamed tokens pass through `StreamTagFsm` (`ThoughtDelta`, `TextDelta`, `ToolCall`) and are formatted by each protocol's thin SSE/JSON serializer.
- **Rationale:** Prevents protocol drift in `<think>` / `<tool_call>` parsing, ensures identical prefix-cache keys across protocols for equivalent conversations, and keeps model-name aliasing (`gemini-*` → loaded checkpoint) and `thoughtSignature` echo cleanly isolated in `http/genai.rs`.

## Risks / Trade-offs

- **[Risk] `candle-core` version compatibility with MSRV / Windows MSVC / macOS ARM64** → Pin a stable crates.io `candle-core` + `candle-nn` release with default CPU features only (`default-features = false` where appropriate to avoid optional Accelerate/MKL/CUDA build-script issues on CI runners).
- **[Risk] Subtle fp32 numerical drift in Mamba-2 SSD chunked scan or Gated GQA RoPE vs Python** → Mirror `src/model/cuda_backend.py` math explicitly in fp32 (including `softplus`, `dt_bias`, `A_log`, `D` skip, QK-Norm before RoPE, and sigmoid output gate before `o_proj`) and lock in with a cross-language Python→Rust parity test (`<= 1e-4` rel).
- **[Risk] JSON logit masking overhead on 49,152-token vocabulary** → Pre-classify vocabulary token strings once at server startup (into structural JSON character classes / whitespace / string-safe tokens) so per-step masking is a fast $O(V)$ bitmask pass in microseconds rather than running regexes per token.
- **[Risk] Large Engram tables in unit tests** → Use tiny synthetic configs (`d_model = 32`, `n_layers = 4`, `engram_table_size = 127`, `vocab_size = 256`) in Rust unit tests and Python parity fixtures so `cargo test --workspace` runs in seconds on CPU CI.
