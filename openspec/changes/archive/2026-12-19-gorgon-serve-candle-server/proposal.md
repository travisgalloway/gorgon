# Proposal

## Why

External coding agents (Antigravity CLI / Gemini CLI, Claude Code, and OpenAI-compatible clients / `gorgon-client`) require a fast, zero-Python, single-binary local inference server that runs across macOS (Metal), Linux (CUDA/CPU), and Windows (CUDA/CPU) while preserving Gorgon v2's compact $O(1)$ Mamba-2 recurrent state, 4-layer Gated GQA KV cache, Engram conditional memory, and W4A16 quantized MoE throughput. Implementing **`harness/crates/gorgon-serve`** on `candle-core` closes GitHub issue **#552** and delivers end-to-end local serving directly from portable `safetensors` + `.config.json` + frozen HF `tokenizer.json` artifacts.

## What Changes

Add a new workspace member crate **`harness/crates/gorgon-serve`** (library + `gorgon-serve` CLI binary) to the cross-platform Rust harness (`harness/Cargo.toml`), keeping the workspace version in lockstep (`0.1.0`) and preserving `[workspace.lints.rust] unsafe_code = "forbid"` across the entire workspace:

- **Pure-Rust Candle Gorgon v2 Engine (`Engine` trait):**
  - Minimal `Engine` trait (`prefill`, `prefill_with_state`, `verify_block`, `snapshot`, `restore`) isolating tensor execution from HTTP/cache layers.
  - Full Gorgon v2 architecture in `candle-core` + `candle-nn`: `Mamba-2` (SSD chunked scan + step), `GDN-2` (optional `recurrent_mixer: "gdn2"`), `Gated GQA` (RoPE + QK-Norm + sigmoid output gate + KV cache), `SwiGLU MoE` (`top_k` + shared expert + optional `Stable LatentMoE`), `Engram` (native Rust `u64` SplitMix64 `0x474F52474F4E5F45` + safe INT8 table lookup without `unsafe` `mmap` + RMSNorm gate + depthwise causal `Conv1d`), optional `Block AttnRes`, tied `lm_head`, and W4A16 group-affine quantized linear support.
  - Portable checkpoint loader consuming `.safetensors`, `.config.json` sidecar (including `quant` / `engram_int8` blocks), and frozen HuggingFace `tokenizer.json` via `gorgon-tok` / `tokenizers`.
  - Cross-language Python-export → Rust-parity verification test asserting fp32 forward/step logits match Python `src/model/` within `~1e-4` relative tolerance across dense, MoE, Gated GQA, and Engram layers.
  - Feature-gated GPU backends (`--features metal`, `--features cuda`) with default CPU-safe builds so Linux, macOS, and Windows CI runners compile and pass without GPU toolkits.
- **Turn-Boundary Prefix State Cache, ReplaySSM, Speculative Decoding & Tier 1 Concurrency:**
  - LRU prefix/radix state cache storing turn-boundary `StateSnapshot`s (`Mamba-2`/`GDN-2` recurrent + conv states, 4-layer GQA KV + RoPE offset, Engram token history + conv state) paired with parallel chunk `prefill_with_state` over uncached suffix tokens.
  - **ReplaySSM** input-buffer rollback for batched `verify_block` (`M = K+1`), cascaded **`SuffixDecoding`** → **`Soft-MTP`** (`#463`) drafter, and **`MoE-Spec`** expert-union budgeting (`B = 8..10`) with dynamic `K` backoff.
  - **Tier 1 multi-session concurrency:** token-quantum interleaving on the execution worker (yielding every `4–8` tokens or 1 `verify_block` round across active HTTP/SSE sessions) to prevent head-of-line blocking with zero state cross-contamination.
- **Phased Multi-Protocol HTTP/SSE Shim (`axum`):**
  - Shared internal request model (`ChatTurn[]`, `ToolSpec[]`, `SamplingParams`), ChatML + `<think>` + `<tool_call>` formatter matching `src/data/chat_template.py`, and incremental streaming tag FSM.
  - **Phase 1 (Primary):** Google GenAI native protocol (`POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent`, `:countTokens`, `GET /v1beta/models`) with model-name aliasing, opaque `thoughtSignature` echo, and `responseMimeType`/`responseSchema` JSON-constrained logit masking.
  - **Phase 2:** Anthropic Messages API (`POST /v1/messages`) with full SSE lifecycle events (`thinking`, `text`, `tool_use`).
  - **Phase 3:** OpenAI Chat Completions API (`POST /v1/chat/completions`, `GET /v1/models`) plus health endpoint (`GET /healthz`).

### Explicit Non-Goals
- No built-in chat UI or web frontend.
- No built-in tool executor or agent runtime loop inside `gorgon-serve` (tool execution remains in external agents or `gorgon-agent`).
- No live LSP integration (`src/lsp/` remains strictly in Python/Linux RLVR reward verification).
- No NVMe/SSD MoE expert streaming or LRU expert caching (only deterministic INT8 Engram tables may be loaded/prefetched safely from host RAM / safe file I/O).
- No `unsafe` code anywhere in `harness/` (`unsafe_code = "forbid"` remains workspace-wide).
- Tier 2 fixed-slot batched multi-session decode (`P = 2..4` with `K -> 1` backoff) and Tier 3 paged continuous batching (`#536` vLLM/SGLang) are out of scope for this change.

## Capabilities

### New Capabilities
- `serving/candle-v2-engine`: Pure-Rust Candle Gorgon v2 inference engine (`Engine` trait, Mamba-2/GDN-2, Gated GQA, SwiGLU/Latent MoE, Engram with SplitMix64 + safe INT8 tables, Block AttnRes, W4A16 quantized linears, portable safetensors/config/HF-tokenizer loading, and fp32 Python numerical parity).
- `serving/prefix-cache-and-speculative-decode`: Turn-boundary LRU prefix state cache (`StateSnapshot` + `prefill_with_state`), ReplaySSM batched `verify_block` rollback, cascaded `SuffixDecoding` → `Soft-MTP` + `MoE-Spec` budgeting with dynamic `K` backoff, and Tier 1 token-quantum multi-session interleaving.
- `serving/multi-protocol-http-sse-shim`: Shared ChatML + `<think>` + `<tool_call>` formatter, incremental streaming tag FSM, JSON-constrained logit masking, and `axum` HTTP/SSE adapters for Google GenAI (`v1beta`), Anthropic Messages (`/v1/messages`), and OpenAI Chat Completions (`/v1/chat/completions`, `/v1/models`, `/healthz`).

### Modified Capabilities
<!-- None: existing serving/stateful-model-server-seam (Python reference server) requirements do not change. -->

## Impact

- **Affected GitHub Issues:** `#552` (primary deliverable); integrates with frozen HF tokenizer contract (`#543`, `#545`), Soft-MTP (`#463`), W4A16 / INT8 Engram export (`#462`, `#550`), Block AttnRes (`#547`), and Stable LatentMoE (`#548`).
- **Affected Code & Config:**
  - `harness/Cargo.toml` (add `"crates/gorgon-serve"` to workspace members and shared crates.io dependencies: `candle-core`, `candle-nn`, `safetensors`, `axum`, `tower`, `tower-http`, `tracing`, `tracing-subscriber`, `tokio-stream`, `uuid`, `half`).
  - `harness/crates/gorgon-serve/` (new crate: `Cargo.toml`, `src/`, `tests/`).
  - `tests/test_gorgon_serve_parity.py` (cross-language Python-export → Rust-parity verification test gated on cargo/fixture availability or run via `cargo test` + Python exporter helper).
  - Living docs updated in the same implementation commit: `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/usage.md`, `CHANGELOG.md`.
- **Cross-Platform CI Impact:** `cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace` in `.github/workflows/ci.yml` (`rust-harness` matrix: `ubuntu-latest`, `macos-latest`, `windows-latest`) must remain green with default CPU-safe features and zero `unsafe` blocks.
