# 03. Local Model Server (`gorgon-serve`, Burn + CubeCL)

> **Deployment Boundary (Locked).** `gorgon-serve` (`harness/crates/gorgon-serve`) is intended **strictly to run locally on a user machine or an ephemeral training pod** (loopback, local Unix domain socket, or colocated RLVR pod). It is **never** intended for remote, multi-tenant, or public internet serving.

```mermaid
flowchart LR
  Clients["Local Clients<br/>gorgon CLI · Antigravity · Claude Code · OpenAI SDK"] --> HTTP["axum HTTP / SSE Router<br/>OpenAI · Anthropic · Google GenAI · RLVR Admin"]
  HTTP --> Sched["Token-Quantum Scheduler + PrefixStateCache"]
  Sched --> Burn["BurnGorgonEngine (Sole Engine)<br/>Burn 0.21 + CubeCL 0.10 + gorgon-kernels<br/>CPU · Metal (wgpu) · CUDA"]
  Burn --> Spec["Cascaded Speculative Decode<br/>SuffixDecoding → GPU Soft-MTP + ReplaySSM"]
```

---

## 1. Burn + CubeCL Serving Architecture (`#552`, `#658`, `#669`)

- **Sole serving engine (`BurnGorgonEngine`, default; `--engine burn` accepted for compatibility).** Powered by **Burn `0.21` + CubeCL `0.10`** and shared zero-`unsafe` `harness/crates/gorgon-kernels`, `gorgon-serve` runs across CPU (`burn/ndarray`, default), Apple Silicon Metal (`--features metal` / `burn-metal`), and NVIDIA CUDA (`--features cuda` / `burn-cuda`), implementing:
  - On-device `W4A16`/`W8A16` `g64` GEMV with packed `f16` `(scale, bias)`
  - GPU-indexed batched top-k MoE dispatch/combine
  - Fused Mamba-2 `M=1` recurrent step and **`M=16` prefill tiling**
  - GPU-resident Block AttnRes, Gated GQA KV cache, and INT8 Engram with 1 host sync per token
  - **GPU Soft-MTP** speculative decoding and **opt-in `f16` SSM/KV state**
  - Verified `<= 1e-4` rel `fp32` parity against Python and `gorgon-train`, with **`78.13 tok/s`** measured live on Apple M1 Pro Metal (`0.1.0` 3.14 GiB W4A16 bundle; CUDA verification tracked in `#657`)
- **Retired engines.** `CandleGorgonEngine` (`candle-core` / `candle-nn`, `#669`) and `swift/engine/` (`mlx-swift`) are retired and removed from the workspace. `src/serve/server.py` (Python) remains strictly as a parity and benchmark reference.

## 2. Local Protocol Surfaces

`gorgon-serve` exposes three wire-compatible local APIs plus a colocated RLVR rollout interface.

| Protocol | Routes | Key Features |
|---|---|---|
| **OpenAI Chat Completions** | `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz` | Streaming SSE, `delta.tool_calls`, `reasoning_effort`, `usage` |
| **Anthropic Messages** | `POST /v1/messages` | `thinking_budget`, SSE event framing, tool use |
| **Google GenAI (`v1beta`)** | `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent` | `responseMimeType`/`responseSchema` JSON logit masking, `thoughtSignature` echo |
| **Colocated RLVR Admin** | `POST /v1/rlvr/rollout_group`, `POST /v1/admin/{reload_weights,sleep,wake}` | Grouped `B = G` decode from single `B = 1` prefill, `u16` R3 routing capture, atomic `.safetensors` reload + `PrefixStateCache` eviction, `503` sleep/wake lifecycle |

- **API boundary hardening (`#659`, `#660`, `#661`).** `--rlvr-weights-root` confines `/v1/admin/{reload_weights,wake}` `weights_path`/`config_path` via canonical path resolution (`400 invalid_path` on traversal, symlink escape, or missing root); `/v1/admin/reload_weights` enforces monotonic/idempotent `policy_version` (`200 idempotent` or `409 stale_policy_version`); all RLVR routes deserialize raw bytes and return structured JSON error envelopes; standalone RLVR `GET /healthz` matches the canonical `status`/`model` schema (`gorgon-0.1.0` default); `SchedulerHandle::submit` and `rollout_group` validate sampling bounds (`temperature >= 0`, `top_p in (0, 1]`, `max_tokens in 1..=32768`); `:streamGenerateContent` rejects non-`sse` `?alt=` values with `400 INVALID_ARGUMENT`; and `SchedulerClosed` maps to `503 Service Unavailable` across OpenAI, Anthropic, and Google GenAI endpoints.

## 3. Caching, Speculative Decoding and Safety Controls

- **Turn-boundary `PrefixStateCache`.** LRU-evicted opaque SSM, KV, and Engram state snapshots enable $O(1)$ multi-turn rewind and zero-recompute prefix reuse across agent turns and S* TTS candidates.
- **Cascaded speculation & Prompt Lookup Decoding (`#593`, `#598`, `#607`).** `PromptLookupProposer` (public alias for `SuffixDecoder`) performs zero-weight n-gram suffix matching over prompt and turn history (`--prompt-lookup-min` default `2`, `--prompt-lookup-max` default `8`) with configurable draft span (`--spec-max-k` / `--num-speculative-tokens`, `0..=16`) and explicit proposer mode (`--spec-mode off|pld|pld-then-mtp|mtp-only`, default `pld-then-mtp`). Standalone `--spec-mode pld` never invokes `Soft-MTP` (`draft_mtp`) and allocates no draft model, while `pld-then-mtp` preserves `--mtp-max-ctx` (default `32768`) cutoffs. All verified drafts execute through lossless `ReplaySSM` rollback (`verify_block` / `verify_block_greedy` + `commit_verify_block`) across Mamba-2, GDN-2, Gated GQA, and Engram layers, and `scheduler.rs` emits per-session `ServeTelemetryEvent::SpeculativeSummary(SpeculativeStats)` plus `tracing::debug!` acceptance-rate and `tau` summaries on completion without altering HTTP/SSE wire payloads. Verified by ReplaySSM greedy parity and deterministic multi-turn file-edit (anchored edit + function rewrite) benchmarks in `harness/crates/gorgon-serve/tests/burn_engine_integration.rs`.
- **Reasoning and loop guards.** Cross-protocol `reasoning_effort` and `thinking_budget` support `none=0` `<think>` masking and deterministic `</think>\n` wrap-up on budget exhaustion. Streaming `ThinkLoopGuard` handles loop circuit breaking.
- **Non-Goals.** No remote or public exposure, no multi-tenant auth layer, and **zero live LSP** in the serving loop.
