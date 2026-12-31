# 03. Local Model Server (`gorgon-serve`, Burn and Candle)

> **Deployment Boundary (Locked).** `gorgon-serve` (`harness/crates/gorgon-serve`) is intended **strictly to run locally on a user machine or an ephemeral training pod** (loopback, local Unix domain socket, or colocated RLVR pod). It is **never** intended for remote, multi-tenant, or public internet serving.

```mermaid
flowchart LR
  Clients["Local Clients<br/>gorgon CLI · Antigravity · Claude Code · OpenAI SDK"] --> HTTP["axum HTTP / SSE Router<br/>OpenAI · Anthropic · Google GenAI · RLVR Admin"]
  HTTP --> Sched["Token-Quantum Scheduler + PrefixStateCache"]
  Sched --> Burn["--engine burn (Primary GPU)<br/>Burn 0.21 + CubeCL 0.10 + gorgon-kernels"]
  Sched --> Candle["--engine candle (CPU / Fallback)<br/>candle-core + W4A16"]
  Burn --> Spec["Cascaded Speculative Decode<br/>SuffixDecoding → GPU Soft-MTP + ReplaySSM"]
```

---

## 1. Dual-Engine Architecture (`#552`, `#658`)

- **Primary GPU engine (`--engine burn`, `#658`).** Powered by **Burn `0.21` + CubeCL `0.10`** and shared zero-`unsafe` `harness/crates/gorgon-kernels`, the Burn engine implements the following components.
  - On-device `W4A16`/`W8A16` `g64` GEMV with packed `f16` `(scale, bias)`
  - GPU-indexed batched top-k MoE dispatch/combine
  - Fused Mamba-2 `M=1` recurrent step and **`M=16` prefill tiling**
  - GPU-resident Block AttnRes, Gated GQA KV cache, and INT8 Engram with 1 host sync per token
  - **GPU Soft-MTP** speculative decoding and **opt-in `f16` SSM/KV state**
  - Verified `<= 1e-4` rel `fp32` parity against Python and Candle, with **`78.13 tok/s`** measured live on Apple M1 Pro Metal (`0.1.0` 3.14 GiB W4A16 bundle; CUDA verification tracked in `#657`)
- **Fallback / CPU-safe engine (`--engine candle`, `#552`).** Pure-Rust `candle-core` backend that compiles and passes tests on macOS, Linux, and Windows without GPU toolchains.
- **Retired engines.** `swift/engine/` (`mlx-swift`) is deprecated and removed. `src/serve/server.py` (Python) remains strictly as a parity and benchmark reference.

## 2. Local Protocol Surfaces

`gorgon-serve` exposes three wire-compatible local APIs plus a colocated RLVR rollout interface.

| Protocol | Routes | Key Features |
|---|---|---|
| **OpenAI Chat Completions** | `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz` | Streaming SSE, `delta.tool_calls`, `reasoning_effort`, `usage` |
| **Anthropic Messages** | `POST /v1/messages` | `thinking_budget`, SSE event framing, tool use |
| **Google GenAI (`v1beta`)** | `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent` | `responseMimeType`/`responseSchema` JSON logit masking, `thoughtSignature` echo |
| **Colocated RLVR Admin** | `POST /v1/rlvr/rollout_group`, `POST /v1/admin/{reload_weights,sleep,wake}` | Grouped `B = G` decode from single `B = 1` prefill, `u16` R3 routing capture, atomic `.safetensors` reload + `PrefixStateCache` eviction, `503` sleep/wake lifecycle |

*(API boundary hardening, including a path allowlist for `reload_weights`, sampling bounds validation, `503` on `SchedulerClosed`, uniform JSON error envelopes, and removing legacy `'gorgon-v2'` defaults, is tracked in `#659`, `#660`, and `#661`.)*

## 3. Caching, Speculative Decoding and Safety Controls

- **Turn-boundary `PrefixStateCache`.** LRU-evicted opaque SSM, KV, and Engram state snapshots enable $O(1)$ multi-turn rewind and zero-recompute prefix reuse across agent turns and S* TTS candidates.
- **Cascaded speculation.** `SuffixDecoding` (draft-free edit/n-gram lookup) cascades into `Soft-MTP` (`--mtp-max-ctx`, default `32768`) with lossless `ReplaySSM` rollback verification.
- **Reasoning and loop guards.** Cross-protocol `reasoning_effort` and `thinking_budget` support `none=0` `<think>` masking and deterministic `</think>\n` wrap-up on budget exhaustion. Streaming `ThinkLoopGuard` handles loop circuit breaking.
- **Non-Goals.** No remote or public exposure, no multi-tenant auth layer, and **zero live LSP** in the serving loop.
