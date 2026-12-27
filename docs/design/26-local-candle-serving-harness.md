# Local Candle Model Server (`gorgon-serve`)

[← Index](README.md)

**Status:** Shipped (`#552`, `harness/crates/gorgon-serve` — pure-Rust `candle-core`/`candle-nn` engine with safe W4A16 affine MoE, INT8 Engram, ReplaySSM speculative decoding, Tier 1 token-quantum scheduling, and Phases 1–3 HTTP/SSE shims; Metal/CUDA throughput benchmarking awaits Stage 3/4 trained `0.1.0` weights, with a realistic `>= 80–120 tok/s` M1 Pro Metal baseline and `>= 250 tok/s` stretch target via custom fused Metal kernels).

This specification defines **`harness/crates/gorgon-serve`**, the primary cross-platform local inference server built on **Candle** (`candle-core`) that exposes **Gorgon `0.1.0`** directly to the native `gorgon` Rust harness and external coding agents (**Antigravity CLI / Gemini CLI**, **Claude Code**, and **ChatGPT / OpenAI-compatible clients**) over standard HTTP/SSE protocols. Legacy `swift/engine/` (M13) is superseded and archived.

> **Quantization fallback (`#438`):** If uniform `W4A16` exceeds `2%` BPB degradation on `1.14B`-active `0.1.0`, `gorgon-serve` supports a mixed-precision fallback keeping the Mamba-2/GQA trunk at `W8A16` while quantizing routed MoE experts to `W4A16`.

---

## 1. Goals & Explicit Non-Goals

### Goals
1. **Zero-Python, single-binary local serving** across macOS (Metal), Linux (CUDA/CPU), and Windows (CUDA/CPU).
2. **First-class external agent interoperability** with phased protocol rollout:
   - **Phase 1 (Primary):** Google GenAI native protocol (Antigravity CLI / Gemini CLI, `google-genai`, `@google/genai`).
   - **Phase 2:** Anthropic Messages API (Claude Code).
   - **Phase 3:** OpenAI Chat Completions API (ChatGPT / OpenAI-compatible clients, Antigravity SDK `LocalOpenAIAgentConfig`).
3. **Near-instant multi-turn TTFT** for stateless agent loops via a turn-boundary **Prefix State Cache** leveraging Gorgon's compact $O(1)$ Mamba-2 recurrent state and 4-layer GQA KV cache.
4. **Maximum local decode throughput** via W4A16 quantized grouped MoE (`~0.64 GB/token` effective active weight read including group scales and FP16/FP32 sensitive layers, vs `~0.57 GB` raw 4-bit payload on Gorgon 0.1.0's `1.14B` active / `4.84B` backbone, `5.11B` total including `271.6M` baseline Engram) and fused Metal/CUDA Mamba-2 scan kernels.

### Explicit Non-Goals
- **No built-in chat UI or web frontend.**
- **No redundant full-featured agent runtime or tool executor** inside `gorgon-serve` (tool execution lives in the external agent: Antigravity CLI, Claude Code, or `gorgon-agent`).
- **No custom tokenizer format:** Consumes the standard frozen HuggingFace `tokenizer.json` + `tokenizer_config.json` via the Rust `tokenizers` crate (prerequisite: `#543` migrates `gorgon-tok` from its legacy `v1` JSON schema and `#545` freezes the production 49,152-vocab HF tokenizer).
- **No NVMe/SSD MoE expert streaming or LRU expert caching ([27-capacity-and-small-model-scaling.md](27-capacity-and-small-model-scaling.md)):** Gorgon 0.1.0's W4A16 backbone fits wholly in `~3.0 GB` RAM, and Loss-Free/ID Balancing flattens expert access (yielding `0%` LRU hit rate below large cache knees and `~0.03–11.7 tok/s` under disk/PCIe offloading). Only deterministic **INT8 Engram** lookup tables may be `mmap`/host-RAM-prefetched.
- **Relationship to `swift/engine/` ([14-inference-engine.md](14-inference-engine.md)) and `src/serve/server.py` ([20-cross-platform-harness.md](20-cross-platform-harness.md)):**
  - `gorgon-serve` is the **cross-platform (macOS/Linux/Windows) zero-Python local serving binary** for external coding agents and `gorgon-client` (via Phase 3 OpenAI `/v1/chat/completions` + server-side prefix cache; optional 5-endpoint `/v1/sessions` parity can be added if explicit client-driven `rewind` is needed).
  - `swift/engine/` remains the Apple-only M13 Swift/MLX engine and parity/training experiment artifact; `src/serve/server.py` remains the Python `ModelInterface` reference server for CUDA/MLX development and `snapshot`/`rewind` parity.

---

## 2. System Architecture

```mermaid
flowchart TB
    subgraph CLIENTS["External Coding Agents (Stateless HTTP/SSE)"]
        AGY["Antigravity CLI / Gemini CLI<br/>GOOGLE_GEMINI_BASE_URL<br/>/v1beta/models/{m}:streamGenerateContent"]
        CC["Claude Code<br/>ANTHROPIC_BASE_URL<br/>/v1/messages"]
        OAI["OpenAI / ChatGPT Clients<br/>Antigravity LocalOpenAIAgentConfig<br/>/v1/chat/completions"]
    end

    subgraph SERVE["gorgon-serve (Rust Binary — harness/crates/gorgon-serve)"]
        API["Multi-Protocol HTTP/SSE Shim (axum)<br/>ChatML + Tool Formatter & Streaming FSM"]
        CACHE["Turn-Boundary Prefix State Cache (LRU Tree)<br/>24x Mamba-2 + 4x GQA KV + 2x Engram"]
        TOK["HF tokenizers Crate (tokenizer.json, 49,152)"]
        ENGINE["Candle Gorgon 0.1.0 Engine<br/>EngramBlock + Mamba-2 + Gated GQA + W4 MoE"]
        API --> TOK
        API --> CACHE
        CACHE --> ENGINE
        TOK --> ENGINE
    end

    AGY --> API
    CC --> API
    OAI --> API
```

---

## 3. Protocol Rollout & Wire Contracts

All three protocol adapters share the same internal request representation (`ChatTurn[]`, `ToolSpec[]`, `SamplingParams`), the same ChatML + `<think>` + `<tool_call>` formatter ([src/data/chat_template.py](../../src/data/chat_template.py)), and the same incremental streaming tag FSM.

### Phase 1 — Antigravity / Gemini Native GenAI Protocol (Build First)

| Endpoint | Behavior |
| :--- | :--- |
| `POST /v1beta/models/{model}:generateContent` | Non-streaming completion returning `candidates[0].content.parts` + `usageMetadata`. |
| `POST /v1beta/models/{model}:streamGenerateContent` | SSE stream (`?alt=sse`) or chunked JSON array of incremental `GenerateContentResponse` objects. |
| `POST /v1beta/models/{model}:countTokens` | Exact token count via `tokenizers` (`totalTokens`). |
| `GET /v1beta/models` | Lists the loaded Gorgon checkpoint metadata. |

**Wire-to-Gorgon mapping:**
- **Model-name aliasing:** Route any `{model}` path parameter (including hardcoded `gemini-*` slugs sent by CLI clients) to the active local Gorgon checkpoint rather than returning `404`.
- **Request mapping:** `systemInstruction` + `tools[].functionDeclarations` → `<|im_start|>system`; `contents[]` (`user` / `model` + `functionCall` / `functionResponse`) → ChatML turns + `<tool_call>` / `<tool_response>` blocks.
- **Streaming response parts:**
  - `<think>...</think>` → `{"text": "...", "thought": true}`
  - Normal text → `{"text": "..."}`
  - `<tool_call>{"name": ..., "arguments": ...}</tool_call>` → `{"functionCall": {"name": ..., "args": ...}}`
  - `<|im_end|>` → `finishReason: "STOP"` + `usageMetadata`.
- **Edge-case compatibility:** Accept/echo opaque `thoughtSignature` fields on multi-turn `functionCall` parts; honor `generationConfig.responseMimeType == "application/json"` / `responseSchema` via JSON-constrained logit masking when set.
- **Client configuration:**
  ```bash
  export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8080"
  export GEMINI_API_KEY="local"
  ```

### Phase 2 — Claude / Anthropic Messages Protocol

- `POST /v1/messages` (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080` for Claude Code).
- Maps `system`, `tools`, `messages`, `tool_use`, and `tool_result` blocks to ChatML.
- Emits Anthropic SSE lifecycle events (`message_start`, `content_block_start` / `content_block_delta` / `content_block_stop` for `thinking`, `text`, and `tool_use`, `message_delta` with `stop_reason: "tool_use" | "end_turn"`, `message_stop`).

### Phase 3 — ChatGPT / OpenAI Chat Completions Protocol

- `POST /v1/chat/completions` and `GET /v1/models` (OpenAI clients and Antigravity SDK `LocalOpenAIAgentConfig(base_url="http://127.0.0.1:8080/v1")`).
- Emits OpenAI SSE deltas (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `finish_reason: "tool_calls" | "stop"`).

---

## 4. Turn-Boundary Prefix State Cache & Multi-Session Concurrency

### 4.1 Turn-Boundary Prefix State Cache

External coding agents are stateless HTTP clients that resend the full 10k–64k token conversation + tool definitions on every turn. Re-prefilling from token `0` on every turn destroys interactive latency.

- **Cached state per checkpoint (`StateSnapshot`):**
  - `24×` Mamba-2 recurrent states `(ssm_state, conv_state)` — fixed $O(1)$ size regardless of context length.
  - `4×` Gated GQA KV caches (layers `6, 13, 20, 27`; `4` KV heads → 4× smaller than MHA).
  - `2×` Engram states (`engram_token_history: [u32; 2]` + `conv_state: [1, 1536, 3]` for layers `2, 14`).
- **Matching policy:** Hash token-ID blocks at turn boundaries (after `system` + tool declarations, and after each completed `assistant` / `tool_response` turn) in an LRU radix/prefix map.
- **Execution (`prefill_with_state`):** On each incoming request, restore the longest matching `StateSnapshot`, run parallel chunk prefill over only the uncached suffix tokens via `prefill_with_state(tokens, state)` (carrying Mamba-2/GDN-2 conv+SSM state, 4-layer GQA KV + RoPE offset, and Engram history instead of falling back to token-by-token `step()`), stream generation, and snapshot the new turn boundary.

### 4.2 Multi-Session Concurrency & Scheduling (Apple Silicon / Single-Node)

Local coding workflows typically connect 2–4 concurrent client sessions (e.g., primary coding agent + background subagent or editor tab) that alternate between tool-wait idle periods and bursts of generation. On unified-memory laptops (68–200 GB/s M1/M1 Pro, 16–32 GB RAM), single-stream speculative verification (`M = K+1`, `K = 3..4`) already saturates ~60–70% of Metal MoE memory bandwidth; naive continuous batching *on top* of speculative decoding widens the active routed-expert union per layer and hits the bandwidth ceiling immediately.

| Tier | Mechanism | Target Workload | Status in `gorgon-serve` |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Default)** | **Token-quantum interleaving** + Turn-Boundary Prefix State Cache: yield the single Metal/CUDA execution worker every `N` tokens (4–8 tokens or 1 `verify_block` round) across active HTTP/SSE streams. | 2–4 local coding agent sessions on M1/M1 Pro or single GPU | **Required (Phase 1)** — eliminates head-of-line blocking, preserves Metal stream affinity, `batch_size = 1` kernel simplicity, and full speculative decode throughput. |
| **Tier 2 (Optional)** | **Fixed slot pool (`P = 2..4`) with auto `K -> 1` backoff:** batch decode across `P` active slots and automatically set speculative draft length `K = 1` whenever `active_generating_sessions > 1` (restoring `K = 2..4` when `active == 1`). | Frequent *simultaneous* generation across parallel local subagents | **Optional Phase-2 upgrade** — lets multi-session decode (`M = P`) replace speculative drafting (`M = K+1`) as the bandwidth filler without compounding MoE expert-union divergence. |
| **Tier 3 (Out of scope)** | **Hybrid paged continuous batching** (Radix tree + paged GQA KV + aligned/elastic SSM state pool + chunked prefill). | 16–128+ concurrent multi-tenant CUDA sessions | **Deferred to `#536`** (`vLLM v1` / SGLang custom model plugin). |
| **Tier 4 (Rejected on laptop)** | **Replicated worker processes** behind a prefix-hash router. | Multi-GPU hosts / clusters | **Rejected on laptops** — duplicates `~3.0 GB` resident weights per worker in scarce unified RAM. |

---

## 5. Candle Engine, Quantization & Kernel Strategy (Option A — Pure Rust)

**Locked backend choice:** Pure Rust **`candle-core` + `mistralrs-quant`** across all three platforms (`--features cuda` on Linux/Windows NVIDIA, `--features metal` on macOS Apple Silicon, default SIMD CPU fallback everywhere), isolated behind a minimal Rust `Engine` trait (`prefill`, `prefill_with_state`, `verify_block`, `snapshot`, `restore`) so an optional macOS `mlx-c` backend can be plugged in later only if on-device M1 Pro benchmarks require it. `gorgon-serve` MUST preserve `harness/Cargo.toml`'s workspace `[workspace.lints.rust] unsafe_code = "forbid"` by consuming safe `candle-core` / `mistralrs-quant` APIs (never relaxing `forbid(unsafe_code)` for `gorgon-tools`, `gorgon-client`, `gorgon-agent`, or `gorgon-tok`).

Targets Gorgon 0.1.0 ([config/code-large-v2.yaml](../../config/code-large-v2.yaml): `28` paired `[Mixer + MoE]` layers, `d_model=1536`, `d_state=128`, `32 top-4 + 1 shared` SwiGLU MoE, `Engram` at `[2, 14]`, `vocab_size=49152` tied):

| Component | Implementation | Rationale |
| :--- | :--- | :--- |
| **Core tensor runtime** | `candle-core` + `candle-nn` + static pre-allocated scratch buffers | Single Cargo workspace across Linux/macOS/Windows; static buffers avoid dynamic pool/sync overhead. |
| **W4A16 Quantized Grouped MoE** | `mistralrs-quant` library crate (`routed_qmv.metal`, fused Q4K `SwitchGLU`, CUDA Marlin/Q4K/FP8; no `mistral.rs` server/UI) | Reuses battle-tested `F16`-activation W4 grouped MoE kernels instead of Candle's `F32`-only `indexed_moe_forward`. Cuts active weight read to `~0.64 GB/token` (`~3.0 GB` total resident). |
| **Quantization floor** | **W4A16 (`4-bit, group_size=64`)** + Quamba2/MambaQuant rotations (`#462`); `dt`, `A_log`, `D`, `conv1d`, `h`, routers, and `shared_expert_gate` in FP16/FP32 (optional 6/8-bit tied `lm_head`; optional aligned 2-bit cold routed experts per [design/27](27-capacity-and-small-model-scaling.md)) | Uniform sub-4-bit (`3-bit`/`2-bit`) on the trunk is explicitly rejected: 54% of active params cannot safely drop below 4 bits (`Mamba-2 out_proj` outliers), and 3-bit Metal `qmv` is ~4% slower than 4-bit on M1 due to unaligned 3-byte unpacking. |
| **Mamba-2 SSD + `conv1d`** | Fused Metal (`scan.metal` / ported [src/model/metal_kernels.py](../../src/model/metal_kernels.py)) & CUDA kernels | Eliminates 3–5× kernel-launch overhead of unfused Candle op chains across 24 Mamba-2 layers. |
| **Gated GQA (4 layers)** | FlashAttention (CUDA) / Metal SDPA + QK-Norm + sigmoid output gate | Standard attention fast path; only 4 of 28 layers. |
| **Block AttnRes *(0.1.0+ gated)*** | Inter-layer block softmax residual bank (`N = 7` layer blocks = 8 bank entries incl. embedding $h_0$; 1 pseudo-query vector per paired layer `~43K` or per sublayer `~86K`; [design/27](27-capacity-and-small-model-scaling.md)) | `< 2%` inference overhead; zero changes to Mamba-2 inner kernels. |
| **Engram (`[2, 14]`)** | Native Rust `u64` SplitMix64 (`0x474F52474F4E5F45`) hash + Candle `Embedding` gather (INT8 host-RAM/`mmap`-prefetchable for scaled `~1.07B` tables) + RMSNorm gate + depthwise causal `Conv1d` | Exact parity with [src/model/engram.py](../../src/model/engram.py); `< 2–3%` decode overhead even when offloaded (`1.0 KB/token` INT8, `2.0 KB/token` BF16). |
| **GPU Sampling** | Device-side `top1` / top-p reduction kernel | Avoids copying `49,152 × f32` (`196 KB`) logits to CPU every token. |
| **Tokenizer** | `tokenizers` Rust crate (`tokenizer.json`, `#543`) | Bit-identical to Python training/evals across all 3 OSes. |

---

## 6. High-Throughput Speculative Decoding (Target: ≥250 tok/s on M1 Pro)

On a 200 GB/s M1 Pro, W4A16 single-token (`M=1`) MoE Metal decode saturates around `~130–185 tok/s`. Breaking **250+ tok/s** without degrading MoE bandwidth requires four coordinated mechanisms inside `gorgon-serve`:

1. **True Batched `verify_block` (`M = K+1`):** Verify `K` draft tokens in one `(1, K+1)` forward pass (never `K` serial `step()` calls), lifting Metal MoE bandwidth utilization from ~39% (`M=1`) toward ~60–70% (`M=4`).
2. **ReplaySSM Input-Buffer Rollback (`arXiv:2610.13778`):** Cache only the `K` projected Mamba-2 inputs (`~0.58 MiB` in fp16 for `K=4`, vs `74–147 MiB` for `K` full SSM snapshots) in a ring buffer. Run output-only chunked verification from a single pre-round state checkpoint, advancing Mamba-2 and Engram conv states strictly over the `m+1` accepted tokens.
3. **Cascaded Drafter (`SuffixDecoding` / Prompt Lookup Decoding → `Soft-MTP`):**
   - **Tier 1 — SuffixDecoding / Prompt Lookup Decoding (`#598`, `arXiv:2411.04975`):** Zero-GPU-weight n-gram / suffix-tree proposer over the active prompt/file context + agent turn history; drafts `K = 4..16` on verbatim code edits, diffs, imports, and tool schemas through `SpeculativeDecoder` + `ReplaySSM` rollback with exact greedy output equivalence (target: `300–450+ tok/s` on agentic edits).
   - **Tier 2 — Sequential Soft-MTP (`#463`, `arXiv:2610.38331`):** Fallback on greenfield code at tight `K = 2..3` to prevent MoE expert-union explosion (target: `1.5×–1.8×` → `~225–330 tok/s`).
4. **MoE-Spec Budgeting (`arXiv:2602.16052`) + Cascade Dynamic `K` (`arXiv:2506.20675`):** Cap unique verified routed experts per layer to `B = 8..10` for `K >= 3` (always keeping the shared expert) and dynamically back off `K = 3 → 2 → 1` when rolling acceptance falls below breakeven.

---

## 7. Verification Gates

1. **Numerical parity:** fp32 forward/step logits from `gorgon-serve` match Python `src/model/` within `~1e-4` relative tolerance across dense, MoE, Gated GQA, and Engram layers.
2. **Prefix-cache, `prefill_with_state` & ReplaySSM exactness:** Multi-turn requests restored from `StateSnapshot` (including suffix `prefill_with_state` from non-zero `pos`) and speculative `verify_block` rollbacks (both Mamba-2 and Engram conv states) match fresh full-prompt prefill within `~1e-4` rel fp32.
3. **Protocol & concurrency conformance:**
   - Phase 1: Live multi-turn tool-calling smoke test against `gorgon-serve` via `GOOGLE_GEMINI_BASE_URL` (Gemini CLI / `agy` CLI) and `google-genai` SDK.
   - Phase 2: Live multi-turn tool-calling smoke test via `ANTHROPIC_BASE_URL` (Claude Code).
   - Phase 3: Live multi-turn tool-calling smoke test via OpenAI SDK / `LocalOpenAIAgentConfig`.
   - Multi-session interleaving: 2+ simultaneous streaming SSE clients make interleaved progress without head-of-line blocking and without state cross-contamination.
4. **Throughput gate:** Measure `M=1` base decode, batched `Soft-MTP` (`K=2..3`), `SuffixDecoding` file-edit throughput, multi-turn cached TTFT, and peak RSS/VRAM on Apple Silicon M1 Pro (Metal) and Linux CUDA under W4A16.

---

## 8. Stage 4 RLVR Grouped Rollout Offload (`#608`)

To eliminate Python token-by-token decode overhead during Stage 4 RLVR (`GSPO` + `R3` + `AZR`/`SDPO`), `gorgon-serve` exposes an opt-in batched RLVR rollout engine and atomic weight lifecycle API while preserving workspace-wide `unsafe_code = "forbid"`:

- **On-device MoE routing & batched `B = G` grouped decode (`src/engine/moe.rs`, `src/engine/model.rs`):** Eliminates per-layer `to_vec2::<f32>()` host syncs via Candle on-device `arg_sort_last_dim` + `gather` + masked dispatch. Prefills each prompt once (`B = 1`, reusing `PrefixStateCache` when available), broadcasts `StateSnapshot` to `BatchedEngineState` (`B = G`), decodes `G` lanes in lockstep with per-lane deterministic seeding and EOS masking, and captures `fp32`/`fp64` `token_logps` + `seq_logp` plus packed `(n_layers, G, seq_len, top_k)` `u16` `rollout_routing` for R3 replay (`#488`, `#533`).
- **HTTP & Unix domain socket endpoints (`src/http/rlvr.rs`, `--unix-socket`, `--rlvr-only`):**
  - `POST /v1/rlvr/rollout_group` — accepts `prompt_ids`, `group_size`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `eos_ids`, `seeds`, `return_logprobs`, `return_routing`; returns `policy_version`, `prompt_prefill_count`, per-lane `token_ids`/`token_logps`/`seq_logp`/`finish_reason`, and optional `routing`.
  - `POST /v1/admin/reload_weights` — atomically loads `.safetensors` into `RwLock<ActivePolicy>`, bumps `policy_version` and monotonic `epoch`, and evicts all stale `PrefixStateCache` entries (`--rlvr-only` mode; returns HTTP `409 Conflict` in dual-mode alongside `SchedulerHandle`).
  - `POST /v1/admin/sleep` / `POST /v1/admin/wake` — drops active weights and prefix caches to free VRAM on colocated `1×–2×` GPU spot pods (returning HTTP `503 Service Unavailable` to rollouts while asleep) and reloads weights on wake (`--rlvr-only` mode; returns HTTP `409 Conflict` in dual-mode).
- **Portable Python client (`src/train/rollout_client.py`):** Zero `torch`/`mlx`/`bitsandbytes` imports (enforced by `tests/test_import_guard.py`), wired into `scripts/rlvr.py` (`--rollout-server`, `--rollout-colocated-sleep`, `--rollout-weight-dir`) and `src/train/mvp_rlvr.py::MVPRLVRPlan`, with transparent fallback to in-process generation when `--rollout-server` is omitted.
