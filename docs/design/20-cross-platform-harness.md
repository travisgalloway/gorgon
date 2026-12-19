# Cross-Platform Harness & Stateful Model Seam

[← Index](README.md)

**Status:** Phases 1–4 shipped (`#465`–`#468`); headless Candle local model server (`gorgon-serve`) specified in [26-local-candle-serving-harness.md](26-local-candle-serving-harness.md).

This specification defines a platform-independent architecture for shipping Gorgon's coding agent harness across **Linux, Windows, and macOS** (x86_64 and ARM64) while keeping all training, data engineering, and LSP-based RLVR verifiers in the existing Python stack.

---

## 1. Core Architectural Decisions

1. **LSP stays strictly in RLVR training; normal operation uses standard tools.**
   - Per the empirical finding in [12-lsp-in-the-loop.md](12-lsp-in-the-loop.md), live LSP logit masking raises type-cleanliness but hits a flat functional pass@1 ceiling, whereas LSP/compiler diagnostics as an RLVR reward improve the base weights directly.
   - Keeping `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) exclusively on the Python/Linux training side eliminates ~50% of cross-platform porting complexity: no `VocabTrie`, no `CompletionMasker`, no POSIX `tsserver` supervision, and no `node` binary bundling in the user-facing harness.
   - During normal operation, typechecks, linters, and tests (`tsc --noEmit`, `pytest`, `cargo test`, etc.) run as ordinary tool calls, making the harness language-agnostic.
2. **Decouple the shipping harness from GPU compute backends.**
   - The harness is a single static **Rust** binary (`gorgon`) compiled for Linux, Windows, and macOS.
   - Model inference sits behind a **thin stateful HTTP/SSE seam** so any backend (Python CUDA, Python MLX, or a future native engine) can plug in without changing the harness.
3. **Stateful serving wrapper over generic stateless APIs.**
   - Coding agents repeatedly append short tool outputs and frequently backtrack/retry edits.
   - A thin Gorgon-aware model server (~200–400 lines over `ModelInterface`) keeps the compact $O(1)$ SSM state (`~6 MB` on v1 `768d/d_state=16`; `~18.4 MiB` fp16 / `~36.8 MiB` fp32 on v2 `code-large-v2.yaml`) + sparse attention KV cache (`14.3%` GQA layers on v2; `12.5%` on v1) resident per session and exposes $O(1)$ `snapshot`/`rewind` endpoints — eliminating re-prefill across turns without writing custom GPU kernels from scratch.

---

## 2. Target Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training & RLVR Stack (Python — CUDA / MLX)"]
        TM["src/model/, src/train/, src/data/, src/eval/"]
        TLSP["src/lsp/ (RLVR reward verifiers only — never shipped)"]
    end

    subgraph HARNESS["Shipping Harness (Rust Workspace — Linux / Windows / macOS)"]
        CLI["gorgon-cli"]
        AGENT["gorgon-agent (ReAct loop, compaction, planning, safety)"]
        TOOLS["gorgon-tools (native read/edit/glob/grep + Docker/Podman API + WASI)"]
        CLIENT["gorgon-client (streaming HTTP/SSE + tool-call parser + rewind)"]
        TOK["gorgon-tok (shipped #468: cross-platform BPE + FIM/SPM packer)"]
        CLI --> AGENT
        AGENT --> TOOLS
        AGENT --> CLIENT
        AGENT -.-> TOK
    end

    subgraph SERVERS["Pluggable Stateful Model Servers"]
        PY["Python ModelInterface Server (CUDA / MLX)"]
        NAT["gorgon-serve (Candle + mistralrs-quant: GenAI / Anthropic / OpenAI — design/26)"]
        OAI["Generic OpenAI-Compat Fallback (stateless)"]
    end

    CLIENT -- "Streaming HTTP/SSE + optional snapshot/rewind" --> PY
    CLIENT -.-> NAT
    CLIENT -.-> OAI
```

---

## 3. Module-by-Module Disposition

### Keep in Python (Training, Data, Evals & RLVR)

| Current Path | Role | Rationale |
|---|---|---|
| `src/model/` | `ModelInterface`, MLX & CUDA backends, MoE, FSDP2, Muon | Training & research stay in Python/PyTorch/MLX. |
| `src/train/` | Pretraining loop, upcycling, SFT, DPO, GRPO/RLVR verifiers | Cloud GPU training stack; already Linux-native. |
| `src/data/` | Datatrove/Stack-v2 ingestion, dedup, R2 sync, loaders | Data engineering pipeline. |
| `src/eval/`, `src/conformance/` | BPB, OLMES, routing diagnostics, fp32 parity | Model verification & research metrics. |
| `src/lsp/` | `tsserver`, `tsc`, `prettier`, `opengrep` oracles | Retained strictly for RLVR reward scoring on Linux; no Windows/Swift port required. |

### Port into Rust Crates (`harness/crates/`)

| New Rust Crate | Replaces | Cross-Platform Improvements |
|---|---|---|
| `gorgon-tools` | `src/runtime/sandbox.py`, tool helpers in `src/agent/{runtime,search,fetcher}.py` | Native Rust `read`/`edit`/`glob`/`ripgrep` (eliminates `/bin/bash`, `grep`, `sed` host assumptions). Sandbox drivers talk directly to Docker/Podman API (Unix socket / Windows named pipe) or WASI (`wasmtime`) for zero-Docker execution. |
| `gorgon-agent` | `src/agent/{runtime,compaction,planning,safety,benchmark}.py` | Single static CLI/daemon (`gorgon`) for interactive coding and headless benchmark runs across Linux, Windows, and macOS. |
| `gorgon-client` | `src/serve/{sessions,rewind,generate}.py` (client/session half) | Streaming SSE client, tool-call parser/validator, and turn-boundary conversation rewind tree. |
| `gorgon-tok` *(shipped, #468)* | `swift/Sources/GorgonTokenizer/` | Unifies byte-level BPE tokenization, pure-Rust Parquet reading, SplitMix64 FIM (PSM/SPM/joint/off), and uint16 shard + repo-DAG packing into one `#![forbid(unsafe_code)]` crate (`gorgon-tokenize`) that produces bit-identical outputs on Linux, Windows, and macOS. |

### Retired & Retained Modules

- `swift/Sources/GorgonLSP/`: **Retired (`#467`)** (eliminated POSIX-only `Glibc`/`Darwin` pipe and signal-handling code in `PipeTransport.swift` and `ProcessSupervisor.swift`).
- `src/agent/`: **Retired (`#467`)** once `gorgon-agent` and `gorgon-tools` passed `benchmark.py` parity. `src/runtime/sandbox.py` is **retained** exclusively for Python/Linux RLVR verifier execution (`src/train/verifiers/`, `scripts/rlvr.py`), not live serving.
- `swift/Sources/GorgonTokenizer/`: **Retired (`#468`)** after `harness/crates/gorgon-tok` passed byte-for-byte parity against Swift on `parity-corpus.jsonl` (`tokenizer.json`, `manifest.json`, and FIM `part-*.bin`/`.bounds` shards across `off`, `psm`, `spm`, `joint`), with golden SHA-256 verification gated across Linux, macOS, and Windows in `ci.yml`. `swift/engine/` (`GorgonEngine`, `gorgon-generate`, etc.) remains intact and invokes Rust `gorgon-tokenize` for `--tokenizer` paths. (`#543` migrates `gorgon-tok` from its legacy `v1` JSON schema to standard HuggingFace `tokenizer.json` for `gorgon-serve` and ecosystem parity.)

---

## 4. Stateful Model Server Seam

Because LSP logit masking is removed from live inference, the harness never blocks on per-token round-trips. The server exposes a minimal streaming HTTP/SSE interface (over localhost, Unix domain socket, or Windows named pipe):

| Endpoint | Purpose | Fallback on Generic OpenAI Servers |
|---|---|---|
| `GET /v1/model/info` | Returns `vocab_size`, `max_ctx`, `supports_rewind` | Static config fallback |
| `POST /v1/sessions` | Allocates a persistent SSM + hybrid KV state slot | Client-managed message history |
| `POST /v1/sessions/{id}/stream` | Appends new tokens/messages, prefills delta only, streams tokens via SSE | Standard `/v1/chat/completions` (`stream: true`) |
| `POST /v1/sessions/{id}/snapshot` | Copies the fixed-size SSM state (`~6 MB` v1 / `~18.4 MiB` fp16 v2) + KV pointer ($O(1)$, < 1 ms) | No-op (history truncation) |
| `POST /v1/sessions/{id}/rewind` | Restores a prior snapshot ID for exact turn-boundary backtracking | Re-send truncated message list |

- **Zero per-token sync barrier:** Speculative decoding and MTP draft heads run at full native backend speed.
- **Pluggable backends:** Day 1 uses `src/serve/server.py` wrapping `ModelInterface` (`cuda_backend` and `mlx_backend`). For zero-Python local serving across macOS/Linux/Windows, [`gorgon-serve` (`26-local-candle-serving-harness.md`)](26-local-candle-serving-harness.md) implements a Candle + `mistralrs-quant` server exposing Google GenAI, Anthropic Messages, and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching (`gorgon-client` connects via its OpenAI-compat client with zero harness changes, or via optional `/v1/sessions` endpoints if explicit client-driven `rewind` is added).

---

## 5. Incremental Migration Plan (Phases 1–4 Shipped)

1. **Phase 1 *(shipped, #465)* — Thin Stateful Python Server (`src/serve/server.py`):** Exposed the 5-endpoint HTTP/SSE + `snapshot`/`rewind` server over `ModelInterface` (`cuda_backend` + `mlx_backend`) with parity tests against `src/serve/sessions.py` and `rewind.py` and Quint/Apalache formal verification (`#485`).
2. **Phase 2 *(shipped, #466)* — `gorgon-tools` + `gorgon-client` (Rust):** Implemented native cross-platform file tools, Docker/Podman API + WASI sandbox drivers, and the streaming SSE/rewind + OpenAI-compat client with 3-OS CI and `cargo kani` proofs (`#485`).
3. **Phase 3 *(shipped, #467)* — `gorgon-agent` + `gorgon-cli` (Rust):** Ported the ReAct loop, context compaction, planning, and safety gates from `src/agent/`; verified parity on the agent benchmark suite, and retired `src/agent/` and `swift/Sources/GorgonLSP/`.
4. **Phase 4 *(shipped, #468)* — `gorgon-tok` (Rust):** Ported BPE + pure-Rust Parquet + SplitMix64 FIM + uint16/repo-DAG packing into `harness/crates/gorgon-tok` (`gorgon-tokenize`), verified byte-for-byte parity against Swift before retirement, retired `swift/Sources/GorgonTokenizer/` + root `swift/Package.swift` + Swift tokenizer CI jobs, and gated 3-OS golden SHA-256 bit-identity in `.github/workflows/ci.yml`.
5. **Phase 5 *(specified, [design/26](26-local-candle-serving-harness.md))* — `gorgon-serve` (Rust/Candle):** Headless zero-Python local model server targeting Gorgon v2 (post-Stage 3/4 weights) for Antigravity/Gemini CLI, Claude Code, OpenAI clients, and `gorgon-client`.

---

## 6. Cross-Platform Tool, Skill & Search Provider Contracts (#496)

The Rust `gorgon-tools` and `gorgon-agent` crates MUST stay aligned with the portable Python reference contracts in `src/data/tool_sources.py` and `src/data/chat_template.py` identically across Linux, Windows, and macOS:

1. **MCP Namespaced Tool Naming & Deferred Discovery**:
   - External MCP tools use `mcp__<server>__<tool>` (`is_mcp_tool_name`, `validate_mcp_tool_name`, `parse_mcp_tool_name`, `format_mcp_tool_name`), with lowercase alphanumeric/underscore/hyphen segments and no extra `__` separators.
   - At `MCP_DEFERRED_SERVER_THRESHOLD = 20` or more attached MCP servers, `select_mcp_tools` switches to deferred discovery by exposing `LIST_MCP_TOOLS_TOOL` (`list_mcp_tools`) and loading server schemas on demand.
   - Schema validation failures return the structured recovery envelope from `format_schema_error_response` (`is_error`, `error_code`, `missing_parameters`, `expected_parameters`, `hint`).
2. **Firecrawl-Style Web Extraction Schemas (`CODING_AGENT_TOOLS`)**:
   - `SCRAPE_URL_TOOL` (`scrape_url`, `max_chars` default `12000`, max `24000`), `MAP_SITE_TOOL` (`map_site`, `limit` default `50`, max `200`), and `EXTRACT_STRUCTURED_TOOL` (`extract_structured`, required `url` + `schema`, `max_chars` default `12000`, max `24000`) sit alongside `web_search` and `fetch_web_page`.
   - Every web ingress URL enforces HTTP/HTTPS (`^https?://`) and SSRF protection (blocking loopback, RFC 1918, link-local, and metadata hosts) before issuing requests.
3. **`SKILL.md` Progressive Disclosure & No-Live-LSP Invariant**:
   - System prompts render only compact `<skills>` metadata (`SKILLS_OPEN`/`SKILLS_CLOSE`, `render_skill_summary_block`) listing `name`, `description`, and `path`; agents load full `SKILL.md` instructions on demand via `view_file` and coordinate multi-step tasks with `update_plan`.
   - Zero live-LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`) are registered in `CODING_AGENT_TOOLS` or the shipping Rust harness, preserving the `AGENTS.md` LSP-in-RLVR boundary.
4. **Pluggable `SearchProvider` & Vertex AI Search / Gemini Agent Search**:
   - `gorgon-tools` mirrors `SearchProvider` (`search(query, count) -> SearchResult` with optional `summary`), supporting `BraveSearchClient` (`brave`) and `GeminiAgentSearchClient` / `VertexAISearchClient` (`gemini_agent` / `vertex_ai`) selected via `GORGON_SEARCH_PROVIDER` (`create_search_provider`).
   - Vertex AI Search targets Discovery Engine v1 REST (`global` or `{location}-discoveryengine.googleapis.com`) with `dataStores/{data_store_id}` or `engines/{engine_id}`, authenticating via injectable token provider, `GOOGLE_CLOUD_ACCESS_TOKEN` / `VERTEX_AI_SEARCH_ACCESS_TOKEN`, `VERTEX_AI_SEARCH_API_KEY`, or ADC, and injecting cleanly into `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop`.

