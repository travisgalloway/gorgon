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
- `swift/`: **Fully retired and removed.** `swift/Sources/GorgonTokenizer/` was retired in `#468` (replaced by `harness/crates/gorgon-tok` with HF `tokenizer.json` migration in `#543`), and `swift/engine/` was retired and removed in favor of the pure-Rust Candle local server (`harness/crates/gorgon-serve`, `#552`).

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
5. **Phase 5 *(shipped, `#552`, [design/26](26-local-candle-serving-harness.md))* — `gorgon-serve` (Rust/Candle):** Headless zero-Python local model server targeting Gorgon `0.1.0` for Antigravity/Gemini CLI, Claude Code, OpenAI clients, and `gorgon-client`.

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

---

## 7. `0.2.0` Retrieval & Edit Harness Upgrades (`#596`, `#597`)

Gorgon's 6:1 Mamba-2 + 4 Gated GQA hybrid (`14.3%` global attention) trades raw long-context verbatim copying for compact $O(1)$ recurrent state and a `0.805 GB` FP16 (`0.403 GB` KV8) 131K KV cache. Two harness-layer upgrades target both halves of that trade-off without relaxing the zero-LSP boundary:

1. **Hashline Content-Addressed Line Anchors & Pruned Fuzzy Fallback (`#596`):**
   - `read_file` normalizes each line (BOM/CRLF/trailing-whitespace stripped) and emits deterministic `{line_number}:{hash}| {text}` anchors (including blank lines) using `sha2` (already in `gorgon-tools/Cargo.toml`).
   - `edit_file` adds atomic bottom-up multi-hunk batch edits (`replace_range`, `insert_after`, `delete_range`) keyed by `(line_number, hash)`—eliminating verbatim multi-line `old_text` copying and rejecting stale or shifted anchors before disk mutation.
   - To prevent cross-call anchor staleness, `edit_file` returns a fresh compact anchored window around the target/modified lines on both success and hash mismatch.
   - Legacy `old_text`/`new_text` mode remains supported with a pruned 4-tier strictly unique (`count == 1`) fallback cascade (`Exact -> CRLF -> LineTrimmed -> IndentationFlexible`, plus closest-window diagnostics on `EditNotFound`), omitting loose whitespace-collapsing or broad fuzzy matchers that risk silent corruption.
2. **Backend-Agnostic Code-Graph `explore` Read PoC (`#597`):**
   - Registers an opt-in `explore { query, max_files }` tool in `gorgon-agent` backed by a bounded `spannercg explore` subprocess PoC (active when `spannercg.json` or `.spannercg/` is present), collapsing multi-turn `glob -> grep -> read` loops into a single token-capped subgraph read (verbatim symbol bodies, call paths, blast-radius callers) directly preceding generation.
   - When Hashline mode is enabled, returned source blocks can carry `{line}:{hash}|` prefixes so the agent reads in 1 turn and edits by anchor in the next.
   - Keeping the schema backend-agnostic allows swapping to an embedded Rust graph crate (`tree-sitter-tags` + optional `scip` Protobuf reader + `petgraph` + `rusqlite`) in `0.4.0+` without changing prompts or SFT/RLVR trajectories.

---

## 8. Frontier-to-Gorgon Plan Delegation & Anti-Tampering Contract (`#600`, `#601`, `#602`)

When a frontier planner (e.g., Gemini Neon/Helium) delegates implementation steps to Gorgon `0.1.0+` (`1.14B` active / `5.11B` total), direct model swapping inside a parent transcript (`customModels`) inherits multi-turn noise and loses Gorgon's native Hashline/explore/`S*` loop. Autonomous delegation therefore uses a **step-executor boundary** (`gorgon run --step-file <path.json> --json-result` or a thin `mcp__gorgon__execute_step` wrapper) with four deterministic guardrails:

1. **Atomic Step Granularity Ceiling:** Delegate **1 target file (max 2)** and **`<= 20–40` net LOC** per step, with the frontier planner owning cross-file localization via `explore` (`#597`). Multi-file refactors (`> 3` files) are decomposed into sequential 1-file verified steps or retained by the planner.
2. **Locked External Plan State (`PlanningPolicy::ExternalLocked`, `#600`):** Pre-seeds `gorgon-agent::PlanManager` from `--step-file` / `--plan-file` (skipping Turn-1 plan generation), keeps out-of-history `{PLAN}` injection and the completion exit-gate enabled so Mamba-2 scalar decay cannot wash out the checklist, and rejects `update_plan({ "plan" | "steps" })` overwrites—permitting only step check-offs on existing indices.
3. **3-Tier Deterministic Scope & Anti-Tampering Guard (`gorgon-agent::safety`, `#600`):**
   - **Production `target_files`:** Full read/write within workspace containment + SHA-256 read-before-write.
   - **Unlisted existing test files:** Strictly read-only (`BLOCKED_SCOPE_DENIED`).
   - **Listed test files (adding new tests):** Enforces a **per-file non-destructive diff ratchet** before disk commit that blocks deletion/modification of existing test bodies, net per-file assertion decreases, and skip/bypass markers (`#[ignore]`, `@pytest.mark.skip`, `@pytest.mark.xfail`, `.skip(`, `.only(`, `assert True`, bare `except: pass`, `exit(0)`) unless `allow_test_modification: true` is explicitly set by the planner.
   - Emits a structured `--json-result` terminal envelope (`DONE`, `BLOCKED_TEST_FAIL`, `BLOCKED_SCOPE_DENIED`, `BLOCKED_SPEC_MISMATCH`, `MAX_TURNS`, `TIMEOUT`) with `plan_progress`, `touched_files`, `git_diff`, and `verify_stderr_tail`.
4. **Adaptive `S*` Escalation (`#601`, `0.2.0`) & Post-Training Alignment (`#602`, `0.3.0`):**
   - `TtsOrchestrator` adds `adaptive_escalate: true` (`--tts-adaptive`): executes Candidate 0 (`N=1`) + `1–2` `verify_cmd` debug rounds at `1×` local latency, escalating to `N-1` additional isolated candidates + pairwise distinguishing tests only when Candidate 0 fails `verify_cmd`.
   - SFT/RLVR (`src/data/tool_sources.py`) applies Hammer-style tool/parameter schema randomization (`25–30%` of trajectories) for external harness compatibility (`customModels`) and includes external-plan clean-`BLOCKED` trajectories that reward honest abstention over out-of-scope edits or test tampering.

