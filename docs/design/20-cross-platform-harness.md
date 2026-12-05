# Cross-Platform Harness & Stateful Model Seam

[← Index](README.md)

**Status:** Proposed design (not yet implemented).

This specification defines a platform-independent architecture for shipping Monica's coding agent harness across **macOS, Linux, and Windows** (ARM64 and x86_64) while keeping all training, data engineering, and LSP-based RLVR verifiers in the existing Python stack.

---

## 1. Core Architectural Decisions

1. **LSP stays strictly in RLVR training; normal operation uses standard tools.**
   - Per the empirical finding in [12-lsp-in-the-loop.md](12-lsp-in-the-loop.md), live LSP logit masking raises type-cleanliness but hits a flat functional pass@1 ceiling, whereas LSP/compiler diagnostics as an RLVR reward improve the base weights directly.
   - Keeping `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) exclusively on the Python/Linux training side eliminates ~50% of cross-platform porting complexity: no `VocabTrie`, no `CompletionMasker`, no POSIX `tsserver` supervision, and no `node` binary bundling in the user-facing harness.
   - During normal operation, typechecks, linters, and tests (`tsc --noEmit`, `pytest`, `cargo test`, etc.) run as ordinary tool calls, making the harness language-agnostic.
2. **Decouple the shipping harness from GPU compute backends.**
   - The harness is a single static **Rust** binary (`monica`) compiled for macOS, Linux, and Windows.
   - Model inference sits behind a **thin stateful HTTP/SSE seam** so any backend (Python MLX, Python CUDA, `swift/engine`, or a future native engine) can plug in without changing the harness.
3. **Stateful serving wrapper over generic stateless APIs.**
   - Coding agents repeatedly append short tool outputs and frequently backtrack/retry edits.
   - A thin Monica-aware model server (~200–400 lines over `ModelInterface`) keeps the tiny **~6 MB SSM state** + 12.5% attention KV cache resident per session and exposes $O(1)$ `snapshot`/`rewind` endpoints — eliminating re-prefill across turns without writing custom GPU kernels from scratch.

---

## 2. Target Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training & RLVR Stack (Python — Linux/CUDA + Mac MLX)"]
        TM["src/model/, src/train/, src/data/, src/eval/"]
        TLSP["src/lsp/ (RLVR reward verifiers only — never shipped)"]
    end

    subgraph HARNESS["Shipping Harness (Rust Workspace — macOS / Linux / Windows)"]
        CLI["monica-cli"]
        AGENT["monica-agent (ReAct loop, compaction, planning, safety)"]
        TOOLS["monica-tools (native read/edit/glob/grep + Docker/Podman API + WASI)"]
        CLIENT["monica-client (streaming HTTP/SSE + tool-call parser + rewind)"]
        TOK["monica-tok (optional: cross-platform BPE + FIM/SPM packer)"]
        CLI --> AGENT
        AGENT --> TOOLS
        AGENT --> CLIENT
        AGENT -.-> TOK
    end

    subgraph SERVERS["Pluggable Stateful Model Servers"]
        PY["Python ModelInterface Server (MLX / CUDA)"]
        SW["swift/engine Server (optional macOS native)"]
        OAI["Generic OpenAI-Compat Fallback (stateless)"]
    end

    CLIENT -- "Streaming HTTP/SSE + optional snapshot/rewind" --> PY
    CLIENT -.-> SW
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
| `monica-tools` | `src/runtime/sandbox.py`, tool helpers in `src/agent/{runtime,search,fetcher}.py` | Native Rust `read`/`edit`/`glob`/`ripgrep` (eliminates `/bin/bash`, `grep`, `sed` host assumptions). Sandbox drivers talk directly to Docker/Podman API (Unix socket / Windows named pipe) or WASI (`wasmtime`) for zero-Docker execution. |
| `monica-agent` | `src/agent/{runtime,compaction,planning,safety,benchmark}.py` | Single static CLI/daemon (`monica`) for interactive coding and headless benchmark runs across macOS, Linux, and Windows. |
| `monica-client` | `src/serve/{sessions,rewind,generate}.py` (client/session half) | Streaming SSE client, tool-call parser/validator, and turn-boundary conversation rewind tree. |
| `monica-tok` *(optional)* | `swift/Sources/MonicaTokenizer/` | Unifies BPE tokenization and FIM/SPM shard packing into one zero-dependency crate that runs identically on macOS, Linux, **and Windows**. |

### Retire Once Parity Gates Pass

- `swift/Sources/MonicaLSP/`: Retired completely (eliminates POSIX-only `Glibc`/`Darwin` pipe and signal-handling code in `PipeTransport.swift` and `ProcessSupervisor.swift`).
- `src/agent/` and `src/runtime/sandbox.py`: Retired once `monica-agent` and `monica-tools` pass `benchmark.py` parity.
- `swift/Sources/MonicaTokenizer/`: Retired if/when `monica-tok` passes the existing byte-identity `tokenizer.json` and FIM shard parity fixtures.

---

## 4. Stateful Model Server Seam

Because LSP logit masking is removed from live inference, the harness never blocks on per-token round-trips. The server exposes a minimal streaming HTTP/SSE interface (over localhost, Unix domain socket, or Windows named pipe):

| Endpoint | Purpose | Fallback on Generic OpenAI Servers |
|---|---|---|
| `GET /v1/model/info` | Returns `vocab_size`, `max_ctx`, `supports_rewind` | Static config fallback |
| `POST /v1/sessions` | Allocates a persistent SSM + hybrid KV state slot | Client-managed message history |
| `POST /v1/sessions/{id}/stream` | Appends new tokens/messages, prefills delta only, streams tokens via SSE | Standard `/v1/chat/completions` (`stream: true`) |
| `POST /v1/sessions/{id}/snapshot` | Copies the ~6 MB SSM state + KV pointer ($O(1)$, < 1 ms) | No-op (history truncation) |
| `POST /v1/sessions/{id}/rewind` | Restores a prior snapshot ID for exact turn-boundary backtracking | Re-send truncated message list |

- **Zero per-token sync barrier:** Speculative decoding and MTP draft heads run at full native backend speed.
- **Pluggable backends:** Day 1 uses a thin Python server wrapping `ModelInterface` (`mlx_backend` on Mac, `cuda_backend` on Linux/Windows). If Python host dispatch becomes a bottleneck at >150–200 tok/s, only the server binary behind this contract is swapped (e.g. `swift/engine` on macOS or a compiled C++/libtorch server on Linux/Windows) with zero harness changes.

---

## 5. Incremental Migration Plan

1. **Phase 1 — Thin Stateful Python Server:** Expose the 5-endpoint HTTP/SSE + `snapshot`/`rewind` server over `ModelInterface` (`mlx_backend` + `cuda_backend`) with parity tests against `src/serve/sessions.py` and `rewind.py`.
2. **Phase 2 — `monica-tools` + `monica-client` (Rust):** Implement native cross-platform file tools, Docker/Podman API + WASI sandbox drivers, and the streaming SSE/rewind client; add Windows/Linux/macOS CI build jobs.
3. **Phase 3 — `monica-agent` (Rust):** Port the ReAct loop, context compaction, planning, and safety gates from `src/agent/`; verify parity on the agent benchmark suite, then retire `src/agent/` and `swift/Sources/MonicaLSP/`.
4. **Phase 4 *(optional)* — `monica-tok` (Rust):** Port BPE + FIM/SPM packing and gate against the existing macOS/Linux byte-identity fixtures (adding Windows) before retiring `swift/Sources/MonicaTokenizer/`.
