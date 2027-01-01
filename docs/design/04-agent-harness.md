# 04. Cross-Platform Rust Harness and Tokenizer (`harness/`)

All shipping user-facing and training tools live in a single **9-crate Rust workspace** ([`harness/Cargo.toml`](../../harness/Cargo.toml)) with `unsafe_code = "forbid"`. The workspace builds and passes tests across **macOS, Linux, and Windows**.

```mermaid
flowchart TB
  subgraph Workspace["harness/ Rust Workspace (unsafe_code = forbid)"]
    CFG["gorgon-config<br/>Shared YAML / Model Config"]
    KERN["gorgon-kernels<br/>Burn/CubeCL GPU Kernels"]
    TOK["gorgon-tok<br/>BPE + Parquet + FIM Packer"]
    TRAIN["gorgon-train<br/>Primary Training Harness"]
    SERVE["gorgon-serve<br/>Local/Pod Server (Burn + CubeCL)"]
    TOOLS["gorgon-tools<br/>Workspace & Sandbox Tools"]
    CLIENT["gorgon-client<br/>HTTP/SSE + RewindTree"]
    AGENT["gorgon-agent<br/>ReAct Loop, Safety, Compaction, S* TTS"]
    CLI["gorgon-cli<br/>gorgon Binary (run | repl | benchmark)"]
  end

  CFG --> KERN
  CFG --> TRAIN
  CFG --> SERVE
  KERN --> TRAIN
  KERN --> SERVE
  CLI --> AGENT
  AGENT --> CLIENT
  AGENT --> TOOLS
  CLIENT -. "localhost HTTP/SSE" .-> SERVE
```

---

## 1. Crate Inventory (9 Crates)

| Crate | Responsibility |
|---|---|
| `gorgon-config` | Shared `config/*.yaml` parsing, validation, and model geometry contracts across training and serving. |
| `gorgon-kernels` | Zero-`unsafe` Burn `0.21` + CubeCL `0.10` kernels (W4A16/W8A16 GEMV, batched top-k MoE, fused Mamba-2, Soft-MTP). |
| `gorgon-train` | Primary native training, post-training, smoke-gating, benchmarking, and checkpoint souping CLI (`#655`). |
| `gorgon-serve` | Local/training-pod model server (Burn + CubeCL across CPU, Metal, and CUDA) exposing OpenAI, Anthropic, Google GenAI, and RLVR admin APIs (`#552`, `#658`, `#669`). |
| `gorgon-tok` | Cross-platform Rust BPE trainer/tokenizer (standard HF `tokenizer.json` + `tokenizer_config.json`, Option A non-lookahead pretokenizer, Picky BPE `--picky-ios`), pure-Rust Parquet reader, and SplitMix64 FIM/SPM/repo-DAG shard packer (`#468`, `#543`) with 3-OS golden SHA-256 bit-identity. |
| `gorgon-tools` | Workspace-contained file tools (`read` with Hashline `{line_number}:{hash}\| {text}` content anchors, `edit` with atomic bottom-up Hashline batch edits + pruned 4-tier unique `old_text`/`new_text` fallback + anchored recovery windows, `write`, `glob`, `grep`, `update_plan`), `CommandExecutor` (local process, Docker/Podman HTTP Engine API, optional `--features wasi` Wasmtime sandbox), and MCP tool schema validation (`#466`, `#596`). |
| `gorgon-client` | Streaming HTTP/SSE clients (`OpenAiCompatClient` + `StatefulModelClient`), incremental `<tool_call>` parser, and LRU `RewindTree<T>` (`#466`). |
| `gorgon-agent` | Autonomous ReAct coding-agent loop, SHA-256 read-before-write safety gates, 3-tier deterministic write-scope allowlist & pre-disk non-destructive test diff ratchet (`WriteScopePolicy`/`WriteScopeGuard`), capability-adaptive & `ExternalLocked` planning, staged context compaction (`0.60` soft elision / `0.85` hard summary), oscillation and spin circuit breakers (`3` warn / `5` wrap-up), structured `FailureMode` telemetry, opt-in backend-agnostic code-graph `explore` read tool (`ExploreBackend` / `SpannerCgExploreAdapter` with Hashline stamping), and `S*` execution-grounded test-time scaling with opt-in adaptive `N=1 -> N=N` escalation (`#467`, `#553`, `#593`, `#597`, `#600`, `#601`). |
| `gorgon-cli` | Standalone `gorgon` binary (`run`, `repl`, `benchmark`), `--serve-url`, `--effort` / `/effort`, `--explore` / `--no-explore`, external delegation (`--step-file`, `--plan-file`, `--json-result`), `--tts-*` / `--tts-adaptive` flags, and bounded timeouts (`--turn-timeout-secs`, `--run-timeout-secs`, `--stream-idle-timeout-secs`). |

## 2. Hard Invariants

- **Zero live LSP.** Neither `gorgon-tools`, `gorgon-agent`, `gorgon-cli`, nor `gorgon-serve` may spawn `tsserver` or couple to live LSP diagnostics (`#467`).
- **Retired predecessors.** Python `src/agent/` and Swift `GorgonTokenizer`, `GorgonLSP`, and `swift/engine/` are removed.
- **Standalone PyO3 extension (`extensions/gorgon-io/`).** The extension stays outside `harness/` to preserve `unsafe_code = "forbid"` in the main workspace while providing optional Cloudflare R2 multipart I/O acceleration for Python parity and data utilities (`#609`).
- **Workspace gates.** Run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.

---

## 3. Opt-In Code-Graph `explore` Tool PoC (`#597`) & `0.2.0` Backend Recommendation

`gorgon-agent` exposes an opt-in, strictly backend-agnostic `explore` read tool (`harness/crates/gorgon-agent/src/explore.rs`) behind a pluggable `ExploreBackend` trait:

- **Backend-neutral contract:** `explore(query: string, max_files?: integer 1..=24)` with `additionalProperties: false` and zero Spanner-, MCP-, or LSP-specific terms in its descriptor, keeping `<tools>` prompts and future SFT/RLVR datasets decoupled from the backing engine.
- **Activation & CLI overrides:** `ExploreMode::Auto` (default) registers `explore` only when the workspace root contains `spannercg.json` or `.spannercg/`, avoiding prompt-token overhead on unindexed repositories. `gorgon run` and `gorgon repl` expose mutually exclusive `--explore` and `--no-explore` flags.
- **Bounded PoC adapter (`SpannerCgExploreAdapter`):** Executes `spannercg explore <query> --max-files <N>` with `current_dir = workspace.root()`, `kill_on_drop(true)`, a `15s` wall-clock timeout (bounded by `AgentConfig.tool_timeout`), and a `24,576`-byte UTF-8-safe output cap. Missing binaries, timeouts, non-zero exits, or empty stdout degrade gracefully (`available: false`, `fallback: true`, `is_error: false`) with an actionable `grep`/`glob`/`read` hint rather than triggering turn rewind.
- **Hashline stamping & 1-turn `explore -> edit`:** `stamp_explore_source_blocks()` rewrites verbatim line-numbered source blocks using `gorgon_tools::format_anchored_line` (`{line_number}:{hash}| {text}`, matching `read` across BOM/CRLF) and registers verified workspace-contained files (`resolve_contained_existing`) in `FileReadRegistry` so the agent can execute a Hashline `edit` on the very next turn without a redundant `read`. External or non-existent paths are never registered.

### `0.2.0` Backend Go/No-Go Recommendation

- **Verdict:** **GO** on retaining the backend-agnostic `explore` tool contract and `ExploreBackend` trait. In the deterministic 3-task multi-file PoC benchmark (`harness/crates/gorgon-agent/tests/explore_tool_poc.rs`, recorded in `docs/benchmarks.md`), `explore` reduced turns by **40.0%** (`15 -> 9`) and estimated prompt tokens by **36.2%** (`19,684 -> 12,553`) with **100%** (`3/3`) first-pass Hashline edit success and **0%** fallback rate on indexed repos.
- **Recommended `0.2.0` default backend:** Build an **embedded Rust `tree-sitter-tags` + `scip` crate** behind `ExploreBackend` as the default zero-setup backend for `0.2.0`, while keeping `SpannerCgExploreAdapter` as an opt-in adapter for SpannerCG-onboarded repositories. Requiring an external CLI/Docker service (`spannercg`) creates friction for standalone local users of `gorgon`, whereas an embedded Rust crate preserves single-binary 3-OS distribution, `unsafe_code = "forbid"`, and zero prompt/SFT churn because `explore`'s schema is already backend-neutral.
