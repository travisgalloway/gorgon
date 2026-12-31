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
| `gorgon-agent` | Autonomous ReAct coding-agent loop, SHA-256 read-before-write safety gates, 3-tier deterministic write-scope allowlist & pre-disk non-destructive test diff ratchet (`WriteScopePolicy`/`WriteScopeGuard`), capability-adaptive & `ExternalLocked` planning, staged context compaction (`0.60` soft elision / `0.85` hard summary), oscillation and spin circuit breakers (`3` warn / `5` wrap-up), structured `FailureMode` telemetry, and `S*` execution-grounded test-time scaling with opt-in adaptive `N=1 -> N=N` escalation (`#467`, `#553`, `#593`, `#600`, `#601`). |
| `gorgon-cli` | Standalone `gorgon` binary (`run`, `repl`, `benchmark`), `--serve-url`, `--effort` / `/effort`, external delegation (`--step-file`, `--plan-file`, `--json-result`), `--tts-*` / `--tts-adaptive` flags, and bounded timeouts (`--turn-timeout-secs`, `--run-timeout-secs`, `--stream-idle-timeout-secs`). |

## 2. Hard Invariants

- **Zero live LSP.** Neither `gorgon-tools`, `gorgon-agent`, `gorgon-cli`, nor `gorgon-serve` may spawn `tsserver` or couple to live LSP diagnostics (`#467`).
- **Retired predecessors.** Python `src/agent/` and Swift `GorgonTokenizer`, `GorgonLSP`, and `swift/engine/` are removed.
- **Standalone PyO3 extension (`extensions/gorgon-io/`).** The extension stays outside `harness/` to preserve `unsafe_code = "forbid"` in the main workspace while providing optional Cloudflare R2 multipart I/O acceleration for Python parity and data utilities (`#609`).
- **Workspace gates.** Run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.
