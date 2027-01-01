# Design

## Context

See `proposal.md` for motivation and scope (`#597`).

Currently, `gorgon-agent` (`harness/crates/gorgon-agent/src/runtime.rs`) registers 5 native workspace tools from `gorgon-tools` (`read`, `write`, `edit`, `glob`, `grep`), `update_plan`, optional `run_command`, and optional `WebToolRegistry` tools (`web_search`, Firecrawl). `gorgon-tools/src/read.rs` already exports `line_hash(line, is_first_line)` and `format_anchored_line(line_number, line)` (`#596`), and `gorgon-agent/src/safety.rs` enforces SHA-256 read-before-write via `FileReadRegistry` plus `resolve_contained_existing`.

Hard constraints:
- `harness/` has `unsafe_code = "forbid"` and must build and pass tests on Linux, macOS, and Windows.
- Zero live LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker`) may appear anywhere in `harness/`.
- The `explore` tool schema exposed to the model must remain strictly backend-agnostic so prompts and future SFT/RLVR data do not couple to SpannerCG.

## Goals / Non-Goals

**Goals:**
- Define a pluggable `ExploreBackend` trait and `SpannerCgExploreAdapter` in `harness/crates/gorgon-agent/src/explore.rs` with strict timeout, output byte cap, workspace-root working directory containment, and graceful fallback.
- Expose an opt-in `explore` tool descriptor (`query: string`, optional `max_files: integer`) in `gorgon-agent` and CLI enable/disable flags (`--explore` / `--no-explore`) in `gorgon-cli`.
- Stamp `{line_number}:{hash}| {text}` Hashline anchors onto verbatim line-numbered source blocks returned by `explore` and register workspace-contained files in `FileReadRegistry` to enable 1-turn `explore` -> next-turn `edit`.
- Provide deterministic A/B benchmark tests comparing `explore` vs `glob`/`grep`/`read` only, and publish a clear `0.2.0` backend go/no-go recommendation.

**Non-Goals:**
- Implementing an embedded Rust `tree-sitter-tags` / `scip` graph indexer in this PoC.
- Adding MCP client networking or Docker container lifecycle management inside `gorgon-agent`.
- Modifying Python `src/` training/RLVR code or retraining SFT/RLVR datasets.

## Architecture

```mermaid
flowchart LR
  CLI["gorgon-cli<br/>--explore / --no-explore"] --> CFG["AgentConfig.explore<br/>ExploreConfig (Auto|Enabled|Disabled)"]
  CFG --> RT["AgentRuntime::run"]
  RT --> DISP["WorkspaceToolDispatcher<br/>active_schemas + dispatch_async"]
  DISP -->|query, max_files| EXP["explore::ExploreBackend<br/>(SpannerCgExploreAdapter)"]
  EXP -->|current_dir=workspace_root<br/>timeout + byte cap| PROC["spannercg explore &lt;query&gt;"]
  PROC -->|stdout| STAMP["stamp_explore_source_blocks<br/>gorgon_tools::format_anchored_line"]
  PROC -.->|missing / error / timeout| FALLBACK["Non-fatal fallback JSON<br/>hint: use grep/read"]
  STAMP -->|contained paths| REG["FileReadRegistry<br/>SHA-256 read-before-write"]
  STAMP --> OBS["ToolObservation<br/>anchored verbatim source"]
  REG -.->|Turn 2| EDIT["exec_edit (Hashline)"]
```

```mermaid
sequenceDiagram
  participant M as Model
  participant D as WorkspaceToolDispatcher
  participant A as SpannerCgExploreAdapter
  participant R as FileReadRegistry
  M->>D: Turn 1: explore(query="AgentRuntime dispatch", max_files=6)
  D->>A: explore(workspace_root, req)
  alt spannercg succeeds within timeout
    A-->>D: stdout (verbatim file blocks)
    D->>D: stamp_explore_source_blocks() via format_anchored_line
    D->>R: register_read(rel, disk_bytes) for contained files
    D-->>M: ToolObservation(content with {line}:{hash}| anchors)
    M->>D: Turn 2: edit(path, edits=[{op: replace_range, start: {line, hash}, ...}])
    D->>R: verify_read_and_unchanged(rel, disk_bytes) -> Ok
    D-->>M: ToolObservation(applied=true)
  else missing binary / non-zero exit / timeout
    A-->>D: ExploreFallback(reason, hint="use grep/glob/read")
    D-->>M: ToolObservation(is_error=false, fallback=true, hint)
    M->>D: Turn 2: grep / read fallback
  end
```

## Decisions

### 1. Backend-Agnostic Tool Schema (`explore`)
- **Decision**: Register a single tool named `explore` with schema:
  - `query` (`string`, required, `minLength: 1`): symbol names, file paths, or natural-language code question.
  - `max_files` (`integer`, optional, `minimum: 1`, `maximum: 24`): cap on files with verbatim source blocks.
  - Description uses purely backend-neutral phrasing ("Query the repository code graph to retrieve symbol definitions, call paths, dependents, and verbatim source blocks in one step. Prefer before grep/read when exploring unfamiliar areas.").
- **Rationale**: Keeps `<tools>` prompt blocks and future SFT/RLVR traces decoupled from SpannerCG so `0.2.0` can swap to an embedded Rust indexer without breaking model behavior.
- **Alternative considered**: Naming the tool `spannercg_explore` or exposing Spanner-specific `repo` / `projectPath` fields. Rejected because it leaks PoC implementation details into the model contract.

### 2. Activation Policy (`ExploreMode::Auto | Enabled | Disabled`)
- **Decision**: Add `ExploreConfig` to `AgentConfig` (`harness/crates/gorgon-agent/src/runtime.rs`):
  - `mode: ExploreMode` (default `ExploreMode::Auto`). `Auto` enables `explore` iff `workspace.root().join("spannercg.json").is_file() || workspace.root().join(".spannercg").is_dir()`.
  - `binary_path: Option<PathBuf>` (default `None` -> `"spannercg"` on `PATH`).
  - `timeout: Duration` (default `15s`, bounded by `AgentConfig.tool_timeout` when stricter).
  - `max_output_bytes: usize` (default `24_576`, UTF-8 char-boundary safe).
  - `default_max_files: usize` (default `8`, clamped to `1..=24`).
  - `stamp_hashlines: bool` (default `true`).
- **CLI flags (`harness/crates/gorgon-cli/src/main.rs`)**: Add `--explore` and `--no-explore` (mutually exclusive via `conflicts_with`) on `Commands::Run` and `Commands::Repl`.
- **Rationale**: Zero-config opt-in for onboarded workspaces, zero prompt-token overhead on unindexed workspaces, and explicit override for benchmarking or debugging.

### 3. Bounded Subprocess Adapter & Non-Fatal Graceful Fallback
- **Decision**: `SpannerCgExploreAdapter` runs `tokio::process::Command::new(binary)` with:
  - Args: `["explore", query, "--max-files", &max_files.to_string()]` (or omits `--max-files` only if backend flags differ; note: `spannercg explore` CLI accepts `<query>` and optional `--max-files <N>` — verify flag support or pass positional query + `--max-files` only when supported; if non-zero exit occurs, fallback hint handles it gracefully).
  - `.current_dir(workspace.root())`, `.stdin(Stdio::null())`, `.stdout(Stdio::piped())`, `.stderr(Stdio::piped())`, `.kill_on_drop(true)`.
  - Wrapped in `tokio::time::timeout(effective_timeout, child.wait_with_output())`.
- **Fallback semantics**: When `spannercg` is missing (`ErrorKind::NotFound`), times out, exits non-zero, or returns empty stdout, `exec_explore` returns `is_error: false` with structured JSON:
  ```json
  {
    "available": false,
    "fallback": true,
    "reason": "...",
    "hint": "Code-graph explore is unavailable; fall back to `grep`, `glob`, and `read`."
  }
  ```
- **Rationale**: Returning `is_error: false` prevents unnecessary `rewind_on_failure` rollbacks or failure-counter inflation when a host lacks `spannercg`, while `AntiSpinCircuitBreaker`'s identical-result thresholds (`3` warn / `5` wrap-up) still guard against repeated identical fallback calls. Invalid schema/arguments still return `is_error: true` (`FailureMode::ToolSchemaDivergence`).
- **Alternative considered**: Returning `is_error: true` on missing binary. Rejected because it triggers turn-boundary rewind on environments where `spannercg` is absent or stopped.

### 4. Hashline Anchor Stamping & `FileReadRegistry` Integration
- **Decision**: `stamp_explore_source_blocks(workspace: &WorkspaceRoot, raw_output: &str)` scans `explore` stdout for file-section headers (e.g. `` **`path/to/file`** ``) followed by fenced code blocks (` ```lang ... ``` `) whose source lines carry leading 1-based line numbers (`<num>\t<text>` or `<num>: <text>` / `<num>|<text>`). Each numbered source line is rewritten with `gorgon_tools::format_anchored_line(line_number, text)` (`{line_number}:{hash}| {text}`).
- For each parsed file header whose path passes `resolve_contained_existing(workspace, rel_path)`, `WorkspaceToolDispatcher::exec_explore` reads the on-disk bytes and calls `self.read_registry.register_read(&rel, &full_bytes)`.
- **Rationale**: Reusing `gorgon_tools::format_anchored_line` guarantees 100% hash parity with `read` and `edit`. Registering verified workspace-contained files in `FileReadRegistry` unlocks true 1-turn `explore` -> Turn-2 Hashline `edit` while preserving SHA-256 staleness checks and workspace containment.
- **Alternative considered**: Computing hashes from `explore` stdout without registering in `FileReadRegistry`. Rejected because Turn-2 `edit` would fail with `read_before_write_required`, forcing an extra `read` turn and defeating the 1-turn read->edit workflow.

### 5. Pluggable Trait Seam (`ExploreBackend`) & Deterministic PoC Benchmark
- **Decision**: Expose `pub trait ExploreBackend: Send + Sync` in `harness/crates/gorgon-agent/src/explore.rs` and an optional `pub explore_backend: Option<Arc<dyn ExploreBackend>>` field on `AgentConfig` (defaulting to `SpannerCgExploreAdapter` when `None`).
- **Benchmark harness (`harness/crates/gorgon-agent/tests/explore_tool_poc.rs`)**: Run deterministic multi-file scripted ReAct tasks comparing `explore`-enabled vs `glob`/`grep`/`read`-only baselines, measuring turns, estimated prompt tokens (`estimate_tokens`), first-pass edit success rate, and fallback rate, plus real subprocess tests (cross-platform script/binary fixtures) verifying timeout, byte capping, and missing-binary fallback.
- **Documentation deliverables**: Record the PoC architecture, benchmark comparison table, and `0.2.0` backend go/no-go recommendation (SpannerCG/MCP vs embedded `tree-sitter-tags` + `scip` Rust crate) in `docs/design/04-agent-harness.md` and `docs/benchmarks.md`, and update `docs/feature-matrix.md` and `docs/test-plan.md`.

## File Map

| File | Action | Purpose |
|---|---|---|
| `harness/crates/gorgon-agent/src/explore.rs` | Create | `ExploreMode`, `ExploreConfig`, `ExploreRequest`, `ExploreResponse`, `ExploreBackend` trait, `SpannerCgExploreAdapter`, `explore_tool_descriptor()`, `stamp_explore_source_blocks()`, unit tests |
| `harness/crates/gorgon-agent/src/runtime.rs` | Modify | Add `explore` / `explore_backend` to `AgentConfig`, `agent_tool_descriptors_with_options`, `WorkspaceToolDispatcher` registration & `exec_explore` async dispatch + `FileReadRegistry` integration |
| `harness/crates/gorgon-agent/src/lib.rs` | Modify | Export `explore` module & public API; extend `zero_lsp_contract_tests` to cover `explore` |
| `harness/crates/gorgon-cli/src/main.rs` | Modify | Add `--explore` / `--no-explore` flags on `Commands::Run` and `Commands::Repl` and wire into `AgentConfig` |
| `harness/crates/gorgon-agent/tests/explore_tool_poc.rs` | Create | End-to-end integration tests: auto-detect, schema neutrality, subprocess timeout/truncation/fallback, 1-turn `explore` -> Turn-2 Hashline `edit`, deterministic A/B PoC benchmark |
| `docs/design/04-agent-harness.md` | Modify | Document `explore` tool contract, SpannerCG PoC adapter, and `0.2.0` backend recommendation |
| `docs/benchmarks.md` | Modify | Record deterministic `explore` vs `glob`/`grep`/`read` PoC comparison table & go/no-go verdict |
| `docs/feature-matrix.md` | Modify | Add/update `explore` code-graph read tool PoC row |
| `docs/test-plan.md` | Modify | Add `explore_tool_poc` integration and unit test coverage rows |

## Risks / Trade-offs

- **[Risk] Subprocess output format drift from `spannercg explore`** -> Mitigation: `stamp_explore_source_blocks` is non-destructive (passes unrecognized lines through verbatim) and falls back cleanly when stdout is unparseable; `ExploreBackend` trait isolates format parsing from `AgentRuntime`.
- **[Risk] Stale graph index returning outdated line content vs disk** -> Mitigation: `FileReadRegistry` hashes the actual on-disk bytes, and `edit` verifies both SHA-256 and per-line Hashline anchors, returning a fresh anchored recovery window on any mismatch.
- **[Risk] Cross-platform subprocess test flakiness (Windows vs Unix)** -> Mitigation: Use `#[cfg(unix)]` shell scripts and `#[cfg(windows)]` `.cmd` scripts in `tempfile::tempdir()` for real subprocess tests, and `Arc<dyn ExploreBackend>` mocks for deterministic ReAct loop and benchmark tests.
- **[Risk] External dependency on SpannerCG for end-users** -> Mitigation: Auto-detection is strictly opt-in (`spannercg.json` / `.spannercg/`), graceful fallback prevents failures on machines without `spannercg`, and the PoC benchmark informs whether `0.2.0` moves to an embedded Rust `tree-sitter-tags` + `scip` crate.
