# Proposal

## Why

During multi-file debugging and refactoring, `gorgon-agent` currently relies exclusively on `glob`, `grep`, and `read`, spending multiple ReAct turns and thousands of prompt tokens to trace symbol definitions, call paths, and dependents across a codebase. Adding an opt-in, backend-agnostic `explore` code-graph read tool backed by a bounded SpannerCG CLI PoC adapter enables single-turn graph-guided source retrieval with optional Hashline content anchors (`{line}:{hash}|`) so the agent can move directly from `explore` to an anchored `edit` on the next turn, while gathering empirical benchmark data to decide the `0.2.0` code-graph backend architecture.

## What Changes

- **Affected GitHub issue**: `#597` (`[0.2.0 / Harness] Code-graph explore read tool PoC (SpannerCG backend) for gorgon-agent`).
- **Backend-agnostic `explore` tool contract (`gorgon-agent`, `gorgon-cli`)**:
  - Add an opt-in `explore` tool descriptor with backend-neutral schema (`query: string`, optional `max_files: integer`) free of Spanner-specific naming so the backing engine can later swap to an embedded Rust crate without changing prompts or SFT/RLVR training data.
  - Auto-enable `explore` when the workspace root contains `spannercg.json` or `.spannercg/` (configurable via `AgentConfig.explore` / `ExploreConfig` and explicit CLI flags `--explore` / `--no-explore` on `gorgon run` and `gorgon repl`).
  - Strictly preserve the hard zero-LSP boundary (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker` remain excluded from all tool descriptors and runtime paths).
- **SpannerCG PoC adapter (`harness/crates/gorgon-agent/src/explore.rs`)**:
  - Implement a pluggable `ExploreBackend` / `SpannerCgExploreAdapter` that invokes `spannercg explore "<query>"` (or a configurable binary path for hermetic cross-platform tests) with strict workspace-root `current_dir` containment, wall-clock timeout enforcement, and UTF-8-safe output byte/token capping.
  - Degrade gracefully on missing binary, non-zero exit, timeout, or malformed output by returning a structured, non-fatal fallback payload with an actionable hint (`use grep/read`) rather than aborting the ReAct loop.
  - Support optional Hashline anchor stamping (`{line_number}:{hash}| {text}` reusing `gorgon_tools::line_hash` / `format_anchored_line` from `#596`) onto verbatim line-numbered source blocks returned by `explore`, and register workspace-contained files returned verbatim into the session `FileReadRegistry` so the agent can perform a 1-turn `explore` -> next-turn Hashline `edit`.
- **Deterministic PoC benchmark & `0.2.0` backend go/no-go report**:
  - Add deterministic comparison tests/benchmarks measuring `explore`-enabled runs versus `glob`/`grep`/`read`-only baselines across turn count, estimated prompt tokens, first-pass edit success rate, and fallback rate.
  - Document the PoC findings and explicit `0.2.0` backend recommendation (external SpannerCG/MCP vs embedded `tree-sitter-tags` + `scip` Rust crate) in `docs/design/04-agent-harness.md`, `docs/benchmarks.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

### Scope & Non-Goals

- **In scope**: Opt-in `explore` tool descriptor, `SpannerCgExploreAdapter` subprocess wrapper in `gorgon-agent`, Hashline stamping + `FileReadRegistry` integration, CLI flags on `gorgon run` / `gorgon repl`, cross-platform (Linux, macOS, Windows) hermetic unit/integration tests, deterministic `explore` vs `glob`/`grep`/`read` benchmark comparison, and `0.2.0` backend recommendation docs.
- **Non-goals**:
  - Shipping an embedded `tree-sitter-tags` / `scip` Rust indexer in this PoC (deferred to a follow-up `0.2.0` issue if the go/no-go report selects it).
  - Adding MCP client transport or spawning Docker containers from `gorgon-agent`.
  - Introducing any live LSP tool or modifying Python `src/` training/RLVR code.
  - Retraining SFT/RLVR datasets (the backend-neutral schema ensures forward compatibility when training data is updated later).

## Capabilities

### New Capabilities

<!-- None: this change extends the existing agent runtime and CLI capability. -->

### Modified Capabilities

- `harness/agent-runtime-and-cli`: Add opt-in backend-agnostic `explore` code-graph read tool registration, bounded SpannerCG PoC execution with graceful fallback, optional Hashline anchor stamping + read-registry integration, CLI enablement flags, and zero-LSP verification covering the expanded tool registry.

## Impact

- **Affected crates**: `harness/crates/gorgon-agent` (new `src/explore.rs`, updates to `src/runtime.rs`, `src/lib.rs`, tests), `harness/crates/gorgon-cli` (`src/main.rs` CLI flags and wiring).
- **Reused primitives**: `gorgon_tools::line_hash`, `gorgon_tools::format_anchored_line`, `gorgon_tools::WorkspaceRoot`, `gorgon_agent::safety::{FileReadRegistry, resolve_contained_existing}`.
- **Documentation**: `docs/design/04-agent-harness.md`, `docs/benchmarks.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Cross-platform**: Uses `tokio::process::Command` with `unsafe_code = "forbid"` and hermetic mock executable/script fixtures compatible with Linux, macOS, and Windows.
