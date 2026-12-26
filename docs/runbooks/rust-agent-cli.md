# Rust Coding Agent & `gorgon` CLI (`gorgon-agent`, `gorgon-cli`) — Operator & Developer Workflows

[← Usage Guide](../usage.md) | [Rust Harness Foundation](rust-harness-foundation.md) | [Stateful Model Server Runbook](stateful-model-server.md) | [Design Spec](../design/20-cross-platform-harness.md) | [Feature Matrix](../feature-matrix.md) | [Test Plan](../test-plan.md)

This runbook documents operator and developer workflows for Gorgon's standalone cross-platform Rust coding-agent runtime (`harness/crates/gorgon-agent`) and `gorgon` CLI binary (`harness/crates/gorgon-cli`). Both crates compile and run identically on **Linux**, **macOS**, and **Windows** with `#![forbid(unsafe_code)]` enforced workspace-wide.

```mermaid
flowchart LR
    CLI["gorgon CLI (gorgon-cli)\nrun · repl · benchmark"]
    Agent["gorgon-agent\nAgentRuntime · AntiSpinCircuitBreaker\nContextCompactor · PlanManager · FileReadRegistry"]
    Tools["gorgon-tools\nWorkspaceRoot · read/edit/glob/grep"]
    Client["gorgon-client\nStatefulModelClient · OpenAiCompatClient\nIncrementalToolCallParser · RewindTree"]
    Server["Python Model Server\nsrc/serve/server.py\n(/v1/sessions · SSE · snapshot/rewind)"]
    OpenAI["OpenAI-Compatible Server\n(/v1/chat/completions)"]

    CLI --> Agent
    Agent --> Tools
    Agent --> Client
    Client -->|"--server (default)"| Server
    Client -->|"--openai-url (fallback)"| OpenAI
```

> **Zero Live LSP Boundary:** `gorgon_agent::agent_tool_descriptors()` registers exactly **5 tools**: `read`, `edit`, `glob`, `grep`, and `update_plan`. Zero live LSP primitives (`lsp_*`, `tsserver`, `tsc`, `diagnostics`, `VocabTrie`, `CompletionMasker`) exist anywhere in `harness/`. Invoking an unregistered tool returns `unknown tool \`<name>\` (live LSP tools are intentionally excluded)`.

---

## Building the `gorgon` Binary

From the `harness/` directory (identical on macOS, Linux, and Windows):

```bash
cd harness
cargo build --release -p gorgon-cli
# Binary path: target/release/gorgon (or target\release\gorgon.exe on Windows)
```

During local iteration you can invoke it directly via Cargo:

```bash
cargo run -p gorgon-cli -- --help
```

---

## Workflow 1: One-Shot Agent Execution (`gorgon run`)

### Goal / When to use
Solve a single coding task autonomously inside a local workspace directory, streaming turns against either Gorgon's stateful Python model server (`src/serve/server.py`) or a stateless OpenAI-compatible `/v1/chat/completions` server.

### Option A: Against the Stateful Model Server (Default)

Start the stateful server in another terminal (see [Stateful Model Server Runbook](stateful-model-server.md)):

```bash
.venv/bin/python -m src.serve.server \
  --config config/toy.yaml --byte-fallback \
  --host 127.0.0.1 --port 8080 --max-concurrent 8 --rewind-depth 32
```

Run a one-shot task (defaults to `--server http://127.0.0.1:8080` when neither `--server` nor `--openai-url` is supplied):

```bash
cd harness
cargo run -p gorgon-cli -- run \
  --prompt "Inspect src/lib.rs and fix the off-by-one bug in total_pages." \
  --workspace /path/to/repo \
  --server http://127.0.0.1:8080 \
  --max-turns 20 \
  --planning adaptive \
  --rewind-depth 16 \
  --transcript runs/agent-transcript.jsonl
```

### Option B: Against an OpenAI-Compatible Server (`--openai-url`)

`--openai-url` is mutually exclusive with `--server`. API keys are passed via `--api-key` or automatically read from the `OPENAI_API_KEY` environment variable:

```bash
export OPENAI_API_KEY="sk-..."
cd harness
cargo run -p gorgon-cli -- run \
  --prompt "Refactor compute_sum to sum_values across calc.py." \
  --workspace /path/to/repo \
  --openai-url http://127.0.0.1:8000 \
  --model gorgon-code \
  --planning frontier \
  --max-turns 20
```

To disable automatic turn-boundary rewind on tool failure, pass `--no-rewind`.

### `gorgon run` Flags & Defaults

| Flag | Default | Notes |
|---|---|---|
| `--prompt <PROMPT>` | *(required)* | Task prompt to solve |
| `--workspace <DIR>` | `.` | Workspace root directory (canonicalized via `WorkspaceRoot`) |
| `--server <URL>` | `http://127.0.0.1:8080` (implicit if neither backend flag is set) | Stateful Gorgon model server base URL (`http://` or `https://`); conflicts with `--openai-url` |
| `--openai-url <URL>` | none | Stateless OpenAI-compatible `/v1/chat/completions` base URL; conflicts with `--server` |
| `--model <NAME>` | `gorgon-local` | Model identifier sent to `--openai-url` and used for `adaptive` planning resolution |
| `--api-key <KEY>` | `OPENAI_API_KEY` env var | Optional Bearer token for `--openai-url` |
| `--rewind-depth <N>` | `16` | Maximum rewind snapshot depth (clamped to `>= 1`) |
| `--max-turns <N>` | `20` | Maximum ReAct turns (`>= 1`; `0` fails with `--max-turns must be >= 1`) |
| `--planning <POLICY>` | `adaptive` | Planning policy: `adaptive`, `sub_frontier` (`sub-frontier`/`subfrontier`), `frontier`, or `none` (`off`/`disabled`) |
| `--effort <LEVEL>` | none (server default) | Reasoning effort forwarded to `gorgon-serve` / OpenAI-compatible backends: `none`, `low`, `medium`, `high`, or `xhigh` |
| `--transcript <PATH>` | none | Optional append-only JSONL trajectory file (one serialized `AgentTurn` per line) |
| `--no-rewind` | `false` | Disables automatic turn-boundary rewind on tool/parse failure |

### Exit Codes
- **`0`**: Run finished with `RunStatus::Completed` or `RunStatus::ExitGateCompleted`; prints `final_response` to stdout.
- **`2`**: Run terminated early with `RunStatus::CircuitBreakerTerminated` or `RunStatus::MaxTurnsExceeded`; prints `run did not complete: <reason>` to stderr.
- **`1`**: Configuration, client, tool, or I/O error; prints `error: <message>` to stderr.

---

## Workflow 2: Interactive REPL (`gorgon repl`)

### Goal / When to use
Drive multiple sequential coding prompts interactively against the same workspace and model backend from stdin/stdout.

### Usage

```bash
cd harness
cargo run -p gorgon-cli -- repl \
  --workspace /path/to/repo \
  --server http://127.0.0.1:8080 \
  --max-turns 20 \
  --planning adaptive
```

Or with an OpenAI-compatible backend:

```bash
cd harness
cargo run -p gorgon-cli -- repl \
  --workspace /path/to/repo \
  --openai-url http://127.0.0.1:8000 \
  --model gorgon-code
```

### Session Behavior
- On startup, prints:
  `Gorgon interactive REPL (backend=<stateful|openai>, effort=<default|none|low|medium|high|xhigh>, type '/effort <level>' or 'exit')`
- Reads one prompt per line from stdin, runs `AgentRuntime::run` against the workspace, and prints `result.final_response` to stdout.
- Use `/effort` to inspect the active `reasoning_effort`, `/effort <none|low|medium|high|xhigh>` to change it live without restarting, or `/effort default` to clear the override. Invalid effort levels print an error without exiting the REPL.
- Blank lines are skipped. Typing `exit`, `quit`, `:q`, or sending EOF (`Ctrl-D` / `Ctrl-Z`) exits cleanly with status `0`.
- Supports `--workspace`, `--server` / `--serve-url` / `--openai-url`, `--model`, `--api-key`, `--rewind-depth`, `--max-turns`, `--planning`, and `--effort` with the same defaults as `gorgon run`.

---

## Workflow 3: Headless Benchmark Execution (`gorgon benchmark`)

### Goal / When to use
Run Gorgon's headless POC stress checks and/or built-in synthetic MVP coding suites (`swe-bench-lite`, `humaneval`, `refactoring`) with pass@k aggregation, token/latency telemetry, JSON summary output, and per-task JSONL transcripts.

### Option A: Deterministic Offline Smoke (`--dry-run`)

Validates the full runtime, safety gates, compaction, planning, anti-spin, and benchmark pipeline offline using built-in `ScriptedBackend` turns (no model server required):

```bash
cd harness
cargo run -p gorgon-cli -- benchmark \
  --stage all \
  --dry-run \
  --output runs/bench-summary.json \
  --transcript runs/bench-tasks.jsonl
```

### Option B: Live Model Server Evaluation

Run POC stress checks and/or MVP tasks against a live stateful model server (or `--openai-url`):

```bash
cd harness
# Run only POC stress checks
cargo run -p gorgon-cli -- benchmark --stage poc

# Run specific MVP suites against the stateful model server
cargo run -p gorgon-cli -- benchmark \
  --stage mvp \
  --suite swe-bench-lite,humaneval \
  --limit 2 \
  --server http://127.0.0.1:8080 \
  --max-turns 20 \
  --output runs/mvp-summary.json \
  --transcript runs/mvp-tasks.jsonl
```

### `gorgon benchmark` Flags & Defaults

| Flag | Default | Notes |
|---|---|---|
| `--stage <STAGE>` | `all` | Benchmark stage: `poc`, `mvp`, or `all` |
| `--suite <SUITES>` | *(all suites)* | Comma-separated MVP suite filter: `swe-bench-lite`, `humaneval`, `refactoring` |
| `--limit <N>` | none | Optional cap on number of MVP tasks executed |
| `--dry-run` | `false` | Uses built-in deterministic `ScriptedBackend` turns instead of `--server` / `--openai-url` |
| `--server` / `--openai-url` / `--model` / `--api-key` / `--rewind-depth` | same as `run` | Live backend configuration (ignored when `--dry-run` is set) |
| `--output <PATH>` | none | Writes pretty-printed `BenchmarkRunSummary` JSON to `<PATH>` |
| `--transcript <PATH>` | none | Appends one `TaskExecutionResult` JSON record per MVP task to `<PATH>` |
| `--max-turns <N>` | `20` | Maximum ReAct turns per benchmark task (`>= 1`) |

### What Each Stage Verifies
- **`poc` (`run_poc_stress_checks`)**: Executes 5 deterministic runtime invariant checks:
  1. `anti_spin_circuit_breaker` — 5-repeat redirection warning and 8-repeat early termination (`RunStatus::CircuitBreakerTerminated`).
  2. `staged_context_compaction` — Tier 1 elision (`[Output elided: N chars]`) and protected preamble + last 2 turns.
  3. `read_before_write_safety_gate` — rejects blind `edit`, succeeds after `read`.
  4. `capability_adaptive_planning` — checklist parsing and `Frontier` exit-gate completion.
  5. `zero_live_lsp_boundary` — verifies all 5 registered tool descriptors contain zero live LSP primitives.
- **`mvp` (`default_mvp_tasks`)**: Executes isolated temporary-workspace coding tasks (`swe-lite-001` in `swe-bench-lite`, `humaneval-001` in `humaneval`, `refactor-001` in `refactoring`) with `PlanningPolicy::None` and `rewind_on_failure: false`, verifying expected file contents and computing `pass_at_1`, `pass_at_k`, token totals, `mean_turns`, and `total_wall_s`.

### Exit Codes
- **`0`**: All requested POC checks and MVP tasks passed (`summary.all_passed() == true`); pretty-printed JSON summary is always written to stdout.
- **`2`**: One or more POC checks or MVP tasks failed.
- **`1`**: Invalid flags/stage/suite or runtime error.

---

## Workflow 4: Safety & Reliability Guarantees (`gorgon-agent`)

### 1. Workspace Containment & SHA-256 Read-Before-Write (`safety.rs`)
- **Containment:** Every `read` and `edit` call resolves paths through `gorgon_tools::WorkspaceRoot` (`resolve_contained_existing` / `resolve_contained_for_write`), rejecting `..` traversal, external absolute paths, Windows drive/UNC prefixes, and symlinks escaping the workspace root.
- **Read-before-write (`FileReadRegistry`):** Tracks every read file in the active session by normalized workspace-relative POSIX path (`\` and `./` segments normalized) and lowercase hex SHA-256 content digest.
  - Editing an existing file not yet read in the session is rejected with `error_code: "read_before_write_required"` (`read-before-write violation: file \`<path>\` must be read in this session before editing`).
  - Before applying `edit`, the dispatcher re-reads the file from disk and calls `verify_read_and_unchanged`. If the file changed externally since the last read/write, the edit is rejected with `error_code: "stale_file_hash"` (`stale file hash: \`<path>\` was modified externally since last read (expected sha256 ..., found ...); re-read before editing`).
  - Successful `edit` updates the recorded digest via `register_write` and includes `"sha256"` in the JSON tool observation.

### 2. Anti-Spin Circuit Breaker (`AntiSpinCircuitBreaker`)
- Tool calls are hashed by `canonical_call_bytes(name, arguments)`, which recursively sorts all JSON object keys so semantically identical calls with reordered keys are detected as repeats.
- **Identical `(tool, args, result)` wrap-up (`#593`):** When `AgentRuntime::run` records executed tool calls with their canonicalized results, **`3`** consecutive identical `(tool, args, result)` tuples emit a redirection warning (`SpinLoopRedirect`), and **`5`** consecutive identical tuples stop further tool execution and trigger a single forced final-answer wrap-up turn (ignoring any tool calls emitted in that wrap-up turn) so the run finishes cleanly.
- **Identical call/failure fallback thresholds (default `5` redirect / `8` terminate):** For repeated identical calls/failures without matching identical results (e.g. malformed `<tool_call>` parse failures), `5` consecutive repeats inject `[ANTI-SPIN WARNING]` and `8` terminate immediately with `RunStatus::CircuitBreakerTerminated`.
- **Malformed `<tool_call>` recovery:** Syntax errors from `IncrementalToolCallParser` do not crash the run; the runtime injects a structured `error_code: "malformed_tool_call"` observation (with JSON formatting hint) and tracks repeats through the same circuit breaker under `<tool_call_parse>`.

### 3. Staged Two-Tier Context Compaction (`ContextCompactor`)
Runs before each model turn using `CompactionConfig` defaults (`max_context_tokens: 8192`, `soft_threshold: 0.60`, `hard_threshold: 0.85`, `protect_recent_turns: 2`, `elision_char_threshold: 200`):
- **Protected window:** The initial preamble (leading `system` messages + first `user` prompt) and at least the `2` most recent turns (`protect_recent_turns.max(2)`) are strictly preserved verbatim.
- **Tier 1 (Soft threshold `> 0.60`):** Replaces bulky middle-region tool observations (`> 200` chars) with `[Output elided: N chars]`. Never elides `[Context Summary:` messages or already-elided blocks.
- **Tier 2 (Hard threshold `> 0.85` after elision):** Progressively summarizes the oldest middle turns into a single `[Context Summary: ...]` message using deterministic extractive summarization (or a caller-supplied summarizer). Idempotent on subsequent passes.
- **Zero lossless recall:** Intentionally omits any `recall_event` tool or external recovery cache.

### 4. Capability-Adaptive Planning & Frontier Exit Gate (`PlanManager`)
- **Policy resolution (`--planning`):**
  - `adaptive` (default): resolves to `sub_frontier` when `model_size_b < 100.0` or the model name matches sub-frontier patterns (`7b`, `8b`, `14b`, `32b`, `70b`, `small`, `mini`, `flash`, `haiku`), and to `frontier` when `model_size_b >= 100.0` or the model name matches frontier patterns (`gpt-4`, `gpt-5`, `claude-3`, `claude-sonnet`, `claude-opus`, `o1`, `o3`, `gemini-1.5-pro`, `gemini-pro`, `gemini-2.5`, `405b`). Defaults to `sub_frontier` when unrecognized.
  - `sub_frontier`: enforces Turn 1 plan creation (`[PLAN ENFORCEMENT] Premature task abort prevented...`) and prevents finishing while checklist items remain incomplete (bounded by `max_abort_retries = 3`).
  - `frontier`: enables the completion exit gate. Once all checklist items are marked `[x]` via `update_plan`, the runtime terminates cleanly with `RunStatus::ExitGateCompleted`. Attempting to stop with unchecked items is blocked (`[EXIT GATE] Premature exit blocked...`, up to `max_abort_retries = 3`).
  - `none`: disables `{PLAN}` injection and exit gating.
- **Out-of-history `{PLAN}` injection:** `PlanManager::inject_plan` clones the message list and substitutes `{PLAN}` before each model call so stale checklist states never accumulate in conversation history.

### 5. Turn-Boundary Rewind-on-Failure (`RewindTree`)
- Enabled by default in `AgentConfig` (`rewind_on_failure: true`, `max_rewinds: 2`; disable in `gorgon run` via `--no-rewind`).
- Before each turn, the runtime snapshots the backend and records a `TurnCheckpoint { backend_snapshot_id, message_len }` in `gorgon_client::RewindTree`.
- If a turn produces a tool error or `malformed_tool_call` (and has not triggered circuit-breaker termination or exceeded `max_rewinds`):
  - **`StatefulBackend`:** invokes `POST /v1/sessions/{id}/rewind` with the saved `snapshot_id` to restore server-side SSM/KV state in $O(1)$ and truncates local `messages`.
  - **`OpenAiBackend`:** restores the saved message prefix in `OpenAiCompatClient`'s internal `RewindTree` with zero stateful server HTTP calls.

---

## Legacy Retirement & Architectural Boundaries

As of Phase 3 (`#467`), the coding-agent runtime and live LSP cutover is complete:

- **Retired:**
  - Python `src/agent/` and `scripts/run_agent_benchmark.py` have been removed from the repository.
  - Swift `swift/Sources/GorgonLSP/`, `swift/Sources/gorgon-lsp/`, and `--lsp-mask` wiring in `swift/engine/` have been removed.
- **Retained exclusively for Python/Linux RLVR:**
  - `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) and `src/runtime/sandbox.py` remain active strictly for Python RLVR reward verifiers. `tests/test_import_guard.py` (`LSP_ISOLATED_MODULES`) verifies zero `src.lsp` imports in `src/serve/` or `src/runtime/`.
- **Retained for Phase 4 (`#468`):**
  - `swift/Sources/GorgonTokenizer/`, `gorgon-tokenize`, and `gorgon-selfcheck` remain intact with zero external dependencies.

---

## Reference: Common Errors & Recovery

| Error / Code | Cause | Recovery |
|---|---|---|
| `invalid configuration: --max-turns must be >= 1` | `--max-turns 0` passed to `run` or `repl` (or `benchmark`) | Pass `--max-turns 1` or higher (default `20`). |
| `invalid configuration: unknown planning policy ...` | Invalid value for `--planning` | Use `adaptive`, `sub_frontier` (`sub-frontier`), `frontier`, or `none`. |
| `invalid configuration: unknown benchmark stage ...` | Invalid value for `benchmark --stage` | Use `poc`, `mvp`, or `all`. |
| `invalid configuration: unknown benchmark suite ...` | Unknown suite name in `benchmark --suite` | Use a comma-separated subset of `swe-bench-lite`, `humaneval`, `refactoring`. |
| `invalid configuration: invalid server URL ...: must start with http:// or https://` | Malformed `--server` or `--openai-url` | Include scheme and host (e.g. `http://127.0.0.1:8080`). |
| `error_code: "read_before_write_required"` | Model invoked `edit` on an existing file before calling `read` | Model must call `read` on the file first; safety gate leaves the file untouched. |
| `error_code: "stale_file_hash"` | File was modified externally on disk after the session's last `read`/`edit` | Re-read the file to refresh its SHA-256 digest in `FileReadRegistry`, then retry `edit`. |
| `error_code: "malformed_tool_call"` | Invalid JSON or unclosed `<tool_call>` emitted by model | Handled in-loop (with optional rewind-on-failure); verify model tool-call formatting if repeated. |
| `run did not complete: anti-spin circuit breaker terminated execution...` (exit `2`) | Model repeated the same canonical tool call/failure 8 consecutive times | Inspect `--transcript` JSONL to see the repeating error; adjust prompt, workspace state, or model. |
| `run did not complete: reached max_turns limit (N) without final response` (exit `2`) | Turn budget exhausted before final answer or exit gate | Increase `--max-turns` or inspect `--transcript` to see where progress stalled. |
