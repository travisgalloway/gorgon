# agent-runtime-and-cli Specification

## Purpose

Defines the cross-platform Rust coding-agent runtime (`harness/crates/gorgon-agent`) and CLI (`harness/crates/gorgon-cli`), covering the multi-turn ReAct loop with anti-spin circuit breakers, staged context compaction, capability-adaptive planning, deterministic safety gates, turn-boundary rewind-on-failure, headless benchmark parity against the stateful model server, and zero live LSP coupling across Linux, macOS, and Windows.

## Requirements

### Requirement: Multi-Turn ReAct Loop and Anti-Spin Circuit Breaker
The agent runtime SHALL execute an iterative Thought -> Action -> Tool Observation loop over declared workspace and planning tools, monitor consecutive identical tool calls using canonicalized JSON arguments, inject a corrective redirection warning at 5 consecutive identical calls or failures, and terminate early with a dedicated failure reason at 8 consecutive identical calls or failures.

#### Scenario: Normal multi-turn tool execution completes cleanly
- **WHEN** the model emits a valid `<tool_call>` to read and edit a workspace file followed by a final assistant response with no tool calls
- **THEN** the runtime executes each tool, records structured turn telemetry (prompt/completion tokens, wall timings, observations), and returns a completed run result with the final response

#### Scenario: Canonical argument comparison detects spin despite key reordering
- **WHEN** the model emits 5 consecutive tool calls with the same tool name and semantically identical JSON arguments in different key orders
- **THEN** the circuit breaker treats them as identical and injects a redirection warning into the 5th observation without terminating the loop

#### Scenario: Eight consecutive identical failures trigger early termination
- **WHEN** the model emits 8 consecutive identical failing tool calls while the max-turn budget is higher (e.g. 20)
- **THEN** the runtime terminates immediately on the 8th repeat with a circuit-breaker termination status and failure reason rather than exhausting remaining turns

### Requirement: Staged Two-Tier Context Compaction with Protected Window
The agent runtime SHALL enforce staged context compaction when estimated token usage crosses the soft threshold (default 0.60 of usable context) by eliding bulky middle-region tool observations to `[Output elided: N chars]`, and when usage still exceeds the hard threshold (default 0.85) by summarizing the oldest middle turns, while preserving the initial preamble and at least the 2 most recent turns verbatim and exposing zero lossless-recall tools.

#### Scenario: Soft threshold elides middle-region tool observations verbatim-preserving preamble and recent turns
- **WHEN** conversation history exceeds 60% of `max_context_tokens` and contains large tool responses in middle turns
- **THEN** the compactor replaces middle-region tool outputs above the character threshold with `[Output elided: N chars]`, leaves the system/initial user preamble and the most recent `>= 2` turns untouched, and reports elided observation and character counts

#### Scenario: Hard threshold summarizes oldest middle turns
- **WHEN** conversation history remains above 85% of `max_context_tokens` after soft elision
- **THEN** the compactor compresses the oldest middle turns into a concise summary turn while preserving the preamble and the most recent `>= 2` turns verbatim

### Requirement: Capability-Adaptive Planning and Out-of-History Plan Injection
The agent runtime SHALL support planning policies (`sub_frontier`, `frontier`, `adaptive`, `external_locked`, `none`), parse markdown checklists, inject `{PLAN}` out-of-history, update state via `update_plan`, and enforce exit-gating under `frontier` and `external_locked`. Under `external_locked`, checklists SHALL be pre-seeded, reject `plan`/`steps` replacements, and allow only check-offs on existing indices.

#### Scenario: Adaptive policy resolves based on model size or name
- **WHEN** a caller configures `adaptive` planning with `model_size_b < 100.0` (or a sub-frontier model name) versus `model_size_b >= 100.0` (or a frontier model name)
- **THEN** the planner resolves to `sub_frontier` for sub-100B models and `frontier` for >=100B / frontier models

#### Scenario: Out-of-history plan injection and frontier exit gate
- **WHEN** the agent updates all checklist items to completed under `frontier` policy with exit gating enabled
- **THEN** the runtime renders the updated `{PLAN}` block without accumulating stale planning turns in history and terminates cleanly upon checklist completion

#### Scenario: ExternalLocked policy locks checklist structure while allowing step check-offs
- **WHEN** the runtime is configured with `external_locked` and pre-seeded with external checklist items, and the model invokes `update_plan` with `plan` or `steps` replacement fields
- **THEN** the runtime rejects the structural replacement with a structured error, preserves the pre-seeded checklist verbatim, allows `step`/`completed`/`updates` check-offs on existing indices, and triggers the completion exit gate once all pre-seeded steps are completed

### Requirement: Deterministic Safety Gates and Workspace Containment
The agent runtime SHALL enforce workspace-root path and symlink containment via `gorgon-tools` on every file operation and SHALL require read-before-write verification tracked by a session-scoped SHA-256 `FileReadRegistry` before allowing edits to existing files.

#### Scenario: Editing an unread existing file is rejected
- **WHEN** the model invokes `edit` on an existing workspace file that has not yet been read in the active session
- **THEN** the safety gate rejects the edit with a structured read-before-write error without modifying the file on disk

#### Scenario: Reading a file unlocks editing and updates its SHA-256 hash
- **WHEN** the model reads a workspace file and subsequently invokes `edit` on that file with valid arguments
- **THEN** the safety gate permits the edit, applies the atomic update via `gorgon-tools`, and updates the file's recorded SHA-256 digest in `FileReadRegistry`

#### Scenario: Path traversal or escaped symlink is blocked
- **WHEN** the model attempts to read or edit a path escaping the workspace root via `..`, external absolute path, or external symlink
- **THEN** the safety gate returns a structured containment error without accessing external filesystem paths

### Requirement: Turn-Boundary Rewind-on-Failure and Pluggable Model Backends
The agent runtime SHALL checkpoint turn boundaries using `gorgon-client`'s `RewindTree` and support automatic or explicit rewind-on-failure against both `StatefulModelClient` (`POST /v1/sessions/{id}/snapshot` and `/rewind`) and `OpenAiCompatClient` (client-side history prefix truncation).

#### Scenario: Stateful backend rewinds SSM/KV session snapshot on failed edit retry
- **WHEN** the agent snapshots before a turn on a stateful model server, encounters a recoverable turn failure configured for rollback, and rewinds to the prior turn boundary
- **THEN** the runtime invokes `POST /v1/sessions/{id}/rewind` with the saved `snapshot_id`, restores the `RewindTree` cursor and conversation state, and continues on a clean branch

#### Scenario: OpenAI-compatible fallback rewinds via history prefix truncation
- **WHEN** the agent runs against an OpenAI-compatible server without stateful snapshot endpoints and rewinds to a prior turn boundary
- **THEN** the runtime restores the saved message prefix from `RewindTree` without issuing stateful snapshot/rewind HTTP requests

### Requirement: Headless Benchmark Runner, CLI Binary, and Zero Live LSP Coupling
The workspace SHALL provide a headless benchmark runner (covering POC stress checks and MVP coding tasks with pass@k, token, trajectory, failure-mode telemetry, and latency summaries plus JSON/JSONL outputs) and a cross-platform `gorgon` CLI binary (`gorgon-cli`) supporting stateful and `gorgon-serve` backends, timeouts, and `S*` TTS flags, with zero live LSP tools registered anywhere in `harness/`.

#### Scenario: Headless benchmark parity passes against loopback stateful model server
- **WHEN** the benchmark runner executes POC stress validation and MVP synthetic coding tasks against a loopback HTTP/SSE stateful model server implementing `src/serve/server.py`'s wire contract on Linux, macOS, or Windows
- **THEN** all POC stress invariants (anti-spin, compaction, read-before-write safety, planning) and MVP tasks pass with deterministic JSON summary and JSONL trajectory outputs

#### Scenario: CLI supports one-shot, benchmark, and backend-selection flags
- **WHEN** a user invokes `gorgon-cli` with `--server <url>` (stateful), `--openai-url <url>` / `--serve-url <url>` (`gorgon-serve` OpenAI-compatible), `--workspace <dir>`, optional timeout caps, and optional `--tts-candidates N` flags
- **THEN** the CLI validates arguments (rejecting invalid caps or conflicting backend URLs), executes against the selected backend, and exits with status 0 on success or non-zero with a clear diagnostic on failure

#### Scenario: Agent tool registry enforces zero live LSP primitives
- **WHEN** the agent runtime assembles its full tool descriptor list (native workspace tools `read`, `write`, `edit`, `glob`, `grep` + `update_plan` + optional sandbox `run_command`)
- **THEN** zero descriptors contain `lsp`, `tsserver`, `tsc`, `diagnostic`, `vocabtrie`, or `completionmasker`

### Requirement: End-to-End Dual-Backend Integration (`gorgon-serve` and Stateful Server)
The agent runtime SHALL execute full multi-turn ReAct coding tasks (file `read`, `write`, `edit`, `glob`, `grep`, sandboxed `run_command`, `update_plan`, context compaction, safety gates, and rewind) end-to-end against BOTH `gorgon-serve` (OpenAI `/v1/chat/completions` with turn-boundary prefix caching and structured `delta.tool_calls`) and `src/serve/server.py` (5-endpoint stateful `snapshot`/`rewind`), verified by cross-platform Rust integration tests on Linux, macOS, and Windows.

#### Scenario: Multi-turn ReAct task succeeds end-to-end against live `gorgon-serve` router
- **WHEN** `gorgon-agent` connects via `OpenAiBackend` to an in-process `gorgon-serve` HTTP/SSE router serving `/v1/chat/completions` with structured `delta.tool_calls` and turn-boundary prefix caching
- **THEN** the agent executes `read`, `write`/`edit`, and verification steps across multiple turns, reuses server-side prefix cache across turns, preserves SHA-256 read-before-write safety, and completes the workspace edit cleanly

#### Scenario: Multi-turn ReAct task with snapshot/rewind succeeds end-to-end against stateful server
- **WHEN** `gorgon-agent` connects via `StatefulBackend` to a loopback server implementing `src/serve/server.py`'s 5-endpoint contract (`info`, `sessions`, `stream`, `snapshot`, `rewind`, `delete`)
- **THEN** the agent snapshots turn boundaries, recovers from a failed tool call via `POST /v1/sessions/{id}/rewind`, completes the workspace modification, and deletes the session cleanly on exit

### Requirement: Reasoning Effort CLI Flag and Interactive REPL Control
The `gorgon` CLI and `gorgon-agent` runtime SHALL support configuring `reasoning_effort` (`none | low | medium | high | xhigh`) via `--effort` on `gorgon run` and `gorgon repl`, via `/effort [level]` inside the interactive REPL, and SHALL forward the active `reasoning_effort` to `gorgon-serve` / OpenAI-compatible backends.

#### Scenario: `--effort` forwards `reasoning_effort` to `gorgon-serve`
- **WHEN** `gorgon run --serve-url <url> --effort low --prompt "..."` is executed
- **THEN** `gorgon-agent` passes `reasoning_effort = Some("low")` in `GenerationOptions` and `gorgon-client` includes `"reasoning_effort": "low"` in the `/v1/chat/completions` request JSON

#### Scenario: `/effort` updates active effort in interactive REPL
- **WHEN** a user enters `/effort high` (or `/effort none`) in `gorgon repl`
- **THEN** the REPL updates the active session's `reasoning_effort` without restarting and confirms the new effort level on stdout; entering `/effort` with no argument displays the current level, and an invalid level prints an error without exiting the REPL

### Requirement: Deterministic Write Scope Allowlist and Anti-Tampering Test Ratchet
When a write-scope policy is configured, the runtime SHALL enforce a 3-tier deterministic guard on every `write` and `edit` mutation before committing bytes to disk: (1) reject paths outside `allowed_write_globs` or matching `readonly_files` with `BLOCKED_SCOPE_DENIED`; (2) treat existing test files not listed in `target_files` as strictly read-only; and (3) enforce a per-file non-destructive diff ratchet on test files in `target_files` unless `allow_test_modification` is true.

#### Scenario: Out-of-scope or read-only write is rejected with BLOCKED_SCOPE_DENIED
- **WHEN** `allowed_write_globs` or `readonly_files` is active and the model invokes `write` or `edit` on a workspace path outside the allowlist or matching a read-only entry
- **THEN** the safety guard rejects the mutation with error code `BLOCKED_SCOPE_DENIED` without modifying the file on disk

#### Scenario: Existing test file outside target_files is strictly read-only
- **WHEN** a write-scope policy is active and the model attempts to modify an existing test file (e.g. `tests/foo.rs`, `test_bar.py`, `baz.test.ts`) that is not listed in `target_files`
- **THEN** the safety guard rejects the edit with `BLOCKED_SCOPE_DENIED` without modifying the file on disk

#### Scenario: Non-destructive diff ratchet blocks test tampering in target test files
- **WHEN** `allow_test_modification` is false and the model attempts an `edit` or `write` on a test file in `target_files` that deletes or alters an existing test body, lowers the file's assertion count, or introduces a skip/bypass marker (`#[ignore]`, `@pytest.mark.skip`, `@pytest.mark.xfail`, `.skip(`, `.only(`, `assert True`, bare `except: pass`, or `exit(0)`)
- **THEN** the safety guard rejects the mutation before disk commit with a structured anti-tampering error while still permitting purely additive new tests that preserve existing test bodies and assertion counts

#### Scenario: Explicit opt-in permits authorized test modifications
- **WHEN** `allow_test_modification` is set to true for a test file listed in `target_files`
- **THEN** the non-destructive test diff ratchet is bypassed for that file while workspace containment, read-before-write, and allowlist enforcement remain active

### Requirement: Structured Step-Executor CLI Contract and JSON Result Envelope
The `gorgon run` CLI SHALL accept `--step-file <path.json>` or `--plan-file <path>` to load an external step specification (`goal`, `steps`, `target_files`, `readonly_files`, `invariants`, `verify_cmd`, `max_turns`, `allow_test_modification`) and `--json-result` to emit a machine-readable JSON terminal envelope containing `status`, `plan_progress`, `touched_files`, `git_diff`, `verify_exit_code`, and `verify_stderr_tail`.

#### Scenario: Step file seeds ExternalLocked plan, scope guard, and post-run verification
- **WHEN** a caller invokes `gorgon run --step-file step.json --json-result` with a valid step specification and passing `verify_cmd`
- **THEN** the CLI seeds `PlanningPolicy::ExternalLocked` with `steps`, activates the 3-tier scope and test-ratchet guard from `target_files`/`readonly_files`/`allow_test_modification`, runs `verify_cmd` on completion, and emits a JSON envelope with `status: "DONE"`, accurate `plan_progress`, `touched_files`, `git_diff`, and `verify_exit_code: 0`

#### Scenario: Failing verification or blocked scope maps to typed terminal status
- **WHEN** `gorgon run --step-file step.json --json-result` finishes with a non-zero `verify_cmd` exit code, an unrecovered scope denial, turn exhaustion, or timeout
- **THEN** the CLI emits a JSON envelope with the corresponding terminal status (`BLOCKED_TEST_FAIL`, `BLOCKED_SCOPE_DENIED`, `BLOCKED_SPEC_MISMATCH`, `MAX_TURNS`, or `TIMEOUT`), populated `verify_exit_code` and `verify_stderr_tail`, and exits with a non-zero process status

### Requirement: Opt-In Backend-Agnostic Code-Graph Explore Tool
The agent runtime and CLI SHALL expose an opt-in `explore` read tool with a backend-neutral JSON schema (`query: string`, optional `max_files: integer`) that auto-enables when the workspace contains `spannercg.json` or `.spannercg/`, supports explicit enable/disable overrides via runtime config and CLI flags (`--explore` / `--no-explore`), and preserves the zero-LSP tool registry boundary.

#### Scenario: Auto-detection enables explore when code-graph metadata is present
- **WHEN** `AgentRuntime` initializes against a workspace containing `spannercg.json` or `.spannercg/` under the default auto mode
- **THEN** the runtime registers the `explore` tool descriptor in `<tools>` and schema validation with backend-neutral parameters (`query`, optional `max_files`) and zero Spanner-, MCP-, or LSP-specific identifiers

#### Scenario: Auto-detection omits explore when workspace has no code-graph metadata
- **WHEN** `AgentRuntime` initializes against a workspace without `spannercg.json` or `.spannercg/` under the default auto mode
- **THEN** the `explore` tool descriptor is omitted from `<tools>` and tool schema validation

#### Scenario: Explicit CLI and config flags override auto-detection
- **WHEN** a user invokes `gorgon run` or `gorgon repl` with `--explore` on an unindexed workspace or `--no-explore` on an indexed workspace
- **THEN** `--explore` registers the `explore` tool regardless of marker files and `--no-explore` suppresses it regardless of marker files

#### Scenario: Expanded tool registry enforces zero live LSP primitives
- **WHEN** the agent runtime assembles its full tool descriptor list including `explore` and `run_command`
- **THEN** zero descriptors contain `lsp`, `tsserver`, `tsc`, `diagnostic`, `vocabtrie`, or `completionmasker`

### Requirement: Bounded Code-Graph Subprocess Execution and Graceful Fallback
When `explore` is invoked against a subprocess code-graph backend, the runtime SHALL execute inside the workspace root with strict wall-clock timeout and UTF-8-safe output byte capping, and SHALL degrade gracefully with an actionable `grep`/`read` fallback hint whenever the backend is unavailable, times out, or errors.

#### Scenario: Subprocess runs contained in workspace root with bounded output
- **WHEN** the model calls `explore` with a valid `query` and the configured code-graph CLI emits verbatim symbol and source output exceeding `max_output_bytes`
- **THEN** the adapter executes the command with its working directory set to the workspace root, truncates the output cleanly on a UTF-8 character boundary within the byte cap, sets `truncated: true`, and returns the bounded payload

#### Scenario: Missing binary, timeout, or non-zero exit degrades gracefully without aborting the loop
- **WHEN** the configured code-graph binary is missing, exits non-zero, or exceeds its wall-clock timeout during an `explore` call
- **THEN** the runtime terminates any timed-out child process, returns a non-fatal fallback observation (`fallback: true`) containing an actionable hint directing the agent to use `grep`, `glob`, and `read`, and allows the ReAct loop to continue on the next turn

#### Scenario: Invalid explore arguments are rejected by schema validation
- **WHEN** the model invokes `explore` with a missing or empty `query` or an out-of-range `max_files` value
- **THEN** the dispatcher rejects the call with a structured schema/argument validation error without spawning a subprocess

### Requirement: Optional Hashline Stamping and Read-Before-Write Integration for Explore
When Hashline stamping is enabled for `explore`, the runtime SHALL stamp `{line_number}:{hash}| {text}` content anchors onto returned verbatim line-numbered source blocks and register workspace-contained returned files in the session read registry so the agent can perform a next-turn anchored `edit`.

#### Scenario: Explore stamps Hashline anchors and unlocks next-turn anchored edit
- **WHEN** `explore` returns verbatim line-numbered source lines for a workspace-contained file with Hashline stamping enabled, and the model invokes `edit` on that file in the following turn using the stamped `(line_number, hash)` anchors
- **THEN** the `explore` output contains `{line_number}:{hash}| {text}` prefixes matching `read` hashes, the file is registered in the session SHA-256 read registry, and the next-turn Hashline `edit` succeeds atomically without a redundant `read`

#### Scenario: External or non-existent paths in explore output are never registered for editing
- **WHEN** `explore` output references a file path outside the workspace root or a path that does not exist on disk
- **THEN** the runtime refuses to register that path in the session read registry and workspace containment remains enforced on any subsequent `edit`

### Requirement: Live 0.1.0 Multi-Turn Harness Benchmark Verification
The repository SHALL publish live, non-timed-out `gorgon benchmark` execution artifacts generated against frozen `0.1.0` quantized weights served via `gorgon-serve --engine burn` on macOS (Metal) and Linux (CUDA), with per-task JSONL records, `turns`/`tool_wall_s`/`failure_counts` telemetry, and `$0/hr` cloud pod teardown verification recorded in `results/` and `docs/benchmarks.md`.

#### Scenario: Live macOS Metal benchmark replaces timed-out harness artifact
- **WHEN** `gorgon benchmark --serve-url <url> --stage all` executes against `gorgon-serve --engine burn` loading `0.1.0` W4A16+KV8 weights on Apple Silicon Metal
- **THEN** `results/harness_benchmark.jsonl` and `results/harness_benchmark_macos_metal.json` record completed runs (`turns >= 1`, `status != "timed_out"`), per-task pass/fail verdicts, `tool_wall_s`, `failure_counts`, token totals, and wall-clock latency

#### Scenario: Live Linux CUDA benchmark completes with verified zero-cost teardown
- **WHEN** `gorgon benchmark --serve-url <url> --stage all` executes against `gorgon-serve --engine burn` on an ephemeral RunPod Linux CUDA host with `0.1.0` weights
- **THEN** `results/harness_benchmark_linux_cuda.json` and `results/harness_benchmark_linux_cuda.jsonl` are retrieved locally into `results/`, recorded in `docs/benchmarks.md`, and the RunPod pod is terminated with verified `Active pods (0)` (`$0/hr`)
