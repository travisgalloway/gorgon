## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: End-to-End Dual-Backend Integration (`gorgon-serve` and Stateful Server)
The agent runtime SHALL execute full multi-turn ReAct coding tasks (file `read`, `write`, `edit`, `glob`, `grep`, sandboxed `run_command`, `update_plan`, context compaction, safety gates, and rewind) end-to-end against BOTH `gorgon-serve` (OpenAI `/v1/chat/completions` with turn-boundary prefix caching and structured `delta.tool_calls`) and `src/serve/server.py` (5-endpoint stateful `snapshot`/`rewind`), verified by cross-platform Rust integration tests on Linux, macOS, and Windows.

#### Scenario: Multi-turn ReAct task succeeds end-to-end against live `gorgon-serve` router
- **WHEN** `gorgon-agent` connects via `OpenAiBackend` to an in-process `gorgon-serve` HTTP/SSE router serving `/v1/chat/completions` with structured `delta.tool_calls` and turn-boundary prefix caching
- **THEN** the agent executes `read`, `write`/`edit`, and verification steps across multiple turns, reuses server-side prefix cache across turns, preserves SHA-256 read-before-write safety, and completes the workspace edit cleanly

#### Scenario: Multi-turn ReAct task with snapshot/rewind succeeds end-to-end against stateful server
- **WHEN** `gorgon-agent` connects via `StatefulBackend` to a loopback server implementing `src/serve/server.py`'s 5-endpoint contract (`info`, `sessions`, `stream`, `snapshot`, `rewind`, `delete`)
- **THEN** the agent snapshots turn boundaries, recovers from a failed tool call via `POST /v1/sessions/{id}/rewind`, completes the workspace modification, and deletes the session cleanly on exit
