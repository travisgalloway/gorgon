# Delta Specification: harness/agent-runtime-and-cli

## ADDED Requirements

### Requirement: Reasoning Effort CLI Flag and Interactive REPL Control
The `gorgon` CLI and `gorgon-agent` runtime SHALL support configuring `reasoning_effort` (`none | low | medium | high | xhigh`) via `--effort` on `gorgon run` and `gorgon repl`, via `/effort [level]` inside the interactive REPL, and SHALL forward the active `reasoning_effort` to `gorgon-serve` / OpenAI-compatible backends.

#### Scenario: `--effort` forwards `reasoning_effort` to `gorgon-serve`
- **WHEN** `gorgon run --serve-url <url> --effort low --prompt "..."` is executed
- **THEN** `gorgon-agent` passes `reasoning_effort = Some("low")` in `GenerationOptions` and `gorgon-client` includes `"reasoning_effort": "low"` in the `/v1/chat/completions` request JSON

#### Scenario: `/effort` updates active effort in interactive REPL
- **WHEN** a user enters `/effort high` (or `/effort none`) in `gorgon repl`
- **THEN** the REPL updates the active session's `reasoning_effort` without restarting and confirms the new effort level on stdout; entering `/effort` with no argument displays the current level, and an invalid level prints an error without exiting the REPL
