## Purpose

Structured harness failure-mode telemetry, periodic oscillation detection and debounce recovery, schema-validated tool dispatch, and bounded timeout recovery across 100-trial stability runs.

## Requirements

### Requirement: Structured Harness Failure-Mode Telemetry
The agent runtime and benchmark runner SHALL classify, count, and persist every harness failure and recovery event using a typed failure-mode taxonomy (timeouts, schema divergence, tool-call parse failures, edit mismatches, safety violations, spin/oscillation loops, and backend HTTP errors) in per-turn records, aggregate telemetry, benchmark summaries, and JSONL transcripts.

#### Scenario: Distinct failure modes are classified and aggregated in telemetry
- **WHEN** an agent run encounters a malformed `<tool_call>`, a missing-argument schema divergence, an `edit` text-mismatch error, and a read-before-write rejection before completing
- **THEN** each event is recorded with its typed failure mode in turn observations and reflected accurately in `TrajectoryTelemetry.failure_counts` and JSONL transcript output

### Requirement: Periodic Oscillation Detection and Retry Debounce/Settling
The agent runtime's loop guard SHALL detect both consecutive identical tool calls and periodic multi-step oscillation loops (e.g., 2-cycle `A -> B -> A -> B` or 3-cycle `A -> B -> C -> A -> B -> C` patterns) using canonicalized tool arguments, apply debounce/settling redirection warnings before terminating stalled loops, and never invoke live LSP primitives.

#### Scenario: Alternating two-step oscillation loop triggers redirection and early termination
- **WHEN** a model repeatedly alternates between two identical tool calls (`A`, `B`, `A`, `B`, ...) that fail to make progress
- **THEN** the loop guard detects the periodic cycle, emits a structured oscillation redirection warning (`oscillation_loop_detected`) on the debounce threshold, and terminates cleanly with `CircuitBreakerTerminated` if the oscillation persists past the termination threshold

#### Scenario: Non-repeating progress resets oscillation and debounce state
- **WHEN** the model breaks out of a repeated or oscillating error sequence with a distinct succeeding tool call
- **THEN** the loop guard resets consecutive repeat and oscillation counters so normal execution continues unimpeded

### Requirement: Schema-Validated Tool Dispatch and Edit Recovery Envelopes
The workspace tool dispatcher SHALL validate every tool invocation against declared tool JSON schemas before execution, returning structured recovery envelopes (`is_error`, `error_code`, `missing_parameters`, `expected_parameters`, `hint`) on schema divergence, and SHALL return structured diagnostic recovery hints on `edit` zero-match or ambiguous multi-match failures.

#### Scenario: Missing or wrongly typed tool arguments return structured schema recovery envelope
- **WHEN** the model calls `edit` without `new_text` or passes non-object arguments
- **THEN** the dispatcher records `tool_schema_divergence` and returns a structured JSON envelope listing `missing_parameters`, `expected_parameters`, and a corrective `hint` without executing the tool

#### Scenario: Edit zero-match or multi-match returns actionable recovery hint
- **WHEN** the model invokes `edit` with `old_text` that matches 0 times or >1 times (with `replace_all: false`)
- **THEN** the dispatcher records `edit_match_failure` and returns a structured envelope identifying the mismatch kind and recovery guidance (`re-read file` or set `replace_all: true`) without modifying the file

### Requirement: Bounded Timeout Recovery and 100-Trial Crash-Free Stability Gate
The agent runtime and benchmark runner SHALL enforce bounded per-turn generation timeouts, per-tool execution timeouts, and per-run wall-clock timeouts (terminating cleanly with `RunStatus::TimedOut`), isolate per-trial backend/tool failures during multi-trial benchmark runs, always close remote sessions and reap worker processes, and pass a deterministic 100-consecutive-trial chaos stress test with zero unhandled crashes or stalled workers.

#### Scenario: Per-turn or per-run timeout terminates cleanly and closes backend session
- **WHEN** a model backend stalls past the configured per-turn or per-run timeout
- **THEN** the runtime aborts the stalled call, records `stall_timeout` / `stream_timeout`, returns `RunStatus::TimedOut` with a descriptive `failure_reason`, and guarantees `backend.close()` cleanup

#### Scenario: 100 consecutive chaos trials complete without unhandled crashes or leaked workers
- **WHEN** the benchmark runner executes 100 consecutive trials containing injected stream stalls, malformed `<tool_call>` JSON, schema divergence, edit mismatches, oscillation loops, and command timeouts
- **THEN** all 100 trials reach a terminal status with zero panics, zero hung futures, zero leaked sessions or child processes, and complete structured failure-mode telemetry

### Requirement: Identical Tool-Result Anti-Spin Wrap-Up
The agent runtime's anti-spin circuit breaker SHALL track consecutive identical `(tool, args, result)` tuples using canonicalized JSON serialization, emitting a redirection warning at `3` consecutive identical tuples and triggering a forced final-answer wrap-up turn at `5` consecutive identical tuples without executing any further tool calls.

#### Scenario: Three identical `(tool, args, result)` calls emit a redirection warning
- **WHEN** the agent invokes the same tool with canonical-identical arguments and receives the same canonical result `3` consecutive times
- **THEN** the circuit breaker injects a redirection warning into the observation and records `SpinLoopRedirect` telemetry

#### Scenario: Five identical `(tool, args, result)` calls force a final-answer wrap-up turn
- **WHEN** the agent invokes the same tool with canonical-identical arguments and receives the same canonical result `5` consecutive times
- **THEN** the runtime stops executing further tool calls, injects a forced wrap-up instruction, invokes the model for one final-answer turn (ignoring any tool calls emitted in that wrap-up turn), records loop telemetry, and returns the wrap-up response cleanly
