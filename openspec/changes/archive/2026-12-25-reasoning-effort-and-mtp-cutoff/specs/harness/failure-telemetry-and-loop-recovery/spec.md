# Delta Specification: harness/failure-telemetry-and-loop-recovery

## ADDED Requirements

### Requirement: Identical Tool-Result Anti-Spin Wrap-Up
The agent runtime's anti-spin circuit breaker SHALL track consecutive identical `(tool, args, result)` tuples using canonicalized JSON serialization, emitting a redirection warning at `3` consecutive identical tuples and triggering a forced final-answer wrap-up turn at `5` consecutive identical tuples without executing any further tool calls.

#### Scenario: Three identical `(tool, args, result)` calls emit a redirection warning
- **WHEN** the agent invokes the same tool with canonical-identical arguments and receives the same canonical result `3` consecutive times
- **THEN** the circuit breaker injects a redirection warning into the observation and records `SpinLoopRedirect` telemetry

#### Scenario: Five identical `(tool, args, result)` calls force a final-answer wrap-up turn
- **WHEN** the agent invokes the same tool with canonical-identical arguments and receives the same canonical result `5` consecutive times
- **THEN** the runtime stops executing further tool calls, injects a forced wrap-up instruction, invokes the model for one final-answer turn (ignoring any tool calls emitted in that wrap-up turn), records loop telemetry, and returns the wrap-up response cleanly
