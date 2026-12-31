## ADDED Requirements

### Requirement: Adaptive N=1 to N=N Test-Time Scaling Escalation
The `S*` `TtsOrchestrator` and `gorgon run` CLI SHALL support an opt-in adaptive escalation mode (`adaptive_escalate` / `--tts-adaptive`). When enabled with `candidates > 1`, the orchestrator SHALL run Candidate 0 first with `max_debug_rounds` against `public_test_cmd`, accept immediately if it passes verification and anti-tamper checks cleanly, and escalate to the remaining `N - 1` candidates only on failure within `per_task_timeout`.

#### Scenario: Adaptive fast-path accepts passing Candidate 0 without escalation
- **WHEN** `adaptive_escalate` is true with `candidates = 4` and Candidate 0 passes `public_test_cmd` cleanly (with no scope or anti-tamper violations) within `max_debug_rounds`
- **THEN** the orchestrator applies Candidate 0's patch immediately without cloning workspaces for candidates `1..N`, without synthesizing distinguishing tests, and without invoking the critic, and records `escalated: false` and `candidates_executed: 1`

#### Scenario: Adaptive escalation spawns remaining N-1 candidates on Candidate 0 failure
- **WHEN** `adaptive_escalate` is true with `candidates = 4` and Candidate 0 fails `public_test_cmd` after exhausting `max_debug_rounds`
- **THEN** the orchestrator spawns the remaining `N - 1` isolated candidates under the remaining `per_task_timeout` budget, executes pairwise distinguishing tests and critic tie-breaking across passing survivors, applies the winning patch, and records `escalated: true` and `candidates_executed: 4`

#### Scenario: Adaptive mode does not early-accept if Candidate 0 fails anti-tamper or verification checks
- **WHEN** `adaptive_escalate` is true with `candidates = 4` and Candidate 0 either has no passing `public_test_cmd` verdict or triggers a scope/anti-tamper guard rejection
- **THEN** the orchestrator does not short-circuit on Candidate 0 and escalates to the remaining `N - 1` candidates (or returns a non-passing result if the timeout budget is already exhausted)

## MODIFIED Requirements

### Requirement: Structured `S*` Telemetry Logging and Resource Caps
Every `S*` run SHALL emit structured `TtsTelemetry` (candidate count, `escalated`, `candidates_executed`, `debug_rounds_used`, per-candidate debug rounds, public test verdicts, distinguishing-test pass matrix, critic scores, critic fallback flag, selected candidate index, total prompt/completion/aggregate tokens, wall-clock latency, and enforced caps) in the run result and optional JSONL transcript, and SHALL terminate cleanly when the per-task wall-clock timeout cap is reached.

#### Scenario: Structured TTS telemetry captures full selection audit trail
- **WHEN** an `S*` run completes with `N = 4` candidates and `2` max debug rounds
- **THEN** the returned `TtsRunResult` and JSONL transcript contain `candidate_count: 4`, `escalated`, `candidates_executed`, `debug_rounds_used`, per-candidate round counts, `distinguishing_pass_matrix`, `critic_scores`, `selected_candidate_index`, token totals, and wall-clock latency
