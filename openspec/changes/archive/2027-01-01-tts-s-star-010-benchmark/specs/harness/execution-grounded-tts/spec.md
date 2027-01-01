## ADDED Requirements

### Requirement: Headless Benchmark S* Test-Time Scaling Integration and 0.1.0 Baseline
`gorgon benchmark` (`harness/crates/gorgon-cli`) and `run_benchmark` (`harness/crates/gorgon-agent`) SHALL accept `S*` test-time scaling flags (`--tts-candidates`, `--tts-debug-rounds`, `--tts-timeout-secs`, `--tts-test-cmd`, `--tts-critic-url`, `--tts-adaptive`), validate TTS configuration before executing tasks, invoke `TtsOrchestrator` when `candidates > 1`, attach per-task `TtsTelemetry` to `TaskExecutionResult`, and record live `0.1.0` `N=1` vs `N=4` benchmark results in `results/` and `docs/benchmarks.md`.

#### Scenario: Single-shot benchmark preserves existing behavior without TTS overhead
- **WHEN** `gorgon benchmark --stage mvp` runs with default `--tts-candidates 1`
- **THEN** `run_benchmark` executes `AgentRuntime` directly per task without candidate cloning and emits `tts: None` (omitted from JSON) in `TaskExecutionResult`

#### Scenario: Multi-candidate S* benchmark runs parallel candidates and records TTS telemetry
- **WHEN** `gorgon benchmark --stage mvp --tts-candidates 4` runs against a model backend (scripted or live `gorgon-serve --engine burn`)
- **THEN** `run_benchmark` executes `TtsOrchestrator` per task, applies the selected winning patch to the task workspace before verification, aggregates prompt/completion/total tokens from `TtsTelemetry`, and records per-task `tts` telemetry (`candidate_count`, `candidates_executed`, `selected_candidate_index`, `total_tokens`, `total_wall_s`) in the benchmark JSON summary

#### Scenario: Invalid TTS flags on benchmark fail fast before task execution
- **WHEN** a caller invokes `gorgon benchmark --tts-candidates 0` or `--tts-candidates` exceeding `max_candidates`
- **THEN** `run_benchmark` returns `AgentError::InvalidConfig` immediately before creating task workspaces or issuing backend requests
