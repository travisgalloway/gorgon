## Purpose

S* execution-grounded test-time scaling in gorgon-agent with parallel prefix-reusing candidate sampling, bounded iterative debugging, pairwise distinguishing tests, MODEL-11 critic scoring with fallback, and atomic winning-patch application.

## Requirements

### Requirement: Configurable `S*` Test-Time Scaling Mode with Single-Shot Default
The agent runtime and CLI SHALL expose a configurable `S*` execution-grounded test-time scaling mode (`--tts-candidates N`, default `1` / disabled for single-shot parity; `N = 4..8` recommended for `S*`) with strict, validated upper bounds on candidate count, iterative debug rounds, and per-task wall-clock timeout.

#### Scenario: Default single-shot mode (`N = 1`) preserves existing runtime behavior
- **WHEN** a caller runs `gorgon-agent` or `gorgon-cli` without `--tts-candidates` or with `--tts-candidates 1`
- **THEN** the runtime executes the standard single-shot ReAct loop directly without candidate cloning, distinguishing-test synthesis, or critic overhead

#### Scenario: Out-of-bounds TTS caps are rejected before execution
- **WHEN** a caller specifies `--tts-candidates 0`, a candidate count exceeding the configured `max_candidates` cap, or `--tts-debug-rounds` exceeding the configured round cap
- **THEN** the configuration validator rejects the request with a typed `InvalidConfig` error before spawning candidates or network requests

### Requirement: Prefix-Reusing Parallel Candidate Sampling in Isolated Workspaces
When `S*` mode is enabled (`N > 1`), the orchestrator SHALL sample `N` solution candidates in isolated temporary workspace copies so parallel candidates never interfere with each other or mutate the user's workspace prior to final selection, while reusing cached prompt/turn prefix state (`StateSnapshot`/`rewind` on stateful servers or shared prompt prefixes hitting `gorgon-serve`'s `PrefixStateCache` on OpenAI-compatible servers).

#### Scenario: Parallel candidates operate in isolated workspaces and apply only the winning patch
- **WHEN** `S*` samples `N = 4` candidates for a workspace task where 2 candidates introduce broken edits and 1 candidate produces a clean passing fix
- **THEN** each candidate edits only its isolated workspace clone, the original workspace remains unmodified during exploration, and only the winning candidate's verified patch is applied atomically to the target workspace

#### Scenario: Prefix state is reused across candidates on both stateful and `gorgon-serve` backends
- **WHEN** `S*` executes against a stateful backend supporting `snapshot`/`rewind` or against `gorgon-serve`'s prefix-cached `/v1/chat/completions`
- **THEN** stateful candidates snapshot the shared base prompt turn and rewind before branching, while `gorgon-serve` candidates share an identical rendered prompt prefix to maximize prefix-cache hits

### Requirement: Bounded Compiler/Test-Guided Iterative Debugging Rounds
For each candidate, the `S*` orchestrator SHALL execute public verification/test commands via `gorgon-tools` sandboxes and run up to `2–3` bounded iterative debugging rounds feeding compiler/test diagnostics back to the candidate until public tests pass or the candidate's round or timeout cap is reached.

#### Scenario: Candidate failing initial test pass recovers within bounded debug rounds
- **WHEN** a candidate fails the public verification command on round 0 with compiler or assertion diagnostics, and fixes the defect on debug round 1
- **THEN** the orchestrator marks the candidate as passing public tests after 1 debug round, stops further debug rounds for that candidate, and records the round count in telemetry

#### Scenario: Candidate failing every debug round stops strictly at the round cap
- **WHEN** a candidate fails public tests on every round with `max_debug_rounds = 2`
- **THEN** the orchestrator executes at most 2 repair rounds and never exceeds the configured round cap or per-task timeout

### Requirement: Pairwise Distinguishing Test Synthesis and Execution Pass Matrix
When two or more surviving candidates pass public tests with distinct patches, the `S*` orchestrator SHALL synthesize pairwise distinguishing test cases targeting behavioral differences between survivors, execute each distinguishing test across surviving candidates in their isolated sandboxes, and record the resulting `candidates × distinguishing_tests` boolean pass matrix.

#### Scenario: Distinguishing tests separate a buggy shortcut from a general fix
- **WHEN** Candidate A and Candidate B both pass the public test suite with distinct patches, and a synthesized distinguishing edge-case test passes on Candidate B but fails on Candidate A
- **THEN** the orchestrator records the pass matrix `[[false], [true]]` and ranks Candidate B ahead of Candidate A

### Requirement: `MODEL-11` Auxiliary Critic Scoring (`SERVE-6`) with Graceful Fallback
The `S*` selector SHALL combine public test verdicts, distinguishing-test pass matrix scores, and optional `MODEL-11` auxiliary critic (`SERVE-6`) scores via an async critic interface, and SHALL fall back gracefully to execution-grounded deterministic ranking whenever critic scores are unconfigured, unavailable, or time out.

#### Scenario: Critic scores break ties among execution-equivalent surviving candidates
- **WHEN** two surviving candidates pass all public and distinguishing tests and the `MODEL-11` critic returns `0.62` for Candidate A and `0.91` for Candidate B
- **THEN** the selector picks Candidate B and records both critic scores with `critic_fallback_used: false`

#### Scenario: Unavailable critic falls back cleanly without failing selection
- **WHEN** no critic endpoint is configured or the critic endpoint returns an error or times out
- **THEN** the selector sets `critic_fallback_used: true`, selects the best candidate using execution-grounded ranking (public pass, distinguishing-test pass count, clean diff tie-breaker), and completes without error

### Requirement: Structured `S*` Telemetry Logging and Resource Caps
Every `S*` run SHALL emit structured `TtsTelemetry` (candidate count, per-candidate debug rounds, public test verdicts, distinguishing-test pass matrix, critic scores, critic fallback flag, selected candidate index, total prompt/completion/aggregate tokens, wall-clock latency, and enforced caps) in the run result and optional JSONL transcript, and SHALL terminate cleanly when the per-task wall-clock timeout cap is reached.

#### Scenario: Structured TTS telemetry captures full selection audit trail
- **WHEN** an `S*` run completes with `N = 4` candidates and `2` max debug rounds
- **THEN** the returned `TtsRunResult` and JSONL transcript contain `candidate_count: 4`, per-candidate round counts, `distinguishing_pass_matrix`, `critic_scores`, `selected_candidate_index`, token totals, and wall-clock latency
