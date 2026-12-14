# training/rlvr-blast-radius-reward Specification

## Purpose

Wires the compiler-grounded `BlastRadiusVerifier` (`src/train/verifiers/repository_context.py`, #345) into `scripts/rlvr.py` under `--reward blast-radius` (#439) with a fail-fast `tsc`/`pyright` toolchain preflight before checkpoint load, GRPO group-advantage integration, and deterministic handling of empty predictions, out-of-repo file paths, and compiler timeouts.

## Requirements

### Requirement: CLI Reward Selection and Toolchain Preflight Before Checkpoint Load
`scripts/rlvr.py` SHALL accept `--reward blast-radius` (and optional `--blast-radius-toolchain {auto,tsc,pyright}` defaulting to `auto`, plus `--blast-radius-timeout-s` defaulting to `5.0`) and SHALL verify compiler toolchain availability via `resolve_blast_radius_toolchain` before initializing any hardware backend or loading `--init` weights.

#### Scenario: Missing toolchain exits nonzero before checkpoint load
- **WHEN** `scripts/rlvr.py --reward blast-radius` is invoked in an environment where neither `tsc` nor `pyright` is resolvable (or where the explicitly requested `--blast-radius-toolchain` tool is absent), even if `--init` points to a nonexistent checkpoint path
- **THEN** the process exits nonzero with a `SystemExit` error message explicitly naming the missing tool (`tsc` and/or `pyright`) without attempting to load any backend or checkpoint weights

#### Scenario: Explicit toolchain flag checks the named compiler
- **WHEN** `--blast-radius-toolchain tsc` or `--blast-radius-toolchain pyright` is passed and that specific tool is unavailable
- **THEN** `resolve_blast_radius_toolchain` returns `None` and `scripts/rlvr.py` exits nonzero before checkpoint load with a message naming that specific tool

### Requirement: GRPO Reward Scoring Path via BlastRadiusVerifier
When `--reward blast-radius` is selected, `scripts/rlvr.py` SHALL instantiate `BlastRadiusVerifier` (respecting `--fail-fast`, `--blast-radius-toolchain`, and `--blast-radius-timeout-s`), forward blast-radius problem fields (`repo`, `mutated_file`, `mutated_content`, `ground_truth`) from each JSONL problem record into the verifier call, score rollouts via `score_rollouts`, and feed the resulting precision/recall-derived rewards into `group_advantages` and the GRPO step.

#### Scenario: Correct and incorrect predictions produce precision/recall-derived rewards and signed GRPO advantages
- **WHEN** a fixture repository with a mutated function signature is scored through `BlastRadiusVerifier` and `score_rollouts` for an exact call-site prediction, a partial prediction with an extra false-positive site, and an incorrect prediction
- **THEN** the exact prediction receives reward `1.0` (`precision=1.0, recall=1.0`), the partial prediction receives `0.0 < reward < 1.0` equal to its F1 score, the incorrect prediction receives `0.0`, and `group_advantages([rewards])` assigns positive advantage to the exact prediction and negative advantage to the incorrect prediction

#### Scenario: Omitted JSONL `answer` field falls through to mutated-repo diagnostics
- **WHEN** a blast-radius JSONL problem record omits `"answer"` (causing `scripts/rlvr.py` to pass `reference=""`) and provides `repo`, `mutated_file`, and `mutated_content`
- **THEN** `BlastRadiusVerifier.evaluate` ignores the blank `reference=""` string and computes ground-truth diagnostics from `(repo, mutated_file, mutated_content)`

#### Scenario: Telemetry records blast-radius verifier statistics
- **WHEN** `scripts/rlvr.py --reward blast-radius` completes a GRPO training run
- **THEN** `telemetry.json` records `verifier == "blast_radius"`, sample counts, precision/recall/F1 averages, and standard `grpo` metrics

### Requirement: Edge-Case Resilience During RLVR Rollout Scoring
`BlastRadiusVerifier` SHALL handle malformed, empty, out-of-repo, and timed-out evaluations deterministically without raising unhandled exceptions that abort GRPO training.

#### Scenario: Empty prediction list yields zero reward without exception
- **WHEN** a model completion contains a valid but empty prediction list (such as `"[]"` or `'{"call_sites": []}'`) against a fixture repo with one or more broken call-sites
- **THEN** `BlastRadiusVerifier.reward` returns `0.0` with no exception raised

#### Scenario: Prediction naming a file outside the fixture repo does not escape or crash
- **WHEN** a model completion predicts paths outside the fixture repository (such as `"../outside.ts:5"`, `"/etc/passwd:1"`, or `"nonexistent/ghost.ts:12"`)
- **THEN** no filesystem access occurs outside the fixture repo, no exception is raised, a purely out-of-repo prediction receives reward `0.0`, and mixing an out-of-repo prediction with a valid match lowers precision and F1

#### Scenario: Toolchain timeout on mutated interface is handled gracefully
- **WHEN** the compiler subprocess raises `subprocess.TimeoutExpired` inside `run_compiler_diagnostics` on a mutated interface
- **THEN** `run_compiler_diagnostics` catches the timeout and falls back deterministically to `inprocess_blast_radius_diagnostics` without raising an exception
- **AND** if a custom oracle passed to `BlastRadiusVerifier` raises `subprocess.TimeoutExpired` or `TimeoutError`, `BlastRadiusVerifier.evaluate` catches it, increments timeout telemetry, and returns `reward == 0.0` with `timed_out == True`
