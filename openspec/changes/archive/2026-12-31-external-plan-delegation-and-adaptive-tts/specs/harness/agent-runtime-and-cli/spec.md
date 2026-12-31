## MODIFIED Requirements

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

## ADDED Requirements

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
