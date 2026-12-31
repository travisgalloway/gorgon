# Design

## Context

See `proposal.md` for motivation and GitHub issue references (`#600`, `#601`).

Current state in `harness/`:
- `harness/crates/gorgon-agent/src/planning.rs` defines `PlanningPolicy::{SubFrontier, Frontier, Adaptive, None}` and `PlanManager`, which renders `{PLAN}` out-of-history, handles `update_plan` tool calls, and gates completion under `Frontier`.
- `harness/crates/gorgon-agent/src/safety.rs` enforces `WorkspaceRoot` containment and `FileReadRegistry` SHA-256 read-before-write freshness. `globset = "0.4"` is already declared in `harness/Cargo.toml` workspace dependencies but not yet enabled in `gorgon-agent/Cargo.toml`.
- `harness/crates/gorgon-agent/src/runtime.rs` dispatches `read`, `write`, `edit`, `glob`, `grep`, `update_plan`, and optional `run_command` through `WorkspaceToolDispatcher`. Note that `edit` supports both `old_text`/`new_text` and Hashline `edits` (`LineEdit`).
- `harness/crates/gorgon-agent/src/tts.rs` implements `TtsOrchestrator` (`run_parallel` and `run_stateful`), which unconditionally runs all `N` candidates when `candidates > 1`.
- `harness/crates/gorgon-cli/src/main.rs` exposes `gorgon run`, `gorgon repl`, and `gorgon benchmark`, printing only `result.final_response` on `gorgon run`.

Hard constraints:
- Cross-platform Rust (`#![forbid(unsafe_code)]`, Linux, macOS, Windows).
- Zero live LSP primitives (`tsserver`, `tsc`, `diagnostics`, `VocabTrie`, `CompletionMasker`) anywhere in `harness/`.

## Goals / Non-Goals

**Goals:**
- Provide a deterministic, zero-LSP delegation contract (`ExternalLocked` plan + 3-tier scope/anti-tamper guard + `--step-file`/`--json-result` CLI envelope) so external orchestrators can safely delegate bounded implementation steps to Gorgon.
- Add adaptive `N=1 -> N=N` escalation to `TtsOrchestrator` (`run_parallel` and `run_stateful`) so easy tasks finish at `1x` latency while hard tasks seamlessly escalate within the shared `per_task_timeout`.
- Keep all new fields backwards-compatible via `Default` and `#[serde(default)]` so existing callers and tests remain unaffected.

**Non-Goals:**
- Introducing tree-sitter or external language-server parsers for test-ratchet analysis.
- Altering `gorgon-serve` wire contracts or Python training/RLVR code.

## Architecture & Control Flow

### 1. External Plan Delegation & 3-Tier Safety Guard (`#600`)

```mermaid
flowchart TD
    CLI["gorgon run --step-file step.json --json-result"] --> Parse["Load StepSpec JSON / Plan file"]
    Parse --> Seed["Seed PlanManager(ExternalLocked) + ScopePolicy"]
    Seed --> Loop["AgentRuntime / TtsOrchestrator"]
    Loop --> ToolCall{"Tool call?"}
    ToolCall -->|update_plan| PlanCheck{"plan/steps present?"}
    PlanCheck -->|Yes| RejectPlan["Error: plan structure locked"]
    PlanCheck -->|No| CheckOff["Update existing step index + check exit gate"]
    ToolCall -->|write / edit| Tier1{"Tier 1: Workspace containment + allowed_write_globs + !readonly_files"}
    Tier1 -->|Denied| ScopeErr["BLOCKED_SCOPE_DENIED"]
    Tier1 -->|Allowed| Tier2{"Tier 2: Is existing test file NOT in target_files?"}
    Tier2 -->|Yes| ScopeErr
    Tier2 -->|No| Tier3{"Tier 3: Test file in target_files & !allow_test_modification?"}
    Tier3 -->|Yes| Ratchet["Preview candidate bytes -> Non-destructive test diff ratchet"]
    Ratchet -->|Tamper detected| TamperErr["BLOCKED_SCOPE_DENIED / test_tamper_rejected"]
    Ratchet -->|Clean| Commit["Atomic write/edit + update FileReadRegistry"]
    Tier3 -->|No| Commit
    Loop --> Verify["Run verify_cmd (if configured) + collect git_diff & touched_files"]
    Verify --> Envelope["Emit StepResultEnvelope JSON (--json-result)"]
```

### 2. Adaptive `N=1 -> N=N` Escalation (`#601`)

```mermaid
sequenceDiagram
    participant Caller as gorgon-cli / Caller
    participant TTS as TtsOrchestrator
    participant C0 as Candidate 0 (Isolated)
    participant Rest as Candidates 1..N-1 (Isolated)
    participant Sel as Distinguishing + Critic

    Caller->>TTS: run_parallel / run_stateful (adaptive_escalate=true, N=4)
    TTS->>C0: Clone 1 workspace + run + up to max_debug_rounds(verify_cmd)
    alt Candidate 0 passes verify_cmd & anti-tamper clean
        C0-->>TTS: public_passed=true
        TTS->>Caller: Apply C0 patch immediately (escalated=false, candidates_executed=1)
    else Candidate 0 fails verify_cmd (or anti-tamper)
        C0-->>TTS: public_passed=false
        TTS->>Rest: Spawn N-1 isolated clones within remaining per_task_timeout
        Rest-->>TTS: Evaluated candidates 1..N-1
        TTS->>Sel: Pairwise distinguishing tests + MODEL-11 critic tie-break
        Sel-->>TTS: Winning candidate index
        TTS->>Caller: Apply winner patch (escalated=true, candidates_executed=N)
    end
```

## Decisions

### Decision 1: `PlanningPolicy::ExternalLocked` behavior (`harness/crates/gorgon-agent/src/planning.rs`)
- Add `ExternalLocked` variant to `PlanningPolicy` with `parse("external_locked" | "external-locked")` and `as_str() -> "external_locked"`.
- `resolve_planning_policy` returns `ExternalLocked` unchanged (never overridden by model size/name).
- Add `PlanManager::with_external_steps(steps: &[String]) -> Self` and `PlanManager::with_external_markdown(md: &str) -> Self` constructors that set `policy = PlanningPolicy::ExternalLocked`, `enforce_turn1_plan = false`, `exit_gate_enabled = true`, and populate `self.items`.
- In `execute_update_plan`: when `self.effective_policy() == PlanningPolicy::ExternalLocked`, reject any payload containing `"plan"` or `"steps"` keys with `{"status": "error", "is_error": true, "error_code": "plan_locked", "error": "external plan is locked; only step check-offs on existing indices are permitted"}`. Permit `"step"`/`"step_index"`/`"completed"`/`"status"` and `"updates"` on existing indices.
- In `should_exit_gate_terminate` and `check_premature_abort`: treat `ExternalLocked` identically to `Frontier` for completion exit-gating and incomplete-step blocking (never prompting for Turn-1 plan creation).
- **Alternative considered**: Adding a separate `locked: bool` flag on `PlanManager` while keeping `PlanningPolicy::Frontier`. Rejected because issue `#600` explicitly specifies `PlanningPolicy::ExternalLocked` so CLI `--planning external_locked` and serialization reflect the mode cleanly.

### Decision 2: 3-Tier Deterministic Scope & Anti-Tampering Guard (`harness/crates/gorgon-agent/src/safety.rs`)
- Add `globset.workspace = true` to `harness/crates/gorgon-agent/Cargo.toml`.
- Define `WriteScopePolicy` (serializable config on `AgentConfig`) and compiled `WriteScopeGuard`:
  - `allowed_write_globs: Vec<String>`: glob patterns matched against workspace-relative POSIX paths (normalized via `/` on all OSes including Windows). Empty when no scope restriction is active (preserving default unrestricted workspace containment).
  - `target_files: Vec<String>`: explicit target file paths/globs from `--step-file`. When `target_files` is non-empty and `allowed_write_globs` is empty, `target_files` serves as the effective write allowlist.
  - `readonly_files: Vec<String>`: paths/globs that are always denied for `write`/`edit`, taking precedence over `allowed_write_globs`.
  - `allow_test_modification: bool` (default `false`).
- **Tier 1 (Allowlist & Readonly)**: Check `readonly_files` first (deny -> `BLOCKED_SCOPE_DENIED`), then if an allowlist is configured, require match against compiled `GlobSet` (deny -> `BLOCKED_SCOPE_DENIED`).
- **Tier 2 (Existing Test File Lock)**: Classify whether a path is a test file via deterministic cross-language path heuristics (`tests/**`, `**/tests/**`, `**/*_test.rs`, `**/test_*.py`, `**/*_test.py`, `**/*.test.{ts,tsx,js,jsx}`, `**/*.spec.{ts,tsx,js,jsx}`, `**/__tests__/**`). If the file already exists on disk AND is a test file AND does not match `target_files`, reject with `BLOCKED_SCOPE_DENIED`.
- **Tier 3 (Pre-Disk Non-Destructive Test Diff Ratchet)**: When a mutation targets an existing test file in `target_files` and `!allow_test_modification`:
  - Compute the proposed post-edit content *in memory* before touching disk:
    - For `write`: proposed content is `req.content`.
    - For `edit`: compute the proposed content using a dry-run preview helper (or apply against a temporary in-memory string using the same exact/fuzzy/hashline logic before committing via `gorgon-tools`). To avoid duplicating `gorgon-tools`'s edit logic, add a pure helper `preview_edit_content(original: &str, req: &EditRequest) -> Result<String, ToolError>` in `gorgon-tools` (or run `check_test_ratchet(before, after)` before writing in `exec_edit` and `exec_write`).
  - `check_test_ratchet(rel_path: &str, before: &str, after: &str) -> Result<(), ScopeViolation>` checks:
    1. **Existing test body preservation**: Extract existing test blocks/signatures (`#[test]`, `#[tokio::test]`, `def test_*`, `async def test_*`, `it(`, `test(`) and their contiguous bodies from `before` and verify each existing test block still appears unchanged in `after` (allowing appended new tests or new imports/helpers outside existing test bodies).
    2. **Non-decreasing assertion count**: Count assertion tokens (`assert!`, `assert_eq!`, `assert_ne!`, `assert `, `assert(`, `self.assert`, `expect(`) in `before` vs `after`; reject if `after_count < before_count`.
    3. **Skip/bypass marker prohibition**: Reject if `after` introduces a higher count than `before` of any forbidden marker (`#[ignore]`, `@pytest.mark.skip`, `@pytest.mark.xfail`, `.skip(`, `.only(`, `assert True`, bare `except:` followed by `pass`, `exit(0)` / `sys.exit(0)` / `process.exit(0)`).
  - Track `scope_denied_count` and `test_tamper_denied_count` in `WorkspaceToolDispatcher` / `AgentRunResult` (or `TrajectoryTelemetry`) so both CLI envelope status mapping and `TtsOrchestrator` adaptive fast-path can inspect whether anti-tamper/scope rejections occurred.
- **Alternative considered**: Post-hoc `git diff` check after writing to disk and reverting on failure. Rejected because the requirement mandates rejecting edits *before disk commit* so invalid test mutations never hit the filesystem.

### Decision 3: Structured CLI Step-Executor Envelope (`harness/crates/gorgon-cli/src/main.rs`)
- Define `StepSpec` (loaded from `--step-file <path.json>` or `--plan-file <path>`):
  - If `--step-file` is passed, deserialize JSON with fields: `goal: String`, `steps: Vec<String>`, `target_files: Vec<String>`, `readonly_files: Vec<String>`, `invariants: Vec<String>`, `verify_cmd: Option<Vec<String>>` (also accepting a single string split by whitespace via custom serde or `VerifyCmd` untagged enum for ergonomic authoring), `max_turns: Option<usize>`, `allow_test_modification: bool`.
  - If `--plan-file` is passed, parse a markdown checklist file (or JSON if `.json`) to pre-seed `ExternalLocked` steps while keeping `--prompt` as the goal.
  - Make `--prompt` optional when `--step-file` provides `goal` (clap `required_unless_present = "step_file"`).
  - Render `goal`, `invariants`, `target_files`, and `readonly_files` into the task prompt sent to `AgentRuntime`.
  - Wire `verify_cmd` into `TtsConfig::public_test_cmd` when TTS is active, and execute `verify_cmd` via `LocalProcessCommandExecutor` after completion to populate `verify_exit_code` and `verify_stderr_tail` (capped to last ~4 KiB).
- Define `StepTerminalStatus`:
  - `DONE`, `BLOCKED_TEST_FAIL`, `BLOCKED_SCOPE_DENIED`, `BLOCKED_SPEC_MISMATCH`, `MAX_TURNS`, `TIMEOUT`.
- Define `StepResultEnvelope` emitted to stdout when `--json-result` is set:
  - `status: StepTerminalStatus`
  - `plan_progress: PlanProgress { completed: usize, total: usize, items: Vec<PlanItem> }`
  - `touched_files: Vec<String>` (tracked from successful `write`/`edit` mutations + TTS `applied_files`)
  - `git_diff: String` (captured via `git diff` in workspace root when inside a git repo, or empty string gracefully if not a git repo)
  - `verify_exit_code: Option<i32>`
  - `verify_stderr_tail: String`
  - `final_response: String`
  - `tts: Option<TtsTelemetry>` (when TTS ran)
- Status mapping precedence:
  1. `RunStatus::TimedOut` -> `TIMEOUT`
  2. `RunStatus::MaxTurnsExceeded` -> `MAX_TURNS`
  3. Unrecovered scope/anti-tamper block (or `CircuitBreakerTerminated` caused by repeated scope denials) -> `BLOCKED_SCOPE_DENIED`
  4. `verify_cmd` ran and returned non-zero exit code -> `BLOCKED_TEST_FAIL`
  5. Plan incomplete on non-error termination or spec mismatch -> `BLOCKED_SPEC_MISMATCH`
  6. Otherwise (`Completed` / `ExitGateCompleted` and verification passed or absent) -> `DONE`

### Decision 4: Adaptive `N=1 -> N=N` Escalation (`harness/crates/gorgon-agent/src/tts.rs`)
- Add `#[serde(default)] pub adaptive_escalate: bool` (default `false`) to `TtsConfig`.
- Add `--tts-adaptive` boolean flag to `TtsArgs` in `harness/crates/gorgon-cli/src/main.rs`, forwarded to `TtsConfig::adaptive_escalate`.
- Add fields to `TtsTelemetry`:
  - `pub escalated: bool` (false for single-shot or adaptive fast-path; true when adaptive escalated to `N - 1` additional candidates, or false when non-adaptive parallel ran all `N` upfront)
  - `pub candidates_executed: usize` (`1` on single-shot or adaptive fast-path; `N` on full/escalated run)
  - `pub debug_rounds_used: usize` (sum or selected candidate's debug rounds — specifically selected candidate's `debug_rounds` on fast-path / total debug rounds executed across candidates; document clearly as total debug rounds executed across executed candidates, with per-candidate rounds already in `candidates[i].debug_rounds`)
- Execution flow when `self.tts_config.adaptive_escalate && self.tts_config.candidates > 1`:
  - **In `run_parallel`**:
    1. Run Candidate 0 (`idx = 0`) alone in a single isolated temp workspace via `Self::evaluate_single_candidate(...)` under `deadline`.
    2. Check fast-path acceptance predicate: `cand0.public_passed && !self.tts_config.public_test_cmd.is_empty() && cand0.run.telemetry.scope_violations == 0` (also guard against infrastructure error).
    3. If fast-path passes: apply `cand0.patch` atomically to `workspace`, emit `TtsTelemetry` with `candidate_count: n`, `escalated: false`, `candidates_executed: 1`, `debug_rounds_used: cand0.debug_rounds`, `selected_candidate_index: 0`, log JSONL if configured, and return immediately with zero extra clones, zero distinguishing tests, and zero critic calls.
    4. If fast-path fails (or `cand0` had an infra error): if `Instant::now() < deadline`, spawn candidates `1..n` in parallel under the same `deadline`, combine `[cand0, cand1..cand_{n-1}]`, and pass to `self.finalize_selection(...)` with `escalated: true` and `candidates_executed: n`.
  - **In `run_stateful`**:
    1. Capture `base_snap` if `backend.supports_rewind()`.
    2. Run Candidate 0 (`idx = 0`) first. If fast-path passes, apply `cand0.patch` and return immediately (`escalated: false`, `candidates_executed: 1`).
    3. Otherwise rewind to `base_snap` for each remaining candidate `1..n` within the remaining `deadline`, then score/select with `escalated: true`, `candidates_executed: evaluated.len()`.
- **Alternative considered**: Running Candidate 0 directly in the user's live workspace without cloning to save 1 copy. Rejected because if Candidate 0 fails and escalates, dirty edits would leak into the user's workspace and contaminate candidates `1..N-1`; a single temp clone for Candidate 0 keeps the user's workspace strictly untouched until a verified winner is selected.

## Risks / Trade-offs

- **[Risk] Heuristic test-body boundary detection in Tier-3 ratchet could miss exotic formatting or multi-line decorators** → **Mitigation**: Use deterministic indentation-aware block extraction for Python (`def test_*` / `async def test_*`), brace-depth tracking for Rust (`#[test]` / `#[tokio::test]` + `fn`) and JS/TS (`it(` / `test(`), and cover Rust, Python, and JS/TS edge cases in unit tests; provide `allow_test_modification: true` escape hatch when deliberate test refactoring is required.
- **[Risk] Hashline / fuzzy edits in `gorgon-tools` need pre-disk preview for Tier-3 ratchet** → **Mitigation**: Expose a pure in-memory `preview_edit(&WorkspaceRoot, &EditRequest) -> Result<String, ToolError>` (or `apply_edit_to_str`) in `gorgon-tools` so `gorgon-agent` validates the exact resulting file content before any disk write without duplicating edit logic.
- **[Risk] Adaptive mode with empty `public_test_cmd`** → **Mitigation**: When `public_test_cmd` is empty, `run_debug_rounds` currently treats `public_passed = true` if no command is configured; for `adaptive_escalate`, require either an explicit `public_test_cmd` pass or treat `public_test_cmd.is_empty()` carefully — validate or document that adaptive fast-path accepts when `public_passed` is true (which for empty `public_test_cmd` only happens when `run.status` is `Completed`/`ExitGateCompleted` and zero scope violations).
- **[Risk] Windows path separators in glob matching and `git diff`** → **Mitigation**: Normalize all workspace-relative paths to forward-slash POSIX form (`normalize_key`) before matching against `globset`, and run `git diff` via `std::process::Command::new("git")` with graceful fallback to empty string if `git` is unavailable or the workspace is not a git repository.
