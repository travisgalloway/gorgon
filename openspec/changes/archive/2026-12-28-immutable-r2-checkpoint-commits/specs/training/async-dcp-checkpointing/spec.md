## ADDED Requirements

### Requirement: Isolated temporary commit directory for emergency SIGTERM saves
When an emergency checkpoint save is triggered (such as on `SIGTERM` preemption), the checkpointer MUST write to a fresh, isolated temporary commit directory (for example `commit-emergency-<step:08d>-<uid>/`) rather than overwriting any existing valid local checkpoint slot (`dcp-slot-a`, `dcp-slot-b`, or an already-committed `commit-*` directory). If the process is hard-killed mid-write, the previously committed local slot MUST remain intact and loadable.

#### Scenario: Hard kill during emergency SIGTERM save preserves existing valid local slot
- **WHEN** a training run has a committed valid local slot at step 100, receives `SIGTERM` at step 105, and crashes mid-write while saving the emergency checkpoint
- **THEN** the emergency write occurs inside a fresh temporary directory without mutating the step 100 slot, and restarting the process still sees the intact step 100 checkpoint

#### Scenario: Completed emergency save commits atomically without clobbering prior slot
- **WHEN** an emergency save completes cleanly in its fresh temporary directory
- **THEN** its `dcp_meta.json` and commit metadata are finalized atomically and handed off for immutable R2 publication while keeping the prior valid local slot untouched

## MODIFIED Requirements

### Requirement: Backwards-compatible resume resolution
`has_resume_dcp(path)` and `load_resume_dcp(model, optimizer, path, ep_size=...)` SHALL resolve immutable commit pointers (`COMMIT_LATEST` -> `commit-<step:08d>-<fencing_token>/`) first when present, fall back to double-buffered `DCP_LATEST` slot directories (`dcp-slot-a` / `dcp-slot-b`) when present, and fall back cleanly to legacy flat `path/dcp_meta.json` bundles, enforcing the `ep_size` compatibility guard before invoking collectives.

#### Scenario: Resume loads latest immutable commit directory
- **WHEN** `load_resume_dcp` is called on a `resume_root` containing `COMMIT_LATEST -> commit-00000200-4`
- **THEN** model weights, optimizer state, and `dcp_meta.json` metadata are restored from `commit-00000200-4` with exact step and parameter equality

#### Scenario: Resume loads latest double-buffered slot bit-exactly
- **WHEN** `load_resume_dcp` is called on a `resume_root` containing `DCP_LATEST -> dcp-slot-b` and no `COMMIT_LATEST`
- **THEN** model weights, optimizer state, and `dcp_meta.json` metadata are restored from `dcp-slot-b` with exact step and parameter equality

#### Scenario: Legacy flat DCP bundle remains loadable
- **WHEN** `load_resume_dcp` is called on a legacy `resume_root` with `dcp_meta.json` directly in `resume_root` and neither `COMMIT_LATEST` nor `DCP_LATEST`
- **THEN** `has_resume_dcp` returns `True` and `load_resume_dcp` restores the legacy bundle unchanged
