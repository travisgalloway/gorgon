# training/async-dcp-checkpointing Specification

## Purpose

Provide asynchronous PyTorch Distributed Checkpoint (`dcp.async_save`) saving with cached save plans, double-buffered slot rotation (`dcp-slot-a` / `dcp-slot-b`), atomic commit pointers (`DCP_LATEST`), and backwards-compatible resume resolution so multi-GPU runs avoid multi-minute checkpoint stalls without risking torn checkpoints.

## Requirements

### Requirement: Asynchronous DCP saving with cached plans and clean drain
The distributed checkpointing layer SHALL support asynchronous DCP saving via `AsyncDCPCheckpointer` using `torch.distributed.checkpoint.async_save` (with `DefaultSavePlanner(enable_plan_caching=True)` and pinned-memory `DefaultStager` when available in the installed PyTorch build, falling back cleanly to synchronous `dcp.save` when unavailable) without calling `torch.cuda.empty_cache()` on the hot save path.

#### Scenario: Async save completes and drains cleanly
- **WHEN** `AsyncDCPCheckpointer.save(...)` is called across distributed ranks and subsequently drained via `wait()`
- **THEN** the checkpoint payload and `dcp_meta.json` are committed atomically on disk
- **AND** `torch.cuda.empty_cache()` is not invoked during the save

#### Scenario: In-flight async save is drained before next save or teardown
- **WHEN** a second `save(...)` or `drain()` is invoked while an earlier async DCP future is in flight
- **THEN** the prior future is awaited and its metadata committed before the next save writes or the process exits

### Requirement: Double-buffered DCP slot rotation with atomic `DCP_LATEST`
When double-buffered DCP slots are enabled (`double_buffer=True`), saves SHALL alternate between `dcp-slot-a` and `dcp-slot-b` under `resume_root`, committing `dcp_meta.json` inside the inactive slot and then atomically updating `DCP_LATEST` (via temp file + `os.replace`) only after the DCP future finishes.

#### Scenario: Slot rotation alternates safely and preserves prior slot
- **WHEN** two consecutive checkpoints are saved with `double_buffer=True`
- **THEN** the first commits `dcp-slot-a` and sets `DCP_LATEST` to `dcp-slot-a`
- **AND** the second commits `dcp-slot-b` and atomically updates `DCP_LATEST` to `dcp-slot-b` without overwriting `dcp-slot-a`

### Requirement: Isolated temporary commit directory for emergency SIGTERM saves
When an emergency checkpoint save is triggered (such as on `SIGTERM` preemption), the checkpointer MUST write to a fresh, isolated temporary commit directory (for example `commit-emergency-<step:08d>-<uid>/`) rather than overwriting any existing valid local checkpoint slot (`dcp-slot-a`, `dcp-slot-b`, or an already-committed `commit-*` directory). If the process is hard-killed mid-write, the previously committed local slot MUST remain intact and loadable.

#### Scenario: Hard kill during emergency SIGTERM save preserves existing valid local slot
- **WHEN** a training run has a committed valid local slot at step 100, receives `SIGTERM` at step 105, and crashes mid-write while saving the emergency checkpoint
- **THEN** the emergency write occurs inside a fresh temporary directory without mutating the step 100 slot, and restarting the process still sees the intact step 100 checkpoint

#### Scenario: Completed emergency save commits atomically without clobbering prior slot
- **WHEN** an emergency save completes cleanly in its fresh temporary directory
- **THEN** its `dcp_meta.json` and commit metadata are finalized atomically and handed off for immutable R2 publication while keeping the prior valid local slot untouched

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
