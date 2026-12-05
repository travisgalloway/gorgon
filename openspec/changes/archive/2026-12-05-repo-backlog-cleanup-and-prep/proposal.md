# Proposal

## Why

Before starting the P0/P1 architecture upgrades (`#457`–`#464`), the 2026 clean-license corpus refresh (`#469`), and the cross-platform Rust harness pivot (`#465`–`#468`), Monica carries 6 open audit blockers (`#440`–`#445`), 102 stale local git branches, and uncommitted documentation/OpenSpec consolidation files on `main`. Clearing these repo, cloud-safety, and seam-hygiene defects first ensures every subsequent implementation change builds on a clean, verified, cloud-safe baseline.

## What Changes

- **Cloud checkpoint durability (`#440`):** Enforce two-phase upload ordering in `src/data/r2_sync.py` so checkpoint slot payloads (`slot-a/`, `slot-b/`) complete upload before `LATEST` (or commit metadata) is published.
- **Idempotent & injection-safe RunPod provisioning (`#441`, `#442`):** Check for existing matching pods before calling `create_pod()` on launch retries, and replace raw string interpolation in `scripts/cloud_pod.py` GraphQL mutations with parameterized GraphQL variables.
- **Portable seam & verifier package hygiene (`#444`, `#445`):** Eliminate the `src/train/verifiers.py` runtime `__path__` import cycle with `src/train/verifiers/*.py`, and register `src/runtime/sandbox.py` plus the 5 missing verifier submodules in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Fused Metal kernel keep-or-drop gate (`#443`):** Measure Apple Silicon tok/s and prefill latency for `src/model/metal_kernels.py`, record results in `docs/benchmarks.md`, and either keep it with benchmark backing or remove it cleanly.
- **Repo, branch & backlog hygiene:** Commit the consolidated docs (`README.md`, `CLAUDE.md`, `docs/roadmap.md`, `docs/design/08`, `17`–`22`) and `openspec/` scaffold on a clean branch, prune merged/gone local branches (102 currently present) and orphaned worktree refs, and ensure `docs/feature-matrix.md` clearly separates code-complete/simulated rows from hardware-verified rows.

### Explicit Non-Goals
- Does **not** implement P0/P1 model/training upgrades (`#457`–`#463`), Option C GDN-2 (`#464`), the 2026 corpus loaders (`#469`), or the Rust harness crates (`#465`–`#468`) — each will be proposed and applied in its own subsequent OpenSpec change.
- Does **not** launch paid cloud GPU runs (`#430`–`#436`).

## Capabilities

### New Capabilities
- `cloud-ops/r2-checkpoint-sync`: Atomic upload ordering and durability invariants for R2 checkpoint directory synchronization (`#440`).
- `cloud-ops/runpod-provisioning`: Idempotent pod launch lookup and parameterized GraphQL mutation safety for RunPod orchestration (`#441`, `#442`).
- `architecture/portable-seam-hygiene`: Acyclic verifier package boundaries, complete `PORTABLE_MODULES` import-guard coverage, and benchmark-backed Metal kernel gating (`#443`, `#444`, `#445`).

### Modified Capabilities
<!-- None — this is the project's initial OpenSpec baseline; openspec/specs/ is currently empty. -->

## Impact

- **Affected Python modules:** `src/data/r2_sync.py`, `scripts/cloud_pod.py`, `src/train/verifiers.py`, `src/train/verifiers/*.py`, `src/model/metal_kernels.py`, `tests/test_import_guard.py`, and corresponding unit tests.
- **Affected docs & git state:** `docs/benchmarks.md`, `docs/feature-matrix.md`, uncommitted docs/OpenSpec files, local git branches/worktree metadata.
- **Affected GitHub issues:** Resolves `#440`, `#441`, `#442`, `#443`, `#444`, `#445`; unblocks `#430`–`#432`, `#457`–`#469`.
