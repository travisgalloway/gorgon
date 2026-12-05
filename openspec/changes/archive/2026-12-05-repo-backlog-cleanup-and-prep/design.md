# Design

## Context

See `proposal.md` for motivation and affected issue numbers (`#440`–`#445`). The repository currently has:
- `src/data/r2_sync.py:69` uploading files in raw `sorted()` order (`"LATEST"` < `"slot-a/..."` in ASCII).
- `scripts/cloud_pod.py:449-559,941-955` interpolating CLI strings directly into GraphQL mutations and launching pods without pre-checking existing pods.
- `src/train/verifiers.py:27` mutating `__path__` at runtime to act as a pseudo-package alongside `src/train/verifiers/*.py`, while `tests/test_import_guard.py:32` omits `src/runtime/sandbox.py` and 5 verifier submodules.
- `src/model/metal_kernels.py` (#171) shipped without an Apple Silicon tok/s or prefill-latency measurement in `docs/benchmarks.md`.
- 102 local git branches (mostly merged/gone issue branches) and uncommitted docs/OpenSpec files on `main`.

## Goals / Non-Goals

**Goals:**
- Make R2 checkpoint sync two-phase atomic (`payloads -> LATEST`).
- Make `scripts/cloud_pod.py` idempotent on launch retries and immune to GraphQL string-interpolation injection.
- Convert `src/train/verifiers` into a standard, acyclic Python package (`src/train/verifiers/__init__.py`) and close all `PORTABLE_MODULES` gaps.
- Benchmark `src/model/metal_kernels.py` on Apple Silicon (M1 Pro) and decide keep vs. drop based on measured data.
- Leave the git workspace, branches, and living docs (`docs/feature-matrix.md`, `docs/benchmarks.md`) clean and ready for the P0/P1/Rust-harness OpenSpec changes.

**Non-Goals:**
- Implementing P0/P1 upgrades (`#457`–`#464`, `#469`) or Rust harness crates (`#465`–`#468`).
- Launching live paid cloud GPU pods.

## Architecture & Component Flow

```mermaid
flowchart LR
    subgraph R2["#440 R2 Checkpoint Sync (src/data/r2_sync.py)"]
        P1["Phase 1: Upload all non-LATEST files (sorted)"] --> P2["Phase 2: Upload LATEST / commit markers last"]
    end

    subgraph RP["#441/#442 RunPod Client (scripts/cloud_pod.py)"]
        L1["list_pods() pre-check by name"] -->|Exists| REUSE["Return existing pod ID"]
        L1 -->|Not found| MUT["GraphQL mutation + JSON variables"]
    end

    subgraph SEAM["#443-#445 Seam & Kernel Hygiene"]
        V1["Convert src/train/verifiers.py -> src/train/verifiers/__init__.py"] --> IG["Register all portable modules in tests/test_import_guard.py"]
        MK["Benchmark src/model/metal_kernels.py on Apple Silicon"] -->|Win| KEEP["Record in docs/benchmarks.md"]
        MK -->|No win| DROP["Remove metal_kernels.py & update CLAUDE.md"]
    end
```

## Decisions

1. **Two-phase `upload_dir` partition (`src/data/r2_sync.py`) over external lock files:**
   - Partition discovered files into `payload_files` (everything whose basename is not `LATEST` / `COMMIT` / `manifest.json`) and `pointer_files` (`LATEST` last). Upload all `payload_files` first; only if every payload upload succeeds, upload `pointer_files`.
   - *Alternative considered:* Server-side S3/R2 multi-object transactions (not supported by R2). Two-phase upload ordering requires zero extra R2 APIs and preserves exact resume semantics.
2. **Parameterized GraphQL `variables` + `list_pods` lookup (`scripts/cloud_pod.py`):**
   - Rewrite GraphQL query templates to static strings with typed `$input: PodFindAndDeployOnDemandInput!` / `$podId: String!` variables serialized via `json.dumps({"query": ..., "variables": ...})`.
   - In `launch()`, call `list_pods()` first; if an active pod matches `name`, return it (unless `--force-new` is explicitly passed).
3. **Standard package conversion for `src/train/verifiers/` (`#444`):**
   - Move `src/train/verifiers.py` contents into `src/train/verifiers/__init__.py` (or a dedicated `core.py` re-exported from `__init__.py`) and delete the top-level `src/train/verifiers.py` `__path__` hack. All existing `from src.train.verifiers import ...` and `from src.train.verifiers.<submod> import ...` imports remain 100% backward-compatible.
4. **Empirical keep-or-drop for `src/model/metal_kernels.py` (`#443`):**
   - Benchmark on local Apple Silicon via Python/MLX (no Xcode required) at `config/poc-small.yaml` and `config/code-small-dense.yaml`. Retain only if it demonstrates a clear speedup (e.g., ≥5% decode or prefill gain) with fp32 `~1e-4` parity; otherwise remove it and update `CLAUDE.md` back to 7 hardware-importing modules.
5. **Non-destructive branch cleanup:**
   - Only prune local branches whose upstream is `[gone]` or that are fully merged into `main`, leaving unmerged active feature branches (e.g. `feat/auxiliary-critic-head`) untouched.

## Risks / Trade-offs

- **Risk:** Moving `src/train/verifiers.py` into `src/train/verifiers/__init__.py` could break any test or script inspecting `__file__` directly. → **Mitigation:** Run full `pytest` + `tests/test_import_guard.py` immediately after refactor and grep for `verifiers.py` references across `tests/` and `scripts/`.
- **Risk:** RunPod GraphQL schema types for `$input` must match RunPod's live API schema. → **Mitigation:** Verify variable types against existing tested payloads in `tests/test_cloud_pod.py` and keep REST mode parity intact.
- **Risk:** Pruning local branches accidentally deletes unmerged work. → **Mitigation:** Only delete branches with `git branch -d` (safe delete, refuses unmerged) and verify `git branch -vv` before/after.
