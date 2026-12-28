# Proposal

## Why

Spot-instance pretraining runs currently mirror mutable local checkpoint directories (`slot-a`/`slot-b` and `dcp-slot-a`/`dcp-slot-b`) onto mutable prefixes in Cloudflare R2, leaving two critical failure modes during preemptions and fleet handoffs: a hard kill or partial upload can leave corrupted local or remote state without an automatic cryptographic fallback, and a partitioned or zombie host can overwrite a newer host's R2 checkpoint progress. Implementing Phase 1 of the Deterministic Preemptible Fleet Runner (GitHub issue `#621`, building on `AsyncDCPCheckpointer` from PR `#620`) replaces mutable R2 checkpoint slots with immutable, SHA-256-verified commit directories gated by a single-writer fencing lease and host-agnostic deterministic resume.

## What Changes

### Explicit Scope (`#621`)
- **Immutable R2 Checkpoint Commits (`src/data/r2_sync.py`, `src/model/cuda_distributed.py`)**:
  - Publish completed checkpoints to immutable R2 prefixes `ckpt/commit-<step:08d>-<fencing_token>/` instead of overwriting mutable R2 slots.
  - Write `commit_manifest.json` listing every required artifact (`*.distcp`, `.metadata`, `dcp_meta.json`, `data_cursor.json`, optional `weights.safetensors`) with exact `size_bytes` and `sha256`, plus run-resume metadata (`epoch`, `shard_idx`, `sample_offset`, `rng_state`, `global_step`, `tokens_seen`, `global_tokens_per_step`).
  - Flip `ckpt/COMMIT_LATEST` strictly last after verifying that every manifest object exists in R2 with matching size (and verifying the active lease fencing token).
  - Retain the last `N` (default `2`) verified commits plus any named milestone tags (e.g. `0.1.0-stable-27B`) and prune older unpinned commit prefixes.
- **Self-Healing Startup Restore (`scripts/train_dist.py`, `src/data/r2_sync.py`)**:
  - On startup, verify local `<resume_root>` against remote `COMMIT_LATEST` and `commit_manifest.json` SHA-256 checksums before trusting local state; if missing, stale, or corrupted, wipe local resume state and pull `COMMIT_LATEST` from R2.
  - Automatically fall back to the previous verified commit prefix in R2 when the newest commit fails manifest/object/SHA-256 verification.
  - Ensure `SIGTERM` emergency saves write only to a fresh temporary commit directory and never overwrite an existing valid local checkpoint slot.
- **Single-Writer Fencing Lease (`src/ops/fleet/lease.py`)**:
  - Introduce a portable, above-the-seam R2 lease manager storing `lease.json` (`owner_id`, `host_id`, `expires_at`, monotonic `fencing_token`) with acquire, renew, release, and fencing verification.
  - Require fencing-token validation immediately before flipping `ckpt/COMMIT_LATEST` so partitioned or zombie hosts are rejected and cannot clobber newer commits.
  - Register `src.ops.fleet` and `src.ops.fleet.lease` in `tests/test_import_guard.py::PORTABLE_MODULES` with zero `torch`/`mlx`/`bitsandbytes`/`fla`/`triton` imports.
- **Host-Agnostic Deterministic Resume (`src/train/stream.py`, `src/data/r2_shard_stream.py`, `scripts/train_dist.py`)**:
  - Pin `global_tokens_per_step` as a run invariant (configurable via CLI/config and persisted in `commit_manifest.json`) and automatically derive per-host `(batch_size, grad_accum)` when resuming on a different GPU count / world size while preserving identical `global_tokens_per_step`.
  - Persist `(epoch, shard_idx, sample_offset, rng_state, global_step, tokens_seen)` inside `commit_manifest.json` (alongside `data_cursor.json`) and adapt the cursor across world-size and `(batch_size, grad_accum)` changes with zero duplicated or skipped tokens.
- **Backwards Compatibility & Verification**:
  - Preserve full load compatibility with legacy flat `dcp_meta.json` bundles and `DCP_LATEST` double-buffered bundles.
  - Add unit and `gloo` distributed tests proving: mid-write hard-kill fallback to the prior verified commit, stale `fencing_token` rejection before `COMMIT_LATEST` flip, and `8x -> 4x` / changed `(batch_size, grad_accum)` resume preserving exact `global_tokens_per_step` with zero duplicated or skipped tokens.

### Non-Goals
- Multi-host fleet controller / scheduler daemon, spot-instance provisioning automation, or automatic host relaunch orchestration (Phase 2+ of Deterministic Preemptible Fleet Runner).
- Changes to the Rust `gorgon_io` accelerator crate API (pure-Python `fsspec`/`s3fs` R2 helpers remain the authoritative contract for commit manifests, leases, and verification; `gorgon_io` continues to accelerate bulk object transfers transparently).
- Modifying `ep_size` resharding semantics (expert-parallel degree remains fixed across resume).
- Changing `CheckpointStore` portable `weights.safetensors` format or downstream eval model-loading contracts.

## Capabilities

### New Capabilities
- `cloud-ops/fleet-fencing-lease`: Single-writer R2 fencing lease (`lease.json` with `owner_id`, `host_id`, `expires_at`, monotonic `fencing_token`) above the hardware seam that prevents partitioned or zombie hosts from flipping `COMMIT_LATEST`.

### Modified Capabilities
- `cloud-ops/r2-checkpoint-sync`: Extend R2 checkpoint synchronization with immutable commit prefixes (`ckpt/commit-<step:08d>-<fencing_token>/`), SHA-256 `commit_manifest.json`, fenced `COMMIT_LATEST` pointer publication, retention + named milestone tag pinning, self-healing startup restore with automatic fallback, and host-agnostic deterministic resume with pinned `global_tokens_per_step`.
- `training/async-dcp-checkpointing`: Extend `AsyncDCPCheckpointer` and DCP resume resolution to write emergency/SIGTERM saves to fresh temporary commit directories without overwriting valid local slots, and to resolve immutable `COMMIT_LATEST` / commit directories alongside `DCP_LATEST` and legacy flat bundles.

## Impact

- **Affected GitHub Issues**: `#621` (Phase 1 of Deterministic Preemptible Fleet Runner; builds on `#616` / PR `#620`).
- **New Modules**:
  - `src/ops/fleet/__init__.py`
  - `src/ops/fleet/lease.py`
- **Modified Modules**:
  - `src/data/r2_sync.py` (immutable commit upload, `commit_manifest.json`, remote verification, fenced `COMMIT_LATEST` flip, retention + milestone tag pruning, self-healing restore + fallback)
  - `src/model/cuda_distributed.py` (`AsyncDCPCheckpointer` fresh-temp commit dir for emergency saves, `COMMIT_LATEST` resolution alongside `DCP_LATEST` and flat bundles)
  - `src/train/stream.py` (host-agnostic `global_tokens_per_step` fingerprint compatibility + `MicroBatchStream` cursor adaptation across `(batch_size, grad_accum)` changes)
  - `src/data/r2_shard_stream.py` (cursor serialization/adaptation across world-size and `(batch_size, grad_accum)` changes with zero duplicated or skipped tokens)
  - `scripts/train_dist.py` (lease acquire/renew/release lifecycle, `--global-tokens-per-step` invariant derivation of `(batch_size, grad_accum)`, self-healing startup restore, immutable commit publication, emergency SIGTERM commit dir isolation)
  - `tests/test_import_guard.py` (register `src.ops.fleet` and `src.ops.fleet.lease` in `PORTABLE_MODULES`)
- **Tests & Docs**:
  - `tests/test_r2_sync.py`, `tests/test_cuda_distributed.py`, `tests/test_stream.py`, `tests/test_r2_shard_stream.py`, `tests/test_fleet_lease.py` (new)
  - `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/infrastructure.md`
