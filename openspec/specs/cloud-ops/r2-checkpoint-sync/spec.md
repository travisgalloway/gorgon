# r2-checkpoint-sync Specification

## Purpose

Guarantees atomic publication ordering when synchronizing training checkpoint directories to remote object storage (Cloudflare R2) so interrupted uploads never leave a pointer to incomplete checkpoint files.

## Requirements

### Requirement: Checkpoint payloads upload before pointer publication
When uploading a checkpoint directory containing both payload files (such as checkpoint slot archives, weight files, and optimizer state) and a pointer or commit file (`LATEST`), the synchronizer MUST complete uploading all non-pointer payload files before uploading the pointer file.

#### Scenario: Normal checkpoint directory upload
- **WHEN** a checkpoint directory containing slot payload files and a `LATEST` pointer file is synchronized to remote object storage
- **THEN** every slot payload file finishes uploading before the `LATEST` pointer file upload begins

#### Scenario: Upload failure mid-sync
- **WHEN** any payload file upload fails or raises an error during synchronization
- **THEN** the `LATEST` pointer file MUST NOT be uploaded and the sync operation fails with a non-zero error

### Requirement: Deterministic non-pointer ordering
The synchronizer SHALL upload all non-pointer payload files in deterministic sorted order while skipping temporary swap files (such as `.tmp-*` artifacts left by interrupted local writes) and deferring all pointer/commit files (`manifest.json`, `consolidation_manifest.json`, `dcp_meta.json`, `COMMIT`, `LATEST`) to the final upload phase with `LATEST` always last.

#### Scenario: Mixed ASCII names where LATEST sorts before slot files
- **WHEN** a directory contains files whose lexicographical names sort after `LATEST` (for example `slot-a/weights.safetensors` and `slot-b/state.bin`)
- **THEN** `slot-a/weights.safetensors` and `slot-b/state.bin` are uploaded before `LATEST`

#### Scenario: Interrupted local temp swap files are excluded from upload
- **WHEN** a checkpoint directory contains hidden temporary swap files (such as `.tmp-abc.swap` or `slot-a/.tmp-xyz.safetensors`) alongside valid slot payloads and `LATEST`
- **THEN** the synchronizer skips all `.tmp-*` files and uploads only valid payloads followed by pointer files

### Requirement: Asynchronous background checkpoint synchronization
The R2 checkpoint synchronizer MUST provide a background sync worker that uploads committed checkpoint directories asynchronously without blocking training steps, coalesces superseded pending sync requests, retries transient upload failures with bounded exponential backoff, preserves two-phase atomic `LATEST`-last ordering, surfaces unrecoverable upload errors deterministically, exposes structured sync telemetry, and drains cleanly on close.

#### Scenario: Coalescing rapid checkpoint uploads
- **WHEN** multiple checkpoint sync requests are submitted while an earlier upload is still in flight
- **THEN** the worker finishes the in-flight upload and executes at most one follow-up upload for the latest snapshot rather than queuing stale snapshots

#### Scenario: Transient upload failure recovers via bounded exponential backoff
- **WHEN** an asynchronous checkpoint upload encounters transient storage errors fewer than or equal to `max_retries` times before succeeding
- **THEN** the background worker retries with exponential backoff, completes the upload without raising an error, increments `retry_count` and `completed_uploads`, and leaves `last_error` cleared

#### Scenario: Background upload failure propagates on drain or next submission
- **WHEN** an asynchronous checkpoint upload fails on every attempt beyond `max_retries`
- **THEN** the background worker records the error, increments `failed_uploads`, leaves any previously published remote `LATEST` pointer intact, and raises the error on the next `check_error()`, `wait_idle()`, `submit()`, or `close(drain=True)` call without silently swallowing the failure

### Requirement: Remote checkpoint bootstrap on fresh instance startup
When configured with `--r2-ckpt-uri`, the primary rank MUST inspect remote storage before training starts. If `COMMIT_LATEST` exists remotely, it MUST run self-healing SHA-256 verification against local state and pull the latest verified commit (with prior-commit fallback); otherwise it MUST fall back cleanly to downloading legacy `DCP_LATEST` or flat bundles when local state is absent.

#### Scenario: Spot instance restarts on empty local disk
- **WHEN** training starts on a fresh host with an empty local resume directory and a valid committed checkpoint (immutable `COMMIT_LATEST` or legacy bundle) exists at `--r2-ckpt-uri`
- **THEN** the primary rank downloads and verifies the remote checkpoint bundle into the local resume directory and resumes from the committed step with zero lost progress

#### Scenario: Legacy remote checkpoint bundle remains bootable
- **WHEN** training starts on an empty local disk against an `--r2-ckpt-uri` containing only a legacy `DCP_LATEST` or flat `dcp_meta.json` bundle (no `COMMIT_LATEST`)
- **THEN** the primary rank downloads the legacy bundle and resumes cleanly without error

#### Scenario: Fresh run with no remote checkpoint yet
- **WHEN** training starts with `--r2-ckpt-uri` pointing to an empty or non-existent remote prefix
- **THEN** training starts cleanly from step 0 without raising an error

### Requirement: Preemption signal handling and lifecycle budget guard
The training loop MUST support a cooperative preemption and budget guard that intercepts `SIGTERM`/`SIGINT` signals or exceeded budget/runtime limits, rejects misconfigured budget limits that lack a positive hourly rate, finishes the current optimizer step, saves an emergency checkpoint, flushes any pending R2 synchronization, and exits cleanly while updating both local and optional remote R2 lifecycle heartbeat records with sync telemetry.

#### Scenario: Simulated SIGTERM triggers emergency checkpoint and clean exit
- **WHEN** a preemption signal is raised mid-run
- **THEN** the training loop completes the current step, invokes the checkpoint callback with the exact post-step `data_state`, drains background R2 sync, and exits with a preemption-recorded return status

#### Scenario: Exceeded budget limit halts run cleanly
- **WHEN** the lifecycle budget guard detects that elapsed cost has reached or exceeded the configured `max_budget_usd`
- **THEN** the training loop triggers a final checkpoint, flushes background R2 sync, writes a terminal heartbeat recording `stop_reason="budget_limit"`, and stops cleanly before starting another step

#### Scenario: Budget limit without positive hourly rate fails fast
- **WHEN** `PreemptionGuard` is initialized with `max_budget_usd > 0` and `hourly_rate_usd <= 0`
- **THEN** initialization raises a `ValueError` instead of silently disabling budget enforcement

#### Scenario: Remote heartbeat mirroring is non-fatal on transient storage errors
- **WHEN** `PreemptionGuard` is configured with a remote `heartbeat_uri` and a transient storage error occurs while mirroring a heartbeat
- **THEN** the local `heartbeat.json` is still atomically updated, the remote error is recorded on the guard, and training continues without crashing

### Requirement: Streamable and verifiable remote checkpoints for downstream evaluation
The R2 checkpoint synchronizer MUST allow downstream evaluation suites to inspect a remote checkpoint prefix (default `s3://gorgon-training/ckpt/mvp/`), stream only the live slot's portable weights and config sidecar without downloading optimizer shards or the inactive slot, and verify `MambaConfig` validity, tensor finiteness, and weight-key conformance.

#### Scenario: Streaming only the live slot portable weights from R2
- **WHEN** a remote checkpoint prefix contains `LATEST` pointing to `slot-b`, both `slot-a` and `slot-b` directories, and DCP optimizer shard files at the root
- **THEN** `fetch_latest_weights` downloads only `slot-b/weights.safetensors`, `slot-b/weights.safetensors.config.json`, and `slot-b/resume_meta.json` (when present) and does not download `slot-a/*` or DCP optimizer shard files

#### Scenario: Verifying a valid remote checkpoint succeeds and is consumable by downstream eval
- **WHEN** `verify_remote_checkpoint` runs against a remote checkpoint prefix containing a valid live slot
- **THEN** verification succeeds, validates the `MambaConfig` sidecar and 100% finite tensors, reports the active `slot`, `step`, tensor count, parameter count, and SHA-256 digests, and the fetched weights load cleanly into a model for downstream evaluation

#### Scenario: Corrupted or non-finite remote checkpoint fails verification
- **WHEN** a remote checkpoint has a missing/invalid `LATEST` pointer, a missing config sidecar, a `NaN`/`Inf` tensor value, or mismatched weight keys
- **THEN** `verify_remote_checkpoint` raises a descriptive `ValueError` or `FileNotFoundError` naming the failure condition

### Requirement: End-to-end spot preemption bit-exact state restoration from R2
When a training run with a real model and optimizer synchronizes alternating Slot-A and Slot-B checkpoints to remote storage and experiences a simulated spot-instance termination (complete local disk loss), a fresh instance bootstrapping from the remote checkpoint URI MUST restore exact model weights, optimizer state, LR schedule step, and dataloader stream state with zero lost training progress relative to an uninterrupted reference run.

#### Scenario: Multi-checkpoint Slot-A/Slot-B spot teardown and bit-exact resume
- **WHEN** a training run executes alternating Slot-A and Slot-B checkpoints synced to remote storage, receives a preemption signal mid-run, saves an emergency checkpoint, drains R2 sync, wipes its local workspace, and resumes on a fresh workspace downloaded from the remote URI
- **THEN** the resumed run completes all remaining steps with final model weights and per-step losses matching an uninterrupted reference run within numerical tolerance, consumes zero duplicate or skipped batches, and exposes a valid remote checkpoint verifiable by downstream evaluation

### Requirement: Default MVP checkpoint sync cadence and runtime limit orchestration wiring
The MVP pretraining launch plan and distributed training CLI MUST default to synchronizing checkpoints every `1,000` steps to `s3://gorgon-training/ckpt/mvp/` and MUST forward configured runtime limits (`max_runtime_hours`) and budget limits (`max_budget_usd`, `hourly_rate_usd`) to both the cloud pod watcher and `scripts/train_dist.py`.

#### Scenario: Default MVP plan emits R2 checkpoint sync and runtime limit flags
- **WHEN** an `MVPPretrainPlan` is built with default checkpoint settings and `max_runtime_hours=12.0`
- **THEN** the generated `torchrun scripts/train_dist.py` command includes `--ckpt-every 1000`, `--r2-ckpt-uri s3://gorgon-training/ckpt/mvp/`, and `--max-runtime-seconds 43200`

### Requirement: Time-based periodic atomic R2 checkpoint cadence
The training and RLVR loops MUST support wall-clock periodic atomic R2 checkpoint synchronization defaulting to a 15–20 minute cadence alongside step-based checkpoint triggers so long-running spot steps bound maximum lost compute regardless of throughput changes.

#### Scenario: Wall-clock cadence triggers atomic R2 checkpoint before step interval
- **WHEN** elapsed wall-clock time since the last committed checkpoint reaches the configured 15–20 minute interval before the next step-based trigger
- **THEN** the training loop commits an active checkpoint slot with elastic shard cursor state and synchronizes it atomically to R2 with `LATEST` uploaded last

### Requirement: Immediate SIGTERM checkpoint and elastic cursor flush in pretraining and RLVR
Both the pretraining orchestration (`mvp_pretrain`) and RLVR orchestration (`mvp_rlvr`) MUST intercept `SIGTERM`, flush the active checkpoint slot and elastic shard/prompt cursor state to R2 immediately on spot preemption notice, and exit cleanly with zero unpersisted state.

#### Scenario: Spot preemption delivers SIGTERM during RLVR or pretraining
- **WHEN** `SIGTERM` is delivered to an active `mvp_pretrain` or `mvp_rlvr` run
- **THEN** the process finishes the active atomic unit, writes the checkpoint slot and elastic cursor state, drains the atomic R2 upload, and exits cleanly

### Requirement: Elastic GPU-count resume over ephemeral local NVMe cache
Distributed pretraining MUST stream shards from R2 into an ephemeral local NVMe cache (`/tmp/gorgon-cache`), MUST persist `(epoch, shard_idx, sample_offset, rng_state, global_step, tokens_seen)` inside `commit_manifest.json` (and `data_cursor.json`), and MUST adapt the persisted cursor across GPU count and `(batch_size, grad_accum)` changes (`8x <-> 4x`) with `0` duplicate tokens and `0` skipped tokens.

#### Scenario: Spot job restarts on 4 GPUs after checkpointing on 8 GPUs
- **WHEN** an 8-GPU pretraining run checkpoints its elastic shard cursor to R2 (including inside `commit_manifest.json`) and resumes on a 4-GPU spot instance with derived `(batch_size, grad_accum)` preserving `global_tokens_per_step` using `/tmp/gorgon-cache`
- **THEN** the resumed run continues from the exact next unconsumed sample with zero duplicate tokens and zero skipped tokens

### Requirement: Immutable R2 checkpoint commit directories and SHA-256 manifest
In immutable-commit mode, the synchronizer SHALL upload checkpoints to immutable prefixes `commit-<step:08d>-<fencing_token>/` rather than overwriting mutable slots. Each commit MUST include `commit_manifest.json` with `size_bytes` and `sha256` for all required files (`*.distcp`, `.metadata`, `dcp_meta.json`, `data_cursor.json`, optional `weights.safetensors`) plus resume metadata (`global_step`, `tokens_seen`, `global_tokens_per_step`, `fencing_token`, and data cursor).

#### Scenario: Checkpoint publishes to immutable commit prefix with complete SHA-256 manifest
- **WHEN** a checkpoint at step 1200 with `fencing_token == 3` is committed to remote storage
- **THEN** all payload files and `commit_manifest.json` are uploaded under `commit-00001200-3/`
- **AND** `commit_manifest.json` lists every required artifact with matching `size_bytes` and `sha256`, plus `global_step`, `tokens_seen`, `global_tokens_per_step`, and data cursor state

### Requirement: Verified COMMIT_LATEST publication after remote object check
The synchronizer MUST NOT update `COMMIT_LATEST` until every object listed in `commit_manifest.json` has been uploaded, verified to exist in remote storage with matching byte size, and the active writer's fencing token has been validated. `COMMIT_LATEST` MUST always be written strictly last.

#### Scenario: Missing or truncated remote object blocks COMMIT_LATEST flip
- **WHEN** a commit upload is interrupted mid-write so one or more manifest objects are missing or have mismatched size in remote storage
- **THEN** remote verification fails, `COMMIT_LATEST` is NOT updated, and any previous verified commit remains active

#### Scenario: Complete upload flips COMMIT_LATEST last
- **WHEN** all manifest artifacts exist in remote storage with matching byte sizes and fencing verification succeeds
- **THEN** `COMMIT_LATEST` is written last pointing to `commit-<step:08d>-<fencing_token>`

### Requirement: Commit retention policy and named milestone tags
After publishing a new verified commit, the synchronizer SHALL retain at least the most recent `N` (default `2`) verified commit prefixes plus any commit referenced by a named milestone tag (for example `0.1.0-stable-27B`) under `tags/`, and prune older unreferenced commit prefixes.

#### Scenario: Retention keeps last N verified commits and prunes older unpinned commits
- **WHEN** `retain_commits=2` and commits at steps 100, 200, and 300 are published with no milestone tags
- **THEN** commits at steps 200 and 300 remain intact in remote storage and the commit at step 100 is pruned

#### Scenario: Named milestone tag pins an older commit against pruning
- **WHEN** commit at step 100 is tagged `0.1.0-stable-27B` and commits at steps 200 and 300 are subsequently published with `retain_commits=2`
- **THEN** commits at steps 100, 200, and 300 are all preserved

### Requirement: Self-healing startup restore with automatic prior-commit fallback
On startup with a remote checkpoint URI, the primary rank MUST verify local resume state against remote `COMMIT_LATEST` and `commit_manifest.json` SHA-256 checksums before trusting it. On mismatch or absence, it MUST wipe local state and pull `COMMIT_LATEST`, automatically falling back to the previous verified R2 commit if verification fails.

#### Scenario: Corrupted local resume state is wiped and healed from R2
- **WHEN** a host restarts with a locally modified or truncated `.distcp` or `dcp_meta.json` file that fails SHA-256 verification against `COMMIT_LATEST`
- **THEN** the primary rank wipes the corrupted local resume directory, downloads the verified `COMMIT_LATEST` commit from R2, verifies its SHA-256 checksums, and resumes cleanly

#### Scenario: Corrupted newest R2 commit falls back to prior verified commit
- **WHEN** `COMMIT_LATEST` points to a commit whose `commit_manifest.json` is invalid or whose remote artifact fails SHA-256 verification, and an earlier verified commit exists in R2
- **THEN** startup restore automatically selects the newest prior commit that passes full manifest and SHA-256 verification, downloads it to a clean local resume directory, and resumes from that verified step

### Requirement: Host-agnostic global_tokens_per_step invariant on resume
A distributed training run SHALL support pinning `global_tokens_per_step` as a run invariant stored in `commit_manifest.json`. When resuming on a host with a different GPU / DP world size, the runner MUST automatically derive per-host `(batch_size, grad_accum)` so that `batch_size * seq_len * grad_accum * dp_size == global_tokens_per_step`, and MUST fail fast if `global_tokens_per_step` is not divisible by `seq_len * dp_size`.

#### Scenario: Resuming from 8x to 4x GPUs derives matching per-host batch_size and grad_accum
- **WHEN** a run with `global_tokens_per_step = 524_288` (`seq_len=2048`, `dp_size=8`, `batch_size=8`, `grad_accum=4`) resumes on a 4-GPU host (`dp_size=4`)
- **THEN** the runner automatically derives `(batch_size, grad_accum)` satisfying `batch_size * 2048 * grad_accum * 4 == 524_288` (e.g. `batch_size=8, grad_accum=8`), preserves identical `global_tokens_per_step`, and resumes without dataloader fingerprint rejection

#### Scenario: Incompatible world size that cannot divide global_tokens_per_step fails fast
- **WHEN** a host attempts to resume a run whose pinned `global_tokens_per_step` is not evenly divisible by `seq_len * dp_size`
- **THEN** startup raises a clear `ValueError` before entering the training loop
