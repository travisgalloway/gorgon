## ADDED Requirements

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

## MODIFIED Requirements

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

### Requirement: Elastic GPU-count resume over ephemeral local NVMe cache
Distributed pretraining MUST stream shards from R2 into an ephemeral local NVMe cache (`/tmp/gorgon-cache`), MUST persist `(epoch, shard_idx, sample_offset, rng_state, global_step, tokens_seen)` inside `commit_manifest.json` (and `data_cursor.json`), and MUST adapt the persisted cursor across GPU count and `(batch_size, grad_accum)` changes (`8x <-> 4x`) with `0` duplicate tokens and `0` skipped tokens.

#### Scenario: Spot job restarts on 4 GPUs after checkpointing on 8 GPUs
- **WHEN** an 8-GPU pretraining run checkpoints its elastic shard cursor to R2 (including inside `commit_manifest.json`) and resumes on a 4-GPU spot instance with derived `(batch_size, grad_accum)` preserving `global_tokens_per_step` using `/tmp/gorgon-cache`
- **THEN** the resumed run continues from the exact next unconsumed sample with zero duplicate tokens and zero skipped tokens
