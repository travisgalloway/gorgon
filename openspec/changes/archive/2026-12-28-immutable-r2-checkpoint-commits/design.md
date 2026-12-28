# Design

## Context

See `proposal.md` for motivation and scope (`#621`, Phase 1 of the Deterministic Preemptible Fleet Runner).

Current state in the repository:
- `src/model/cuda_distributed.py` provides `AsyncDCPCheckpointer` (PR `#620` / `#616`) supporting `dcp.async_save`, cached `DefaultSavePlanner`, and double-buffered local slots (`dcp-slot-a` / `dcp-slot-b` + `DCP_LATEST`), plus `save_resume_dcp`, `load_resume_dcp`, and `has_resume_dcp`.
- `src/data/r2_sync.py` provides `upload_dir` (two-phase payload-first, `LATEST`-last), `BackgroundCheckpointSync`, `download_dir_if_exists`, `sha256_file`, `upload_json_atomic`, and `read_json_if_exists`. All R2 checkpoint uploads currently mirror mutable local directories onto the same remote prefix.
- `src/data/r2_shard_stream.py` already tracks an elastic `cursor_state()` (`shard_idx`, `sample_offset`, `rng_state`, `dp_rank`, `dp_size`, `seq_len`, `batch_size`, `corpus_fingerprint`) and has `adapt_cursor_for_world_size(cursor)` for `dp_size` changes.
- `src/train/stream.py` (`MicroBatchStream`) stores `fingerprint()` containing `grad_accum` and `curriculum.fingerprint()` (which includes `batch_size`), causing strict resume to reject `(batch_size, grad_accum)` changes even when `global_tokens_per_step` is preserved.
- `scripts/train_dist.py` bootstraps from `--r2-ckpt-uri` only when `not has_resume_dcp(resume_root)` (blindly trusting any local `dcp_meta.json`), has no single-writer fencing lease, and writes emergency `SIGTERM` saves through the same `on_checkpoint` path.
- Hard architectural invariant: `src/ops/fleet/lease.py` and `src/data/r2_sync.py` MUST stay strictly above the hardware seam (no `torch`/`mlx`/`bitsandbytes`/`fla`/`triton`), enforced by `tests/test_import_guard.py::PORTABLE_MODULES`.

## Goals / Non-Goals

**Goals:**
- Make every R2 checkpoint commit immutable (`commit-<step:08d>-<fencing_token>/`) with a SHA-256 `commit_manifest.json` and fenced `COMMIT_LATEST` pointer flip.
- Guarantee single-writer safety across preempted/partitioned spot hosts via `lease.json` with monotonic `fencing_token` above the hardware seam.
- Make startup restore self-healing (SHA-256 verification of local state against `COMMIT_LATEST`, wipe-and-pull on mismatch, automatic fallback to previous verified commit in R2).
- Isolate `SIGTERM` emergency saves into fresh temporary commit directories so mid-write hard kills never corrupt an existing valid local slot.
- Make resume host-agnostic by pinning `global_tokens_per_step` and adapting `(batch_size, grad_accum)` + data cursor across world-size changes with zero duplicated or skipped tokens.
- Maintain 100% backwards compatibility with legacy flat `dcp_meta.json` and `DCP_LATEST` bundles.

**Non-Goals:**
- Multi-host fleet orchestrator / cloud provisioning loop (Phase 2).
- Modifying `gorgon_io` Rust crate interfaces.
- Supporting `ep_size` changes across resume.

## Architecture & Data Flows

### 1. Remote R2 Layout & Commit State Machine

```mermaid
flowchart TD
    Root["s3://bucket/ckpt/mvp/"]
    Lease["lease.json<br/>(owner_id, host_id, expires_at, fencing_token)"]
    Latest["COMMIT_LATEST<br/>('commit-00001200-3')"]
    Tags["tags/<br/>0.1.0-stable-27B -> commit-00001000-2"]
    C1["commit-00001000-2/<br/>*.distcp, .metadata, dcp_meta.json,<br/>data_cursor.json, commit_manifest.json,<br/>[weights.safetensors]"]
    C2["commit-00001200-3/<br/>*.distcp, .metadata, dcp_meta.json,<br/>data_cursor.json, commit_manifest.json,<br/>[weights.safetensors]"]

    Root --> Lease
    Root --> Latest
    Root --> Tags
    Root --> C1
    Root --> C2
    Latest -.-> C2
```

### 2. Fenced Immutable Commit Publication Sequence

```mermaid
sequenceDiagram
    participant Rank0 as Primary Rank (train_dist.py)
    participant DCP as AsyncDCPCheckpointer
    participant Lease as R2FencingLease (src/ops/fleet/lease.py)
    participant R2 as Cloudflare R2 / fsspec

    Rank0->>DCP: save(..., target=fresh_commit_dir or inactive_slot)
    DCP-->>Rank0: DCP future completes + dcp_meta.json written locally
    Rank0->>Rank0: write data_cursor.json + build commit_manifest.json (size + SHA-256)
    Rank0->>R2: upload payload files to ckpt/commit-<step:08d>-<token>/
    Rank0->>R2: upload commit_manifest.json to ckpt/commit-<step:08d>-<token>/
    Rank0->>R2: verify every manifest object exists & matches size_bytes
    Rank0->>Lease: verify_fencing_token(owner_id, fencing_token)
    Lease->>R2: read lease.json
    alt Stale token or mismatched owner
        Lease-->>Rank0: raise FencingTokenError (COMMIT_LATEST untouched)
    else Valid active lease
        Rank0->>R2: write ckpt/COMMIT_LATEST = "commit-<step:08d>-<token>\n" (strictly last)
        Rank0->>R2: prune unpinned commits beyond retain_commits (default 2) + tags/*
    end
```

### 3. Self-Healing Startup Restore Flow

```mermaid
flowchart TD
    Start["Startup (rank 0) with --r2-ckpt-uri"] --> CheckRemote{"Remote COMMIT_LATEST<br/>exists?"}
    CheckRemote -- No --> CheckLegacy{"Local has_resume_dcp<br/>or legacy remote?"}
    CheckLegacy -- Local valid --> UseLocalLegacy["Use local legacy/DCP_LATEST"]
    CheckLegacy -- Remote legacy --> PullLegacy["download_dir_if_exists (legacy)"]
    CheckLegacy -- Empty --> FreshRun["Start fresh at step 0"]

    CheckRemote -- Yes --> CheckLocal{"Local COMMIT_LATEST matches<br/>& all manifest SHA-256 pass?"}
    CheckLocal -- Yes --> UseLocal["Trust verified local commit"]
    CheckLocal -- No --> WipeLocal["Wipe local resume_root"]
    WipeLocal --> TryNewest["Download & verify COMMIT_LATEST"]
    TryNewest -- Pass --> Done["Local COMMIT_LATEST ready"]
    TryNewest -- Fail --> Fallback{"Prior commit-*<br/>in R2?"}
    Fallback -- Yes --> TryPrev["Download & verify previous commit-*<br/>(descending step, token)"]
    TryPrev -- Pass --> Done
    TryPrev -- Fail --> Fallback
    Fallback -- No --> RaiseErr["Raise RuntimeError (no verified commit)"]
```

## Decisions

### Decision 1: Single-Writer Fencing Lease (`src/ops/fleet/lease.py`)
- **Schema (`<r2_ckpt_uri>/lease.json`)**:
  ```json
  {
    "version": 1,
    "owner_id": "run-<uuid>",
    "host_id": "<hostname-or-pod-id>",
    "fencing_token": 3,
    "acquired_at": 1735420000.0,
    "renewed_at": 1735420300.0,
    "expires_at": 1735420900.0,
    "ttl_seconds": 600.0
  }
  ```
- **Operations (`R2FencingLease` class + `LeaseConflictError` / `FencingTokenError` exceptions)**:
  - `acquire(owner_id, host_id, ttl_seconds=600.0, now=None) -> LeaseRecord`: reads `lease.json` if present; if `expires_at > now` and `owner_id != current.owner_id`, raises `LeaseConflictError`. Otherwise writes `lease.json` with `fencing_token = (prev.fencing_token + 1) if prev else 1`. Uses conditional `If-None-Match` / `If-Match` via `r2_boto3_client` when targeting `s3://` if supported, and read-verify-write with ETag/read-back confirmation on generic `fsspec` (`memory://`, `file://`) so unit tests run hermetically without S3 mocks.
  - `renew(lease, ttl_seconds=None, now=None) -> LeaseRecord`: verifies current remote `lease.json` still matches `(owner_id, fencing_token)` (else raises `FencingTokenError`), updates `renewed_at` and `expires_at` while keeping `fencing_token` unchanged.
  - `verify(owner_id, fencing_token, now=None) -> LeaseRecord`: reads remote `lease.json`; raises `FencingTokenError` if missing, `owner_id` differs, `fencing_token` differs or remote token > caller's token, or lease is expired.
  - `release(owner_id, fencing_token) -> bool`: if remote `lease.json` still matches `(owner_id, fencing_token)`, marks `expires_at = 0.0` (preserving `fencing_token` so the next writer still increments monotonically instead of resetting to 1!).
- **Rationale**: Preserving `fencing_token` on release (setting `expires_at = 0.0` rather than deleting `lease.json`) guarantees strict global monotonicity across clean handoffs as well as crashes.
- **Alternative considered**: Deleting `lease.json` on clean exit. Rejected because a new host would reset `fencing_token` to 1, allowing an old zombie host with token 1 to collide.
- **Seam placement**: `src/ops/fleet/__init__.py` and `src/ops/fleet/lease.py` import only stdlib + `src.data.r2_sync` helpers (`_fs_for`, `read_json_if_exists`, `upload_json_atomic`). Registered in `tests/test_import_guard.py::PORTABLE_MODULES`.

### Decision 2: Immutable Commit Manifest & Publication (`src/data/r2_sync.py`)
- **Commit naming**: `commit-<step:08d>-<fencing_token>` (e.g. `commit-00001200-3`). Parsing regex: `^commit-(\d+)-(\d+)$`, sortable by `(step, fencing_token)`.
- **`commit_manifest.json` schema**:
  ```json
  {
    "version": 1,
    "commit_id": "commit-00001200-3",
    "global_step": 1200,
    "fencing_token": 3,
    "tokens_seen": 629145600,
    "global_tokens_per_step": 524288,
    "created_at": 1735420312.5,
    "data_cursor": {
      "epoch": 0,
      "shard_idx": 4,
      "sample_offset": 19200,
      "rng_state": { "...": "..." },
      "global_step": 1200,
      "tokens_seen": 629145600
    },
    "files": [
      { "path": ".metadata", "size_bytes": 12345, "sha256": "..." },
      { "path": "__0_0.distcp", "size_bytes": 98765432, "sha256": "..." },
      { "path": "dcp_meta.json", "size_bytes": 456, "sha256": "..." },
      { "path": "data_cursor.json", "size_bytes": 789, "sha256": "..." }
    ]
  }
  ```
- **Required artifact validation**: `build_commit_manifest(local_commit_dir, ...)` walks `local_commit_dir` (excluding `.tmp-*` and `commit_manifest.json` itself), computes `(size_bytes, sha256)` for each file, and asserts required files exist (`dcp_meta.json`, `data_cursor.json`, `.metadata`, and at least one `*.distcp` when DCP files are present; optional `weights.safetensors` + `weights.safetensors.config.json` are included whenever present).
- **Publication function (`publish_immutable_commit`)**:
  1. Write `data_cursor.json` and `commit_manifest.json` atomically in `local_commit_dir`.
  2. Upload all manifest files + `commit_manifest.json` to `<dst_uri>/<commit_id>/` (parallel payload upload via existing `upload_dir` / `fsspec`).
  3. Verify remotely (`verify_remote_commit_objects`): for every entry in `manifest["files"]` plus `commit_manifest.json`, confirm `fs.exists(remote)` and `fs.size(remote) == entry["size_bytes"]`.
  4. If a lease / `verify_fencing_fn` is provided, call it immediately before writing `COMMIT_LATEST`.
  5. Write `<dst_uri>/COMMIT_LATEST` containing `<commit_id>\n` strictly last.
  6. Run `prune_old_commits(dst_uri, retain=retain_commits)` (default `retain_commits=2`), preserving the newest `retain` verified commits plus any commit referenced by `<dst_uri>/tags/*` (plain text files containing `<commit_id>\n`, e.g. `tags/0.1.0-stable-27B`).
- **Background sync integration**: Extend `BackgroundCheckpointSync` with optional `commit_publish_fn` (or a dedicated commit-mode path) so `scripts/train_dist.py` can still overlap immutable commit uploads asynchronously while draining cleanly before preemption exit.

### Decision 3: Self-Healing Startup Restore & Emergency Save Isolation (`src/data/r2_sync.py`, `src/model/cuda_distributed.py`, `scripts/train_dist.py`)
- **Local verification (`verify_local_commit`)**: Given `local_dir` and expected `commit_id`, reads `commit_manifest.json`, checks every listed file exists with matching `size_bytes` and `sha256`.
- **Self-healing restore (`restore_verified_commit`)**:
  1. Read `<r2_ckpt_uri>/COMMIT_LATEST`. If absent, return `None` (caller falls back to legacy `DCP_LATEST` / flat `download_dir_if_exists`).
  2. Build candidate commit list: `[latest_commit_id]` followed by all other `commit-<step>-<token>` directories under `<r2_ckpt_uri>` sorted descending by `(step, fencing_token)`.
  3. Check if local `<resume_root>/COMMIT_LATEST` already equals `latest_commit_id` AND `verify_local_commit(resume_root / latest_commit_id)` passes. If yes, trust local state with zero download.
  4. Otherwise, wipe `<resume_root>` (removing stale/corrupted commit dirs and pointers safely) and iterate through candidate commits in descending order: download `<r2_ckpt_uri>/<cid>` into `<resume_root>/<cid>`, run `verify_local_commit(<resume_root>/<cid>)`; on first pass, atomically write `<resume_root>/COMMIT_LATEST = <cid>\n` and return metadata. On failure, delete the bad local dir and try the next prior commit. If no candidate verifies, raise `RuntimeError`.
- **Emergency `SIGTERM` save isolation (`src/model/cuda_distributed.py`)**:
  - Add `save_emergency(..., commit_dir=...)` or `emergency: bool = False` flag to `AsyncDCPCheckpointer.save(...)` (and a `commit_dir` override).
  - When `emergency=True`, `AsyncDCPCheckpointer` writes into a fresh temporary directory `<resume_root>/.tmp-emergency-<step:08d>-<uuid>` and only atomically renames it to `<resume_root>/commit-<step:08d>-<token>` (and updates `COMMIT_LATEST`) after `dcp.save` + `dcp_meta.json` succeed. Any existing valid local slot (`dcp-slot-a`, `dcp-slot-b`, or prior `commit-*`) is never touched during the write.
  - Extend `_resolve_dcp_slot(path)` in `src/model/cuda_distributed.py` to check `COMMIT_LATEST` -> `<path>/<commit_id>` first, then `DCP_LATEST` -> `<path>/<dcp-slot-a|b>`, then legacy flat `<path>`.

### Decision 4: Host-Agnostic Deterministic Resume (`src/train/stream.py`, `src/data/r2_shard_stream.py`, `scripts/train_dist.py`)
- **CLI / Invariant**:
  - Add `--global-tokens-per-step` (optional int) to `scripts/train_dist.py`. When omitted on a fresh run, compute `global_tokens_per_step = args.batch_size * cfg.seq_len * args.grad_accum * pcfg.dp_size`.
  - Persist `global_tokens_per_step` in `dcp_meta.json` and `commit_manifest.json`.
  - On resume, read pinned `global_tokens_per_step` from the restored manifest/meta (if `--global-tokens-per-step` is also explicitly passed and disagrees, raise `ValueError`).
  - Helper `derive_host_batch_config(global_tokens_per_step, seq_len, dp_size, preferred_batch_size) -> tuple[int, int]`:
    - Checks `global_tokens_per_step % (seq_len * dp_size) == 0` (else raises `ValueError`).
    - Computes `samples_per_rank_per_step = global_tokens_per_step // (seq_len * dp_size)`.
    - Picks the largest `batch_size <= preferred_batch_size` that divides `samples_per_rank_per_step` (or `preferred_batch_size` directly if it divides cleanly), and sets `grad_accum = samples_per_rank_per_step // batch_size`.
    - Guarantees `batch_size * seq_len * grad_accum * dp_size == global_tokens_per_step`.
- **Cursor & `MicroBatchStream` adaptation**:
  - `commit_manifest.json` and `data_cursor.json` persist `epoch`, `shard_idx`, `sample_offset`, `rng_state`, `global_step`, `tokens_seen`, plus the full `shard_cursor` and `data_state`.
  - In `src/train/stream.py`: add `adapt_state_dict_for_host(state, *, new_batch_size, new_grad_accum, new_dp_size, loader)` (or allow `load_state_dict(..., allow_host_topology_change=True)` when `global_tokens_per_step` matches):
    - Verifies `seed`, `seq_len` / stage structure, and `global_tokens_per_step` match.
    - Adapts `R2ShardStreamLoader` cursor via `adapt_cursor_for_world_size(cursor)` (which already computes `global_consumed = old_offset * old_dp_size`, `new_offset = global_consumed // new_dp_size`, and updates `shard_idx`, `dp_size`, `dp_rank`, and `batch_size`).
    - Recomputes `micro_in_stage`, `global_micro`, and `batches_into_epoch` consistently with `new_grad_accum` and `new_batch_size` (`new_global_micro = step * new_grad_accum`, `new_batches_into_epoch = new_offset // new_batch_size`), and restores the loader directly via `seek_cursor(adapted_cursor)` so the next yielded batch begins at the exact next unconsumed sample across all ranks with zero duplicated or skipped tokens.

### Config / CLI Flags (`scripts/train_dist.py`)
- `--immutable-r2-commits / --no-immutable-r2-commits` (default: enabled automatically when `--r2-ckpt-uri` is set; opt-out flag available for legacy tests)
- `--r2-retain-commits <int>` (default: `2`)
- `--r2-milestone-tag <str>` (optional named milestone tag to pin on completion, e.g. `0.1.0-stable-27B`)
- `--r2-lease-ttl-seconds <float>` (default: `600.0`)
- `--r2-owner-id <str>` / `--r2-host-id <str>` (optional overrides; default to generated UUID + `socket.gethostname()`)
- `--global-tokens-per-step <int>` (optional pinned invariant; derived from `(batch_size, seq_len, grad_accum, dp_size)` when unset)

## Risks / Trade-offs

- **[Risk] Object-store eventual consistency or non-atomic `lease.json` write on S3/R2 without conditional PUT** → Mitigation: Use S3 `If-None-Match` / `If-Match` preconditions via `r2_boto3_client` when on `s3://` (R2 supports conditional `PutObject` with `If-None-Match` / `If-Match`), and always re-read `lease.json` immediately before flipping `COMMIT_LATEST`.
- **[Risk] SHA-256 hashing multi-GB `.distcp` files on startup or commit adds latency** → Mitigation: Use streaming 1 MiB chunked `sha256_file` (already in `src/data/r2_sync.py`) in parallel across files on rank 0; on commit, hash inside the background sync thread after `AsyncDCPCheckpointer` commits locally so GPU training steps are not stalled.
- **[Risk] `global_consumed` not divisible by `new_dp_size` or `new_offset` not divisible by `new_batch_size` on arbitrary host resize** → Mitigation: Because `global_tokens_per_step` is pinned as a run invariant and `derive_host_batch_config` enforces `batch_size * grad_accum * dp_size == global_tokens_per_step // seq_len`, every completed optimizer step consumes an exact multiple of `new_dp_size * new_batch_size` samples, making `new_offset` and `new_batches_into_epoch` exact integers; any non-divisible configuration fails fast with `ValueError`.
- **[Risk] Legacy tests or existing R2 buckets without `COMMIT_LATEST` break** → Mitigation: `_resolve_dcp_slot` and startup restore explicitly fall back from `COMMIT_LATEST` → `DCP_LATEST` → legacy flat `dcp_meta.json`.

## Migration Plan

1. Deploy code with full backwards compatibility for existing `DCP_LATEST` and flat `dcp_meta.json` bundles.
2. Existing runs resuming from a legacy R2 bucket will bootstrap the legacy bundle on first startup and publish subsequent checkpoints as immutable `commit-<step:08d>-<fencing_token>/` directories with `COMMIT_LATEST`.
3. Rollback: pass `--no-immutable-r2-commits` to revert to legacy mutable R2 mirroring without changing local DCP format.
