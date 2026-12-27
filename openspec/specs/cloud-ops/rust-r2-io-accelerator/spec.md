## Purpose
Define the standalone `extensions/gorgon-io/` Rust `PyO3` + Apache Arrow `object_store` + `tokio` Cloudflare R2 multipart checkpoint upload and parallel shard prefetching accelerator behind `r2_sync.py` and `r2_shard_stream.py` with `GORGON_DISABLE_RUST_IO=1` fallback (`#609`).

# Delta for `cloud-ops/rust-r2-io-accelerator`

## Requirements

### Requirement: Auto-Detected Rust R2 Accelerator with Portable Fallback
`src/data/r2_sync.py` and `src/data/r2_shard_stream.py` SHALL automatically use the `gorgon_io` Rust extension when installed for `s3://` URIs, and SHALL fall back transparently to the pure-Python `fsspec` implementation when `gorgon_io` is unavailable, when `GORGON_DISABLE_RUST_IO=1` is set, or when accessing non-`s3://` URIs (`file://`, `memory://`, bare local paths).

#### Scenario: Kill-switch forces pure-Python fallback
- **WHEN** `GORGON_DISABLE_RUST_IO=1` is set in the environment
- **THEN** R2 checkpoint uploads and shard streaming SHALL bypass `gorgon_io` and execute via the pure-Python `fsspec` path with identical outputs.

#### Scenario: Portable import guard preserved
- **WHEN** `tests/test_import_guard.py` inspects `src/data/r2_sync.py` and `src/data/r2_shard_stream.py`
- **THEN** neither module SHALL import `torch`, `mlx`, or `bitsandbytes`, and `gorgon_io` SHALL be imported lazily only inside I/O execution paths.

### Requirement: Split R2 Credential Isolation
The Rust R2 accelerator SHALL resolve credentials and endpoint using `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT_URL_S3` (or `R2_ENDPOINT`), and `R2_DEFAULT_REGION` (defaulting to `"auto"`), falling back to `AWS_*` variables only when `R2_*` credentials are unset.

#### Scenario: Software Heritage AWS credentials remain isolated
- **WHEN** both `R2_*` and `AWS_*` environment variables are present
- **THEN** `gorgon_io` SHALL authenticate strictly with the `R2_*` credentials and endpoint and SHALL NOT use `AWS_*` values.

### Requirement: Concurrent Multipart Payload Upload with Atomic Pointer-Last Ordering
When uploading a checkpoint directory to R2, the accelerator SHALL upload non-pointer payload files concurrently using multipart uploads while skipping `.tmp-*` artifacts, and SHALL upload pointer/commit files (`manifest.json`, `consolidation_manifest.json`, `dcp_meta.json`, `COMMIT`, `LATEST`) sequentially only after every payload upload succeeds, with `LATEST` always uploaded last.

#### Scenario: Failed payload upload prevents pointer publication
- **WHEN** any payload file multipart upload fails after bounded retries
- **THEN** the upload operation SHALL return an error
- **AND** none of `manifest.json`, `consolidation_manifest.json`, `dcp_meta.json`, `COMMIT`, or `LATEST` SHALL be uploaded.

### Requirement: Parallel Shard Prefetching with Streaming SHA-256 and Elastic Cursor Parity
The Rust shard prefetcher SHALL download upcoming `.bin` shards into atomic `.tmp-*` files on local ephemeral disk via concurrent HTTP range requests, verify optional SHA-256 digests in a single pass before atomic rename, enforce bounded LRU local cache limits, and yield NumPy batches byte-identical to the pure-Python `R2ShardStreamLoader` across elastic `(shard_idx, sample_offset, rng_state)` cursor saves and restores.

#### Scenario: Bit-identical elastic resume between Rust and Python loaders
- **WHEN** a shard stream is stopped mid-epoch, its cursor is persisted, and a fresh loader resumes from that cursor under `gorgon_io` vs. `GORGON_DISABLE_RUST_IO=1`
- **THEN** both loaders SHALL yield byte-identical `(inputs, targets)` batches with zero duplicate or skipped tokens.

### Requirement: Isolation from Harness Workspace Unsafe Lint
The `gorgon-io` crate SHALL live in `extensions/gorgon-io/` outside `harness/` so `harness/Cargo.toml` retains workspace-wide `unsafe_code = "forbid"` without exemption while `gorgon-io` builds as an `abi3-py310` Python wheel via `maturin`.

#### Scenario: Harness workspace remains zero-unsafe
- **WHEN** `extensions/gorgon-io/` is added to the repository
- **THEN** `harness/Cargo.toml` SHALL NOT add `gorgon-io` as a workspace member and SHALL keep `[workspace.lints.rust] unsafe_code = "forbid"` unchanged.
