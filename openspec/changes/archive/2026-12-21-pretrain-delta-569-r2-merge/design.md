# Design

## Context

See [proposal.md](proposal.md) for motivation and scope (`#570`, building on `#569` and `#576`/`#581`).

The baseline 62.93B-token corpus (`54.56B` Stage A + `8.37B` Stage B) is already packed with the frozen `49,152`-vocab BBPE tokenizer (`s3://gorgon-training/tokenizer/tokenizer.json`) into `part-00000`, `part-00001`, ... shards under `stage1-8k`, `stage2-32k`, and `stage3-64k` on Cloudflare R2. Existing code in `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`, and `scripts/cloud_pod.py` already provides:
- Registry entries for `stack-github-issues`, `finepdfs-edu`, `commitpackft`, and the 4 new `UPSTREAM_OFFICIAL_DOCS` repos (`nodejs-docs`, `nextjs-docs`, `docker-docs`, `llvm-docs`) in `src/data/corpus_registry.py`.
- Row-level permissive SPDX filtering (`is_permissive_spdx()`), `commitpack_new_offset` preservation across `scrub_secrets()` (`src/data/datatrove_pipeline.py:124-136`), cross-source MinHash dedup, default-on `#498` canary decontamination, and `strict=True` + mid-stream transient retry/resume (`_is_transient_stream_error`, `_backoff_delay`, `skip_rows`).
- Initial `--only-sources`, `merge_delta_manifest`, and `publish_delta_shards_atomic` primitives (`#576`/`#581`).
- RunPod provisioning with `volumeMountPath="/workspace"`, split `R2_*`/`AWS_*` credentials, and `build_self_terminating_command` in `scripts/cloud_pod.py`.

Five specific engineering gaps block safe end-to-end execution of `#570` and are closed by this design:
1. **Shard name collision**: `run_tokenization_packing` hardcodes `part-{global_shard_idx:05d}`, colliding with existing `part-00000` shards in R2 stage manifests.
2. **Incomplete delta merge**: `publish_delta_shards_atomic` only handles local `delta_dir` and `s3://` targets (breaking `memory://` fsspec tests), does not validate/populate `.bounds`/`.domains` checksums (`bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`) or token-length alignment, and `merge_delta_manifest` drops/omits top-level `has_domains`, `domain_map`, `fim_metadata`, `decontamination`, `blend_weights`, and per-shard `source` provenance.
3. **Missing `UPSTREAM_OFFICIAL_DOCS` stager**: No portable tool exists to shallow-clone and extract the documentation subtrees of `nodejs-docs`, `nextjs-docs`, `docker-docs`, and `llvm-docs` into `--official-docs-dir`.
4. **Missing sidecar alignment smoke verifier**: `src/data/r2_shard_stream.py` streams `.bin` only and does not verify `.bounds` and `.domains` alignment or checksums across merged manifests.
5. **False idle-timeout kill on RunPod data pods**: `scripts/cloud_pod.py::build_self_terminating_command` monitors `GORGON_HEARTBEAT_FILE` (which training writes, not `build_corpus.py`), causing healthy >30-minute extraction/packing pods to be killed by the internal watchdog.

## Goals / Non-Goals

**Goals:**
- Keep all new Python code strictly above the hardware seam (`src/model/interface.py` — zero `torch`/`mlx`/`bitsandbytes` imports), registering any new portable module in `tests/test_import_guard.py::PORTABLE_MODULES`.
- Enable deterministic, collision-free, append-only delta shard builds and atomic manifest-last R2 merges for `stage1-8k` (Stage A delta) and both `stage2-32k` + `stage3-64k` (Stage B delta).
- Provide hermetic offline unit/integration tests covering all 5 gaps over `memory://` / local fsspec URIs without requiring live RunPod or R2 credentials in CI, plus live-ready CLI entrypoints for RunPod execution and R2 smoke verification.

**Non-Goals:**
- Retraining `tokenizer.json` or re-packing existing `part-XXXXX` shards.
- Modifying `R2ShardStreamLoader`'s training-loop `PackedLoader` hot path (sidecar alignment verification lives in an explicit verification helper/CLI rather than slowing every training batch).

## Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Staging["1. Official Docs Staging (Portable)"]
        OD["src/data/official_docs_stager.py<br/>--only-doc-sources nodejs-docs,nextjs-docs,docker-docs,llvm-docs"]
        ODOut["s3://gorgon-training/data/official-docs-delta-569/<br/>(.jsonl.gz + manifest.json)"]
        OD --> ODOut
    end

    subgraph StageA["2. Stage A Delta (RunPod Offload)"]
        AIn["--stage base --pretokenize<br/>--only-sources stack-github-issues,finepdfs-edu,official-docs<br/>--official-docs-dir ..."]
        AClean["s3://gorgon-training/data/cleaned/base-delta-569/<br/>(SPDX + scrub + MinHash + #498 canary, zero_overlap_verified: true)"]
        APack["--tokenize-pack --fim-mode ast<br/>--tokenizer s3://.../tokenizer.json<br/>--shard-prefix delta-569-stage1-part- --seq-len 8192"]
        AMerge["publish_delta_shards_atomic<br/>-> stage1-8k/manifest.json"]
        ODOut --> AIn --> AClean --> APack --> AMerge
    end

    subgraph StageB["3. Stage B Delta (RunPod Offload)"]
        BIn["--stage anneal --pretokenize<br/>--only-sources commitpackft,official-docs-anneal<br/>--official-docs-dir ..."]
        BClean["s3://gorgon-training/data/cleaned/anneal-delta-569/<br/>(SPDX + scrub preserving commitpack_new_offset + MinHash + #498)"]
        BPack2["--tokenize-pack --fim-mode ast<br/>--shard-prefix delta-569-stage2-part- --seq-len 32768"]
        BPack3["--tokenize-pack --fim-mode ast<br/>--shard-prefix delta-569-stage3-part- --seq-len 65536"]
        BMerge2["publish_delta_shards_atomic<br/>-> stage2-32k/manifest.json"]
        BMerge3["publish_delta_shards_atomic<br/>-> stage3-64k/manifest.json"]
        ODOut --> BIn --> BClean
        BClean --> BPack2 --> BMerge2
        BClean --> BPack3 --> BMerge3
    end

    subgraph Verify["4. Smoke Verification & Pod Teardown"]
        Smoke["python -m src.data.r2_shard_stream --verify-uri ...<br/>(max_cache_shards=2, .bin/.bounds/.domains alignment + SHA-256)"]
        Exit["cloud_pod.py EXIT trap<br/>runpodctl remove pod / GraphQL podTerminate -> TERMINATED"]
        AMerge --> Smoke
        BMerge2 --> Smoke
        BMerge3 --> Smoke
        Smoke --> Exit
    end
```

## Decisions

### Decision 1: Explicit `--shard-prefix` on `run_tokenization_packing` rather than auto-renumbering at merge time
- **Choice**: Add `shard_prefix: str = "part-"` (and optional `source_tag: Optional[str] = None`) to `run_tokenization_packing` in `src/data/datatrove_pipeline.py` and `--shard-prefix` to `scripts/build_corpus.py`. Validate that `shard_prefix` is non-empty and contains no path separators (`/`, `\`, `..`). Use stage-scoped prefixes (`delta-569-stage1-part-`, `delta-569-stage2-part-`, `delta-569-stage3-part-`).
- **Rationale**: Explicit prefixes make delta shard provenance immediately legible in R2 object listings, prevent accidental overwrites of `part-00000`, and keep idempotent re-runs safe (re-merging the same `delta-569-stage1-part-00000` with identical `sha256` and `n_tokens` is a no-op in `merge_delta_manifest`).
- **Alternative considered**: Auto-renumbering `part-00000` to `part-{N+1}` inside `publish_delta_shards_atomic`. Rejected because retries after a partial upload would create duplicate shards with different numbers, breaking idempotency.

### Decision 2: Full fsspec support + sidecar integrity & metadata merge in `publish_delta_shards_atomic` / `merge_delta_manifest`
- **Choice**:
  - Use `_fs_for()` in `publish_delta_shards_atomic` for both `delta_dir` and `target_stage_uri` so `s3://`, `memory://`, and local paths share one code path.
  - Before uploading any payload, verify for every delta shard that `.bin`, `.bounds`, and `.domains` exist, that `bin_bytes % 2 == 0` and `bin_bytes // 2 == bounds_bytes == domains_bytes`, and compute/populate `sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`, and `n_tokens`.
  - In `merge_delta_manifest`, accept optional `delta_manifest_meta: Optional[Dict[str, Any]] = None` (passed automatically by `publish_delta_shards_atomic`) so `has_domains`, `domain_map`, `fim_metadata`, `decontamination` (`zero_overlap_verified: bool(base_ok and delta_ok)`), and rebalanced `blend_weights` are merged/preserved rather than dropped.
  - Upload all `.bin`, `.bounds`, `.domains` files to `target_stage_uri` strictly before calling `upload_json_atomic(merged, manifest_uri)` (or local `os.replace`).
  - Add repeatable `--delta-merge-target <stage_name>=<uri>` in `scripts/build_corpus.py` alongside existing `--delta-merge-uri` / `--delta-stage-name` for backward compatibility.
- **Alternative considered**: Leaving `publish_delta_shards_atomic` local-only for `delta_dir`. Rejected because RunPod pods with bounded `/workspace` scratch may stream delta shards directly to a staging R2 prefix before merging.

### Decision 3: Portable `src/data/official_docs_stager.py` for `UPSTREAM_OFFICIAL_DOCS`
- **Choice**: Create `src/data/official_docs_stager.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining per-repo documentation subtrees (`OFFICIAL_DOCS_SUBPATHS`, e.g., `nodejs-docs` -> `("doc/api",)`, `nextjs-docs` -> `("docs",)`, `docker-docs` -> `("content",)`, `llvm-docs` -> `("llvm/docs", "clang/docs")`), supporting `--only-doc-sources` and optional local mirror overrides (`local_mirrors: dict[str, Path]`) for hermetic tests, using `git clone --depth 1 --filter=blob:none --sparse` for live fetches, and emitting `.jsonl.gz` + `manifest.json` directly consumable by `iter_official_docs_records`. Wire `--stage-official-docs` and `--only-doc-sources` into `scripts/build_corpus.py`.
- **Rationale**: Keeps license provenance strictly tied to `UPSTREAM_OFFICIAL_DOCS_LICENSES`, avoids cloning gigabytes of `llvm-project` C++ compiler source when only `llvm/docs` + `clang/docs` are needed, and enables 100% offline unit testing.
- **Alternative considered**: Ad-hoc bash `git clone` in RunPod scripts. Rejected because it is untestable, error-prone on large monorepos (`llvm-project`, `nodejs/node`), and duplicates license mapping outside `corpus_registry.py`.

### Decision 4: Dedicated `verify_merged_stage_shards` helper + CLI in `src/data/r2_shard_stream.py`
- **Choice**: Add `verify_merged_stage_shards(data_uri, *, seq_len, batch_size=2, max_batches=2, max_cache_shards=2, verify_all_sidecars=False, sample_shards=4, require_zero_overlap=True) -> dict` and an `if __name__ == "__main__":` CLI (`--verify-uri`, `--seq-len`, `--max-batches`, `--sample-shards`, `--verify-all-sidecars`) in `src/data/r2_shard_stream.py`.
- **Rationale**: Exercises the real `R2ShardStreamLoader(verify_checksums=True, max_cache_shards=2)` bounded-cache path on merged manifests AND explicitly checks `.bin`, `.bounds`, and `.domains` presence, exact token-length alignment (`bin_bytes // itemsize == bounds_bytes == domains_bytes`), `sha256`/`bounds_sha256`/`domains_sha256` digests (always checking all delta shards from `delta_merges` plus a sample of baseline shards), `has_domains: True`, and `decontamination.zero_overlap_verified: True`.

### Decision 5: Process-liveness heartbeat mode in `scripts/cloud_pod.py::build_self_terminating_command`
- **Choice**: Add `heartbeat_mode: str = "file"` (`"file"` default for training pods; `"process"` for non-training data-pipeline pods) and a helper `build_delta_569_offload_command(...)` in `scripts/cloud_pod.py` (plus `--heartbeat-mode {file,process}` on `cloud_pod.py launch`). In `"process"` mode, while `kill -0 "${_GORGON_CHILD_PID}"` succeeds and the child process is making progress (stdout/stderr activity or alive within `max_runtime`), the watchdog touches `${GORGON_HEARTBEAT_FILE}` on each poll interval; if the child exits (0 or non-zero) or `SIGTERM`/`INT` arrives, `_gorgon_on_exit` runs immediately and calls `_gorgon_terminate_pod` to reach `TERMINATED`.
- **Rationale**: Eliminates the false 30-minute idle-kill bug on long data extraction/packing jobs without changing default training-pod watchdog behavior.

## Risks / Trade-offs

- **Large upstream monorepos (`llvm/llvm-project`, `nodejs/node`)** -> Mitigated by `git clone --depth 1 --filter=blob:none --sparse` restricted to doc subtrees (`llvm/docs`, `clang/docs`, `doc/api`, `docs`, `content`), keeping disk and network usage small.
- **Stage B `seq_len` difference between `stage2-32k` (`32768`) and `stage3-64k` (`65536`)** -> Pack the cleaned `anneal-delta-569` partition twice from the same R2 cleaned output: once with `--seq-len 32768 --shard-prefix delta-569-stage2-part-` merged into `stage2-32k`, and once with `--seq-len 65536 --shard-prefix delta-569-stage3-part-` merged into `stage3-64k`. This avoids re-extracting or re-cleaning while guaranteeing exact sequence-length packing per WSD stage.
- **Partial R2 upload on transient network failure** -> Mitigated by manifest-last publication (`upload_json_atomic` runs strictly after all `.bin`, `.bounds`, `.domains` uploads succeed) and idempotent `merge_delta_manifest` retries.
- **RunPod credential leakage or stale pods** -> Mitigated by existing split `R2_*`/`AWS_*` env injection, `volumeMountPath=/workspace`, and verified `TERMINATED` teardown in the `EXIT` trap.

## Migration Plan

1. Implement and unit-test all 5 code gaps locally (hermetic offline tests over `memory://` / `tmp_path` + `tests/test_import_guard.py`).
2. Run the official-docs stager for `nodejs-docs,nextjs-docs,docker-docs,llvm-docs` and upload staged snapshots to `s3://gorgon-training/data/official-docs-delta-569/` (on RunPod pod).
3. Launch RunPod data pod(s) via `scripts/cloud_pod.py launch --wrap-command ... --heartbeat-mode process` to execute:
   - Stage A delta (`--stage base --pretokenize --only-sources stack-github-issues,finepdfs-edu,official-docs`) -> `s3://gorgon-training/data/cleaned/base-delta-569/` -> AST-FIM pack (`--seq-len 8192 --shard-prefix delta-569-stage1-part-`) -> atomic merge into `stage1-8k`.
   - Stage B delta (`--stage anneal --pretokenize --only-sources commitpackft,official-docs-anneal`) -> `s3://gorgon-training/data/cleaned/anneal-delta-569/` -> AST-FIM pack (`--seq-len 32768 --shard-prefix delta-569-stage2-part-`) -> atomic merge into `stage2-32k` AND (`--seq-len 65536 --shard-prefix delta-569-stage3-part-`) -> atomic merge into `stage3-64k`.
4. Run `python -m src.data.r2_shard_stream --verify-uri ...` across `stage1-8k`, `stage2-32k`, and `stage3-64k` and confirm `TERMINATED` pod teardown.
5. Update `docs/feature-matrix.md` (`DATA-7`) and `docs/test-plan.md` with merged token counts/R2 URIs and test coverage.
6. **Rollback**: Because delta shards are strictly append-only (`delta-569-*`) and baseline `part-XXXXX` shards are never mutated, rollback is a single atomic restore of the previous `manifest.json` snapshot per stage.
