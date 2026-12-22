# Proposal

## Why

The existing 62.93B-token clean-license pretrain/anneal corpus (`54.56B` Stage A + `8.37B` Stage B across `stage1-8k`, `stage2-32k`, `stage3-64k`, and `data/val/`) is already tokenized on Cloudflare R2 with the frozen `49,152`-vocab BBPE tokenizer (`s3://gorgon-training/tokenizer/tokenizer.json`). Issue `#569` expanded the registry with new clean-license Stage A/B sources (`bigcode/the-stack-github-issues`, `HuggingFaceFW/finepdfs-edu`, `bigcode/commitpackft`, and 4 new `UPSTREAM_OFFICIAL_DOCS` repos), and `#581`/`#576` added initial `--only-sources` and `publish_delta_shards_atomic` primitives—but several concrete pipeline gaps currently prevent running an incremental delta build and atomic R2 merge for `#570` without colliding with existing `part-XXXXX` shards, missing staged official docs, losing sidecar/manifest provenance, or hitting false idle-watchdog kills on RunPod data pods.

## What Changes

- **Explicit Scope (GitHub `#570`, building on `#569` and `#576`/`#581`)**:
  - **Collision-free append-only delta shard packing & atomic R2 merge**: Add configurable `shard_prefix` (e.g., `delta-569-stage1-part-`) to `run_tokenization_packing` and `scripts/build_corpus.py`, make `publish_delta_shards_atomic` support local and fsspec/R2 (`s3://`, `memory://`) delta and target URIs, validate `.bin`/`.bounds`/`.domains` existence + exact token-length alignment + SHA-256 digests (`sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`), preserve/merge manifest metadata (`has_domains`, `domain_map`, `fim_metadata`, `decontamination.zero_overlap_verified`, `blend_weights`, per-shard `source` provenance), and support merging Stage B deltas into both `stage2-32k` and `stage3-64k`.
  - **Automated `UPSTREAM_OFFICIAL_DOCS` snapshot staging**: Add a portable stager module (`src/data/official_docs_stager.py`, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI hook to shallow-clone/extract documentation subtrees for `nodejs-docs`, `nextjs-docs`, `docker-docs`, and `llvm-docs` (or any `--only-doc-sources` subset of `UPSTREAM_OFFICIAL_DOCS`) into a staged local/R2 directory consumable by `--official-docs-dir` with accurate `UPSTREAM_OFFICIAL_DOCS_LICENSES` provenance.
  - **Bounded-cache streaming smoke verification of `.bin`, `.bounds`, and `.domains`**: Add a `verify_merged_stage_shards` helper and CLI entrypoint (`python -m src.data.r2_shard_stream --verify-uri ...`) that streams sample batches with `R2ShardStreamLoader(..., verify_checksums=True, max_cache_shards=2)` and verifies `.bin`, `.bounds`, and `.domains` presence, exact token-length equality, SHA-256 checksums, and `decontamination.zero_overlap_verified: true` across merged `stage1-8k`, `stage2-32k`, and `stage3-64k` manifests.
  - **RunPod data-job offload & safe self-termination**: Fix `scripts/cloud_pod.py` `build_self_terminating_command` so long-running data-pipeline jobs that do not emit training `heartbeat.json` updates can keep the internal watchdog alive (via optional command-liveness heartbeat or background progress heartbeat) while still terminating immediately to `TERMINATED` on completion, error, or genuine hang after atomic manifest-last R2 upload.
  - **Delta-569 execution & living documentation**: Provide reproducible delta-569 RunPod offload commands/helpers for Stage A (`stack-github-issues`, `finepdfs-edu`, new `official-docs` -> `s3://gorgon-training/data/cleaned/base-delta-569/` -> `stage1-8k`) and Stage B (`commitpackft` with preserved `commitpack_new_offset`, expanded `official-docs-anneal` -> `s3://gorgon-training/data/cleaned/anneal-delta-569/` -> `stage2-32k` + `stage3-64k`), and update `docs/feature-matrix.md` (`DATA-7`) and `docs/test-plan.md`.
- **Non-Goals**:
  - Retraining or modifying the frozen `49,152`-vocab BBPE tokenizer (`s3://gorgon-training/tokenizer/tokenizer.json`).
  - Re-extracting, re-tokenizing, or mutating existing `part-XXXXX` shards in the 62.93B-token baseline corpus or `data/val/`.
  - Post-training (SFT/DPO/RLVR) corpus builds or model training runs.
  - Touching `src/model/` backends, `harness/`, or `src/lsp/` (all new code stays strictly above the hardware seam with zero `torch`/`mlx` imports).

## Capabilities

### New Capabilities
<!-- None — all behavioral additions extend existing data and cloud-ops capabilities. -->

### Modified Capabilities
- `data/pretrain-and-anneal-corpus`: Extend incremental delta merge with collision-free append-only shard naming, fsspec-agnostic delta/target URIs, full sidecar checksum & metadata merging, multi-stage (`stage2-32k` + `stage3-64k`) Stage B publishing, automated `UPSTREAM_OFFICIAL_DOCS` snapshot staging, and bounded-cache `.bin`/`.bounds`/`.domains` smoke verification via `src/data/r2_shard_stream.py`.
- `data/ast-fim-packing`: Extend bounded-memory streaming chunked AST-FIM packing to support configurable `shard_prefix` and shard `source` provenance tags for collision-free append-only delta shards.
- `cloud-ops/runpod-provisioning`: Extend in-pod self-termination wrapper to support data-pipeline liveness heartbeats (preventing false idle-timeout kills during long extraction/packing jobs) while preserving immediate `TERMINATED` teardown on completion, failure, or genuine stall.

## Impact

- **Code**:
  - `src/data/official_docs_stager.py` (new portable module, registered in `tests/test_import_guard.py::PORTABLE_MODULES`)
  - `src/data/datatrove_pipeline.py` (`run_tokenization_packing`, `merge_delta_manifest`, `publish_delta_shards_atomic`)
  - `src/data/r2_shard_stream.py` (`verify_merged_stage_shards` + CLI `--verify-uri`)
  - `scripts/build_corpus.py` (`--shard-prefix`, `--stage-official-docs`, `--only-doc-sources`, repeatable `--delta-merge-target`)
  - `scripts/cloud_pod.py` (`build_self_terminating_command` liveness mode + delta-569 RunPod offload command builder)
- **Tests**:
  - `tests/test_import_guard.py`
  - `tests/test_datatrove_pipeline.py` (or existing delta/pipeline test module)
  - `tests/test_r2_shard_stream.py`
  - `tests/test_cloud_pod.py`
- **Docs**:
  - `docs/feature-matrix.md` (`DATA-7`)
  - `docs/test-plan.md`
- **External / Cloud Systems**:
  - Cloudflare R2 (`s3://gorgon-training/data/cleaned/{base,anneal}-delta-569/`, `s3://gorgon-training/data/official-docs-delta-569/`, and atomic manifest updates in `stage1-8k`, `stage2-32k`, `stage3-64k`)
  - RunPod compute pods via `scripts/cloud_pod.py` (`volumeMountPath=/workspace`, split `R2_*`/`AWS_*` credentials)
