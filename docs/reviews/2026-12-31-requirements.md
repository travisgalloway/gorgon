# Requirements Audit Report — 2026-12-31

## Scope

- **Date:** 2026-12-31
- **Repository:** `travisgalloway/gorgon`
- **Scope:** Closed `COMPLETED` issues in the last 90 days (`2026-10-02` to `2026-12-30`) + all `Shipped` rows in `docs/feature-matrix.md`
- **Pass R1:** `211 criteria / 88 closed COMPLETED issues (49 with criteria, 39 no-criteria) + 156 Shipped matrix rows` → `15` findings

## Findings

1. **`REQ-65307f00`** — `results/harness_benchmark.jsonl` (`issue:#427`) · `criterion-unmet` · **high** · `CONFIRMED`
   - **Evidence:** Live multi-turn Rust `gorgon` E2E criterion unmet: `results/harness_benchmark.jsonl` timed out (`total_turns=0`), `results/candle_throughput.json` `gorgon_run_live_metal` returned `returncode=2`, `harness_dry_run_benchmark.json` used `backend="scripted"`; Linux/Windows runs unrecorded.
   - **Disposition:** `ticketed as #663` (commented on `#427`; `openspec/changes/live-harness-e2e-benchmark/`).

2. **`REQ-7941ad7a`** — `docs/benchmarks.md:427` (`issue:#595`) · `criterion-unmet` · **high** · `CONFIRMED`
   - **Evidence:** Post-RLVR Soft-MTP acceptance-rate lift (`>= 45–60%`) and ReplaySSM parity still marked `*Hardware-pending* (#574)` in `docs/benchmarks.md:427` after `#574` closed on `2026-12-30`.
   - **Disposition:** `ticketed as #664` (commented on `#595`; `openspec/changes/soft-mtp-010-benchmark/`).

3. **`REQ-fcecdbff`** (deduped with `DOC-3`) — `docs/feature-matrix.md:185` (`ENGINE-1..10`) · `matrix-overclaims` · **high** · `CONFIRMED`
   - **Evidence:** Retired `swift/engine/` rows still listed as `Shipped`.
   - **Disposition:** `fixed in working tree (marked Deprecated in docs/feature-matrix.md & docs/test-plan.md)`.

4. **`REQ-09a4a334`** — `docs/training-runs/README.md` (`issue:#573`) · `criterion-unmet` · **medium** · `CONFIRMED`
   - **Evidence:** Missing Stage 3 `0.1.0-base` dated pretraining run record in `docs/training-runs/` and Trackio curves in `docs/benchmarks.md`.
   - **Disposition:** `ticketed as #665` (commented on `#573`; `openspec/changes/stage3-pretrain-run-record/`).

5. **`REQ-74533152`** — `docs/benchmarks.md` (`issue:#553`) · `criterion-unmet` · **medium** · `CONFIRMED`
   - **Evidence:** Missing S* (`--tts-candidates`) vs. single-shot pass@1 uplift and latency comparison on shipped `0.1.0` weights.
   - **Disposition:** `ticketed as #666` (commented on `#553`; `openspec/changes/tts-s-star-010-benchmark/`).

6. **`REQ-12069aeb`** — `docs/training-runs/2026-12-30-0.1.0-stage4-post-train.md:149` (`issue:#587`) · `criterion-unmet` · **medium** · `CONFIRMED`
   - **Evidence:** Live Stage 4 run doc records `POST /v2/pods` returning HTTP 422 on RunPod's updated schema, forcing `RUNPOD_API_MODE=graphql`.
   - **Disposition:** `reported` (vetoed at gate — no further investment in the Python codebase).

7. **`REQ-38106883`** (deduped with `SERVE-8`) — `docs/feature-matrix.md:141` (`SERVE-8`) · `matrix-overclaims` · **medium** · `CONFIRMED`
   - **Evidence:** `src/serve/grammar.py` has zero non-test importers/callers.
   - **Disposition:** `fixed in working tree (marked Deprecated in docs/feature-matrix.md; Python serving deprecated)`.

8. **`REQ-8fcd407f`** (deduped with `closure-D` `HARNESS-7`) — `docs/feature-matrix.md:229` (`HARNESS-7` dup) · `matrix-overclaims` · **medium** · `CONFIRMED`
   - **Evidence:** Duplicate `HARNESS-7` ID and open-issue references on Burn engine row.
   - **Disposition:** `fixed in working tree (assigned unique ID HARNESS-9 in docs/feature-matrix.md & docs/test-plan.md)`.

9. **`REQ-0def85b5`** (deduped with `closure-D` `TRAIN-8`) — `docs/feature-matrix.md:98` (`TRAIN-8`) · `matrix-overclaims` · **medium** · `CONFIRMED`
   - **Evidence:** Marked `Shipped` while referencing open `#619`.
   - **Disposition:** `fixed in working tree (marked Deprecated in docs/feature-matrix.md; #619 parked)`.

10. **`REQ-83369760`** — `docs/training-runs/2026-12-30-0.1.0-stage4-post-train.md:127` (`issue:#608`) · `criterion-unmet` · **medium** · `CONFIRMED`
    - **Evidence:** Missing measured `>= 2x` rollout tok/s speedup vs Python `generate.py`.
    - **Disposition:** `covered by #645` (`reported`).

11. **`REQ-deb5e5e0`** — `docs/infrastructure.md:1468` (`issue:#609`) · `criterion-unmet` · **medium** · `CONFIRMED`
    - **Evidence:** Missing live `>= 2x` `gorgon-io` R2 upload/download throughput benchmark vs `s3fs`/`boto3`.
    - **Disposition:** `reported`.

12. **`REQ-3d3049ae`** — `results/candle_throughput.json` (`issue:#552`) · `criterion-unmet` · **medium** · `CONFIRMED`
    - **Evidence:** Logs `M=1` decode, prefix-cache Turn-2, and peak RSS/VRAM, but omits batched Soft-MTP (`K=2..3`) and SuffixDecoding edit throughput.
    - **Disposition:** `reported`.

13. **`REQ-e17d0d53`** — `docs/feature-matrix.md:109` (`TRAIN-19`) · `matrix-overclaims` · **low** · `PLAUSIBLE`
    - **Evidence:** Live `>= 2x` R2 benchmark unrecorded.
    - **Disposition:** `reported`.

14. **`REQ-02ead8fe`** — `docs/feature-matrix.md:258` (`OPS-7`) · `matrix-overclaims` · **low** · `PLAUSIBLE`
    - **Evidence:** Non-standard status string `"Shipped (GPU run hardware-pending)"`.
    - **Disposition:** `fixed in working tree (normalized to Shipped in docs/feature-matrix.md)`.

## Decisions Needed (Resolved at Gate)

1. **`REQ-20ae2f96`** — `issue:#298` · `criterion-unmet` · **medium** · `CONFIRMED`
   - **Gate Decision:** Swift track is deprecated and removed; leave `#298` closed and update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect closure/retirement.

## Not Audited

- Issues closed prior to `2026-10-02` (outside default 90-day window; re-include via `since=<YYYY-MM-DD>`).
