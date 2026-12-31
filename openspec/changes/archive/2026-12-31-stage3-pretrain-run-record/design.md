# Design: Stage 3 `0.1.0-base` Pretraining Run Record & Trackio Curves

## Context

See `proposal.md` for motivation (`REQ-09a4a334`, `#665`, closed `#573`, `TRAIN-16`).

While `0.1.0` Stage 4 post-training (`docs/training-runs/2026-12-30-0.1.0-stage4-post-train.md`) and Stage 6 quantization (`docs/training-runs/2026-12-30-0.1.0-stage6-quantization.md`) already have compliant dated run records, Stage 3 `0.1.0-base` (`30B` WSD pretraining) only has scattered evidence across:

- `results/0.1.0-base-validation/` — 5 raw JSON evaluation artifacts already checked in (`val_bpb_stage1.json`, `val_bpb_stable27b.json`, `val_bpb_base.json`, `code_needle_64k.json`, `needle_0.1.0_base.json`).
- `docs/benchmarks.md` — 12-domain Val BPB table (`0.6754 -> 0.6761 -> 0.5272`), `8k -> 32k -> 64k` `code_needle` grid (`15/15 = 100%`), `recall`/`fim` diagnostics, and MTP `N/A` (`mtp_depth=0`) note.
- `docs/infrastructure.md` — empirical Stage 1/3 multi-provider lessons learned (Vast.ai `mach=150663` `8× A100 SXM4` vs. Shadeform `8× H200 SXM5` handoff at `step=15,212`, pre-flight rejects `mach=140139`, `mach=161177`, RunPod `caamjkifeh6u`, A/B throughput findings, and `#624` hotfixes).
- `docs/training-runs/2026-12-30-0.1.0-stage4-post-train.md` & `#573` — R2 checkpoint lineage (`0.1.0-stage1-run1` -> `0.1.0-stable-27B` -> `0.1.0-base/commit-00005722-1/`, `19.0 GiB`), `config/gorgon-0.1.0.yaml` parameters, and `$0/hr` teardown confirmation.

## Goals / Non-Goals

**Goals:**
- Author `docs/training-runs/2026-12-30-0.1.0-stage3-pretrain.md` (dated to `#573` completion on `2026-12-30` UTC) conforming strictly to all 8 required sections of `docs/training-runs/README.md`.
- Update the Run Index in `docs/training-runs/README.md` to include both Stage 3 (`#573`) and any missing index entries for consistency.
- Extend the `0.1.0-base` section of `docs/benchmarks.md` with a Stage 3 Trackio / pretraining trajectory summary table and link to the new dated run record.
- Verify that all 5 raw eval JSONs in `results/0.1.0-base-validation/` are intact and cross-linked, and update `docs/feature-matrix.md` (`TRAIN-16`) if needed to note run-record closure.

**Non-Goals:**
- Running any cloud GPU jobs, re-training, or re-evaluating checkpoints.
- Modifying Python training code, Rust harness code, or CI workflows.
- Fabricating step-level Trackio loss/grad-norm numbers if remote R2 `metrics.jsonl` / `trackio_metrics.{sqlite,parquet}` artifacts are inaccessible from the local environment.

## Decisions

1. **Run record filename (`docs/training-runs/2026-12-30-0.1.0-stage3-pretrain.md`):**
   - *Rationale:* `#573` closed on `2026-12-30T13:02:01Z` (commit `eb57d13`), directly preceding `2026-12-30-0.1.0-stage4-post-train.md` (`13:20Z`–`19:29Z`). Dating the file `2026-12-30` matches the chronological sequence of `0.1.0` run records and `docs/training-runs/README.md` naming (`<YYYY-MM-DD>-<version>-<stage>.md`).
   - *Alternative considered:* Using `2026-12-31` (audit follow-up date), rejected because run records are dated to the run completion date in UTC.

2. **Checkpoint lineage diagram (Mermaid `flowchart LR`):**
   ```mermaid
   flowchart LR
       INIT["Random Init<br/>config/gorgon-0.1.0.yaml<br/>5.11B total / 1.14B active"] --> S1["0.1.0-stage1-run1<br/>Stage 1 stable_core (8k, 23.4B)<br/>Val BPB 0.6754 (PPL 5.04)"]
       S1 --> S2["0.1.0-stable-27B<br/>Stage 2 mid_train_long_ctx (32k, 3.6B)<br/>Pre-decay resume bundle (Val BPB 0.6761)"]
       S2 --> BASE["0.1.0-base (commit-00005722-1)<br/>Stage 3 anneal_decay (64k, 3.0B)<br/>Val BPB 0.5272 (PPL 3.54) · 19.0 GiB"]
   ```

3. **Factual provenance for Trackio / step-level curves (R2-first, zero fabrication):**
   - During implementation, check read-only whether R2 credentials (`R2_*`) are configured in the environment to inspect `s3://gorgon-training/checkpoints/{0.1.0-stage1-run1,0.1.0-stable-27B,0.1.0-base}/` for `metrics.jsonl` or `trackio_metrics.{sqlite,parquet}`.
   - If accessible, extract real step-level `train_loss`, `train_bpb`, `grad_norm`, `moe_max_vio`, and throughput checkpoints into the Stage 3 run record and `docs/benchmarks.md`.
   - If R2 credentials or remote Trackio files are absent locally, populate the trajectory tables using verified stage-boundary metrics from `results/0.1.0-base-validation/*.json` (`stage1-run1` -> `stable-27B` -> `0.1.0-base`) and operational throughput/handoff milestones from `docs/infrastructure.md` (`step=15,212` `H200 -> A100` handoff, `~245k–248k tok/s` H200, `~89k–94k tok/s` A100), and explicitly mark unrecovered intermediate step-level Trackio series with exact R2 artifact URIs and retrieval commands.
   - *Alternative considered:* Blocking `#665` indefinitely on live R2 credentials, rejected because `results/0.1.0-base-validation/*.json` and `docs/infrastructure.md` already contain the complete stage-level validation, lineage, hardware, incident, and teardown evidence needed to satisfy `REQ-09a4a334` honestly.

4. **Documentation touchpoints (minimal, cohesive diff):**
   - Create: `docs/training-runs/2026-12-30-0.1.0-stage3-pretrain.md`
   - Update: `docs/training-runs/README.md` (add `0.1.0` Stage 3 Pretraining row to Run Index)
   - Update: `docs/benchmarks.md` (add Stage 3 Trackio / training trajectory table + link to run record under `### Gorgon 0.1.0-base Pretraining Validation Gate`)
   - Verify unchanged/intact: `results/0.1.0-base-validation/*.json` (5 files already checked in via `eb57d13`)
   - Update if needed: `docs/feature-matrix.md` (`TRAIN-16` note/issue link `#665`)

## Risks / Trade-offs

- **Missing local Trackio SQLite/Parquet files** → Mitigated by strict no-fabrication rule: attempt read-only R2 inspection if credentials exist; otherwise publish verified stage-level trajectories from `results/0.1.0-base-validation/*.json` + `docs/infrastructure.md` and explicitly document the R2 retrieval path for step-level Trackio logs.
- **Number drift between `docs/benchmarks.md`, run record, and `results/0.1.0-base-validation/*.json`** → Mitigated by cross-checking every numeric figure directly against the 5 JSON files before committing.
