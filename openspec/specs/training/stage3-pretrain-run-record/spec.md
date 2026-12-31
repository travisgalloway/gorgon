## Purpose
Ensure the Stage 3 `0.1.0-base` `30B` WSD pretraining run is documented with a compliant dated run record, verified R2 checkpoint lineage, factual Trackio/validation trajectories in `docs/benchmarks.md`, exact raw evaluation JSON provenance, clean-license corpus attestation, and `$0/hr` cloud teardown verification.

## Requirements

### Requirement: Dated Stage 3 `0.1.0-base` pretraining run record
The repository MUST include a dated Stage 3 pretraining run record at `docs/training-runs/<YYYY-MM-DD>-0.1.0-stage3-pretrain.md` conforming to all eight mandatory sections of `docs/training-runs/README.md`, with a valid Mermaid `flowchart LR` R2 lineage diagram and a matching entry in the `docs/training-runs/README.md` Run Index.

#### Scenario: Run record covers all eight mandatory template sections and R2 lineage
- **WHEN** a reviewer inspects `docs/training-runs/<YYYY-MM-DD>-0.1.0-stage3-pretrain.md`
- **THEN** all eight sections required by `docs/training-runs/README.md` are present and populated with verified facts from `#573`, `docs/infrastructure.md`, `docs/benchmarks.md`, and `results/0.1.0-base-validation/`
- **AND** the checkpoint lineage Mermaid diagram traces `0.1.0-stage1-run1` (`23.4B`, `8k`) -> `0.1.0-stable-27B` (`27.0B`, `32k`, pre-decay resume bundle) -> `0.1.0-base` (`30.0B`, `64k`, `commit-00005722-1`)

#### Scenario: Training Run Index lists the Stage 3 pretraining record
- **WHEN** a reviewer inspects the Run Index table in `docs/training-runs/README.md`
- **THEN** an entry for `0.1.0` Stage 3 Pretraining (`#573`) links directly to `docs/training-runs/<YYYY-MM-DD>-0.1.0-stage3-pretrain.md` and `s3://gorgon-training/checkpoints/0.1.0-base/`

### Requirement: Stage 3 Trackio and validation trajectory ledger in benchmarks
`docs/benchmarks.md` MUST document the Stage 3 `0.1.0-base` pretraining progression curves (loss, BPB, gradient norm, MoE load balance, and throughput across `stage1-run1`, `stable-27B`, and `0.1.0-base`) alongside a cross-link to the dated Stage 3 run record and the checked-in raw evaluation JSON artifacts under `results/0.1.0-base-validation/`.

#### Scenario: R2 Trackio or JSONL metrics are available during documentation update
- **WHEN** Stage 3 `metrics.jsonl` or Trackio SQLite/Parquet snapshots are retrieved from R2 or local run artifacts
- **THEN** `docs/benchmarks.md` and the Stage 3 run record log the extracted step-by-step loss, BPB, gradient-norm, and throughput curve tables with explicit artifact provenance

#### Scenario: Step-level Trackio artifacts are unavailable in the local checkout
- **WHEN** step-level `metrics.jsonl` or Trackio SQLite/Parquet snapshots are not present locally and R2 pull is unavailable
- **THEN** `docs/benchmarks.md` and the Stage 3 run record MUST record all verified milestone trajectories (`0.1.0-stage1-run1` -> `0.1.0-stable-27B` -> `0.1.0-base` BPB/CE/PPL from `results/0.1.0-base-validation/*.json` and host throughput/handoff milestones from `docs/infrastructure.md`) without fabricating step-level numbers
- **AND** any unrecovered step-level Trackio series MUST be explicitly marked as unavailable locally with the exact R2 retrieval path and provenance note

### Requirement: Raw evaluation JSON provenance and zero-idle-compute verification
The Stage 3 run record MUST cross-reference all five checked-in raw JSON evaluation artifacts in `results/0.1.0-base-validation/` (`val_bpb_stage1.json`, `val_bpb_stable27b.json`, `val_bpb_base.json`, `code_needle_64k.json`, `needle_0.1.0_base.json`) with exact matching metrics and MUST record `$0/hr` teardown confirmation across all cloud GPU providers used for training and validation.

#### Scenario: Evaluation gate numbers match checked-in JSON artifacts
- **WHEN** a reviewer compares the Stage 3 run record's Evaluation Gates table against `results/0.1.0-base-validation/*.json`
- **THEN** every reported 12-domain BPB (`0.6754 -> 0.6761 -> 0.5272`), `code_needle` `8k/32k/64k` score (`15/15` exact, `CE 0.1278`), `recall` (`MRR 0.9375`, `top1 87.50%`), `fim` (`tok_acc 79.85%`), and MTP `N/A` (`mtp_depth=0`) matches the checked-in JSON artifacts and `docs/benchmarks.md`

#### Scenario: Clean-license corpus and teardown invariants are documented
- **WHEN** a reviewer audits the Corpus & Data Provenance and Teardown Verification sections
- **THEN** the run record explicitly confirms zero Claude-generated text across the `30B` WSD shards (`m12` tokenizer, `vocab_size=49152`) and confirms `$0/hr` zero active pods across RunPod, Shadeform, and Vast.ai
