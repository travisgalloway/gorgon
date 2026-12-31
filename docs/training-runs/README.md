# Training Run Documentation Standard

Every cloud or local training run that produces a published checkpoint (pretraining, SFT, DPO, RLVR, Soft-MTP distillation, or formal ablations) **MUST** be documented in this directory before closing its tracking issue.

## Naming Convention

```text
docs/training-runs/<YYYY-MM-DD>-<version>-<stage>.md
```

Examples:
- `2026-12-30-0.1.0-stage4-post-train.md`
- `2027-01-10-0.1.0-stage6-soft-mtp.md`
- `2027-02-01-0.2.0-stage3-pretrain.md`

## Required Sections (Template)

Copy this structure for every new training run record:

1. **Header & Run Metadata:** Date (UTC), issue/PR links, target release version, hardware (`provider`, GPU count/model, VRAM, vCPUs, hourly rate, pod ID), total wall time, estimated cost, and final `$0/hr` teardown confirmation.
2. **Checkpoint Lineage & R2 Artifacts:** Mermaid `flowchart LR` showing parent checkpoint → intermediate checkpoints → final published `s3://gorgon-training/checkpoints/<tag>/` URI, file sizes, and `manifest.json` / provenance verification.
3. **Corpus & Data Provenance:** Exact R2/local dataset URIs, record/token counts, train/val splits, tokenizer version (`m12`, `vocab_size=49152`), and confirmation of zero Claude-generated text.
4. **Configuration & Reproducible Commands:** Exact config YAML + overrides (`seq_len`, `rope_base`, `precision`, `optimizer`, `grad_checkpoint`, `torch_compile`) and verbatim CLI invocations for every stage.
5. **Per-Stage Training & Validation Trajectories:** Tables with step-by-step validation & stability metrics (`val_loss`, `val_perplexity`, `train_loss`, `grad_norm`, `qk_clip_max_logit`/`triggers`, `moe_router_entropy`, `moe_max_vio`, `reward_margin`/`reward_accuracy`, `mean_reward`, `pass@1`, `router_agree`, `train_rollout_kl`, `oracle_wall_frac`, throughput, peak VRAM) and explicit `GOOD` / `NEUTRAL` / `BAD` ratings.
6. **Evaluation Gates:** Comparison against the parent baseline checkpoint with links to checked-in JSON artifacts under `results/<version>-<stage>-validation/` and corresponding summary table updates in [`docs/benchmarks.md`](../benchmarks.md).
7. **Incidents, Fixes & Operational Lessons:** Every OOM, API mismatch, toolchain issue, or hardware bug encountered during the run, the exact fix applied, and whether it was upstreamed or tracked in a follow-on issue.
8. **Teardown Verification & Follow-On Issues:** Observed output confirming zero active pods (`$0/hr`) across all configured providers, plus links to follow-on GitHub issues.

## Workflow Checklist (Every Run)

- [ ] Verify every published checkpoint on R2 (`weights.safetensors`, `.config.json`, `metrics.jsonl`, `manifest.json`).
- [ ] Pull raw eval gate JSON artifacts into `results/<version>-<stage>-validation/`.
- [ ] Terminate all rented GPU/CPU hosts and confirm `Active pods (0)` across RunPod/Shadeform/Vast.
- [ ] Write `docs/training-runs/<YYYY-MM-DD>-<version>-<stage>.md` and update `docs/benchmarks.md` in the same commit.
- [ ] Close the tracking GitHub issue with a summary linking the R2 URI, run record, and `$0/hr` verification.

## Run Index

| Date | Version / Stage | Issue | Final R2 Artifact | Record |
|---|---|---|---|---|
| 2026-12-30 | `0.1.0` Stage 3 Pretraining (`30B` WSD: `8k` → `32k` → `64k`) | `#573` (`#665`) | `s3://gorgon-training/checkpoints/0.1.0-base/` | [`2026-12-30-0.1.0-stage3-pretrain.md`](2026-12-30-0.1.0-stage3-pretrain.md) |
| 2026-12-30 | `0.1.0` Stage 4 Post-Training (SFT → DPO → 3-Tier RLVR) | `#574` | `s3://gorgon-training/checkpoints/0.1.0/` | [`2026-12-30-0.1.0-stage4-post-train.md`](2026-12-30-0.1.0-stage4-post-train.md) |
| 2026-12-31 | `0.1.0` Stage 6 Quantization, Candle Profiling & Release Gate | `#438`, `#575` | `s3://gorgon-training/releases/0.1.0/` | [`2026-12-30-0.1.0-stage6-quantization.md`](2026-12-30-0.1.0-stage6-quantization.md) |
