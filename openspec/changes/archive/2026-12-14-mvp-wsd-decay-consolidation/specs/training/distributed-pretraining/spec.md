## ADDED Requirements

### Requirement: Final 20% cosine WSD decay phase orchestration
The MVP pretraining orchestration layer MUST support generating deterministic resume-to-decay distributed training and post-decay consolidation commands enforcing the final 20% cosine WSD schedule (`lr_schedule="wsd"`, `decay_shape="cosine"`, `decay_frac=0.2`, `freeze_router_bias_at_decay=True`) over a validated 50B–70B token budget.

#### Scenario: Building decay-phase resume and post-decay consolidation commands
- **WHEN** a validated 60B-token MVP plan is used to generate decay-phase completion commands with a resume checkpoint directory or R2 checkpoint URI and a baseline output directory
- **THEN** the orchestrator emits a `torchrun ... scripts/train_dist.py` command configured with `--lr-schedule wsd --decay-frac 0.2 --decay-shape cosine --freeze-router-bias-at-decay` (and `--resume` / `--r2-ckpt-uri` when provided)
- **AND** emits a paired `scripts/consolidate_checkpoint.py` command pointing `--source` at the run's resume directory and `--metrics` at the run's `metrics.jsonl` with `--require-completion`

#### Scenario: Non-cosine or non-WSD decay plan fails fast
- **WHEN** decay-phase command generation is requested with `lr_schedule != "wsd"` or `decay_shape != "cosine"` or `decay_frac <= 0`
- **THEN** validation raises a `ValueError` naming the violated WSD cosine decay invariant

### Requirement: 50B–70B token budget and WSD cosine decay completion verification
The orchestration layer MUST provide a completion verification gate that evaluates `metrics.jsonl` to confirm the full 50B–70B token pretraining budget completed, the final 20% cosine WSD learning-rate decay reached its configured floor monotonically, and validation perplexity / BPB met configured target ceilings.

#### Scenario: Completed 60B-token WSD cosine decay trace passes completion verification
- **WHEN** completion verification evaluates a `metrics.jsonl` trace reaching `60,000,000,000` tokens where `lr` stays at `base_lr` during the stable plateau, decays monotonically across the trailing 20% window to `base_lr * min_lr_ratio`, and records finite `val_perplexity` / `val_bpb` below configured target ceilings with decay-phase improvement
- **THEN** verification returns `passed == True` with zero failures, reports `tokens_completed`, `final_lr`, `final_val_perplexity`, `final_val_bpb`, and `wsd_decay_verified == True`, and exits with code `0`

#### Scenario: Incomplete token budget, un-decayed LR, or missed perplexity target fails completion verification
- **WHEN** completion verification evaluates a trace whose final `tokens` is below the required 50B budget, whose `lr` never decayed to the cosine floor, or whose final `val_perplexity` / `val_bpb` exceeds the target ceiling or is non-finite
- **THEN** verification returns `passed == False` with machine-readable failure reasons identifying each unmet criterion and exits non-zero under `--strict`
