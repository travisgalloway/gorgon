# Spec Delta

## ADDED Requirements

### Requirement: Frozen 0.1.0 lean 30B configuration and pre-decay snapshot
The repository SHALL provide a frozen `config/gorgon-0.1.0.yaml` locking the paired Mamba-2/MoE backbone with `use_block_attn_res: true`, baseline `use_engram: true`, and exact `30B` WSD stage budgets (`23.4B` at `8k` [78%] stable, `3.6B` at `32k` [12%] mid-train culminating in a `0.1.0-stable-27B` snapshot, and `3.0B` at `64k` [10%] anneal), while deferring experimental `0.2.0` flags.

#### Scenario: 0.1.0 config validates without non-MVP override
- **WHEN** `scripts/mvp_pretrain.py plan` or `validate_plan` is invoked with `config/gorgon-0.1.0.yaml` and a `30B` token budget
- **THEN** validation succeeds without requiring `--allow-non-mvp-budget`, wires YAML `wsd_curriculum` via `--curriculum`, and records the `0.1.0-stable-27B` pre-decay snapshot boundary

#### Scenario: Out-of-range non-0.1.0 budget still rejected by default
- **WHEN** `validate_plan` is invoked with a token budget outside both the canonical `30B` `0.1.0` budget and the `50B–70B` MVP range without `--allow-non-mvp-budget`
- **THEN** validation raises a clear budget error

### Requirement: Stage 1 progressive sequence-length warmup
The WSD curriculum MUST support progressive `2k -> 4k -> 8k` sequence-length warmup during Stage 1 (`stable_core`) so early pretraining steps achieve higher throughput and smoother optimization before transitioning to full `8k` context.

#### Scenario: Sequence-length warmup advances deterministically across Stage 1
- **WHEN** a training run loads `config/gorgon-0.1.0.yaml` with Stage 1 sequence-length warmup configured
- **THEN** the active sequence length advances monotonically through `2048 -> 4096 -> 8192` at the configured token thresholds and persists its curriculum position across checkpoint resumes
