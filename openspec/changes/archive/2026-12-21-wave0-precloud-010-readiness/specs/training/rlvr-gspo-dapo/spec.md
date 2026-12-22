# Spec Delta

## ADDED Requirements

### Requirement: GRESO pre-rollout zero-variance prompt filtering
The portable RLVR pipeline MUST support `GRESO` pre-rollout filtering that tracks per-prompt historical pass-rate statistics and skips or down-samples prompts predicted to produce zero-variance (all-pass or all-fail) rollout groups before spending generation compute, while retaining a periodic exploration probe rate.

#### Scenario: Consistently trivial or impossible prompts are skipped pre-rollout
- **WHEN** a prompt has exhibited repeated zero-variance outcomes across prior RLVR epochs and is not selected for periodic re-probing
- **THEN** the GRESO filter skips rollout generation for that prompt and records the skipped count in RLVR telemetry

### Requirement: AR3PO adaptive group sizing and verified-rollout replay buffer
The portable RLVR pipeline MUST support `AR3PO` adaptive group sizing (allocating smaller rollout groups to high-confidence prompts and larger groups to uncertain prompts) paired with a bounded verified-rollout replay buffer that reuses verified positive trajectories for prompts yielding all-fail fresh rollouts.

#### Scenario: All-fail fresh rollout group backfills from verified replay buffer
- **WHEN** a prompt produces an all-fail fresh rollout group and a verified passing trajectory exists in the AR3PO replay buffer
- **THEN** the pipeline injects the buffered verified rollout to restore non-zero advantage variance and records the replay hit in telemetry

### Requirement: Dr. GRPO length-unbiased loss and progressive max-length curriculum
The RLVR training pipeline MUST support `Dr. GRPO` length-unbiased loss aggregation (fixed max-length denominator without per-sequence length bias or std division) alongside a progressive max-length generation curriculum (`2k -> 4k -> 8k -> 16k`) configurable via `scripts/mvp_rlvr.py`.

#### Scenario: Progressive max-length curriculum advances across RLVR steps
- **WHEN** an RLVR run is configured with the `2k -> 4k -> 8k -> 16k` progressive max-length schedule
- **THEN** the rollout generator enforces the active stage's `max_new_tokens` cap, advances monotonically across configured step boundaries, and computes length-unbiased Dr. GRPO loss normalized by the stage constant
