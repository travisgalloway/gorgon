# wsd-three-stage-curriculum Specification

## Purpose

Defines the declarative 3-stage WSD pretraining curriculum configured in YAML, linear-to-zero decay scheduling for Stage 3 annealing, and configurable attention RoPE base transitions.

## ADDED Requirements

### Requirement: Declarative 3-stage WSD curriculum schema and validation
The training configuration SHALL represent a 3-stage WSD curriculum in `config/*.yaml` defining Stage 1 (75–80% stable core @ 4k–8k), Stage 2 (10–15% repo-DAG mid-training @ 8k–32k, RoPE base `10k -> 1M`), and Stage 3 (10% linear decay to 0 @ 32k–64k), validating that stage fractions sum to `1.0` and context lengths and RoPE bases are monotonically non-decreasing.

#### Scenario: Production config validates 3-stage WSD curriculum invariants
- **WHEN** `config/code-large-v2.yaml` is loaded and its `wsd_curriculum` block is validated
- **THEN** the curriculum MUST contain three ordered stages (`stable_core`, `mid_train_long_ctx`, `anneal_decay`) whose fractions sum to `1.0`, with Stage 2 transitioning attention `rope_base` from `10000.0` to `1000000.0` and Stage 3 specifying linear decay to `0.0`

#### Scenario: Invalid stage fractions or regressive context lengths fail fast
- **WHEN** a 3-stage WSD curriculum has stage fractions not summing to `1.0`, a negative/zero context length, or a decreasing `rope_base`
- **THEN** validation MUST raise a `ValueError` identifying the offending stage and invariant

### Requirement: Linear-to-zero WSD decay schedule
The WSD learning-rate schedule SHALL support `decay_shape="linear"` with `min_lr_ratio=0.0` so Stage 3 annealing decays linearly from `base_lr` to `0.0`, while preserving existing `sqrt` and `cosine` non-zero floor validation.

#### Scenario: Linear WSD decay reaches zero at final step
- **WHEN** a `WSDSchedule` is constructed with `decay_shape="linear"` and `min_lr_ratio=0.0`
- **THEN** the learning rate MUST remain flat at `base_lr` through the stable phase, decay linearly during the decay window, and equal `0.0` at `total_steps`

#### Scenario: Legacy sqrt and cosine schedules retain non-zero floor validation
- **WHEN** a `WSDSchedule` is constructed with `decay_shape="sqrt"` or `"cosine"` and `min_lr_ratio=0.0`
- **THEN** construction MUST continue raising `ValueError`

### Requirement: Configurable attention RoPE base across backends
Model configuration and attention layers in both CUDA/PyTorch and MLX backends SHALL honor a configurable `rope_base` (default `10000.0`, supporting `1000000.0` for Stage 2/3 long-context transitions) with fp32 cross-backend numerical parity.

#### Scenario: Changing rope_base alters attention rotary frequencies consistently
- **WHEN** a hybrid model is evaluated with `rope_base=1000000.0` vs `rope_base=10000.0`
- **THEN** both backends MUST compute rotary embeddings using the configured `rope_base` and match each other within fp32 parity tolerance (`rtol=1e-4`)
