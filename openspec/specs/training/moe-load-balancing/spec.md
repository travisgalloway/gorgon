# moe-load-balancing Specification

## Purpose

Maintains balanced Mixture-of-Experts utilization without auxiliary loss interference by aggregating expert load counts across the global batch and updating router biases via configurable sign, quantile, or PID policies.

## Requirements

### Requirement: Global-batch expert load accumulation and distributed reduction
The MoE load balancer MUST aggregate per-expert routed token counts across all micro-batches in a global optimizer step and reduce counts across distributed ranks before computing any router bias update.

#### Scenario: Multi-micro-batch step accumulates counts before updating bias
- **WHEN** a training step executes multiple micro-batches with skewed single-micro-batch routing whose combined global batch is balanced
- **THEN** the balancer evaluates the summed global-batch counts once per optimizer step and does not penalize experts for per-micro-batch domain skew

#### Scenario: Distributed training reduces counts before bias update
- **WHEN** a distributed reduction hook is provided for multi-rank training
- **THEN** local per-expert counts are summed across ranks before updating router biases so all ranks converge to identical bias vectors

### Requirement: Configurable MoE load-balancing modes with backward-compatible default
The model configuration and balancer MUST support `"sign"`, `"quantile"`, `"pid"`, and `"id"` load-balancing modes, defaulting to `"sign"` with byte-identical behavior to the existing sign-step policy.

#### Scenario: Default sign mode preserves existing behavior
- **WHEN** no load-balancing mode is specified or `"sign"` is explicitly selected
- **THEN** router bias updates are numerically identical to the existing unit-sign update rule

#### Scenario: ID mode is accepted by configuration validation and balancer wiring
- **WHEN** a configuration specifies `moe_balance_mode: "id"` with a positive `moe_balance_rate`
- **THEN** configuration validation succeeds and the constructed balancer operates in `"id"` mode

#### Scenario: Invalid load-balancing mode rejected at config validation
- **WHEN** a configuration specifies an unsupported load-balancing mode value
- **THEN** configuration validation raises an error naming the invalid mode

### Requirement: Quantile and PID load-balancing stabilization
Under `"quantile"` and `"pid"` modes, the balancer MUST damp oscillation and drive global expert utilization toward balance while allowing domain-specialized routing across skewed micro-batches.

#### Scenario: Exact quantile mode balances skewed multi-domain routing
- **WHEN** `"quantile"` mode runs over multi-step skewed-domain token streams
- **THEN** over-utilized experts above the target load quantile lose selection bias and under-utilized experts gain bias, reducing global utilization variance without dropping tokens

#### Scenario: PID mode damps bias oscillation with integral and derivative terms
- **WHEN** `"pid"` mode runs over oscillating per-step expert loads
- **THEN** proportional, integral, and derivative feedback stabilizes bias updates and reduces utilization variance compared to an unbalanced router

### Requirement: First-MoE-layer MaxVio, MinVio, and load-span telemetry
Per-step MoE routing metrics MUST compute and emit first-MoE-layer relative load violation metrics (`moe_first_layer_max_vio`, `moe_first_layer_min_vio`, and `moe_first_layer_load_span`) and the overall maximum violation across layers (`moe_max_vio`) whenever non-zero expert token counts are observed, and surface the first-layer metrics in live training log output so routing imbalance in the earliest MoE layer is visible during Muon runs.

#### Scenario: Observed MoE loads emit exact MaxVio, MinVio, and load span
- **WHEN** per-step MoE routing statistics contain non-zero routed token counts with mean load `c_mean` on the first MoE layer
- **THEN** routing metrics emit `moe_first_layer_max_vio == (max(c) - c_mean) / c_mean`, `moe_first_layer_min_vio == (c_mean - min(c)) / c_mean`, `moe_first_layer_load_span == (max(c) - min(c)) / c_mean`, and `moe_max_vio` equal to the maximum `MaxVio` across all observed MoE layers

#### Scenario: Balanced first MoE layer reports zero violation and zero span
- **WHEN** every expert in the first MoE layer receives an equal positive token count
- **THEN** `moe_first_layer_max_vio`, `moe_first_layer_min_vio`, and `moe_first_layer_load_span` are all `0.0`

#### Scenario: Zero-load un-instrumented step omits violation keys
- **WHEN** per-step MoE routing statistics report zero total routed tokens across all MoE layers
- **THEN** no `moe_max_vio`, `moe_first_layer_max_vio`, `moe_first_layer_min_vio`, or `moe_first_layer_load_span` keys are emitted

### Requirement: ID Balancing stability without proportional oscillation
Under `"id"` mode, the balancer MUST update per-expert router biases using a magnitude-aware integral term and a conditional derivative term (omitting oscillatory proportional jumps and suppressing derivative kicks across zero-crossings), remaining invariant to uniform positive load scaling and driving skewed-domain global loads to bounded `MaxVio`/`MinVio` without equilibrium oscillation.

#### Scenario: Skewed-domain synthetic traffic converges with bounded violations and zero oscillation
- **WHEN** `"id"` mode runs over multi-step skewed-domain synthetic traffic in closed-loop routing
- **THEN** `MaxVio` and `MinVio` converge to bounded low values and bias updates settle without equilibrium chatter or sign-flipping oscillation

#### Scenario: Zero-crossing load flips suppress derivative kicks
- **WHEN** an expert's normalized load error changes sign between consecutive steps
- **THEN** the conditional derivative term contributes zero to that step's bias update, applying only the magnitude-aware integral term

#### Scenario: Uniform load scaling leaves ID Balancing updates identical
- **WHEN** all per-expert load counts in a layer are multiplied by a positive constant (such as gradient-checkpointing recomputation)
- **THEN** `"id"` mode produces the exact same bias update as the unscaled counts

#### Scenario: ID Balancing state round-trips across checkpoint resume
- **WHEN** an `"id"` mode balancer's state is serialized and restored via `state_dict` / `load_state_dict`
- **THEN** subsequent bias updates match an uninterrupted balancer, and restoring a bias-only snapshot resets derivative history cleanly without error

### Requirement: Late-stage bias-rate annealing to zero
The balancer and training loop MUST support linearly annealing the effective bias update rate `gamma` from its configured base rate down to `0.0` over a configurable trailing fraction of training tokens (default `0.0` disabled; e.g. `0.04` for the final 3.5–5% of tokens).

#### Scenario: Annealing disabled preserves constant base rate
- **WHEN** `moe_balance_anneal_frac` is `0.0`
- **THEN** the effective bias update rate remains equal to the configured base rate at every training progress point in `[0.0, 1.0]`

#### Scenario: Bias rate holds constant before the anneal window and decays linearly to zero
- **WHEN** `moe_balance_anneal_frac` is positive (for example `0.04`) and training progress advances from `0.0` to `1.0`
- **THEN** the effective rate equals `base_rate` for `progress <= 1.0 - anneal_frac`, decreases linearly across `(1.0 - anneal_frac, 1.0)`, and reaches `0.0` at `progress >= 1.0` where router biases stop changing

#### Scenario: Invalid anneal fraction is rejected at validation
- **WHEN** `moe_balance_anneal_frac` is outside `[0.0, 1.0]`
- **THEN** validation raises a `ValueError`

### Requirement: Optional sequence-wise complementary balance loss
When `moe_seq_aux_loss_alpha > 0.0` (recommended `1e-4`), the training objective MUST add DeepSeek-V3's sequence-wise balance loss `alpha * sum_i(f_i * P_i)` averaged across sequences and MoE layers, with detached top-k selection fractions `f_i` and differentiable unbiased routing probabilities `P_i`; when `moe_seq_aux_loss_alpha == 0.0` (default), the objective MUST remain byte-identical to pure Loss-Free Balancing.

#### Scenario: Balanced sequence attains minimal auxiliary loss equal to alpha
- **WHEN** every expert receives an equal fraction of top-k selections (`f_i = 1.0`) on a sequence
- **THEN** the sequence-wise balance loss equals `alpha` (e.g. `1e-4`)

#### Scenario: Collapsed sequence incurs strictly higher auxiliary loss and non-zero router gradients
- **WHEN** a sequence routes all tokens to a single subset of experts with `moe_seq_aux_loss_alpha = 1e-4`
- **THEN** the sequence-wise balance loss is strictly greater than `alpha`, and backpropagation produces finite non-zero gradients on router weights (including under gradient checkpointing)

#### Scenario: Zero alpha disables sequence-wise auxiliary loss completely
- **WHEN** `moe_seq_aux_loss_alpha == 0.0`
- **THEN** no auxiliary loss term is added to the training objective and forward/backward behavior is unchanged
