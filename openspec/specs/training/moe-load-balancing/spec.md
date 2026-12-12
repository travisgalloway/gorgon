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
The model configuration and balancer MUST support `"sign"`, `"quantile"`, and `"pid"` load-balancing modes, defaulting to `"sign"` with byte-identical behavior to the existing sign-step policy.

#### Scenario: Default sign mode preserves existing behavior
- **WHEN** no load-balancing mode is specified or `"sign"` is explicitly selected
- **THEN** router bias updates are numerically identical to the existing unit-sign update rule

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
