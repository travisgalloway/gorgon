# moe-load-balancing Delta Specification

## ADDED Requirements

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
