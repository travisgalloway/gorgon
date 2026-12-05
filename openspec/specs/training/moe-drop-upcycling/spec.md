# moe-drop-upcycling Specification

## Purpose

Enables deterministic Drop-Upcycling during dense-to-MoE conversion by partially re-initializing a per-expert subset of routed FFN weights at step 0 while keeping shared experts intact and preserving exact replication when disabled.

## Requirements

### Requirement: Configurable Drop-Upcycling partial FFN re-initialization
The dense-to-MoE upcycling transform and CLI MUST accept a `drop_reinit_frac` parameter in `[0.0, 1.0]` (default `0.0`) that re-initializes the specified fraction of routed FFN neurons per expert using a deterministic per-expert seed while leaving shared experts unchanged.

#### Scenario: Default fraction preserves byte-identical upcycling
- **WHEN** upcycling runs with `drop_reinit_frac` omitted or set to `0.0`
- **THEN** the resulting MoE weights are byte-identical to standard dense-to-MoE replication and preserve step-0 functional equivalence

#### Scenario: Invalid fraction rejected before weight IO
- **WHEN** `drop_reinit_frac` is negative or greater than `1.0`
- **THEN** upcycling fails immediately with a validation error before writing output weights

### Requirement: Deterministic symmetry breaking across routed experts
When `drop_reinit_frac > 0.0`, routed experts MUST diverge deterministically from one another at step 0 while producing identical output tensors across repeated runs with the same seed.

#### Scenario: Same seed produces identical upcycled weights
- **WHEN** upcycling runs twice with the same source weights, target config, seed, and positive `drop_reinit_frac`
- **THEN** every output tensor and upcycle manifest field is identical across both runs

#### Scenario: Positive fraction breaks routed expert symmetry while preserving shared experts
- **WHEN** upcycling runs with `drop_reinit_frac > 0.0` on a config with multiple routed experts and at least one shared expert
- **THEN** distinct routed experts in the same MoE layer have non-identical FFN weights while copied or zero-down-initialized shared expert weights remain unaffected by the drop mask
