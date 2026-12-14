## ADDED Requirements

### Requirement: Portable architecture conformance and layout verification
Before committing consolidated weights or publishing a baseline model, the consolidation workflow MUST run a backend-free portable conformance check verifying `.config.json` sidecar completeness, portable tensor dtypes (`float32`/`float16`), MLX-canonical `conv1d.weight` layout `(d_inner, d_conv, 1)`, tied-embedding `lm_head.weight` contract, valid `moe_route_bias.{i}` layer indices/shapes, and parameter count parity with `MambaConfig.num_parameters()`.

#### Scenario: Untransposed PyTorch conv1d weight or invalid dtype fails consolidation
- **WHEN** a source checkpoint contains a `conv1d.weight` tensor with PyTorch layout `(d_inner, 1, d_conv)` instead of portable `(d_inner, d_conv, 1)`, or a non-portable floating dtype such as `float64`
- **THEN** consolidation raises a `ValueError` identifying the offending tensor and layout/dtype mismatch without writing output files or publishing to R2

#### Scenario: Invalid moe_route_bias index or unexpected lm_head fails consolidation
- **WHEN** a source checkpoint with `tie_embeddings=True` includes `lm_head.weight`, or includes `moe_route_bias.{i}` targeting a non-MoE layer or wrong shape
- **THEN** consolidation raises a `ValueError` naming the violated architecture contract

### Requirement: Swift MLX runtime contract and PyTorch CUDA cross-runtime verification
The consolidation workflow MUST verify every consolidated checkpoint against the Swift MLX `GorgonEngine` sidecar and weight-loading contract (matching `Config.swift` schema/validation invariants and `Checkpoint.swift` strict loading rules), MUST support optional live Swift MLX loader execution when configured, and MUST record `swift_mlx_contract` and executed runtime `verified_backends` (`cuda`, `mlx`, and optional live `swift-mlx`) distinctly in `consolidation_manifest.json`.

#### Scenario: Consolidated weights pass Swift MLX contract and available Python backend verification
- **WHEN** consolidation runs on a valid checkpoint with `verify_backends=("auto",)`
- **THEN** `consolidation_manifest.json` records `"swift_mlx_contract": {"status": "passed", ...}` alongside each locally available Python backend (`cuda` and/or `mlx`) that loaded `weights.safetensors` strictly and produced finite forward-pass logits

#### Scenario: Sidecar incompatible with Swift MLX Config.swift fails contract verification
- **WHEN** a consolidated checkpoint's `.config.json` sidecar violates a Swift `GorgonEngine/Config.swift` invariant (such as missing required keys, invalid `dt_rank`, invalid `precision`/`moe_impl`, or `long_ctx_factor < 1.0`)
- **THEN** Swift MLX contract verification raises a `ValueError` naming the violated Swift config field and aborts consolidation

### Requirement: Distributed metadata and completion-gated baseline publication
When consolidating a distributed checkpoint, the workflow MUST record distributed run metadata (`dcp_meta.json` `world_size`, `ep_size`, `step`) when present and MUST support gating consolidation and R2 publication on passing 50B–70B WSD completion verification (`metrics.jsonl`), embedding the verified completion provenance into `consolidation_manifest.json`.

#### Scenario: Completion-gated consolidation blocks publication on failed metrics
- **WHEN** consolidation is invoked with `metrics_path` and `require_completion=True` and the `metrics.jsonl` trace fails completion verification
- **THEN** consolidation raises a `ValueError` summarizing the failed completion checks and does not write output artifacts or upload to `publish_uri`

#### Scenario: Completion-gated consolidation records provenance and publishes manifest last
- **WHEN** consolidation is invoked with a passing `metrics.jsonl` trace and `publish_uri`
- **THEN** `consolidation_manifest.json` includes the `completion` summary (`tokens_completed`, `final_val_perplexity`, `final_val_bpb`, `wsd_decay_verified`) and optional `distributed` metadata (`world_size`, `ep_size`), and `consolidation_manifest.json` is uploaded to `publish_uri` after `weights.safetensors` and `weights.safetensors.config.json`
