# Init Health And Stability Specification

## Purpose

Establishes Stage 2 single-device pretraining sanity gates across Gorgon's CUDA and MLX backends, covering step-0 initialization health, CUDA `dt_bias` timescale validation, fast overfit-one-batch convergence across all active architecture toggles, and a runnable μP / CompleteP width-sweep and Wortsman LR-sensitivity telemetry script.

## Requirements

### Requirement: Portable step-0 initialization health and stability telemetry harness
A portable conformance module above the hardware seam MUST validate step-0 initialization health and compute training stability telemetry using numpy and the Python standard library only, without importing any hardware backend library (`mlx`, `torch`, or `bitsandbytes`).

#### Scenario: Seam guard passes with portable init-health module
- **WHEN** the portable seam import guard executes in a fresh Python interpreter
- **THEN** importing `src.conformance.init_health` leaves `mlx`, `torch`, and `bitsandbytes` absent from `sys.modules`

#### Scenario: Anti-vacuity and failure detection reject unhealthy initialization metrics
- **WHEN** the portable harness evaluates non-finite or out-of-band step-0 loss, empty or out-of-bounds activation RMS maps, all-zero or non-finite gradient dictionaries, collapsed MoE router entropy, out-of-range `dt_bias` timescales, or unobserved MoE loads
- **THEN** each health check fails loudly with an explicit diagnostic message, and unobserved MoE load CV returns `None` rather than `0.0`

### Requirement: Step-0 initialization health across backends
Freshly initialized models on both CUDA (CPU/GPU PyTorch) and MLX backends MUST satisfy step-0 initialization health invariants: initial cross-entropy loss near $\ln(V)$, finite bounded per-layer activation RMS, finite non-zero step-0 parameter gradients, fresh-init MoE router entropy near $\ln(E)$ for MoE configurations, and valid log-uniform inverse-softplus `dt_bias` timescales on CUDA `SelectiveSSM` matching the existing MLX `dt_bias` contract.

#### Scenario: Step-0 loss, activation RMS, and gradients are healthy at initialization
- **WHEN** a freshly initialized model evaluates a single forward and backward pass on a deterministic token batch on CPU torch or MLX
- **THEN** the initial cross-entropy loss lies within the expected band around $\ln(V)$, every recorded layer activation RMS is finite and within configured bounds, and parameter gradients are finite with non-zero global gradient norm

#### Scenario: Fresh-init MoE router entropy is near maximum entropy
- **WHEN** a freshly initialized MoE model evaluates a forward pass with router statistics enabled on CPU torch or MLX
- **THEN** every MoE layer reports finite router entropy near $\ln(E)$ (above the collapse threshold)

#### Scenario: CUDA SelectiveSSM dt_bias timescales and long-range memory match MLX contract
- **WHEN** a CUDA `SelectiveSSM` module is initialized from a valid configuration
- **THEN** `dt_proj.bias` has shape `(n_heads,)`, `softplus(bias)` lies within `[max(dt_init_floor, dt_min), dt_max]` within tolerance, `inv_softplus(softplus(bias))` reconstructs `bias` within `1e-4`, and the log-uniform init carries materially stronger long-range state influence than a naive constant-dt baseline

### Requirement: Fast overfit-one-batch convergence gate across all active architecture toggles
A deterministic single-batch overfit check MUST drive training loss down substantially within a small fixed step budget on both CPU torch and MLX across every active architecture toggle: baseline `mamba2`, Option C `gdn2`, `use_mla`, `moe_every`, `use_engram`, and `mtp_depth > 0`.

#### Scenario: Every active architecture toggle overfits a single deterministic batch
- **WHEN** a toy-scale model configured with any active toggle (`mamba2`, `gdn2`, `use_mla`, `moe_every`, `use_engram`, or `mtp_depth > 0`) trains for a short fixed number of steps on one deterministic batch on CPU torch or MLX
- **THEN** training remains finite throughout and the final loss drops below half of the step-0 loss

### Requirement: Coordinate-check width sweep and Wortsman LR-sensitivity telemetry script
A runnable CLI script (`scripts/coord_check.py`) MUST execute a short-run $\mu$P / CompleteP width sweep and a Wortsman high-LR sensitivity sweep on toy or small configurations across supported backends, emitting deterministic tabular telemetry and optional JSON output.

#### Scenario: Width-sweep coordinate check logs per-module activation RMS across widths
- **WHEN** `scripts/coord_check.py` runs in width-sweep mode over a list of model widths on a valid config
- **THEN** it builds a valid model at each width, runs the requested short step count, and outputs a telemetry table containing per-module activation RMS (`embedding`, per-layer outputs, `norm_f`, `logits`) and step-0 / final loss for every width

#### Scenario: Wortsman LR-sensitivity sweep logs attention max logit, grad-norm spike score, and MoE load CV
- **WHEN** `scripts/coord_check.py` runs in LR-sensitivity mode over a list of learning rates on a hybrid or MoE config on either CPU torch or MLX
- **THEN** it outputs a telemetry table containing final loss, finite/diverged status, attention max pre-softmax logit $S_{\max}^h$ (or `N/A` when no attention layers are present), OLMo 2 grad-norm spike score, and MoE load CV (or `N/A` when no MoE layers are present), and writes structured JSON when `--json-out` is specified
