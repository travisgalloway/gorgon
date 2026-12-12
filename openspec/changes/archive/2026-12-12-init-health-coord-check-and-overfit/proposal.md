# Proposal

## Why

Gorgon's Stage 1 verification (`#480`–`#482`) established autograd causality, cross-document gradient isolation, `grad_checkpoint` exactness, and seam shape/dtype contracts, but there is currently no automated Stage 2 gate (`docs/design/23-model-verification-strategy.md` §3 Stage 2, `#483`) to catch bad parameter initialization, width-dependent activation blowup, learning-rate instability, or silent optimization regressions across active architecture toggles before committing compute to multi-hour or cloud GPU runs. In addition, `dt_bias` timescale validation currently only runs on MLX (`tests/test_dt_bias.py`), leaving CUDA `SelectiveSSM` initialization unguarded in CI.

## What Changes

- **Portable Step-0 Init Health & Stability Telemetry Harness (`src/conformance/init_health.py`)**: Add a numpy-only, backend-free conformance module (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) providing:
  - Step-0 health checks: initial cross-entropy loss near $\ln(V)$, bounded per-layer activation RMS, finite non-zero step-0 parameter gradients, fresh-init MoE router entropy near $\ln(E)$, and portable `dt_bias` inverse-softplus timescale validation.
  - Stability telemetry primitives: OLMo 2 grad-norm spike score ($\max g / \text{median } g$), MoE load coefficient of variation ($\sigma / \mu$, BLIND-guarded when unobserved), and deterministic ASCII telemetry table formatters.
- **MLX Attention Max-Logit Tracking Parity (`src/model/mlx_backend.py`)**: Mirror `CUDAMambaModel`'s existing opt-in `attention_blocks()`, `set_qk_clip_tracking(flag)`, and `pop_attention_max_logits()` methods on `MLXMambaModel` and `AttentionBlock` (off by default, zero overhead during normal inference/training) so attention pre-softmax max logit $S_{\max}^h$ telemetry works uniformly across both backends.
- **μP / CompleteP Coordinate-Check & Wortsman LR-Sensitivity Script (`scripts/coord_check.py`)**: Add an end-to-end CLI and importable sweep runner implementing:
  - Short-run width-sweep coordinate check logging per-module activation RMS (`embedding`, per-layer outputs, `norm_f`, `logits`) and loss across configurable model widths.
  - Wortsman high-LR sensitivity sweep logging final loss, divergence status, attention max pre-softmax logit $S_{\max}^h$, grad-norm spike score, and MoE load CV across configurable learning rates, with optional JSON artifact output.
- **Step-0 Health, CUDA `dt_bias`, Overfit-One-Batch & Coord-Check CI Suite (`tests/test_init_health.py`, `.github/workflows/ci.yml`)**:
  - Portable unit self-tests (anti-vacuity, NaN/Inf, out-of-band loss, collapsed router entropy, bad `dt_bias`, spike score, load CV) running in `portable` CI with zero hardware backends.
  - Step-0 init health checks and CUDA `dt_bias` timescale + long-range memory checks on CPU torch and MLX.
  - Fast overfit-one-batch gate covering all active architecture toggles (`mamba2`, `gdn2`, `use_mla`, `moe_every`, `use_engram`, `mtp_depth > 0`) on both CPU torch and MLX.
  - End-to-end `scripts/coord_check.py` smoke tests on toy configs.
  - Wire `tests/test_init_health.py` into `.github/workflows/ci.yml`'s `cuda-cpu` job so CPU-torch checks execute automatically on every PR.
- **Living Documentation (`docs/feature-matrix.md`, `docs/test-plan.md`)**: Add `CONF-7` tracking Stage 2 init health, coordinate check, and overfit-one-batch coverage.

### Scope & Non-Goals

- **Affected Issue**: `#483` (`[Verification / P1] Step-0 init health, μP coordinate-check script, and overfit-one-batch gate`).
- **In Scope**: Portable init-health & stability telemetry primitives, opt-in MLX QK-max logit tracking, `scripts/coord_check.py`, cross-backend (CPU torch + MLX) step-0 health / CUDA `dt_bias` / overfit-one-batch tests, CI wiring in `cuda-cpu`, and `docs/feature-matrix.md` + `docs/test-plan.md` updates.
- **Non-Goals**:
  - Modifying model initialization formulas, μP parameterization weights, or optimizer defaults (this change measures and gates existing initialization/scaling behavior).
  - Running multi-GPU or full POC/MVP scale sweeps in CI (CI runs toy-scale configs on CPU torch and MLX).
  - Stage 3 state-tracking synthetics (Parity / ModArith / $S_5$), $16\times$ context state-norm audit, or Herbie scalar audit (tracked separately in `#484`).
  - Adding new CI workflow jobs or altering `scheduled-parity.yml` triggers (`tests/test_workflow_triggers.py` and `tests/test_ci_macos_budget.py` invariants remain untouched).

## Capabilities

### New Capabilities
- `architecture/init-health-and-stability`: Enforces Stage 2 initialization health invariants (step-0 loss near $\ln(V)$, bounded per-layer activation RMS, finite non-zero gradients, fresh-init MoE router entropy near $\ln(E)$, cross-backend `dt_bias` timescale validation), fast overfit-one-batch convergence across all active architecture toggles, and width-sweep coordinate-check + Wortsman LR-sensitivity telemetry.

### Modified Capabilities
<!-- None: existing capabilities are unchanged; this adds the Stage 2 verification capability. -->

## Impact

- **New files**: `src/conformance/init_health.py`, `scripts/coord_check.py`, `tests/test_init_health.py`.
- **Modified files**: `src/model/mlx_backend.py` (opt-in QK-max logit tracking on `AttentionBlock`/`MLXMambaModel`), `tests/test_import_guard.py` (register `src.conformance.init_health`), `.github/workflows/ci.yml` (include `tests/test_init_health.py` in `cuda-cpu`), `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Seam & CI impact**: Zero backend imports added above `src/model/interface.py`; no new dependencies; no new CI jobs or macOS budget regressions.
