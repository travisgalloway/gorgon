# Tasks

## 1. Portable Step-0 Init Health & Stability Telemetry Harness

- [x] 1.1 Create `src/conformance/init_health.py` (numpy + stdlib only, zero backend imports) implementing `check_step0_loss`, `check_activation_rms`, `check_step0_grads`, `check_moe_router_entropy`, `check_dt_bias_timescales`, `compute_grad_spike_score`, `compute_moe_load_cv`, `format_width_sweep_table`, and `format_lr_sweep_table`; register `"src.conformance.init_health"` in `tests/test_import_guard.py::PORTABLE_MODULES`. Verify with `.venv/bin/python -m pytest tests/test_import_guard.py`.
- [x] 1.2 Add portable harness unit self-tests in `tests/test_init_health.py` covering valid inputs, anti-vacuity, NaN/Inf rejection, out-of-band step-0 loss, out-of-bounds activation RMS, zeroed/non-finite gradients, collapsed MoE router entropy, invalid `dt_bias` timescales, grad-norm spike score, BLIND-guarded MoE load CV (`None` when unobserved), and ASCII table formatting. Verify with `.venv/bin/python -m pytest tests/test_init_health.py -k harness`.

## 2. Backend Step-0 Health & CUDA `dt_bias` Validation

- [x] 2.1 Add opt-in attention max pre-softmax logit tracking (`_track_qk_max`, `set_qk_clip_tracking`, `pop_qk_max_logits` on `AttentionBlock`; `attention_blocks`, `set_qk_clip_tracking`, `pop_attention_max_logits` on `MLXMambaModel`, off by default) in `src/model/mlx_backend.py`, mirroring `src/model/cuda_backend.py`. Verify with `.venv/bin/python -m pytest tests/test_mlx_parity.py -k attn`.
- [x] 2.2 Add cross-backend (CPU torch + MLX) step-0 initialization health tests in `tests/test_init_health.py` asserting `loss_0 ≈ ln(V)`, bounded per-layer activation RMS, finite non-zero step-0 parameter gradients, fresh-init MoE router entropy near `ln(E)`, and CUDA `SelectiveSSM` `dt_bias` timescale bounds + inverse-softplus round-trip + long-range memory load-bearing check (matching `tests/test_dt_bias.py`). Verify with `.venv/bin/python -m pytest tests/test_init_health.py -k "step0 or dt_bias"`.

## 3. Fast Overfit-One-Batch Gate Across All Active Config Toggles

- [x] 3.1 Add fast deterministic overfit-one-batch tests in `tests/test_init_health.py` parametrized across CPU torch and MLX and all 6 active architecture toggles (`mamba2`, `gdn2`, `use_mla`, `moe_every`, `use_engram`, `mtp_depth > 0`), asserting finite loss throughout and final loss `< 0.5 * step0_loss` within the short fixed step budget. Verify with `.venv/bin/python -m pytest tests/test_init_health.py -k overfit`.

## 4. μP / CompleteP Coordinate-Check & Wortsman LR-Sensitivity Script

- [x] 4.1 Create `scripts/coord_check.py` with `scale_config_width`, backend-dispatched `collect_layer_activation_rms` (PyTorch forward hooks + MLX layer trace), `run_width_sweep`, `run_lr_sweep`, and CLI `main()` supporting `--config`, `--backend`, `--mode` (`all|width|lr`), `--widths`, `--lrs`, `--steps`, `--batch-size`, `--seq-len`, `--seed`, and `--json-out`, logging per-module activation RMS across widths and attention max pre-softmax logit $S_{\max}^h$, OLMo 2 grad-norm spike score, and MoE load CV across LRs. Verify with `.venv/bin/python scripts/coord_check.py --config config/toy-hybrid.yaml --widths 32,64 --lrs 1e-4,1e-3 --steps 4`.
- [x] 4.2 Add end-to-end `scripts/coord_check.py` tests in `tests/test_init_health.py` covering `scale_config_width`, width-sweep activation RMS telemetry, Wortsman LR-sensitivity telemetry (hybrid attention + MoE configs), and `--json-out` CLI execution on CPU torch and MLX. Verify with `.venv/bin/python -m pytest tests/test_init_health.py -k coord_check`.

## 5. CI Wiring & Living Documentation

- [x] 5.1 Wire `tests/test_init_health.py` into `.github/workflows/ci.yml` (`cuda-cpu` job pytest command) and update `docs/feature-matrix.md` and `docs/test-plan.md` with row `CONF-7` for Stage 2 init health, coordinate check, and overfit-one-batch coverage. Verify with `.venv/bin/python -m pytest tests/test_init_health.py tests/test_import_guard.py tests/test_workflow_triggers.py tests/test_ci_macos_budget.py`.
