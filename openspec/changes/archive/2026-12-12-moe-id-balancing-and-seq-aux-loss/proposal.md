# Proposal

## Why

Gorgon's current MoE router load balancing (`src/train/moe_balance.py`) supports unit-sign, proportional quantile, and PID modes, which either chatter at equilibrium (`sign`), oscillate across discrete top-k boundaries (`quantile` / proportional `P` kick), or keep applying full bias updates through the end of pretraining. Ahead of Stage 3 cloud pretraining (`#491`, `docs/design/24-architecture-research-review.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md`), upgrading to **ID Balancing** (arXiv:2609.39137 — magnitude-aware Integral + conditional Derivative without an oscillatory Proportional jump), **late-stage `gamma -> 0.0` bias-rate annealing** over the final ~3.5–5% of tokens, and an **optional tiny sequence-wise balance loss (`alpha = 1e-4`)** (DeepSeek-V3, arXiv:2412.19437) eliminates routing oscillation and prevents single-sequence expert collapse while preserving domain specialization.

## What Changes

- **ID Balancing mode (`moe_balance_mode: "id"`) in `src/train/moe_balance.py` & `src/model/blocks.py`:**
  - Add `"id"` to `_VALID_MODES` alongside `"sign"` (default), `"quantile"`, and `"pid"`, fixing the stale arXiv citation (`2609.29053` → `2609.39137`).
  - Implement magnitude-aware Integral + conditional Derivative bias updates (omitting the oscillatory Proportional jump and suppressing derivative kicks across zero-crossings) on global-batch aggregated counts (`accumulate` / `flush_and_update` / `update`).
  - Persist ID Balancing state (`prev_error` and initialization flag) in `state_dict()` / `load_state_dict()` with graceful bias-only resume compatibility.
- **Late-stage `gamma -> 0.0` bias-rate annealing (`moe_balance_anneal_frac`):**
  - Add pure portable schedule helper `annealed_balance_rate(base_rate, progress, anneal_frac)` and `MoEBalancer.set_progress(progress)` to linearly decay the effective bias update rate `gamma` from `base_rate` to `0.0` over the final `anneal_frac` fraction of tokens (default `0.0` = off for backward compatibility; recommended `0.04` for the DeepSeek-V3 3.5–5% window).
  - Wire `moe_balance_anneal_frac` in `MambaConfig`, `balancer_for_config()`, and `src/train/loop.py` using token-progress (`tokens_seen / total_tokens`).
- **Optional sequence-wise balance loss (`moe_seq_aux_loss_alpha`, default `0.0`, recommended `1e-4`):**
  - Add portable reference function `sequence_aux_loss(probs, topk_mask, alpha)` in `src/train/moe_balance.py` implementing DeepSeek-V3's complementary sequence-wise loss $\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{E} f_i P_i$ with detached $f_i$ and differentiable $P_i$.
  - Add `moe_seq_aux_loss_alpha: float = 0.0` to `MambaConfig` (validated `>= 0.0`) and wire differentiable per-sequence auxiliary loss across `CUDAMambaModel` (`src/model/cuda_backend.py` + `src/model/cuda_train_step.py`) and `MLXMambaModel` (`src/model/mlx_backend.py` + `src/model/mlx_train_step.py`), including `grad_checkpoint=True` compatibility and zero overhead when `alpha == 0.0`.
- **Production config & documentation updates:**
  - Keep existing configs backward-compatible (`moe_balance_mode: "sign"`, `moe_balance_anneal_frac: 0.0`, `moe_seq_aux_loss_alpha: 0.0` defaults) and optionally document/enable v2 defaults in `config/code-large-v2.yaml` where appropriate without breaking existing config tests.
  - Update `docs/feature-matrix.md` and `docs/test-plan.md` for `#491`.

### Scope & Non-Goals

- **In Scope (`#491`):**
  - Portable ID Balancing algorithm, global-batch aggregation compatibility, `gamma -> 0.0` late-stage annealing, and `sequence_aux_loss` reference in `src/train/moe_balance.py`.
  - Config schema + validation in `src/model/blocks.py` and training loop progress wiring in `src/train/loop.py`.
  - Differentiable sequence-wise aux loss (`alpha = 1e-4`) in CUDA and MLX backends/train steps (`make_train_step`, `make_sft_train_step`), safe under `grad_checkpoint`.
  - Unit tests in `tests/test_moe_balance.py`, `tests/test_cuda_moe_balance.py`, and `tests/test_moe_balance_mlx.py`, plus seam verification (`tests/test_import_guard.py`).
- **Non-Goals:**
  - Removing or changing default behavior of `"sign"`, `"quantile"`, or `"pid"` modes.
  - Adding token dropping or changing unbiased softmax gate weights (`gate_i = softmax(logit)_i`).
  - Modifying inference/Rust harness (`harness/`) or RLVR/DPO objectives.
  - Running multi-billion-token cloud ablations.

## Capabilities

### New Capabilities

(None — extends existing `training/moe-load-balancing` capability.)

### Modified Capabilities

- `training/moe-load-balancing`: Add ID Balancing (`"id"` mode, arXiv:2609.39137), late-stage `gamma -> 0.0` bias-rate annealing over the final ~3.5–5% of tokens, and optional sequence-wise balance loss (`alpha = 1e-4`, arXiv:2412.19437).

## Impact

- **Portable training & config:** `src/train/moe_balance.py`, `src/train/loop.py`, `src/model/blocks.py` (no backend imports above `src/model/interface.py`).
- **Backends & train steps:** `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`, `src/model/mlx_backend.py`, `src/model/mlx_train_step.py`.
- **Tests & docs:** `tests/test_moe_balance.py`, `tests/test_cuda_moe_balance.py`, `tests/test_moe_balance_mlx.py`, `tests/test_import_guard.py`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **GitHub Issue:** `#491`.
