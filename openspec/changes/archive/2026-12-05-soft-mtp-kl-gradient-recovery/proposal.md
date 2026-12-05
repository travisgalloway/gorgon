# Proposal

## Why

Standard sequential Multi-Token Prediction (MTP) trains auxiliary draft heads with hard-target cross-entropy, whose gradient decomposes into a beneficial KL self-distillation term toward the base Next-Token Prediction (NTP) distribution plus a noisy one-hot label-matching residual that degrades base NTP perplexity as model scale increases. Implementing Soft-MTP KL gradient recovery (`docs/design/21-p0-p1-training-and-quantization-upgrades.md`, P1.3; GitHub issue #463) cancels that noisy residual via straight-through hidden-state gradient routing without materializing any extra vocabulary-sized logit matrices, directly supporting real code-benchmark MTP validation (#446).

## What Changes

- Add config-gated `mtp_soft_kl_weight: float = 0.0` (validated in `[0.0, 1.0]`) to `MambaConfig` in `src/model/blocks.py`, defaulting to `0.0` for 100% backward compatibility with existing hard-target MTP runs.
- Extend `ModelInterface.forward_with_mtp` (`src/model/interface.py`) and both hardware backends (`src/model/cuda_backend.py`, `src/model/mlx_backend.py`) with optional keyword-only `soft_kl_scales` and straight-through KL gradient recovery (`h_ntp = h_trunk + sum_k pad(c_k * (sg(h_k) - h_k))`) applied in fp32 prior to the single shared LM-head projection `_head(h_ntp)`.
- Wire per-depth Soft-MTP cancellation scales in pretraining (`make_train_step`) and masked SFT (`make_sft_train_step`) in both `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py`, accounting for sequence length (`L / (L - k)`) and SFT response masks (`M_0 / M_k`).
- Add comprehensive unit tests in `tests/test_mtp.py` verifying exact KL gradient recovery against explicit `KL(sg(q) || p_k)` in fp32, finite gradients and loss-scale stability across CUDA/PyTorch and MLX, zero extra vocabulary-sized logit matrices, forward-pass bit-exactness, SFT masked parity, and backward compatibility with existing MTP tests.
- Update `docs/feature-matrix.md` (`MODEL-18`) and `docs/test-plan.md` to reflect shipped Soft-MTP KL gradient recovery.

## Scope & Non-Goals

- **In Scope (#463):** Config flag and validation, straight-through KL gradient recovery in CUDA/PyTorch and MLX `forward_with_mtp` + pretrain/SFT train steps, unit/parity tests, and living documentation updates.
- **Non-Goals:** Running full-scale code-benchmark speculative acceptance ablations on trained checkpoints (tracked separately in #446), changing MTP block architecture or inference `step_mtp` behavior, or adding Swift/Rust inference-engine MTP support.

## Capabilities

### New Capabilities

- `training/soft-mtp`: Config-gated Soft-MTP KL gradient recovery for sequential Multi-Token Prediction heads across CUDA/PyTorch and MLX pretraining and SFT.

### Modified Capabilities

<!-- None -->

## Impact

- **Affected code:** `src/model/blocks.py`, `src/model/interface.py`, `src/model/cuda_backend.py`, `src/model/mlx_backend.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`.
- **Affected tests & docs:** `tests/test_mtp.py`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Compatibility:** Non-breaking. Default `mtp_soft_kl_weight = 0.0` preserves identical forward outputs and gradients for all existing configs and tests; zero new parameters and zero extra vocab-sized logit matrices.
- **Affected GitHub issues:** #463 (primary), supports #446.
