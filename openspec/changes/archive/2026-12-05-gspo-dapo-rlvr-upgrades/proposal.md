# Proposal

## Why

Vanilla token-level GRPO importance ratios cause high-variance gradient spikes and MoE routing collapse during RLVR post-training without routing-replay hacks, while zero-variance rollout groups (all-pass / all-fail) waste gradient steps and ungated static LSP/linter rewards allow short, trivial, lint-clean completions to game the reward signal. Implementing P0.1 from `docs/design/21-p0-p1-training-and-quantization-upgrades.md` (`#460`) upgrades Gorgon's portable RLVR objective and backend training steps with GSPO sequence-level ratios, DAPO dynamic sampling, optional Dr. GRPO std-bias removal, and strict execution-gated static rewards before MVP RLVR runs.

## What Changes

- **GSPO Sequence-Level Ratios & Asymmetric Clip-Higher (`arXiv:2507.18071`):**
  - Add portable numpy `gspo_sequence_ratios`, `gspo_clip_stats`, and `gspo_loss_from_logprobs` in `src/train/grpo.py` implementing length-normalized geometric mean sequence importance ratios $s_i(\theta) = \exp((\log \pi_\theta(y_i \mid x) - \log \pi_{\text{old}}(y_i \mid x)) / |y_i|)$ and asymmetric `clip-higher` clipping (`eps_low = 0.2`, `eps_high = 0.28`) with optional KL regularization.
  - Extend `make_grpo_train_step` in both `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` with opt-in `use_gspo: bool = False`, `eps_low: float = 0.2`, `eps_high: float = 0.28` (supporting both on-policy `old_logp=None` and off-policy 6-tuple `(inputs, targets, mask, advantages, ref_logp, old_logp)` batches) while preserving backward compatibility for existing GRPO callers.
- **DAPO Dynamic Sampling & Optional Dr. GRPO (`arXiv:2607.00152`):**
  - Extend `group_advantages` in `src/train/grpo.py` with `normalize_std: bool = True` (`normalize_std=False` implements Dr. GRPO std-bias removal `r - mean`).
  - Add `nonzero_variance_group_mask`, `is_zero_variance_group`, and `filter_zero_variance_groups` in `src/train/grpo.py` to drop zero-variance rollout groups (all-pass, all-fail, or constant reward) before gradient updates and report filter statistics.
- **Execution-Gated Static / LSP Rewards:**
  - Add `execution_gated_reward` in `src/train/grpo.py` that strictly gates static/LSP/linter rewards behind functional execution pass/fail (`exec_reward >= pass_threshold`), zeroing all static reward/penalty contributions on failed executions so lint-clean trivial stubs cannot outrank or distort failing rollouts.
- **RLVR Driver Wiring (`scripts/rlvr.py`):**
  - Wire optional CLI flags (`--use-gspo`, `--gspo-eps-low`, `--gspo-eps-high`, `--dapo-filter`, `--no-normalize-std`), `old_logp` forwarding in `collate_rollouts`, and zero-variance group skipping telemetry.

### Explicit Scope & Non-Goals

- **In scope:** GitHub issue `#460` (P0.1 in `docs/design/21-p0-p1-training-and-quantization-upgrades.md`): portable numpy math in `src/train/grpo.py`, CUDA and MLX `make_grpo_train_step` parity, CLI flags in `scripts/rlvr.py`, and unit tests covering sequence-level ratio/clip math, DAPO zero-variance group filtering, Dr. GRPO, execution-gated LSP rewards, and multi-step MoE RL update stability.
- **Non-goals:**
  - Replacing or breaking the default `grpo_loss_from_logprobs` or `use_gspo=False` API for existing callers and tests.
  - Implementing P1 upgrades (Engram, Quamba2/MambaQuant, Soft-MTP).
  - Running live multi-GPU RLVR training runs or modifying `src/lsp/` oracle internals.
  - Importing `torch` or `mlx` anywhere above `src/model/interface.py`.

## Capabilities

### New Capabilities
- `training/rlvr-gspo-dapo`: Portable GSPO sequence-level length-normalized importance ratios with asymmetric clip-higher bounds, DAPO zero-variance group filtering, optional Dr. GRPO std-bias removal, execution-gated static/LSP rewards, and CUDA/MLX `make_grpo_train_step` parity.

### Modified Capabilities
<!-- None — no existing specs under openspec/specs/ are modified. -->

## Impact

- **Portable training & driver modules (must remain free of `torch`/`mlx` imports):**
  - `src/train/grpo.py` (GSPO math, DAPO dynamic sampling, Dr. GRPO `normalize_std`, `execution_gated_reward`)
  - `scripts/rlvr.py` (`collate_rollouts` `old_logp` support, GSPO/DAPO/Dr. GRPO CLI flags & telemetry)
- **Backend train-step modules (below the hardware seam):**
  - `src/model/cuda_train_step.py` (`make_grpo_train_step` GSPO mode)
  - `src/model/mlx_train_step.py` (`make_grpo_train_step` GSPO mode)
- **Tests:**
  - `tests/test_grpo.py` (GSPO ratio/clip math, DAPO filtering, Dr. GRPO, execution-gated static rewards)
  - `tests/test_grpo_train_step.py` (MLX GSPO loss parity + multi-step MoE RL update stability)
  - `tests/test_cuda_post_training.py` (CUDA/CPU-torch GSPO loss parity + multi-step MoE RL update stability)
  - `tests/test_import_guard.py` (portable seam check)
