# Tasks

## 1. Portable GSPO, DAPO, Dr. GRPO, and Execution-Gated Rewards (`src/train/grpo.py`)

- [x] 1.1 Implement GSPO sequence-level length-normalized importance ratios (`gspo_sequence_ratios`), clipping diagnostics (`gspo_clip_stats`), and asymmetric `clip-higher` surrogate loss (`gspo_loss_from_logprobs` with `eps_low=0.2`, `eps_high=0.28`, bounds validation, and optional KL penalty) in `src/train/grpo.py`, and add unit tests in `tests/test_grpo.py` verifying analytical ratio/clip math, asymmetry, length-invariance, and invalid-bound rejection (`pytest tests/test_grpo.py tests/test_import_guard.py -q`).
- [x] 1.2 Implement DAPO zero-variance group filtering (`nonzero_variance_group_mask`, `is_zero_variance_group`, `filter_zero_variance_groups`) and Dr. GRPO `normalize_std: bool = True` on `group_advantages` in `src/train/grpo.py`, and add unit tests in `tests/test_grpo.py` covering mixed/all-pass/all-fail/constant/all-dropped batches and Dr. GRPO mean-centered advantages (`pytest tests/test_grpo.py -q`).
- [x] 1.3 Implement `execution_gated_reward` in `src/train/grpo.py` strictly gating static/LSP/linter rewards behind `exec_reward >= pass_threshold` (zeroing static bonus/penalty on failed execution), and add unit tests in `tests/test_grpo.py` covering failed-execution gating, passing-execution ranking, partial-credit gating, and negative `static_weight` validation (`pytest tests/test_grpo.py -q`).

## 2. CUDA & MLX Backend GSPO Train-Step Parity and MoE Stability

- [x] 2.1 Extend `make_grpo_train_step` in `src/model/cuda_train_step.py` with `use_gspo: bool = False`, `eps_low: float = 0.2`, `eps_high: float = 0.28` (supporting both on-policy `old_logp=None` and off-policy 6-tuple `old_logp` + optional `ref_logp`), and add unit tests in `tests/test_cuda_post_training.py` verifying fp32 loss parity with `gspo_loss_from_logprobs` (`rtol=1e-4`), clip-higher behavior, and multi-step synthetic MoE RLVR stability (`pytest tests/test_cuda_post_training.py -q`).
- [x] 2.2 Extend `make_grpo_train_step` in `src/model/mlx_train_step.py` with matching `use_gspo`, `eps_low`, `eps_high` semantics and 6-tuple `old_logp` support, and add unit tests in `tests/test_grpo_train_step.py` verifying fp32 loss parity with `gspo_loss_from_logprobs` (`rtol=1e-4`) and multi-step synthetic MoE RLVR stability (`pytest tests/test_grpo_train_step.py -q`).

## 3. RLVR Driver Integration & End-to-End Verification

- [x] 3.1 Wire `--use-gspo`, `--gspo-eps-low`, `--gspo-eps-high`, `--dapo-filter`, and `--normalize-std`/`--no-normalize-std` into `scripts/rlvr.py` (including `old_logp` support in `collate_rollouts` and zero-variance skip telemetry), and verify with `pytest tests/test_grpo.py tests/test_grpo_train_step.py tests/test_cuda_post_training.py tests/test_rlvr_math.py tests/test_import_guard.py -q`.
