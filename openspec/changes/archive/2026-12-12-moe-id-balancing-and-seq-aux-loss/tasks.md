# Tasks

## 1. Config Schema & Portable ID Balancing (`src/model/blocks.py`, `src/train/moe_balance.py`)

- [x] 1.1 Update `MambaConfig` in `src/model/blocks.py` to accept `moe_balance_mode="id"` (fixing the stale citation to `arXiv:2609.39137`), add `moe_balance_anneal_frac: float = 0.0` (validated in `[0.0, 1.0]`) and `moe_seq_aux_loss_alpha: float = 0.0` (validated `>= 0.0`, non-bool), and verify config validation unit tests in `tests/test_moe_balance.py` pass via `.venv/bin/python -m pytest tests/test_moe_balance.py -k "config or validate"`.
- [x] 1.2 Implement `"id"` mode (ID Balancing: magnitude-aware Integral + conditional Derivative, suppressing derivative kicks across zero-crossings and omitting oscillatory proportional jumps) alongside global-batch accumulation (`accumulate` / `flush_and_update`) and `state_dict` / `load_state_dict` persistence in `src/train/moe_balance.py`; verify skewed-domain synthetic traffic tests (bounded `MaxVio`/`MinVio`, zero oscillation, zero-crossing D suppression, uniform-scale invariance, global-batch reduction, and state round-trip) in `tests/test_moe_balance.py` pass via `.venv/bin/python -m pytest tests/test_moe_balance.py -k "id_balanc or global_batch"`.

## 2. Late-Stage `gamma -> 0.0` Bias-Rate Annealing (`src/train/moe_balance.py`, `src/train/loop.py`)

- [x] 2.1 Implement `annealed_balance_rate(base_rate, progress, anneal_frac=0.04)` and `MoEBalancer.set_progress(progress)` (with `base_rate` + `anneal_frac` wired from `balancer_for_config(cfg)`, treating `rate <= 0.0` as frozen no-op) in `src/train/moe_balance.py`, and wire per-step token progress (`tokens_seen / total_tokens`) into `src/train/loop.py`; verify constant-before-window, linear decay over final 3.5–5% of tokens, zero-rate freeze at `progress >= 1.0`, and disabled (`anneal_frac=0.0`) backward-compatibility tests in `tests/test_moe_balance.py` pass via `.venv/bin/python -m pytest tests/test_moe_balance.py -k "anneal"`.

## 3. Optional Sequence-Wise Balance Loss (`alpha = 1e-4`) Across Portable, CUDA, and MLX Paths

- [x] 3.1 Implement portable reference `sequence_aux_loss(probs, topk_mask, alpha=1e-4)` in `src/train/moe_balance.py` (no backend imports) and add unit tests in `tests/test_moe_balance.py` verifying exact `alpha` at uniform routing, strictly higher loss on collapsed sequences, and `0.0` when `alpha == 0.0`; verify via `.venv/bin/python -m pytest tests/test_moe_balance.py -k "seq_aux"`.
- [x] 3.2 Implement checkpoint-safe differentiable sequence-wise balance loss (`forward_with_aux` on `MoEBlock` / `PairedBlock`, `pop_moe_seq_aux_loss` on `CUDAMambaModel`) in `src/model/cuda_backend.py` and add it to the primary loss in `src/model/cuda_train_step.py` (`make_train_step`, `make_sft_train_step`) when `moe_seq_aux_loss_alpha > 0.0`; add CPU-torch tests in `tests/test_cuda_moe_balance.py` covering `alpha=1e-4` value parity against `sequence_aux_loss`, finite non-zero router gradients (both `grad_checkpoint=False` and `grad_checkpoint=True`), and `alpha=0.0` byte-identity; verify via `.venv/bin/python -m pytest tests/test_cuda_moe_balance.py`.
- [x] 3.3 Implement matching checkpoint-safe differentiable sequence-wise balance loss (`forward_with_aux` on `MoEBlock` / `PairedBlock`, `pop_moe_seq_aux_loss` on `MLXMambaModel`) in `src/model/mlx_backend.py` and add it to the primary loss in `src/model/mlx_train_step.py` (`make_train_step`, `make_sft_train_step`) when `moe_seq_aux_loss_alpha > 0.0`; add MLX tests in `tests/test_moe_balance_mlx.py` covering `alpha=1e-4` value parity against `sequence_aux_loss`, finite non-zero router gradients (both `grad_checkpoint=False` and `grad_checkpoint=True`), ID Balancing end-to-end de-collapse, and `alpha=0.0` byte-identity; verify via `.venv/bin/python -m pytest tests/test_moe_balance_mlx.py`.

## 4. Production Config Hygiene, Living Docs & Full Seam Verification

- [x] 4.1 Update `config/code-large-v2.yaml` to set `moe_balance_mode: id`, `moe_balance_anneal_frac: 0.04`, and `moe_seq_aux_loss_alpha: 0.0001` (preserving existing `toy-moe.yaml` and `code-small-moe.yaml` defaults), and update `docs/feature-matrix.md` and `docs/test-plan.md` for `#491`; verify config loading and existing tests pass via `.venv/bin/python -m pytest tests/test_moe.py tests/test_moe_balance.py`.
- [x] 4.2 Run the portable seam guard and full affected MoE test suite (`.venv/bin/python -m pytest tests/test_import_guard.py tests/test_moe_balance.py tests/test_cuda_moe_balance.py tests/test_moe_balance_mlx.py tests/test_moe.py`) and verify zero failures and zero backend leaks above `src/model/interface.py`.

## Workflow follow-up

- Sync delta specs and archive `moe-id-balancing-and-seq-aux-loss` once implementation and review are complete.
