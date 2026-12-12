# Tasks

## 1. Portable GSPO Bounds (`3e-4 / 4e-4`), SAPO Objective, R3 Alignment & KL Telemetry (`src/train/grpo.py`)

- [x] 1.1 Update default GSPO clip bounds to `DEFAULT_GSPO_EPS_LOW = 3e-4` and `DEFAULT_GSPO_EPS_HIGH = 4e-4` in `src/train/grpo.py` (`gspo_clip_stats`, `gspo_loss_from_logprobs`), and update/extend `tests/test_grpo.py` to assert `3e-4 / 4e-4` default asymmetric clipping behavior; verify via `.venv/bin/python -m pytest tests/test_grpo.py -k gspo`.
- [x] 1.2 Implement `sapo_soft_gate` and `sapo_loss_from_logprobs` in `src/train/grpo.py` (smooth asymmetric temperature gating with `tau_pos=1.0`, `tau_neg=1.05`, unit derivative at `s=1.0`, validation rejecting non-positive/non-finite temperatures) and add analytical unit tests in `tests/test_grpo.py`; verify via `.venv/bin/python -m pytest tests/test_grpo.py -k sapo`.
- [x] 1.3 Implement portable R3 rollout-routing alignment (`align_rollout_routing_for_training`) and train-vs-rollout KL telemetry (`train_rollout_kl_stats`) in `src/train/grpo.py`, add unit tests in `tests/test_grpo.py`, and confirm seam hygiene via `.venv/bin/python -m pytest tests/test_grpo.py tests/test_import_guard.py`.

## 2. FP32 Router Guard & Rollout Routing Replay (R3) in CUDA and MLX Backends

- [x] 2.1 Enforce strictly FP32 router linear projection (`F.linear(_f32(xn), _f32(self.router.weight))`) and add R3 recording/replay hooks (`set_moe_routing_record`, `pop_moe_recorded_routing`, `set_moe_replay_routing`) on `MoEBlock` and `TorchMambaModel` in `src/model/cuda_backend.py`, keeping router softmax gradients live and guarding replay renormalization against zero-denom; verify via `.venv/bin/python -m pytest tests/test_cuda_post_training.py -k "r3 or router"`.
- [x] 2.2 Enforce strictly FP32 router linear projection (`_f32(xn) @ _f32(self.router.weight).T`) and add matching R3 recording/replay hooks (`set_moe_routing_record`, `pop_moe_recorded_routing`, `set_moe_replay_routing`) on `MoEBlock` and `MLXMambaModel` in `src/model/mlx_backend.py`; verify via `.venv/bin/python -m pytest tests/test_grpo_train_step.py -k "r3 or router"`.

## 3. CUDA & MLX Training Steps (GSPO `3e-4 / 4e-4`, SAPO, R3 Replay, Train-vs-Rollout KL) & RLVR Driver

- [x] 3.1 Update `make_grpo_train_step` in `src/model/cuda_train_step.py` to default `eps_low=3e-4, eps_high=4e-4`, add `use_sapo`, `sapo_tau_pos`, `sapo_tau_neg` (mutually exclusive with `use_gspo`), support optional 7th micro-batch element `replay_routing` inside `try ... finally: model.set_moe_replay_routing(None)`, and return `train_rollout_kl` metrics; add parity, live-router-gradient, and multi-step synthetic MoE R3/SAPO stability tests in `tests/test_cuda_post_training.py` and verify via `.venv/bin/python -m pytest tests/test_cuda_post_training.py`.
- [x] 3.2 Update `make_grpo_train_step` in `src/model/mlx_train_step.py` with identical GSPO `3e-4 / 4e-4` defaults, SAPO support, R3 `try ... finally` replay wiring, and `train_rollout_kl` metrics; add parity, live-router-gradient, and multi-step synthetic MoE R3/SAPO stability tests in `tests/test_grpo_train_step.py` and verify via `.venv/bin/python -m pytest tests/test_grpo_train_step.py`.
- [x] 3.3 Update `scripts/rlvr.py` defaults (`--gspo-eps-low 3e-4`, `--gspo-eps-high 4e-4`), add `--use-sapo`, `--sapo-tau-pos`, `--sapo-tau-neg`, and `--use-r3` CLI flags with rollout routing recording/alignment and `train_rollout_kl` telemetry, and update `tests/test_rlvr_math.py`; verify via `.venv/bin/python -m pytest tests/test_rlvr_math.py`.

## 4. Read-Only Test-Harness Container Mounting (`src/runtime/sandbox.py`)

- [x] 4.1 Add `test_harness_dir` and `container_test_dir` (default `"/tests"`) to `SandboxConfig` and `ContainerSandbox` in `src/runtime/sandbox.py`, enforce disjoint absolute container and resolved host paths against `workspace_dir` / `container_workdir` (raising `ValueError` on overlap/nesting), and bind-mount `test_harness_dir` strictly `:ro` in both `build_run_args()` and `start()`; add unit tests in `tests/test_sandbox_execution.py` covering ephemeral/persistent `:ro` mounts and all invalid-path rejections, and verify via `.venv/bin/python -m pytest tests/test_sandbox_execution.py tests/test_import_guard.py`.

## 5. Living Documentation & End-to-End Integration Verification

- [x] 5.1 Update `docs/feature-matrix.md` (mark `POST-5` shipped/updated with `#488` GSPO `3e-4 / 4e-4` + R3 + SAPO + FP32 router guard, and update `AGENT-5` for `#488` read-only test-harness mounting) and `docs/test-plan.md` (document new GSPO/SAPO/R3/router/sandbox-ro test coverage); verify docs accuracy against changed files.
- [x] 5.2 Run the combined RLVR, backend parity, seam guard, and sandbox test suite (`.venv/bin/python -m pytest tests/test_import_guard.py tests/test_grpo.py tests/test_grpo_train_step.py tests/test_cuda_post_training.py tests/test_rlvr_math.py tests/test_sandbox_execution.py -q`) and verify all tests pass with zero skips on available backends.
