# Proposal

## Why

The 2024–2026 architecture research review (`docs/design/24-architecture-research-review.md`, Issue `#488`) identified three P0 RLVR correctness and stability gaps that must be closed before Stage 3 post-training:

1. **Disabled GSPO clipping:** Sequence-level geometric-mean importance ratios $s_i(\theta)$ in GSPO (arXiv:2507.18071) concentrate tightly around $1.0$ and require tight clip bounds ($\epsilon_{\text{low}} = 3\times 10^{-4}$, $\epsilon_{\text{high}} = 4\times 10^{-4}$); the current token-level defaults (`0.2 / 0.28`) effectively disable clipping.
2. **MoE train-inference routing mismatch:** Standalone GSPO does not eliminate discrete top-$k$ expert flipping between rollout decode and training forward (compounded by low-precision router matmuls under `bf16`/`fp16`), risking MoE RL collapse. Adding **Rollout Routing Replay (R3)** (arXiv:2510.11370), an **FP32 router projection guard**, train-vs-rollout KL telemetry, and **SAPO** (smooth asymmetric soft-gated policy optimization, arXiv:2511.20347) closes this gap.
3. **RLVR test-harness tampering:** Containerized RLVR sandboxes (`src/runtime/sandbox.py`) currently mount only the writable workspace; test suites must be mounted strictly read-only outside the writable workspace (arXiv:2603.07084) so candidate rollouts cannot edit or weaken tests.

## What Changes

- **Affected GitHub Issue:** `#488` (`[RLVR / P0] Fix GSPO clip bounds (3e-4–4e-4) and add Rollout Routing Replay (R3) + SAPO + FP32 router guard`).
- **BREAKING (default hyperparameters):** Change default GSPO asymmetric clip bounds from `eps_low=0.2, eps_high=0.28` to `eps_low=3e-4, eps_high=4e-4` across `src/train/grpo.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`, and `scripts/rlvr.py`.
- **Add Rollout Routing Replay (R3) + FP32 router guard + train-vs-rollout KL telemetry:**
  - Enforce strictly FP32 router projection matmuls in `MoEBlock._moe` on both CUDA/PyTorch (`src/model/cuda_backend.py`) and MLX (`src/model/mlx_backend.py`) regardless of `config.precision`.
  - Add routing recording during rollout (`prefill` / `step`) and routing replay during training (`forward`) on `MoEBlock` and both backend model classes (`set_moe_routing_record`, `pop_moe_recorded_routing`, `set_moe_replay_routing`), preserving live softmax gradients into `self.router.weight`.
  - Add portable routing-alignment and train-vs-rollout KL telemetry helpers in `src/train/grpo.py`, wire optional replay routing into `make_grpo_train_step` on both backends, and expose `--use-r3` in `scripts/rlvr.py`.
- **Add SAPO (Soft Adaptive Policy Optimization):**
  - Implement portable `sapo_soft_gate` and `sapo_loss_from_logprobs` in `src/train/grpo.py` with smooth asymmetric temperature gating ($\tau_{\text{pos}}$, $\tau_{\text{neg}}$).
  - Support `use_sapo`, `sapo_tau_pos`, `sapo_tau_neg` in `make_grpo_train_step` (mutually exclusive with `use_gspo`) on both CUDA and MLX backends, and expose `--use-sapo`, `--sapo-tau-pos`, `--sapo-tau-neg` in `scripts/rlvr.py`.
- **Enforce read-only test-harness mounting in `src/runtime/sandbox.py`:**
  - Add `test_harness_dir` and `container_test_dir` (default `"/tests"`) to `SandboxConfig` and `ContainerSandbox`.
  - Reject overlapping or nested container/host paths between `workspace_dir` / `container_workdir` and `test_harness_dir` / `container_test_dir` with `ValueError`.
  - Always bind-mount `test_harness_dir` with `:ro` in both ephemeral (`build_run_args`) and persistent (`start`) container invocations regardless of `config.read_only`.

### Scope & Non-Goals

- **In Scope:**
  - GSPO default bound fix (`3e-4 / 4e-4`), SAPO objective, R3 recording/replay with live router gradients, FP32 router matmul guard, train-vs-rollout KL telemetry, and read-only container test-harness mounting.
  - CUDA/PyTorch and MLX training-step parity, portable seam hygiene (`tests/test_import_guard.py`), multi-step synthetic MoE RLVR stability verification, and living doc updates (`docs/feature-matrix.md`, `docs/test-plan.md`).
- **Non-Goals:**
  - Changing backbone architecture shapes (`#489`), Muon optimizer routing (`#487`), WSD/AST-FIM data pipelines (`#490`), or ID load balancing (`#491`).
  - Adding new live Docker CI runners (container mount enforcement is verified via CLI argument/config validation and unit tests without requiring a Docker daemon in CI).
  - Modifying the Rust agent harness (`harness/`) or live inference LSP boundaries.

## Capabilities

### New Capabilities

- `runtime/sandbox-test-isolation`: Containerized RLVR sandbox enforcement that mounts test harnesses strictly read-only outside the agent's writable workspace and rejects overlapping host/container mount paths.

### Modified Capabilities

- `training/rlvr-gspo-dapo`: Update default GSPO sequence-level clipping bounds to `3e-4 / 4e-4`, add Rollout Routing Replay (R3) with FP32 router logits and train-vs-rollout KL telemetry, and add the opt-in SAPO smooth asymmetric soft-gated policy objective.

## Impact

- **Portable RLVR math & telemetry (above seam):** `src/train/grpo.py` (stays strictly numpy-only; verified by `tests/test_import_guard.py`).
- **Backend MoE routing & train steps (below seam):** `src/model/cuda_backend.py`, `src/model/mlx_backend.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`.
- **RLVR CLI driver:** `scripts/rlvr.py`.
- **Runtime sandbox (above seam):** `src/runtime/sandbox.py`.
- **Tests & living docs:** `tests/test_grpo.py`, `tests/test_grpo_train_step.py`, `tests/test_cuda_post_training.py`, `tests/test_rlvr_math.py`, `tests/test_sandbox_execution.py`, `docs/feature-matrix.md`, `docs/test-plan.md`.
