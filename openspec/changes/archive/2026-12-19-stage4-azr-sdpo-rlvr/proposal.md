# Proposal

## Why

Pure RLVR applied directly to a small base model shrinks large-$k$ `pass@k` coverage and risks entropy collapse (`arXiv:2504.13837`), while static RLVR prompt sets saturate quickly and cannot legally be expanded with proprietary teacher transcripts under Gorgon's clean-license / zero-Claude boundary. Stage 4 needs an enforced post-SFT ordering guard, a zero-external-data proposer–solver self-play loop (`AZR`, `arXiv:2505.03335`), and on-policy token-level self-distillation (`SDPO` / `GKD`) from Gorgon's own verified rollouts so the `~1.14B`-active hybrid MoE backbone compounds coding reasoning capability safely and portably across CUDA and MLX.

## What Changes

- **Post-SFT Ordering Guard (`arXiv:2504.13837`)**:
  - Persist durable stage provenance metadata (`stage_meta`) in portable checkpoint sidecars (`<weights>.config.json`) from `scripts/sft.py` and `src/train/checkpoint.py`.
  - Add a portable guard (`src/train/post_sft_guard.py`) that validates SFT completion provenance before any Stage 4 RLVR, AZR, or SDPO run and explicitly rejects zero-SFT / `"pretrain"` checkpoints.
- **Clean-License AZR Proposer–Solver Self-Play (`arXiv:2505.03335`)**:
  - Add a portable proposer–solver task engine (`src/train/azr.py`) supporting deduction, abduction, and induction coding tasks in Python and TypeScript with zero external datasets and strict clean-license provenance enforcement.
  - Shape proposer rewards to peak at intermediate solver pass rates ($0 < p < 1$), return `0.0` for trivial ($p = 1$) or impossible ($p = 0$) tasks, and penalize invalid/non-deterministic tasks.
  - Wire solver verification through isolated read-only test mounts in `src/runtime/sandbox.py`, optional Python/Linux RLVR-only `src/lsp/` static verification gated via `execution_gated_reward`, and `AsyncVerifierQueue` (`src/train/async_rlvr.py`), updating policy weights via GSPO + R3 + DAPO (`src/train/grpo.py`).
- **On-Policy Self-Distillation (`SDPO` / `GKD`)**:
  - Add portable token-level self-distillation math, `pass@k` coverage estimators, and entropy-collapse monitoring in `src/train/sdpo.py`.
  - Add `make_sdpo_train_step` to both `src/model/mlx_train_step.py` and `src/model/cuda_train_step.py` (exposed lazily via `src/model/backend.py`) so Gorgon distills strictly from its own verified/refined rollouts (frozen Gorgon policy/EMA snapshot, zero external teacher).
- **Driver & Boundary Enforcement**:
  - Add `scripts/azr_sdpo.py` to orchestrate Stage 4 post-SFT AZR + SDPO runs behind `get_backend()` and wire `--enforce-post-sft` into `scripts/rlvr.py`.
  - Register all new portable modules (`src.train.post_sft_guard`, `src.train.azr`, `src.train.sdpo`) in `tests/test_import_guard.py::PORTABLE_MODULES`.

## Non-Goals

- No external proprietary teacher models, API calls, or Claude-generated transcripts/prompts.
- No `src/lsp/` imports in `src/serve/`, `src/runtime/`, or the Rust `harness/` workspace.
- No changes to Stage 3 pretraining configs (`config/code-large-v2.yaml`) or Mamba-2/MoE forward architecture.
- No distributed multi-node RPC or Ray/vLLM dependencies; async verification stays on the bounded stdlib `AsyncVerifierQueue`.

## Affected GitHub Issues

- `#551` (Stage 4: Post-SFT Ordering Guard, AZR Proposer–Solver Self-Play, and On-Policy SDPO/GKD Self-Distillation)
- Builds on `#488` (GSPO + R3 + DAPO), `#533` (`AsyncVerifierQueue` + TIS), and `#353` (`src/runtime/sandbox.py`).

## Capabilities

### New Capabilities
- `training/azr-sdpo-post-sft-rlvr`: Enforces post-SFT ordering provenance for Stage 4 RLVR/AZR/SDPO, implements zero-external-data AZR proposer–solver self-play wired through isolated sandboxes, `AsyncVerifierQueue`, and GSPO/R3/DAPO, and provides on-policy token-level self-distillation (`SDPO`/`GKD`) with `pass@k` coverage and entropy telemetry across CUDA and MLX.

### Modified Capabilities
<!-- None; existing training/rlvr-gspo-dapo and training/rlvr-async-verifier-queue contracts remain backward-compatible. -->

## Impact

- **Portable training & checkpointing**: `src/train/checkpoint.py`, `src/train/post_sft_guard.py`, `src/train/azr.py`, `src/train/sdpo.py`, `src/train/mvp_rlvr.py`.
- **Backend train steps & factory**: `src/model/mlx_train_step.py`, `src/model/cuda_train_step.py`, `src/model/backend.py`.
- **CLI drivers**: `scripts/sft.py`, `scripts/rlvr.py`, `scripts/azr_sdpo.py`.
- **Tests & CI guards**: `tests/test_import_guard.py`, `tests/test_stage4_post_sft_guard.py`, `tests/test_stage4_azr.py`, `tests/test_stage4_sdpo.py`.
- **Documentation**: `docs/design/27-capacity-and-small-model-scaling.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
