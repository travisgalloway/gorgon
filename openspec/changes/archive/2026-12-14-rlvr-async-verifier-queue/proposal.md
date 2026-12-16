# Proposal

## Why

Stage 4 RLVR training (`scripts/rlvr.py`, `src/train/mvp_rlvr.py`) currently runs rollout generation, CPU/IO-bound verification (Docker sandboxes, `src/lsp/` `tsserver`/`tsc`/`prettier`/`opengrep`, AST mutation testing), and GPU policy updates sequentially per step, creating severe GPU idle bubbles. In addition, Gorgon's MoE RLVR pipeline implements Rollout Routing Replay (R3) without yet measuring empirical rollout-vs-train top-$k$ router agreement % or R3 KL delta, nor guarding asynchronous off-policy rollouts with staleness bounds and Truncated Importance Sampling (TIS) (GitHub issue `#533`).

## What Changes

- **Bounded asynchronous rollout/verifier worker queue (`src/train/async_rlvr.py`)**: Add a portable, stdlib-only (`threading` + `queue` + `numpy`) decoupled rollout/verifier queue borrowing the TransferQueue/Orchestrator pattern from `verl`/`AReaL`/`prime-rl` without adopting Ray or vLLM. Supports bounded queue backpressure, configurable `max_staleness` policy-version drops, deterministic per-task seeding, clean context-manager teardown, and queue telemetry.
- **Truncated Importance Sampling (TIS) weighting (`src/train/grpo.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`)**: Add configurable off-policy TIS importance weighting (`use_tis`, `tis_cap`) with detached ratio truncation and effective-sample-size diagnostics, matching portable numpy reference within `1e-4` relative tolerance across CUDA and MLX backends.
- **MoE rollout-vs-train router-drift & R3 KL-delta telemetry (`src/train/grpo.py`, `src/model/cuda_backend.py`, `src/model/mlx_backend.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`)**: Capture live training-pass MoE top-$k$ expert selections (even when R3 replay is active) and log per-step `router_agreement_pct`, `router_exact_match_pct`, `router_agreement_per_layer`, and optional `r3_kl_delta` (with vs. without R3 replay) in step metrics and `telemetry.json`.
- **RLVR driver & plan integration (`src/train/mvp_rlvr.py`, `scripts/rlvr.py`)**: Expose validated async queue, staleness, TIS, and router-drift flags in `MVPRLVRPlan` and `scripts/rlvr.py`, preserving backward-compatible synchronous defaults when disabled.
- **Clean-license external task/sandbox library evaluation (`docs/design/25-training-and-serving-frameworks-audit.md`)**: Document the technical and licensing evaluation of `PrimeIntellect-ai/verifiers`, `harbor-framework/harbor`, and procedural `SWE-smith` repo-to-Docker harnesses with explicit **zero-Claude-generated-text** and permissive-license-only guardrails.
- **Seam guard & living docs (`tests/test_import_guard.py`, `docs/feature-matrix.md`, `docs/test-plan.md`)**: Register `src.train.async_rlvr` in `PORTABLE_MODULES` and update feature matrix and test plan entries.

### Non-Goals

- Adopting Ray, vLLM, SGLang, or replacing Gorgon's custom `scripts/rlvr.py` / `ModelInterface` trainer with `verl`, `AReaL`, `prime-rl`, or `slime`.
- Running `src/lsp/` or Docker verifiers in live user-facing inference or the cross-platform Rust `harness/`.
- Ingesting any Claude-generated text, problem statements, patches, or trajectories from external SWE datasets into SFT, DPO, or RLVR corpora.
- Multi-node distributed rollout serving (single-host async overlap of GPU policy + CPU/IO verifier workers is in scope for `#533`).

## Capabilities

### New Capabilities
- `training/rlvr-async-verifier-queue`: Decoupled bounded async rollout/verifier queue with backpressure, policy-version staleness drops, deterministic seeding, clean teardown, Truncated Importance Sampling (TIS) off-policy weighting, per-step MoE rollout-vs-train top-$k$ router-agreement % and R3 KL-delta telemetry, and clean-license evaluation of trainer-agnostic external task/sandbox libraries (`#533`).

### Modified Capabilities
<!-- No existing spec requirements are broken; synchronous RLVR, GSPO/SAPO/R3, and MVP RLVR defaults remain backward-compatible. -->

## Impact

- **Affected GitHub Issues**: `#533` (and cross-referenced in `docs/design/25-training-and-serving-frameworks-audit.md`).
- **Portable Python (`above src/model/interface.py`)**: New `src/train/async_rlvr.py`; extensions to `src/train/grpo.py`, `src/train/mvp_rlvr.py`, and `scripts/rlvr.py`. Zero `mlx`/`torch`/`bitsandbytes` imports above the seam.
- **Hardware Backends (`src/model/`)**: Minimal live-routing capture hook in `cuda_backend.py` and `mlx_backend.py` (active only when `_record_routing=True`), plus TIS weighting and router-agreement telemetry in `cuda_train_step.py` and `mlx_train_step.py`.
- **Tests & Docs**: New/extended hermetic unit & parity tests in `tests/test_rlvr_async_queue.py`, `tests/test_grpo.py`, `tests/test_grpo_train_step.py`, `tests/test_mvp_rlvr.py`, and `tests/test_import_guard.py`; documentation updates in `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
