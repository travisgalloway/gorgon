# Design

## Context

See [proposal.md](proposal.md) for motivation. Currently, `scripts/rlvr.py` runs each RLVR step synchronously: (1) batched rollout generation (`model.prefill` + `model.step`), (2) `score_rollouts(...)` over a `ThreadPoolExecutor` that blocks the GPU until every Docker/`src/lsp/`/mutation verifier completes, and (3) `grpo_step(model, [mb], lr)`. While R3 rollout routing recording/replay (`set_moe_routing_record`, `pop_moe_recorded_routing`, `set_moe_replay_routing`) and `train_rollout_kl_stats` exist on both CUDA (`src/model/cuda_backend.py`, `src/model/cuda_train_step.py`) and MLX (`src/model/mlx_backend.py`, `src/model/mlx_train_step.py`), there is no decoupled async pipeline between rollouts and verification, no staleness/TIS protection for off-policy batches, and no live rollout-vs-train top-$k$ router agreement telemetry.

Hard architectural constraints:
- Single hardware seam (`src/model/interface.py`): portable modules above the seam (`src/train/*`) must never import `mlx`, `torch`, or `bitsandbytes` (enforced by `tests/test_import_guard.py`).
- Numerical parity across CUDA and MLX backends in fp32 at `~1e-4` relative tolerance.
- `src/lsp/` and Docker sandboxes stay strictly in Python RLVR; never in live serving or Rust `harness/`.
- Clean-license data boundary: zero Claude-generated text in any SFT/DPO/RLVR corpus.

## Goals / Non-Goals

**Goals:**
- Overlap CPU/IO-bound verification with GPU rollout generation and policy updates using a bounded stdlib-only queue (`src/train/async_rlvr.py`) with deterministic backpressure, staleness filtering, deterministic per-task seeding, and leak-free teardown.
- Protect off-policy updates from variance blowup via Truncated Importance Sampling (TIS) in `src/train/grpo.py` with CUDA/MLX training-step parity.
- Capture live training-pass MoE top-$k$ routing (even when R3 replay overrides expert dispatch) and emit per-step `router_agreement_pct`, `router_exact_match_pct`, `router_agreement_per_layer`, and optional `r3_kl_delta`.
- Wire validated config/CLI options cleanly into `MVPRLVRPlan` (`src/train/mvp_rlvr.py`) and `scripts/rlvr.py` with backward-compatible synchronous defaults.
- Record the clean-license build-vs-buy evaluation of `PrimeIntellect-ai/verifiers`, `harbor-framework/harbor`, and procedural `SWE-smith` in `docs/design/25-training-and-serving-frameworks-audit.md`.

**Non-Goals:**
- Introducing Ray, vLLM, or multi-node actor/learner RPC infrastructure.
- Changing existing synchronous RLVR math or default behavior when `--async-verifier-queue` and `--use-tis` are off.
- Modifying the Rust `harness/` or live `src/serve/` server.

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph GPU["GPU / Policy Thread (scripts/rlvr.py)"]
        R["Batched Rollout Generation<br/>policy_version = v<br/>record rollout_logp + rollout topk_ids"]
        U["Policy Update (grpo_step)<br/>GSPO/SAPO + TIS weight + R3 replay<br/>live router capture -> agreement %"]
    end

    subgraph Q["Portable AsyncVerifierQueue (src/train/async_rlvr.py)"]
        SQ["Bounded Submission Queue<br/>maxsize = async_queue_size<br/>(backpressure)"]
        W["Verifier Worker Threads (N)<br/>Docker / src/lsp/ / Mutation<br/>deterministic derive_task_seed()"]
        RQ["Bounded Result Queue<br/>+ Staleness Filter<br/>drop if (v_now - v_rollout) > max_staleness"]
    end

    R -->|"submit(AsyncRolloutTask)"| SQ
    SQ --> W
    W --> RQ
    RQ -->|"get_ready(v_now)"| U
    U -->|"v_now += 1"| R
```

## Decisions

### 1. Stdlib-Only Bounded Queue (`src/train/async_rlvr.py`) Instead of Ray / Asyncio
- **Decision**: Implement `AsyncVerifierQueue` in a new portable module `src/train/async_rlvr.py` using Python stdlib (`threading.Thread`, `queue.Queue`, `threading.Event`, `threading.Lock`, `dataclasses`, `hashlib`/`numpy.random.SeedSequence`) and register `src.train.async_rlvr` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Rationale**: Existing verifiers (`LspVerifier`, `MutationExecutionLspVerifier`, `SandboxedCodeVerifier`, `MemoizedVerifier`) are synchronous blocking callables that already run in `ThreadPoolExecutor`. Using bounded `queue.Queue(maxsize=max_queue_size)` for both pending and ready queues gives deterministic backpressure, zero extra dependencies, zero hardware imports, and clean hermetic unit testing without Ray or event-loop friction.
- **Alternatives Considered**:
  - `Ray` / `verl` TransferQueue: heavy distributed dependency incompatible with Gorgon's single-host/lean-stack design.
  - `asyncio`: requires wrapping synchronous subprocess/LSP verifiers in thread executors anyway and complicates synchronous `scripts/rlvr.py` driver integration.

### 2. Policy-Version Staleness Guard + Detached TIS Weighting
- **Decision**:
  - Tag each `AsyncRolloutTask` with integer `policy_version` (incremented after each completed optimizer update). On `get_ready(current_policy_version, ...)`, drop any verified batch with `current_policy_version - task.policy_version > max_staleness` (incrementing `n_dropped_stale`).
  - Add `tis_importance_weights(logp, old_logp, seq_lens, tis_cap=2.0)` and `tis_stats(...)` to `src/train/grpo.py`. In both `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py`, add `use_tis: bool = False` and `tis_cap: float = DEFAULT_TIS_CAP` to `make_grpo_train_step`.
  - Compute TIS weight as `w_i = min(exp(clip((logp_i - old_logp_i) / max(|y_i|, 1), -20, 20)), tis_cap)` with **stop-gradient / detach** (`torch.no_grad()` / `.detach()`, `mx.stop_gradient`), then multiply per-sequence policy gradient terms by `w_i` (for vanilla GRPO: `-(w * adv * logp).mean()`; for GSPO/SAPO: `-(w * surrogate).mean()`).
- **Rationale**: Detached TIS (following `verl`/`AReaL` off-policy RLVR) bounds importance-ratio variance when `max_staleness > 0` without double-differentiating through the ratio or distorting GSPO/SAPO clipping dynamics. When `logp == old_logp` (on-policy), `w_i == 1.0` identically.
- **Alternatives Considered**:
  - Unclipped importance weights: prone to gradient spikes under multi-step staleness.
  - Token-level TIS: inconsistent with Gorgon's sequence-level GSPO/SAPO formulation and MoE sequence-level stability.

### 3. Live Training Router Capture Even Under R3 Replay (`cuda_backend.py`, `mlx_backend.py`)
- **Decision**:
  - In `MoEBlock` on both `src/model/cuda_backend.py` and `src/model/mlx_backend.py`, when `self._record_routing` is `True` AND `self._replay_topk_ids` is set, compute `live_topk_ids` from the live router selection score `sel` (detached / `stop_gradient`, using the exact same tie-break contract as normal routing) and append `live_topk_ids` to `self._recorded_routing`, while still dispatching experts using `self._replay_topk_ids`.
  - Add portable `router_agreement_stats(rollout_routing, train_routing, mask=None)` to `src/train/grpo.py` computing set-overlap `router_agreement_pct` (`|S_rollout ∩ S_train| / k * 100`), `router_exact_match_pct`, and `router_agreement_per_layer`.
  - Extend `make_grpo_train_step` (both CUDA and MLX) to accept optional `rollout_routing` for telemetry even when `use_r3=False` (via an optional 8th tuple element or `apply_r3` control: keeping 7-tuple `(in, tgt, mask, adv, ref_logp, old_logp, replay_routing)` 100% backward-compatible for R3, and adding `track_router_drift: bool = False` on `make_grpo_train_step` plus an optional 8th element `rollout_routing_for_telemetry` when `replay_routing` is `None`).
  - When `--measure-r3-kl-delta` is enabled alongside `--use-r3` in `scripts/rlvr.py`, perform one `no_grad` forward pass with `replay_routing=None` on the same micro-batch to compute `train_rollout_kl_no_r3` and log `r3_kl_delta = train_rollout_kl_no_r3 - train_rollout_kl_with_r3`.
- **Rationale**: Recording `self._replay_topk_ids` during R3 would vacuously report 100% agreement. Computing `live_topk_ids` only when `self._record_routing` is `True` incurs zero overhead during normal pretraining/SFT/serving and works identically on both CUDA and MLX.
- **Alternatives Considered**:
  - Running a second full forward pass on every step just to measure router agreement: doubles MoE compute cost; unnecessary since `logits`/`probs` are already computed inside the MoE block.

### 4. Exact File Paths & Config/CLI Flags
- **New files**:
  - `src/train/async_rlvr.py`: `AsyncRolloutTask`, `VerifiedRolloutBatch`, `AsyncVerifierQueueConfig`, `AsyncVerifierQueue`, `derive_task_seed`.
  - `tests/test_rlvr_async_queue.py`: Hermetic unit tests for backpressure, staleness drops, deterministic seeding, worker error handling, clean teardown, and `MVPRLVRPlan` async/TIS/router-drift flags.
- **Modified files**:
  - `src/train/grpo.py`: `DEFAULT_TIS_CAP = 2.0`, `tis_importance_weights`, `tis_stats`, `tis_weighted_loss_from_logprobs`, `router_agreement_stats`.
  - `src/model/cuda_backend.py` & `src/model/mlx_backend.py`: live `topk_ids` capture when `_record_routing=True` during `_replay_topk_ids` forward.
  - `src/model/cuda_train_step.py` & `src/model/mlx_train_step.py`: `use_tis`, `tis_cap`, `track_router_drift` parameters on `make_grpo_train_step`; TIS loss scaling + diagnostics; live router capture + `router_agreement_stats` in step output dict.
  - `src/train/mvp_rlvr.py`: `MVPRLVRPlan` fields (`async_verifier_queue`, `async_queue_size`, `max_staleness`, `use_tis`, `tis_cap`, `track_router_drift`) with validation and `build_rlvr_command()` / `to_dict()` wiring.
  - `scripts/rlvr.py`: CLI flags `--async-verifier-queue/--no-async-verifier-queue`, `--async-queue-size`, `--max-staleness`, `--use-tis/--no-use-tis`, `--tis-cap`, `--track-router-drift/--no-track-router-drift`, `--measure-r3-kl-delta/--no-measure-r3-kl-delta`; async producer/consumer loop and telemetry logging.
  - `tests/test_import_guard.py`: register `"src.train.async_rlvr"` in `PORTABLE_MODULES`.
  - `tests/test_grpo.py`, `tests/test_grpo_train_step.py`, `tests/test_mvp_rlvr.py`: extend existing test suites for TIS math/parity, router agreement stats/live-capture-under-R3, and `MVPRLVRPlan`/CLI flags.
  - `docs/design/25-training-and-serving-frameworks-audit.md`: add Section 4 evaluating `PrimeIntellect-ai/verifiers`, `harbor-framework/harbor`, and procedural `SWE-smith` with strict clean-license / zero-Claude-text guardrails.
  - `docs/feature-matrix.md` & `docs/test-plan.md`: document `#533` capability and test coverage.

## Risks / Trade-offs

- **[Thread safety of stateful verifiers (e.g., persistent `tsserver` LSP oracle)]** → `MemoizedVerifier` already synchronizes cache access with locks and `LspVerifier` runs behind `ThreadPoolExecutor`; `AsyncVerifierQueue` defaults to `num_workers = max(1, verifier_workers)` and isolates per-task exceptions into `VerifiedRolloutBatch.error` so a failing verifier call never crashes or deadlocks worker threads.
- **[Deadlock when both submission and result queues are full]** → `scripts/rlvr.py` drains ready verified batches before blocking on new submissions and uses bounded timeouts + `try_submit`/`get_ready(timeout=...)` so the producer/consumer loop never deadlocks even when `max_queue_size == 1`.
- **[Staleness starvation if verifiers are much slower than updates]** → `scripts/rlvr.py` only increments `policy_version` when an actual optimizer update occurs; if `max_staleness == 0`, the loop waits for the in-flight batch before updating, degenerating cleanly to 1-step-ahead prefetch without starving.
- **[Clean-license contamination from external SWE datasets]** → `docs/design/25-training-and-serving-frameworks-audit.md` explicitly restricts external libraries (`verifiers`, `Harbor`, `SWE-smith`) to procedural repo-to-Docker/environment harnesses on permissively licensed repos only, forbidding ingestion of any Claude-generated text or trajectories.
