# training/rlvr-async-verifier-queue Specification

## Purpose

Defines Gorgon's portable bounded asynchronous rollout/verifier worker queue for Stage 4 RLVR, detached Truncated Importance Sampling (TIS) off-policy weighting across CUDA and MLX, per-step live MoE rollout-vs-train router-agreement and R3 KL-delta telemetry, and clean-license external sandbox evaluation guardrails.

## Requirements

### Requirement: Bounded Asynchronous Rollout and Verifier Queue
The RLVR training pipeline SHALL provide a portable, bounded asynchronous rollout/verifier worker queue that overlaps CPU/IO-bound verification (Docker sandboxes, `src/lsp/` diagnostics, AST mutation testing) with GPU rollout generation and policy updates while enforcing bounded backpressure, policy-version staleness drops, deterministic per-task seeding, and clean worker teardown without importing any hardware backend library (`mlx`, `torch`, `bitsandbytes`).

#### Scenario: Bounded queue enforces backpressure when verifier workers saturate
- **WHEN** rollouts are submitted faster than background verifier workers complete and in-flight submissions reach `max_queue_size`
- **THEN** non-blocking submission rejects excess work cleanly (or blocking submission waits up to `enqueue_timeout_s`), records backpressure telemetry (`backpressure_events`, `max_queue_depth <= max_queue_size`), and never allocates unbounded memory

#### Scenario: Policy-version staleness guard drops stale verified batches before training updates
- **WHEN** a verified rollout batch was generated at `policy_version = v_rollout` and the trainer is at `current_policy_version = v_now` with `v_now - v_rollout > max_staleness`
- **THEN** the queue drops the stale batch before returning it to the trainer, increments `n_dropped_stale`, and only yields batches satisfying `0 <= v_now - v_rollout <= max_staleness`

#### Scenario: Deterministic per-task seeding is invariant to worker completion order
- **WHEN** a sequence of rollout tasks is submitted with a fixed base seed and verified concurrently across multiple worker threads under variable verifier latencies
- **THEN** each task receives the exact same deterministic derived seed regardless of worker scheduling order or completion order

#### Scenario: Context-manager teardown cleanly joins all worker threads including on error
- **WHEN** the async verifier queue exits its context manager normally or after an exception is raised inside a verifier or caller
- **THEN** all worker threads terminate within the shutdown timeout, zero background threads remain leaked, and closing the queue a second time is an idempotent no-op

#### Scenario: Invalid queue configuration is rejected before spawning workers
- **WHEN** `max_queue_size < 1`, `num_workers < 1`, or `max_staleness < 0` is provided
- **THEN** a `ValueError` is raised before any worker thread is created

### Requirement: Truncated Importance Sampling (TIS) Off-Policy Weighting
The RLVR objective SHALL support configurable Truncated Importance Sampling (TIS) weighting that caps sequence-level length-normalized off-policy importance ratios at a finite positive upper bound `tis_cap` (detached / stop-gradient) to stabilize updates from asynchronous or off-policy rollouts across both CUDA/PyTorch and MLX backends.

#### Scenario: TIS truncates extreme off-policy ratios and reports effective sample size
- **WHEN** sequences have off-policy length-normalized importance ratios exceeding `tis_cap`
- **THEN** TIS weights equal `min(ratio, tis_cap)`, `tis_trunc_frac` reports the exact fraction of truncated sequences, `tis_max_weight <= tis_cap`, and `tis_ess` reports a finite positive effective sample size

#### Scenario: On-policy rollouts produce unit TIS weights
- **WHEN** training-pass log-probabilities equal rollout-pass log-probabilities (`logp == old_logp`)
- **THEN** every TIS weight equals `1.0`, `tis_trunc_frac == 0.0`, and the TIS-weighted objective matches the unweighted objective

#### Scenario: CUDA and MLX TIS-weighted training steps match portable reference
- **WHEN** `make_grpo_train_step` is configured with `use_tis=True` and a valid positive `tis_cap` on either the CUDA/PyTorch or MLX backend
- **THEN** the initial step loss matches the portable numpy TIS reference within `1e-4` relative tolerance and emits TIS diagnostics (`tis_mean_weight`, `tis_max_weight`, `tis_trunc_frac`, `tis_ess`)

#### Scenario: Invalid TIS cap is rejected
- **WHEN** `tis_cap <= 0.0` or a non-finite `tis_cap` is provided
- **THEN** a `ValueError` is raised before computing the objective

### Requirement: Per-Step MoE Rollout-vs-Train Router-Drift and R3 KL-Delta Telemetry
The RLVR training pipeline SHALL measure and emit per-step rollout-vs-train top-$k$ MoE router agreement percentage (comparing recorded rollout routing against live training-pass routing, both with and without R3 replay active) and optional KL delta with vs. without R3 replay in RLVR metrics logs and `telemetry.json`.

#### Scenario: Identical rollout and train routing reports 100% agreement while diverged routing reports exact set overlap
- **WHEN** rollout and training-pass top-$k$ expert indices are compared over active completion tokens (`mask > 0`)
- **THEN** identical expert sets (regardless of within-top-$k$ ordering) report `router_agreement_pct == 100.0` and `router_exact_match_pct == 100.0`, disjoint expert sets report `0.0`, and partially overlapping sets report the exact mean `|S_rollout ∩ S_train| / k * 100.0` both overall and per MoE layer

#### Scenario: Live training router agreement is measured accurately even while R3 replay overrides expert dispatch
- **WHEN** a MoE model executes a training step with R3 replay enabled (`use_r3=True`) and rollout top-$k$ routing differs from the current policy's live top-$k$ selection
- **THEN** expert dispatch uses the replayed rollout indices while router-agreement telemetry compares rollout indices against the live training router's top-$k$ selection (never vacuously reporting 100% against the replayed indices)

#### Scenario: RLVR driver emits router-agreement and optional R3 KL-delta telemetry in logs and `telemetry.json`
- **WHEN** `scripts/rlvr.py` runs on a MoE model with router-drift tracking enabled (and optionally `--measure-r3-kl-delta`)
- **THEN** step metrics and `telemetry.json["grpo"]` contain `router_agreement_pct`, `router_exact_match_pct`, `router_agreement_per_layer`, and (when `--measure-r3-kl-delta` is enabled with R3 active) `train_rollout_kl_with_r3`, `train_rollout_kl_no_r3`, and `r3_kl_delta`

### Requirement: Portable Seam Preservation and Clean-License External Sandbox Evaluation
All new async RLVR queue, TIS, and router-drift helpers above `src/model/interface.py` SHALL remain strictly portable (registered in `PORTABLE_MODULES`, zero hardware backend imports), and any reuse of external task/sandbox libraries SHALL be documented with strict clean-license and zero-Claude-generated-text guardrails.

#### Scenario: Portable seam guard passes with new async RLVR module registered
- **WHEN** `tests/test_import_guard.py` imports every module in `PORTABLE_MODULES` (including `src.train.async_rlvr`) in a fresh Python subprocess
- **THEN** zero hardware backend modules (`mlx`, `torch`, `bitsandbytes`) appear in `sys.modules` and `src.lsp` does not leak into inference/runtime modules

#### Scenario: External sandbox library evaluation enforces clean-license and zero-Claude-text policy
- **WHEN** `docs/design/25-training-and-serving-frameworks-audit.md` documents the evaluation of `PrimeIntellect-ai/verifiers`, `harbor-framework/harbor`, and procedural `SWE-smith`
- **THEN** each library has an explicit license check, build-vs-buy verdict, RLVR-only boundary (never in Rust `harness/` or live inference), and hard prohibition against ingesting any Claude-generated text, problem statements, patches, or trajectories
