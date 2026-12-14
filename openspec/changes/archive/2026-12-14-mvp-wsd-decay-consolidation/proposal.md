# Change: MVP Pretraining WSD Decay Completion and Weight Consolidation (#432)

## Why

Issue #432 (`[MVP Train] MVP pretraining run completion and weight consolidation`) is Phase 3 of the MVP pretraining delivery pipeline (following #430 launch/monitoring orchestration and #431 preemption/R2 checkpoint sync).

While the repository already implements WSD cosine decay math (`WSDSchedule`), distributed training flags (`scripts/train_dist.py`), live telemetry monitoring (`src/train/mvp_pretrain.py`), and basic checkpoint consolidation (`src/train/consolidate.py`), three concrete gaps remain before an MVP 50B–70B pretraining run can be finalized and published as a verified baseline model:

1. **No WSD decay-phase launch or 50B–70B completion verification gate**: `src/train/mvp_pretrain.py` checks live throughput and BPB trend, but cannot generate resume-to-decay + post-decay consolidation commands or verify that a completed `metrics.jsonl` trace actually finished the full 50B–70B token budget, executed the final 20% cosine WSD decay down to its learning-rate floor, and achieved target validation perplexity / BPB.
2. **Incomplete portable architecture & layout conformance checks**: `src/train/consolidate.py` delegates weight-key verification to backend instantiation (`verify_backend_load`) and skips key/shape/layout checks when `verify_backends=()`. It does not explicitly verify MLX-canonical depthwise `conv1d.weight` layout `(d_inner, d_conv, 1)`, portable tensor dtypes (`float32`/`float16`, rejecting `bfloat16`/`float64`), tied-embedding `lm_head.weight` absence, `moe_route_bias.{i}` layer-index/shape validity, parameter count parity against `MambaConfig.num_parameters()`, or `.config.json` sidecar completeness.
3. **Missing Swift MLX runtime contract verification & completion provenance**: `src/train/consolidate.py` only checks Python `cuda` and Python `mlx` backends, with no verification against the Swift MLX engine (`swift/engine/Sources/GorgonEngine/Config.swift` and `Checkpoint.swift`) and no optional completion-gated provenance linking `metrics.jsonl` / `dcp_meta.json` into `consolidation_manifest.json`.

## What Changes

- **WSD 20% cosine decay orchestration & completion verification** (`src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`):
  - Add decay-phase launch/resume command generation (`build_decay_torchrun_command`, `build_consolidate_command`) enforcing WSD `decay_shape="cosine"`, `decay_frac=0.2`, and `freeze_router_bias_at_decay=True`, exposed via `scripts/mvp_pretrain.py decay-plan`.
  - Add `CompletionThresholds`, `CompletionReport`, `evaluate_completion_log`, and `evaluate_completion_file` verifying full 50B–70B token budget completion, trailing 20% cosine WSD LR decay to floor, target validation perplexity / BPB ceilings and decay-phase improvement, plus stability health, exposed via `scripts/mvp_pretrain.py verify-completion`.
- **Strict portable architecture conformance & Swift MLX + PyTorch CUDA cross-runtime verification** (`src/train/consolidate.py`, `scripts/consolidate_checkpoint.py`):
  - Add `verify_portable_conformance` (backend-free, runs unconditionally above the seam) verifying complete `MambaConfig` sidecar fields, portable floating dtypes (`float32`/`float16`), MLX-canonical `conv1d.weight` `(d_inner, d_conv, 1)` layout, tied-embedding `lm_head.weight` contract, `moe_route_bias.{i}` MoE-layer index/shape/dtype validity, and exact parameter count parity with `cfg.num_parameters()`.
  - Add `verify_swift_mlx_contract` (hermetic Python check mirroring `swift/engine/Sources/GorgonEngine/Config.swift` and `Checkpoint.swift`) plus optional live Swift MLX binary verification hook (`swift_verify_cmd`), recording `swift_mlx_contract` and `verified_backends` separately in `consolidation_manifest.json` (anti-BLIND).
  - Record distributed checkpoint metadata (`dcp_meta.json` `world_size`/`ep_size`/`step` when present) and optional completion-gate provenance (`--metrics`, `--require-completion`) in `consolidation_manifest.json`, with `DEFAULT_R2_BASELINE_URI = "s3://gorgon-training/baselines/mvp/"`.
- **Tests & living documentation** (`tests/test_preemption_and_consolidation.py`, `tests/test_mvp_pretrain.py`, `docs/feature-matrix.md`, `docs/test-plan.md`):
  - Extend existing test suites with hermetic coverage for decay-plan generation, 50B–70B completion & WSD decay verification (pass and negative cases), portable conformance & Swift MLX contract checks, PyTorch CUDA + Python MLX loadability, and completion-gated R2 publication.

## Non-Goals

- Executing a live 50B–70B multi-GPU cloud training run inside CI or local unit tests (this change delivers the verified orchestration, completion gate, consolidation, and cross-runtime verification code).
- Modifying Swift `GorgonEngine` model architecture or changing the portable safetensors wire format (already frozen by #166/#196).
- Introducing new hardware-backend imports above `src/model/interface.py` (all new orchestration and conformance code remains strictly above the seam).

## Affected GitHub Issues

- Closes #432 (`[MVP Train] MVP pretraining run completion and weight consolidation`)
- Builds directly on #430 (`mvp-pretrain-orchestration`) and #431 (`r2-ckpt-sync-preemption`)
