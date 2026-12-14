# Tasks: MVP Pretraining WSD Decay Completion and Weight Consolidation (#432)

## 1. WSD 20% Cosine Decay Orchestration & Completion Gate

- [x] 1.1 Implement `validate_decay_plan`, `build_decay_torchrun_command`, and `build_consolidate_command` in `src/train/mvp_pretrain.py`, enforcing WSD `decay_shape="cosine"`, `decay_frac=0.2`, `freeze_router_bias_at_decay=True`, and mutually exclusive `--resume` / `--init` wiring.
  - Verify: `.venv/bin/python -m pytest tests/test_mvp_pretrain.py -k decay_plan`
- [x] 1.2 Implement `CompletionThresholds`, `CompletionReport`, `evaluate_completion_log`, and `evaluate_completion_file` in `src/train/mvp_pretrain.py` verifying 50B–70B token budget completion, monotonic trailing 20% cosine WSD LR decay to floor, finite target `val_perplexity` / `val_bpb` ceilings with decay-phase improvement, and grad-norm / LFB stability.
  - Verify: `.venv/bin/python -m pytest tests/test_mvp_pretrain.py -k completion`
- [x] 1.3 Wire `decay-plan` and `verify-completion` subcommands into `scripts/mvp_pretrain.py` with `--json` and `--strict` support and extend `tests/test_mvp_pretrain.py` with unit + CLI tests (pass and failure modes).
  - Verify: `.venv/bin/python -m pytest tests/test_mvp_pretrain.py`

## 2. Portable Architecture Conformance & Swift MLX Contract Verification

- [x] 2.1 Implement `verify_portable_conformance` in `src/train/consolidate.py` checking finite values, portable floating dtypes (`float32`/`float16`), MLX-canonical `conv1d.weight` `(d_inner, d_conv, 1)` layout, tied-embedding `lm_head.weight` contract, `moe_route_bias.{i}` MoE-layer index/shape/dtype validity, exact `MambaConfig.num_parameters()` parity, and `.config.json` sidecar completeness.
  - Verify: `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py -k portable_conformance`
- [x] 2.2 Implement `verify_swift_mlx_contract` in `src/train/consolidate.py` mirroring `swift/engine/Sources/GorgonEngine/Config.swift` (`CodingKeys`, `DtRank`, `validate()` invariants) and `Checkpoint.swift` strict loading rules, with optional `swift_verify_cmd` live execution hook and explicit anti-BLIND `live_verification` status reporting.
  - Verify: `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py -k swift_mlx_contract`

## 3. Distributed Provenance, Completion-Gated Consolidation & CLI

- [x] 3.1 Extend `resolve_source_weights` and `consolidate_checkpoint` in `src/train/consolidate.py` to add `DEFAULT_R2_BASELINE_URI`, extract `dcp_meta.json` distributed metadata (`world_size`, `ep_size`, `step`) when present, run `verify_portable_conformance` and `verify_swift_mlx_contract` unconditionally on staged weights before committing outputs, and support optional `metrics_path` / `require_completion` gating with provenance embedded in `consolidation_manifest.json`.
  - Verify: `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py -k consolidate`
- [x] 3.2 Expose `--metrics`, `--require-completion`, `--min-tokens`, `--max-tokens`, `--max-val-ppl`, `--max-val-bpb`, and `--swift-verify-cmd` in `scripts/consolidate_checkpoint.py` and extend `tests/test_preemption_and_consolidation.py` covering end-to-end consolidation, PyTorch CUDA + Python MLX loadability, Swift MLX contract + mock live hook, completion-gated publish block/pass, and manifest-last R2 upload ordering.
  - Verify: `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py`

## 4. Seam Guard, Living Docs & Full Regression Verification

- [x] 4.1 Update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect #432 completion gate, portable/Swift MLX conformance, and cross-runtime consolidation coverage.
  - Verify: `git diff --stat docs/feature-matrix.md docs/test-plan.md`
- [x] 4.2 Run the portable seam guard and full targeted test suite confirming zero backend leaks above `src/model/interface.py` and all new + existing tests green.
  - Verify: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_mvp_pretrain.py tests/test_preemption_and_consolidation.py -q -rs`
