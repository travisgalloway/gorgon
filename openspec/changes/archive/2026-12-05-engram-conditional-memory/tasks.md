# Tasks

## 1. Portable Config Schema & Hash Specification

- [x] 1.1 Add `use_engram: false` and `engram_*` fields (`engram_layers`, `engram_orders`, `engram_n_heads`, `engram_head_dim`, `engram_table_size`, `engram_conv_width`, `engram_lr_scale`), validation rules, `parameter_breakdown()` / `active_parameter_breakdown()` accounting, and `is_muon_param()` / `is_engram_table_param()` helpers to `src/model/blocks.py`; verify with `.venv/bin/python -m pytest tests/test_engram.py -k "config or muon"`.
- [x] 1.2 Implement portable `src/model/engram.py` (deterministic odd `uint64` multipliers, boundary-safe `seg_ids`/`reset_mask` $N$-gram extraction, `uint64` multi-head prime hashing, and `int64` unsigned-mod equivalence helper), register `"src.model.engram"` in `tests/test_import_guard.py::PORTABLE_MODULES`, and verify with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_engram.py -k "hash or boundary"`.

## 2. MLX Backend Implementation & FP32 Conformance

- [x] 2.1 Implement `EngramBlock` and pre-block integration across `forward`, `forward_with_mtp`, `forward_hidden`, `forward_with_critics`, `prefill`, `step` (with optional `reset_mask`), `init_state`, `clone_state`, and `_portable_state_dict` / `_load_portable` in `src/model/mlx_backend.py`; verify `use_engram: false` byte-identical, step-0 identity, parameter count match, `forward == step`, `prefill == decode`, and `doc_boundary` fp32 parity via `.venv/bin/python -m pytest tests/test_engram.py -k mlx`.

## 3. CUDA Backend Implementation & Cross-Backend Parity

- [x] 3.1 Implement `EngramBlock`, `int64` bit-identical `uint64` prime hashing, and pre-block integration across `forward`, `_forward_compute`, `forward_with_mtp`, `forward_hidden`, `forward_with_critics`, `prefill`, `step` (with optional `reset_mask`), `init_state`, `clone_state`, and `_portable_state_dict` / `_load_portable` in `src/model/cuda_backend.py`; add `test_backend_parity_engram` to `tests/test_backend_parity.py` (including `CROSS_BACKEND_TESTS`) and verify syntax, `int64`-vs-`uint64` bit-exactness, and parity test wiring via `.venv/bin/python -m pytest tests/test_backend_parity.py tests/test_engram.py`.

## 4. Optimizer Routing & FSDP2 Sharding

- [x] 4.1 Route `engram_tables` to AdamW (`weight_decay=0.0`, `engram_lr_scale` multiplier) and `w_k`/`w_v` to Muon in `src/model/backend.py`, `src/model/cuda_train_step.py`, and `src/model/mlx_train_step.py`, and shard `engram_blocks` under FSDP2 in `src/model/cuda_distributed.py::wrap_backbone`; verify MLX multi-optimizer training step + LR/WD routing and CUDA routing logic via `.venv/bin/python -m pytest tests/test_engram.py -k optimizer`.

## 5. Small-Rung Ablation Harness & Verification

- [x] 5.1 Implement `scripts/eval_engram_ablation.py` supporting matched-budget baseline vs `use_engram: true` A/B comparison on `config/code-small-dense.yaml` (and fast toy/smoke mode) measuring held-out code BPB, `src/eval/code_recall.py`, and Apple Silicon batch-1 decode tok/s overhead; run Apple Silicon decode benchmark on `config/code-small-dense.yaml` (verifying `< 2%` regression) and matched-budget small-rung ablation, and update `docs/design/19-engram-conditional-memory.md` and `docs/feature-matrix.md` with implementation status and measured results.
- [x] 5.2 Run full regression and seam verification: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_engram.py tests/test_backend_parity.py tests/test_sizing.py tests/test_mlx_parity.py -q -rs`.
