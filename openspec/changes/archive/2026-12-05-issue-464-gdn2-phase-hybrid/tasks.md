# Tasks

## 1. Config Schema, Validation, and Session Sizing

- [x] 1.1 Add `recurrent_mixer` (`"mamba2"` | `"gdn2"`), `gdn_n_heads`, `gdn_head_dim`, `gdn_use_rope_phase`, `gdn_use_trapezoidal`, and `gdn_conv_width` to `MambaConfig` in `src/model/blocks.py`, with derived properties, strict `validate()` checks, and exact `parameter_breakdown()` accounting, and update `src/serve/sessions.py::per_session_state_floats` for GDN-2; verify with `.venv/bin/python -m pytest tests/test_gdn2.py -k "config or sizing"` and `tests/test_import_guard.py`

## 2. MLX Backend GDN-2 Implementation & Conformance

- [x] 2.1 Implement `GDN2Block` (chunkwise WY scan with block-recursive unit-lower-triangular inversion, boundary-safe causal depthwise Conv1D + SiLU, L2-norm + optional RoPE phase rotation, optional trapezoidal write blend, decoupled erase/write state update, `RMSNorm(y) * SiLU(g)` output) and wire `MLXMambaModel` (`_make_layer`, `init_state`, `clone_state`, `step` with `reset_mask`, `prefill`, `forward` with `seg_ids`) in `src/model/mlx_backend.py`; verify fp32 `forward == step`, `prefill == decode`, `reset_mask`, `seg_ids`, `clone_state`, parameter count exactness, and portable `safetensors` round-trip via `.venv/bin/python -m pytest tests/test_gdn2.py -k "not cuda"`

## 3. CUDA Backend GDN-2 Implementation & Cross-Backend Parity

- [x] 3.1 Implement `GDN2Block` (pure-PyTorch chunkwise WY reference + optional `fla` GPU kernel hook) and wire `CUDAMambaModel` (`_make_layer`, `init_state`, `clone_state`, `step` with `reset_mask`, `prefill`, `forward` with `seg_ids`) in `src/model/cuda_backend.py` with identical portable weight keys and `.conv.weight` layout transpose; add CUDA and MLX-vs-CUDA parity tests to `tests/test_gdn2.py` and verify syntax/AST + pytest execution (running MLX-vs-CUDA parity when `torch` is available) via `.venv/bin/python -m py_compile src/model/cuda_backend.py` and `.venv/bin/python -m pytest tests/test_gdn2.py`

## 4. Matched-Budget A/B Ablation & Benchmark Record

- [x] 4.1 Implement `scripts/eval_gdn2_ablation.py` comparing `recurrent_mixer: "mamba2"` vs `"gdn2"` on `config/code-small-dense.yaml` (`code_needle.py`, `code_recall.py`, held-out TypeScript val BPB, and Apple Silicon prefill/decode tok/s), run the benchmark + matched-budget ablation on this Apple Silicon host, and record measured results and the MVP backbone decision in `docs/benchmarks.md` and `docs/feature-matrix.md`; verify via `.venv/bin/python scripts/eval_gdn2_ablation.py --mode all` and `.venv/bin/python -m pytest tests/test_gdn2.py tests/test_import_guard.py`

## 5. Full Verification

- [x] 5.1 Run full test suite (`.venv/bin/python -m pytest -q -rs`) and M4 smoke gate (`.venv/bin/python scripts/smoke_test.py --data data/split`) to confirm zero regressions across Mamba-2, hybrid, MoE, Engram, and GDN-2 paths

## Workflow follow-up

- Run `/code-review` and fix any findings (up to 2 rounds).
- Sync delta specs to `openspec/specs/architecture/gdn2-phase-hybrid/spec.md`, validate with `openspec validate --specs`, and archive the change.
