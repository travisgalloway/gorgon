# Tasks

## 1. Portable Gradient Conformance Module & Seam Guard

- [x] 1.1 Create `src/conformance/grad_parity.py` (numpy-only, no `torch`/`mlx` imports) implementing `check_jacobian_causality`, `check_cross_doc_grad_isolation`, and `compare_param_grads` (with anti-vacuity nonzero checks, exact key-set/shape/finiteness assertions, and fp32 tolerance defaults from `src/conformance/tolerances.py::PARITY_TOLERANCES["fp32"]`), plus register `"src.conformance.grad_parity"` in `tests/test_import_guard.py::PORTABLE_MODULES`; verify with `.venv/bin/python -m pytest tests/test_import_guard.py`.
- [x] 1.2 Add unit self-tests for `src/conformance/grad_parity.py` in `tests/test_backward_causality.py` proving that `check_jacobian_causality`, `check_cross_doc_grad_isolation`, and `compare_param_grads` catch injected future-token leaks, cross-doc leaks, zeroed/vacuous grads, missing parameter keys, and out-of-tolerance diffs; verify with `.venv/bin/python -m pytest tests/test_backward_causality.py -k harness`.

## 2. Backward Jacobian Causality & Cross-Doc Isolation (`grad_checkpoint=False` & `True`)

- [x] 2.1 Implement CUDA (CPU torch) and MLX input-embedding gradient helpers (`dL / dh` through `_run_layers` + `_head(norm_f(.))`) and Jacobian causality tests ($\|\partial L_t / \partial X_{>t}\|_\infty = 0$ and $\|\partial L_t / \partial X_{\le t}\|_\infty > 0$) in `tests/test_backward_causality.py` across Mamba-2 SSD, Option C GDN-2 (`gdn_use_rope_phase=True, gdn_use_trapezoidal=True`), MLA (`use_mla=True`), Engram (`use_engram=True` with non-zero `w_v.weight` and `conv.bias`), and MoE (interleaved and `block_mode="paired"`), each with both `grad_checkpoint=False` and `grad_checkpoint=True` (fixing any backend leak if uncovered); verify with `.venv/bin/python -m pytest tests/test_backward_causality.py -k causality`.
- [x] 2.2 Add packed-`seg_ids` cross-document backward isolation tests ($\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\|_\infty = 0$ and $\|\partial L_{\text{doc } A} / \partial X_{\text{doc } A}\|_\infty > 0$) in `tests/test_backward_causality.py` across all 5 architectures (Mamba-2 SSD, Option C GDN-2, MLA, Engram, and MoE/paired) with both `grad_checkpoint=False` and `grad_checkpoint=True` on CUDA (CPU torch) and MLX (fixing any backend `seg_ids` backward leak if uncovered); verify with `.venv/bin/python -m pytest tests/test_backward_causality.py -k cross_doc`.

## 3. Per-Parameter `grad_checkpoint` Exactness

- [x] 3.1 Add per-parameter `p.grad` exactness tests in `tests/test_backward_causality.py` comparing `grad_checkpoint=True` vs. `grad_checkpoint=False` across every trainable parameter (not just scalar loss) via `compare_param_grads` in fp32 (`rtol=1e-4, atol=1e-5`) for Mamba-2 SSD, Option C GDN-2, MLA, Engram, and MoE/paired (including packed `seg_ids`) on both CUDA (CPU torch) and MLX; verify with `.venv/bin/python -m pytest tests/test_backward_causality.py -k grad_checkpoint`.

## 4. CUDA↔MLX Backward `p.grad` Parity & Apple Silicon Metal Guard

- [x] 4.1 Extend `tests/test_backend_parity.py` with fp32 CUDA↔MLX per-parameter `p.grad` parity tests (`rtol=1e-4, atol=1e-5`, aligning `*.conv.weight` via `.transpose(1, 2)`) for Mamba-2 SSD, Hybrid+MLA, MoE, Engram, Paired GDN-2 + Gated GQA + MoE, and packed `seg_ids` with `grad_checkpoint=True`, register all new cross-backend tests in `CROSS_BACKEND_TESTS`, and add a torch-self backward parity check for Linux `cuda-cpu`; verify with `MONICA_REQUIRE_BOTH_BACKENDS=1 .venv/bin/python -m pytest tests/test_backend_parity.py`.
- [x] 4.2 Extend `tests/test_metal_kernels.py` (Apple Silicon) to verify that toggling `MONICA_DISABLE_METAL_FAST` preserves MLX training backward `p.grad` within fp32 tolerance and that `SelectiveSSM.parallel` backward `p.grad` matches CUDA/torch when torch is installed; verify with `.venv/bin/python -m pytest tests/test_metal_kernels.py`.

## 5. Living Docs & Final Verification Gate

- [x] 5.1 Update `docs/feature-matrix.md` (add `CONF-6` for backward Jacobian causality, cross-doc backward isolation, `grad_checkpoint` `p.grad` exactness, and CUDA↔MLX backward parity referencing `#481` and `design/23`) and `docs/test-plan.md` (add `CONF-6` row and update `CONF-2` with backward parity coverage); verify docs stay consistent with test filenames and `CROSS_BACKEND_TESTS`.
- [x] 5.2 Run the full changed-scope verification suite: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_backward_causality.py tests/test_metal_kernels.py tests/test_ci_backend_matrix.py` and `MONICA_REQUIRE_BOTH_BACKENDS=1 .venv/bin/python -m pytest tests/test_backend_parity.py`, confirming all tests pass with zero regressions.
