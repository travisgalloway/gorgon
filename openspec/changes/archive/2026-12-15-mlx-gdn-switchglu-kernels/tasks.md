# Tasks

## 1. Fused GDN-2 Metal Decode Kernel & Unified Fast-Kernel Toggle

- [x] 1.1 Add dynamic `GORGON_DISABLE_METAL_FAST` / `GORGON_DISABLE_MLX_FAST_KERNELS` kill-switch support, `is_switch_glu_available()`, and the fused fp32 `fused_gdn2_recurrence` Metal kernel (`_SRC_GDN2_REC`, `get_gdn2_recurrence_kernel`) in `src/model/metal_kernels.py` (guarding `D <= 256` and preserving `_METAL_FAST_DISABLED` compatibility); verify with `.venv/bin/python -m pytest tests/test_metal_kernels.py -k "availability or gdn2"`.
- [x] 1.2 Wire `fused_conv_step` and `fused_gdn2_recurrence` into `GDN2Block.step()` in `src/model/mlx_backend.py` (with `fused: bool | None = None` override, pure-MLX fallback for CPU / `D > 256` / disabled toggle, and unchanged differentiable `forward_seq` / `forward_prefill`); extend `tests/test_metal_kernels.py` and `tests/test_gdn2.py` to test fused-vs-generic parity across RoPE/trapezoidal/`conv_width=1`/`reset_mask` and toggle backward-grad invariance, and verify with `.venv/bin/python -m pytest tests/test_metal_kernels.py tests/test_gdn2.py`.

## 2. Zero-Host-Sync SwitchGLU (`mx.gather_mm`) MoE Inference Path

- [x] 2.1 Implement `MoEBlock._moe_switch_glu()` in `src/model/mlx_backend.py` using `mx.gather_mm` (sorted path for `N * k >= 64`, direct unsorted path for small decode batches `N * k < 64`), caching stacked transposed expert weights under leading-underscore attributes (`_switch_gate_w`, `_switch_up_w`, `_switch_down_w`, `_switch_weight_refs`, `_switch_cache_dtype`) with automatic object-identity invalidation on `load()`/`update()`, and route `MoEBlock.step()` and `MoEBlock.forward_prefill()` through it when `is_switch_glu_available()` and `self._use_gather` are True while keeping `forward_seq()` / `forward_with_aux()` on differentiable `_moe_gather` / `_moe_dense`; verify portable key/param-count preservation and inference parity with `.venv/bin/python -m pytest tests/test_metal_kernels.py tests/test_moe_balance_mlx.py tests/test_paired_v2_backbone.py`.
- [x] 2.2 Add targeted tests in `tests/test_metal_kernels.py` covering `SwitchGLU` vs. unfused gather/dense fp32 parity (interleaved MoE and paired MoE, with shared experts and active route bias), weight-reload cache invalidation (`load()` / `update()`), exclusion of `_switch_*` attributes from `parameters()` and `_portable_state_dict()`, and `GORGON_DISABLE_MLX_FAST_KERNELS=1` toggle invariance on `mx.value_and_grad`; verify with `.venv/bin/python -m pytest tests/test_metal_kernels.py`.

## 3. `mlx-lm` Cache Snapshot Audit for `src/serve/rewind.py`

- [x] 3.1 Audit `mlx-lm`'s `MambaCache`/`ArraysCache` snapshot/deep-copy semantics against `src/serve/rewind.py` and `src/model/mlx_lm_adapter.py`, confirming `src/serve/rewind.py` remains strictly portable above `src/model/interface.py` while `MLXMambaModel.clone_state()` (immutable array structural clone) and `MLXLMAdapter.checkpoint()`/`restore()` handle backend state snapshots; record the audit decision in `docs/design/25-training-and-serving-frameworks-audit.md` §3 and verify seam isolation with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_serve.py`.

## 4. Developer Apple Silicon Decode Benchmarks & Living Docs

- [x] 4.1 Run real Apple Silicon decode benchmarks comparing `GORGON_DISABLE_MLX_FAST_KERNELS=1` (baseline OFF) vs. `0` (fast kernels ON) for `config/code-small-moe.yaml`, `config/ablation-v2-paired-gdn2.yaml`, and `config/ablation-v2-paired-mamba2.yaml` (using warmup + measured batch-1 decode steps) and record measured tok/s, speedup ratios, peak memory, and hardware/MLX provenance in `docs/benchmarks.md`.
- [x] 4.2 Update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect the fused MLX GDN-2 Metal decode kernel and `SwitchGLU` (`mx.gather_mm`) capability (`#535`) and its test coverage; verify both docs stay aligned row-for-row.

## 5. Cross-Backend & Full Parity Verification

- [x] 5.1 Run cross-backend fp32 forward/step/backward parity and seam guards with `GORGON_REQUIRE_BOTH_BACKENDS=1 .venv/bin/python -m pytest tests/test_backend_parity.py tests/test_metal_kernels.py tests/test_gdn2.py tests/test_import_guard.py` and confirm all tests pass with zero skips on the cross-backend suite.
