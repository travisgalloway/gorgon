# Tasks

## 1. Optional `cuda-fla` Extra & Seam Guard Hardening

- [x] 1.1 Add optional `cuda-fla = ["torch>=2.0", "flash-linear-attention>=0.2"]` extra in `pyproject.toml` (documenting lazy runtime auto-detection and fallback) and verify TOML parses cleanly via `.venv/bin/python -c "import tomllib, pathlib; d = tomllib.loads(pathlib.Path('pyproject.toml').read_text()); assert 'cuda-fla' in d['project']['optional-dependencies']"`
- [x] 1.2 Add `"fla"` and `"triton"` to `FORBIDDEN_ROOTS` in `tests/test_import_guard.py` and verify the seam guard passes via `.venv/bin/python -m pytest tests/test_import_guard.py`

## 2. Lazy FLA Runtime Probes, Kill-Switch & Status Reporting

- [x] 2.1 Replace the eager top-level `_FLA_GDN` import in `src/model/cuda_backend.py` with lazy sentinel-cached probes (`_fla_chunk_gdn()`, `_fla_recurrent_gdn()`, `_fla_mamba2_scan()`), cached signature inspection, `GORGON_DISABLE_FLA=1` kill-switch support, `fla_status() -> dict[str, bool]`, and one-time CUDA startup logging (preserving `fast_path_status()`'s 2-tuple return contract); add hermetic CPU unit tests in `tests/test_cuda_fla.py` verifying lazy probing, `fla_status()`, `fast_path_status()` 2-tuple compatibility, and `GORGON_DISABLE_FLA=1`, and verify via `.venv/bin/python -m pytest tests/test_cuda_fla.py -k "status or probe or disable"`

## 3. Varlen `cu_seqlens` Packing & GDN-2 FLA Dispatch (`chunk_gated_delta_rule` + `fused_recurrent_gated_delta_rule`)

- [x] 3.1 Implement `_seg_ids_to_cu_seqlens(seg_ids)` in `src/model/cuda_backend.py` supporting multi-batch (`B >= 1`), chunk-aligned, mid-chunk unaligned, and single-token document segments; add CPU unit tests in `tests/test_cuda_fla.py` covering all boundary patterns and verify via `.venv/bin/python -m pytest tests/test_cuda_fla.py -k "cu_seqlens"`
- [x] 3.2 Wire `chunk_gated_delta_rule` (with `cu_seqlens` flattening/unflattening when `seg is not None`, auto-enabled on CUDA unless `GORGON_DISABLE_FLA=1`, and guarded by `b >= 1e-2`) into `GDN2Block._chunkwise_scan` and `fused_recurrent_gated_delta_rule` (preserving `reset_mask` and `initial_state=S_state`) into `GDN2Block.step`; add hermetic fake-FLA CPU tests in `tests/test_cuda_fla.py` verifying dispatch, `cu_seqlens` varlen `doc_boundary` isolation, `forward == step`, `prefill == decode`, `reset_mask`, RoPE + trapezoidal Option C factoring, and `b < 1e-2` fallback in fp32 (`rtol=1e-4, atol=1e-5`), plus CUDA-gated real-FLA conformance tests, and verify via `.venv/bin/python -m pytest tests/test_cuda_fla.py tests/test_gdn2.py`

## 4. Optional FLA Mamba-2 Dispatch & Fallback Preservation

- [x] 4.1 Wire optional `_fla_mamba2_scan()` dispatch (with `cu_seqlens` support for `seg_ids` when available) ahead of `mamba_chunk_scan_combined` -> pure-PyTorch in `SelectiveSSM.parallel` in `src/model/cuda_backend.py`; add hermetic fallback & dispatch tests in `tests/test_cuda_fla.py` verifying `SelectiveSSM.parallel` preserves `mamba-ssm` and pure-PyTorch parity when FLA Mamba-2 is absent or disabled, and verify via `.venv/bin/python -m pytest tests/test_cuda_fla.py tests/test_cuda_parity.py tests/test_cuda_doc_boundary_parity.py`

## 5. Option C Phase-Rotation Spike Docs, CUDA Benchmark Ledger & Living Docs

- [x] 5.1 Document the Option C Phase-Rotated GDN-2 factoring conclusion (pre-scan RoPE + trapezoidal + `(w/b)` rescaling around FLA's real-valued GDN kernels, no custom Triton kernel fork needed) in `docs/design/25-training-and-serving-frameworks-audit.md` and `docs/design/22-gdn2-phase-hybrid.md`, and verify both files contain the documented conclusion and link cleanly
- [x] 5.2 Add a reproducible CUDA FLA vs. `mamba-ssm` vs. pure-PyTorch throughput and memory comparison section (with explicit hardware provenance) in `docs/benchmarks.md`, and update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect `#531` FLA Triton kernel status and `tests/test_cuda_fla.py` coverage

## 6. End-to-End Integration Verification

- [x] 6.1 Run the combined seam-guard, FLA, GDN-2, CUDA parity, and cross-backend parity suites via `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_cuda_fla.py tests/test_gdn2.py tests/test_cuda_parity.py tests/test_cuda_doc_boundary_parity.py tests/test_backend_parity.py -rs` and confirm all applicable tests pass with zero seam regressions
