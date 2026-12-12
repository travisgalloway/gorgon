# Tasks

## 1. Dependencies & Package Metadata

- [x] 1.1 Add `jaxtyping>=0.2.30` and `beartype>=0.18` to `[project].dependencies` and `hypothesis>=6.100` to `[project.optional-dependencies].dev` in `pyproject.toml`, install into `.venv`, and verify `.venv/bin/python -c "import jaxtyping, beartype, hypothesis"` succeeds and `.venv/bin/python -m pytest tests/test_import_guard.py` passes with zero backend leaks.

## 2. Config Bounds Hardening & Hypothesis PBT (`MODEL-1`)

- [x] 2.1 Add missing bounds and type checks to `MambaConfig.validate()` in `src/model/blocks.py` (`vocab_size > 0`, `seq_len > 0`, `expand > 0`, bool-rejecting integer checks on core dimensions, `dt_rank == "auto"` or positive int, finite `0 < dt_init_floor <= dt_min <= dt_max`, finite `long_ctx_factor`), and verify every checked-in `config/*.yaml` loads cleanly via `.venv/bin/python -m pytest tests/test_dt_bias.py tests/test_paired_v2_backbone.py`.
- [x] 2.2 Create `tests/test_config_contracts.py` with Hypothesis property-based tests generating valid and invalid `MambaConfig` combinations (covering Mamba-2, GDN-2, hybrid attention, MLA, GQA, MoE, Engram, MTP, and all new bounds) plus a test validating every `config/*.yaml`, and verify `.venv/bin/python -m pytest tests/test_config_contracts.py` passes.
- [x] 2.3 Update `MODEL-1` in `docs/test-plan.md` to record `test_config_contracts.py` and clear the `MambaConfig.validate()` negative-test gap, and verify `docs/test-plan.md` stays row-aligned with `docs/feature-matrix.md`.

## 3. Unaligned `seg_ids`, `L % chunk_size != 0` & Engram `uint64` Wraparound PBT

- [x] 3.1 Upgrade `SelectiveSSM.parallel` and `_chunk_seg_mask` in both `src/model/cuda_backend.py` and `src/model/mlx_backend.py` to mask intra-chunk `CB`, chunk final-state `decay_end`, inter-chunk monolithic carry, and entering-state `out_decay` for arbitrary unaligned `seg_ids` and `L % chunk_size != 0`, and extend `src/conformance/doc_boundary_parity.py::check_doc_boundary_parity` with `pad_last: bool = True` and `chunk_align: bool = True` options; verify `.venv/bin/python -m pytest tests/test_doc_boundary_parity.py tests/test_cuda_doc_boundary_parity.py tests/test_backward_causality.py` passes.
- [x] 3.2 Add Hypothesis property-based tests for unaligned `seg_ids` and `L % chunk_size != 0` across both Mamba-2 and GDN-2 to `tests/test_doc_boundary_parity.py` (MLX) and `tests/test_cuda_doc_boundary_parity.py` (CUDA/CPU torch), and verify `.venv/bin/python -m pytest tests/test_doc_boundary_parity.py tests/test_cuda_doc_boundary_parity.py` passes.
- [x] 3.3 Add Hypothesis property-based tests for Engram `uint64` prime hashing wraparound near $2^{63}-1$, $2^{63}$, and $2^{64}-1$ (covering `uint64_mod_via_int64_np`, `_uint64_mod_i64`, and end-to-end `_engram_indices_seq` / `_engram_indices_step` parity across NumPy, PyTorch, and MLX) in `tests/test_config_contracts.py` (portable NumPy half) and `tests/test_cuda_contracts.py` / `tests/test_engram.py` (PyTorch + MLX halves), and verify `.venv/bin/python -m pytest tests/test_config_contracts.py tests/test_cuda_contracts.py tests/test_engram.py` passes.

## 4. Portable `jaxtyping` + `beartype` Seam Contracts on `ModelInterface`

- [x] 4.1 Create portable `src/model/contracts.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining `jaxtyping` shape/dtype aliases and `beartype`-backed runtime boundary enforcement compatible with `np.ndarray`, `torch.Tensor`, and `mx.array`, and wire it into `src/model/interface.py` (`ModelInterface.__init_subclass__` wrapping `forward`, `step`, `prefill`, `forward_hidden` outside compiled inner modules); verify `.venv/bin/python -m pytest tests/test_import_guard.py` passes with zero `mlx`/`torch` leaks.
- [x] 4.2 Add contract unit tests in `tests/test_config_contracts.py` (portable dummy `ModelInterface` subclass + NumPy/MLX acceptance and bad rank/dtype/shape rejection) and `tests/test_cuda_contracts.py` (CUDA `CUDAMambaModel` including `torch_compile=True` compatibility and bad-input rejection), and verify `.venv/bin/python -m pytest tests/test_config_contracts.py tests/test_cuda_contracts.py tests/test_cuda_compile.py` passes.

## 5. Single Shared Python ↔ Swift Parity Tolerance Contract

- [x] 5.1 Create `config/parity_tolerances.json` (schema v1) containing `PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, and `QUANT_THRESHOLDS`, update `src/conformance/tolerances.py` and `src/conformance/quant_parity.py` to load from it via stdlib `json` (failing loudly if missing/malformed), and verify `.venv/bin/python -m pytest tests/test_lowp_parity_band.py tests/test_quant_parity.py tests/test_import_guard.py` passes.
- [x] 5.2 Update `swift/engine/Sources/monica-parity/main.swift` to resolve and decode `config/parity_tolerances.json` via `Foundation.JSONDecoder` (`$MONICA_PARITY_TOLERANCES` or `#filePath`, exiting non-zero if missing/malformed) and remove the hand-mirrored `precisionBands`, `lowpKLMax`, `lowpTop1Min`, and `quantThresholds` literals; verify Swift syntax/build with `cd swift/engine && swift build --product monica-parity` if toolchain is available.
- [x] 5.3 Extend `tests/test_lowp_parity_band.py` with portable CI contract tests asserting bit-exact equality between `config/parity_tolerances.json`, Python `tolerances.py`/`quant_parity.py`, missing-contract loud failure, and a static guard confirming `swift/engine/Sources/monica-parity/main.swift` decodes `parity_tolerances.json` without hardcoded duplicate tolerance tables; verify `.venv/bin/python -m pytest tests/test_lowp_parity_band.py` passes.

## 6. Cross-Backend Integration & Living Documentation

- [x] 6.1 Update `docs/feature-matrix.md` and `docs/test-plan.md` (`CONF-3`, `ENGINE-4`, `MODEL-1`, `MODEL-16`) to reflect the hardened contracts, Hypothesis PBT coverage, and shared tolerance schema, and verify `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_config_contracts.py tests/test_cuda_contracts.py tests/test_doc_boundary_parity.py tests/test_cuda_doc_boundary_parity.py tests/test_lowp_parity_band.py tests/test_backend_parity.py tests/test_workflow_triggers.py` passes.
