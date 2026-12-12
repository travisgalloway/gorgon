# Design

## Context

See `proposal.md` for motivation and GitHub issue `#482` scope (`docs/design/23-model-verification-strategy.md`, Section 2B & Section 4 Priority 1).

Four architectural constraints govern this design:
1. **Single hardware seam (`src/model/interface.py`):** Portable modules above the seam (`tests/test_import_guard.py::PORTABLE_MODULES`) MUST NEVER import `mlx`, `torch`, or `bitsandbytes`.
2. **Existing `MambaConfig` construction idiom:** `load_config()` (`src/model/blocks.py:913`), `CUDAMambaModel.__init__` (`src/model/cuda_backend.py:2443`), and `MLXMambaModel.__init__` (`src/model/mlx_backend.py:2003`) all call `config.validate()`, while unit tests commonly construct `MambaConfig(...)`, mutate fields, or wrap `cfg.validate()` inside `pytest.raises(ValueError)`.
3. **CI environment split (`.github/workflows/ci.yml`):** `portable` runs `pytest` on `ubuntu-latest` with `.[dev,data]` (no `torch`, no `mlx`, no Swift); `smoke-linux` installs bare `pip install -e .` + CPU `torch`; `cuda-cpu` runs `tests/test_cuda_*.py` + `tests/test_backend_parity.py` + `tests/test_backward_causality.py` with CPU `torch`; macOS/Swift jobs live in `.github/workflows/scheduled-parity.yml` (`tests/test_workflow_triggers.py` enforces this split).
4. **Zero-extra-dependency Swift parity runner:** `swift/engine/Package.swift` depends only on `mlx-swift` and the local `swift/` tokenizer package. `swift/engine/Sources/monica-parity/main.swift` already uses `Foundation.JSONDecoder` and `#filePath` resolution (`resolveFixturesDir()`).

```mermaid
flowchart LR
    subgraph Contracts["Portable Contracts (Above Seam)"]
        CFG["src/model/blocks.py<br/>MambaConfig.validate()"]
        JXC["src/model/contracts.py<br/>jaxtyping + beartype<br/>ModelInterface boundary"]
        TOLJSON["config/parity_tolerances.json<br/>Single Source of Truth"]
        TOLPY["src/conformance/tolerances.py<br/>& quant_parity.py"]
        DOC["src/conformance/doc_boundary_parity.py<br/>chunk-aligned & unaligned"]
        ENG["src/model/engram.py<br/>uint64 reference"]
    end

    subgraph Backends["Hardware Backends & Swift"]
        CUDA["src/model/cuda_backend.py<br/>SelectiveSSM + GDN2 + Engram"]
        MLX["src/model/mlx_backend.py<br/>SelectiveSSM + GDN2 + Engram"]
        SWIFT["swift/engine/Sources/monica-parity/main.swift<br/>JSONDecoder contract loader"]
    end

    TOLJSON --> TOLPY
    TOLJSON --> SWIFT
    JXC --> CUDA
    JXC --> MLX
    DOC --> CUDA
    DOC --> MLX
    ENG --> CUDA
    ENG --> MLX
```

## Goals / Non-Goals

**Goals:**
- Close every missing bound check in `MambaConfig.validate()` and cover both valid and invalid config spaces via Hypothesis property-based tests (closing `MODEL-1` in `docs/test-plan.md`).
- Make `SelectiveSSM.parallel` (CUDA + MLX) exact under arbitrary unaligned `seg_ids` and `L % chunk_size != 0` so Mamba-2 and GDN-2 share the same per-token document-isolation contract, backed by Hypothesis PBT.
- Prove bit-exact Engram `uint64` prime-hashing wraparound parity across NumPy, PyTorch (`int64` split-word modulo), and MLX (`uint64`) via Hypothesis PBT.
- Enforce lightweight `jaxtyping` + `beartype` shape/dtype contracts at the `ModelInterface` boundary across NumPy, PyTorch, and MLX arrays with zero `PORTABLE_MODULES` violations and zero `torch.compile` graph breaks.
- Eliminate hand-mirrored tolerance constants between Python and Swift via `config/parity_tolerances.json` with anti-BLIND runtime loading and portable Linux CI verification.

**Non-Goals:**
- Changing numerical tolerance values or recalibrating low-precision bands (`PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, `QUANT_THRESHOLDS` remain numerically identical).
- Decorating internal `nn.Module` inner blocks (only the `ModelInterface` seam boundary is wrapped, keeping `torch.compile` and inner hot loops untouched).
- Adding SwiftPM dependencies or altering `.github/workflows/ci.yml` trigger rules.

## Decisions

### 1. Keep `MambaConfig.validate()` explicit while closing all missing bounds
- **Choice:** Add the missing checks (`vocab_size > 0`, `seq_len > 0`, `expand > 0`, integer bool-rejection on core dimension fields, `dt_rank == "auto"` or positive int, finite `0 < dt_init_floor <= dt_min <= dt_max`, finite `long_ctx_factor`) to `MambaConfig.validate()` in `src/model/blocks.py` rather than calling `self.validate()` unconditionally inside `__post_init__`.
- **Rationale:** All production entry points (`load_config()`, `CUDAMambaModel.__init__`, `MLXMambaModel.__init__`) already call `config.validate()`. Calling `validate()` inside `__post_init__` would break existing test patterns that construct a baseline `MambaConfig`, mutate attributes (e.g., setting `moe_every` before `n_experts`), or instantiate an invalid config outside `with pytest.raises(ValueError): cfg.validate()`.
- **Alternatives considered:** Invoking `self.validate()` in `__post_init__` — rejected because it breaks mutating config builders and negative tests that assert on `.validate()`.

### 2. Support arbitrary unaligned `seg_ids` and `L % chunk_size != 0` in `SelectiveSSM.parallel`
- **Choice:** Upgrade `SelectiveSSM.parallel` (in both `src/model/cuda_backend.py` and `src/model/mlx_backend.py`) so `seg_ids` isolation is exact even when document boundaries fall mid-chunk or `L % chunk_size != 0`:
  1. Pad `seg_ids` to `Lp = L + pad` using the trailing document id `seg[:, -1:]` and reshape to `seg_c: (B, nc, Q)`.
  2. **Intra-chunk mask:** Mask `CB` with `(seg_c[:, :, :, None] == seg_c[:, :, None, :])` so positions in different documents inside the same chunk never interact.
  3. **Chunk final-state mask:** Mask `decay_end` with `(seg_c == seg_c[:, :, -1:])` so each chunk's carry-out state accumulates only tokens from that chunk's ending document.
  4. **Inter-chunk carry mask (`_chunk_seg_mask`):** Carry state from chunk `m` (`seg_last[:, m]`) into chunk `i` (`seg_first[:, i]`, `i > m`) iff `seg_last[:, m] == seg_first[:, i]` AND every strictly intermediate chunk `k` (`m < k < i`) is single-document (`(seg_c[:, k, :] == seg_c[:, k, :1]).all()` and equals `seg_first[:, i]`). When boundaries are chunk-aligned, this reduces identically to the existing mask.
  5. **Off-diagonal entering-state mask:** Mask `out_decay` with `(seg_c == seg_c[:, :, :1])` so `S_enter` applies only to tokens in each chunk's initial document.
- **Rationale:** Matches `GDN2Block`, `AttentionBlock`, `EngramBlock`, and fused `mamba_chunk_scan_combined(seq_idx=...)` without silently leaking state on mid-chunk boundaries. Update `src/conformance/doc_boundary_parity.py` with `pad_last: bool = True` and `chunk_align: bool = True` options on `check_doc_boundary_parity` (defaulting to `True` for backward compatibility) so Hypothesis tests can exercise both unpadded tails (`L % chunk_size != 0`) and mid-chunk unaligned boundaries.
- **Alternatives considered:** Raising `ValueError` on mid-chunk `seg_ids` in Mamba-2 — rejected because the 4-mask extension is ~15 lines, exact, zero-overhead when `seg_ids is None`, and aligns Mamba-2 with GDN-2 and `mamba_chunk_scan_combined`.

### 3. Portable `jaxtyping` + `beartype` seam contracts in `src/model/contracts.py`
- **Choice:** Add `jaxtyping>=0.2.30` and `beartype>=0.18` to `[project].dependencies` in `pyproject.toml` (both are pure Python with zero `torch`/`mlx` imports) and `hypothesis>=6.100` to `[project.optional-dependencies].dev`. Create `src/model/contracts.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining:
  - `jaxtyping` annotations (`TokenBatch = Int[Any, "batch seq"]`, `SegIds = Optional[Int[Any, "batch seq"]]`, `TokenStep = Int[Any, "batch"]`, `Logits3D = Float[Any, "batch seq vocab"]`, `Logits2D = Float[Any, "batch vocab"]`, `HiddenStates = Float[Any, "batch seq d_model"]`).
  - A `beartype`-backed `ModelInterface.__init_subclass__` wrapper (or explicit seam decorator applied to concrete `ModelInterface` subclasses) that validates `forward`, `step`, `prefill`, and `forward_hidden` inputs and outputs across `np.ndarray`, `torch.Tensor`, and `mx.array`.
  - **MLX compatibility adapter:** Because `jaxtyping` inspects array class/dtype strings and `mlx.core.array` is not always in `jaxtyping`'s built-in array registry across versions, `src/model/contracts.py` provides a lightweight array-protocol validator (checking `.shape` and `str(x.dtype)` integer/floating categories + `jaxtyping`/`beartype` enforcement, with a thin compatibility shim so `mx.array` passes `Int`/`Float` checks cleanly without importing `mlx`).
  - **`torch.compile` safety:** Wrapping happens on `ModelInterface` outer methods (`CUDAMambaModel.forward`, etc.), outside the compiled inner module, avoiding inductor graph breaks.
- **Alternatives considered:** Placing `jaxtyping`+`beartype` only in `[dev]` with silent no-op fallback — rejected because `smoke-linux` runs `pip install -e .` without `[dev]`, and contracts should be active wherever `ModelInterface` runs.

### 4. Shared JSON tolerance contract `config/parity_tolerances.json`
- **Choice:** Store `PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, and `QUANT_THRESHOLDS` in `config/parity_tolerances.json` (schema version `1`).
  - `src/conformance/tolerances.py` loads `config/parity_tolerances.json` via stdlib `json` and exposes the exact same module-level constants (`PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, `band_for`, `greedy_margin_floor`, `route_margin_min`) plus `PARITY_TOLERANCES_PATH` and `load_tolerance_contract()`.
  - `src/conformance/quant_parity.py` loads `QUANT_THRESHOLDS` from the same contract helper.
  - `swift/engine/Sources/monica-parity/main.swift` resolves `config/parity_tolerances.json` via `$MONICA_PARITY_TOLERANCES` or `#filePath` (4 `deletingLastPathComponent()` hops to repo root -> `config/parity_tolerances.json`), decodes it with `Foundation.JSONDecoder`, and exits non-zero if missing or malformed (anti-BLIND).
  - `tests/test_lowp_parity_band.py` (portable CI job) verifies: (a) Python constants equal `config/parity_tolerances.json` bit-for-bit, (b) missing/malformed contract raises an error, and (c) `swift/engine/Sources/monica-parity/main.swift` loads `parity_tolerances.json` via `JSONDecoder` and contains no hardcoded `precisionBands` / `lowpKLMax` / `quantThresholds` dictionary literals.
- **Alternatives considered:** YAML (`config/parity_tolerances.yaml`) — rejected because Swift's stdlib `Foundation` has native `JSONDecoder` with zero dependencies, whereas YAML would require adding `Yams` to `swift/engine/Package.swift`.

## Risks / Trade-offs

- **`jaxtyping` + `mx.array` dtype recognition** → `jaxtyping` may reject `mlx.core.array` if its dtype string format (`mlx.core.int32` / `mlx.core.float32`) is not matched by `jaxtyping`'s default regex. Mitigation: Test explicitly on MLX arrays and include a tiny portable adapter/check in `src/model/contracts.py` that normalizes shape/dtype validation across `np.ndarray`, `torch.Tensor`, and `mx.array` while still using `jaxtyping` + `beartype`.
- **Hypothesis CI runtime budget** → Unbounded Hypothesis strategies on neural forward passes can slow down `cuda-cpu` / `full-macos`. Mitigation: Bound `@settings(max_examples=25, deadline=None)` on neural forward PBT tests (tiny toy dimensions `d_model=16..32, n_layers=1..2, chunk_size=4..8`) and `@settings(max_examples=100, deadline=None)` on pure-Python/NumPy config & `uint64` hashing tests, keeping total added runtime under ~15 seconds.
- **Unaligned `seg_ids` in `SelectiveSSM.parallel` backward pass** → Extra boolean masks in `SelectiveSSM.parallel` must remain differentiable with exact zero cross-doc gradient leakage. Mitigation: Multiply masks as float tensors (`mask.to(dtype)`) rather than in-place mutations, and verify with `check_doc_boundary_parity` + existing `tests/test_backward_causality.py`.
- **`cuda-cpu` CI test selection** → `.github/workflows/ci.yml` `cuda-cpu` runs `pytest -q -rs tests/test_cuda_*.py tests/test_backend_parity.py tests/test_backward_causality.py`. Mitigation: Place CUDA-specific PBT tests in `tests/test_cuda_doc_boundary_parity.py` and `tests/test_cuda_contracts.py` (matching `tests/test_cuda_*.py`), while portable config/Engram/tolerance tests live in `tests/test_config_contracts.py` and `tests/test_lowp_parity_band.py` (picked up by `portable` CI job).
