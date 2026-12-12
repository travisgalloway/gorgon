# Proposal

## Why

Gorgon's Stage 1 verification ladder (`docs/design/23-model-verification-strategy.md`, Priority 1, GitHub issue `#482`) has four remaining contract gaps that can silently hide bugs before the 50B–70B pretraining freeze: `MambaConfig.validate()` omits basic positivity and `dt_*` ordering bounds and has no negative/fuzz test coverage (open `MODEL-1` gap in `docs/test-plan.md`); `seg_ids` conformance never exercises `L % chunk_size != 0` or mid-chunk unaligned document boundaries on Mamba-2/GDN-2; Engram's `uint64` prime hashing has no property-based wraparound verification near $2^{64} - 1$ across NumPy, PyTorch (`int64` split-word modulo), and MLX (`uint64`); `ModelInterface` has no runtime shape/dtype contract enforcement at the portable seam; and `PARITY_TOLERANCES` / `LOWP_MEAN_KL_MAX` / `QUANT_THRESHOLDS` are duplicated by hand between Python (`src/conformance/tolerances.py`) and Swift (`swift/engine/Sources/monica-parity/main.swift`).

## What Changes

**Affected GitHub issue:** `#482` (also closes the `MODEL-1` validation test gap in `docs/test-plan.md`).

- **Config bounds hardening & Hypothesis PBT (`src/model/blocks.py`):** Add missing positivity, integer-type (bool-rejecting), finiteness, and ordering checks to `MambaConfig.validate()` (`vocab_size > 0`, `seq_len > 0`, `expand > 0`, `dt_rank == "auto"` or positive int, `0 < dt_init_floor <= dt_min <= dt_max`, finite `long_ctx_factor`) while keeping `validate()` explicit so existing test idioms (`cfg = MambaConfig(...); cfg.validate()`) remain intact; add Hypothesis property-based tests generating valid and invalid `MambaConfig` combinations and validating every checked-in `config/*.yaml`.
- **Unaligned `seg_ids` & `L % chunk_size != 0` isolation + Engram `uint64` wraparound PBT:**
  - Extend `SelectiveSSM.parallel` (both `src/model/cuda_backend.py` and `src/model/mlx_backend.py`) so packed `seg_ids` isolation holds exactly for both `L % chunk_size != 0` and mid-chunk unaligned document boundaries (matching `GDN2Block`, `AttentionBlock`, `EngramBlock`, and `mamba_chunk_scan_combined`), and extend `src/conformance/doc_boundary_parity.py` with unaligned/unpadded-tail packing helpers.
  - Add Hypothesis property-based tests exercising unaligned `seg_ids` and `L % chunk_size != 0` on both Mamba-2 and GDN-2 across CUDA and MLX, plus Engram `uint64` prime hashing wraparound near $2^{63}-1$, $2^{63}$, and $2^{64}-1$ across NumPy, PyTorch, and MLX.
- **Portable `jaxtyping` + `beartype` contracts at `ModelInterface`:** Add lightweight, backend-agnostic shape and dtype contracts (`src/model/contracts.py` + `src/model/interface.py`) using `jaxtyping` and `beartype` that validate inputs and outputs uniformly across NumPy, PyTorch, and MLX arrays at the `ModelInterface` boundary (`forward`, `step`, `prefill`, `forward_hidden`) without importing `torch` or `mlx` above the seam (`tests/test_import_guard.py::PORTABLE_MODULES`).
- **Single-source Python ↔ Swift tolerance contract (`config/parity_tolerances.json`):** Extract `PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, and `QUANT_THRESHOLDS` into `config/parity_tolerances.json`, loaded directly by Python (`src/conformance/tolerances.py`, `src/conformance/quant_parity.py`) and Swift (`swift/engine/Sources/monica-parity/main.swift`), with a portable CI contract test verifying both consumers against the shared schema.

### Non-Goals

- No changes to model math, weights, checkpoint formats, or existing fp32/fp16/bf16 numerical tolerance values (every constant in `config/parity_tolerances.json` is value-identical to the current calibrated values).
- No Stage 2/3 scaling or synthetic benchmarks (`#483`, `#484`) and no Quint/Kani specs (`#485`).
- No new SwiftPM external dependencies (`swift/engine/Package.swift` stays on Foundation `JSONDecoder`).
- No changes to `.github/workflows/ci.yml` / `scheduled-parity.yml` trigger matrices (`tests/test_workflow_triggers.py`).

## Capabilities

### New Capabilities
- `architecture/verification-contracts`: Runtime config validation bounds, property-based verification for `MambaConfig`, unaligned `seg_ids` / `L % chunk_size != 0` document isolation, and Engram `uint64` wraparound hashing parity, portable `jaxtyping` + `beartype` shape/dtype seam contracts at `ModelInterface`, and a shared Python↔Swift parity tolerance JSON contract.

### Modified Capabilities
<!-- No existing capability requirements are altered; portable-seam-hygiene invariants are preserved and extended by registering new portable modules. -->

## Impact

- **Dependencies (`pyproject.toml`):** Adds lightweight pure-Python `jaxtyping>=0.2.30` and `beartype>=0.18` to `[project].dependencies` (zero backend imports, portable on Linux/macOS/Windows) and `hypothesis>=6.100` to `[project.optional-dependencies].dev`.
- **Portable Python modules:** `src/model/blocks.py`, `src/model/interface.py`, new `src/model/contracts.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`), `src/conformance/doc_boundary_parity.py`, `src/conformance/tolerances.py`, `src/conformance/quant_parity.py`.
- **Backends:** `src/model/cuda_backend.py`, `src/model/mlx_backend.py` (intra-chunk + inter-chunk unaligned `seg_ids` masking in `SelectiveSSM.parallel`, and `ModelInterface` boundary contract compatibility).
- **Shared contract & Swift:** New `config/parity_tolerances.json`; `swift/engine/Sources/monica-parity/main.swift` updated to decode it via `Foundation.JSONDecoder` with anti-BLIND hard failure if missing or malformed.
- **Tests & Docs:** New/extended tests (`tests/test_config_contracts.py`, `tests/test_engram.py`, `tests/test_doc_boundary_parity.py`, `tests/test_cuda_doc_boundary_parity.py`, `tests/test_lowp_parity_band.py`, `tests/test_import_guard.py`) and same-commit updates to `docs/feature-matrix.md` and `docs/test-plan.md`.
