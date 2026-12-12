# Proposal

## Why

Before freezing the Stage 2 backbone for Stage 3 cloud pretraining (`docs/design/23-model-verification-strategy.md` §3 Stages 2–3, `docs/design/22-gdn2-phase-hybrid.md`, GitHub issue `#484`), Gorgon needs fast, reproducible mechanistic probes that mathematically separate scalar-decay Mamba-2 (`recurrent_mixer: "mamba2"`) from Phase-Rotated Option C GDN-2 (`recurrent_mixer: "gdn2"`), verify that recurrent matrix states $\|S_t\|_F$ stay bounded over $4\times\text{–}16\times$ training context lengths without exponential blow-up, and audit the scalar nonlinearities (`dt_bias` inverse-softplus, GDN-2 L2 query/key normalization, and `RMSNorm`) for cancellation, subnormal underflow, and overflow. Today the repository has associative-recall probes (`src/eval/retrieval_probe.py`, `code_needle.py`, `code_recall.py`) and step-0 init/coord checks (`#483`), but lacks state-tracking synthetics (`Parity`, `Modular Arithmetic`, `S5`), a long-context recurrent state-norm audit, and a scalar numerical stability audit.

## What Changes

- **Portable state-tracking synthetic probes (`src/eval/state_tracking.py`):** Add pure-NumPy/stdlib generators and evaluators for **Parity** ($\mathbb{Z}_2$), **Modular Arithmetic** ($\mathbb{Z}_m$), and **$S_5$ Permutation Composition** (120-element non-solvable symmetric group via canonical Cayley table) with configurable in-distribution training length $L_{\text{train}}$ and length-extrapolation evaluation lengths ($2\times\text{–}4\times L_{\text{train}}$), matching the `(inputs, targets, mask)` masked-CE contract of `src/eval/retrieval_probe.py`.
- **Portable long-context recurrent state-norm audit (`src/conformance/state_norm_audit.py`):** Add a pure-NumPy/stdlib conformance harness that extracts per-layer recurrent state norms $\|S_t\|_F$ across Mamba-2 (`(B, H, P, N)`) and GDN-2 (`(B, Hg, Dg, Dg)`) layers over $1\times \to 16\times$ training context lengths (supporting both chunked `prefill` and continuous `step` rollouts) and asserts finiteness, upper-bound stability, and absence of exponential blow-up with anti-vacuity guards.
- **Portable scalar numerical stability audit (`src/conformance/scalar_stability.py`) & GDN-2 L2-norm overflow hardening:** Add an fp64-reference ULP, catastrophic-cancellation, subnormal, zero-norm, and overflow audit covering `dt_bias` inverse-softplus, GDN-2 `q_t / ||q_t||_2` (and `k_t / ||k_t||_2`), and `RMSNorm`; harden GDN-2 L2 normalization in `src/model/cuda_backend.py` and `src/model/mlx_backend.py` using stop-gradient max-abs rescaling (`s = max(max(|x|), 1.0)`) so normal-range outputs stay bit-identical while extreme magnitudes (`|q| > 1e19`) no longer overflow `q * q` to `Inf`/`NaN`.
- **Unified CLI benchmark & audit driver (`scripts/eval_state_tracking.py`):** Add a runnable CLI script supporting `--mode state-tracking | state-norm | scalar-audit | all` across `cuda` (CPU/GPU PyTorch) and `mlx` backends, comparing `mamba2` vs. `gdn2` (and optional `gdn2` without RoPE phase) with deterministic ASCII tables and `--json-out`.
- **Tests, seam guard, CI wiring, and recorded results:** Add `tests/test_state_tracking.py` (portable unit tests + backend-gated CPU-torch/MLX integration & regression tests), register the three new portable modules in `tests/test_import_guard.py::PORTABLE_MODULES`, wire `tests/test_state_tracking.py` into `.github/workflows/ci.yml` (`cuda-cpu` job), and record measured `mamba2` vs. `gdn2` results in `docs/benchmarks.md`, `docs/roadmap.md`, `docs/design/22-gdn2-phase-hybrid.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

### Explicit Scope & Non-Goals

- **In scope (`#484`):** Tiny-proxy synthetic state-tracking probes (`Parity`, `ModArith`, `S5`) with length extrapolation; $1\times \to 16\times$ context-length recurrent state-norm audit for Mamba-2 and GDN-2; fp64-reference scalar numerical stability audit (`dt_bias` inverse-softplus, GDN-2 L2 norm, `RMSNorm`) + GDN-2 overflow guard; CLI driver; unit/integration tests in `portable` and `cuda-cpu` CI; recorded comparison results informing the Stage 2 backbone freeze.
- **Non-goals:** Multi-GPU / cloud-scale training runs (Stage 3/4); modifying `RMSNorm`'s normal-range fp32 computation in ways that could drift checked-in Swift/MLX parity oracles; adding a live Herbie/Racket runtime dependency to CI (Herbie is not installed in the environment; the fp64-reference ULP/cancellation/overflow suite runs deterministically in pure Python/NumPy); Quint/Kani verification (`#485`).

## Capabilities

### New Capabilities
- `architecture/state-tracking-and-stability-audit`: Synthetic state-tracking probes (`Parity`, `ModArith`, `S5`) with length extrapolation, $1\times\text{–}16\times$ long-context recurrent state-norm $\|S_t\|_F$ boundedness audit for Mamba-2 and GDN-2, and fp64-reference scalar numerical stability auditing (`dt_bias` inverse-softplus, GDN-2 L2 normalization, `RMSNorm`).

### Modified Capabilities
<!-- No existing capability requirements change; all existing Mamba-2, GDN-2, and init-health requirements remain intact. -->

## Impact

- **New portable modules (numpy/stdlib only):** `src/eval/state_tracking.py`, `src/conformance/state_norm_audit.py`, `src/conformance/scalar_stability.py` (all registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
- **Modified backend modules:** `src/model/cuda_backend.py` and `src/model/mlx_backend.py` (`GDN2Block` L2 normalization helper hardened against fp32 `q * q` overflow while remaining bit-identical for `max(|q|) <= 1.0` and preserving `~1e-4` fp32 cross-backend parity).
- **New CLI & tests:** `scripts/eval_state_tracking.py`, `tests/test_state_tracking.py`.
- **CI & docs:** `.github/workflows/ci.yml` (`cuda-cpu` pytest command), `docs/benchmarks.md`, `docs/roadmap.md`, `docs/design/22-gdn2-phase-hybrid.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **GitHub issue:** `#484`.
