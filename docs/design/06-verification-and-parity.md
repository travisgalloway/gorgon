# 06. Conformance, Formal Verification and CI

Gorgon enforces numerical correctness, protocol safety, and cross-platform determinism across four verification layers.

---

## 1. Numerical and Checkpoint Conformance (`fp32 <= 1e-4` rel)

- **Core parity contracts.**
  - `forward == step` (chunked prefill vs. recurrent step)
  - `prefill == decode` and `prefill_with_state(suffix, state) == prefill(prefix + suffix)`
  - `doc_boundary` (strict `seg_ids` isolation across chunk-aligned, mid-chunk, and `L % chunk_size != 0` boundaries, forward and backward Jacobian causality)
  - **Python ↔ Rust parity (`tests/test_gorgon_serve_parity.py`, `tests/test_e2e_synthetic_010_seam.py`).** `gorgon-serve` (Burn and Candle) and `gorgon-train` must match the deprecated Python `src/model/` fp32 reference oracle within `<= 1e-4` relative error across dense `fp32` and `W4A16 + INT8 Engram` checkpoints with `0` missing or unexpected keys.
  - **`dt_bias` invariant.** Inverse-softplus per-head timescale initialization is preserved across all backends.
- **Shared tolerance contract.** `config/parity_tolerances.json` defines `fp32` and low-precision (`fp16`/`bf16`) parity bands shared across Python and Rust verifiers (Swift engine retired; `#298` closed).

## 2. Formal Verification (`CONF-9`, `#485`)

- **Quint / Apalache (`harness/specs/stateful_serving.qnt`).** Formally verifies non-aliasing across SSM, KV, Engram, and GDN-2 state slots, LRU eviction, and turn-boundary `snapshot`/`rewind` restoration. The suite replays checked-in ITF traces (`harness/specs/traces/*.itf.json`) against live handlers.
- **Kani (`cargo kani`).** Runs bounded Rust model checking (`#[cfg(kani)]`) on `gorgon-tools` path-containment guards and `gorgon-client` SSE framing, `RewindTree`, and `<tool_call>` parsers.

## 3. Verification Gates and Local Commands

- **Rust workspace gates (primary).**
  ```bash
  (cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)
  ```
- **Python parity and contract gates.**
  ```bash
  .venv/bin/python -m pytest tests/test_import_guard.py tests/test_workflow_triggers.py
  .venv/bin/python -m pytest -q -rs
  .venv/bin/python scripts/smoke_test.py --data data/split
  ```
- **Benchmarking and run records.** Every published checkpoint records raw eval JSONs in `results/`, updates [`docs/benchmarks.md`](../benchmarks.md), and adds a dated run log in [`docs/training-runs/`](../training-runs/README.md).

## 4. CI Workflow Contract (`tests/test_workflow_triggers.py`)

- **`.github/workflows/ci.yml`.** Strictly **on-demand (`on: workflow_dispatch:` only)** with no automatic `pull_request`, `push`, `merge_group`, or `schedule` triggers and no `if:` guards on jobs.
- **`.github/workflows/scheduled-parity.yml`.** Runs weekly or manual heavy parity and 3-OS jobs (`rust-harness` on Linux/macOS/Windows, `formal-verification`, `parity-macos`, and related checks) with no `pull_request` trigger. Swift CI jobs (`swift-macos`, `swift-linux`, `swift-engine`, `swift-parity`) are retired and removed.
