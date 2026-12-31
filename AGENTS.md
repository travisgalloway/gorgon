# AGENTS.md

**Gorgon** is a from-scratch **SSM / Transformer Mixture-of-Experts (MoE) hybrid** code model
with a **Rust native training, serving, tokenizer, and agent harness** (`harness/` — `gorgon-train`,
`gorgon-serve`, `gorgon`, `gorgon-tok`; Linux, Windows, macOS). The legacy **Python training
harness** (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`) is **deprecated** and retained
strictly for benchmarking and validating numerical parity against the Rust stack.

## Commands

- **Install (CUDA primary / CPU conformance):** `pip install -e ".[dev,data,cuda]"` (add `cuda-fast` on GPU hosts for `mamba-ssm` + `causal-conv1d`)
- **Install (optional MLX backend):** `pip install -e ".[dev,data,mlx]"`
- **Single test (default during iteration):** `.venv/bin/python -m pytest path/to/test.py -k name`
- **Portable seam guard:** `.venv/bin/python -m pytest tests/test_import_guard.py`
- **Cross-backend parity (requires both backends):** `GORGON_REQUIRE_BOTH_BACKENDS=1 .venv/bin/python -m pytest tests/test_backend_parity.py`
- **M4 smoke gate (resume exactness + eval):** `.venv/bin/python scripts/smoke_test.py --data data/split`
- **Full test suite (run before finishing):** `.venv/bin/python -m pytest -q -rs`
- **Rust harness & tokenizer gates:** `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`
- **Code graph (`spannercg.json`):** Use `spannercg_explore` before grep/find/read for call paths, architecture, and blast radius; run `spannercg sync` after large refactors.

## Hard Boundaries

- **Rust primary training & serving (`harness/`):** Use `gorgon-train` (`harness/crates/gorgon-train`) for all further training, debugging, and optimization. `gorgon-serve` (`harness/crates/gorgon-serve`) is intended strictly for local user machines and training pods (never remote/public serving). The Python training harness (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`) is **deprecated** — do not invest new feature work in the Python codebase; retain it only for benchmarking and validating fp32 numerical parity.
- **Single hardware seam (`src/model/interface.py`):** Portable Python above the seam (`src/data/`, `src/train/`, `src/serve/`, `src/eval/`, `src/conformance/`, `src/lsp/`, `src/runtime/`) MUST NEVER import `mlx`, `torch`, or `bitsandbytes`. Only the 9 backend modules in `src/model/` (`backend.py`, `cuda_backend.py`, `cuda_train_step.py`, `cuda_muon.py`, `cuda_distributed.py`, `mlx_backend.py`, `mlx_train_step.py`, `metal_kernels.py`, `mlx_lm_adapter.py`) may touch hardware libraries. Register every new portable module in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **LSP strictly in RLVR:** `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) runs exclusively in Python/Linux RLVR reward verification — never in live user-facing inference or the Rust harness.
- **Clean-license training data only:** Never feed Claude-generated text into pretrain, SFT, DPO, or RLVR corpora; flag and stop before crossing that boundary.
- **Numerical & checkpoint contracts:** Compare `forward == step`, `prefill == decode`, `doc_boundary`, and `MLX == CUDA` in **fp32 at ~1e-4 rel**. Keep `config/*.yaml` as the single source of truth, keep `dt_bias` inverse-softplus per-head init intact, and keep portable weights (`safetensors`) separate from backend-local resume bundles (`src/train/checkpoint.py`).
- **CI workflow split:** `.github/workflows/ci.yml` (on-demand `workflow_dispatch` only) and `.github/workflows/scheduled-parity.yml` (weekly/manual heavy jobs) are contract-tested by `tests/test_workflow_triggers.py` — do not add automatic triggers (`pull_request`, `push`, `merge_group`, `schedule`) to `ci.yml`, `pull_request` triggers to `scheduled-parity.yml`, or `if:` guards to `ci.yml` jobs.
- **Semantic Versioning & lockstep (`CHANGELOG.md`):** Follow [SemVer 2.0.0](https://semver.org/spec/v2.0.0.html) with Python (`pyproject.toml`, `src/__init__.py`, `extensions/gorgon-io/pyproject.toml`) and Rust (`harness/Cargo.toml`, `extensions/gorgon-io/Cargo.toml`, `extensions/gorgon-io-core/Cargo.toml`) versions strictly in lockstep. **`0.1.0`** marks the first hardware-verified, end-to-end trained and post-trained (SFT + RLVR + DPO) Gorgon release served through the Rust harness (`gorgon-serve` + `gorgon`); subsequent pre-1.0 releases bump `MINOR` (`0.2.0`, ...) for milestone/architecture/API changes and `PATCH` (`0.1.1`, ...) for bug fixes and doc/tooling updates. Do not use the legacy `"Gorgon v2"` moniker or target the deprecated/removed `swift/engine/` track.
- **Complete E2E slices & minimal diffs:** Do not leave stubs, TODOs, dead paths, or speculative abstractions. Reserve M10 distillation was dropped (`#189`; design record in `docs/reserve/10-distillation.md`) — do not treat it as active.
- **Document every training run (`docs/training-runs/`):** Every pretraining, SFT, DPO, RLVR, or distillation run that publishes a checkpoint MUST add a dated run record (`docs/training-runs/<YYYY-MM-DD>-<version>-<stage>.md`) following `docs/training-runs/README.md` (hardware/cost, R2 lineage, commands, per-metric trajectories with `GOOD`/`NEUTRAL`/`BAD` ratings, eval gates, incidents/fixes, and `$0/hr` teardown proof), update `docs/benchmarks.md`, and check in raw eval JSONs under `results/` before closing its tracking issue.

## Testing Summary

- **Extend existing tests first:** Add cases, assertions, or parametrized inputs to the module's existing test file before creating a new one.
- **Test behavior, not implementation:** Every test must catch a plausible bug on a public contract; avoid testing private helpers or mock call sequences.
- **Prune as you go:** Consolidate or remove redundant/obsolete tests when modifying a module, and run the smoke gate after backend or milestone changes.

## Scoped References (Read Before Touching These Areas)

- **Roadmap & active milestones:** `docs/roadmap.md`
- **Design specs & locked decisions (`01`–`07`):** `docs/design/README.md` (`01-architecture`, `02-rust-training`, `03-local-serving`, `04-agent-harness`, `05-data-and-rlvr`, `06-verification-and-parity`, `07-configs-and-scaling`) and project evolution in `docs/history.md`
- **Versioning & changelog:** `CHANGELOG.md`
- **Feature matrix & test plan:** `docs/feature-matrix.md`, `docs/test-plan.md`
- **Benchmarks, usage & cloud runbook:** `docs/benchmarks.md`, `docs/usage.md`, `docs/infrastructure.md`
- **Training run logs & documentation standard:** `docs/training-runs/README.md`
- **OpenSpec workflow & active changes:** `openspec/config.yaml`, `openspec/changes/`
- **Detailed testing rules:** `~/.gemini/config/plugins/workflow-suite/rules/testing.md`
- **Canonical test examples to mirror:** `tests/test_import_guard.py`, `tests/test_r2_sync.py`, `tests/test_cloud_pod.py`
