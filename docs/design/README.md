# Gorgon Design Documentation

Living architecture and engineering specifications for **Gorgon** (`v0.1.0+`). Project evolution, retired tracks (`swift/`, Python `src/agent/`, deprecated Python training), and historical rationale are recorded in [`docs/history.md`](../history.md).

## Index

| Doc | Scope |
|---|---|
| [`01-architecture.md`](01-architecture.md) | Model architecture: paired `[Mixer + MoE]` Mamba-2 / Option C GDN-2, Gated GQA + QK-Norm + SDPA gate, Engram, Block AttnRes, LatentMoE, Soft-MTP |
| [`02-rust-training.md`](02-rust-training.md) | **Primary** Rust training and post-training harness (`harness/crates/gorgon-train`, Burn 0.21 + CubeCL 0.10), Muon/AdamW, WSD/curriculum, checkpointing, and parity-only seam to deprecated Python `src/train/` |
| [`03-local-serving.md`](03-local-serving.md) | Local model server (`harness/crates/gorgon-serve`, Burn + CubeCL engine, W4A16/KV8/INT8 Engram, GPU Soft-MTP, ReplaySSM, RLVR rollout offload; **local machine / training pod only**) |
| [`04-agent-harness.md`](04-agent-harness.md) | Cross-platform Rust workspace (`harness/`, all 9 crates, `gorgon` CLI/agent/tools/client, `gorgon-tok` BPE & Parquet packer, S* TTS, zero live LSP) |
| [`05-data-and-rlvr.md`](05-data-and-rlvr.md) | Clean-license corpus pipeline, Rust `gorgon-tok` packing, and Python/Linux RLVR-only verifiers (`src/lsp/`, `src/runtime/sandbox.py`, SSI contract) |
| [`06-verification-and-parity.md`](06-verification-and-parity.md) | Numerical conformance (`fp32 <= 1e-4` Python↔Rust oracle), `forward==step`/`prefill==decode`/`doc_boundary`, Quint/Apalache & Kani formal proofs, `workflow_dispatch`-only CI |
| [`07-configs-and-scaling.md`](07-configs-and-scaling.md) | `config/*.yaml` single source of truth, `0.1.0` → `0.2.0` → `0.4.0` → `0.5.0` roadmap, and Rust-first Build-vs-Buy matrix |

---

## Locked Decisions

| Area | Locked Decision | Source |
|---|---|---|
| **Primary training harness** | Rust `harness/crates/gorgon-train` (Burn `0.21` + CubeCL `0.10`, zero-`unsafe` `gorgon-kernels`). All further training, debugging, and optimization runs here. | `02-rust-training.md` (`#655`) |
| **Legacy Python training** | **Deprecated** (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`). Retained strictly for benchmarking and validating `fp32` numerical parity (`<= 1e-4` rel), with no new Python feature investment. | `AGENTS.md`, `docs/history.md` |
| **Local serving boundary** | `harness/crates/gorgon-serve` (Burn + CubeCL sole engine across CPU, Metal, and CUDA; Candle retired in `#669`) runs **strictly on local user machines and training pods**, never remote or public serving. | `03-local-serving.md` (`#552`, `#658`, `#669`) |
| **Cross-platform harness** | Single 9-crate Rust workspace (`harness/`) building and passing tests on macOS, Linux, and Windows with `unsafe_code = "forbid"`. | `04-agent-harness.md` (`#466`–`#468`, `#655`) |
| **Swift track** | **Deprecated and removed** (`swift/`, `swift/engine/`, `GorgonTokenizer`, `GorgonLSP`). `#298` closed. | `docs/history.md` |
| **Live LSP boundary** | `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) runs **strictly in Python/Linux RLVR reward verification**, never in live user-facing inference or `harness/`. | `05-data-and-rlvr.md` (`#467`) |
| **Model backbone (`0.1.0`)** | Paired `[Mixer + MoE]` Mamba-2 + 4 Gated GQA layers (`14.3%`) with QK-Norm & SDPA output gate, `32 top-4 + 1 shared` MoE, Engram (`#461`), Block AttnRes (`#547`), Soft-MTP (`#463`). | `01-architecture.md` (`#489`) |
| **Clean-license data** | Strictly clean-license third-party corpora only; zero Claude-generated or commercial-distilled text (including hard exclusion of `glaiveai/glaive-function-calling-v2`). | `05-data-and-rlvr.md` |
| **Hardware seam (parity ref)** | Portable Python above `src/model/interface.py` never imports `mlx`, `torch`, or `bitsandbytes` (enforced by `tests/test_import_guard.py`; only 9 backend modules in `src/model/` may touch hardware libraries). | `02-rust-training.md`, `06-verification-and-parity.md` |
| **Numerical & checkpoint contract** | `forward == step`, `prefill == decode`, `doc_boundary`, and Python↔Rust parity verified in `fp32` at `~1e-4` rel; `dt_bias` inverse-softplus per-head init; portable `safetensors` weights separate from resume state. | `06-verification-and-parity.md` |
| **CI workflow split** | `.github/workflows/ci.yml` is strictly `workflow_dispatch`-only; `.github/workflows/scheduled-parity.yml` has no `pull_request` trigger (enforced by `tests/test_workflow_triggers.py`). | `06-verification-and-parity.md` |
| **Versioning (SemVer 2.0.0)** | Lockstep across `pyproject.toml`, `src/__init__.py`, `harness/Cargo.toml`, `extensions/gorgon-io*/Cargo.toml`, `extensions/gorgon-io/pyproject.toml`, and `CHANGELOG.md` (replacing the legacy `Gorgon v2` moniker). | `AGENTS.md`, `CHANGELOG.md` |
