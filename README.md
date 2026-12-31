<p align="center">
  <img src="assets/img/gorgon.png" alt="Gorgon logo" width="160" />
</p>

<h1 align="center">Gorgon</h1>

**Gorgon** is a hobby project, learning exercise, and experiment to build and train a coding model capable of running with low memory usage and high tokens/second on consumer hardware. The project goals have shifted over time, but is now primarily implemented by Gemini in Rust.

Gorgon implements the full stack end to end rather than wrapping an existing pretrained model. The project covers clean-license data preparation, a custom tokenizer, a hybrid model architecture designed for small memory footprints, training and post-training, 4-bit quantization, a local model server, and a standalone coding-agent CLI. All active components live in a single cross-platform **Rust workspace** (`harness/`).

> **New to language models, Mamba, MoE, or repository acronyms?** Start with the **[Gorgon Primer](docs/primer.md)** for a plain-English walkthrough and glossary, or browse **[Prior Art & Related Works](docs/prior-art.md)** for the papers and open-source projects behind the design.

---

## Hybrid SSM and Attention Architecture

Standard coding models (pure Transformers) keep a growing memory buffer (**KV cache**) for every token in the prompt and conversation. That cache consumes laptop RAM and slows down generation on long files.

Gorgon uses a **hybrid SSM / Attention Mixture-of-Experts (MoE)** design.

- **State-Space layers (Mamba-2, ~86%).** These layers keep a small, fixed-size running summary so memory stays low and generation stays fast.
- **Attention layers (Gated GQA, ~14%).** These layers preserve exact lookup for variable names and cross-file references.
- **Sparse MoE and Engram memory.** These components store ~5.1B parameters of coding knowledge with only ~1.1B active parameters per token.
- **4-bit quantization (`W4A16 + KV8 + INT8 Engram`).** Quantization reduces the shipped `v0.1.0` model to **~3.14 GiB**, running locally at **78.1 tok/s** on an Apple M1 Pro via Rust `gorgon-serve --engine burn`.

---

## Documentation Map

| Guide                                                                          | Contents                                                                                                       |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| **[Primer & Glossary](docs/primer.md)**                                        | Newcomer overview of how Gorgon works and explanations of every acronym                                        |
| **[Prior Art & Related Works](docs/prior-art.md)**                             | Links to Mamba, Mamba-2, Jamba, DeepSeek-V3, OLMo, Muon, Burn, CubeCL, Candle, and more                        |
| **[Design Docs (`docs/design/`)](docs/design/README.md)**                      | Streamlined living architecture and engineering specs (`01`–`07`) and Locked Decisions                         |
| **[Project History](docs/history.md)**                                         | Chronological evolution from early Python/MLX PoC to Rust `v0.1.0` and retired tracks (`swift/`, `src/agent/`) |
| **[Usage Guide](docs/usage.md)** & **[Cloud Runbook](docs/infrastructure.md)** | Commands for local development, serving, and cloud GPU training pods                                           |
| **[Roadmap](docs/roadmap.md)** & **[Benchmarks](docs/benchmarks.md)**          | Active milestones (`0.1.0` → `0.5.0`), training run logs (`docs/training-runs/`), and measured results         |
| **[Changelog](CHANGELOG.md)**                                                  | SemVer `0.1.0` release history (kept in lockstep across Rust and Python manifests)                             |

### Design Specs (`docs/design/`)

1. [`01-architecture.md`](docs/design/01-architecture.md), paired `[Mixer + MoE]` Mamba-2 / GDN-2, Gated GQA, Engram, Block AttnRes, LatentMoE, Soft-MTP
2. [`02-rust-training.md`](docs/design/02-rust-training.md), primary Rust training harness (`gorgon-train`, Burn `0.21` + CubeCL `0.10`) and deprecated Python parity seam
3. [`03-local-serving.md`](docs/design/03-local-serving.md), local/pod-only model server (`gorgon-serve`, Burn GPU and Candle fallback)
4. [`04-agent-harness.md`](docs/design/04-agent-harness.md), 9-crate cross-platform Rust workspace (`harness/`) for macOS, Linux, and Windows
5. [`05-data-and-rlvr.md`](docs/design/05-data-and-rlvr.md), clean-license data policy, `gorgon-tok` packing, and Python/Linux RLVR-only verifiers (`src/lsp/`)
6. [`06-verification-and-parity.md`](docs/design/06-verification-and-parity.md), `fp32 <= 1e-4` numerical parity, Quint/Apalache and Kani formal verification, CI policy
7. [`07-configs-and-scaling.md`](docs/design/07-configs-and-scaling.md), `config/*.yaml` single source of truth, Build-vs-Buy matrix, and `0.1.0` → `0.5.0` roadmap

---

## Repository Layout

```text
harness/                Primary Rust workspace (unsafe_code = "forbid", macOS / Linux / Windows)
  crates/gorgon-train   Native Burn + CubeCL training, post-training, smoke, bench & soup CLI
  crates/gorgon-serve   Local/pod model server (--engine burn GPU & --engine candle CPU fallback)
  crates/gorgon-cli     Standalone `gorgon` coding-agent CLI (run, repl, benchmark)
  crates/gorgon-agent   ReAct loop, safety gates, compaction, telemetry & S* test-time scaling
  crates/gorgon-tools   Workspace-contained file & sandbox tools (zero live LSP)
  crates/gorgon-client  Streaming HTTP/SSE client & O(1) RewindTree
  crates/gorgon-tok     Cross-platform BPE trainer/tokenizer, Parquet reader & AST-FIM packer
  crates/gorgon-kernels Shared Burn/CubeCL Metal & CUDA kernels
  crates/gorgon-config  Shared YAML model config parser & validator
config/                 Model & training YAML configs (single source of truth; e.g. gorgon-0.1.0.yaml)
src/                    Python data/eval/RLVR verifiers (src/lsp/, src/runtime/) & deprecated Python training/serving (retained strictly for fp32 parity & benchmarking)
extensions/gorgon-io*   Optional Rust/PyO3 Cloudflare R2 I/O accelerator
docs/                   Primer, prior art, design specs, history, benchmarks, training runs & runbooks
openspec/               Spec-driven change proposals & active deltas
tests/                  Python parity, import-seam, and contract test suites
```

---

## Quickstart

### Rust Workspace (Primary Training, Serving & Agent CLI)

```bash
# Build, lint, and test all 9 Rust crates (macOS, Linux, Windows)
cd harness
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Inspect a model config or run a fast native training smoke check
cargo run --release -p gorgon-train -- inspect --config ../config/gorgon-0.1.0.yaml

# Start the local model server (strictly for local machine or training pod use)
cargo run --release -p gorgon-serve -- --engine burn --help

# Run the standalone coding-agent CLI
cargo run --release -p gorgon-cli -- --help
```

### Python Parity & RLVR Verification Suite

The legacy Python training harness (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`) is **deprecated** and retained strictly for benchmarking and `fp32 <= 1e-4` numerical parity validation against the Rust stack (`src/lsp/` remains active strictly for Python/Linux RLVR reward verification).

```bash
# Install portable + CUDA (CPU-safe on macOS/Linux) or optional MLX backend
pip install -e ".[dev,data,cuda]"   # or ".[dev,data,mlx]" on Apple Silicon

# Run seam guard & full Python parity/contract suite
.venv/bin/python -m pytest tests/test_import_guard.py
.venv/bin/python -m pytest -q -rs
```

---

## Clean-License Data Guardrail

All training corpora are strictly **third-party, clean-license open datasets** (Essential-Web, Stack-v2, and permissively licensed OSI open-model trajectories). No Claude-generated text or commercial-model-distilled datasets (such as `glaiveai/glaive-function-calling-v2`) may enter pretrain, SFT, DPO, or RLVR corpora. See [`AGENTS.md`](AGENTS.md) and [`docs/design/05-data-and-rlvr.md`](docs/design/05-data-and-rlvr.md).
