# 07. Config Surface, Build-vs-Buy and Scaling Roadmap

## 1. Config Surface (`config/*.yaml`, Single Source of Truth)

All training (`gorgon-train`), serving (`gorgon-serve`), and Python parity tools read model geometry and schedule parameters from `config/*.yaml` via `harness/crates/gorgon-config`.

| Config | Purpose | Scale / Key Settings |
|---|---|---|
| `config/toy.yaml` | Fast CI/local smoke and parity | Tiny dense Mamba-2 hybrid (`fp32`) |
| `config/poc.yaml`, `config/code-small-dense.yaml`, `config/code-small-moe.yaml` | Local/small-rung ablations and sparse upcycling | Dense and ~685M Small MoE |
| `config/code-large-v2.yaml` | Paired `[Mixer + MoE]` v2 MVP architecture | `1536d/28L`, 4 Gated GQA, `32 top-4 + 1 shared` MoE, Engram (`1.14B` active / `5.11B` total) |
| `config/gorgon-0.1.0.yaml` | **Shipped `v0.1.0` GA config** (`4abea69`) | Frozen `code-large-v2` + `30B` WSD (`2k->4k->8k` warmup), Block AttnRes, Engram, Soft-MTP |
| `config/ablations/ablation-v2-*.yaml` | Stage 2 capacity ablations | Block AttnRes (`layer`/`sublayer`), `20%` INT8 Engram, LatentMoE |

*(Legacy `config/code-large-a.yaml` is superseded by `code-large-v2.yaml` and `gorgon-0.1.0.yaml`.)*

---

## 2. Rust-First Build-vs-Buy Matrix (2026-12-31)

| Layer | Active Choice | Status |
|---|---|---|
| **Training & Post-Training** | Rust `harness/crates/gorgon-train` (**Burn `0.21` + CubeCL `0.10`** + `gorgon-kernels`) | **Primary** (`#655`; scaling via `#651`–`#654`) |
| **Local / Pod Serving** | Rust `harness/crates/gorgon-serve` (**Burn `0.21` + CubeCL `0.10`** sole engine across CPU, Metal, CUDA) | **Primary** (`#552`, `#658`, `#669`; local/pod-only) |
| **Tokenizer & Packing** | Rust `harness/crates/gorgon-tok` (HF `tokenizer.json`, Parquet, AST-FIM/SPM) | **Primary** (`#468`, `#543`) |
| **Agent Harness & Tools** | Rust `gorgon-cli`, `gorgon-agent`, `gorgon-tools`, `gorgon-client` | **Primary** (`#466`, `#467`, `#553`, `#593`) |
| **RLVR Verifiers & Sandbox** | Python/Linux `src/lsp/` (`tsc`, `tsserver`, `prettier`, `opengrep`) + `src/runtime/sandbox.py` | **Active (RLVR-only)** |
| **Python Training & Serving** | `src/train/`, `src/model/`, `src/serve/` | **Deprecated** (parity oracle and benchmarking only) |
| **Swift Engine & Tokenizer** | `swift/`, `swift/engine/` | **Deprecated and Removed** |

---

## 3. Release and Scaling Roadmap (`0.1.0` → `0.5.0`)

- **`0.1.0` (Shipped, `4abea69`).** `30B` WSD pretrain, Stage 4 SFT/RLVR/DPO, and `W4A16/KV8/INT8 Engram` (`3.137 GiB`, `78.13 tok/s` Metal via `gorgon-serve --engine burn`). Follow-up verification and hardening tracks `#657` (CUDA Burn verify), `#659` (HTTP/RLVR API hardening), `#662` (`gorgon-train`/`burn_engine` tests), and `#663`–`#666` (live harness/Soft-MTP/S* benchmarks and Stage 3 run record).
- **`0.2.0` (Harness and Eval Ergonomics).** Hashline anchors (`#596`), SpannerCG code-graph tool (`#597`), Prompt Lookup Decoding (`#598`), extended `code_needle`/`code_recall` (`#599`), external plan delegation (`#600`), and adaptive S* escalation (`#601`).
- **`0.3.0` (Post-Training and RLVR).** OpenRouter OSI synthetic upgrades (`#589`), minimal-edit DPO and open-model RLVR (`#590`), OPSD/SDPO/LUFFY/ThinkPrune (`#591`), Round-2 post-training (`#592`), Hammer tool-schema randomization (`#602`), Simple Self-Distillation (`#604`), and multi-language RLVR oracles (`#638`–`#644`).
- **`0.4.0` (Rust Scale-Up and `65B+` Continuation).** Native `gorgon-train` ZeRO-1/2 (`#651`), CubeCL MoE EP (`#652`), native W4A16 quantization (`#653`), on-policy Rust rollouts (`#654`), `65B+` WSD continuation (`#577`), `>= 250 tok/s` fused Metal/CUDA serving kernels (`#578`), corpus pruning and varlen `seg_ids` (`#588`), and optional 2-bit cold-expert QAT (`#594`).
- **`0.5.0` (Next-Gen From-Scratch Architecture, `#605`).** Option C **GDN-2** mixer, `64 top-8` **Stable LatentMoE**, `20%` INT8 **Engram**, and full Rust `gorgon-train` and `gorgon-serve` native execution.
