# Gorgon Project History and Architectural Evolution

This document summarizes how Gorgon evolved from an Apple Silicon Mamba-2 proof-of-concept into a **Rust-native training, serving, tokenizer, and agent stack** (`harness/`). It also records why superseded tracks were retired. Full historical design documents (`docs/design/01`–`27`) remain in Git history; release-level details live in [`CHANGELOG.md`](../CHANGELOG.md), [`docs/training-runs/`](training-runs/README.md), and [`docs/benchmarks.md`](benchmarks.md).

```mermaid
flowchart LR
  M1["M1–M11: Python/MLX PoC<br/>Mamba-2 SSM + Hardware Seam"]
  M12["M12: MoE Code Model<br/>code-large-a → code-large-v2"]
  M13["M13: Swift/MLX Engine<br/>(Retired #468 / #552)"]
  H4["Cross-Platform Rust Harness<br/>gorgon-tok, gorgon-agent, gorgon-tools"]
  V010["v0.1.0 GA Release (4abea69)<br/>30B WSD + SFT/RLVR/DPO + W4A16"]
  RUST["Rust Consolidation (#655 / #658)<br/>gorgon-train & gorgon-serve (Burn/CubeCL)"]

  M1 --> M12
  M12 --> M13
  M12 --> H4
  M13 -. "superseded by Rust" .-> H4
  H4 --> V010
  V010 --> RUST
```

---

## 1. Early Mamba-2 Proof-of-Concept (M1–M11)

- **Origin.** Gorgon began as a from-scratch selective state-space model (Mamba-2 SSD) in Python behind a single hardware seam (`src/model/interface.py`). That seam let model math run on Apple Silicon (MLX) and Linux GPUs (CUDA/PyTorch) with `<= 1e-4` relative fp32 parity (`forward == step`, `prefill == decode`, `doc_boundary`, `MLX == CUDA`).
- **Hybrid architecture finding.** Early retrieval and associative-recall ablations showed that pure SSMs degrade on verbatim long-context copy and recall. The design therefore adopted a hybrid backbone with ~14% attention layers interleaved with Mamba-2 SSM layers.
- **Reserve distillation dropped (`#189`).** Reserve M10 teacher distillation was dropped in favor of clean-license from-scratch training and execution-grounded RLVR. The historical record remains in `docs/reserve/10-distillation.md`.

## 2. M12 Code Model and Architecture Modernization (`code-large-a` → `code-large-v2`)

- **Sparse MoE and Engram.** The model expanded from dense PoCs to a sparse Mixture-of-Experts code model (`32 top-4 + 1 shared`) with `Engram` conditional $N$-gram memory (`#461`) and sequential Multi-Token Prediction (`Soft-MTP`, `#463`).
- **Paired v2 backbone (`#489`).** The interleaved MLA/Mamba-2 layout (`code-large-a`) was replaced by the paired `[Mixer + MoE]` backbone (`config/code-large-v2.yaml` / `config/gorgon-0.1.0.yaml`). That config uses `1536d/28L`, Gated GQA with per-head QK-Norm and SDPA output gating, and `1.14B` active / `4.84B` backbone / `5.11B` total parameters.
- **Capacity and scaling primitives (`#547`–`#549`).** Config-gated Block Attention Residuals (`use_block_attn_res`), Stable LatentMoE (`moe_latent_dim`), Phase-Rotated Trapezoidal GDN-2 (`#464`), and selective token loss (`Rho-1`/`ESLM`) were added.
- **Training stability.** Optimization standardized on Polar Express Muon / AdamW hybrid updates (`#457`, `#487`), ID Balancing (`#458`, `#491`), and GSPO/SAPO/R3 RLVR (`#460`, `#488`).

## 3. Retired Tracks and Replacement Rationale

### Swift Native Toolchain and Inference Engine (`swift/`, `swift/engine/`), Retired (`#467`, `#468`, `#552`)
- **Scope.** An Apple-only Swift/MLX track (`GorgonTokenizer`, `GorgonLSP`, `gorgon-parity`, `gorgon-bench`, `gorgon-generate`) built to validate native Metal inference on macOS.
- **Reason retired.** Apple-only lock-in prevented a single Linux/Windows/macOS shipping binary. Upstream MLX 0.32.0 buffer-reuse nondeterminism (`#298`, now closed) made macOS parity gates unreliable, and the unified Rust workspace (`harness/`) removed cross-language duplication. All `swift/` source code and CI jobs have been removed.

### Live Inference-Time LSP Masking, Retired (`#467`)
- **Scope.** Experiments running `tsserver` / LSP completion masking inside the live generation loop (`GorgonLSP`, `src/serve/grammar.py`).
- **Reason retired.** Shipping language-server processes in a user-facing coding agent added latency, fragility, and platform coupling without outperforming compiler- and test-grounded post-training.
- **Current boundary.** `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) runs **strictly in Python/Linux RLVR reward verification**, never in live inference or the Rust harness.

### Python Agent Harness (`src/agent/`), Retired (`#467`)
- **Scope.** Prototype ReAct coding-agent loop, compaction, safety gates, and tool wrappers in Python.
- **Reason retired.** Replaced by the cross-platform Rust crates `harness/crates/gorgon-agent` and `harness/crates/gorgon-tools` (`#466`, `#467`). Only `src/runtime/sandbox.py` remains for Python RLVR verifiers.

### Python Training Harness (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`), Deprecated (2026-12-31)
- **Scope.** The original MLX/PyTorch training, FSDP2, SFT, DPO, and RLVR scripts used to train `v0.1.0`.
- **Reason deprecated.** Maintaining dual Python and Rust model/training implementations created divergence and Python/PyTorch overhead. With `harness/crates/gorgon-train` (`#655`) merged, all further training, debugging, and optimization moves to Rust `gorgon-train`. The Python codebase remains strictly for benchmarking and validating fp32 numerical parity (`<= 1e-4` rel) with no new feature investment.

## 4. `v0.1.0` GA Release and Rust Consolidation (2026-12)

- **`v0.1.0` (`4abea69`, PR `#649`).** First hardware-verified, end-to-end trained (`30B` WSD pretrain), post-trained (Stage 4 SFT + RLVR + DPO), and quantized (`W4A16 + KV8 + INT8 Engram`, `3.137 GiB`, `6.07x` compression, `+1.21%` val BPB, `100%` 32k needle parity) Gorgon release served through `gorgon-serve` and `gorgon`.
- **Rust Serving (`#552`, `#658`).** `harness/crates/gorgon-serve` added a Burn `0.21` + CubeCL `0.10` GPU engine (`--engine burn`) alongside Candle. Both share zero-`unsafe` `gorgon-kernels`, reaching `78.13 tok/s` on Apple M1 Pro Metal with GPU Soft-MTP, `M=16` prefill tiling, and opt-in `f16` SSM/KV state. `gorgon-serve` runs strictly on **local user machines and training pods**, never remote or public serving.
- **Rust Training (`#655`).** `harness/crates/gorgon-train` brought native Burn/CubeCL pretraining, post-training, benchmarking, smoke-gating, and checkpoint souping into the single 9-crate Rust workspace (`harness/`).
