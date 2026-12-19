# Gorgon End-to-End Implementation Roadmap

This roadmap tracks the full lifecycle from **local development** through **local testing & ablations**, **cloud CUDA pretraining**, **RLVR/post-training**, **cross-platform Rust harness delivery**, and **full end-to-end model verification**.

```mermaid
flowchart LR
    S1["1. Local Dev<br/>Audit Fixes + P0/P1 Code"] --> S2["2. Local Testing<br/>Parity + Small-Rung Ablations"]
    S2 --> S3["3. Cloud Corpus & CUDA Train<br/>50B-70B R2 + Multi-GPU FSDP2"]
    S3 --> S4["4. Post-Training<br/>SFT + GSPO RLVR + DPO"]
    S4 --> S5["5. Full Model Test<br/>Quantization + Benchmarks + E2E"]
    S1 --> H1["Parallel Track: Rust Harness<br/>Stateful Server + Cross-Platform CLI"]
    H1 --> S5
```

---

## Stage 1 — Local Development (Zero GPU Cost)

**Goal:** Eliminate cloud durability/security bugs and implement all P0/P1 architecture & training upgrades cleanly behind config flags.

1. **Pre-Cloud Audit Blockers (`#440`–`#445`):**
   - Atomic R2 upload ordering so `LATEST` is never published before checkpoint slot files (`#440`).
   - Idempotent RunPod launch + parameterized GraphQL variables (`#441`, `#442`).
   - Break `src/train/verifiers.py` import cycle (`#444`) and register 6 missing portable modules in `PORTABLE_MODULES` (`#445`).
   - Benchmark `src/model/metal_kernels.py` on Apple Silicon and keep or drop it (`#443`).
2. **P0 Training, MoE, Optimizer, Architecture & RLVR Upgrades ([21-p0-p1-training-and-quantization-upgrades.md](design/21-p0-p1-training-and-quantization-upgrades.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)):**
   - **Polar Express + MuonClip (`QK-clip`) + Mamba `in_proj`/`x_proj` Exclusion (`#487`)** in `src/model/cuda_muon.py` and `src/model/blocks.py` (`muon_rms_scale: true`, `qk_clip_threshold: 100.0`).
   - **Global-Batch + ID Balancing (`arXiv:2609.39137`) + `gamma -> 0` Anneal + `1e-4` Seq Aux Loss (`#491`)** in `src/train/moe_balance.py`.
   - **Paired `[Mixer + MoE]` v2 Backbone (`d_model=1536`, `28L`, `d_state=128`, `32 top-4`) + SDPA Output Gating & QK-Norm (`#489`)** across MLX and CUDA.
   - **GSPO (`3e-4–4e-4` clip) / SAPO + Rollout Routing Replay (R3) + FP32 Routers + DAPO + Read-Only Test Mounts (`#488`)** in `src/train/grpo.py` and `src/runtime/sandbox.py`.
   - **Tree-sitter AST-FIM + 3-Stage WSD Mid-Training & Annealing Checkpoint Soup (`#490`)** in corpus packing & training scripts.
3. **P1 Architecture, Kernel & Ecosystem Upgrades ([25-training-and-serving-frameworks-audit.md](design/25-training-and-serving-frameworks-audit.md)):**
   - **Engram Conditional Memory** (`use_engram: false` default) in `blocks.py`, `mlx_backend.py`, `cuda_backend.py` ([19-engram-conditional-memory.md](design/19-engram-conditional-memory.md)).
   - **Soft-MTP** KL gradient recovery for sequential MTP heads.
   - **CUDA & MLX Kernel Adoptions (`#531`, `#535`):** Adopt `fla-org/flash-linear-attention` Triton GDN/Mamba-2 + `cu_seqlens` kernels behind `src/model/cuda_backend.py` (`#531`), and adopt `mlx-lm` `SwitchGLU` / GDN Metal kernel patterns in `src/model/mlx_backend.py` (`#535`).
   - **Experiment Tracking & Spot Failover (`#534`):** Add local-first `Trackio` SQLite/Parquet tracking in `src/train/logging.py` and an optional `SkyPilot` Managed Jobs spot failover recipe for R2 + RunPod.

---

## Stage 2 — Local Testing & Small-Rung Ablations (CPU Torch / MLX)

**Goal:** Prove numerical parity, zero regressions, and empirical BPB/recall wins on small configs *before* spending cloud GPU budget.

1. **Conformance, Autograd & Scaling Verification Gates ([23-model-verification-strategy.md](design/23-model-verification-strategy.md)):**
   - `pytest tests/test_import_guard.py` (portable seam intact).
   - `GORGON_REQUIRE_BOTH_BACKENDS=1 pytest tests/test_backend_parity.py` (fp32 `~1e-4` rel across MLX and CPU torch).
   - `scripts/smoke_test.py` (dense + MoE exact checkpoint resume + eval).
   - Engram & Option C `forward == step` and `reset_mask` document-boundary parity tests.
   - **Verification backlog (`#480`–`#484`):** FSDP2 & EP backward/loss parity (`#480`), backward Jacobian causality & `grad_checkpoint` / CUDA↔MLX `p.grad` parity (`#481`, shipped), `jaxtyping` + Hypothesis config/unaligned-`seg_ids`/`uint64` + shared Python↔Swift tolerance schema (`#482`, shipped), step-0 init health + $\mu$P coordinate check + overfit-one-batch gate (`#483`, shipped), and Option C GDN-2 Parity/ModArith/$S_5$ state-tracking + $16\times$-context state-norm & scalar stability audit (`#484`, shipped — see `docs/benchmarks.md` & `scripts/eval_state_tracking.py`).
2. **Small-Rung Empirical Ablations (`config/code-small-dense.yaml` / `config/code-small-moe.yaml` / v2 paired):**
   - **Engram A/B:** Verify held-out code BPB + `src/eval/code_recall.py` win with `< 2%` local decode regression and proportional `[2, 14]` (~7% / 50%) depth placement.
   - **Backbone & Shape Ablation (`#489`, [22-gdn2-phase-hybrid.md](design/22-gdn2-phase-hybrid.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)):** Matched-budget A/B test of from-scratch **paired Mamba-2 (`d_state=128`, 6:1 Gated GQA)** vs. **paired Phase-Rotated GDN-2 (3:1 Gated GQA)** vs. Drop-Upcycled (`r=0.5`) `768/56L` on `code_needle.py`, `code_recall.py`, val BPB, and MLX tok/s. **Freeze `code-large-v2.yaml` here.**
   - **Muon `out_proj`-only & ID Balancing A/B (`#487`, `#491`):** Verify lower val BPB excluding Mamba `in_proj`/`x_proj` from Muon and zero routing oscillation on first MoE layer.

---

## Stage 3 — Cloud Corpus Scaling & CUDA Pretraining (RunPod / Multi-GPU)

**Goal:** Produce real, durable, hardware-verified POC and MVP base weights (closing the current simulation-only gap).

1. **Full Corpus Packing to R2 (`DATA-7`):**
   - Run Datatrove + MinHash dedup + PII scrubbing + AST decontamination + native `uint16` FIM/SPM repo-graph packing to **50B–70B tokens** on R2 (`#430`, `#431`).
   - Verify shard checksums and manifest integrity before launching GPUs.
2. **POC Dense + Small MoE Real GPU Run (1× A40 / A100):**
   - Train `config/code-small-dense.yaml` (2B-token tranche) → Drop-Upcycle → train `config/code-small-moe.yaml` on real CUDA hardware.
   - Verify real routing specialization, Smooth BPB curves, and exact kill-and-resume recovery (`#431`).
3. **MVP Large A / v2 Multi-GPU Pretraining (`#430`, `#431`, `#432`, `#532`):**
   - Benchmark `SonicMoE` vs. `torch._grouped_mm` + `torchao` Hopper FP8 and validate resident-EP (`EP=4`/`EP=8`, no FSDP2 expert all-gather) on real A100/H100 hardware (`#532`).
   - 4×–8× A100/H100 (FSDP2 + resident EP + Polar Express Muon + MuonClip + Global-Batch / ID Balancing + WSD schedule) on `config/code-large-v2.yaml` (`32 top-4 + 1 shared`, `d_model=1536`, `28L`, `d_state=128` + Engram).
   - Run long-context length curriculum (2k → 8k → 32k → 64k+) and verify Hopper FP8 (`#240`, `#532`) equivalence on real sm_90 hardware.
   - Consolidate final portable `safetensors` weights (`#432`).

---

## Stage 4 — Post-Training: SFT, GSPO RLVR & DPO (Cloud CUDA)

**Goal:** Turn the pretrained base model into a high-reliability, tool-using TypeScript/coding agent.

1. **Multi-Turn Instruction & Repository Reasoning SFT (`#424`, `#433`):**
   - Chat-template adherence, tool-call schemas, FIM, and multi-file editing traces.
2. **Compiler & LSP-Guided GSPO RLVR (`#425`, `#434`, `#439`, `#533`):**
   - Run `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) + unit tests + mutation testing + blast-radius verifiers inside isolated containers (`src/runtime/sandbox.py`) strictly as **RLVR reward signals**, overlapped with GPU policy updates via a bounded async rollout/verifier queue + TIS and router-drift telemetry (`#533`).
   - Use **GSPO** + DAPO dynamic sampling with execution-gated static rewards.
3. **DPO / Rejection Fine-Tuning (`#435`):**
   - On-policy preference pairs for concise, accurate tool-use and safe abstention.

---

## Stage 5 — Parallel Track: Cross-Platform Rust Harness Pivot (`harness/`)

**Goal:** Ship a single native `gorgon` binary for **Linux, Windows, and macOS** with zero Python runtime dependency in the harness and zero live LSP coupling ([20-cross-platform-harness.md](design/20-cross-platform-harness.md)).

1. **Phase 4A — Stateful Model Server (`src/serve/server.py`):**
   - 5-endpoint HTTP/SSE + $O(1)$ SSM `snapshot`/`rewind` server over `ModelInterface` (`cuda_backend` and `mlx_backend`), verified against a **Quint** state-machine spec (`#485`).
2. **Phase 4B — Rust `gorgon-tools` + `gorgon-client`:**
   - Built-in native file/search/edit tools, Docker/Podman API + WASI sandbox drivers, SSE streaming + rewind client, and 3-OS CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) with **`cargo kani`** bounded model checking (`#485`).
3. **Phase 4C — Rust `gorgon-agent` & Cutover (`#427`, `#428`, `#429`):**
   - Port ReAct loop, compaction, planning, safety gates, and headless benchmark runner; retire `swift/Sources/GorgonLSP/` and Python `src/agent/` + `src/runtime/sandbox.py`.
4. **Phase 4D — Rust `gorgon-tok`:**
   - Port BPE + FIM/SPM packer to Rust, verify Linux/Windows/macOS byte-identity `cmp` parity, and retire `swift/Sources/GorgonTokenizer/`.

---

## Stage 6 — Full Model End-to-End Testing, Quantization & Release

**Goal:** Validate the real trained MVP model end-to-end through the Rust harness across all target platforms.

1. **Quantization & Speculative Decoding (`#438`, `#446`, `#462`):**
   - Apply **MambaQuant KLT + Smooth-Fused** or **Quamba2** offline rotations (forbidding plain Hadamard on Mamba-2) + expert-balanced MoE calibration for **W4+KV8** (keeping `dt`, `A_log`, `D`, `conv1d`, `h` in FP16/FP32) and verify `≤ 2%` BPB degradation + 32k–128k `code_needle.py` state-drift parity vs. FP16.
   - Measure real **Soft-MTP** speculative acceptance rate and speedup on code benchmarks (`#446`).
2. **Full Benchmark Battery (`#426`, `#428`, `#436`, `#437`):**
   - **Code quality:** EvalPlus (`HumanEval+`/`MBPP+`), HumanEval-TS, `Multi-SWE-bench` (TS subset via `Inspect AI` / `Harbor`), RepoBench, FIM, `code_recall.py`, `code_needle.py` (64k–256k), and autonomous multi-turn agent harness tasks.
   - **Local hardware win (`docs/benchmarks.md`):** Measure real tok/s, TTFT, and peak RAM across Linux CUDA, Windows CUDA/CPU, and MLX backends under both FP16/BF16 and W4+KV8.
3. **Cross-Platform Release Gate & Local/Post-MVP Serving (`#536`, [26-local-candle-serving-harness.md](design/26-local-candle-serving-harness.md)):**
   - Build headless Rust/Candle local model server (`harness/crates/gorgon-serve`) exposing Google GenAI (Antigravity/Gemini CLI first), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching, `EngramBlock`, and W4 MoE quantization.
   - Rust `gorgon` binary passes E2E agent smoke tests against the live stateful server on Linux, Windows, and macOS.
   - Evaluate post-MVP `llama.cpp` (GGUF with `--ctx-checkpoints`) and `vLLM v1` out-of-tree plugin paths for high-concurrency CUDA serving (`#536`).
