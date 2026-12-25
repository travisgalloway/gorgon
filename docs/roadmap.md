# Gorgon End-to-End Implementation Roadmap

This roadmap tracks the full lifecycle from **local development** through **local testing & ablations**, **cloud CUDA pretraining**, **RLVR/post-training**, **cross-platform Rust harness delivery**, and **full end-to-end model verification**.

```mermaid
flowchart LR
    S1["Stage 1-2: Local Dev & Gates<br/>P0/P1 + Wave 0 (#576) Shipped"] --> S3["Stage 3 (0.1.0, #573):<br/>Lean 30B Spot WSD<br/>-> 0.1.0-stable-27B & 0.1.0-base"]
    S3 --> S4["Stage 4 (0.1.0, #574):<br/>SFT -> DPO -> 3-Tier RLVR"]
    S4 --> S6["Stage 6 (0.1.0, #595/#438/#437/#436/#575):<br/>MTP Distill + Quant + Evals + gorgon-serve"]
    S3 -. "Branch from 0.1.0-base" .-> R2["0.1.1 Round-2 (#589-#592):<br/>OSI Open-Model Post-Train"]
    S3 -. "Resume from 0.1.0-stable-27B" .-> V02["0.2.0 (#577/#578/#588/#594/#536):<br/>65B+ Scale + Kernels + 2b MoE QAT"]
    S1 --> S5["Stage 5 (Shipped, #465-#468, #552):<br/>Rust Harness + gorgon-serve"]
    S5 --> S6
```

---

## Active Release Backlog & Execution Order (`0.1.0` → `0.1.1` → `0.2.0`)

Single prioritized view of all **19 open GitHub issues** (as of 2026-12-25), separated into **Ready Now (Local / $0 GPU)** vs. **Blocked on Cloud CUDA / Upstream** so work can be picked up immediately in dependency order.

> **Config convention:** [`config/code-large-v2.yaml`](../config/code-large-v2.yaml) is the base paired `[Mixer + MoE]` architecture template; [`config/gorgon-0.1.0.yaml`](../config/gorgon-0.1.0.yaml) is the frozen Stage 3 `0.1.0` `30B` production run config (`use_block_attn_res: true`, `seq_len: 8192`, `fused_cross_entropy: true`, `torch_compile_regional: true`, `pre_decay_snapshot_tag: "0.1.0-stable-27B"`).

### 1. `0.1.0` — First Hardware-Verified E2E Release (9 open issues; 1 legacy overlap)

| Order | Issue | Priority | Ready Now? | Scope | Blockers |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **1a** | `#587` | `P1` | **Yes (Local / $0)** | Migrate `scripts/cloud_pod.py` from retired RunPod REST v1 / legacy GraphQL to REST API v2 (`api.runpod.io/v2`) | None (de-risks `#573`/`#574` pod ops) |
| **1b** | `#593` | `P1` | **Yes (Local / $0)** | `reasoning_effort` budgets, automatic `</think>` wrap-up, streaming thinking-loop breaker, and `--mtp-max-ctx` in `gorgon-serve` / `gorgon-agent` | None |
| **1c** | `#595` | `P1` | **Partial (Local code / smoke)** | Post-RLVR on-policy self-distillation of `Soft-MTP` draft head (build collector & frozen-trunk trainer locally on `code-small-moe.yaml`) | Real-weight run blocked on `#574` |
| **2** | `#573` | `P0` | No (Cloud CUDA) | Stage 3 lean `30B` WSD pretraining (`config/gorgon-0.1.0.yaml`) on Spot `8× H100`; publish `0.1.0-stable-27B` & `0.1.0-base` to R2 | `needs CUDA host` (`#576`, `#570`, `#532` closed) |
| **3** | `#574` | `P0` | No (Cloud CUDA) | Stage 4 cost-optimized post-training (`SFT → pre-RLVR DPO → 3-tier decoupled-CPU RLVR`); publish `0.1.0` weights to R2 | `#573`, `needs CUDA host` (`#576`, `#571`, `#572` closed) |
| **4** | `#438` | `P0` | No (Cloud CUDA) | W4A16+KV8 KLT/Smooth-Fused/Quamba2 quantization (+ INT8 Engram) and `gorgon-serve` speculative-decode verification (2-bit QAT deferred to `#594`) | `#574` (and `#595` for final MTP speed), `needs CUDA host` |
| **5a** | `#437` | `P0` | No (Weights + CUDA) | Candle `gorgon-serve` Apple Silicon Metal (`>= 80–120 tok/s`) & Linux CUDA throughput/RAM profiling | `#574`, `#438`, `needs CUDA host` |
| **5b** | `#436` | `P0` | No (Weights) | Full coding benchmark battery (`EvalPlus`, `HumanEval-TS`, `Multi-SWE-bench`, `RepoBench`, `code_needle`); subsumes legacy `#428` | `#574`, `#438` |
| **6** | `#575` | `P0` | No (Release Gate) | Load quantized `0.1.0` weights into `gorgon-serve`, pass live 3-protocol + `gorgon` harness E2E smoke tests, tag `v0.1.0` | `#436`, `#437`, `#438` |
| *—* | `#428` | *Legacy* | *Triage* | Baseline agent benchmarking on HumanEval-TS & RepoBench — **overlaps `#436`** (candidate to close as superseded) | Superseded by `#436` |

### 2. `0.1.1` — Round-2 Open-Model-Augmented Post-Training (4 open issues)

| Order | Issue | Priority | Ready Now? | Scope | Blockers |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **1a** | `#589` | `P1` | **Yes (Local / $0)** | Upgrade OpenRouter teacher pipeline: OSI allowlist (`qwen3.5-35b-a3b`, `glm-4.5-air`), difficulty-scaled `reasoning` caps, `session_id` cache affinity, Round-1 failure seeds | None (live seeds wait on `#574` logs) |
| **1b** | `#590` | `P1` | **Yes (Local / $0)** | On-policy minimal-edit pre-RLVR DPO repair pairs (`DPO-F+`/`SimPO`), sandbox-verified F2P RLVR tasks/tests, and `RaR` checklist rubrics | None (live repairs wait on `#574` logs) |
| **1c** | `#591` | `P1` | **Yes (Local / $0)** | Text-privileged OPSD/SDPO reverse-KL hints, LUFFY mixed-policy GSPO, and ThinkPrune length regularization (with `code-small-moe.yaml` gate) | None |
| **2** | `#592` | `P1` | No (Cloud CUDA) | Execute Round-2 post-training cleanly from frozen **`0.1.0-base`**, A/B verify vs. `0.1.0`, publish `0.1.1` weights | `#574`, `#589`, `#590`, `#591`, `needs CUDA host` |

### 3. `0.2.0` — `65B+` Continuation, Capacity Scaling & Serving Performance (5 open issues)

| Order | Issue | Priority | Ready Now? | Scope | Blockers |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **1a** | `#588` | `P2` | **Yes (Local / $0)** | Corpus classifier pruning, BFD packing + `AttentionBlock` varlen `seg_ids`, and AST-FIM fallback audit *(note: item 4 3D MoE weights largely shipped on `HEAD`)* | None |
| **1b** | `#594` | `P2` | **Yes (Local / $0)** | Config-gated annealing-phase aligned 2-bit QAT for cold routed MoE experts, `gorgon-serve` 2-bit loader, and optional zstd/entropy-coded weight transport | Real `0.2.0` weights deferred to `#577` |
| **2** | `#577` | `P2` | No (Cloud CUDA) | Resume from `0.1.0-stable-27B` (`#573`) to `65B+` tokens and promote winning capacity flags (`LatentMoE 64 top-8`, `20% INT8 Engram`, `Rho-1/ESLM`) | `#573`, `needs CUDA host` |
| **3a** | `#578` | `P2` | No (Post-`0.1.0`) | Hand-tuned fused Metal/CUDA Mamba-2 scan and W4A16 MoE kernels in Candle `gorgon-serve` (`>= 250 tok/s` target) | `#437`, `#575` |
| **3b** | `#536` | `P2` | No (Post-`0.1.0`) | Evaluate `vLLM v1` / `SGLang` high-concurrency CUDA and optional `llama.cpp` (GGUF) export paths | `#574`, `#575` |

---

## Stage 1 — Local Development (Zero GPU Cost)

**Goal:** Eliminate cloud durability/security bugs and implement all P0/P1 & `0.1.0+` architecture/training upgrades cleanly behind config flags.

1. **Pre-Cloud Audit Blockers *(shipped, `#440`–`#445`)*:**
   - Atomic R2 upload ordering so `LATEST` is never published before checkpoint slot files (`#440`).
   - Idempotent RunPod launch + parameterized GraphQL variables (`#441`, `#442`).
   - Break `src/train/verifiers.py` import cycle (`#444`) and register 6 missing portable modules in `PORTABLE_MODULES` (`#445`).
   - Benchmark `src/model/metal_kernels.py` on Apple Silicon and keep or drop it (`#443`).
2. **P0 Training, MoE, Optimizer, Architecture & RLVR Upgrades *(shipped, `#487`–`#491`)* ([21-p0-p1-training-and-quantization-upgrades.md](design/21-p0-p1-training-and-quantization-upgrades.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)):**
   - **Polar Express + MuonClip (`QK-clip`) + Mamba `in_proj`/`x_proj` Exclusion (`#487`)** in `src/model/cuda_muon.py` and `src/model/blocks.py` (`muon_rms_scale: true`, `qk_clip_threshold: 100.0`).
   - **Global-Batch + ID Balancing (`arXiv:2609.39137`) + `gamma -> 0` Anneal + `1e-4` Seq Aux Loss (`#491`)** in `src/train/moe_balance.py`.
   - **Paired `[Mixer + MoE]` Backbone (`d_model=1536`, `28L`, `d_state=128`, `32 top-4`) + SDPA Output Gating & QK-Norm (`#489`)** across MLX and CUDA.
   - **GSPO (`3e-4–4e-4` clip) / SAPO + Rollout Routing Replay (R3) + FP32 Routers + DAPO + Read-Only Test Mounts (`#488`)** in `src/train/grpo.py` and `src/runtime/sandbox.py`.
   - **Tree-sitter AST-FIM + 3-Stage WSD Mid-Training & Annealing Checkpoint Soup (`#490`)** in corpus packing & training scripts.
3. **P1 Architecture, Kernel & Ecosystem Upgrades *(shipped, `#461`, `#463`, `#531`, `#534`, `#535`)* ([25-training-and-serving-frameworks-audit.md](design/25-training-and-serving-frameworks-audit.md)):**
   - **Engram Conditional Memory** (`use_engram: false` default) in `blocks.py`, `mlx_backend.py`, `cuda_backend.py` ([19-engram-conditional-memory.md](design/19-engram-conditional-memory.md)).
   - **Soft-MTP** KL gradient recovery for sequential MTP heads.
   - **CUDA & MLX Kernel Adoptions (`#531`, `#535`):** Adopt `fla-org/flash-linear-attention` Triton GDN/Mamba-2 + `cu_seqlens` kernels behind `src/model/cuda_backend.py` (`#531`), and adopt `mlx-lm` `SwitchGLU` / GDN Metal kernel patterns in `src/model/mlx_backend.py` (`#535`).
   - **Experiment Tracking & Spot Failover (`#534`):** Add local-first `Trackio` SQLite/Parquet tracking in `src/train/logging.py` and an optional `SkyPilot` Managed Jobs spot failover recipe for R2 + RunPod.
4. **Config-Gated `0.1.0+` Capacity & Low-Param Scaling Candidates *(shipped behind flags, `#547`–`#550`)* ([27-capacity-and-small-model-scaling.md](design/27-capacity-and-small-model-scaling.md)):**
   - **Block Attention Residuals (`Block AttnRes`, `#547`, `arXiv:2603.15031`):** Config-gated (`use_block_attn_res: false`, `attn_res_block_size: 4`) inter-layer residual bank (~43K params across 28L, `< 2%` inference overhead) across MLX and CUDA.
   - **Stable LatentMoE (`moe_latent_dim: null`, `#548`, `arXiv:2601.18089`):** Config-gated $d \to d/2$ routed-expert latent projection + aggregate-latent RMSNorm for small-rung `64 top-8` vs `32 top-4` evaluation.
   - **Selective Token Loss (`Rho-1` / online `ESLM`, `#549`, `arXiv:2404.07965`):** Portable token-loss mask hook in `src/train/loop.py` to concentrate pretraining budgets (`30B` `0.1.0` / `65B+` `0.2.0`) on high-excess-loss tokens.

---

## Stage 2 — Local Testing & Small-Rung Ablations (CPU Torch / MLX)

**Goal:** Prove numerical parity, zero regressions, and empirical BPB/recall wins on small configs *before* spending cloud GPU budget.

1. **Conformance, Autograd & Scaling Verification Gates ([23-model-verification-strategy.md](design/23-model-verification-strategy.md)):**
   - `pytest tests/test_import_guard.py` (portable seam intact).
   - `GORGON_REQUIRE_BOTH_BACKENDS=1 pytest tests/test_backend_parity.py` (fp32 `~1e-4` rel across MLX and CPU torch).
   - `scripts/smoke_test.py` (dense + MoE exact checkpoint resume + eval).
   - Engram & Option C `forward == step` and `reset_mask` document-boundary parity tests.
   - **Verification backlog (`#480`–`#484`):** FSDP2 & EP backward/loss parity (`#480`), backward Jacobian causality & `grad_checkpoint` / CUDA↔MLX `p.grad` parity (`#481`, shipped), `jaxtyping` + Hypothesis config/unaligned-`seg_ids`/`uint64` + shared Python↔Swift tolerance schema (`#482`, shipped), step-0 init health + $\mu$P coordinate check + overfit-one-batch gate (`#483`, shipped), and Option C GDN-2 Parity/ModArith/$S_5$ state-tracking + $16\times$-context state-norm & scalar stability audit (`#484`, shipped — see `docs/benchmarks.md` & `scripts/eval_state_tracking.py`).
2. **Small-Rung Empirical Ablations (`config/code-small-dense.yaml` / `config/code-small-moe.yaml` / paired `[Mixer + MoE]`):**
   - **Engram A/B (`6% → ~20%` sparse share, `#550`, [design/27](design/27-capacity-and-small-model-scaling.md)):** Verify held-out code BPB + `src/eval/code_recall.py` win with `< 2%` local decode regression across `[2, 14]` placement and scaled `engram_table_size` (`~20%` sparse share, INT8 serving).
   - **Backbone & Shape Ablation *(shipped, `#489` — froze `config/code-large-v2.yaml` baseline)* ([22-gdn2-phase-hybrid.md](design/22-gdn2-phase-hybrid.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)):** Matched-budget A/B test of from-scratch **paired Mamba-2 (`d_state=128`, 6:1 Gated GQA)** vs. **paired Phase-Rotated GDN-2 (3:1 Gated GQA)** vs. Drop-Upcycled (`r=0.5`) `768/56L` on `code_needle.py`, `code_recall.py`, val BPB, and MLX tok/s.
   - **`0.1.0+` Capacity & Efficiency Gates *(shipped, `#547`–`#550`)* ([27-capacity-and-small-model-scaling.md](design/27-capacity-and-small-model-scaling.md)):** Run matched-budget A/B checks for (1) **Block AttnRes** (`#547`) vs standard PreNorm residuals, (2) **Stable LatentMoE** (`#548`, `d → d/2`, `64 top-8`, aggregate RMSNorm) vs `32 top-4` on val BPB, `code_recall`, and Apple Silicon Metal `M=1` tok/s, and (3) **Rho-1 / ESLM** (`#549`) token-loss masking stability with Muon + ID Balancing. Promote at most 1–2 empirically verified low-risk flags for `0.1.0` (deferring the rest to `0.2.0` `#577`).
   - **Muon `out_proj`-only & ID Balancing A/B (`#487`, `#491`):** Verify lower val BPB excluding Mamba `in_proj`/`x_proj` from Muon and zero routing oscillation on first MoE layer.

---

## Stage 3 — Cloud Corpus Scaling & CUDA Pretraining (RunPod / Multi-GPU, Wave 0, `#570`, `#573`)

**Goal:** Produce real, durable, hardware-verified `0.1.0` base weights on RunPod (offloading heavy compute to GPU pods via `scripts/cloud_pod.py` with `volumeMountPath=/workspace`, split `R2_*`/`AWS_*` credentials, and **in-pod self-termination** of idle/completed/failed pods).

0. **Wave 0 Pre-Flight Gate *(shipped, `#576`, Local, $0 GPU Cost)*; RunPod REST v2 Ops Prereq (`#587`, Open):**
   - Shipped spot-training resilience (`SIGTERM` flush, 15–20 min atomic cadence, ephemeral NVMe R2 streaming, elastic `8× ↔ 4×` shard cursor, pre-baked spot image), Fused Linear Cross-Entropy, regional `torch.compile`, `2k → 4k → 8k` warmup, `GRESO`/`AR3PO` + `Dr. GRPO`, `--only-sources` R2 delta merge, frozen `config/gorgon-0.1.0.yaml` (`30B` WSD + `Block AttnRes`), and synthetic E2E Candle smoke test (`#576`).
   - Open local ops prereq (`#587`): migrate `scripts/cloud_pod.py` from retired RunPod REST v1 / legacy GraphQL to REST API v2 (`api.runpod.io/v2`).
1. **Full Corpus Packing & Incremental Delta to R2 *(shipped, `DATA-7`, `#543`–`#546`, `#569`, `#570`)*:**
   - `#545`/`#546` *(shipped)*: Frozen `49,152`-vocab HF tokenizer (`s3://gorgon-training/tokenizer/`) and `62.93B` packed AST-FIM `uint16` WSD tokens (`54.56B` Stage A + `8.37B` Stage B across `stage1-8k`/`stage2-32k`/`stage3-64k` + `data/val/`).
   - `#570` *(shipped)*: Incremental `--only-sources` delta extraction, hygiene filtering (`is_permissive_spdx()`), and AST-FIM packing for `#569` additions (`stack-github-issues`, `finepdfs-edu`, `commitpackft`) merged atomically into R2.
2. **POC Sanity & Lean `30B` `0.1.0` Spot Pretraining (`#532` code shipped / CUDA Waves 1–4 landed; `#573` open):**
   - `#532` *(code shipped)* + CUDA throughput Waves 1–4 (`_Fused3DExperts`, persistent Triton grouped-GEMM, Hopper FP8 `torch._scaled_grouped_mm`, op-level SAC): confirm Wave 2 GPU numbers before full spend.
   - `#573` *(open, P0, needs CUDA host)*: Execute **lean `30B` WSD** (`config/gorgon-0.1.0.yaml`: `23.4B` `8k` stable + `3.6B` `32k` mid-train → snapshot `0.1.0-stable-27B` for `0.2.0` `#577` → `3.0B` `64k` anneal) on **Spot `8× H100` (SM90 FP8 + SkyPilot)**, publishing consolidated `0.1.0-base` `safetensors` to R2.

---

## Stage 4 — Post-Training: Cheap SFT/DPO → Decoupled-CPU 3-Tier Staged RLVR (Spot CUDA, `#571`, `#572`, `#574`)

**Goal:** Turn the pretrained `0.1.0` base weights into a high-reliability, tool-using coding agent at minimal cloud cost via tiered GPUs, decoupled CPU verifiers, and in-pod self-termination.

1. **Expanded Clean-License SFT/DPO & RLVR Data Materialization *(shipped, `#571`, `#572`)*:**
   - Materialized tokenized SFT (`oasst2`, `aya_dataset`, `taco_sft`) and DPO (`oasst2`, `helpsteer2`) deltas (`#571`) plus sandbox-verified, eval-decontaminated multilingual/CLI RLVR prompt sets (`SWE-rebench-V2`, `Multi-SWE-RL`, `SWE-Gym`, procedural `SWE-smith`, `commit0`, `UltraTerminal`) (`#572`).
2. **Execute Cost-Optimized Post-Training Pipeline (`#574` — No Offline DPO After RLVR):**
   - **4.1 Multi-Turn & Dual-Mode SFT (`scripts/mvp_sft.py`, cheap `L40S` / `1× A100`):** Establish ChatML, FIM direct, `<think>` reasoning, and tool/MCP/skills formatting.
   - **4.2 Optional Lightweight DPO (`scripts/mvp_dpo.py`, cheap `L40S` — strictly *before* RLVR):** Apply clean-license preference alignment (`oasst1`/`oasst2`, `helpsteer2`) for tone and safe abstention *before* RLVR (avoiding offline DPO after RLVR, which degrades coding `pass@1`).
   - **4.3 3-Tier Staged GSPO + R3 + AZR/SDPO RLVR (`scripts/mvp_rlvr.py`, `scripts/azr_sdpo.py`):** Run Docker/LSP verifiers (`src/lsp/`, `src/runtime/sandbox.py` read-only mounts + AST/`tsc` pre-filter + `OverlayFS` warm container pools) on a **separate cheap high-CPU pod/local worker** via the async queue (`#533`), while **Spot `1×–2× H100` or `2×–4× L40S/A100`** run `GRESO`/`AR3PO` adaptive rollouts + `Dr. GRPO` length-unbiased loss (`2k → 4k → 8k → 16k` cap) through (a) fast unit-test code/math + `AZR` warm-up → (b) procedural single-file/CLI (`SWE-smith` procedural, `UltraTerminal`) → (c) multi-file Docker repos (`SWE-rebench-V2`, `Multi-SWE-RL`, `SWE-Gym`, `Commit0`), publishing final `0.1.0` `safetensors` to `s3://gorgon-training/checkpoints/0.1.0/`.
3. **Round-2 Open-Model-Augmented Post-Training (`0.1.1`, `#589`–`#592` — Branched Strictly from Frozen `0.1.0-base`):**
   - Upgrade `src/data/synthetic_sft.py` with verified OSI-permissive OpenRouter teachers (`qwen/qwen3.5-35b-a3b`, `z-ai/glm-4.5-air`; blocking Modified-MIT & proprietary models), difficulty-scaled `reasoning` caps, `session_id` cache affinity, and Round-1 failure seeds (`#589`).
   - Build on-policy minimal-edit pre-RLVR DPO repair pairs (`DPO-F+`/`SimPO`), sandbox-verified Fail-to-Pass RLVR bug-injection/test-suite augmentations, and `RaR` checklist rubrics (`#590`).
   - Add text-privileged OPSD/SDPO reverse-KL hints, LUFFY mixed-policy GSPO, and ThinkPrune length regularization (`#591`), then execute Round-2 cleanly from frozen `0.1.0-base` and publish A/B-verified `0.1.1` weights (`#592`).

---

## Stage 5 — Parallel Track: Cross-Platform Rust Harness Pivot (`harness/`) *(Phases 1–4 Shipped, `#465`–`#468`)*

**Goal:** Ship a single native `gorgon` binary for **Linux, Windows, and macOS** with zero Python runtime dependency in the harness and zero live LSP coupling ([20-cross-platform-harness.md](design/20-cross-platform-harness.md)).

1. **Phase 4A *(shipped, `#465`, `#485`)* — Stateful Model Server (`src/serve/server.py`):**
   - 5-endpoint HTTP/SSE + $O(1)$ SSM `snapshot`/`rewind` server over `ModelInterface` (`cuda_backend` and `mlx_backend`), verified against a **Quint** state-machine spec (`#485`).
2. **Phase 4B *(shipped, `#466`, `#485`)* — Rust `gorgon-tools` + `gorgon-client`:**
   - Built-in native file/search/edit tools, Docker/Podman API + WASI sandbox drivers, SSE streaming + rewind client, and 3-OS CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) with **`cargo kani`** bounded model checking (`#485`).
3. **Phase 4C *(shipped, `#467`)* — Rust `gorgon-agent` & Cutover (`#427`, `#429`):**
   - Ported ReAct loop, compaction, planning, safety gates, and headless benchmark runner; retired `swift/Sources/GorgonLSP/` and Python `src/agent/` (retaining `src/runtime/sandbox.py` strictly for Python RLVR verifiers).
4. **Phase 4D *(shipped, `#468`)* — Rust `gorgon-tok`:**
   - Ported BPE + FIM/SPM packer to Rust, verified Linux/Windows/macOS byte-identity `cmp` parity, and retired `swift/Sources/GorgonTokenizer/` (`#543` migrates its output format to standard HF `tokenizer.json`).

---

## Stage 6 — Full Model End-to-End Testing, Quantization & Release (`0.1.0` Gate)

**Goal:** Validate the real trained Gorgon `0.1.0` model end-to-end through the **Rust/Candle harness** (`gorgon-serve` + `gorgon`) across all target platforms. Passing this release gate marks **`0.1.0`** under [Semantic Versioning](../CHANGELOG.md) in lockstep across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.

1. **Quantization, Compression & Speculative Decoding (`#438`, `#446`, `#462`, [design/27](design/27-capacity-and-small-model-scaling.md)):**
   - Apply **MambaQuant KLT + Smooth-Fused** or **Quamba2** offline rotations (forbidding plain Hadamard on Mamba-2) + expert-balanced MoE calibration for **W4+KV8** (keeping `dt`, `A_log`, `D`, `conv1d`, `h` in FP16/FP32) and verify `≤ 2%` BPB degradation + 32k–128k `code_needle.py` state-drift parity vs. FP16; if uniform `W4A16` exceeds `2%` BPB loss on `1.14B`-active `0.1.0`, fall back to **`W8A16` Mamba-2/GQA trunk + `W4A16` routed MoE experts**.
   - For tighter edge tiers (`0.2.0+`, `#594`), optionally apply **annealing-phase aligned 2-bit QAT** on cold routed MoE experts (`BitsMoE`/`PMQ`, avoiding unaligned 3-bit on Metal) with optional entropy-coded/zstd weight transport, or **REAP** router-weighted expert pruning (`arXiv:2510.13999`; never expert merging).
   - Run post-RLVR on-policy self-distillation (`50M–150M` self-generated `<think>` + code-edit + tool-call tokens, frozen trunk) on the `Soft-MTP` draft head (`#595`) and measure real acceptance rate and speedup on code benchmarks (`#446`).
2. **Full Benchmark Battery & Candle Throughput Profiling (`#426`, `#436`, `#437`; `#428` legacy overlap; `#578` `0.2.0`):**
   - **Code quality (`#436`):** EvalPlus (`HumanEval+`/`MBPP+`), HumanEval-TS, `Multi-SWE-bench` (TS subset via `Inspect AI` / `Harbor`), RepoBench, FIM, `code_recall.py`, `code_needle.py` (64k–256k), and autonomous multi-turn agent harness tasks.
   - **Candle local hardware profiling (`#437`, `docs/benchmarks.md`):** Measure real tok/s (`>= 80–120 tok/s` `0.1.0` baseline on M1 Pro Metal; `>= 250 tok/s` `0.2.0` stretch via custom fused Metal/CUDA kernels in `#578`), TTFT, prefix-cache hits, and peak RAM in pure Rust/Candle `gorgon-serve` across Apple Silicon (Metal) and Linux CUDA under FP16/BF16 and W4+KV8.
3. **Cross-Platform `0.1.0` Release Gate & Post-`0.1.0` Serving (`#552` shipped; `#593` open local; `#575` open gate; `#536`/`#578` `0.2.0`):**
   - Package quantized `0.1.0` weights into `harness/crates/gorgon-serve` (`#552` shipped; `#575` release gate) exposing Google GenAI (Antigravity/Gemini CLI), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching, INT8 `EngramBlock`, `Block AttnRes`, and W4 MoE quantization (no NVMe MoE expert streaming; legacy `swift/engine/` superseded), plus local-ready `#593` (`reasoning_effort` budgets + automatic `</think>` wrap-up + thinking-loop circuit breaker + `--mtp-max-ctx` cutoff).
   - Native `gorgon` Rust harness (`S*` execution-grounded selection + `MODEL-11` critic, `#553`) passes live E2E coding tasks against `gorgon-serve` on macOS, Linux, and Windows (`#575`).
   - Evaluate post-`0.1.0` `llama.cpp` (GGUF) and `vLLM v1` / `SGLang` high-concurrency CUDA serving paths (`#536`).

---

## Per-Phase Go / No-Go Validation Gates (`0.1.0`)

Every wave must pass its numeric validation gate before advancing to the next spend tier:

| Phase | Key Parameters to Validate | Pass Gate |
|---|---|---|
| **Wave 0 (`#576`)** | Fused CE (`Liger`/`CCE`) fp32 parity; elastic `8× ↔ 4×` resume cursor; synthetic `train → quantize → gorgon-serve → gorgon` logits; `SIGTERM` + `EXIT` pod teardown | `<= 1e-4` rel fp32; `0` dup tokens; `0` missing keys; pod state `TERMINATED` |
| **Wave 1 (`#570–#572`)** | `.bin`/`.bounds`/`.domains` alignment + SHA-256 + `zero_overlap_verified`; `30B` domain mix balance; `OverlayFS` sandbox reset latency | `100%` aligned & `0` canary hits; `±2%` mix; `< 50 ms` reset, flaky tasks quarantined |
| **Wave 2 (`#532`)** | BF16/FP8 MFU & tok/s/GPU; peak HBM at `8k`/`64k`; 50-step stability; regional `torch.compile` cold start | `>= 38–45%` BF16 MFU; FP8 tok/s `>= 1.35×` BF16; `< 72 GB` / 80GB H100; `0` NaNs; `< 90s` to step 1 |
| **Wave 3a (`#573`)** | First-500-step BPB slope & grad norm; MoE load `max/mean` & dead experts; Mamba-2 state norm across `8k → 32k → 64k`; base `#426`/`#446` gate | Monotonic BPB drop; `max/mean <= 1.25` & `0` dead experts; bounded state norm; `>= 40%` MTP accept |
| **Wave 3b (`#574`)** | Post-SFT/pre-RLVR DPO tool JSON validity & `pass@1`; `GRESO`/`AR3PO` informative-group `%`, `Dr. GRPO` CoT length, `R3` KL; GPU verifier wait `%`; per-tier `pass@1` delta | `>= 98%` valid tool JSON & `0` DPO `pass@1` drop; `> 80%` informative groups, bounded CoT, KL `< 0.05`; `< 10%` GPU wait; positive `pass@1` per tier |
| **Wave 5 (`#438`, `#437`, `#575`)** | W4A16 vs FP16 BPB & `32k–128k` `code_needle.py` (fallback to `W8A16` trunk / `W4A16` experts if `> 2%`); Candle `gorgon-serve` fp32 parity, M1 Pro `tok/s`, peak RAM; live `gorgon` E2E | `<= 2%` BPB loss; `<= 1e-4` fp32 rel, `>= 80–120 tok/s`, `<= 4.5 GB` RAM; `100%` E2E smoke pass across GenAI/Anthropic/OpenAI |
