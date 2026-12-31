# Gorgon End-to-End Implementation Roadmap

This roadmap tracks the full lifecycle from **local development** through **local testing and ablations**, **cloud CUDA pretraining**, **RLVR and post-training**, **cross-platform Rust harness delivery**, and **full end-to-end model verification**.

```mermaid
flowchart LR
    S1["Stage 1: Local Dev<br/>P0/P1 (Shipped) + 0.1.0+ Flags"] --> S2["Stage 2: Local Testing<br/>Parity + Small-Rung Gates"]
    S2 --> S3["Stage 3: Cloud Corpus & Train<br/>30B 0.1.0 (65B+ 0.4.0) Spot FSDP2"]
    S3 --> S4["Stage 4: Post-Training<br/>SFT + GSPO/AZR RLVR + DPO"]
    S4 --> S6["Stage 6: Full Model Test<br/>Quant + Benchmarks + gorgon-serve"]
    S1 --> S5["Stage 5 (Parallel, Shipped):<br/>Rust Harness + Stateful Server"]
    S5 --> S6
```

---

## Stage 1. Local Development (Zero GPU Cost)

**Goal.** Eliminate cloud durability and security bugs and implement all P0/P1 and `0.1.0+` architecture and training upgrades behind config flags.

1. **Pre-Cloud Audit Blockers *(shipped, `#440`–`#445`)*.**
   - Atomic R2 upload ordering ensures `LATEST` is never published before checkpoint slot files (`#440`).
   - Idempotent RunPod launch uses parameterized GraphQL variables (`#441`, `#442`).
   - Broke the `src/train/verifiers.py` import cycle (`#444`) and registered 6 missing portable modules in `PORTABLE_MODULES` (`#445`).
   - Benchmarked `src/model/metal_kernels.py` on Apple Silicon to decide whether to keep or drop it (`#443`).
2. **P0 Training, MoE, Optimizer, Architecture and RLVR Upgrades *(shipped, `#487`–`#491`)* ([21-p0-p1-training-and-quantization-upgrades.md](design/21-p0-p1-training-and-quantization-upgrades.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)).**
   - **Polar Express, MuonClip (`QK-clip`), and Mamba `in_proj`/`x_proj` Exclusion (`#487`)** in `src/model/cuda_muon.py` and `src/model/blocks.py` (`muon_rms_scale: true`, `qk_clip_threshold: 100.0`).
   - **Global-Batch and ID Balancing (`arXiv:2609.39137`), `gamma -> 0` Anneal, and `1e-4` Seq Aux Loss (`#491`)** in `src/train/moe_balance.py`.
   - **Paired `[Mixer + MoE]` v2 Backbone (`d_model=1536`, `28L`, `d_state=128`, `32 top-4`) with SDPA Output Gating and QK-Norm (`#489`)** across MLX and CUDA.
   - **GSPO (`3e-4–4e-4` clip) / SAPO, Rollout Routing Replay (R3), FP32 Routers, DAPO, and Read-Only Test Mounts (`#488`)** in `src/train/grpo.py` and `src/runtime/sandbox.py`.
   - **Tree-sitter AST-FIM, 3-Stage WSD Mid-Training, and Annealing Checkpoint Soup (`#490`)** in corpus packing and training scripts.
3. **P1 Architecture, Kernel and Ecosystem Upgrades *(shipped, `#461`, `#463`, `#531`, `#534`, `#535`)* ([25-training-and-serving-frameworks-audit.md](design/25-training-and-serving-frameworks-audit.md)).**
   - **Engram Conditional Memory** (`use_engram: false` default) in `blocks.py`, `mlx_backend.py`, and `cuda_backend.py` ([19-engram-conditional-memory.md](design/19-engram-conditional-memory.md)).
   - **Soft-MTP** KL gradient recovery for sequential MTP heads.
   - **CUDA and MLX Kernel Adoptions (`#531`, `#535`).** Adopted `fla-org/flash-linear-attention` Triton GDN/Mamba-2 and `cu_seqlens` kernels behind `src/model/cuda_backend.py` (`#531`). Adopted `mlx-lm` `SwitchGLU` and GDN Metal kernel patterns in `src/model/mlx_backend.py` (`#535`).
   - **Experiment Tracking and Spot Failover (`#534`).** Added local-first `Trackio` SQLite/Parquet tracking in `src/train/logging.py` and an optional `SkyPilot` Managed Jobs spot failover recipe for R2 and RunPod.
4. **Config-Gated `0.1.0+` Capacity and Low-Param Scaling Candidates *(shipped behind flags, `#547`–`#550`)* ([27-capacity-and-small-model-scaling.md](design/27-capacity-and-small-model-scaling.md)).**
   - **Block Attention Residuals (`Block AttnRes`, `#547`, `arXiv:2603.15031`).** Config-gated (`use_block_attn_res: false`, `attn_res_block_size: 4`) inter-layer residual bank (~43K params across 28L, `< 2%` inference overhead) across MLX and CUDA.
   - **Stable LatentMoE (`moe_latent_dim: null`, `#548`, `arXiv:2601.18089`).** Config-gated $d \to d/2$ routed-expert latent projection and aggregate-latent RMSNorm for small-rung `64 top-8` vs `32 top-4` evaluation.
   - **Selective Token Loss (`Rho-1` / online `ESLM`, `#549`, `arXiv:2404.07965`).** Portable token-loss mask hook in `src/train/loop.py` to concentrate the 50B–70B budget on high-excess-loss tokens.

---

## Stage 2. Local Testing and Small-Rung Ablations (CPU Torch / MLX)

**Goal.** Prove numerical parity, zero regressions, and empirical BPB/recall gains on small configs before spending cloud GPU budget.

1. **Conformance, Autograd and Scaling Verification Gates ([23-model-verification-strategy.md](design/23-model-verification-strategy.md)).**
   - `pytest tests/test_import_guard.py` (portable seam intact).
   - `GORGON_REQUIRE_BOTH_BACKENDS=1 pytest tests/test_backend_parity.py` (fp32 `~1e-4` rel across MLX and CPU torch).
   - `scripts/smoke_test.py` (dense and MoE exact checkpoint resume plus eval).
   - Engram and Option C `forward == step` and `reset_mask` document-boundary parity tests.
   - **Verification backlog (`#480`–`#484`).** FSDP2 and EP backward/loss parity (`#480`); backward Jacobian causality and `grad_checkpoint` / CUDA↔MLX `p.grad` parity (`#481`, shipped); `jaxtyping` plus Hypothesis config/unaligned-`seg_ids`/`uint64` and shared Python↔Swift tolerance schema (`#482`, shipped); step-0 init health, $\mu$P coordinate check, and overfit-one-batch gate (`#483`, shipped); and Option C GDN-2 Parity/ModArith/$S_5$ state-tracking plus $16\times$-context state-norm and scalar stability audit (`#484`, shipped; see `docs/benchmarks.md` and `scripts/eval_state_tracking.py`).
2. **Small-Rung Empirical Ablations (`config/code-small-dense.yaml` / `config/code-small-moe.yaml` / v2 paired).**
   - **Engram A/B (`6% → ~20%` sparse share, `#550`, [design/27](design/27-capacity-and-small-model-scaling.md)).** Verify held-out code BPB and `src/eval/code_recall.py` gains with `< 2%` local decode regression across `[2, 14]` placement and scaled `engram_table_size` (`~20%` sparse share, INT8 serving).
   - **Backbone and Shape Ablation *(shipped, `#489`, froze `config/code-large-v2.yaml` baseline)* ([22-gdn2-phase-hybrid.md](design/22-gdn2-phase-hybrid.md), [24-architecture-research-review.md](design/24-architecture-research-review.md)).** Matched-budget A/B test of from-scratch **paired Mamba-2 (`d_state=128`, 6:1 Gated GQA)** vs. **paired Phase-Rotated GDN-2 (3:1 Gated GQA)** vs. Drop-Upcycled (`r=0.5`) `768/56L` on `code_needle.py`, `code_recall.py`, val BPB, and MLX tok/s.
   - **`0.1.0+` Capacity and Efficiency Gates *(shipped, `#547`–`#550`)* ([27-capacity-and-small-model-scaling.md](design/27-capacity-and-small-model-scaling.md)).** Matched-budget A/B checks cover (1) **Block AttnRes** (`#547`) vs standard PreNorm residuals, (2) **Stable LatentMoE** (`#548`, `d → d/2`, `64 top-8`, aggregate RMSNorm) vs `32 top-4` on val BPB, `code_recall`, and Apple Silicon Metal `M=1` tok/s, and (3) **Rho-1 / ESLM** (`#549`) token-loss masking stability with Muon and ID Balancing. Promote at most 1–2 empirically verified low-risk flags for `0.1.0`, reserving `Rho-1`/`ESLM` for `0.4.0` WSD continuation (`#577`) and architecture-breaking `LatentMoE`/`20%` Engram for `0.5.0` (`#605`).
   - **Muon `out_proj`-only and ID Balancing A/B (`#487`, `#491`).** Verify lower val BPB when excluding Mamba `in_proj`/`x_proj` from Muon and zero routing oscillation on the first MoE layer.

---

## Stage 3. Cloud Corpus Scaling and CUDA Pretraining (RunPod / Multi-GPU, Wave 0, `#570`, `#573`)

**Goal.** Produce durable, hardware-verified `0.1.0` base weights on RunPod by offloading heavy compute to GPU pods via `scripts/cloud_pod.py` with `volumeMountPath=/workspace`, split `R2_*`/`AWS_*` credentials, and **in-pod self-termination** of idle, completed, or failed pods.

0. **Wave 0 Pre-Flight Gate (`#576`, Local, $0 GPU Cost).**
   - Spot-training resilience covers in-pod `EXIT`/idle self-termination (`scripts/cloud_pod.py`), `SIGTERM` emergency R2 checkpoint flush and 15–20 min atomic cadence (`mvp_pretrain.py`, `mvp_rlvr.py`), ephemeral local NVMe R2 streaming (`/tmp/gorgon-cache`, no region-locked volumes), elastic shard cursor across GPU counts (`8×` ↔ `4×`), and a pre-baked `< 90s` spot Docker image.
   - Pretraining and RLVR compute optimizations include Fused Linear Cross-Entropy (`Liger-Kernel` / `Cut Cross-Entropy`, 40–60% VRAM drop and 15–22% MFU boost) behind `src/model/cuda_backend.py`, regional `torch.compile` per layer block (~10× faster spot JIT restarts), `2k → 4k → 8k` sequence-length warmup, `GRESO`/`AR3PO` adaptive RLVR rollouts plus replay, `Dr. GRPO` length-unbiased loss with `2k → 4k → 8k → 16k` max-length cap, and local AST/`tsc` pre-filter plus `OverlayFS` warm container pools (`< 10 ms` reset).
   - Add `--only-sources`, atomic R2 delta manifest merge, and `30B` WSD stage capping/priority sampling (`src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`).
   - Freeze the `0.1.0` lean `30B` training config flags (proven baseline plus at most 1–2 empirically verified low-risk flags such as `Block AttnRes` and baseline `Engram`). Defer arch-frozen `65B+` continuation and `Rho-1`/`ESLM` to `0.4.0` (`#577`) and architecture-breaking `LatentMoE`/`20%` Engram to `0.5.0` (`#605`). Wire YAML `wsd_curriculum` (`--curriculum`) into `scripts/mvp_pretrain.py`, and allow the `30B` `0.1.0` budget in `src/train/mvp_pretrain.py::validate_plan` (or pass `--allow-non-mvp-budget`).
   - Pass a local synthetic `train → quantize → gorgon-serve → gorgon` E2E checkpoint seam smoke test before launching cloud GPUs.
1. **Full Corpus Packing and Incremental Delta to R2 (`DATA-7`, `#543`–`#546`, `#569`, `#570`).**
   - `#545`/`#546` *(shipped)* produced the frozen `49,152`-vocab HF tokenizer (`s3://gorgon-training/tokenizer/`) and `62.93B` packed AST-FIM `uint16` WSD tokens (`54.56B` Stage A and `8.37B` Stage B across `stage1-8k`/`stage2-32k`/`stage3-64k` plus `data/val/`).
   - `#570` adds incremental `--only-sources` delta extraction, hygiene filtering (`is_permissive_spdx()`), and AST-FIM packing for `#569` additions using the existing frozen tokenizer. It mixes `stack-github-issues` and `finepdfs-edu` into Stage 1 (`8k`) and `commitpackft` into both Stage 2 (`32k` mid-train) and Stage 3 (`64k` anneal) to avoid late-decay forgetting.
2. **POC Sanity and Lean `30B` `0.1.0` Pretraining (`#532`, `#573`, `#614`, `#619`, `#621`–`#623`).**
   - Benchmark `SonicMoE` vs. `torch._grouped_mm` and Hopper FP8 (`#532`, `#619`). Stage 1 ran in **BF16** after eager `torchao` FP8 regressed on H200.
   - Run POC dense → small MoE sanity check locally on MLX (`$0`) or Google Colab (`1× L4`/`A100`). Then execute **lean `30B` WSD** matching the canonical `0.78 / 0.12 / 0.10` fractions (`23.4B` `8k` stable + `3.6B` `32k` mid-train, snapshot `0.1.0-stable-27B` for zero-waste `0.4.0` continuation to `65B+` in `#577`, then `3.0B` `64k` anneal). Run via `mvp_pretrain.py` with `--curriculum`, `30B` budget support from `#576`, and Tier 0–3 speedups in PR `#620` (RunPod REST v2 `#587` shipped) across **BF16 multi-provider `8× A100 SXM4` / `8× H100/H200`** (RunPod Community, Vast.ai, Shadeform, or optional SkyPilot, automated via `#614`, `#621`–`#623`). Publish consolidated `0.1.0-base` `safetensors` to R2 (`#573`) followed by intermediate `#426`/`#446` checks before Stage 4.

---

## Stage 4. Post-Training from SFT/DPO to Decoupled-CPU 3-Tier Staged RLVR (Spot CUDA, `#571`, `#572`, `#574`)

**Goal.** Turn the pretrained `0.1.0` base weights into a tool-using coding agent at low cloud cost via tiered GPUs, decoupled CPU verifiers, and in-pod self-termination.

1. **Expanded Clean-License SFT/DPO and RLVR Data Materialization (`#571`, `#572`).**
   - Materialize tokenized SFT (`oasst2`, `aya_dataset`, `taco_sft`) and DPO (`oasst2`, `helpsteer2`) deltas (`#571`) plus sandbox-verified, eval-decontaminated multilingual/CLI RLVR prompt sets (`SWE-rebench-V2`, `Multi-SWE-RL`, `SWE-Gym`, procedural `SWE-smith`, `commit0`, `UltraTerminal`) (`#572`).
2. **Execute Cost-Optimized Post-Training Pipeline (`#574`, No Offline DPO After RLVR).**
   - **4.1 Multi-Turn and Dual-Mode SFT (`scripts/mvp_sft.py`, Google Colab `1× A100`/`H100` or `L40S`).** Establish ChatML, FIM direct, `<think>` reasoning, and tool/MCP/skills formatting.
   - **4.2 Optional Lightweight DPO (`scripts/mvp_dpo.py`, Google Colab `1× A100` or `L40S`, strictly *before* RLVR).** Apply clean-license preference alignment (`oasst1`/`oasst2`, `helpsteer2`) for tone and safe abstention before RLVR. Avoid offline DPO after RLVR because it degrades coding `pass@1`.
   - **4.3 3-Tier Staged GSPO, R3, and AZR/SDPO RLVR (`scripts/mvp_rlvr.py`, `scripts/azr_sdpo.py`).** Run Docker/LSP verifiers (`src/lsp/`, `src/runtime/sandbox.py` read-only mounts, AST/`tsc` pre-filter, and `OverlayFS` warm container pools) on a **separate cheap high-CPU pod or local worker** via the async queue (`#533`). Meanwhile, **Spot `1×–2× H100` or `2×–4× L40S/A100`** run `GRESO`/`AR3PO` adaptive rollouts and `Dr. GRPO` length-unbiased loss (`2k → 4k → 8k → 16k` cap) through (a) fast unit-test code/math plus `AZR` warm-up, (b) procedural single-file/CLI (`SWE-smith` procedural, `UltraTerminal`), and (c) multi-file Docker repos (`SWE-rebench-V2`, `Multi-SWE-RL`, `SWE-Gym`, `Commit0`). Publish final `0.1.0` `safetensors` to `s3://gorgon-training/checkpoints/0.1.0/`.

---

## Stage 5. Parallel Track for the Cross-Platform Rust Harness (`harness/`, *Phases 1–4 Shipped, `#465`–`#468`*)

**Goal.** Ship a single native `gorgon` binary for **Linux, Windows, and macOS** with zero Python runtime dependency in the harness and zero live LSP coupling ([20-cross-platform-harness.md](design/20-cross-platform-harness.md)).

1. **Phase 4A *(shipped, `#465`, `#485`)*, Stateful Model Server (`src/serve/server.py`).**
   - 5-endpoint HTTP/SSE and $O(1)$ SSM `snapshot`/`rewind` server over `ModelInterface` (`cuda_backend` and `mlx_backend`), verified against a **Quint** state-machine spec (`#485`).
2. **Phase 4B *(shipped, `#466`, `#485`)*, Rust `gorgon-tools` and `gorgon-client`.**
   - Built-in native file/search/edit tools, Docker/Podman API and WASI sandbox drivers, SSE streaming and rewind client, and 3-OS CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) with **`cargo kani`** bounded model checking (`#485`).
3. **Phase 4C *(shipped, `#467`)*, Rust `gorgon-agent` and Cutover (`#427`, `#428`, `#429`).**
   - Ported ReAct loop, compaction, planning, safety gates, and headless benchmark runner. Retired `swift/Sources/GorgonLSP/` and Python `src/agent/` (retaining `src/runtime/sandbox.py` strictly for Python RLVR verifiers).
4. **Phase 4D *(shipped, `#468`)*, Rust `gorgon-tok`.**
   - Ported BPE and FIM/SPM packer to Rust, verified Linux/Windows/macOS byte-identity `cmp` parity, and retired `swift/Sources/GorgonTokenizer/` (`#543` migrates its output format to standard HF `tokenizer.json`).

---

## Stage 6. Full Model End-to-End Testing, Quantization and Release (`0.1.0` Gate)

**Goal.** Validate the trained Gorgon `0.1.0` model end to end through the **Rust/Candle harness** (`gorgon-serve` and `gorgon`) across all target platforms. Passing this release gate marks **`0.1.0`** under [Semantic Versioning](../CHANGELOG.md) in lockstep across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.

1. **Quantization, Compression and Speculative Decoding (`#438`, `#446`, `#462`, [design/27](design/27-capacity-and-small-model-scaling.md)).**
   - Apply **MambaQuant KLT + Smooth-Fused** or **Quamba2** offline rotations (forbidding plain Hadamard on Mamba-2) plus expert-balanced MoE calibration for **W4+KV8** (keeping `dt`, `A_log`, `D`, `conv1d`, and `h` in FP16/FP32). Verify `≤ 2%` BPB degradation and 32k–128k `code_needle.py` state-drift parity vs. FP16. If uniform `W4A16` exceeds `2%` BPB loss on `1.14B`-active `0.1.0`, fall back to **`W8A16` Mamba-2/GQA trunk + `W4A16` routed MoE experts**.
   - For tighter edge tiers, optionally apply sensitivity-guided **aligned 2-bit/4-bit cold-expert quantization** (`BitsMoE`/`PMQ`, avoiding unaligned 3-bit on Metal) or **REAP** router-weighted expert pruning (`arXiv:2510.13999`; never expert merging).
   - Measure **Soft-MTP** speculative acceptance rate and speedup on code benchmarks (`#446`).
2. **Full Benchmark Battery and Candle Throughput Profiling (`#426`, `#428`, `#436`, `#437`).**
   - **Code quality.** EvalPlus (`HumanEval+`/`MBPP+`), HumanEval-TS, `Multi-SWE-bench` (TS subset via `Inspect AI` / `Harbor`), RepoBench, FIM, `code_recall.py`, `code_needle.py` (64k–256k), and autonomous multi-turn agent harness tasks.
   - **Candle local hardware profiling (`#437`, `docs/benchmarks.md`).** Measure tok/s (`>= 80–120 tok/s` baseline on M1 Pro Metal, `>= 250 tok/s` stretch with custom fused Metal kernels), TTFT, prefix-cache hits, and peak RAM in pure Rust/Candle `gorgon-serve` across Apple Silicon (Metal) and Linux CUDA under FP16/BF16 and W4+KV8.
3. **Cross-Platform `0.1.0` Release Gate and Post-0.1.0 Serving (`#536`, `#552`, `#553`, `#575`, [26-local-candle-serving-harness.md](design/26-local-candle-serving-harness.md)).**
   - Package quantized `0.1.0` weights into `harness/crates/gorgon-serve` (`#552`, `#575`) exposing Google GenAI (Antigravity/Gemini CLI), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching, INT8 `EngramBlock`, `Block AttnRes`, and W4 MoE quantization (no NVMe MoE expert streaming; legacy `swift/engine/` superseded).
   - Native `gorgon` Rust harness (`S*` execution-grounded selection plus `MODEL-11` critic, `#553`) passes live E2E coding tasks against `gorgon-serve` on macOS, Linux, and Windows (`#575`).
   - Evaluate post-`0.1.0` `llama.cpp` (GGUF) and `vLLM v1` / `SGLang` high-concurrency CUDA serving paths (`#536`).

---

## Per-Phase Go / No-Go Validation Gates (`0.1.0`)

Every wave must pass its numeric validation gate before advancing to the next spend tier.

| Phase | Key Parameters to Validate | Pass Gate |
|---|---|---|
| **Wave 0 (`#576`)** | Fused CE (`Liger`/`CCE`) fp32 parity; elastic `8× ↔ 4×` resume cursor; synthetic `train → quantize → gorgon-serve → gorgon` logits; `SIGTERM` + `EXIT` pod teardown | `<= 1e-4` rel fp32; `0` dup tokens; `0` missing keys; pod state `TERMINATED` |
| **Wave 1 (`#570–#572`)** | `.bin`/`.bounds`/`.domains` alignment + SHA-256 + `zero_overlap_verified`; `30B` domain mix balance; `OverlayFS` sandbox reset latency | `100%` aligned & `0` canary hits; `±2%` mix; `< 50 ms` reset, flaky tasks quarantined |
| **Wave 2 (`#532`, `#619`)** | BF16/FP8 MFU & tok/s/GPU; peak HBM at `8k`/`64k`; 50-step stability; regional `torch.compile` cold start | `>= 38–45%` BF16 MFU (BF16 is the active `0.1.0` path; Hopper FP8 `>= 1.15–1.35×` BF16 is gated on `#619` profiler trace); `< 72 GB` / 80GB H100; `0` NaNs; `< 90s` to step 1 |
| **Wave 3a (`#573`)** | First-500-step BPB slope & grad norm; MoE load `max/mean` & dead experts; Mamba-2 state norm across `8k → 32k → 64k`; base `#426`/`#446` gate | Monotonic BPB drop; `max/mean <= 1.25` & `0` dead experts; bounded state norm; `>= 40%` MTP accept |
| **Wave 3b (`#574`)** | Post-SFT/pre-RLVR DPO tool JSON validity & `pass@1`; `GRESO`/`AR3PO` informative-group `%`, `Dr. GRPO` CoT length, `R3` KL; GPU verifier wait `%`; per-tier `pass@1` delta | `>= 98%` valid tool JSON & `0` DPO `pass@1` drop; `> 80%` informative groups, bounded CoT, KL `< 0.05`; `< 10%` GPU wait; positive `pass@1` per tier |
| **Wave 5 (`#438`, `#437`, `#575`)** | W4A16 vs FP16 BPB & `32k–128k` `code_needle.py` (fallback to `W8A16` trunk / `W4A16` experts if `> 2%`); Candle `gorgon-serve` fp32 parity, M1 Pro `tok/s`, peak RAM; live `gorgon` E2E | `<= 2%` BPB loss; `<= 1e-4` fp32 rel, `>= 80–120 tok/s`, `<= 4.5 GB` RAM; `100%` E2E smoke pass across GenAI/Anthropic/OpenAI |

---

## Versioned Release Cadence and 5-Tier Testing Pyramid (`0.1.0` → `0.5.0`)

Releases follow [SemVer 2.0.0](../CHANGELOG.md) in Python/Rust lockstep (`PATCH` `0.y.z` strictly for backwards-compatible bug fixes and doc/CI patches; `MINOR` `0.y.0` for new CLI/tool APIs, model weights, or architecture changes) and separate zero-GPU software, post-training, arch-frozen continuation, and from-scratch architecture tracks.

| Release | Scope & Milestone Issues | Checkpoint / API Contract | Mandatory Test Tiers |
| :--- | :--- | :--- | :--- |
| **`0.1.0`** | First E2E baseline: `#587` *(shipped)*, `#573` (`30B` WSD BF16), `#574` (Round-1 RLVR, optional `#603`), `#438` (W4A16/KV8), `#437`, `#436`/`#428`, `#575` (optional `#593`, `#595`); ops/perf enablers: PR `#620` (`#616`–`#618`), `#614`, `#621`–`#623`, `#619` | Initial hardware-verified baseline (`0.1.0-stable-27B`, `0.1.0-base`, `0.1.0` weights) | **T0, T1, T2, T3, T4** |
| **`0.1.x`** | *Reserved strictly for `0.1.0` bug fixes, hotfixes, and doc/CI patches* | Backwards-compatible; no new CLI/tool contracts or weights | **T0, T1** (+ affected T4) |
| **`0.2.0`** | Zero-GPU Harness, Serving & Eval Upgrade: `#596` (Hashline), `#597` (SpannerCG PoC), `#598` (PLD), `#599` (multivalue NIAH/var-tracking), `#600` (external plan/`BLOCKED`), `#601` (adaptive `S*`) | `$0` GPU; weights-agnostic against `0.1.0`; freezes `#596`/`#600` schemas for `0.3.0` | **T0, T1, Partial T4** (`gorgon-serve` + `gorgon` E2E on `0.1.0`) |
| **`0.3.0`** | Round-2 Post-Training Weights + SSD Ablation: `#589`, `#590`, `#591`, `#602`, `#592`, `#604` (single-round multi-domain SSD `arXiv:2604.01193` ablation reusing `#595`'s collector) | Branches strictly from frozen `0.1.0-base` (never stacks offline SFT/DPO after RLVR) | **T0, T1, T2** (`RUN_CODE_VERIFIER=1`), **T3** (Spot RLVR Docker canary), **T4** (full OOD/shell/tool `>= 98%`) |
| **`0.4.0`** | Arch-Frozen `65B+` WSD Continuation & `>= 250 tok/s` Serving: `#588` (Items 1–3), `#577` (`0.1.0-stable-27B -> 65B+` + optional `#549` `Rho-1`/`ESLM`), `#594` (`64k` anneal 2-bit QAT + 2-bit kernel), `#578` (`>= 250 tok/s`), `#536` | Strictly architecture-frozen for zero-waste resume from `0.1.0-stable-27B` | **T0, T1, T2, T3** (`8× H100` FLA/FP8/compile + R2 resume), **T4** (W4+2b quant, 32k–128k needle, `>= 250 tok/s`) |
| **`0.5.0`** | Next-Generation Architecture (From-Scratch Pretrain): `#605` (`#548` `LatentMoE 64 top-8`, `#550` `20%` INT8 `Engram`, `design/22` Option C `GDN-2`, native `3D MoE`/`SonicMoE`, + full Candle `gorgon-serve` parity) | Architecture-breaking; locks `config/gorgon-0.5.0.yaml` after full `design/23` verification | **T0, T1** (`0` skips on `parity-macos`), **T2** (3-point IsoFLOP + `#599`), **T3, T4** (full Candle parity) |

- **T0 (Local / Every PR, `$0`).** `pytest tests/test_import_guard.py tests/test_workflow_triggers.py` plus targeted tests; `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.
- **T1 (CI Dispatch, `$0`).** `gh workflow run ci.yml` (`portable`, `smoke-linux`, `cuda-cpu`, 3-OS `rust-harness` + `golden_parity` + `--features wasi`, `formal-verification` Quint/Kani) and `gh workflow run scheduled-parity.yml` (`full-macos`, `parity-macos` with `GORGON_REQUIRE_BOTH_BACKENDS=1`).
- **T2 (Small-Rung Ablation Gate, `$0` MLX / `1×` GPU).** `scripts/smoke_test.py --backend mlx`, targeted `scripts/eval_*.py` ablation drivers, and `RUN_CODE_VERIFIER=1 pytest tests/test_verifiers.py tests/test_execution_verifier.py`.
- **T3 (Cloud Pre-Flight and Canary).** Real-GPU `test_cuda_fla.py` / `test_cuda_fp8.py` / `test_cuda_8bit_optimizer.py`, `smoke_test.py --backend cuda --compile`, live R2 Slot-A/B and `train.py` stream-resume canary, `mvp_pretrain.py monitor --strict`, and live Docker/Podman RLVR sandbox pre-flight.
- **T4 (Release Sign-Off E2E).** `quantize_checkpoint.py`, `test_quant_parity.py`, and `32k–128k` `code_needle.py` (`<= 2%` BPB loss); `sft.py`/`dpo.py` CUDA E2E smoke; `gorgon-serve` Metal/CUDA fp32 parity and `tok/s`; and full coding/OOD/agent benchmark battery (`EvalPlus`, `HumanEval-TS`, `#599`, `Multi-SWE-bench`, tool JSON `>= 98%`).
