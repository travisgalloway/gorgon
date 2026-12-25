# Capacity & Low-Parameter Scaling Plan (`0.1.0+`)

[← Index](README.md)

**Status:** Adopted research & pre-Stage 3 ablation plan (`#547`–`#553`, `#438`; gates `0.1.0` lean `30B` and `0.2.0` `65B+` cloud pretraining upgrades, plus Stage 4 post-training and Stage 6 serving multipliers).

> **`0.1.0` Lean `30B` WSD & `0.2.0` Continuation Discipline (2026-12-21, `#573`, `#576`, `#577`):** Do not stack all four unablated `0.1.0+` capacity flags (`Block AttnRes`, `20% Engram`, `LatentMoE`, `Rho-1`) simultaneously on the initial **lean `30B`-token** `0.1.0` Spot RunPod run (matching the canonical `0.78 / 0.12 / 0.10` WSD fractions: `23.4B` `8k` + `3.6B` `32k` → snapshot `0.1.0-stable-27B` → `3.0B` `64k` anneal). Freeze `0.1.0` to the proven paired Mamba-2/MoE baseline plus at most 1–2 empirically verified low-risk flags (e.g., `Block AttnRes` + baseline `Engram`), deferring `LatentMoE` / `20%` Engram / `Rho-1` and zero-waste `27B → 65B+` WSD continuation to `0.2.0` (`#577`). For Stage 6 quantization (`#438`), if uniform `W4A16` exceeds `2%` BPB loss on `1.14B`-active `0.1.0`, fall back to `W8A16` on the Mamba-2/GQA trunk + `W4A16` on routed MoE experts.

This specification aggregates 2024–2026 literature and ecosystem findings (`Kimi K3` / `kimi-k3-in-c`, NVIDIA `LatentMoE`, Moonshot `Block AttnRes`, DeepSeek `Engram` & `mHC`, `Rho-1`, `S*`, `Absolute Zero Reasoner`, `BitsMoE`/`PMQ`, and `REAP`) into a concrete adoption stack for Gorgon `0.1.0` (`~1.14B` active / `~5.11B` total, lean `30B` WSD `0.1.0` → `65B+` `0.2.0`, Candle `gorgon-serve` M1 Pro `>= 80–120 tok/s` baseline / `>= 250 tok/s` `0.2.0` stretch target).

```mermaid
flowchart LR
    S2["Stage 2: Local Ablations<br/>1. Block AttnRes (~43K params)<br/>2. Engram 6% -> ~20% (INT8)<br/>3. LatentMoE 64/top-8 A/B<br/>4. Rho-1 / ESLM Token Loss"] --> S3["Stage 3: 30B 0.1.0 -> 65B+ 0.2.0<br/>Frozen Backbone<br/>Muon + Soft-MTP + 3-Stage WSD"]
    S3 --> S4["Stage 4: Clean Post-Train<br/>SFT -> GSPO/R3 RLVR<br/>+ AZR Self-Play + SDPO"]
    S4 --> S6["Stage 6: Serving & Agent<br/>gorgon-serve (W4 + INT8 Engram)<br/>+ S* Selection + Critic BoN<br/>+ Optional 2b Cold / REAP"]
```

---

## 1. Projected Profile: Gorgon 0.1.0 Baseline vs. `0.1.0+` Target

| Dimension | Current Gorgon 0.1.0 ([`code-large-v2.yaml`](../../config/code-large-v2.yaml)) | Target `0.1.0+` (Pending Stage 2 Gates) | Net Effect |
| :--- | :--- | :--- | :--- |
| **Active Backbone Params** | `~1.14B` | `~1.14B` (`~1.21B` if LatentMoE `d↔l` adopted) | `+0%` to `+5.8%` active |
| **Active Expressivity** | Standard PreNorm residuals | **+ Block AttnRes** (`N = 7` layer blocks / 8 bank entries incl. $h_0$; `~43K` paired-layer or `~86K` sublayer params) | `~1.25×` training compute efficiency; `< 2%` decode overhead |
| **Routed MoE Experts** | `32` experts, `top_k=4` (`4.23B`, `12.5%` tok/expert) | **`64` experts, `top_k=8` at $\ell=768$** (if A/B passes) | **2× distinct experts** in same `~4.23B` (`~2.4 GB` W4) & same `12.5%` tok/expert |
| **Inactive Lookup Memory (Engram)** | `268.4M` (`6.0%` of sparse budget) | **`~1.07B`** (`~20%` of sparse budget, INT8 host-RAM/`mmap`) | **`+800M` raw inactive params**, constant `1.0 KB/tok` INT8 read (`2.0 KB/tok` BF16), `+0 GB` VRAM if offloaded |
| **Total Parameters** | `~5.11B` | **`~5.91B–5.98B`** | `+16%` raw inactive params + `2×` routing granularity |
| **Local Resident Footprint (`gorgon-serve`)** | `~3.0 GB` (W4A16) | `~3.0 GB` GPU/unified + `~1.07 GB` INT8 Engram (RAM/`mmap`) | Fits 8–16 GB Apple Silicon; preserves `>= 250 tok/s` target |

---

## 2. Tier 1 — Stage 2 Small-Rung Ablation Gates (Pre-Stage 3)

All Tier 1 upgrades live behind config flags in `src/model/blocks.py` / `src/train/` and must pass small-rung MLX/CUDA parity and empirical ablations before modifying `config/code-large-v2.yaml`.

### 2.1 Block Attention Residuals (`Block AttnRes`)
- **Primary source:** Moonshot AI *Attention Residuals* ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031), Mar 2026); complementary family: DeepSeek `mHC` ([arXiv:2512.24880](https://arxiv.org/abs/2512.24880)), `LAuReL` ([arXiv:2411.07501](https://arxiv.org/abs/2411.07501)).
- **Design:** Partition the 28 paired layers into `N = 7` layer blocks (4 layers/block; 8 residual-bank entries including the initial embedding output $h_0$). Snapshot block outputs into an $O(N \cdot d)$ residual bank and replace plain additive PreNorm accumulation with learned softmax attention using 1 pseudo-query vector $w_l \in \mathbb{R}^d$ per paired layer (`28 × 1536 ≈ 43K` params = `0.0008%`) or per Mixer/MoE sublayer (`56 × 1536 ≈ 86K` params = `0.0017%`; ablate both granularities in Stage 2).
- **Rationale:** Directly validated on Kimi Linear (hybrid linear-recurrence + MLA + MoE), yielding `1.25×` training compute efficiency, `+3.1` HumanEval, `+1.9` MBPP, and `+7.5` GPQA-Diamond at `< 4%` train and `< 2%` inference overhead, with zero modification to Mamba-2 inner scan kernels.
- **Touchpoints:** `src/model/blocks.py` (`use_block_attn_res: false`, `attn_res_block_size: 4`), `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `harness/crates/gorgon-serve`.

### 2.2 Engram Scaling (`6% → ~20%` Sparse Share) & INT8 Host-RAM Prefetch
- **Primary source:** DeepSeek *Engram* ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372), U-shaped sparsity allocation law); validated for edge host offloading by Google Gemma 3n Per-Layer Embeddings (PLE).
- **Design:** Scale `engram_table_size` from `262,139` (`268.4M`, `6.0%` of sparse budget) toward `~1,048,573` prime (`~1.07B`, `~20%` of sparse budget) across `engram_layers: [2, 14]`.
- **Serving contract:** Quantize Engram tables to **INT8** (`~1.07 GB` total) and prefetch deterministic token-ID rows asynchronously from host RAM / `mmap` ahead of layers `2` and `14` in `gorgon-serve` (constant `16` rows/layer = `1,024` elements = **`1.0 KB/token` INT8** / `2.0 KB/token` BF16, `< 0.2%` active FLOPs, `< 3%` latency overhead).
- **Touchpoints:** [19-engram-conditional-memory.md](19-engram-conditional-memory.md), `config/code-large-v2.yaml`, [26-local-candle-serving-harness.md](26-local-candle-serving-harness.md).
- **Implementation & Stage 2 gate (`#550`):** Implemented per-row symmetric INT8 export (`src/eval/quantize.py`, `scripts/quantize_checkpoint.py --engram-int8` / `--engram-int8-only`), portable `MmapEngramTableStore` (`src/model/engram.py`, `1,024 B/token`), live MLX/CUDA INT8 table serving (`load_weights(..., keep_engram_int8=True)`), `1,048,573` SplitMix64 cross-backend parity, and `scripts/eval_engram_scale_ablation.py` (`config/ablation-v2-engram-{6pct,20pct}.yaml`). 15-step MLX smoke run confirmed `3.765×` FP32 (`1.882×` BF16) compression and `7.5e-5` relative BPB delta for INT8 tables, returning `reject:keep_6pct_baseline` pending full-budget Stage 2 cloud runs; `config/code-large-v2.yaml` remains at `262,139`.

### 2.3 Stable LatentMoE (`d_model → d_model / 2`, `64 top-8`) A/B Gate
- **Primary sources:** NVIDIA *LatentMoE* ([arXiv:2601.18089](https://arxiv.org/abs/2601.18089), Nemotron-3); *MoLAE* ([arXiv:2503.23100](https://arxiv.org/abs/2503.23100)); Moonshot Kimi K3 *Stable LatentMoE*.
- **Design:** Project hidden states $d \to \ell$ (`1536 → 768`) before routed expert dispatch, run `64` routed experts (`top_k=8`, `moe_d_ff=1024`) in latent width $\ell$, apply **RMSNorm to the aggregated latent output** before $\ell \to d$ up-projection (preventing activation spikes/overflow), and keep the shared expert at full width `d = 1536`.
- **Budget invariance:** Matches `32 top-4` at full width in **total routed bytes (`4.23B`, `~2.4 GB` W4)**, **active routed expert FLOPs (`528.5M`)**, and **tokens seen per expert (`8/64 = 4/32 = 12.5%` of 60B tokens)**, while doubling distinct experts (`32 → 64`), cutting EP All-to-All traffic by `2×`, and adding only `66M` shared `d↔l` projection params.
- **Gate:** Adopt for Stage 3 *only* if small-rung A/B proves lower val BPB / higher `code_recall` AND Apple Silicon Metal `M=1` tok/s does not regress materially from `top_k=8` dispatch.
- **Touchpoints:** `src/model/blocks.py` (`moe_latent_dim: null`), `src/model/mlx_backend.py`, `src/model/cuda_backend.py`.

### 2.4 Selective Token Loss Weighting (`Rho-1` / Online `ESLM`)
- **Primary source:** *Rho-1: Not All Tokens Are What You Need* ([arXiv:2404.07965](https://arxiv.org/abs/2404.07965), NeurIPS 2024 Oral) and online reference-free follow-ups (`ESLM`).
- **Design:** Mask pretraining cross-entropy loss on low-excess-loss tokens (noisy/boilerplate or already-mastered tokens) to concentrate Gorgon's fixed **50B–70B** token budget on high-signal code/reasoning tokens (`+6.8%` general accuracy on 80B tokens; up to `~33×` domain CPT efficiency).
- **Gate:** Validate loss-masking stability alongside Muon + ID Balancing on the small rung before enabling in Stage 3.
- **Touchpoints:** `src/train/selective_loss.py`, `src/train/loop.py` (portable token-loss mask hook above the hardware seam), `src/model/{interface,mlx_backend,cuda_backend,mlx_train_step,cuda_train_step}.py`, `scripts/eval_selective_loss_gate.py`.
- **Implementation & Stage 2 gate (`#549`):** Implemented config-gated `SelectiveLossController` (`off` | `rho1` | `eslm`, default `off` byte-identical, full-sequence Mamba-2 forward with zero token skipping, exact checkpoint resume via `state_dict()`, and fp32 MLX/CUDA gradient parity). 10-step MLX paired-MoE + ID Balancing smoke gate (`scripts/eval_selective_loss_gate.py --steps 10`) confirmed `all_finite=true` and `grad_norm_ratio=1.0` for both `eslm` and `rho1`, returning `reject:keep_off` on 10-step smoke BPB pending full-budget Stage 2 runs; `config/code-large-v2.yaml` remains disabled by default.

---

## 3. Tier 2 — Stage 4 Post-Training & Stage 6 Harness / Serving Multipliers

1. **S\* Execution-Grounded Test-Time Selection + `MODEL-11` Critic (`gorgon-agent`):**
   - **Primary sources:** *S\** ([arXiv:2502.14382](https://arxiv.org/abs/2502.14382)), *CodeMonkeys* ([arXiv:2501.14723](https://arxiv.org/abs/2501.14723)), *Scaling LLM Test-Time Compute Optimally* ([arXiv:2408.03314](https://arxiv.org/abs/2408.03314)).
   - **Design:** Leverage `gorgon-serve`'s `>= 250 tok/s` decode and $O(1)$ SSM prefix-cache/rewind to sample `N = 4–8` parallel candidates, run 2–3 rounds of compiler/test-guided debugging, and pick winners via pairwise distinguishing test synthesis + Gorgon's existing `MODEL-11` auxiliary critic (`SERVE-6`). Demonstrated `+20.6` pp (`7.0% → 27.6%`) on `Qwen2.5-Coder-1.5B` and `+24.3` pp (`18.4% → 42.7%`, beating `GPT-4o-mini`) on `3B` LiveCodeBench.
2. **Clean-License Self-Play (`AZR`), On-Policy Self-Distillation (`SDPO`/`OPSD`) & `0.1.1` Open-Model Augmentation Strictly After SFT:**
   - **Primary sources:** *Absolute Zero Reasoner* ([arXiv:2505.03335](https://arxiv.org/abs/2505.03335)); *RLVR Base-Model Coverage Limits* ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)); *OPSD/SDPO* (`arXiv:2601.18734`, `arXiv:2601.20802`); *LUFFY* (`arXiv:2504.14945`); *ThinkPrune* (`arXiv:2504.01296`); *DPO-F+* (`arXiv:2511.01043`).
   - **Design:** Always run multi-turn SFT before RLVR to expand base `pass@k` coverage and guard against small-model entropy collapse. Layer zero-external-data proposer–solver self-play (`AZR`) and token-level self-distillation (`SDPO`) onto Gorgon's containerized sandbox (`src/runtime/sandbox.py`) and `AsyncVerifierQueue` (`#533`), preserving the strict clean-license / zero-Claude boundary. For Round-2 `0.1.1` (`#589`–`#592`, branched strictly from frozen `0.1.0-base`), extend Stage 4 with OSI-permissive OpenRouter teachers (`ALLOWED_OPENROUTER_MODELS` + `enforce_distillable_text: true`) for difficulty-capped synthetic traces, minimal-edit pre-RLVR DPO repairs, verified Fail-to-Pass RLVR tasks/rubrics, text-privileged OPSD/SDPO hints, LUFFY mixed-policy GSPO, and ThinkPrune length regularization (see [11-post-training.md](11-post-training.md)).
   - **Implementation (`#551`):** Implemented durable `stage_meta` provenance in `<weights>.config.json` (`src/train/checkpoint.py`, `scripts/sft.py`), mandatory post-SFT ordering guard (`src/train/post_sft_guard.py`, `scripts/rlvr.py --enforce-post-sft`, `MVPRLVRPlan.enforce_post_sft`), portable clean-license AZR proposer–solver self-play (`src/train/azr.py`: deduction/abduction/induction in Python & TypeScript, learnability-shaped proposer reward, disjoint `/tests:ro` sandbox mounts, lazy execution-gated RLVR-only `src/lsp/` oracle, `AsyncVerifierQueue`, and GSPO/R3/DAPO), portable + dual-backend MLX/CUDA `make_sdpo_train_step` (`src/train/sdpo.py`, `src/model/{mlx_train_step,cuda_train_step,backend}.py`) with fp32 `<= 1e-4` parity and `pass@k` + entropy-collapse telemetry, and the `scripts/azr_sdpo.py` Stage 4 driver.
3. **Post-Stage 3 Compression, Draft Self-Distillation & Edge-Tier Toolkit:**
   - **Post-RLVR On-Policy `Soft-MTP` Self-Distillation (`#595`) & Long-Context Cutoff (`#593`):** Fine-tune the `~100–150 MB` `Soft-MTP` draft head with a frozen trunk on `50M–150M` self-generated `<think>` + code-edit + tool-call tokens after Stage 4, and disable `draft_mtp` above `--mtp-max-ctx` (`32768`) in `gorgon-serve` while keeping zero-weight `SuffixDecoding` active.
   - **Annealing-Phase Mixed-Precision Cold Experts (`#594`, `BitsMoE` [arXiv:2606.00079](https://arxiv.org/abs/2606.00079), `PMQ` [arXiv:2510.10962](https://arxiv.org/abs/2510.10962)):** Keep Mamba-2/GQA trunk + shared experts protected (W4+KLT/Smooth-Fused or FP16/W8); for `0.2.0+` edge tiers, prefer **annealing-phase aligned 2-bit QAT** (final 5–10% WSD decay) on cold routed MoE experts over one-shot 2-bit PTQ (never unaligned 3-bit on Metal), paired with optional zstd/entropy-coded weight transport archives.
   - **REAP Expert Pruning ([arXiv:2510.13999](https://arxiv.org/abs/2510.13999), ICLR 2026):** If a smaller edge footprint is needed post-training, prune 25%–50% of experts via router-weighted activation pruning (`96%–100%` coding retention) instead of expert merging.

---

## 4. Tier 3 — Deferred to `0.2.0+` / Post-`0.2.0`

- **Over-Encoding ([arXiv:2501.16975](https://arxiv.org/abs/2501.16975)):** Layer-0 hashed $n$-gram embeddings; evaluate only after testing overlap with expanded Engram.
- **BlockFFN ([arXiv:2507.08771](https://arxiv.org/abs/2507.08771)):** Chunk-level activation sparsity; revisit if speculative-decoding expert-union growth exceeds `MoE-Spec` budgets in `gorgon-serve`.
- **Selective MXFP4 QAT (`0.53125 B/weight`, routed experts only):** Optional final-5% annealing pass; only `~5.9%` smaller than W4A16 `g64` and lacks native FP4 Tensor Cores on A100/H100/M1.
- **Looped Depth (`Ouro` [arXiv:2510.25741](https://arxiv.org/abs/2510.25741), `Huginn` [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)) & UltraMemV2 ([arXiv:2508.18756](https://arxiv.org/abs/2508.18756)):** Deferred post-`0.2.0`; looped depth slows baseline decode `2–4×` and requires per-pass Mamba-2 states.

---

## 5. Explicitly Rejected Approaches (Locked Non-Goals)

| Rejected Approach | Rationale |
| :--- | :--- |
| **NVMe/SSD MoE streaming & LRU expert caching** (`kimi-k3-in-c`, MoE-Infinity, HOBBIT, Fiddler, PowerInfer-2) | Does not shrink disk footprint; suffers `0.0%` LRU hit rate under Loss-Free/ID Balancing below large cache knees; caps single-stream decode at `0.03–11.7 tok/s` (`> 20×–8,000×` below Gorgon's `>= 250 tok/s` local target). |
| **Naive INT4 on Mamba-2/GQA trunks** & **uniform 3-bit / BitNet b1.58** | `kimi-k3-in-c` measured `17.4%` mean relative weight error on unquantized-trained trunk projections at INT4 vs `1.0%` at INT8; uniform 3-bit is slower on Metal due to unaligned 3-byte unpacking; BitNet conflicts with Gorgon's BF16/Muon/Mamba-2 stack. |
| **Expert merging** (`HC-SMoE`, `M-SMoE`) | Causes functional subspace collapse on generative coding benchmarks (`~59%–65%` retention vs `96%–100%` for REAP pruning). |
| **Token-level early-exit recursion (`MoR`) on Mamba-2** | Skipped tokens leave stale SSM recurrent-state "cache holes" that corrupt sequence evolution. |
| **Lossy sub-8-bit KV compression (Fermion-KV / SealKV) for `0.1.0`** | Gorgon `code-large-v2` has only 4 GQA layers (`4` KV heads, `head_dim=96`), so 131K FP16 KV is `0.80 GB` and `KV8` is `0.40 GB` (+ `~24 MB` $O(1)$ Mamba-2 state)—already beating compressed pure-Transformer KV caches without fidelity loss. Revisit only for `512K–1M` context on 8 GB hosts. |
| **Zero-SFT RLVR or proprietary-teacher distillation** | Pure RLVR shrinks large-$k$ coverage on small models ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)); proprietary or Modified-MIT teacher transcripts violate Gorgon's clean-license / zero-Claude boundary (only OSI Apache-2.0/MIT open models with `enforce_distillable_text: true` are permitted in `0.1.1` `#589`–`#592`). |
