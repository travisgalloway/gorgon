# 2024–2026 Architecture Research Review & Gorgon 0.1.0 Recommendations

[← Index](README.md)

**Status:** Adopted research review & pre-cloud revision plan (`#487`–`#491`, `#462`). Follow-on `0.1.0+` capacity and low-parameter scaling ablations (`Block AttnRes`, `Engram 6% → 20%`, `Stable LatentMoE`, `Rho-1/ESLM`, `AZR`, `S*`) are specified in [27-capacity-and-small-model-scaling.md](27-capacity-and-small-model-scaling.md).

This document records the 2024–2026 literature review of Gorgon's Mamba-2 / GDN-2 hybrid MoE code model, compares Gorgon's current `code-large-a` shape against production peer models (`Granite 4.0 H-Tiny`, `Nemotron-H`, `Nemotron 3 Nano`, `Qwen3-Next`, `Kimi Linear`), and specifies the concrete architecture, optimizer, data, RLVR, and quantization revisions gated ahead of Stage 3 cloud pretraining.

```mermaid
flowchart LR
    A["Current code-large-a<br/>768d / 56L seq / d_state=16<br/>2B dense -> 60B Drop-Upcycle"] --> B["Research Audit<br/>2024-2026 Literature"]
    B --> C["P0 Fixes (#487-#489)<br/>Muon in_proj excl + GSPO/R3/SAPO<br/>Paired 1536d/28L + Gated GQA"]
    B --> D["P1 Upgrades (#462, #490, #491)<br/>AST-FIM + WSD Soup + ID Balance<br/>KLT/Smooth-Fused W4+KV8"]
    C --> E["Small-Rung A/B Gate<br/>Mamba-2 d_state=128 vs GDN-2 3:1"]
    D --> E
    E --> F["Stage 3 Cloud Pretrain<br/>50B-70B From-Scratch MVP"]
```

---

## 1. Executive Audit Scorecard

| Area | Current Gorgon Spec | 2024–2026 Literature Finding | Action / Issue |
| :--- | :--- | :--- | :--- |
| **Muon on Mamba `in_proj`** | `is_muon_param` routes `in_proj`/`x_proj` to Muon | *Muon Meets Mamba* ([arXiv:2608.03941](https://arxiv.org/abs/2608.03941)) proves Muon on fused `in_proj` **hurts** loss vs. `out_proj`-only (AdamW on `in_proj`). | **P0 (`#487`)** — Exclude `in_proj`/`x_proj`; enable `muon_rms_scale: true` (`0.2 * sqrt(max(m, n))`) & `qk_clip_threshold: 100.0`. |
| **GSPO Clip Bounds & MoE RL** | `0.2 / 0.28` clip bounds; standalone GSPO | Sequence-level geometric-mean ratios need **`3e-4`–`4e-4`** ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)). Standalone GSPO still suffers train-inference routing mismatch; add **R3** ([arXiv:2510.11370](https://arxiv.org/abs/2510.11370)) + **SAPO** ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)) + FP32 routers. | **P0 (`#488`)** — Fix clip bounds, add R3 + SAPO + read-only sandbox test mounts. |
| **Backbone Shape & `d_state`** | `d_model=768`, 56 sequential slots (40 mixers : 16 MoE FFNs), `d_state=16` | Production Mamba-2 hybrids use `d_state=128` (`Granite 4.0 H-Tiny`, `Nemotron-H`, `Nemotron 3 Nano`) and 1:1 mixer:FFN with trailing FFN after attention; `768/56L` risks rank collapse and batch-1 kernel-launch overhead. | **P0 (`#489`)** — Redesign to paired `[Mixer + MoE]` (`d_model=1536`, `28L`, `d_state=128`, `32 top-4 + 1 shared`) + SDPA Output Gating + QK-Norm. |
| **Sparse Upcycling ROI** | 232M dense on 2B tok → Drop-Upcycle (`r=0.2–0.5`) → 50–70B MoE | $D_2/D_1 = 25\text{–}35\times$ exceeds the from-scratch crossover ([arXiv:2502.03009](https://arxiv.org/abs/2502.03009)). Dropping dense-seed coupling unblocks the `d_model=1536` shape. (If retained, lock `r=0.5`, [arXiv:2502.19261](https://arxiv.org/abs/2502.19261).) | **P0 (`#489`)** — Ablate from-scratch wider paired MoE vs. Drop-Upcycled `768/56L`. |
| **W4+KV8 Rotations** | Mentions Hadamard / Smooth-Fused / KLT | *MambaQuant* ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)) proves **plain Hadamard fails on Mamba-2**; use offline **KLT + Smooth-Fused** or **Quamba2** ([arXiv:2503.22879](https://arxiv.org/abs/2503.22879)) + expert-balanced calibration. | **P1 (`#462`)** — Updated in place; forbid plain Hadamard; add 32k–128k drift gate. |
| **Engram Depth Placement** | `engram_layers: [1, 15]` on 56L | DeepSeek's `[2, 15]` on 30L spans 7% & **50%** depth ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)); `[1, 15]` on 56L clusters in the first 27%. | **P0 (`#489`)** — Place at **`[2, 14]`** on 28L paired (or `[2, 28]` on 56L). |
| **Data & FIM Efficiency (50B–70B)** | Byte-offset PSM FIM (`0.45` on 45% code = ~20% global) | **Tree-sitter AST-FIM** ([arXiv:2506.00204](https://arxiv.org/abs/2506.00204)) adds **+5–7 pts** on SAFIM/Real-FIM-Eval; 3-stage WSD + 10% annealing + OLMo-2 checkpoint souping ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656)) maximizes small-budget ROI. | **P1 (`#490`)** — Add AST-FIM, 3-stage WSD curriculum, and annealing soup. |
| **MoE Load Balancing** | Sign / quantile / PID; broken citation `2609.29053` | Real ID Balancing paper is [arXiv:2609.39137](https://arxiv.org/abs/2609.39137) (magnitude-aware $I$ + conditional $D$, no oscillatory $P$); pair with `1e-4` seq aux loss + late `gamma → 0` anneal ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). | **P1 (`#491`)** — Implement ID Balancing, `gamma → 0` anneal, and `1e-4` seq loss. |
| **Validated Choices** | Soft-MTP (`arXiv:2610.38331`), 49,152 tied BPE, execution-gated LSP in RLVR | Directly confirmed at Gorgon's ~700M–1B active scale (Soft-MTP validated 167M–1.2B at `lambda=1.0`; 49k tied vocab matches Tao et al. NeurIPS 2024; ungated static rewards cause length collapse, [arXiv:2605.30478](https://arxiv.org/abs/2605.30478)). | **Retain** |

---

## 2. Recommended MVP Backbone Blueprints (`code-large-v2`)

| Dimension | Current `code-large-a` | **Rec. Option 1: Paired Mamba-2** *(Baseline / Lowest Risk)* | **Rec. Option 2: Paired Phase-GDN-2** *(Long-Context Candidate)* | Peer Anchor: `Granite 4.0 H-Tiny` |
| :--- | :--- | :--- | :--- | :--- |
| **Block Style** | Sequential single-sublayer | **Paired `[Mixer + MoE]`** | **Paired `[Mixer + MoE]`** | Paired `[Mixer + MoE]` |
| **`d_model` / `n_layers`** | `768` / `56` slots | **`1536`** / **`28`** paired layers | **`1536`** / **`28`** paired layers | `1536` / `40` paired layers |
| **Mixer : FFN Ratio** | 2.5 : 1 (40 : 16) | **1 : 1** (28 : 28) | **1 : 1** (28 : 28) | 1 : 1 (40 : 40) |
| **Recurrent : Attn Ratio** | 33 : 7 (17.5% mixers) | **6 : 1** (24 M2 + 4 Gated GQA, **14.3%**) | **3 : 1** (21 GDN-2 + 7 Gated GQA, **25%**) | 9 : 1 (36 M2 + 4 GQA, 10%) |
| **Final Layer** | Standalone Attention | `[Gated GQA + MoE]` *(trailing FFN)* | `[Gated GQA + MoE]` *(trailing FFN)* | Paired `[Mixer + MoE]` |
| **Recurrent State** | `d_state=16`, `24` heads | **`d_state=128`**, `48` heads (`d_head=64`) | **`gdn_n_heads=24`**, `d_k=d_v=64` (RoPE + trap.) | `d_state=128`, `48` heads |
| **Attention Mechanism** | Standard SDPA | **16 Q / 4 KV GQA**, **QK-Norm + SDPA Output Gate** | **16 Q / 4 KV GQA**, **QK-Norm + SDPA Output Gate** | 12 Q heads GQA |
| **MoE Granularity** | 64 top-8 + 1 shared (`moe_d_ff=1536`, 16L) | **32 top-4 + 1 shared** (`moe_d_ff=1024`, `shared=1024`, 28L) | **32 top-4 + 1 shared** (`moe_d_ff=1024`, `shared=1024`, 28L) | 64 top-6 + shared (`1024`, 40L) |
| **Engram Placement** | `[1, 15]` (~268M tables, 27% depth) | **`[2, 14]`** (7% & **50%** depth, **268.4M** tables / **271.6M** total) | **`[2, 14]`** (7% & **50%** depth, **268.4M** tables / **271.6M** total) | None |
| **Est. Active / Total** *(excl. Engram)* | ~710M / ~3.88B | **1.14B active / 4.84B total** (4.25×, `config/code-large-v2.yaml`) | **~0.95B active / ~4.4B total** (4.6×) | ~1.0B active / ~7.0B total |

### Key Architectural Justifications
1. **SDPA Output Gating + QK-Norm (NeurIPS 2025 Best Paper, Qwen Team):** Applying a query-dependent head-specific sigmoid gate directly after SDPA before $W_O$ ($\text{Output} = \sigma(Q W_g) \odot \text{SDPA}(Q, K, V)$) eliminates attention sinks and massive activations in hybrid layers for minimal parameter cost.
2. **`32 experts / top-4` over `64 experts / top-8` at 50B–70B tokens:** OLMoE's granularity ablation shows `32 top-4` captures ~85–90% of the fine-grained gain (+10% over `8 top-1`), whereas `64 top-8` adds only ~1–2% at double the routing/Metal-kernel fragmentation. Keeping total-to-active expansion at **4×–5×** (~4.84B total) preserves healthy per-parameter token exposure (~13–15 tok/total-param at 60B).
3. **Mamba-2 (`d_state=128`) vs. GDN-2 vs. Mamba-3 & Small-Rung A/B Freeze (`#489`):** Local matched-budget MLX small-rung ablation (`scripts/eval_v2_backbone_ablation.py`, recorded in `docs/benchmarks.md` §"Paired `[Mixer + MoE]` v2 backbone small-rung A/B gate (`#489`)") confirms both paired Gated-GQA arms beat the Drop-Upcycled sequential baseline on `code_recall` MRR (`0.3889` / `0.5278` vs `0.2778`). **`config/code-large-v2.yaml` (Option 1: paired Mamba-2 `d_state=128`, 6:1 Gated GQA)** is frozen as the Stage 3 MVP backbone (`174.38 tok/s` local decode = 90.3% of sequential baseline, 1.79× faster than unfused `paired_gdn2`, lowest `code_needle` CE `7.1707 nats`), while `paired_gdn2` (`val_bpb 4.1594`, `code_recall MRR 0.5278`) remains the primary `0.5.0` (`#605`) candidate pending a fused Metal/Triton GDN-2 decode kernel.

---

## 3. Pretraining Curriculum, Optimizer, RLVR & Quantization Summary

- **50B–70B 3-Stage WSD Curriculum (`#490`):**
  1. *Stable Core (75–80%):* 4k–8k context, Stack-v2 + Essential-Web + OpenWebMath/Proof-Pile-2 + Arch prose, **Tree-sitter AST-FIM** (`0.50` rate on code, [arXiv:2506.00204](https://arxiv.org/abs/2506.00204)).
  2. *Long-Context Mid-Training (10–15%):* 8k → 32k (RoPE base `10k → 1M` on attention), topologically sorted multi-file repos + repo-level FIM (`<|repo_name|>`, `<|file_sep|>`).
  3. *Annealing (10%):* Linear LR decay to 0 at 32k–64k on highest-quality code/textbooks/repo AST-FIM, with optional 2–3× OLMo-2 annealing checkpoint souping ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656)).
- **Hybrid Muon + AdamW (`#487`):** Muon on Mamba/GDN `out_proj` **only**, attention projections, MoE expert linears, and Engram `w_k`/`w_v`; AdamW on Mamba/GDN `in_proj`/`x_proj`, `conv1d`, `A_log`, `D`, `dt_bias`, routers (FP32), Engram tables (`3×–5×` LR, `wd=0.0`), embeddings, and norms. Enable `muon_rms_scale: true` (`0.2 * sqrt(max(m, n))`), `muon_weight_decay: 0.1`, and `qk_clip_threshold: 100.0`.
- **MoE RLVR (`#488`):** **Rollout Routing Replay (R3, [arXiv:2510.11370](https://arxiv.org/abs/2510.11370))** + **FP32 router logits** + **SAPO ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347))** or **GSPO (`epsilon = 3e-4–4e-4`, [arXiv:2507.18071](https://arxiv.org/abs/2507.18071))** + DAPO dynamic sampling ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) + Dr. GRPO ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)). Mount container test harnesses **read-only** outside writable workspaces ([arXiv:2603.07084](https://arxiv.org/abs/2603.07084)) and gate static/LSP rewards strictly behind passing unit tests + mutation/isomorphic perturbations ([arXiv:2604.15149](https://arxiv.org/abs/2604.15149), [arXiv:2605.30478](https://arxiv.org/abs/2605.30478)).
- **W4+KV8 Quantization (`#462`):** Use offline **MambaQuant KLT + Smooth-Fused** ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)) or **Quamba2** ([arXiv:2503.22879](https://arxiv.org/abs/2503.22879)) — **never plain Hadamard on Mamba-2** — with expert-balanced MoE calibration and a 32k–128k `code_needle.py` state-drift gate.
