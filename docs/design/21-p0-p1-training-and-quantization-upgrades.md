# P0 & P1 Training, MoE, RLVR & Quantization Upgrades

[← Index](README.md)

**Status:** Adopted design plan (target: implement behind config flags and verify on `code-small-dense` / `code-small-moe` before launching the 50B–70B MVP pretraining run).

This document captures the adopted **P0** (drop-in training, MoE, optimizer, and RLVR upgrades) and **P1** (architecture & quantization upgrades) from the 2025–2026 literature review, mapped directly onto Gorgon's existing modules.

---

## 1. Overview & Target Modules

```mermaid
flowchart LR
    subgraph P0["P0: Drop-in Training & RLVR Upgrades"]
        A["GSPO + DAPO Dynamic Sampling<br/>(src/train/grpo.py)"]
        B["Drop-Upcycling<br/>(src/train/upcycle.py)"]
        C["Global-Batch & Quantile Balancing<br/>(src/train/moe_balance.py)"]
        D["Polar Express + MuonClip QK-clip<br/>(src/model/cuda_muon.py)"]
    end

    subgraph P1["P1: Architecture & Quantization Upgrades"]
        E["Engram Conditional Memory<br/>(docs/design/19-engram-conditional-memory.md)"]
        F["Quamba2 / MambaQuant W4+KV8 Rotations<br/>(src/serve/, swift/engine/)"]
        G["Soft-MTP KL Gradient Recovery<br/>(src/model/ MTP heads)"]
    end

    P0 --> GATE["Small-Rung Ablation Gate<br/>(code-small-dense / code-small-moe)"]
    P1 --> GATE
    GATE --> MVP["MVP Pretrain & Post-Train<br/>(code-large-a, 50B-70B tokens)"]
```

---

## 2. P0 Upgrades (Training, MoE & RLVR)

### P0.1 — GSPO / SAPO + Rollout Routing Replay (R3) + DAPO (`src/train/grpo.py`)
- **Primary sources:** *Group Sequence Policy Optimization* (Qwen Team, [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); *Rollout Routing Replay (R3)* ([arXiv:2510.11370](https://arxiv.org/abs/2510.11370)); *Soft Adaptive Policy Optimization (SAPO)* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)).
- **Problem:** Token-level importance ratios in vanilla GRPO cause high-variance gradient spikes, and even standalone GSPO remains vulnerable to MoE training-inference routing mismatch without routing replay.
- **Change (`#488`):**
  - Replace token-level importance ratio $\rho_{i,t}$ with **sequence-level length-normalized geometric mean** ratio:
    $$s_i(\theta) = \exp\!\left(\frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})}\right)$$
    and apply tight sequence-level clipping bounds (**$\epsilon \approx 3\times 10^{-4}$ to $4\times 10^{-4}$** per [arXiv:2507.18071](https://arxiv.org/abs/2507.18071), *not* token-level `0.2 / 0.28`), or enable **SAPO** ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)) smooth asymmetric soft gating.
  - Add **Rollout Routing Replay (R3)** ([arXiv:2510.11370](https://arxiv.org/abs/2510.11370)): cache top-$k$ expert masks during rollout decode and replay them during training forward while keeping router softmax gradients live, paired with **FP32 router logits** and train-vs-rollout KL telemetry.
  - Add **DAPO dynamic sampling**: filter out zero-variance rollout groups (all pass or all fail) before gradient updates.
  - Remove group-std division bias (`Dr. GRPO`) when advantageous on variable-length code rollouts.
  - Gate all static/LSP/linter rewards strictly behind functional execution pass/fail ([arXiv:2605.30478](https://arxiv.org/abs/2605.30478)) and mount container test suites read-only outside writable workspaces ([arXiv:2603.07084](https://arxiv.org/abs/2603.07084)).
- **Verification:** Unit tests for sequence-level `3e-4–4e-4` clip math, R3 mask replay with live router gradients, SAPO soft gating, zero-variance group filtering, and finite MoE routing stability over multi-step synthetic RLVR rollouts.

### P0.2 — Drop-Upcycling vs. From-Scratch MoE (`src/train/upcycle.py`)
- **Primary sources:** *Drop-Upcycling: Training Sparse Mixture of Experts with Partial Re-initialization* (Nakamura et al., [arXiv:2502.19261](https://arxiv.org/abs/2502.19261)); *Scaling Laws for Upcycling MoE* (Liew et al., ICML 2025, [arXiv:2502.03009](https://arxiv.org/abs/2502.03009)).
- **Problem:** Replicating dense FFN weights identically (or with tiny Gaussian jitter) into $E$ MoE experts leaves experts symmetric for many steps, delaying specialization. Furthermore, when $D_2 \gg D_1$ (e.g., 2B dense → 50B–70B MoE), [arXiv:2502.03009](https://arxiv.org/abs/2502.03009) shows from-scratch MoE catches up and beats upcycling without forcing narrow dimension-locked shapes (`#489`).
- **Change:**
  - Add `--drop-reinit-frac` (default `0.0` for backward compatibility; lock to **`0.5`** per [arXiv:2502.19261](https://arxiv.org/abs/2502.19261) whenever upcycling is used) to `upcycle_dense_to_moe()` in `src/train/upcycle.py`.
  - For each routed expert $e \in \{0, \dots, E-1\}$, re-initialize a deterministic, per-expert seeded subset of FFN rows/columns (keeping the shared expert intact) to break symmetry at step 0 while retaining dense FFN knowledge.
  - Benchmark Drop-Upcycling (`r=0.5`) directly against **from-scratch wider paired MoE** (`#489`) before Stage 3 cloud spend.
- **Verification:** Determinism test (same seed → byte-identical weights), upcycle compatibility gate, and faster expert divergence on `src/eval/routing_poc_run.py`.

### P0.3 — Global-Batch & ID / Exact Quantile Load Balancing (`src/train/moe_balance.py`)
- **Primary sources:** *Demons in the Detail: Load Balancing Loss* ([arXiv:2501.11873](https://arxiv.org/abs/2501.11873)); *Exact Quantile Balancing + LEI* ([arXiv:2609.28053](https://arxiv.org/abs/2609.28053)); *ID Balancing (PID without oscillatory P)* ([arXiv:2609.39137](https://arxiv.org/abs/2609.39137)); *DeepSeek-V3* ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).
- **Problem:** Micro-batch load balancing forces uniform routing within single sequences/documents, suppressing domain specialization (e.g., TypeScript vs. SQL vs. prose). Pure proportional quantile updates oscillate across discrete top-$k$ boundaries.
- **Change (`#491`):**
  - Accumulate expert load counts across the **entire global batch** (and `all_reduce` under FSDP2/EP) before applying bias updates.
  - Add config-gated `moe_balance_mode: "sign" | "quantile" | "id"` in `MambaConfig` (`"sign"` default for backward compatibility), preferring **ID Balancing** (magnitude-aware Integral + conditional Derivative, no oscillatory $P$ term) or EQB+LEI.
  - Pair with optional tiny **sequence-wise balance loss ($\alpha = 10^{-4}$)** and **late-stage $\gamma \to 0.0$ annealing** over the final ~3.5–5% of tokens.
- **Verification:** Synthetic skewed-domain routing tests verifying high domain specialization alongside balanced global utilization without token dropping.

### P0.4 — Polar Express, MuonClip `QK-clip` & SSM `in_proj` Exclusion (`src/model/cuda_muon.py`, `src/model/blocks.py`)
- **Primary sources:** *Moonlight* ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)); *The Polar Express* ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)); *Kimi K2 / MuonClip* ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)); *Muon Meets Mamba* ([arXiv:2608.03941](https://arxiv.org/abs/2608.03941)).
- **Change (`#487`):**
  - Replace fixed 5-step Newton-Schulz coefficients with **Polar Express** minimax-optimal per-iteration polynomial coefficients (BF16-safe, faster convergence).
  - **Exclude Mamba `in_proj` and `x_proj` from `is_muon_param`** per *Muon Meets Mamba* ([arXiv:2608.03941](https://arxiv.org/abs/2608.03941)): applying Muon to fused `in_proj` hurts validation loss; route only Mamba/GDN `out_proj`, sparse attention projections, MoE expert linears, and Engram `w_k`/`w_v` to Muon (keep `in_proj`/`x_proj`, embeddings, norms, routers, SSM `A_log`/`D`/`dt_bias`/`conv1d`, and Engram tables on AdamW).
  - Enable **Moonlight RMS update-norm scaling** (`muon_rms_scale: true`, `0.2 * sqrt(max(m, n))`) and decoupled weight decay (`0.1`) so Muon shares AdamW LR directly.
  - Enable **MuonClip (`qk_clip_threshold: 100.0`)** on the hybrid attention layers and monitor first-MoE-layer `MaxVio`/`MinVio` load span.
- **Verification:** CPU/CUDA unit tests for Polar Express orthogonality accuracy in BF16 vs NS-5, and `QK-clip` trigger/no-op behavior.

---

## 3. P1 Upgrades (Architecture & Quantization)

### P1.1 — Engram Conditional Memory
- **Spec:** See [19-engram-conditional-memory.md](19-engram-conditional-memory.md) (`arXiv:2601.07372`).
- **Action:** Implement behind `use_engram: false` in `src/model/blocks.py`, `mlx_backend.py`, and `cuda_backend.py`; pass fp32 `forward`/`step`, `reset_mask`, and MLX-vs-CUDA parity; ablate BPB + `code_recall.py` on `config/code-small-dense.yaml`.

### P1.2 — Quamba2 / MambaQuant KLT & Smooth-Fused Rotations for W4+KV8 (`#462`, `src/serve/`, `swift/engine/`)
- **Primary sources:** *Quamba2* ([arXiv:2503.22879](https://arxiv.org/abs/2503.22879)); *MambaQuant* ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)).
- **Problem:** Naive 4-bit quantization degrades Mamba-2 by >20% due to heavy-tailed projection outliers and recursive error amplification in the selective scan. Crucially, *MambaQuant* ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)) proves **plain QuaRot-style Hadamard rotations also fail on Mamba-2** because parallel scan amplifies channel-wise variance heterogeneity.
- **Precision & Rotation Policy:**
  - **`dt` (`dt_proj` / `dt_bias`), `A_log`, `D`, `conv1d`, recurrent state `h`:** Keep in **FP16/BF16 or FP32** (tiny parameter/memory footprint; extreme sensitivity).
  - **`B`, `C` projections:** Per-state-group **INT8** if quantized; otherwise FP16.
  - **`in_proj`, `out_proj`, MoE expert linears:** **W4** (group size 64) preceded by offline **KLT-Enhanced + Smooth-Fused rotations** (*MambaQuant*) or **offline channel sorting + compute-invariance rearrangement** (*Quamba2*) folded into adjacent weights (zero runtime rotation latency; **forbid plain Hadamard on Mamba-2**). Use **expert-balanced calibration sampling** for MoE W4 linears.
  - **Tied embedding / LM head & Attention KV cache:** **INT8** (`--head-bits 8`, `KV8`).
- **Verification:** Extend `src/conformance/quant_parity.py` and `src/eval/` to assert W4+KV8 perplexity degradation stays within **≤ 2% relative BPB** of FP16 *and* passes **32k–128k `code_needle.py` state-drift parity**.

### P1.3 — Soft-MTP Gradient Recovery (MTP Heads)
- **Primary source:** *Multi-Token Prediction Done Right (Soft-MTP)* (Jayden Teoh, Oct 2026, [arXiv:2610.38331](https://arxiv.org/abs/2610.38331)).
- **Action:** When training MTP draft heads (`#356` / `#446`), adopt KL gradient-recovery straight-through routing (`lambda_MTP = 1.0`, validated across 167M–1.2B params) so auxiliary MTP loss does not inject noisy residual gradients into the primary next-token prediction trunk, and measure real speculative acceptance rates on trained code checkpoints. Post-Stage 4 (`#595`), fine-tune the `Soft-MTP` head with a frozen trunk on `50M–150M` on-policy self-generated `<think>` + code-edit + tool-call tokens to align draft acceptance with the post-RLVR distribution, and enforce `--mtp-max-ctx` (`32768`, `#593`) in `gorgon-serve` so `SuffixDecoding` handles long contexts alone.
- **Baseline measurement (`#446`):** Reproducible local measurement via `scripts/eval_mtp_code_bench.py` (`results/mtp_code_benchmark.json`) on `eval_sets/humaneval_ts/humaneval_ts.jsonl` with a 108k-param local Soft-MTP checkpoint (`mtp_depth=1`, `mtp_soft_kl_weight=1.0`, 120 steps on clean-license `eval_sets/code_recall/fixture_repo.jsonl`) achieved **28.25%** draft acceptance (`139/492`, 100% greedy-equivalent, `meets_60pct_claim: false`). Issue `#356`'s `>60%` real-code acceptance claim remains **unverified** pending full-scale MTP checkpoint training with Soft-MTP KL gradient recovery.

---

## 4. Rollout Order

1. **Batch 1 (No architecture break):** P0.4 (Polar Express + `QK-clip`), P0.3 (Global-Batch + Quantile Balancing), P0.2 (Drop-Upcycling), P0.1 (GSPO + DAPO).
2. **Batch 2 (Small-rung ablation):** P1.1 (Engram behind `use_engram: false`) + P1.3 (Soft-MTP).
3. **Batch 3 (Deployment quantization):** P1.2 (Quamba2/MambaQuant rotations for W4+KV8 once real POC/MVP weights exist).
