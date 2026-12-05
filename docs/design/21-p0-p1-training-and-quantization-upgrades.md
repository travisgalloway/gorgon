# P0 & P1 Training, MoE, RLVR & Quantization Upgrades

[← Index](README.md)

**Status:** Adopted design plan (target: implement behind config flags and verify on `code-small-dense` / `code-small-moe` before launching the 50B–70B MVP pretraining run).

This document captures the adopted **P0** (drop-in training, MoE, optimizer, and RLVR upgrades) and **P1** (architecture & quantization upgrades) from the 2025–2026 literature review, mapped directly onto Monica's existing modules.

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

### P0.1 — GSPO + DAPO Dynamic Sampling (`src/train/grpo.py`)
- **Primary sources:** *Group Sequence Policy Optimization* (Qwen Team, [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); *GRPO, Dr. GRPO, and DAPO* ([arXiv:2607.00152](https://arxiv.org/abs/2607.00152)).
- **Problem:** Token-level importance ratios in vanilla GRPO cause high-variance gradient spikes and catastrophic MoE routing collapse during RLVR without routing-replay hacks.
- **Change:**
  - Replace token-level importance ratio $\rho_{i,t}$ with **sequence-level length-normalized geometric mean** ratio:
    $$s_i(\theta) = \exp\!\left(\frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})}\right)$$
    and apply sequence-level clipping with asymmetric `clip-higher` bounds (e.g. $\epsilon_{\text{low}} = 0.2$, $\epsilon_{\text{high}} = 0.28$) to preserve policy entropy.
  - Add **DAPO dynamic sampling**: filter out zero-variance rollout groups (all pass or all fail) before gradient updates.
  - Remove group-std division bias (`Dr. GRPO`) when advantageous on variable-length code rollouts.
  - Gate all static/LSP/linter rewards strictly behind functional execution pass/fail so static penalties cannot induce short, trivial, lint-clean degeneration.
- **Verification:** Unit tests for sequence-level ratio/clip math, zero-variance group filtering, and finite MoE routing stability over multi-step synthetic RLVR rollouts.

### P0.2 — Drop-Upcycling (`src/train/upcycle.py`)
- **Primary source:** *Drop-Upcycling: Training Sparse Mixture of Experts with Partial Re-initialization* (Nakamura et al., [arXiv:2502.19261](https://arxiv.org/abs/2502.19261)).
- **Problem:** Replicating dense FFN weights identically (or with tiny Gaussian jitter) into $E$ MoE experts leaves experts symmetric for many steps, delaying specialization.
- **Change:**
  - Add `--drop-reinit-frac` (default `0.0` for backward compatibility; recommended `0.2`–`0.5` for upcycle runs) to `upcycle_dense_to_moe()` in `src/train/upcycle.py`.
  - For each routed expert $e \in \{0, \dots, E-1\}$, re-initialize a deterministic, per-expert seeded subset of FFN rows/columns (keeping the shared expert intact) to break symmetry at step 0 while retaining dense FFN knowledge.
- **Verification:** Determinism test (same seed → byte-identical weights), upcycle compatibility gate, and faster expert divergence on `src/eval/routing_poc_run.py`.

### P0.3 — Global-Batch & Exact Quantile / PID Load Balancing (`src/train/moe_balance.py`)
- **Primary sources:** *Demons in the Detail: Load Balancing Loss* ([arXiv:2501.11873](https://arxiv.org/abs/2501.11873)); *Exact Quantile Balancing* ([arXiv:2609.28053](https://arxiv.org/abs/2609.28053)); *ID Balancing (PID)* ([arXiv:2609.29053](https://arxiv.org/abs/2609.29053)).
- **Problem:** Micro-batch load balancing forces uniform routing within single sequences/documents, suppressing domain specialization (e.g., TypeScript vs. SQL vs. prose).
- **Change:**
  - Accumulate expert load counts across the **entire global batch** (and `all_reduce` under FSDP2/EP) before applying bias updates.
  - Add config-gated `moe_balance_mode: "sign" | "quantile" | "pid"` in `MambaConfig` (`"sign"` default for backward compatibility), implementing exact global-batch quantile margin updates and PID integral/derivative damping for 64+ expert stability.
- **Verification:** Synthetic skewed-domain routing tests verifying high domain specialization alongside balanced global utilization without token dropping.

### P0.4 — Polar Express & MuonClip `QK-clip` (`src/model/cuda_muon.py`)
- **Primary sources:** *Moonlight* ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)); *The Polar Express* ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)); *Kimi K2 / MuonClip* ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)).
- **Change:**
  - Replace fixed 5-step Newton-Schulz coefficients with **Polar Express** minimax-optimal per-iteration polynomial coefficients (BF16-safe, faster convergence).
  - Verify decoupled weight decay + RMS update-norm scaling across heterogeneous 2D matrix shapes (`is_muon_param` stays strictly 2D hidden projections; embeddings, norms, routers, and SSM `A_log`/`D`/`dt_bias`/`conv1d` stay on AdamW).
  - Add optional **MuonClip (`qk_clip_threshold`, e.g. `100.0`)** on the 12.5% hybrid attention layers: adaptively rescale $W_Q, W_K$ head projections whenever max pre-softmax attention logits exceed the threshold.
- **Verification:** CPU/CUDA unit tests for Polar Express orthogonality accuracy in BF16 vs NS-5, and `QK-clip` trigger/no-op behavior.

---

## 3. P1 Upgrades (Architecture & Quantization)

### P1.1 — Engram Conditional Memory
- **Spec:** See [19-engram-conditional-memory.md](19-engram-conditional-memory.md) (`arXiv:2601.07372`).
- **Action:** Implement behind `use_engram: false` in `src/model/blocks.py`, `mlx_backend.py`, and `cuda_backend.py`; pass fp32 `forward`/`step`, `reset_mask`, and MLX-vs-CUDA parity; ablate BPB + `code_recall.py` on `config/code-small-dense.yaml`.

### P1.2 — Quamba2 / MambaQuant Rotations for W4+KV8 (`src/serve/`, `swift/engine/`)
- **Primary sources:** *Quamba2* ([arXiv:2503.22879](https://arxiv.org/abs/2503.22879)); *MambaQuant* ([arXiv:2501.13484](https://arxiv.org/abs/2501.13484)).
- **Problem:** Naive 4-bit quantization degrades Mamba-2 by >20% due to heavy-tailed projection outliers and recursive error amplification in the selective scan.
- **Precision & Rotation Policy:**
  - **`dt` (`dt_proj` / `dt_bias`), `A_log`, `D`, `conv1d`, recurrent state `h`:** Keep in **FP16/BF16 or FP32** (tiny parameter/memory footprint; extreme sensitivity).
  - **`B`, `C` projections:** Per-state-group **INT8** if quantized; otherwise FP16.
  - **`in_proj`, `out_proj`, MoE expert linears:** **W4** (group size 64) preceded by offline **Hadamard / Smooth-Fused / KLT rotations** folded into adjacent weights to suppress activation outliers.
  - **Tied embedding / LM head & Attention KV cache:** **INT8** (`--head-bits 8`, `KV8`).
- **Verification:** Extend `src/conformance/quant_parity.py` and `src/eval/` to assert W4+KV8 perplexity degradation stays within **≤ 2% relative BPB** of FP16 on `code-small-dense` / `code-small-moe`.

### P1.3 — Soft-MTP Gradient Recovery (MTP Heads)
- **Primary source:** *Multi-Token Prediction Done Right (Soft-MTP)* (Oct/Nov 2026).
- **Action:** When training MTP draft heads (`#356` / `#446`), adopt KL gradient-recovery weighting so auxiliary MTP loss does not inject noisy residual gradients into the primary next-token prediction trunk, and measure real speculative acceptance rates on trained code checkpoints.

---

## 4. Rollout Order

1. **Batch 1 (No architecture break):** P0.4 (Polar Express + `QK-clip`), P0.3 (Global-Batch + Quantile Balancing), P0.2 (Drop-Upcycling), P0.1 (GSPO + DAPO).
2. **Batch 2 (Small-rung ablation):** P1.1 (Engram behind `use_engram: false`) + P1.3 (Soft-MTP).
3. **Batch 3 (Deployment quantization):** P1.2 (Quamba2/MambaQuant rotations for W4+KV8 once real POC/MVP weights exist).
