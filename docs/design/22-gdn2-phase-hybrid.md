# Phase-Rotated Gated DeltaNet-2 Hybrid (Future Backbone Option C)

[← Index](README.md)

**Status:** Research / `0.5.0` (`#605`) from-scratch backbone ablation candidate (gated behind small-rung A/B and extended recall verification `#599` from `0.2.0` against Mamba-2; does not block `0.1.0`–`0.4.0` delivery).

> **0.1.0+ Attention Alignment (`24-architecture-research-review.md`):** Gorgon's locked sparse attention companion is **Gated GQA** (`16 Q / 4 KV`, `head_dim=96`, QK-Norm + SDPA Output Gate) rather than legacy `MLA` referenced in early sections below. On the `28L` `d_model=1536` paired backbone, moving from `6:1` (`4` GQA layers in `0.1.0`) to `3:1` (`7` GQA layers in Option C) scales the 131K KV cache from `0.805 GB → 1.409 GB` FP16 (`0.403 GB → 0.705 GB` KV8).

This specification defines **Option C** — a unified recurrent token mixer that uses **Gated DeltaNet-2 (GDN-2)** as the single recurrent backbone and incorporates **Mamba-3's** two highest-leverage mathematical upgrades (**complex/RoPE phase rotation** and **trapezoidal input discretization**) while keeping Gorgon's architecture to **two** token-mixer primitives (`GDN-2` + sparse `Gated GQA` / `MLA` attention) instead of maintaining three separate recurrent/attention stacks.

---

## 1. Rationale: Why Option C Over a 3-Mixer Mamba-3 + GDN-2 Stack

| Design | Token Mixers | Strengths | Tradeoffs |
|---|---|---|---|
| **Mamba-2 + MLA** *(current)* | 2 | Proven on Gorgon's seam, `mamba-ssm` CUDA + MLX parity, lowest risk. | Scalar decay can saturate on multi-key associative overwriting at 64k–256k. |
| **Mamba-3 + GDN-2 + MLA** *(Option A)* | 3 | Separate compact SSM + associative delta-rule layers. | High maintenance cost across MLX, CUDA, quantization, and conformance; Mamba-3 lacks mature Metal/CUDA kernels. |
| **Phase-Rotated GDN-2 + MLA** *(Option C)* | **2** | Captures GDN-2's multi-key associative recall **and** Mamba-3's phase/state-tracking in one recurrent primitive; builds on mature `fla` (CUDA) and `fla-mlx` (Metal) kernels. | Larger per-head matrix state ($d_k \times d_v$) than Mamba-3 MIMO, though still $O(1)$ in sequence length. |

---

## 2. Block Data Flow & Equations

```mermaid
flowchart TD
    X["RMSNorm(h_t) [B, L, d_model]"] --> PROJ["Input projections: q, k, v, alpha (decay), b (erase), w (write), g (out gate)"]
    PROJ --> CONV["Short causal depthwise Conv1D (width 4, reset-masked) + SiLU on q, k, v"]
    CONV --> NORM["L2-normalize q, k per head"]
    NORM --> ROT["Complex / RoPE phase rotation on q_t, k_t (Mamba-3 phase tracking)"]
    ROT --> TRAP["Optional trapezoidal write blend: v_bar_t = (1 - gamma) * v_t + gamma * v_{t-1}"]
    TRAP --> GDN["Gated DeltaNet-2 Recurrence (WY chunkwise parallel scan / 1-step update)"]
    GDN --> GATE["RMSNorm(y_t) * SiLU(g_t)"]
    GATE --> OUT["Output projection -> residual add"]
```

### Per-Head Recurrent Update (Single Step `t`)

For head state $S_t \in \mathbb{R}^{d_k \times d_v}$ (zeroed on `reset_mask[b, t] == True`):

1. **L2 normalization & phase rotation (Mamba-3 state-tracking):**
   $$\tilde{q}_t = \text{RoPE}_\theta\!\left(\frac{q_t}{\|q_t\|_2}\right), \qquad \tilde{k}_t = \text{RoPE}_\theta\!\left(\frac{k_t}{\|k_t\|_2}\right)$$
   *(Unit-norm keys guarantee that the rank-1 Householder/delta-rule contraction stays spectrally bounded and cannot explode over 256k-token rollouts.)*
2. **Optional trapezoidal write discretization (Mamba-3 expressivity):**
   $$\bar{v}_t = (1 - \gamma_t)\, v_t + \gamma_t\, v_{t-1} \qquad (\text{with } v_{t-1} = 0 \text{ when } \text{reset\_mask}_t = \text{True})$$
3. **Decoupled erase & write GDN-2 state update:**
   $$S_t = S_{t-1}\,\text{diag}(\alpha_t) - \left(S_{t-1} \tilde{k}_t\right) \left(b_t \odot \tilde{k}_t\right)^\top + \tilde{k}_t \left(w_t \odot \bar{v}_t\right)^\top$$
   where $\alpha_t \in (0, 1)$ is the exponential decay gate, $b_t \in (0, 2)$ is the channel-wise **erase** gate, and $w_t \in (0, 2)$ is the decoupled channel-wise **write** gate.
4. **Readout:**
   $$y_t = S_t^\top \tilde{q}_t, \qquad \text{out}_t = W_O \left(\text{RMSNorm}(y_t) \odot \text{SiLU}(g_t)\right)$$

- **Chunkwise parallel prefill:** Uses the standard WY representation for chunkwise parallel GDN scans (chunk size `Q = 64`), matching Gorgon's existing `chunk_size` convention and `forward == step` parity contract.

---

## 3. Config Schema (`src/model/blocks.py`)

Gated via a `recurrent_mixer` selector in `MambaConfig` (default `"mamba2"` so all existing configs remain byte-identical):

```yaml
recurrent_mixer: "gdn2"          # "mamba2" (default) | "gdn2"
gdn_n_heads: 12                  # d_model = 768 -> d_k = d_v = 64
gdn_head_dim: 64                 # per-head state is 64 x 64 = 4,096 fp32 floats
gdn_use_rope_phase: true         # apply complex/RoPE rotation to normalized q, k
gdn_use_trapezoidal: true        # enable 2-tap trapezoidal write discretization
gdn_conv_width: 4                # short causal conv on q, k, v (reset-masked)
attn_every: 4                    # 3:1 (25%) Gated GQA/MLA — matches Qwen3-Next/Qwen3.5/Kimi Linear consensus (ablate 4 vs 8)
attn_output_gate: true           # SDPA output gate sigmoid(Q W_g) + QK-Norm to eliminate hybrid attention sinks (#489)
```

### Recurrent State Footprint (`d_model = 768`, 33 recurrent layers in `code-large-a`)
- Per layer: `12 heads × 64 × 64 × 4 bytes (fp32)` = **196 KB/layer**.
- Total across 33 recurrent layers: **~6.48 MB** (constant $O(1)$ at 64k, 128k, and 256k context — virtually identical to Gorgon's current ~6.23 MB Mamba-2 state).
- Extra per-layer `step()` state: `conv_state` (width 3) + `prev_v` (1 vector if `gdn_use_trapezoidal: true`) + integer `pos_offset` (for RoPE phase).

---

## 4. Kernel & Hardware Plan

| Backend | Implementation Path | Notes |
|---|---|---|
| **CUDA (`cuda_backend.py`)** | Reference pure-PyTorch chunkwise WY scan (CPU parity) + **`flash-linear-attention` (`fla`)** Triton kernels on GPU (`pip install -e ".[dev,data,cuda-fla]"`, `#531`) | Lazy auto-detection via `_fla_chunk_gdn()` / `_fla_recurrent_gdn()` (`fla_status()` inspection; `GORGON_DISABLE_FLA=1`/`true`/`yes` kill-switch) with native `cu_seqlens` varlen document-boundary packing (`_seg_ids_to_cu_seqlens`). |
| **MLX (`mlx_backend.py`)** | Reference MLX chunkwise scan + optional custom `mx.fast.metal_kernel` (following `fla-mlx` block-parallel pattern) | Preserves fp32 `~1e-4` `forward == step` and MLX-vs-CUDA conformance gates. |
| **Quantization (W4+KV8)** | Keep recurrent state `S_t`, decay `alpha_t`, erase/write gates `b_t, w_t`, and `conv1d` in FP16/FP32; apply W4 + outlier rotations to `in_proj` / `out_proj` | Mirrors Quamba2/MambaQuant sensitivity rules in [21-p0-p1-training-and-quantization-upgrades.md](21-p0-p1-training-and-quantization-upgrades.md). |

### Option C Phase-Rotation Factoring in FLA (`#531` Spike Conclusion)

FLA's `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule` are real-valued kernels, and **no custom Triton kernel fork is required** to run Option C Phase-Rotated Trapezoidal GDN-2 through them (also recorded in [25-training-and-serving-frameworks-audit.md](25-training-and-serving-frameworks-audit.md) §3):

1. **Pre-scan RoPE phase rotation:** Applying $R(\theta_t) \in SO(d_k)$ to L2-normalized $q_t, k_t$ is an $O(B L d)$ real-valued elementwise transform that preserves $\|\tilde{q}_t\|_2 = \|\tilde{k}_t\|_2 = 1$ (with per-document position resets when `seg_ids` is present).
2. **Pre-scan trapezoidal write blend:** $\bar{v}_t = (1 - \gamma_t) v_t + \gamma_t v_{t-1}$ (zeroed across document boundaries and `reset_mask`) produces a real-valued $\bar{v}_t \in \mathbb{R}^{d_v}$.
3. **Algebraic equivalence with FLA's gated delta rule:** Passing $g_t = \log(\alpha_t)$, $\beta_t = b_t$, and $v^{\text{fla}}_t = (w_t / b_t)\,\bar{v}_t$ reproduces Gorgon's decoupled erase/write update $S_t = \alpha_t S_{t-1}(I - b_t \tilde{k}_t \tilde{k}_t^\top) + w_t \tilde{k}_t \bar{v}_t^\top$ exactly in fp32 (`rtol=1e-4, atol=1e-5`). When $\min(b) < 10^{-2}$, `GDN2Block` automatically falls back to the exact pure-PyTorch WY scan / 1-step recurrence to avoid `w / b` division amplification.

---

## 5. Ablation Gate (Before Replacing Mamba-2)

Run a matched-budget A/B test on `config/code-small-dense.yaml` (`recurrent_mixer: "mamba2"` vs `"gdn2"`):
1. **Retrieval win:** Measurably higher accuracy on `src/eval/code_needle.py` (multi-key symbol recall at 8k–64k) and `src/eval/code_recall.py`.
2. **Perplexity parity or win:** Equal or better held-out TypeScript validation **BPB**.
3. **Local speed floor:** Local decode tok/s within **≥ 85%** of Mamba-2 at `L=2048` and faster/higher-accuracy at `L=16k+`.
4. **Conformance:** Passes fp32 `forward == step`, `reset_mask` doc-boundary, and MLX-vs-CUDA parity gates.
5. **State-tracking, $16\times$ state-norm, & scalar stability verification (`#484`):** Verified via `scripts/eval_state_tracking.py` and `tests/test_state_tracking.py` (see `docs/benchmarks.md`). On Parity ($\mathbb{Z}_2$, `L_train=16`, 300 steps), `gdn2` achieves `1.000` exact-sequence accuracy at `1x`/`2x` and `0.993` token (`0.930` exact) at `4x` (`L=64`), separating cleanly from scalar-decay `mamba2` (`0.738` token / `0.031` exact at `1x`, collapsing to `0.554` / `0.000` at `4x`). Across $1\times \to 16\times$ context lengths (`L=16..256`), `gdn2` recurrent state norms $\|S_t\|_F$ stay bounded (`3.11 -> 3.43`, max growth `1.18x`) under both `prefill` and `step`, and `_safe_l2_norm` eliminates fp32 `q * q` overflow at `|q| = 1e20` while remaining bit-identical for `max(|q|) <= 1.0`.
