# 01. Model Architecture

Gorgon is a from-scratch **hybrid SSM / Attention Mixture-of-Experts (MoE)** code model targeting high throughput on local hardware (Apple Silicon Metal and CUDA) and long-context code recall.

```mermaid
flowchart TD
  Tok["Token IDs (49,152 BPE)"] --> Emb["Token Embedding (d=1536)"]
  Emb --> B["28x Paired [Mixer + MoE] Blocks"]
  subgraph Block["Paired Block (block_mode: paired)"]
    direction TB
    N1["RMSNorm"] --> Mix["Mixer: Mamba-2 SSD (24L) or Gated GQA (4L, 14.3%)"]
    Mix --> Eng["Optional Engram Conditional N-gram Memory"]
    Eng --> R1["Residual / Block AttnRes"]
    R1 --> N2["RMSNorm"]
    N2 --> MoE["Sparse MoE: 32 top-4 routed + 1 shared SwiGLU"]
    MoE --> R2["Residual / Block AttnRes"]
  end
  B --> NF["Final RMSNorm"]
  NF --> Head["LM Head (tied/untied) + Sequential Soft-MTP Heads"]
```

---

## 1. Paired `[Mixer + MoE]` Backbone (`config/gorgon-0.1.0.yaml` / `config/code-large-v2.yaml`)

- **Dimensions (`0.1.0` shipped).** `d_model = 1536`, `n_layers = 28`, vocab `49,152` (`gorgon-tok` byte-level BPE).
- **Parameters.** `~1.14B` active, `~4.84B` backbone, and `~5.11B` total (including Engram tables).
- **Layer ratio.** 24 recurrent SSM mixer layers (`85.7%`) paired with 4 **Gated GQA** attention layers (`14.3%`) at evenly spaced depths for verbatim cross-file recall and needle retrieval up to 32k+ tokens.
- **Mamba-2 SSD mixer.** Multi-head selective state space with `dt_bias` initialized via inverse-softplus per-head timescales. The layer uses a chunked SSD scan for prefill and training, an $O(1)$ recurrent state step for decode, and strict `seg_ids` document-boundary resets.
- **Gated GQA attention.** Grouped-query attention with per-head **QK-Norm**, RoPE (`rope_base` scaled `10k -> 1M` during long-context mid-training), and **SDPA output gating** ($\sigma(W_g x) \odot \text{Attn}(x)$) to suppress attention sinks.

## 2. Sparse MoE and Loss-Free Balancing

- **Routing.** `32` routed SwiGLU experts (`top_k = 4`) plus `1` always-active shared expert (`shared_experts = 1`).
- **Load balancing.** Auxiliary-loss-free **ID Balancing** updates `moe_route_bias` per step using proportional-integral-derivative / quantile control with late-stage `gamma -> 0.0` annealing. An optional sequence-wise balance loss (`alpha = 1e-4`) can supplement the bias updates.
- **Stable LatentMoE (`0.5.0` option, `moe_latent_dim`).** Projects hidden states `d -> l`, runs `64 top-8` routed experts at latent width `l`, and applies post-aggregation `RMSNorm(l)` before `l -> d` up-projection. Shared experts remain at full width `d`.

## 3. Engram Conditional $N$-gram Memory (`use_engram: true`)

- **Mechanism.** Deterministic SplitMix64 (`0x474F52474F4E5F45`) multi-order $N$-gram hashing maps local token windows into prime-sized embedding tables (`1,048,573` rows for the scaled `20%` variant). Lookup outputs fuse with a context-gated residual projection and depthwise `conv1d`.
- **Efficiency.** Engram adds zero active FLOPs. Tables compress to per-row symmetric **INT8** (`< 1%` relative RMS error) and support host-memory `mmap` prefetching for local serving.

## 4. Block Attention Residuals (`use_block_attn_res: true`)

- Block Attention Residuals replace standard cumulative residual addition with $O(N \cdot d)$ depth-wise softmax attention over block-summarized residual banks (`attn_res_block_size`, `layer` or `sublayer` granularity). Weights compute in `fp32` with zero-initialized pseudo-queries for exact step-0 identity.

## 5. Multi-Token Prediction (`Soft-MTP`, `mtp_depth >= 1`)

- Sequential lightweight transformer or mixer draft heads predict $t+2, \dots, t+K$ from shifted embeddings and trunk hidden states.
- Training applies `KL(sg(q) || p_k)` soft-target gradient recovery (`mtp_soft_kl_weight`) so draft heads match trunk distributions. The matched draft heads drive lossless speculative decoding (`SuffixDecoding` → `Soft-MTP` cascade in `gorgon-serve`).

## 6. Option C GDN-2 Mixer Candidate (`0.5.0`, `#605`)

- **Phase-Rotated Trapezoidal Gated DeltaNet-2 (`gdn2`).** A decoupled erase/write delta-rule recurrence with RoPE phase rotation and hardened `_safe_l2_norm` stability. It showed stronger $S_5$, Parity, and ModArith state-tracking length extrapolation than Mamba-2. `0.5.0` targets from-scratch pretraining of `gdn2` in Rust `gorgon-train` and `gorgon-kernels`.
