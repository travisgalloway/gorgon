# Engram Conditional Memory

[← Index](README.md)

**Status:** Implemented (`#461`, gated behind `use_engram: false` across `src/model/blocks.py`, `src/model/engram.py`, `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `src/model/backend.py`, and `src/model/cuda_distributed.py`). Local Apple Silicon decode overhead verified at **1.66%** (< 2% gate) on `config/code-small-dense.yaml` (`scripts/eval_engram_ablation.py`).

This specification defines an optional **Engram conditional $N$-gram memory** module for Gorgon's SSM / Transformer MoE hybrid architecture, adapted from DeepSeek's Engram (`arXiv:2601.07372`) for Gorgon's code model (`config/code-large-v2.yaml`, `d_model = 1536`, `engram_layers = [2, 14]`; originally prototyped on `d_model = 768`).

---

## 1. Motivation

Code and technical prose contain a high density of static, local patterns — language keywords, standard-library signatures, common import idioms, type annotations, and boilerplate. In a compact active-parameter budget (~100M–710M active params), memorizing these static patterns consumes Mamba-2 recurrent capacity and MoE expert width that is better spent on cross-file reasoning and algorithmic structure.

**Engram** offloads local static lookup to a sparse, hashed $N$-gram embedding table:
- **$O(1)$ lookup per token:** Each token fetches only `len(orders) * n_heads` embedding rows (~1–4 KB/token), adding **< 0.2% FLOPs** and **< 0.001% memory bandwidth** during batch-1 decode.
- **Zero-risk default:** Config-gated (`use_engram: false`), leaving every existing config, checkpoint, and parity test byte-identical when disabled.
- **Exact seam compatibility:** Preserves `ModelInterface`'s `forward == step`, `prefill == decode`, and `reset_mask` document-boundary invariants across MLX, CUDA, and future native runtimes.

---

## 2. Placement & Data Flow

Engram is injected at a small set of layers (`engram_layers`, targeting ~7% and **~50% depth** — e.g. **`[2, 14]`** on the 28-layer paired v2 MVP or **`[2, 28]`** on 56-layer sequential configs, matching DeepSeek's `[2, 15]` on 30 layers; see [24-architecture-research-review.md](24-architecture-research-review.md)) **before** the layer's Mamba / Attention / MoE block. Placing the first Engram layer after layer `0` ensures the incoming residual stream $h_t$ has already passed through one contextual layer and can meaningfully gate the retrieved $N$-gram embeddings, while placing the second near 50% depth avoids clustering both tables in the first quarter of the network.

```mermaid
flowchart TD
    T["token_ids [B, L] + reset_mask [B, L]"] --> NG["Boundary-safe N-gram extraction (orders = 2, 3)"]
    NG --> H["Deterministic K-head uint64 prime hash"]
    H --> G["Sparse embedding gather & concat -> e_t"]
    G --> WK["k_t = W_K e_t"]
    G --> WV["v_t = W_V e_t"]
    HT["Incoming hidden state h_t"] --> GATE["alpha_t = sigmoid(RMSNorm(h_t) . RMSNorm(k_t) / sqrt(d_model))"]
    WK --> GATE
    GATE --> MUL["u_t = alpha_t * v_t"]
    WV --> MUL
    MUL --> CONV["Causal depthwise Conv1D (width 4, reset-masked) + SiLU"]
    MUL --> ADD["out_t = u_t + SiLU(Conv1D(RMSNorm(u_t)))"]
    CONV --> ADD
    ADD --> RES["Residual add: h_t' = h_t + out_t"]
    HT --> RES
```

### Exact Equations

For an Engram-enabled layer receiving hidden state $h_t \in \mathbb{R}^{d_{\text{model}}}$ and current token $x_t$:

1. **Boundary-safe $N$-gram suffix:** For each order $n \in \text{engram\_orders}$ (default `(2, 3)`), form the suffix tuple $(x_{t-n+1}, \dots, x_t)$. If any step $j \in (t-n+1, t]$ has `reset_mask[b, j] == True` (packed document boundary) or $j < 0$, replace all tokens strictly prior to the most recent reset with sentinel `0`.
2. **Deterministic multi-head prime hashing:** For each order $n$ and head $k \in \{0, \dots, K-1\}$, compute the table index strictly in `uint64` arithmetic (no Python `hash()`, no floating-point rounding):
   $$\text{idx}_{n,k}(t) = \left(\bigoplus_{m=0}^{n-1} \left(x_{t-m} \cdot M_{k,m}\right)\right) \bmod P_{n,k}$$
   where $M_{k,m}$ are fixed odd `uint64` constants and $P_{n,k}$ is the prime row count (`engram_table_size`).
   - **Code-specific choice:** Unlike prose Engram variants that case-fold tokens before hashing, Gorgon hashes raw token IDs directly because casing (`User` vs `user`, `Record` vs `record`) is semantically load-bearing in TypeScript.
3. **Concatenation & projection:** Gather $e_{n,k,t} = E_{n,k}[\text{idx}_{n,k}(t)] \in \mathbb{R}^{d_{\text{head}}}$, concatenate across all $(n, k)$ into $e_t \in \mathbb{R}^{d_{\text{engram}}}$ ($d_{\text{engram}} = |\text{orders}| \cdot K \cdot d_{\text{head}}$), and project:
   $$k_t = W_K e_t, \qquad v_t = W_V e_t \qquad (W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{engram}}})$$
4. **Context-aware gating & causal fusion:**
   $$\alpha_t = \sigma\!\left(\frac{\langle \text{RMSNorm}(h_t),\, \text{RMSNorm}(k_t) \rangle}{\sqrt{d_{\text{model}}}}\right), \qquad u_t = \alpha_t \odot v_t$$
   $$\text{out}_t = u_t + \text{SiLU}\!\left(\text{Conv1D}\!\left(\text{RMSNorm}(u_t)\right)\right), \qquad h_t' = h_t + \text{out}_t$$
   When `engram_conv_width == 0`, the conv branch is omitted and $\text{out}_t = u_t$.
5. **Initialization:** Initialize $W_V$ (or the residual output scale) to small/zero values so attaching Engram to a fresh or upcycled checkpoint is a near-identity at step 0.

---

## 3. Configuration Schema (`src/model/blocks.py`)

Add to `MambaConfig` with `use_engram: bool = False` as the default:

```yaml
# Engram conditional N-gram memory (default: off; values below match config/code-large-v2.yaml)
use_engram: true
engram_layers: [2, 14]          # 0-indexed layer positions where Engram is attached (~7% and ~50% depth on 28L)
engram_orders: [2, 3]           # N-gram suffix lengths (>= 2)
engram_n_heads: 8               # independent hash heads per N-gram order
engram_head_dim: 32             # embedding dim per head; d_engram = len(orders) * n_heads * head_dim = 512
engram_table_size: 262139       # prime number of rows per (order, head) table
engram_conv_width: 4            # causal depthwise conv kernel width (0 disables conv)
```

Validation rules in `MambaConfig.__post_init__`:
- When `use_engram` is `False`, all `engram_*` fields are ignored and zero Engram parameters are allocated.
- When `use_engram` is `True`:
  - `engram_layers` must be non-empty, sorted, unique, and within `[0, n_layers - 1]`.
  - `engram_orders` must be non-empty integers $\ge 2$.
  - `engram_n_heads >= 1`, `engram_head_dim >= 1`, `engram_table_size >= 1`.
  - `engram_conv_width == 0` or `engram_conv_width >= 2`.

---

## 4. Parameter & Bandwidth Sizing (`0.1.0` Baseline & `0.5.0` `20%` Target)

> **`0.5.0` scaling target ([27-capacity-and-small-model-scaling.md](27-capacity-and-small-model-scaling.md)):** On `config/code-large-v2.yaml` (`engram_layers: [2, 14]`), `engram_table_size: 262139` yields `2 × 2 × 8 × 262,139 × 32 = 268.4M` table params (`271.6M` incl. `W_K`/`W_V`/conv/norms), which is only `6.0%` of the sparse parameter budget vs. DeepSeek's optimal `20–25%` U-shaped allocation (`arXiv:2601.07372`). Scaling `engram_table_size` toward `~1,048,573` prime (`~1.07B` inactive params, `~1.07 GB` INT8 host-RAM/`mmap`-prefetched in `gorgon-serve`) is deferred to from-scratch `0.5.0` (`#605`) while keeping per-token reads fixed at `16` rows/layer (`1,024` elements = **`1.0 KB/token` INT8**, `2.0 KB/token` BF16).

| Config | `engram_layers` | `orders × heads × dim` | `table_size` | Table Params (Total incl. proj) | Active Read / Token (BF16 / INT8) |
|---|---|---|---|---:|---:|
| `config/code-small-dense.yaml` (~232M base) | `[1, 13]` (2 layers) | `2 × 4 × 32` (`d_engram=256`) | `131,071` | **~67.1M** (~67.9M) | 1.0 KB / **0.5 KB** |
| `config/code-large-v2.yaml` (~4.84B backbone) | `[2, 14]` (2 layers) | `2 × 8 × 32` (`d_engram=512`) | `262,139` | **~268.4M** (~271.6M) | 2.0 KB / **1.0 KB** |
| `0.5.0` `20%` target ([design/27](27-capacity-and-small-model-scaling.md), `#605`) | `[2, 14]` (2 layers) | `2 × 8 × 32` (`d_engram=512`) | `1,048,573` | **~1.074B** (~1.077B) | 2.0 KB / **1.0 KB** |

- **Inference memory:** At `0.1.0` baseline scale, `268.4M` Engram table parameters occupy `~0.54 GB` in BF16 or **`~0.27 GB` in INT8** (and `~1.07 GB` in INT8 at the `0.5.0` `20%` target). Because access is deterministic sparse index gathering (`1,024` elements/token total across 2 layers), tables can be quantized to INT8 and pinned in host CPU RAM / `mmap` with asynchronous prefetching at `< 3%` decode latency impact.
- **Active FLOPs:** Two `512 × 1536` matvecs + RMSNorm + width-4 depthwise conv per Engram layer (`3.17M` active projection params across 2 layers) adds **< 0.2%** active FLOPs to the `1.14B` active v2 backbone.

---

## 5. Hardware Seam, Recurrent State & Conformance

To preserve Gorgon's `ModelInterface` contract (`src/model/interface.py`, `docs/design/03-conformance.md`):

1. **Recurrent state additions (`init_state` / `step`):**
   - Model-level `engram_token_history`: integer ring buffer of shape `(B, max(engram_orders) - 1)` holding the previous tokens (just **2 integers per batch item** for bigrams + trigrams). Zeroed on `reset_mask`.
   - Per-Engram-layer `engram_conv_state`: shape `(B, d_model, engram_conv_width - 1)` when `engram_conv_width > 0` (mirrors Mamba's `conv_state`; zeroed on `reset_mask`).
2. **Portable hash helper:** Place the pure-NumPy/integer hash specification in a portable module (no `mlx` or `torch` imports) and mirror the exact `uint64` arithmetic in `mlx_backend.py` and `cuda_backend.py`.
3. **Required conformance tests (`src/conformance/` & `tests/`):**
   - `test_engram_forward_step_parity`: `forward()` vs token-by-token `step()` within fp32 `~1e-4` rel.
   - `test_engram_doc_boundary_parity`: packed sequences with `reset_mask` match isolated document runs (zero cross-document $N$-gram or conv leakage).
   - `test_engram_mlx_cuda_parity`: bit-identical hash indices and fp32 `~1e-4` output match between MLX and CUDA.
   - `test_engram_off_byte_identical`: `use_engram: false` produces identical parameter keys and logits to pre-Engram configs.

---

## 6. Training, Optimizer & Sparse Upcycling

- **Optimizer routing (`is_muon_param` in `src/model/blocks.py`):**
  - `engram_tables` (embedding matrices) **must route to AdamW** (never Muon), with `weight_decay = 0.0` and a dedicated higher learning rate (`3×–5×` base AdamW LR) to compensate for sparse row gradients.
  - `engram.w_k` and `engram.w_v` are standard 2D hidden projections and route to **Muon** (under `optimizer: muon`) or AdamW.
- **Distributed training (`src/model/cuda_distributed.py`):**
  - Shard `engram_tables` cleanly under FSDP2 (each individual `(layer, order, head)` table is ~16M–33M params at `code-large-a` scale).
- **Sparse upcycling (`src/train/upcycle.py`):**
  - Either train `code-small-dense` with matching `engram_*` dimensions so Engram tables copy verbatim into `code-large-a`, or support zero-init attachment of fresh Engram tables during upcycling when transitioning from a non-Engram dense source.

---

## 7. Validation Gate (Before Committing to MVP)

Run a matched-budget A/B ablation on `config/code-small-dense.yaml` (same token count, matched active FLOPs) via `scripts/eval_engram_ablation.py`:
1. **Quality bar:** Engram measurably improves held-out code validation **BPB** and `src/eval/code_recall.py` (stdlib/API/type recall) over the non-Engram baseline.
2. **Speed bar:** Local batch-1 decode tok/s regresses by **< 2%** on `scripts/bench_context.py` / `scripts/eval_engram_ablation.py`.
3. **Conformance bar:** All fp32 `forward`/`step`, `doc_boundary`, and MLX-vs-CUDA parity gates pass.

### Local Apple Silicon Verification (`#461`)
- **Batch-1 Decode (`config/code-small-dense.yaml`, BF16, MLX, 5 interleaved trials):** `53.37` tok/s (baseline) vs `52.48` tok/s (`use_engram: true`, `engram_layers=[1, 13]`, `2x4x32`, `table_size=131071`, `conv_width=4`) — **1.66% regression** (passes `< 2%` gate).
- **Matched-budget small-rung TypeScript ablation (`scripts/eval_engram_ablation.py`, disjoint held-out validation modules, 30 steps):** Held-out validation BPB `3.6508 -> 2.5584` (`-1.0924`), `code_recall.py` `rank_top1` `0.0000 -> 0.6667`, `mrr` `0.3889 -> 0.8333`, `token_accuracy` `0.2889 -> 0.7556`.
- **Conformance (`tests/test_engram.py`, `tests/test_backend_parity.py`):** fp32 `forward == step`, `prefill == decode`, `doc_boundary`, `use_engram: false` byte-identical, optimizer routing, and MLX-vs-CUDA parity test registered in `CROSS_BACKEND_TESTS`.

### Stage 2 Scaled Share (`6% -> ~20%`) & INT8 Host-RAM Contract (`#550`)
- **Per-row symmetric INT8 export & `mmap` lookup:** `src/eval/quantize.py::quantize_engram_int8_rowwise` / `quantize_engram_int8_state_dict`, `scripts/quantize_checkpoint.py --engram-int8` / `--engram-int8-only`, `src/model/engram.py::MmapEngramTableStore` (`1,024 B/token` INT8 weights + `64 B/token` float16 scales at `2 × 16 × 32`), and `load_weights(..., keep_engram_int8=True)` on both MLX and CUDA (`EngramBlock.load_int8_tables`).
- **Small-rung smoke gate (`scripts/eval_engram_scale_ablation.py --steps 15 --trials 3`, MLX):**
  - `v2` scale accounting verified: `engram_table_size=1,048,573` yields `1,073,738,752` table params (`1.14 GB` INT8+fp16 scales), unchanged active params, bit-identical SplitMix64 `uint64` hashing across Python/MLX/CUDA, and `config/code-large-v2.yaml` remains at `262,139`.
  - INT8 Engram compression: `3.765×` vs FP32 (`1.882×` vs BF16), `rel_rms = 0.0052` (`< 1%`), held-out BPB relative delta `7.5e-5` (`0.0075% << 2%` gate).
  - 15-step smoke verdict: `reject:keep_6pct_baseline` (`engram_20pct` improved `code_recall` MRR `0.3889 -> 0.5833` at `+1.55%` FP32 decode delta, while 15-step val BPB delta was `+0.0473` and Python-loop MLX INT8 gather added `+13.5%` decode overhead, motivating full-budget Stage 2 training and fused Rust/Candle INT8 row gather in Stage 6).
