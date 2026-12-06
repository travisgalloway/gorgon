# Design

## Context

See `proposal.md` for motivation and `docs/design/22-gdn2-phase-hybrid.md` for the Option C specification. Gorgon enforces a strict single hardware seam (`src/model/interface.py`): portable code above the seam (`src/model/blocks.py`, `src/serve/`, `src/eval/`, `src/conformance/`) must never import `mlx` or `torch`, while `src/model/mlx_backend.py` and `src/model/cuda_backend.py` implement `ModelInterface` with fp32 `~1e-4` numerical parity across `forward == step`, `prefill == decode`, `seg_ids`, and `MLX == CUDA`.

## Goals / Non-Goals

**Goals:**
- Implement `GDN2Block` as a drop-in recurrent layer alternative to `MambaBlock` gated by `MambaConfig.recurrent_mixer == "gdn2"`.
- Achieve exact fp32 `forward == step`, `prefill == decode`, `reset_mask`, `seg_ids`, and `MLX == CUDA` parity via a shared chunkwise WY formulation with block-recursive unit-lower-triangular inversion.
- Keep `recurrent_mixer: "mamba2"` (default) 100% byte-identical with zero overhead.
- Provide an optional CUDA GPU fast path via `flash-linear-attention` (`fla`) when installed and compatible, falling back cleanly to the pure-PyTorch chunkwise WY reference.
- Deliver a reproducible matched-budget A/B ablation harness (`scripts/eval_gdn2_ablation.py`) and record measured Apple Silicon results and the MVP backbone decision in `docs/benchmarks.md`.

**Non-Goals:**
- Changing default `recurrent_mixer` in existing `config/*.yaml` files.
- Custom Metal shaders in `src/model/metal_kernels.py` or Swift engine (`swift/engine/`) ports in this change.
- Quantization kernels (W4/KV8) for GDN-2 layers.

## Architecture & Data Flow

```mermaid
flowchart TD
    X["x [B, L, d_model]"] --> NORM["RMSNorm(x)"]
    NORM --> QKV["qkv_proj -> q, k, v [B, L, 3*d_gdn]"]
    NORM --> GATES["alpha_proj, b_proj, w_proj, g_proj (+ gamma_proj)"]
    QKV --> CONV["Boundary-safe causal depthwise Conv1d (width gdn_conv_width) + SiLU"]
    CONV --> L2["Per-head L2 normalize q, k (eps=1e-6)"]
    L2 --> ROPE["Optional RoPE phase rotation on q, k (segment/reset-local pos)"]
    CONV --> TRAP["Optional 2-tap trapezoidal blend: v_bar_t = (1-gamma_t)*v_t + gamma_t*v_{t-1}"]
    ROPE --> SCAN["GDN-2 Chunkwise WY Scan (forward/prefill) / 1-Step Recurrence (step)"]
    TRAP --> SCAN
    GATES --> SCAN
    SCAN --> OUTNORM["Per-head RMSNorm(y_t) * SiLU(g_t)"]
    OUTNORM --> OUTPROJ["out_proj -> residual add x + out"]
```

## Decisions

### 1. Config Schema & Parameter Accounting (`src/model/blocks.py`)
- Add to `MambaConfig`:
  - `recurrent_mixer: str = "mamba2"` (`"mamba2"` | `"gdn2"`)
  - `gdn_n_heads: Optional[int] = None` (resolved default: `max(1, d_model // gdn_head_dim)` when `None`, matching `code-small-dense.yaml` `768 // 64 = 12`)
  - `gdn_head_dim: int = 64` (per-head $d_k = d_v = D$, must be positive, and even when `gdn_use_rope_phase=True`)
  - `gdn_use_rope_phase: bool = True`
  - `gdn_use_trapezoidal: bool = True`
  - `gdn_conv_width: int = 4` (must be `>= 1`)
- Derived properties: `gdn_n_heads_resolved`, `gdn_d_inner = gdn_n_heads_resolved * gdn_head_dim`.
- Validation runs GDN-2 checks only when `recurrent_mixer == "gdn2"` so existing configs are untouched.
- `parameter_breakdown()` uses `_gdn2_layer_params()` for recurrent layers when `recurrent_mixer == "gdn2"`, keeping the `"layers"` key name consistent across the codebase.
- `is_muon_param()` automatically routes GDN-2's 2D projections (`qkv_proj`, `g_proj`, `out_proj`, `alpha_proj`, `b_proj`, `w_proj`, `gamma_proj`) to Muon, while 1D norms/biases and 3D `conv.weight` stay on AdamW.

### 2. Decoupled Erase/Write GDN-2 Recurrence & Chunkwise WY Inversion
For each head $h$, state $S_t \in \mathbb{R}^{D \times D}$ (fp32):
- Gate activations (computed in fp32 for recurrence stability):
  - $\alpha_t = \sigma(a_t) \in (0, 1)$ (bias initialized to $+2.0$ so initial retention $\alpha_0 \approx 0.88$)
  - $b_t = 2\,\sigma(\beta_t) \in (0, 2)$ (erase gate; bias initialized to $0.0 \implies b_0 = 1.0$)
  - $w_t = 2\,\sigma(\omega_t) \in (0, 2)$ (write gate; bias initialized to $0.0 \implies w_0 = 1.0$)
  - $\gamma_t = \sigma(\gamma^{\text{raw}}_t) \in (0, 1)$ (optional trapezoidal blend; bias initialized to $-2.0 \implies \gamma_0 \approx 0.12$)
- Per-step recurrence (exact in fp32):
  $$\hat{S}_{t-1} = \alpha_t S_{t-1}, \qquad u_t = w_t \bar{v}_t - b_t (\hat{S}_{t-1}^\top \tilde{k}_t)$$
  $$S_t = \hat{S}_{t-1} + \tilde{k}_t u_t^\top, \qquad y_t = S_t^\top \tilde{q}_t$$
- Chunkwise WY parallel scan (`Q = chunk_size or 64`):
  - Within each chunk of length $Q$, define $g_t = \log(\max(\alpha_t, 10^{-6}))$, segment-local cumulative sum $\Gamma_t$, and strictly lower-triangular $M_{t, j} = b_t e^{\Gamma_t - \Gamma_j} (\tilde{k}_t^\top \tilde{k}_j) \cdot \mathbf{1}[j < t \land \text{seg}_t = \text{seg}_j]$.
  - Compute $T = (I + M)^{-1}$ via **block-recursive unit-lower-triangular inversion** ($\lceil \log_2 Q \rceil$ pure batched matmuls, padding $Q$ to the next power of 2 internally if needed). Unlike Neumann series ($M^k$), block-recursive inversion keeps every intermediate matrix bounded by $O(1)$ (sub-blocks of $T$), avoiding fp32 overflow even when keys align and $b_t \to 2$.
  - Compute $U_v = T (w \odot \bar{v})$ and $W_k = T (b \odot e^{\Gamma} \odot \tilde{k})$ in parallel across all chunks, then propagate $S_{\text{init}} \to S_{\text{next}}$ across chunks and read out $Y = (e^\Gamma \odot \tilde{q}) S_{\text{init}} + \text{tril}((\tilde{q}\tilde{k}^\top) \odot e^{\Gamma_t - \Gamma_j} \odot \text{same\_seg}) U$.
- **Alternative considered**: Direct `torch.linalg.solve_triangular` / MLX sequential loop over $Q$. Rejected because MLX lacks a fast GPU batched `solve_triangular`, and a Python loop over $Q=64$ inside every chunk is slow and builds a deep autograd graph. Block-recursive inversion is 6 batched matmuls, identical on MLX and PyTorch, and exact to `~1e-6` in fp32.

### 3. Optional `fla` CUDA GPU Fast Path (`src/model/cuda_backend.py`)
- When running on a real CUDA device (`x.is_cuda`), `seg_ids is None`, and `fla.ops.gated_delta_rule.chunk_gated_delta_rule` is importable, we can dispatch the `b == w` (coupled) special case or use `fla` if its signature supports decoupled erase/write; otherwise (CPU parity, decoupled `b != w`, or `fla` absent), fall back seamlessly to the exact pure-PyTorch chunkwise WY scan. This guarantees `fla` is strictly optional and never breaks CPU parity or decoupled erase/write semantics.

### 4. Recurrent State Tuple, `reset_mask`, and `clone_state`
- Each `GDN2Block` layer state is a 4-tuple of backend arrays/tensors:
  `(conv_state, S_state, prev_v, pos_offset)`
  - `conv_state`: `(B, gdn_conv_width - 1, 3 * d_gdn)` fp32
  - `S_state`: `(B, H, D, D)` fp32
  - `prev_v`: `(B, H, D)` fp32 (zeros of shape `(B, 0)` when `gdn_use_trapezoidal=False`)
  - `pos_offset`: `(B,)` int32 (per-sequence RoPE phase position counter, incremented by 1 per step, reset to 0 where `reset_mask[b]` is True)
- Keeping every state leaf a backend tensor/array ensures `src/conformance/prefill_decode_parity.py::_leaves`, `MLXMambaModel.verify_block`, and `clone_state` work uniformly without special cases.
- Update `clone_state` in both `mlx_backend.py` and `cuda_backend.py` to clone arbitrary-length layer state tuples (`tuple(st)` on MLX, `tuple(t.clone() for t in st)` on CUDA).
- Thread `reset_mask` in `MLXMambaModel.step` and `CUDAMambaModel.step` into `GDN2Block.step(..., reset_mask=reset_mask)` (as well as `EngramBlock.step` when active).
- Name the depthwise conv `self.conv` inside `GDN2Block` so `cuda_backend.py`'s existing `k.endswith(".conv.weight")` transpose handles MLX↔PyTorch layout conversion automatically.

### 5. Session Sizing & Ablation Harness
- Update `src/serve/sessions.py::per_session_state_floats` to compute GDN-2 recurrent state size when `config.recurrent_mixer == "gdn2"`, leaving `"mamba2"` unchanged.
- Create `scripts/eval_gdn2_ablation.py` supporting:
  - `--mode bench`: Apple Silicon prefill + decode throughput & peak memory on `config/code-small-dense.yaml` (`mamba2` vs `gdn2`).
  - `--mode train-ablation`: Matched-budget training + held-out TypeScript validation BPB + `src/eval/code_needle.py` (single-key & multi-key) + `src/eval/code_recall.py`.
  - `--mode all`: Runs both and emits structured JSON + Markdown summary for `docs/benchmarks.md`.

## Risks / Trade-offs

- **Risk: Numerical drift in fp32 between chunkwise WY scan and 1-step recurrence** → Mitigation: Run all recurrence math (L2 norm, RoPE, log-decay, block-recursive $T = (I+M)^{-1}$, state update) in fp32; clamp `alpha` away from 0 (`1e-6`) before `log`; verify `forward == step` and `prefill == decode` across multi-chunk lengths and all flag combinations in `tests/test_gdn2.py`.
- **Risk: Local environment has MLX installed without `torch`** → Mitigation: Implement `cuda_backend.py` carefully mirroring `mlx_backend.py` line-for-line, verify Python syntax/AST + portable seam guard + all MLX tests locally, and gate MLX-vs-CUDA parity tests with the repo's standard `pytest.importorskip("torch")` / `MONICA_REQUIRE_BOTH_BACKENDS` convention so CI runs full cross-backend parity automatically.
- **Risk: `code-small-dense.yaml` full-scale training on M1 Pro is compute-bound** → Mitigation: Run full-scale `config/code-small-dense.yaml` (56 layers, ~232M) for the Apple Silicon prefill/decode throughput & memory benchmark, and run matched-budget training ablation (`val BPB`, `code_needle`, `code_recall`) on `config/code-small-dense.yaml` scaled to a fast local step budget (and document exact budget & provenance transparently in `docs/benchmarks.md`, mirroring `scripts/eval_engram_ablation.py`).
