# Design

## Context

See [proposal.md](proposal.md) for the research motivation and GitHub Issue `#489` scope.

Today, Gorgon builds `self.layers` in `src/model/mlx_backend.py` and `src/model/cuda_backend.py` as a sequential list of single-sublayer blocks (`MambaBlock`, `GDN2Block`, `AttentionBlock`, or `MoEBlock`), where attention takes precedence over MoE at index collisions. `AttentionBlock` implements standard MHA (`qkv_proj: d_model -> 3 * d_attn`, no QK-Norm, no SDPA output gate) or MLA (`use_mla=True`). Every portable module above `src/model/interface.py` is strictly forbidden from importing `mlx` or `torch` (`tests/test_import_guard.py`), and all numerical conformance (`forward == step`, `prefill == decode`, `doc_boundary`, `MLX == CUDA`) is verified in fp32 at `rtol=1e-4, atol=1e-5`.

## Goals / Non-Goals

**Goals:**
- Introduce config-gated `block_mode: "paired"`, GQA (`n_kv_heads`), per-head QK-Norm (`attn_qk_norm`), and SDPA Output Gating (`attn_output_gate`) with zero impact on existing sequential configs.
- Maintain identical portable `safetensors` weight keys and fp32 parity (`rtol=1e-4, atol=1e-5`) between MLX and CUDA backends.
- Ensure MoE routing/balancing/R3 replay, Muon parameter taxonomy, MuonClip QK-clip, FSDP2/grad checkpointing, and KV-cache sizing work seamlessly with paired blocks and GQA.
- Deliver `config/code-large-v2.yaml`, matching small-rung ablation configs, and a fast, reproducible local MLX/CPU A/B benchmark script (`scripts/eval_v2_backbone_ablation.py`) whose results freeze the MVP backbone in `docs/benchmarks.md`.

**Non-Goals:**
- Changing existing sequential configs or `src/train/upcycle.py` sequential upcycling semantics.
- Implementing AST-FIM / WSD annealing (`#490`), ID MoE load balancing (`#491`), or W4+KV8 quantization rotations (`#462`).
- Modifying the Rust agent harness (`harness/`).

## Architecture Overview

```mermaid
flowchart LR
    X["Residual Input x<br/>(B, L, d_model)"] --> MIX["Mixer Sublayer<br/>MambaBlock / GDN2Block / AttentionBlock"]
    MIX --> H["Post-Mixer Residual h<br/>(B, L, d_model)"]
    H --> MOE["MoEBlock<br/>(32 top-4 + 1 shared SwiGLU)"]
    MOE --> Y["Layer Output y<br/>(B, L, d_model)"]

    subgraph GatedGQA["AttentionBlock (GQA + QK-Norm + SDPA Output Gate)"]
        direction TB
        N["RMSNorm(x)"] --> QKV["qkv_proj<br/>d_model -> (H + 2*H_kv)*Dh"]
        N --> GP["g_proj (attn_output_gate)<br/>d_model -> H*Dh"]
        QKV --> QK["Q, K -> per-head RMSNorm (attn_qk_norm) -> RoPE"]
        QKV --> V["V (B, H_kv, L, Dh)"]
        QK --> SDPA["Causal / seg_ids SDPA<br/>(repeat H/H_kv KV heads)"]
        V --> SDPA
        SDPA --> MUL["out * sigmoid(gate)<br/>(fp32 elementwise)"]
        GP --> MUL
        MUL --> OP["o_proj -> + x"]
    end
```

## Decisions

### 1. Config Schema & Validation (`src/model/blocks.py`)
Add four opt-in fields to `MambaConfig`:
- `block_mode: str = "sequential"` — `"sequential"` (default, byte-identical) or `"paired"`.
- `n_kv_heads: Optional[int] = None` — `None` resolves via `n_kv_heads_resolved` to `n_attn_heads_resolved` (MHA default). When set, must be a positive int dividing `n_attn_heads_resolved` (and rejected when `use_mla=True` if `n_kv_heads != n_attn_heads_resolved`, since MLA compresses KV via `w_dkv`).
- `attn_qk_norm: bool = False` — per-head `RMSNorm(attn_head_dim)` on `Q` and `K` before RoPE.
- `attn_output_gate: bool = False` — query-dependent head-specific sigmoid gate applied to SDPA output before `o_proj`.

Validation rules in `MambaConfig.validate()`:
- `block_mode` must be `"sequential"` or `"paired"`.
- When `block_mode == "paired"`: require `n_experts >= 1`, `1 <= top_k <= n_experts`, `moe_d_ff_resolved > 0`, and validate `n_experts == 1` constraints identically to sequential MoE. `moe_every` may be `None` or `1` (ignored in paired mode since every layer has an MoE sublayer; reject `moe_every` values `!= 1` if set, to avoid confusing config intent).
- `is_moe_layer(i)` returns `True` for all `0 <= i < n_layers` when `block_mode == "paired"`, and `n_moe_layers` returns `n_layers`.
- `parameter_breakdown()`: when `block_mode == "paired"`, `n_mamba = self.n_layers - n_attn` (every layer has a mixer *and* an MoE block), whereas in `"sequential"` mode `n_mamba = self.n_layers - n_attn - n_moe`.
- Attention parameter count (non-MLA):
  $$\text{attn\_per\_layer} = d_{\text{model}} + (d_{\text{attn}} + 2 d_{\text{kv}}) d_{\text{model}} + d_{\text{attn}} d_{\text{model}} + \mathbb{1}[\text{qk\_norm}] \cdot 2 D_h + \mathbb{1}[\text{output\_gate}] \cdot d_{\text{model}} d_{\text{attn}}$$
  where $d_{\text{kv}} = H_{\text{kv}} D_h$. (For MLA with `attn_output_gate=True`, add $d_{\text{model}} d_{\text{attn}}$.)

**Alternative considered:** Encoding paired blocks via `moe_every: 1` with a boolean `moe_after_mixer`. Rejected because `block_mode: "sequential" | "paired"` makes the mutual exclusion explicit and avoids overloading `moe_every` semantics.

### 2. `PairedBlock` Composition & State Layout (`src/model/mlx_backend.py`, `src/model/cuda_backend.py`)
Create `PairedBlock(nn.Module)` in both backends with identical attribute names:
- `self.mixer`: `AttentionBlock`, `GDN2Block`, or `MambaBlock`
- `self.moe`: `MoEBlock`

Portable weight keys are naturally `layers.{i}.mixer.*` and `layers.{i}.moe.*`:
- `cuda_backend._portable_state_dict()` / `_load_portable()` already checks `k.endswith(".conv.weight")` — matches `layers.{i}.mixer.conv.weight` automatically.
- `is_muon_param()` already checks `name.endswith((".router.weight", ".dt_proj.weight", ".in_proj.weight", ".x_proj.weight"))` — matches `layers.{i}.mixer.in_proj.weight`, `layers.{i}.mixer.x_proj.weight`, `layers.{i}.mixer.dt_proj.weight`, and `layers.{i}.moe.router.weight` automatically!
- Inference state for `PairedBlock` is simply `mixer_state` (since `MoEBlock` is stateless). In `init_state()`, paired mode delegates directly to the mixer's state shape (attention KV cache `(B, H_kv, 0, Dh)` or Mamba/GDN2 state), avoiding dummy placeholder pairs.
- `PairedBlock.step(x, state, *, reset_mask=None)` forwards `reset_mask` to `self.mixer.step` when `isinstance(self.mixer, (MambaBlock, GDN2Block))`, then applies `self.moe.step(h, None)` (or passes a stateless pass-through) and returns `(h, new_mixer_state)`.
- Model accessors unwrap `PairedBlock`:
  - `moe_blocks()` returns `[l.moe if isinstance(l, PairedBlock) else l for l in self.layers if isinstance(l, (MoEBlock, PairedBlock))]`.
  - `attention_blocks()` (CUDA) returns `[l.mixer if isinstance(l, PairedBlock) else l for l in self.layers if isinstance(l, AttentionBlock) or (isinstance(l, PairedBlock) and isinstance(l.mixer, AttentionBlock))]`.
  - `mixing_matrices()` checks `l.mixer if isinstance(l, PairedBlock) else l`.
  - `_portable_state_dict()` / `_load_portable()` unwrap `PairedBlock` when reading/restoring `moe_route_bias.{i}`.
  - `CUDAMambaModel._layer_forward()` handles `grad_checkpoint` + `fp8_experts` on `PairedBlock` by checkpointing `mixer` with `torch.utils.checkpoint` and `moe` with `transformer_engine.pytorch.checkpoint` when FP8 TE is active.

### 3. GQA, QK-Norm, and SDPA Output Gating in `AttentionBlock`
In both `mlx_backend.py` and `cuda_backend.py`:
- **GQA**: `self.H = config.n_attn_heads_resolved`, `self.H_kv = config.n_kv_heads_resolved`, `self.Dh = config.attn_head_dim`, `self.n_rep = self.H // self.H_kv`.
  - `self.qkv_proj = nn.Linear(config.d_model, (self.H + 2 * self.H_kv) * self.Dh, bias=False)`.
  - `_qkv(xn, cd)` splits into `q: (B, H, T, Dh)`, `k: (B, H_kv, T, Dh)`, `v: (B, H_kv, T, Dh)` in fp32.
  - When `self.n_rep > 1`, repeat `k` and `v` along the head axis (`mx.repeat(k, self.n_rep, axis=1)` on MLX; `k.repeat_interleave(self.n_rep, dim=1)` on PyTorch) for SDPA/score computation while storing un-repeated `(B, H_kv, T, Dh)` in the KV cache. Using explicit repeat works across all PyTorch >= 2.1 versions and matches MLX numerically in fp32.
- **QK-Norm (`attn_qk_norm=True`)**:
  - `self.q_norm = RMSNorm(self.Dh)` and `self.k_norm = RMSNorm(self.Dh)` (1D weights of shape `(Dh,)` -> automatically routed to AdamW by `is_muon_param` because `ndim == 1`).
  - Applied per-head to `q` and `k` **before** RoPE in `forward_seq`, `forward_prefill`, and `step`, so cached `k` is post-QK-Norm and post-RoPE, keeping `forward == step` and `prefill == decode` exact.
- **SDPA Output Gating (`attn_output_gate=True`)**:
  - `self.g_proj = nn.Linear(config.d_model, self.H * self.Dh, bias=False)` (2D weight `(d_attn, d_model)` -> automatically routed to Muon by `is_muon_param`).
  - Computed from pre-normed input `xn` (`gate = _f32(_linear(self.g_proj, xn, cd))`), reshaped to `(B, T, H * Dh)` (or `(B, H * Dh)` in `step`), and applied directly to the SDPA output before `o_proj`: `out = out * sigmoid(gate)` in fp32.
  - Works uniformly in `forward_seq`, `forward_prefill`, and `step` (both standard MHA/GQA and MLA) with zero extra KV cache state.

### 4. MuonClip QK-Clip & KV-Cache Sizing Updates
- **`src/model/cuda_muon.py` (`apply_qk_clip`)**:
  - When `block.H_kv == block.H` (MHA): existing behavior unchanged (scales head `h` in Q and K by `sqrt(gamma)`).
  - When `block.H_kv < block.H` (GQA): scales triggered query head `h` rows in `qkv_proj` by `gamma` (leaving shared KV head rows untouched so non-triggered query heads in the same KV group are not perturbed — mirroring the existing MLA `w_kr` strategy in `apply_qk_clip`).
  - `block._record_qk_max` already operates on `(B, H, L, Dh)` tensors after KV head repetition, so it works out of the box for GQA.
- **`src/model/sizing.py` & `src/serve/sessions.py`**:
  - Update `kv_cache_elements_per_token(cfg)` and `per_session_state_bytes` to use `cfg.n_kv_heads_resolved` instead of `cfg.n_attn_heads_resolved`, and handle `block_mode == "paired"` recurrent state counts accurately (28 paired layers have `n_layers - n_attention_layers` recurrent states + `n_attention_layers` KV caches).

### 5. Production v2 Config & Small-Rung A/B Harness
- **`config/code-large-v2.yaml`**:
  - `block_mode: paired`, `d_model: 1536`, `n_layers: 28`, `d_state: 128`, `expand: 2`, `head_dim: 64` (48 Mamba-2 heads).
  - `attn_every: 7` (layers 6, 13, 20, 27 -> 6:1 ratio, 24 Mamba-2 + 4 Gated GQA, final layer 27 is `[Gated GQA + MoE]`).
  - `n_attn_heads: 16`, `n_kv_heads: 4` (`attn_head_dim=96`), `attn_qk_norm: true`, `attn_output_gate: true`.
  - `n_experts: 32`, `top_k: 4`, `n_shared_experts: 1`, `moe_d_ff: 1024`, `moe_balance_rate: 0.001`.
  - `use_engram: true`, `engram_layers: [2, 14]`, `vocab_size: 49152`, `tie_embeddings: true`.
  - `#487` optimizer defaults: `muon_rms_scale: true`, `muon_weight_decay: 0.1`, `qk_clip_threshold: 100.0`.
- **Small-rung ablation configs** (matching proportions at local Apple Silicon / CPU trainable scale, e.g. `d_model: 256`, `n_layers: 8` paired vs. `d_model: 192`, `n_layers: 16` sequential Drop-Upcycled `r=0.5`, ~matched active/total budget):
  - `config/ablation-v2-paired-mamba2.yaml` (paired Mamba-2 `d_state=128`, 6:1 or 3:1 Gated GQA, `8 top-2 + 1 shared`)
  - `config/ablation-v2-paired-gdn2.yaml` (paired Phase-GDN-2, 3:1 Gated GQA, `8 top-2 + 1 shared`)
  - `config/ablation-v2-seq-upcycle.yaml` (sequential `moe_every: 3`, Drop-Upcycled `r=0.5` baseline)
- **`scripts/eval_v2_backbone_ablation.py`**:
  - Mirrors `scripts/eval_gdn2_ablation.py`: runs local matched-budget training + evaluation of all three arms on synthetic TypeScript corpus (`val_bpb`), `src/eval/code_needle.py`, `src/eval/code_recall.py`, and Apple Silicon MLX batch-1 decode tok/s (plus throughput check on `code-large-v2` / scaled shapes), emits structured JSON, and records findings in `docs/benchmarks.md`.

## Risks / Trade-offs

- **[Risk] `PairedBlock` nesting breaks callers assuming `self.layers[i]` is directly `MoEBlock` / `AttentionBlock` / `MambaBlock`** → Mitigation: Audited all `isinstance(..., MoEBlock|AttentionBlock|MambaBlock)` call sites across `src/`; update `moe_blocks()`, `attention_blocks()`, `mixing_matrices()`, `_portable_state_dict()`, `_load_portable()`, and `_layer_forward()` in both backends, and cover with unit + parity tests.
- **[Risk] QK-Norm or SDPA Output Gate fp32/compute-dtype mismatch causes `forward != step` or `MLX != CUDA` drift** → Mitigation: Run QK-Norm, RoPE, SDPA, and `sigmoid(gate) * out` in fp32 (casting to `cd` only at `qkv_proj`/`g_proj`/`o_proj` GEMMs), and add dedicated paired + GQA + QK-Norm + SDPA-gate tests to `tests/test_backend_parity.py::CROSS_BACKEND_TESTS`.
- **[Risk] GQA KV head expansion diverges between PyTorch `F.scaled_dot_product_attention` and MLX eager attention** → Mitigation: Repeat KV heads explicitly (`repeat_interleave` / `mx.repeat`) before SDPA and verify fp32 parity at `rtol=1e-4, atol=1e-5` for `n_kv_heads < n_attn_heads`.
- **[Risk] Small-rung local A/B runtime on Apple Silicon / CPU could be slow if step budget is oversized** → Mitigation: Keep default `--steps` bounded (e.g., 40–60 steps on compact matched-budget configs) so the full 3-arm A/B completes in a few minutes locally while still differentiating val BPB, recall/needle, and decode tok/s.
