# Design

## Context

See `proposal.md` for motivation and scope (`#547`, `#548`). Gorgon's v2 backbone (`config/code-large-v2.yaml`) uses `block_mode: "paired"` with 28 `[Mixer + MoE]` layers (24 Mamba-2 + 4 Gated GQA) behind a single hardware seam (`src/model/interface.py`) implemented by `src/model/mlx_backend.py` and `src/model/cuda_backend.py`. All portable config, validation, parameter sizing, and Muon taxonomy logic lives in `src/model/blocks.py` above the seam (guarded by `tests/test_import_guard.py`).

Both Block Attention Residuals (`#547`) and Stable LatentMoE (`#548`) must be strictly config-gated (default off, byte-identical when disabled), preserve `forward == step`, `prefill == decode`, `doc_boundary`, and `MLX == CUDA` fp32 parity at `~1e-4` rel, preserve `dt_bias` inverse-softplus initialization and Mamba-2 SSD kernels untouched, and ship with runnable Stage 2 small-rung A/B gate scripts before any change to `config/code-large-v2.yaml`.

## Goals / Non-Goals

**Goals:**
- Implement Block Attention Residuals (`use_block_attn_res`, `attn_res_block_size`, `attn_res_granularity`) across `src/model/blocks.py`, `src/model/mlx_backend.py`, and `src/model/cuda_backend.py` with `O(N * d)` residual-bank memory, fp32 depth-wise softmax attention, and zero extra temporal recurrent state.
- Implement Stable LatentMoE (`moe_latent_dim`) across `src/model/blocks.py`, `src/model/mlx_backend.py`, and `src/model/cuda_backend.py` with `d -> l` down-projection, latent-width routed experts (dense, gather, SwitchGLU `mx.gather_mm`, and CUDA EP All-to-All), post-aggregation `RMSNorm(l)` before `l -> d` up-projection, full-width shared experts, and preserved ID Balancing (`#491`).
- Keep portable `safetensors` keys, `parameter_breakdown()`, `active_parameter_breakdown()`, and `is_muon_param()` exact across both backends.
- Provide small-rung A/B configs and executable Stage 2 gate scripts (`scripts/eval_attnres_ablation.py`, `scripts/eval_latent_moe_ablation.py`) following `scripts/eval_v2_backbone_ablation.py`.

**Non-Goals:**
- Modifying `config/code-large-v2.yaml` defaults (remains gated on Stage 2 empirical A/B sign-off).
- Modifying `src/model/interface.py`, Mamba-2 SSD inner scan kernels, or `dt_bias` initialization.
- Implementing Rust `gorgon-serve` Candle kernels for Block AttnRes or LatentMoE in this phase.

## Architecture Overview

```mermaid
flowchart TD
    subgraph BlockAttnRes["Block Attention Residuals (#547, pointwise over sequence)"]
        E0["h_0 = Embedding(ids)<br/>bank = [h_0], partial = None"] --> Q1["Depth Read l:<br/>V = bank + ([partial] if partial else [])<br/>K = RMSNorm(V)<br/>alpha = softmax_fp32(w_l · K)<br/>h_l = sum_i(alpha_i * V_i)"]
        Q1 --> F1["Layer / Sublayer Delta:<br/>delta_l = F_l(h_l) (no inner +h_l)"]
        F1 --> ACC["partial = delta_l if partial is None else (partial + delta_l)"]
        ACC -->|"end of block (every attn_res_block_size layers)"| SNAP["bank.append(partial); partial = None"]
        ACC -->|"within block"| Q1
        SNAP -->|"next block"| Q1
        SNAP -->|"after final layer"| FINAL["Final Depth Read -> norm_f -> LM Head"]
    end

    subgraph LatentMoE["Stable LatentMoE (#548, inside MoEBlock)"]
        XN["xn = norm(x) in R^d"] --> RTR["router(xn) in fp32 -> top_k + unbiased gates<br/>(ID Balancing #491 / seq aux / R3 replay)"]
        XN --> DOWN["z = latent_down(xn) in R^l"]
        DOWN --> EXP["Routed Experts in width l<br/>(dense / gather / SwitchGLU / EP All-to-All)"]
        RTR --> EXP
        EXP --> LNORM["y_lat = latent_norm(sum_k gate_k * E_k(z))"]
        LNORM --> UP["y_routed = latent_up(y_lat) in R^d"]
        XN --> SHARED["Shared Experts in full width d"]
        UP --> SUM["y = y_routed + y_shared"]
        SHARED --> SUM
    end
```

## Decisions

### Decision 1: Block AttnRes residual-bank & delta formulation (`#547`)
- **Config flags (`src/model/blocks.py::MambaConfig`)**:
  - `use_block_attn_res: bool = False`
  - `attn_res_block_size: int = 4`
  - `attn_res_granularity: str = "layer"` (`"layer"` | `"sublayer"`; `"sublayer"` requires `block_mode == "paired"`).
- **Bank & query layout**:
  - Partition `n_layers` layers into `N = ceil(n_layers / attn_res_block_size)` layer blocks (for `n_layers=28, attn_res_block_size=4`, `N = 7`, giving `N + 1 = 8` bank slots including `h_0`).
  - Maintain a portable `BlockAttnRes` submodule on `MLXMambaModel` / `CUDAMambaModel` (`self.attn_res`) only when `config.use_block_attn_res` is `True`:
    - `self.attn_res.key_norm = RMSNorm(d_model)` (shared key RMSNorm applied to bank entries before dot-product with `w_l`, preventing deep high-magnitude blocks from saturating softmax).
    - `self.attn_res.queries`: `n_reads` zero-initialized 1D vectors `w_l ∈ R^d`:
      - `"layer"` granularity: `n_layers + 1` queries (1 before each layer `0..n_layers-1`, plus 1 final read before `norm_f`).
      - `"sublayer"` granularity (`block_mode == "paired"`): `2 * n_layers + 1` queries (1 before each layer's `mixer`, 1 before each layer's `moe`, plus 1 final read before `norm_f`).
    - Portable weight keys: `attn_res.key_norm.weight` (`(d_model,)`) and `attn_res.queries` (`(n_reads, d_model)` stored as a list/ModuleList of 1D parameters `attn_res.queries.{idx}` or a 1D parameter per read so `is_muon_param(name, ndim)` automatically sees `ndim == 1` and routes every query to AdamW!).
    - **Choice**: Store each pseudo-query as a 1D parameter (`queries.{idx}.weight` or `q_{idx}` of shape `(d_model,)`, or explicitly exclude `attn_res.` in `is_muon_param` AND use 1D per-read params). Storing `attn_res.queries.{i}` as 1D vectors (via a small `_AttnResQuery(d_model)` module with `weight: (d_model,)`) gives both `ndim == 1` (automatic AdamW routing) AND clean per-layer checkpoint inspection.
- **Delta computation (avoiding catastrophic cancellation)**:
  - Standard blocks return `x + delta`. Under Block AttnRes, computing `delta = block(h) - h` in bf16/fp16 suffers catastrophic cancellation when `||h|| >> ||delta||`.
  - Instead, add a lightweight `return_delta: bool = False` option (or `forward_delta` / `prefill_delta` / `step_delta` helper) on `MambaBlock`, `GDN2Block`, `AttentionBlock`, `MoEBlock`, and `PairedBlock`:
    - When `use_block_attn_res=False`, existing methods run untouched (byte-identical).
    - When `use_block_attn_res=True`:
      - In `"layer"` granularity: each layer computes `delta = mixer_delta(h_l) + moe_delta(h_l + mixer_delta(h_l))` (for `PairedBlock`, the intra-layer mixer->moe chain produces the layer's net residual delta without double-adding `h_l`), and accumulates `partial += delta`.
      - In `"sublayer"` granularity (`PairedBlock`): first read `h_mix = attn_res.read(2*i, bank, partial)`, compute `delta_mix = mixer_delta(h_mix)`, accumulate `partial += delta_mix`; then read `h_moe = attn_res.read(2*i + 1, bank, partial)`, compute `delta_moe = moe_delta(h_moe)`, accumulate `partial += delta_moe`.
      - At block boundary `(i + 1) % attn_res_block_size == 0`, snapshot `bank.append(partial)` and reset `partial = None`.
      - After layer `n_layers - 1`, compute final read `h_out = attn_res.read(final_idx, bank, partial)` and pass `h_out` to `self.norm_f(h_out)`.
- **Engram interaction**: When `use_engram=True` and `e_idx = self._engram_layer_map.get(i)` is present, Engram runs on the layer input `h_l` before the layer's mixer (preserving exact Engram semantics).
- **Pointwise sequence invariance**: Every depth read at position `t` depends only on `[v_0(t), ..., v_m(t)]` at the same position `t`. Therefore:
  - `seg_ids` document boundaries require zero extra masking in `BlockAttnRes`.
  - `prefill` and `step` carry **zero** extra recurrent state in `State` (only the existing mixer/Engram states).
  - `forward == step` and `prefill == decode` hold to fp32 tolerance by construction.
- **Gradient checkpointing**: Under `grad_checkpoint=True`, checkpoint each layer/sublayer's delta function; the `O(N * d)` bank tensors (`N <= 8`) stay lightweight across block boundaries and participate cleanly in autograd in both MLX (`_checkpoint`) and PyTorch (`torch.utils.checkpoint(..., use_reentrant=False)`).
- **Alternative considered**: Storing all `L` layer outputs (Full AttnRes, `O(L * d)` memory). Rejected because Block AttnRes (`O(N * d)`, `N=7`) matches Full AttnRes quality in Moonshot's paper while keeping activation memory and decode bandwidth `< 2%`.

### Decision 2: Stable LatentMoE architecture (`#548`)
- **Config flag (`src/model/blocks.py::MambaConfig`)**:
  - `moe_latent_dim: Optional[int] = None` (default disabled).
  - Validation: when not `None`, must be an `int` (not `bool`), `1 <= moe_latent_dim < d_model`, and `n_moe_layers > 0`.
- **MoEBlock structure (`src/model/mlx_backend.py`, `src/model/cuda_backend.py`)**:
  - Let `d_expert = config.moe_latent_dim if config.moe_latent_dim is not None else config.d_model`.
  - `self.norm = RMSNorm(config.d_model)` (unchanged).
  - `self.router = nn.Linear(config.d_model, config.n_experts, bias=False)` (unchanged; full-width fp32 routing preserves ID Balancing `#491`, sequence aux loss, and R3 replay).
  - When `config.moe_latent_dim is not None`:
    - `self.latent_down = nn.Linear(config.d_model, d_expert, bias=False)`
    - `self.latent_norm = RMSNorm(d_expert)`
    - `self.latent_up = nn.Linear(d_expert, config.d_model, bias=False)`
  - `self.experts` use `_Expert(d_expert, d_ff)` (latent width `l` when enabled, `d_model` when disabled).
  - `self.shared_experts` always use `_Expert(config.d_model, d_ff)` (full width `d_model`).
  - Forward flow in `_moe(xn, ...)`:
    1. Compute fp32 `logits = _f32(xn) @ _f32(self.router.weight).T`, `probs = softmax(logits)`, top-k selection (with `_route_bias`, load counting, entropy, R3 replay, and `seq_aux` — all 100% unchanged).
    2. Compute `x_routed = _linear(self.latent_down, _cast(xn, cd), cd)` if latent enabled else `xn`.
    3. Dispatch `x_routed` through `_moe_dense`, `_moe_gather`, `_moe_switch_glu` (MLX), or `_moe_gather_ep` (CUDA EP) — all four already infer `D = x_routed.shape[-1]` dynamically, so routed outputs `y` have shape `(..., l)` in fp32 and EP All-to-All traffic drops automatically by `d / l`.
    4. If latent enabled: `y = _f32(_linear(self.latent_up, _cast(self.latent_norm(y), cd), cd))`.
    5. Add full-width shared experts: `y = y + sum(_f32(se(xn, cd)) for se in self.shared_experts)`.
    6. Cast `out = _cast(y, cd)`.
- **Parameter accounting (`src/model/blocks.py::_moe_layer_params`)**:
  - When `moe_latent_dim is None`: unchanged (`d_model + n_experts * d_model + (n_active + n_shared) * 3 * d_model * d_ff`).
  - When `moe_latent_dim = l`:
    - `norm + router`: `d_model + n_experts * d_model`
    - `latent_down + latent_norm + latent_up`: `2 * d_model * l + l`
    - `routed experts`: `n_active * 3 * l * d_ff`
    - `shared experts`: `n_shared * 3 * d_model * d_ff`
- **Muon taxonomy (`src/model/blocks.py::is_muon_param`)**:
  - `latent_down.weight` (`ndim == 2`) -> Muon (`True`).
  - `latent_up.weight` (`ndim == 2`) -> Muon (`True`).
  - `latent_norm.weight` (`ndim == 1`) -> AdamW (`False`).
  - `router.weight` (`ndim == 2`, excluded suffix) -> AdamW (`False`).
- **Alternative considered**: Putting `shared_experts` inside the latent bottleneck `l`. Rejected per `docs/design/27-capacity-and-small-model-scaling.md` §2.3 (keeping shared experts at full width `d_model` preserves high-bandwidth residual capacity while only routed experts compress to `l`).

### Decision 3: Stage 2 small-rung A/B gate tooling
- Mirror `scripts/eval_v2_backbone_ablation.py` (clean synthetic TypeScript corpus, `ByteTokenizer`, `src/eval/code_recall.py`, held-out val BPB, MLX/CPU timing) so both gates are hermetic, fast, and runnable locally without cloud credentials:
  - **Block AttnRes gate (`scripts/eval_attnres_ablation.py`)**:
    - Configs: `config/ablation-v2-attnres-baseline.yaml`, `config/ablation-v2-attnres-layer.yaml`, `config/ablation-v2-attnres-sublayer.yaml` (e.g., `n_layers=8`, `attn_res_block_size=4`, `d_model=192`, `block_mode: paired`).
    - Measures val BPB, `code_recall` (`rank_top1`, `mrr`), training step wall-clock overhead (`< 4%` gate), and `M=1` local decode overhead (`< 2%` gate), emitting JSON with explicit `promote` / `reject` decision per arm.
  - **Stable LatentMoE gate (`scripts/eval_latent_moe_ablation.py`)**:
    - Configs: `config/ablation-v2-latent-moe-baseline.yaml` (`32 top-4`, full width `d_model=192`, `moe_latent_dim: null`) vs. `config/ablation-v2-latent-moe-64top8.yaml` (`64 top-8`, `moe_latent_dim: 96`, matched total/active routed budget).
    - Measures val BPB, `code_recall` (`rank_top1`, `mrr`), and Apple Silicon Metal `M=1` tok/s (with CPU fallback if MLX unavailable), emitting JSON with explicit `go` / `no_go` decision.

## Risks / Trade-offs

- **Risk**: `BlockAttnRes` + `grad_checkpoint=True` in MLX or PyTorch could hold extra references or fail to propagate gradients through the residual bank list → **Mitigation**: Add explicit backward/gradient parity tests (`test_backend_grad_parity_block_attn_res`) with `grad_checkpoint=True` and `grad_checkpoint=False` in both `"layer"` and `"sublayer"` modes.
- **Risk**: `BlockAttnRes` delta subtraction `(block(h) - h)` in bf16/fp16 could lose precision → **Mitigation**: Compute explicit block deltas (`return_delta=True`) without adding and subtracting `h`, and keep depth softmax + weighted sum in fp32.
- **Risk**: `moe_latent_dim` with `moe_impl="gather"`, MLX `SwitchGLU` (`mx.gather_mm`), or `fp8_experts=True` could assume `D == config.d_model` → **Mitigation**: Audit `_moe_dense`, `_moe_gather`, `_moe_switch_glu`, and `_moe_gather_ep` to use `x_routed.shape[-1]` (never `self.config.d_model`), and test dense vs. gather parity + SwitchGLU parity explicitly.
- **Risk**: Premature promotion into `config/code-large-v2.yaml` before empirical Stage 2 sign-off → **Mitigation**: Add a unit test asserting `config/code-large-v2.yaml` keeps `use_block_attn_res is False` and `moe_latent_dim is None` until Stage 2 gate promotion.
