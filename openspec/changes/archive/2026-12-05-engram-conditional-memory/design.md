# Design

## Context

See `proposal.md` for motivation and `docs/design/19-engram-conditional-memory.md` for the full architectural specification (`arXiv:2601.07372`, issue `#461`).
Gorgon enforces a single hardware seam (`src/model/interface.py`): portable Python modules above the seam must never import `mlx` or `torch` (guarded by `tests/test_import_guard.py`). Both `MLXMambaModel` (`src/model/mlx_backend.py`) and `CUDAMambaModel` (`src/model/cuda_backend.py`) share a single portable safetensors weight layout (`_portable_state_dict` / `_load_portable`) and fp32 conformance suite (`forward == step`, `prefill == decode`, `doc_boundary`, `MLX == CUDA`).

## Goals / Non-Goals

**Goals:**
- Implement `use_engram: false` and `engram_*` config fields, validation, parameter accounting, and `is_muon_param` routing in `src/model/blocks.py`.
- Implement a portable, backend-free hash & boundary extraction spec in `src/model/engram.py`.
- Implement `EngramBlock` and model-level recurrent state (`engram_token_history`, `engram_conv_state`) identically in `src/model/mlx_backend.py` and `src/model/cuda_backend.py`.
- Route `engram_tables` to AdamW (`weight_decay=0.0`, `lr * engram_lr_scale`) in `src/model/backend.py` and `src/model/cuda_train_step.py`, and shard `engram_blocks` under FSDP2 in `src/model/cuda_distributed.py`.
- Provide fp32 conformance tests (`tests/test_engram.py`, `tests/test_backend_parity.py`) and a reproducible small-rung ablation script (`scripts/eval_engram_ablation.py`) targeting `config/code-small-dense.yaml`.

**Non-Goals:**
- Enabling `use_engram: true` by default in any existing `config/*.yaml`.
- INT8 quantization or host-RAM table offloading.
- Rust harness (`harness/`) or Swift runtime Engram ports.

## Architecture & Data Flow

```mermaid
flowchart TD
    IDS["token_ids [B, L] + seg_ids [B, L]"] --> HASH["Deterministic uint64 K-head prime hash (boundary-safe)"]
    HASH --> LOOKUP["Gather E_{n,k}[idx] -> concat e_t [B, L, d_engram]"]
    LOOKUP --> WK["k_t = W_K(e_t)"]
    LOOKUP --> WV["v_t = W_V(e_t)"]
    H["Layer input h_t [B, L, d_model]"] --> GATE["alpha_t = sigmoid(dot(RMSNorm(h_t), RMSNorm(k_t)) / sqrt(d_model))"]
    WK --> GATE
    GATE --> U["u_t = alpha_t * v_t"]
    WV --> U
    U --> CONV["Causal depthwise Conv1D (width W, seg_ids-aware) + SiLU"]
    U --> OUT["out_t = u_t + SiLU(Conv1D(RMSNorm(u_t)))"]
    CONV --> OUT
    OUT --> RES["h_t' = h_t + out_t -> Layer i (Mamba / Attn / MoE)"]
    H --> RES
```

## Decisions

### 1. Portable `uint64` Hashing (`src/model/engram.py`) + Exact Backend Parity
- **Decision:** Define deterministic odd `uint64` multipliers via SplitMix64 with fixed seed (`0x474F52474F4E5F45` = `"GORGON_E"`), returning a `np.ndarray` of shape `(n_heads, max_order)` with dtype `np.uint64` (LSB forced to `1`).
  - **Portable (`src/model/engram.py`):** Computes `(XOR_{m=0}^{n-1} (x_{t-m} * M_{k,m})) % P` in `np.uint64`, replacing lags strictly prior to sequence start or a `seg_ids`/`reset_mask` boundary with `0`.
  - **MLX (`src/model/mlx_backend.py`):** Passes `np.uint64` arrays into `mx.array(...)` and runs native `mx.uint64` `*`, `mx.bitwise_xor`, and `%` on device (verified bit-identical to `np.uint64`).
  - **CUDA (`src/model/cuda_backend.py`):** PyTorch lacks full `torch.uint64` arithmetic/modulo kernels on CPU and CUDA. Instead, reinterpret multipliers as `torch.int64` (`view(np.int64)`): two's-complement `*` and `torch.bitwise_xor` are bit-identical to `uint64`. For unsigned modulo `h_u64 % P` (with `P < 2^31`), split `hi = (h >> 32) & 0xFFFFFFFF`, `lo = h & 0xFFFFFFFF` and compute `((hi % P) * ((1 << 32) % P) + (lo % P)) % P` in `int64` with zero overflow (`(P-1)^2 < 2^62 < 2^63-1`) and 100% bit-identical results to `np.uint64` under `torch.compile`.
- **Alternative considered:** Computing hashes in NumPy on CPU and copying indices to GPU each step. Rejected because CPU-GPU synchronization breaks `torch.compile` and adds decode latency.

### 2. Config Fields & Exact Parameter Naming
- **Config flags (`src/model/blocks.py::MambaConfig`):**
  - `use_engram: bool = False`
  - `engram_layers: Optional[list[int]] = None`
  - `engram_orders: list[int] = field(default_factory=lambda: [2, 3])`
  - `engram_n_heads: int = 8`
  - `engram_head_dim: int = 32`
  - `engram_table_size: int = 262139`
  - `engram_conv_width: int = 4`
  - `engram_lr_scale: float = 4.0`
- **Module layout:** Attach `self.engram_blocks` (`list[EngramBlock]` in MLX, `nn.ModuleList` in CUDA, indexed `0..len(engram_layers)-1` via `_engram_layer_map`) ONLY when `config.use_engram` is `True`.
- **Parameter names:** `engram_blocks.{idx}.engram_tables.{t}.weight`, `engram_blocks.{idx}.w_k.weight`, `engram_blocks.{idx}.w_v.weight`, `engram_blocks.{idx}.norm_h.weight`, `engram_blocks.{idx}.norm_k.weight`, and (when `engram_conv_width > 0`) `engram_blocks.{idx}.norm_u.weight`, `engram_blocks.{idx}.conv.weight`, `engram_blocks.{idx}.conv.bias`.
  - Naming the conv layer `conv` automatically leverages `CUDAMambaModel._portable_state_dict`'s existing `.conv.weight` transpose `(out, 1, k) <-> (out, k, 1)`.
  - Initializing `w_v.weight = 0` and `conv.bias = 0` guarantees exact identity (`out_t == 0`) at step 0.

### 3. Recurrent State Representation (`init_state`, `prefill`, `step`, `clone_state`)
- **Decision:** When `use_engram` is `False`, `State` remains `[layer_state(i) for i in range(n_layers)]` — zero change. When `use_engram` is `True`, `State` is a 3-tuple `(layer_states, engram_token_history, engram_conv_states)` where:
  - `engram_token_history`: `int64` tensor of shape `(B, max(engram_orders) - 1)`, initialized to zeros.
  - `engram_conv_states`: list of length `len(engram_layers)`, each `(B, engram_conv_width - 1, d_model)` in fp32 (or `(B, 0)` placeholder when `engram_conv_width == 0`), matching `MambaBlock`'s channel-last conv-state convention.
- **Why:** Nested lists/tuples of arrays are natively traversed by `prefill_decode_parity._leaves()` and `MLXMambaModel.verify_block()`'s `tree_flatten()`, and `clone_state` handles both formats cleanly.
- **Boundary reset in `step`:** `EngramBlock.step` and model `step` accept an optional `reset_mask` (default `None`) that zeroes `engram_token_history` and `engram_conv_state` for reset batch items before lookup and conv.

### 4. Optimizer Routing & FSDP2
- **`src/model/blocks.py::is_muon_param(name, ndim)`:** Return `False` whenever `".engram_tables." in name` (or add a portable helper `is_engram_table_param(name)`). `w_k.weight` and `w_v.weight` remain 2D non-excluded matrices and route to Muon.
- **CUDA (`src/model/backend.py`, `src/model/cuda_train_step.py`):** Split AdamW params into standard params and Engram table params (`weight_decay=0.0`, `engram_lr_scale=cfg.engram_lr_scale`). In `cuda_train_step._accumulate_and_step`, set `group["lr"] = lr * group.get("engram_lr_scale", 1.0)` so Muon's own `lr_scale` is untouched while Engram tables track the schedule at `engram_lr_scale * lr`.
- **MLX (`src/model/backend.py`, `src/model/mlx_train_step.py`):** When `use_engram` is `True`, wrap two `optim.AdamW` instances in `optim.MultiOptimizer` (predicate matching `.engram_tables.` -> `weight_decay=0.0`, `learning_rate=base_lr * cfg.engram_lr_scale`; remainder -> `learning_rate=base_lr`), and update both learning rates in `mlx_train_step._accumulate_and_step` when `isinstance(optimizer, optim.MultiOptimizer)`.
- **FSDP2 (`src/model/cuda_distributed.py::wrap_backbone`):** When `config.use_engram` is `True`, call `fully_shard(block, mesh=mesh, reshard_after_forward=reshard_after_forward)` on each `EngramBlock` in `model.engram_blocks.values()`.

## Risks / Trade-offs

- **[Risk] `engram_table_size >= 2^31` overflow in CUDA `int64` unsigned modulo** → Mitigation: Validate `1 <= engram_table_size < (1 << 31)` in `MambaConfig.validate()` (prime table sizes are ~131K–262K, well below `2^31`).
- **[Risk] Decode latency regression on Apple Silicon MLX from per-table Python loop** → Mitigation: Pre-compute stacked hash indices for all `(order, head)` tables in one vectorized pass and use a single batched gather or compact loop over `len(orders) * n_heads` tables; verify `< 2%` batch-1 decode regression on `config/code-small-dense.yaml` with `scripts/eval_engram_ablation.py`.
- **[Risk] Torch unavailable on local Apple Silicon dev machine** → Mitigation: Verify CUDA backend code via static checks, pure-NumPy simulation of the `int64` unsigned modulo math against `np.uint64`, and register `test_backend_parity_engram` in `tests/test_backend_parity.py::CROSS_BACKEND_TESTS` so CI `parity-macos` runs the live MLX-vs-CUDA gate.
