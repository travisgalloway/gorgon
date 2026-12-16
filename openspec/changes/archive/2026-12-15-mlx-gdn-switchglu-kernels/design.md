# Design

## Context

See `proposal.md` for motivation and issue `#535` scope. Current MLX bottlenecks in `src/model/mlx_backend.py`:
- `GDN2Block.step()` (`src/model/mlx_backend.py:894-954`) executes an unfused depthwise conv (`mx.concatenate` + `mx.sum` + `_silu`) and four separate `(B, H, D, D)` global-memory passes (`S_hat`, `Sk`, `S_new`, `y`), whereas `MambaBlock.step()` already uses `fused_conv_step` and `fused_ssm_recurrence` from `src/model/metal_kernels.py`.
- `MoEBlock._moe_gather()` (`src/model/mlx_backend.py:1489-1524`) calls `np.bincount(np.array(dispatch_expert), minlength=E)` on every MoE layer per token, forcing a synchronous GPU-to-CPU stall followed by a Python loop over all `E` experts (`3 * E` tiny matmuls per layer).
- `src/serve/rewind.py` sits above the single hardware seam (`src/model/interface.py`, enforced by `tests/test_import_guard.py`) and operates solely on opaque `State` snapshots returned by `model.clone_state(state)`. Meanwhile, `src/model/mlx_lm_adapter.py` already wraps `mlx_lm`'s `ArraysCache`/`MambaCache` for the LSP harness via explicit `mx.array` copies and `mx.eval`.

```mermaid
flowchart TD
    subgraph Portable["Above Seam (Zero mlx/torch imports)"]
        RW["src/serve/rewind.py<br/>RewindTree (opaque State)"]
        IF["src/model/interface.py<br/>ModelInterface"]
        RW --> IF
    end

    subgraph MLX["Below Seam (Apple Silicon MLX)"]
        GDN["GDN2Block.step()<br/>src/model/mlx_backend.py"]
        MOE["MoEBlock.step() / forward_prefill()<br/>src/model/mlx_backend.py"]
        TRAIN["forward_seq() / mx.value_and_grad<br/>Pure-MLX Differentiable Fallback"]

        MK_CONV["fused_conv_step<br/>src/model/metal_kernels.py"]
        MK_GDN["fused_gdn2_recurrence (Metal)<br/>src/model/metal_kernels.py"]
        SW_GLU["_moe_switch_glu (mx.gather_mm)<br/>Cached _switch_* weights"]

        IF --> GDN
        IF --> MOE
        IF --> TRAIN

        GDN -->|"Metal fast ON & D <= 256"| MK_CONV
        MK_CONV --> MK_GDN
        GDN -->|"Fallback / OFF / CPU"| TRAIN

        MOE -->|"SwitchGLU ON & top_k < E"| SW_GLU
        MOE -->|"Fallback / OFF / Training"| TRAIN
    end
```

## Goals / Non-Goals

**Goals:**
- Reduce `GDN2Block.step` state traffic from 4 reads + 2 writes of `(B, H, D, D)` to 1 read + 1 write via a single fused Metal kernel (`fused_gdn2_recurrence`) paired with `fused_conv_step`.
- Eliminate GPU-to-CPU host syncs and per-expert Python loops during MoE `step` / `forward_prefill` via `mx.gather_mm` (`SwitchGLU` pattern) while keeping `self.experts` as the sole parameter tree.
- Provide a clean dynamic kill-switch (`GORGON_DISABLE_METAL_FAST=1` or `GORGON_DISABLE_MLX_FAST_KERNELS=1`) for A/B benchmarking and regression tests.
- Audit `mlx-lm`'s `MambaCache`/`ArraysCache` snapshot API against `src/serve/rewind.py` and document the outcome.
- Record measured Apple Silicon decode speedups on `config/code-small-moe.yaml`, `config/ablation-v2-paired-gdn2.yaml`, and `config/ablation-v2-paired-mamba2.yaml` in `docs/benchmarks.md`.

**Non-Goals:**
- Replacing `self.experts` with `mlx_lm.models.switch_layers.SwitchGLU` (would change portable `safetensors` key names from `experts.{e}.{gate,up,down}.weight` to stacked tensors and add an unwanted `mlx-lm` runtime dependency to the `mlx` extra).
- Writing custom Metal backward (VJP) kernels for training.
- Modifying `src/model/cuda_backend.py`, `swift/engine/`, or `src/serve/rewind.py` seam boundaries.

## Decisions

### 1. Fused GDN-2 Metal Decode Kernel (`src/model/metal_kernels.py`)
- **Choice**: Add `_SRC_GDN2_REC`, `get_gdn2_recurrence_kernel()`, and `fused_gdn2_recurrence(...)` in `src/model/metal_kernels.py` using `mx.fast.metal_kernel`.
- **Kernel layout**: Launch `total = B * H * D` threads (`threadgroup = (min(256, total), 1, 1)`), where each thread owns one column `j = idx % D` of state matrix `S[b, h, :, j]` (`(B, H, D, D)` in row-major fp32):
  1. Load `s_col[i] = alpha[b, h] * S[base + i * D + j]` into thread-local registers (`float s_col[256]`) and accumulate `sk += s_col[i] * k[b, h, i]` for `i in 0..D-1`.
  2. Compute `u_j = w[b, h] * v_bar[b, h, j] - b[b, h] * sk`.
  3. Update `s_new = s_col[i] + k[b, h, i] * u_j`, write `S_new[base + i * D + j] = s_new`, and accumulate `y_acc += s_new * q[b, h, i]`.
  4. Write `y_out[b, h, j] = y_acc`.
- **Why over Qwen3-Next's coupled `beta` kernel**: Gorgon's Option C GDN-2 uses decoupled erase (`b`) and write (`w`) gates (`u = w * v_bar - b * Sk`). Accepting `(S_state, q, k, v_bar, alpha, b, w)` directly computes Gorgon's exact recurrence in fp32 without approximation.
- **Conv step reuse**: `GDN2Block.step()` reuses `fused_conv_step` from `src/model/metal_kernels.py` with `di = 3 * self.d_gdn` and `K = self.conv_width` (which already handles `K == 1` cleanly via `if (w_minus_1 > 0)`).
- **Guard**: Fall back to pure MLX when `not is_metal_fast_available()`, `fused is False`, or `D > 256` (register array bound). `GDN2Block.step()` accepts an optional `fused: bool | None = None` keyword argument mirroring `MambaBlock.step()`.

### 2. Zero-Host-Sync `SwitchGLU` Path via `mx.gather_mm` (`src/model/mlx_backend.py`)
- **Choice**: Implement `MoEBlock._moe_switch_glu(xn, cd, topk_ids, gate_kept)` using MLX's native `mx.gather_mm`, mirroring `mlx-lm`'s `SwitchGLU` dispatch:
  - Reshape `xn` to `(N, 1, 1, D)` (cast to `cd`) and `topk_ids` to `(N, k)` (`uint32`).
  - Obtain stacked transposed expert weights `(W_gate_T, W_up_T, W_down_T)` of shapes `(E, D, d_ff)`, `(E, D, d_ff)`, and `(E, d_ff, D)` in compute dtype `cd`.
  - When `N * k >= 64` (prefill / larger batches), sort token-expert pairs by `topk_ids` (`mx.argsort`) and pass `sorted_indices=True` to `mx.gather_mm` for coalesced memory access, then unsort back; for small decode batches (`N * k < 64`, e.g. batch-1 decode with `N=1, k=2..4`), pass `rhs_indices=topk_ids` directly with `sorted_indices=False` (avoiding even the sort overhead, matching `mlx-lm`'s `SwitchGLU` threshold!).
  - Compute:
    - `g = mx.gather_mm(x_in, W_gate_T, rhs_indices=idx, sorted_indices=is_sorted)`
    - `u = mx.gather_mm(x_in, W_up_T, rhs_indices=idx, sorted_indices=is_sorted)`
    - `h = _silu(g) * u`
    - `out = mx.gather_mm(h, W_down_T, rhs_indices=idx, sorted_indices=is_sorted)`
  - Combine in fp32: `mx.sum(_f32(out) * flat_gate[..., None], axis=1)`.
- **Weight caching & invalidation**:
  - Store `(self._switch_gate_w, self._switch_up_w, self._switch_down_w)`, `self._switch_weight_refs`, and `self._switch_cache_dtype` under leading-underscore attributes so `nn.Module.valid_parameter_filter` excludes them from `parameters()`, `trainable_parameters()`, and `_portable_state_dict()`.
  - On each inference call, check `self._switch_cache_dtype == cd` and `all(a is b for a, b in zip(current_refs, self._switch_weight_refs))` where `current_refs` is the tuple of `(e.gate.weight, e.up.weight, e.down.weight)` objects across `self.experts`. Because MLX arrays are immutable, any `load()`, `update()`, or parameter replacement changes object identity and immediately rebuilds the stacked cache.
- **Inference vs. training boundary**:
  - Pass `use_switch=True` only from `MoEBlock.step()` and `MoEBlock.forward_prefill()` (when `is_switch_glu_available()` is True and `self._use_gather` is True).
  - Keep `MoEBlock.forward_seq()` and `MoEBlock.forward_with_aux()` on `_moe_gather` / `_moe_dense` so `mx.value_and_grad` always differentiates through `self.experts` directly, avoiding duplicate weight memory during training and preserving 100% backward gradient parity.
- **Alternatives considered**:
  - *Directly instantiating `mlx_lm.models.switch_layers.SwitchGLU`*: Rejected because it breaks portable `safetensors` weight keys (`experts.{e}.{gate,up,down}.weight`), adds `mlx-lm` as a required dependency, and complicates `CUDA <-> MLX` weight loading.
  - *Stacking expert weights on every decode step without caching*: Rejected because copying `E * 3 * D * d_ff` weights on every token step would negate the grouped-GEMM speedup.

### 3. Unified Fast-Kernel Kill-Switch (`src/model/metal_kernels.py`)
- **Choice**: Update `is_metal_fast_available()` to check `_METAL_FAST_DISABLED` OR live environment variables `GORGON_DISABLE_METAL_FAST` / `GORGON_DISABLE_MLX_FAST_KERNELS` in `("1", "true", "True")`. Add `is_switch_glu_available()` checking the same kill-switches plus `hasattr(mx, "gather_mm")`.
- **Rationale**: Preserves backward compatibility with `tests/test_metal_kernels.py::test_metal_fast_availability_and_toggle` (which monkeypatches `_METAL_FAST_DISABLED`), allows dynamic env toggling inside a single process, and gives benchmarks a single switch to measure fast kernels OFF vs. ON apples-to-apples.

### 4. `mlx-lm` `MambaCache`/`ArraysCache` Snapshot Audit for `src/serve/rewind.py`
- **Choice**: Audit `mlx-lm`'s `MambaCache`/`ArraysCache` snapshot/deep-copy semantics and document findings in `docs/design/25-training-and-serving-frameworks-audit.md` §3.
- **Architectural boundary**: `src/serve/rewind.py` MUST remain portable (no `mlx` or `mlx_lm` imports). `MLXMambaModel.clone_state(state)` already provides $O(1)$ immutable structural cloning at the hardware seam (`[tuple(st) for st in state]`), and `src/model/mlx_lm_adapter.py::checkpoint()/restore()` already handles `mlx_lm` `ArraysCache` cloning via `mx.array(a)` + `mx.eval(...)` because `ArraysCache` has `is_trimmable() == False` and no native `.clone()` method.

## Risks / Trade-offs

- **Extra memory for cached stacked MoE weights during inference** → Stacked `(W_gate_T, W_up_T, W_down_T)` live only on `MoEBlock` instances after `step()`/`forward_prefill()` is invoked (never allocated during training `forward_seq()`), and are stored in compute dtype `cd` (`bf16`/`fp16` during quantized/mixed-precision serving). For `code-small-moe` (`fp32`), this is ~1.5 GB extra unified memory during Python inference, well within 32 GB Apple Silicon unified memory.
- **fp32 numerical drift between `mx.gather_mm` / Metal GDN-2 kernel and pure-MLX/CUDA** → Metal fused accumulation order differs slightly from einsum/matmul reduction order; mitigated by keeping all GDN-2 state math and MoE gate combination in fp32 and gating with `rtol=1e-4, atol=1e-5` across `test_metal_kernels.py`, `test_gdn2.py`, and `GORGON_REQUIRE_BOTH_BACKENDS=1 pytest tests/test_backend_parity.py`.
- **First-call Metal kernel JIT compilation overhead in benchmarks** → Mitigated by running untimed warmup steps (`--warmup-steps` / 32 warmup tokens) before timing decode tok/s, matching existing `docs/benchmarks.md` protocol.
- **No `mlx-lm` installed in base `.venv`** → All runtime fast paths use `mlx.core` directly (`mx.fast.metal_kernel`, `mx.gather_mm`), so zero new dependency is required; the `MambaCache`/`ArraysCache` audit inspects `src/model/mlx_lm_adapter.py` and upstream `mlx-lm` cache semantics cleanly.
