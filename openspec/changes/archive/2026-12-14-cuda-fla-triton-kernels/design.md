# Design

## Context

See `proposal.md` for motivation and scope (`#531`).

Currently in `src/model/cuda_backend.py`:
- `SelectiveSSM.parallel` dispatches to `mamba-ssm`'s `mamba_chunk_scan_combined` via a lazy probe `_fused_scan()`, falling back to pure PyTorch.
- `GDN2Block._chunkwise_scan` has a minimal eager top-level import (`from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_GDN`) gated behind `os.environ.get("GORGON_ENABLE_FLA") == "1"` and `seg is None`, with no `cu_seqlens` varlen packing and no `fused_recurrent_gated_delta_rule` decode path in `GDN2Block.step`.
- `tests/test_import_guard.py` enforces `FORBIDDEN_ROOTS = ("mlx", "torch", "bitsandbytes")`, which does not yet list `"fla"` or `"triton"`.
- `docs/runbooks/cuda-vm-e2e-plan.md` unpacks `scan_ok, conv_ok = fast_path_status()`, so `fast_path_status()` must retain its 2-tuple signature.
- Local development and macOS CI run PyTorch CPU + MLX without CUDA/FLA installed, so all dispatch logic, `cu_seqlens` packing, fallback guards, and fake-FLA kernel parity must be hermetically testable on CPU while real FLA kernel tests run automatically when CUDA + `fla` are present.

## Goals / Non-Goals

**Goals:**
- Lazy, zero-overhead FLA kernel auto-detection behind `src/model/cuda_backend.py` with `GORGON_DISABLE_FLA=1` opt-out.
- Exact `seg_ids` -> `cu_seqlens` (`IS_VARLEN`) document-boundary isolation for multi-batch, chunk-aligned, and arbitrary mid-chunk packed sequences.
- Full GDN-2 FLA acceleration for both sequence prefill/training (`chunk_gated_delta_rule`) and single-step decode (`fused_recurrent_gated_delta_rule`), preserving Option C RoPE phase rotation, 2-tap trapezoidal write blending, `reset_mask`, and fp32 `~1e-4` parity.
- Optional FLA Mamba-2 dispatch in `SelectiveSSM.parallel` when exposed by the installed `fla` version, preserving the `mamba-ssm` -> pure-PyTorch fallback chain.
- Strict seam enforcement (`fla`, `triton` added to `tests/test_import_guard.py::FORBIDDEN_ROOTS`).

**Non-Goals:**
- Writing custom Triton kernels or forking `fla-org/flash-linear-attention`.
- Removing `mamba-ssm`, `causal-conv1d`, or the pure-PyTorch reference implementations.
- Touching `src/model/interface.py`, `src/model/mlx_backend.py`, or any portable module above the seam.

## Architecture & Dispatch Flow

```mermaid
flowchart TD
    IN["GDN2Block._run_seq / step<br/>(src/model/cuda_backend.py)"]
    PREP["Pre-scan transforms (exact, real-valued):<br/>1. Causal Conv1D + SiLU (seg-masked)<br/>2. _safe_l2_norm(q, k)<br/>3. RoPE phase rotation (per-doc pos reset)<br/>4. Trapezoidal v_bar blend (seg-masked)"]
    GATE{"CUDA tensor AND<br/>GORGON_DISABLE_FLA != 1 AND<br/>FLA probe available AND<br/>min(b) >= 1e-2?"}
    VARLEN{"seg_ids is not None?"}
    CU["Flatten (B,L) -> (1, B*L)<br/>_seg_ids_to_cu_seqlens(seg_ids)"]
    FLA_CHUNK["fla.ops.gated_delta_rule<br/>.chunk_gated_delta_rule<br/>(v_scaled = (w/b)*v_bar, g=log(alpha), beta=b)"]
    FLA_REC["fla.ops.gated_delta_rule<br/>.fused_recurrent_gated_delta_rule<br/>(single-step decode, initial_state=S_state)"]
    FALLBACK["Pure-PyTorch WY chunkwise scan<br/>or 1-step recurrence (exact fp32)"]
    OUT["Reshape (B,L,H,D) -> out_norm * SiLU(g) -> out_proj"]

    IN --> PREP --> GATE
    GATE -- "No (CPU / absent / disabled / b < 1e-2)" --> FALLBACK --> OUT
    GATE -- "Yes (sequence)" --> VARLEN
    GATE -- "Yes (step)" --> FLA_REC --> OUT
    VARLEN -- "Yes" --> CU --> FLA_CHUNK --> OUT
    VARLEN -- "No" --> FLA_CHUNK --> OUT
```

```mermaid
flowchart LR
    SSM["SelectiveSSM.parallel<br/>(src/model/cuda_backend.py)"]
    G1{"CUDA AND FLA Mamba-2<br/>available AND not disabled?"}
    G2{"CUDA AND mamba-ssm<br/>_fused_scan() available?"}
    FLA_M2["FLA Mamba-2 Triton kernel<br/>(with cu_seqlens if seg_ids)"]
    MSSM["mamba_chunk_scan_combined<br/>(with seq_idx if seg_ids)"]
    PT["Pure-PyTorch SSD chunked scan<br/>(_chunk_seg_mask if seg_ids)"]

    SSM --> G1
    G1 -- "Yes" --> FLA_M2
    G1 -- "No" --> G2
    G2 -- "Yes" --> MSSM
    G2 -- "No" --> PT
```

## Decisions

### 1. Option C Phase-Rotated GDN-2 Factoring (Spike Conclusion)
- **Decision:** Keep Option C RoPE phase rotation (`gdn_use_rope_phase=True`) and 2-tap trapezoidal write discretization (`gdn_use_trapezoidal=True`) as pre-scan real-valued PyTorch ops outside FLA's real-valued `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule`. Do **not** fork or write a custom Triton kernel.
- **Mathematical Proof:**
  1. RoPE applies a real block-diagonal orthogonal rotation $R(\theta_t) \in SO(d_k)$ to L2-normalized $q_t, k_t \in \mathbb{R}^{d_k}$, producing real-valued unit-norm vectors $\tilde{q}_t, \tilde{k}_t \in \mathbb{R}^{d_k}$ with $\|\tilde{q}_t\|_2 = \|\tilde{k}_t\|_2 = 1$.
  2. Trapezoidal discretization computes $\bar{v}_t = (1 - \gamma_t) v_t + \gamma_t v_{t-1}$ (with $v_{t-1} = 0$ at document starts / `reset_mask`), producing a real-valued $\bar{v}_t \in \mathbb{R}^{d_v}$.
  3. Gorgon's decoupled erase/write GDN-2 recurrence $S_t = \alpha_t S_{t-1}(I - b_t \tilde{k}_t \tilde{k}_t^\top) + w_t \tilde{k}_t \bar{v}_t^\top$ is algebraically identical to FLA's $S_t = \exp(g_t) S_{t-1}(I - \beta_t \tilde{k}_t \tilde{k}_t^\top) + \beta_t \tilde{k}_t (v^{\text{fla}}_t)^\top$ under $g_t = \log(\alpha_t)$, $\beta_t = b_t$, and $v^{\text{fla}}_t = \frac{w_t}{b_t} \bar{v}_t$ whenever $b_t > 0$.
  4. When $\min(b) < 10^{-2}$, the `w / b` rescaling can lose fp32 precision; the guard `bool((b >= 1e-2).all().item())` falls back to the exact pure-PyTorch path.
- **Alternative Considered:** Fusing RoPE and decoupled `(b, w)` into a custom Triton kernel fork of FLA. Rejected because pre-scan RoPE/trapezoidal is $O(B L d)$ elementwise (negligible vs. the $O(B L H D^2)$ state scan) and avoids maintaining a divergent Triton kernel across FLA upgrades.

### 2. Optional Dependency Extra & Lazy Auto-Detection (`pyproject.toml`, `src/model/cuda_backend.py`)
- **Decision:** Add a dedicated `cuda-fla = ["torch>=2.0", "flash-linear-attention>=0.2"]` extra in `pyproject.toml` (leaving `cuda` and `cuda-fast` untouched). Implement lazy sentinel-cached probes (`_fla_chunk_gdn()`, `_fla_recurrent_gdn()`, `_fla_mamba2_scan()`) and `fla_status() -> dict[str, bool]` in `src/model/cuda_backend.py`. Auto-enable FLA when installed on CUDA unless `GORGON_DISABLE_FLA=1` is set.
- **Rationale:** Matches `_fused_scan()` / `_te_linear_cls()` conventions, keeps `fast_path_status()`'s 2-tuple signature intact for `docs/runbooks/cuda-vm-e2e-plan.md`, and mirrors `GORGON_DISABLE_METAL_FAST=1` for A/B benchmarking.
- **Alternative Considered:** Replacing `cuda-fast` with `fla` or keeping `GORGON_ENABLE_FLA=1` opt-in. Rejected because `cuda-fast` is still used for `causal-conv1d` and existing `mamba-ssm` workflows, and opt-in env flags cause silent pure-PyTorch throughput traps on GPU pods.

### 3. `seg_ids` -> `cu_seqlens` Varlen Conversion (`_seg_ids_to_cu_seqlens`)
- **Decision:** Add `_seg_ids_to_cu_seqlens(seg_ids: torch.Tensor) -> torch.Tensor` in `src/model/cuda_backend.py`:
  - Given `seg_ids` of shape `(B, L)`, for each batch row `b in 0..B-1`, detect internal boundaries where `seg_ids[b, 1:] != seg_ids[b, :-1]`, offset by `b * L`, and include batch boundaries `b * L` and `B * L`.
  - Returns a 1D `torch.long` tensor on `seg_ids.device` of shape `(N_segments + 1,)` starting with `0` and ending with `B * L`.
  - When `seg is not None`, reshape `(q, k, v_scaled)` from `(B, L, H, D)` to `(1, B*L, H, D)` and `(g_log, b)` from `(B, L, H)` to `(1, B*L, H)`, invoke FLA with `cu_seqlens=cu_seqlens` (if accepted by the installed FLA signature via `inspect.signature` caching), and reshape output back to `(B, L, H, D)`.
- **Edge Case:** If `return_state=True` and `seg_ids is not None`, `GDN2Block._run_seq` already raises `NotImplementedError` (matching `ModelInterface.prefill`), so `cu_seqlens` is never combined with `return_state=True`.

### 4. `fused_recurrent_gated_delta_rule` in `GDN2Block.step`
- **Decision:** In `GDN2Block.step`, after applying `reset_mask`, conv, L2 norm, RoPE, and trapezoidal `v_bar`, if FLA recurrent decode is available on CUDA (`_fla_recurrent_gdn()`), `GORGON_DISABLE_FLA != "1"`, and `bool((b >= 1e-2).all().item())`:
  - Expand `(q, k, v_scaled)` to `(B, 1, H, D)` and `(g_log, b)` to `(B, 1, H)`.
  - Call `fused_recurrent_gated_delta_rule(q, k, v_scaled, g=g_log, beta=b, scale=1.0, initial_state=_f32(S_state), output_final_state=True)` (passing `head_first=False` only if in signature).
  - Squeeze `y` to `(B, H, D)` and return `S_new.to(torch.float32)`.
- **Rationale:** Matches exact 1-step recurrence math while allowing fused Triton state updates on CUDA decode.

### 5. Hermetic CPU Testing Strategy (`tests/test_cuda_fla.py`)
- **Decision:** Separate tests into:
  1. **Always-run CPU hermetic tests** (run on macOS and Linux `cuda-cpu` CI):
     - Lazy probe behavior (no eager `fla` import on `cuda_backend` import; `fla_status()` dict shape; `fast_path_status()` 2-tuple preserved).
     - `GORGON_DISABLE_FLA=1` kill-switch behavior.
     - `_seg_ids_to_cu_seqlens` across single-batch, multi-batch (`B > 1`), single-doc, chunk-aligned docs, mid-chunk unaligned docs, and 1-token docs.
     - Monkeypatched fake-FLA kernel (implementing the exact FLA `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule` contracts on CPU, including `cu_seqlens` varlen slicing) verifying that `GDN2Block` dispatches to FLA, passes the exact transformed tensors (`g_log`, `beta`, `v_scaled`, `cu_seqlens`, `initial_state`), and matches pure-PyTorch `forward`, `prefill`, `step`, `reset_mask`, and `doc_boundary` within `rtol=1e-4, atol=1e-5` (both with and without RoPE phase + trapezoidal).
     - Small erase gate (`b < 1e-2`) fallback verification (fake-FLA is NOT called, output is exact and finite).
     - Mamba-2 fallback chain verification.
  2. **CUDA + real-FLA acceptance tests** (gated behind `_require_cuda_fla` fixture, skipping cleanly when CUDA or `fla` is absent):
     - Real `chunk_gated_delta_rule` + `fused_recurrent_gated_delta_rule` conformance (`forward == step`, `prefill == decode`, `doc_boundary` with `cu_seqlens`, `FLA == pure-PyTorch` in fp32 at `rtol=1e-4, atol=1e-5`).

## Risks / Trade-offs

- **[FLA API signature drift across versions]** (`head_first` deprecation, `cu_seqlens` kwarg presence, Mamba-2 op module path) → Inspect and cache callable parameter names once per probe (`inspect.signature`), passing optional kwargs (`head_first`, `cu_seqlens`) only when supported, and cleanly falling back to pure PyTorch if `cu_seqlens` is unsupported on an older FLA version.
- **[Host sync from `bool((b >= 1e-2).all().item())` on CUDA]** → Keeps numerical safety against `w / b` blow-up; acceptable for fp32 conformance and initial integration, and can be guarded or eliminated in a future compiled/bf16 pass if profiling shows a stall (noted as a follow-up optimization, not a blocker).
- **[Non-CUDA development host cannot measure live GPU tok/s]** → Record exact benchmark reproduction commands and an honest "pending CUDA host measurement" provenance row in `docs/benchmarks.md` (mirroring the established provenance discipline in `docs/benchmarks.md` for Xcode-gated Swift rows and Hopper FP8 rows).
- **[Seam leakage if `fla` or `triton` is imported above `src/model/`]** → Add `"fla"` and `"triton"` to `tests/test_import_guard.py::FORBIDDEN_ROOTS` and keep all probes strictly inside `src/model/cuda_backend.py`.
