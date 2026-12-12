# Design

## Context

See `proposal.md` for motivation and scope (`#484`, `docs/design/23-model-verification-strategy.md` §3 Stages 2–3, `docs/design/22-gdn2-phase-hybrid.md`).

Current codebase constraints that shape the design:
- **Single hardware seam:** Modules in `src/eval/` and `src/conformance/` MUST use only NumPy and the Python standard library (`tests/test_import_guard.py::PORTABLE_MODULES`).
- **Backend state layout (`init_state` / `prefill` / `step`):** Both `src/model/cuda_backend.py` and `src/model/mlx_backend.py` represent opaque `State` identically: `layer_states` (or `(layer_states, engram_hist, engram_convs)` when `config.use_engram=True`), where recurrent layer `i` holds `(conv_s, S_s)` for Mamba-2 (`S_s` shape `(B, H, P, N)`, fp32) and `(conv_s, S_s, prev_v, pos_s)` for GDN-2 (`S_s` shape `(B, Hg, Dg, Dg)`, fp32).
- **Existing scalar formulas:**
  - `dt_bias` inverse-softplus: `dt + log(-expm1(-dt))` in `cuda_backend.py:356` and `mlx_backend.py:206`.
  - GDN-2 L2 norm: `q / sqrt(sum(q * q, dim=-1, keepdim=True) + 1e-6)` in `cuda_backend.py:1023-1024, 1113-1114` and `mlx_backend.py:833-834, 912-913` — zero-norm guarded by `1e-6`, but vulnerable to fp32 `q * q` overflow for `|q| > 1.84e19`.
  - `RMSNorm`: `weight * (x * rsqrt(mean(x * x) + eps))` in `cuda_backend.py:247-261` and `mlx_backend.py:90-104` (already upcasts bf16/fp16 to fp32; fp32 path is intentionally bit-identical to checked-in Swift/MLX parity oracles).
- **Herbie availability:** `herbie` (Racket CLI) is not installed on the dev host or GitHub runners, so scalar numerical verification must run deterministically via an fp64-reference ULP / cancellation / subnormal / overflow audit in pure Python/NumPy.

```mermaid
flowchart TD
    subgraph Portable["Portable Layer (NumPy/stdlib only, registered in PORTABLE_MODULES)"]
        ST["src/eval/state_tracking.py<br/>Parity, ModArith, S5 Cayley table<br/>(inputs, targets, mask) + eval metrics"]
        SNA["src/conformance/state_norm_audit.py<br/>extract_recurrent_state_norms()<br/>check_state_norm_trajectory() 1x..16x"]
        SSA["src/conformance/scalar_stability.py<br/>fp64 ULP/cancellation/overflow audit<br/>dt_bias, GDN-2 L2-norm, RMSNorm"]
    end

    subgraph Backends["Hardware Backends (behind ModelInterface)"]
        CUDA["src/model/cuda_backend.py<br/>_safe_l2_norm(x, eps=1e-6)"]
        MLX["src/model/mlx_backend.py<br/>_safe_l2_norm(x, eps=1e-6)"]
    end

    CLI["scripts/eval_state_tracking.py<br/>--mode state-tracking | state-norm | scalar-audit | all<br/>--backend auto|cuda|mlx --json-out"] --> ST
    CLI --> SNA
    CLI --> SSA
    CLI --> CUDA
    CLI --> MLX

    TESTS["tests/test_state_tracking.py<br/>portable unit + CPU-torch/MLX integration"] --> Portable
    TESTS --> Backends
    CI[".github/workflows/ci.yml<br/>portable + cuda-cpu jobs"] --> TESTS
```

## Goals / Non-Goals

**Goals:**
- Provide fast, deterministic tiny-proxy state-tracking probes (`Parity`, `ModArith`, `S5`) that run in seconds on CPU torch or MLX and support $2\times\text{–}4\times$ length extrapolation.
- Provide a backend-agnostic $1\times \to 16\times$ long-context recurrent state-norm $\|S_t\|_F$ audit covering both Mamba-2 and GDN-2 (including paired and interleaved configs, with or without attention/MoE/Engram) via both `prefill` and `step`.
- Audit all three target scalar nonlinearities against fp64 references and harden GDN-2 L2 normalization in both `cuda_backend.py` and `mlx_backend.py` against fp32 square overflow without disturbing normal-range bit-identity or `~1e-4` cross-backend parity.
- Record concrete `mamba2` vs. `gdn2` comparison numbers in `docs/benchmarks.md` and update `docs/roadmap.md`, `docs/design/22-gdn2-phase-hybrid.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

**Non-Goals:**
- Changing `RMSNorm`'s normal-range fp32 formula (would risk drifting checked-in Swift/MLX parity fixtures); instead, we audit `RMSNorm` across normal, zero, subnormal, fp16/bf16 mixed-precision, and extreme inputs and document its safe fp32 envelope.
- Running multi-hour GPU training curves; `scripts/eval_state_tracking.py` targets fast local/CPU-torch verification while accepting configurable `--steps`, `--d-model`, and `--n-layers` for larger runs.

## Decisions

### 1. State-Tracking Task Formulations (`src/eval/state_tracking.py`)
- **Contract:** Return `(inputs, targets, mask)` int64 arrays of shape `(B, L)`, identical to `src/eval/retrieval_probe.py::make_recall_batch`, so they plug directly into `backend.make_sft_train_step(model, opt)` with zero training-loop boilerplate.
- **Tasks:**
  - `parity`: `vocab_size = 2` (`{0, 1}`). Input $x_t \in \{0, 1\}$; target $y_t = \left(\sum_{j=0}^t x_j\right) \bmod 2$.
  - `mod_arith`: `vocab_size = modulus` (default `5`, validated `modulus >= 2`). Input $x_t \in \{0, \dots, m-1\}$; target $y_t = \left(\sum_{j=0}^t x_j\right) \bmod m$.
  - `s5`: `vocab_size = 120` ($|S_5| = 5! = 120$). Canonical lexicographic enumeration of `itertools.permutations(range(5))` with cached `(120, 120)` Cayley table `table[a, b]` encoding permutation composition `(a ∘ b)(i) = a[b[i]]`. Running state $p_0 = x_0$, $p_t = \text{table}[x_t, p_{t-1}]$. Supports optional `n_generators` restriction on input symbols while targets span all 120 group elements.
- **Supervision:** Support `supervision="dense"` (default: `mask = 1` at all positions, accelerating tiny-proxy convergence while still reporting `final_acc` at position `L-1` and `seq_exact_acc`) and `supervision="final"` (`mask = 1` only at `L-1`).
- **Length extrapolation:** Train at `train_seq_len` (e.g., `16`), evaluate on held-out batches at `train_seq_len` (`1x`), `2 * train_seq_len` (`2x`), and optionally `4 * train_seq_len` (`4x`) — valid for both Mamba-2 and GDN-2 because neither has fixed absolute positional embeddings.
- **Alternative considered:** Encoding explicit `=` separator tokens or text-formatted arithmetic. Rejected because pure group-element token streams match the canonical state-tracking literature (`arXiv:2404.08819`, `arXiv:2411.12537`, `arXiv:2412.06464`) and keep vocabulary tiny for fast tiny-proxy runs.

### 2. Long-Context Recurrent State-Norm Audit (`src/conformance/state_norm_audit.py`)
- **State extraction:** `extract_recurrent_state_norms(state, config, to_numpy)` inspects `state[0]` when `config.use_engram` else `state`, skips attention layers (`config.is_attention_layer(i)`) and stateless sequential MoE layers (`config.block_mode != "paired" and config.is_moe_layer(i)`), and reads `layer_state[1]` (fp32 `S_t`) for both `mamba2` and `gdn2`. Computes fp64 Frobenius norm `float(np.linalg.norm(arr.astype(np.float64)))` per recurrent layer.
- **Rollout modes:**
  - `mode="prefill"` (default): generates one deterministic token sequence of length `max(multiples) * train_seq_len` and calls `model.prefill(tokens[:, :L_k], last_only=True)` at each checkpoint `L_k = m * train_seq_len` (`m in (1, 2, 4, 8, 16)`). This runs in milliseconds via parallel scan and directly verifies chunkwise carry-out state stability.
  - `mode="step"`: initializes `state = model.init_state(batch_size)` and steps token-by-token through `max(multiples) * train_seq_len`, recording `||S_t||_F` at each `L_k`. Directly verifies single-step recurrent state stability.
- **Boundedness assertions (`check_state_norm_trajectory`):**
  - Anti-vacuity: requires `>= 1` checkpoint and `>= 1` recurrent layer.
  - Finiteness: every norm must satisfy `math.isfinite(val)` and `val >= 0.0`.
  - Upper bound: `max_norm_seen <= max_norm` (default `1e4`).
  - Growth ratio: for every layer, `norm(L_max) / max(norm(L_min), 1e-6) <= max_growth_ratio` (default `50.0`), catching exponential blow-up across $1\times \to 16\times$ context extension.

### 3. Scalar Stability Audit (`src/conformance/scalar_stability.py`) & GDN-2 Overflow Guard
- **Scale-invariant GDN-2 L2 normalization (`_safe_l2_norm` in `cuda_backend.py` and `mlx_backend.py`):**
  - Replace `x / sqrt(sum(x * x, dim=-1, keepdim=True) + 1e-6)` with:
    ```python
    scale = max(max(|x|, dim=-1, keepdim=True), 1.0)  # detached / stop_gradient
    xs = x / scale
    eps_scaled = eps / (scale * scale)
    return xs / sqrt(sum(xs * xs, dim=-1, keepdim=True) + eps_scaled)
    ```
  - **Why:**
    1. When `max(|x|) <= 1.0`: `scale == 1.0`, so the computation is **100% bit-identical** to the original formula (including exact `0 -> 0` zero-norm guard).
    2. When `max(|x|) = 1e20`: `scale == 1e20`, `max(|xs|) == 1.0`, `xs * xs` never overflows fp32, `eps / scale^2` underflows cleanly to `0.0`, and the output is a finite unit vector (`||y||_2 == 1.0`) with zero `NaN`/`Inf`.
    3. Under autograd, because `y(x)` is algebraically independent of any positive constant `scale`, detaching `scale` (`scale.detach()` in PyTorch, `mx.stop_gradient(scale)` in MLX) yields the exact mathematical gradient without overflow.
- **Audit scope in `src/conformance/scalar_stability.py`:**
  - `audit_inv_softplus`: compares fp32 `dt + log(-expm1(-dt))` against naive `log(exp(dt) - 1)` and fp64 reference over log-spaced `dt in [1e-7, 1e2]` plus subnormal/extreme probes (`1e-38`, `50.0`, `100.0`). Reports max ULP error, max relative error, and demonstrates naive overflow at `dt >= 89.0`.
  - `audit_l2_norm`: compares naive `x / sqrt(sum(x^2) + eps)` vs hardened `_safe_l2_norm` against fp64 reference on normal scales (`1e-2 .. 1e4`), zero vectors, subnormals (`1e-25`), and extreme vectors (`1e20`). Confirms zero `NaN`/`Inf`, unit norm at `1e20`, and exact zero on zero input.
  - `audit_rmsnorm`: compares fp32 `RMSNorm` and mixed-precision fp16/bf16-upcast `RMSNorm` against fp64 reference on normal scales, zero vectors, subnormals, and fp16-overflow-prone magnitudes (`|x| = 300`, where raw fp16 `x^2` overflows `65504` but fp32-upcast `RMSNorm` stays finite and accurate).

### 4. CI Wiring & Living Docs
- Add `tests/test_state_tracking.py` to `.github/workflows/ci.yml` `cuda-cpu` job's pytest invocation (without changing workflow triggers or adding `if:` guards, preserving `tests/test_workflow_triggers.py`).
- Register `"src.eval.state_tracking"`, `"src.conformance.state_norm_audit"`, and `"src.conformance.scalar_stability"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- Add `CONF-8` row in `docs/feature-matrix.md` and `docs/test-plan.md`, record measured `mamba2` vs `gdn2` results in `docs/benchmarks.md`, and cross-link the Stage 2 backbone-freeze verification evidence in `docs/roadmap.md` and `docs/design/22-gdn2-phase-hybrid.md`.

## Risks / Trade-offs

- **[Risk] Tiny-proxy `S5` training on CPU torch may be slow if default steps/batch size are too large** → Mitigation: keep unit test budgets tiny (`d_model=32`, `n_layers=2`, `seq_len=8..16`, `steps=10..20`) so `tests/test_state_tracking.py` finishes in <10s on CPU torch, while `scripts/eval_state_tracking.py` defaults to a practical benchmark budget (`steps=150..300`, configurable via CLI flags).
- **[Risk] `_safe_l2_norm` in `GDN2Block` could subtly shift existing GDN-2 fp32 parity if `scale` differs between CUDA and MLX** → Mitigation: `max(|x|)` and `max(..., 1.0)` are exact IEEE-754 operations with identical results in PyTorch and MLX; run `tests/test_backend_parity.py` (and `test_gdn2*.py` / `test_backward_causality.py`) to confirm fp32 `rtol=1e-4, atol=1e-5` parity holds.
- **[Risk] `tests/test_workflow_triggers.py` or `tests/test_ci_macos_budget.py` could have expectations about `ci.yml`** → Mitigation: only append `tests/test_state_tracking.py` to the existing `cuda-cpu` `pytest` command in `.github/workflows/ci.yml` and verify `tests/test_workflow_triggers.py` passes.
