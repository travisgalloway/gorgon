# Design: Quamba2 / MambaQuant KLT & Smooth-Fused Rotations for W4+KV8 (`#462`)

## Context

See `proposal.md` for motivation and scope. Gorgon's existing quantization stack (`src/eval/quantize.py`, `scripts/quantize_checkpoint.py`, `src/conformance/quant_parity.py`, `swift/engine/Sources/MonicaEngine/Quantization.swift`) already implements:
- Portable pure-NumPy `mx.quantize`-compatible group-wise affine quantization (`mlx_affine_quantize` / `pack_uint32_codes`).
- A `<weights>.safetensors.config.json` sidecar with `"quant": {"mode": "affine", "group_size": 64, "targets": {path: bits}}` consumed directly by both Python (`src/train/checkpoint.py::load_weights`) and Swift (`QuantSpec`).
- Statistical logit parity (`check_quant_parity` in `src/conformance/quant_parity.py`) and long-context needle retrieval (`src/eval/code_needle.py`) plus recurrent state-norm extraction (`src/conformance/state_norm_audit.py::extract_recurrent_state_norms`).

However, naive W4 quantization has no offline outlier rotation/smoothing, does not distinguish `x_proj` (`B`/`C`) at INT8 from `in_proj`/`out_proj`/MoE linears at W4, has no `kv_cache_bits=8` (KV8) attention cache path, has no expert-balanced MoE calibration sampler, and lacks both the `<= 2%` relative BPB gate and the 32k–128k `code_needle` state-drift gate.

## Goals / Non-Goals

**Goals:**
- Implement pure-NumPy, above-the-seam offline **MambaQuant Smooth-Fused + KLT-Enhanced** (`"smooth_klt"`) and **Quamba2 channel sorting + compute-invariance rearrangement** (`"quamba2"`) folded strictly into existing weights and `RMSNorm` parameters (**zero runtime rotation overhead**, identical safetensors parameter keys/shapes).
- Explicitly forbid plain QuaRot-style Hadamard rotations on Mamba-2 (`ValueError` citing arXiv:2501.13484).
- Implement **expert-balanced calibration sampling** for MoE W4 linears so rare/specialized experts do not clip.
- Enforce the W4+KV8 precision policy (`dt_proj`/`A_log`/`D`/`conv1d`/`router`/`h` FP16/FP32; `x_proj` `B`/`C`, `embedding`, and KV cache INT8; `in_proj`, `out_proj`, attention projections, MoE expert linears W4 g64).
- Add optional `kv_cache_bits: Optional[int] = None` to `MambaConfig` and `AttentionBlock` (MLX + CUDA) with `forward == prefill == step` parity.
- Extend `src/conformance/quant_parity.py` with `check_bpb_degradation` (`<= 2%` relative BPB) and `src/eval/code_needle.py` with `evaluate_code_needle_state_drift` (32k–128k default ladder).

**Non-Goals:**
- No online/runtime rotation matrices or custom Metal/CUDA rotation kernels.
- No W4A4 activation quantization.
- No breaking changes to Swift's `QuantSpec` JSON schema (`mode`, `group_size`, `targets`).

## Architecture & Offline Folding Dataflow

```mermaid
flowchart LR
    A["FP16/FP32 Checkpoint<br/>(weights.safetensors + MambaConfig)"] --> B["Expert-Balanced Calibration<br/>(src/eval/quant_rotations.py)"]
    B --> C{"Rotation Policy Gate"}
    C -- "hadamard / quarot" --> X["ValueError (Forbidden on Mamba-2<br/>arXiv:2501.13484)"]
    C -- "smooth_klt" --> D["MambaQuant Offline Folding<br/>1. Pre-Norm Smooth-Fused<br/>2. SwiGLU up->down Smooth<br/>3. SSM B/C State-Space KLT<br/>4. Attn V/O Head KLT & Untied Residual KLT"]
    C -- "quamba2" --> E["Quamba2 Offline Rearrangement<br/>1. Pre-Norm Smooth-Fused<br/>2. Mamba-2 Intra-Head & Head Sorting<br/>3. MoE d_ff Channel Sorting<br/>4. Residual d_model Channel Sorting"]
    D --> F["W4+KV8 Policy & Packing<br/>(src/eval/quantize.py)<br/>W4: in_proj, out_proj, MoE, Attn<br/>INT8: x_proj (B/C), embedding, KV8<br/>FP16/32: dt_proj, A_log, D, conv, router, h"]
    E --> F
    F --> G["Standard Quantized Checkpoint<br/>(Zero Runtime Rotation Overhead)"]
    G --> H["Conformance Gates<br/>1. quant_parity.check_bpb_degradation (<=2%)<br/>2. code_needle.evaluate_code_needle_state_drift (32k-128k)"]
```

## Decisions

### 1. Exact Mathematical Invariance with Zero Runtime Overhead (`src/eval/quant_rotations.py`)

Every offline transform folds directly into existing checkpoint weights so that loading the transformed FP32 checkpoint into an unmodified `MLXMambaModel`, `TorchMambaModel`, or Swift `MonicaModel` produces identical outputs (`rtol=1e-4, atol=1e-4` before quantization):

1. **Pre-Norm Smooth-Fused Scaling (`RMSNorm` $\leftrightarrow$ downstream linears)**:
   For any block with pre-norm $\gamma \in \mathbb{R}^{d_{\text{model}}}$ feeding linear weights $\{W_k\}$ (Mamba `in_proj`; MoE `router`, `experts.*.gate/up`, `shared_experts.*.gate/up`; Attention `qkv_proj`/`q_proj`/`g_proj`; GDN-2 `qkv_proj`), compute per-channel scale:
   $$s_j = \text{clip}\!\left(\frac{(\max_t |x_{n,t,j}|)^\alpha}{(\max_{k,i} |W_{k,i,j}|)^{1-\alpha}},\ \epsilon,\ \epsilon^{-1}\right)$$
   Fold $\gamma' = \gamma / s$ into `norm.weight` and $W'_k = W_k \operatorname{diag}(s)$ into every consumer linear of that norm. Because all consumers receive the same $s$, $(x_n \odot s^{-1})(W_k \operatorname{diag}(s))^T = x_n W_k^T$ holds identically.
2. **SwiGLU Expert `up` $\leftrightarrow$ `down` Smooth-Fused Scaling**:
   In `_Expert`, `y = W_down @ (SiLU(W_gate @ x) * (W_up @ x))`. Because multiplication by `W_up @ x` is linear in the intermediate channels, folding positive $s_{\text{up}}$ as $W'_{\text{up}} = \operatorname{diag}(s_{\text{up}}^{-1}) W_{\text{up}}$ and $W'_{\text{down}} = W_{\text{down}} \operatorname{diag}(s_{\text{up}})$ leaves `SiLU(W_gate @ x)` untouched and preserves exact invariance while suppressing `W_down` W4 column outliers.
3. **MambaQuant KLT-Enhanced Orthogonal Rotations (`method="smooth_klt"`)**:
   Compute KLT orthogonal eigenvectors $Q$ via symmetric eigendecomposition (`np.linalg.eigh`) of the regularized calibration covariance $C = \frac{1}{N} X^T X + \lambda I$, and fold $Q$ strictly into **orthogonally invariant** linear pairs:
   - **Mamba-2 SSM `B`/`C` state-space KLT ($Q_N \in O(d_{\text{state}})$)**: In `SelectiveSSM`, $A_h$ and $\Delta_h$ are scalars per head, so $h_t = e^{\Delta_t A} h_{t-1} + \Delta_t B_t x_t$, $y_t = C_t^T h_t$ is 100% invariant to $B'_t = Q_N^T B_t$, $C'_t = Q_N^T C_t$ folded into the `B` (`[dt_rank : dt_rank + d_state]`) and `C` (`[dt_rank + d_state :]`) row slices of `x_proj.weight`.
   - **Attention `V`/`O` per-head KLT ($Q_v \in O(d_{\text{head}})$)** (when `attn_output_gate=False` and `n_kv_heads == n_attn_heads`): fold $Q_v^T$ into the `V` rows of `qkv_proj.weight` and $Q_v$ into the corresponding head columns of `o_proj.weight`. (When GQA `n_kv_heads < n_attn_heads`, apply a shared KV-group orthogonal $Q_v$ to each KV head and its repeated Q-head columns in `o_proj`; skip when `attn_output_gate=True` because the elementwise sigmoid gate does not commute with $Q_v$.)
   - **Untied residual-stream KLT ($Q_d \in O(d_{\text{model}})$)**: When `tie_embeddings=False` (or `norm_f.weight` is uniform), fold all block `norm.weight` into downstream projections, fold `norm_f.weight` into `lm_head.weight`, and apply $Q_d$ globally (`embedding @ Q_d`, `W_in @ Q_d`, `Q_d^T @ W_out`). When `tie_embeddings=True` with non-uniform `norm_f.weight`, fall back automatically to Quamba2 `d_model` permutation sorting (which commutes with elementwise `norm_f.weight`), preserving exact FP32 invariance!
   - **Mamba-2 intra-head channel sorting** (combined with Smooth-Fused): Because `conv1d` (depthwise) and `SiLU(z)` are elementwise, `in_proj` $\to$ `out_proj` cannot take an arbitrary orthogonal $Q$ without runtime overhead, so `"smooth_klt"` also applies Quamba2 intra-head permutation sorting to align W4 group-64 boundaries along `out_proj` columns!
4. **Quamba2 Channel Sorting + Compute-Invariance Rearrangement (`method="quamba2"`)**:
   - **Mamba-2 intra-head channel sorting**: Within each head $h \in \{0, \dots, H-1\}$, sort the $P = \text{head\_dim}$ channels by calibration activation / weight outlier magnitude (clustering similar magnitudes into the same W4 `group_size=64` quantization group). Apply the identical permutation $P_{\text{inner}}$ to `in_proj.weight` rows `[0:d_inner]` (`x_main`) and `[d_inner:2*d_inner]` (`z`), `conv.weight` axis 0, `conv.bias`, `ssm.x_proj.weight` columns, and `out_proj.weight` columns. Optionally sort heads as a unit by permuting `A_log`, `D`, `dt_proj.weight` axis 0, and `dt_proj.bias` consistently.
   - **MoE intermediate `d_ff` channel sorting**: For each routed and shared expert, sort `d_ff` channels by activation magnitude and permute `gate.weight` rows, `up.weight` rows, and `down.weight` columns identically.
   - **Residual `d_model` channel sorting**: Permute `embedding.weight` columns, all `norm.weight` and `norm_f.weight` vectors, all input projection columns, and all output projection rows identically (invariant even with `tie_embeddings=True`!).

*Alternative considered:* Storing explicit online rotation matrices in the checkpoint and multiplying activations at decode time. Rejected because Issue #462 explicitly requires **zero runtime rotation overhead** and compatibility with the existing Swift/MLX quantized inference engine.

### 2. Explicit Prohibition of Plain Hadamard on Mamba-2

`validate_rotation_method(method: str)` in `src/eval/quant_rotations.py` maintains an explicit `_FORBIDDEN_HADAMARD_ALIASES = frozenset({"hadamard", "plain_hadamard", "quarot", "walsh_hadamard", "wht"})` check that raises `ValueError` referencing MambaQuant (arXiv:2501.13484) and Mamba-2 parallel-scan variance heterogeneity. Only `ALLOWED_ROTATION_METHODS = ("none", "smooth_klt", "quamba2")` are accepted.

### 3. Expert-Balanced Calibration Sampling (`src/eval/quant_rotations.py`)

`expert_balanced_calibration_sample(activations, router_topk_ids, n_experts, *, min_tokens_per_expert, max_tokens_per_expert, seed)`:
- Groups calibration token indices by routed expert ID from `router_topk_ids` `(N_tokens, top_k)`.
- For each expert $e \in \{0, \dots, E-1\}$:
  - If expert $e$ received $0$ tokens, records `coverage[e] = 0` and falls back to uniform/weight-only statistics (never NaN/Inf/zero-scale).
  - If $0 < \text{count}_e < \text{min\_tokens\_per\_expert}$, deterministically upsamples (with replacement, seeded RNG) to `min_tokens_per_expert` so rare experts contribute equal weight to per-channel `absmax` / covariance statistics.
  - If $\text{count}_e > \text{max\_tokens\_per\_expert}$, deterministically subsamples (without replacement) to cap memory/compute.
- Returns per-expert balanced activation arrays (or per-expert channel `absmax` / covariance summaries) and a diagnostic coverage report (`min_count`, `max_count`, `zero_traffic_experts`).

### 4. W4+KV8 Precision Policy & Optional `kv_cache_bits`

- **`src/eval/quantize.py`**:
  - Add `w4_kv8_quant_targets(state_dict, group_size=64)` (and extend `quant_targets` with optional `int8_patterns: Tuple[str, ...] = ()` while keeping existing default behavior 100% backward-compatible for `tests/test_quant_checkpoint.py`!).
  - Under `w4_kv8_quant_targets`:
    - **Excluded (FP16/FP32):** `dt_proj`, `router`, `A_log`, `D`, `conv` / `conv1d`, `norm`, `bias`, and any non-2D tensor or tensor whose last dim is not divisible by `group_size`.
    - **INT8 (`bits=8`):** `embedding` (tied LM head) and `x_proj` (`B`/`C` projections; `dt_proj` stays excluded/FP32).
    - **W4 (`bits=4`):** `in_proj`, `out_proj`, attention `qkv_proj`/`q_proj`/`o_proj`/`g_proj`, MoE `experts.*.gate/up/down`, `shared_experts.*.gate/up/down`, and GDN-2 `qkv_proj`/`out_proj`.
  - Keep `quant_block = {"mode": "affine", "group_size": group_size, "targets": dict(targets)}` unchanged in `quantize_portable_state_dict` so Swift's `QuantSpec` decodes it verbatim without any schema break. (Any optional rotation/KV8 provenance metadata is printed/returned in the Python report or stored outside `quant` only if needed, keeping `QuantSpec` strict-decode safe.)
- **`src/model/blocks.py` + `src/model/mlx_backend.py` + `src/model/cuda_backend.py`**:
  - Add `kv_cache_bits: Optional[int] = None` to `MambaConfig` (validated in `validate()`: must be `None` or `8`; raises `ValueError` otherwise).
  - In `AttentionBlock` (MLX and CUDA): when `self.config.kv_cache_bits == 8`, apply symmetric per-token per-head INT8 fake-quantization (`scale = max(|x|, dim=-1, keepdim=True).clamp(min=1e-7) / 127.0; q = round(x / scale).clamp(-127, 127) * scale`) to `k` and `v` in `forward_seq`, `forward_prefill`, and `step` (and to `c_kv` in MLA paths when `use_mla=True`). When `kv_cache_bits is None` (default), skip completely (byte-identical).
  - Regenerate `swift/engine/Benchmarks/configs/{poc,poc-small}.config.json` via `scripts/export_bench_config.py` so `tests/test_bench_config_export.py` stays green.

### 5. Conformance BPB Gate & Long-Context `code_needle` State-Drift Gate

- **`src/conformance/quant_parity.py`**:
  - Add `DEFAULT_MAX_REL_BPB_DEGRADATION = 0.02` (`2%`).
  - Add `check_bpb_degradation(fp_bpb: float, q_bpb: float, *, max_rel_degradation: float = 0.02) -> dict`:
    - Pure NumPy/stdlib, returns `{"fp_bpb", "q_bpb", "abs_bpb_delta", "rel_bpb_delta", "max_rel_degradation", "ok"}` without raising (matching `check_quant_parity` convention).
    - Rejects non-finite or `<= 0` BPB values with `ok=False` and `"error"`.
- **`src/eval/code_needle.py`**:
  - Add `LONG_CONTEXT_DRIFT_LENS: Tuple[int, ...] = (32768, 65536, 131072)`.
  - Add `evaluate_code_needle_state_drift(fp_model, q_model, instances, *, max_rel_state_drift: float = 0.25, max_ce_delta: Optional[float] = None, pad_id: int = 0, to_numpy=np.asarray, context_lens=LONG_CONTEXT_DRIFT_LENS, depths=DEFAULT_DEPTHS) -> dict`:
    - Uses `fp_model.prefill(toks)` and `q_model.prefill(toks)` (or chunked `step` when needed) to extract recurrent SSM states `S_fp`, `S_q` across every recurrent layer (mirroring `src/conformance/state_norm_audit.py`'s layer-state layout for both sequential and paired blocks, with/without Engram).
    - Computes per-instance, per-layer relative Frobenius state drift `||S_q - S_fp||_F / max(||S_fp||_F, 1e-6)` alongside `fp` vs `q` needle retrieval metrics (`exact_match`, `token_accuracy`, `ce_nats`).
    - Returns `{"fp_summary", "q_summary", "per_instance_drift", "max_rel_state_drift", "per_layer_max_drift", "ok"}` (non-vacuous: `ok=False` if `instances` is empty or any state is non-finite).

## Risks / Trade-offs

- **[Risk] Tied embeddings + `norm_f.weight` breaks global orthogonal KLT invariance** → *Mitigation:* Automatically detect `tie_embeddings=True` with non-uniform `norm_f.weight` and apply exact permutation-equivariant channel sorting on the residual stream while applying orthogonal KLT on `SelectiveSSM` `B`/`C` state space and `AttentionBlock` `V`/`O` heads. Assert FP32 invariance (`rtol=1e-4, atol=1e-4`) in unit tests on both tied and untied dense + MoE models.
- **[Risk] `MambaConfig` field addition breaks `tests/test_bench_config_export.py` or Swift sidecar decoding** → *Mitigation:* Swift's `Config.swift` explicitly ignores unknown optional snake_case fields via `Codable` + `JSONValue` passthrough; we regenerate `swift/engine/Benchmarks/configs/{poc,poc-small}.config.json` via `scripts/export_bench_config.py` and run `tests/test_bench_config_export.py`.
- **[Risk] 32k–128k tests are too slow for CI on CPU/small hosts** → *Mitigation:* `LONG_CONTEXT_DRIFT_LENS = (32768, 65536, 131072)` is the production default constant in `code_needle.py`, while unit/integration tests verify both the 32k–128k instance builder/grid contract and real MLX/CUDA state-drift execution on scaled-down context ladders (e.g. `128–512` tokens) so CI stays fast and deterministic.
- **[Risk] Portable seam violation if `quant_rotations.py` imports `torch` or `mlx`** → *Mitigation:* Pure NumPy + stdlib only; register `src.eval.quant_rotations` in `tests/test_import_guard.py::PORTABLE_MODULES` and run `pytest tests/test_import_guard.py`.
