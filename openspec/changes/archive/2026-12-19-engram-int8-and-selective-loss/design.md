# Design

## Context

See `proposal.md` for motivation and scope (`#549`, `#550`, `docs/design/27-capacity-and-small-model-scaling.md` §2.2, §2.4).

Current codebase state:
- `src/train/loop.py` drives pretraining through `TrainStepFn = (model, micro_batches, lr) -> dict` where `micro_batches` are `(inputs, targets)` 2-tuples. `make_train_step` in `src/model/mlx_train_step.py` and `src/model/cuda_train_step.py` computes unweighted mean CE over all tokens.
- `src/model/engram.py` implements portable SplitMix64 (`0x474F52474F4E5F45`) `uint64` hashing, mirrored in `src/model/mlx_backend.py::EngramBlock` and `src/model/cuda_backend.py::EngramBlock`.
- `src/eval/quantize.py::quant_targets(..., group_size=64)` skips `engram_tables` because `engram_head_dim=32` does not divide `group_size=64`. `src/train/checkpoint.py` persists portable weights as `safetensors` plus a `<path>.config.json` sidecar containing an optional `"quant"` block.
- Hard boundaries: portable modules above `src/model/interface.py` MUST NEVER import `mlx`, `torch`, or `bitsandbytes` (enforced by `tests/test_import_guard.py`); fp32 MLX/CUDA parity tolerance is `rtol=1e-4, atol=1e-5`; `config/code-large-v2.yaml` defaults MUST remain unchanged until Stage 2 empirical gates pass.

## Goals / Non-Goals

**Goals:**
- Provide a portable, config-gated selective token loss hook (`off` | `rho1` | `eslm`) in `src/train/selective_loss.py` + `src/train/loop.py` with zero Mamba-2 token skipping, exact checkpoint resume, and fp32 MLX/CUDA gradient parity.
- Support scaled prime Engram tables (`engram_table_size: 1048573`, `~1.07B` inactive params) with bit-identical SplitMix64 hashing across Python/MLX/CUDA.
- Provide per-row symmetric INT8 Engram table quantization, safetensors export/load, `mmap`-friendly host-RAM row lookup (`1.0 KB/token`), and backend INT8 gather serving in MLX/CUDA.
- Deliver reproducible Stage 2 gate scripts (`scripts/eval_selective_loss_gate.py`, `scripts/eval_engram_scale_ablation.py`) with structured JSON promote/reject verdicts.

**Non-Goals:**
- Changing `config/code-large-v2.yaml` defaults prior to Stage 2 gate sign-off.
- Token early-exit or sequence pruning inside Mamba-2 layers.
- Implementing the Rust `gorgon-serve` runtime (only the Python/safetensors INT8 table format and `mmap` lookup contract are delivered here).

## Architecture & Data Flow

### 1. Selective Token Loss (`#549`)

```mermaid
flowchart LR
    MB["MicroBatchStream<br/>(inputs, targets)"] --> HOOK{"selective_loss_mode<br/>== 'off'?"}
    HOOK -- "yes (default)" --> TS2["train_step(model, [(x, y)], lr)<br/>unweighted fp32 CE (byte-identical)"]
    HOOK -- "no ('rho1' / 'eslm')" --> SCORE["Portable Scoring (src/train/selective_loss.py)<br/>model.eval_token_ce(x, y) -> L_train [B, L]"]
    SCORE --> EXCESS["Excess Loss:<br/>rho1: L_train - L_ref<br/>eslm: L_train - EMA_baseline"]
    EXCESS --> MASK["Per-Token Weights w [B, L]<br/>hard top-k or soft sigmoid + min_weight"]
    MASK --> TS3["train_step(model, [(x, y, w)], lr)<br/>full-seq forward + sum(w * CE) / max(sum(w), eps)"]
    TS3 --> OPT["Grad Accum / Clip / Muon+AdamW / ID Balancer"]
    EXCESS -. "state_dict / load_state_dict" .-> CKPT["CheckpointStore resume_meta.json"]
```

### 2. Scaled Engram & INT8 Table Export / Host-RAM Lookup (`#550`)

```mermaid
flowchart TD
    FP["FP32/BF16 Engram Checkpoint<br/>engram_tables.{t}.weight [P, D]"] --> Q["scripts/quantize_checkpoint.py --engram-int8<br/>src/eval/quantize.py::quantize_engram_int8_state_dict"]
    Q --> DISK["weights.q*.safetensors<br/>engram_tables.{t}.weight (int8 [P, D])<br/>engram_tables.{t}.scales (float16 [P])<br/>+ .config.json {quant: {engram_int8: ...}}"]
    DISK --> LOAD_FP["Training / Parity Path<br/>checkpoint.py::load_weights -> dequantize to fp32"]
    DISK --> LOAD_I8["INT8 Serving Path (MLX/CUDA)<br/>EngramBlock.load_int8_tables -> gather int8[idx] * scale[idx]"]
    DISK --> MMAP["Portable mmap Lookup (src/model/engram.py)<br/>MmapEngramTableStore (safetensors safe_open slice)<br/>1.0 KB/tok INT8 contract for gorgon-serve"]
```

## Decisions

### D1. Portable Selective Token Loss Interface (`src/train/selective_loss.py`, `src/train/loop.py`)
- **Decision:** Create `src/train/selective_loss.py` (pure NumPy + stdlib, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining:
  - `SelectiveLossConfig`:
    - `mode: str = "off"` (`"off" | "rho1" | "eslm"`)
    - `keep_ratio: float = 0.6` (fraction in `(0.0, 1.0]` of tokens kept in hard top-k mode)
    - `min_weight: float = 0.0` (floor weight `>= 0.0` for low-excess-loss tokens)
    - `weighting: str = "hard"` (`"hard" | "soft"`)
    - `temperature: float = 1.0` (sigmoid temperature `> 0.0` for `weighting="soft"`)
    - `ema_decay: float = 0.99` (in `[0.0, 1.0)` for `mode="eslm"` running baseline)
    - `warmup_steps: int = 0` (steps `>= 0` during which all tokens receive weight `1.0`)
  - `SelectiveLossController(config)`:
    - `compute_weights(train_ce: np.ndarray, *, ref_ce: Optional[np.ndarray] = None, step: int = 0) -> Tuple[np.ndarray, dict]`
    - For `rho1`: requires `ref_ce` of matching shape `(B, L)`, computes `excess = train_ce - ref_ce`.
    - For `eslm`: maintains scalar running EMA mean `ema_loss` and variance/scale (initialized deterministically on first batch), computes `excess = train_ce - ema_loss`, and updates `ema_loss` after scoring.
    - Hard mode selects the top `max(1, ceil(keep_ratio * N))` tokens per micro-batch (using deterministic tie-breaking by index via `argsort(..., kind="stable")`) assigning `1.0` to kept tokens and `min_weight` to others. Soft mode maps `min_weight + (1.0 - min_weight) * sigmoid(excess / temperature)`.
    - `state_dict() -> dict` and `load_state_dict(state: dict) -> None` for JSON-serializable exact checkpoint resume.
  - Extend `TrainConfig` in `src/train/loop.py` with matching `selective_loss_*` fields (all defaulting to `selective_loss_mode: str = "off"`). Accept optional `ref_scorer: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None` and `start_selective_loss_state: Optional[dict] = None` in `train(...)`.
  - Persist `selective_loss_state` inside `data_state` returned to `on_checkpoint(step, data_state)` ONLY when `selective_loss_mode != "off"`, leaving `mode="off"` `resume_meta.json` and `scripts/smoke_test.py` byte-identical.
- **Rationale:** Keeps all policy logic above the hardware seam, makes unit testing backend-free, and guarantees identical masks across MLX and CUDA.
- **Alternatives considered:** Computing ESLM inside each backend's `loss_fn` would duplicate state/math across MLX and CUDA and complicate exact checkpoint resume.

### D2. Per-Token CE Helper & Weighted Loss Pass-Through (`src/model/interface.py`, `mlx_train_step.py`, `cuda_train_step.py`)
- **Decision:**
  - Add an optional method `eval_token_ce(self, token_batch: Array, targets: Array, seg_ids: Array = None) -> np.ndarray` on `ModelInterface` (default raises `NotImplementedError`; implemented on `MLXMambaModel` and `CUDAMambaModel` under no-grad in fp32, returning `(B, L)` `float32` NumPy per-token CE).
  - Extend `make_train_step` in both `src/model/mlx_train_step.py` and `src/model/cuda_train_step.py` to accept micro-batches as either `(inputs, targets)` (2-tuple, unchanged fast path) or `(inputs, targets, loss_weights)` (3-tuple).
  - Weighted CE in fp32:
    ```
    w = loss_weights.reshape(-1).astype(float32)
    denom = max(w.sum(), 1e-8)
    ce_next = (ce * w).sum() / denom  # if w.sum() == 0 -> 0.0 * ce.sum() (finite zero grads)
    ```
    For MTP (`mtp_depth > 0`), depth `k` uses `loss_weights[:, k:]` with the same safe zero-weight guard.
- **Rationale:** Reuses the exact pattern proven in `make_sft_train_step`, preserves 2-tuple backward compatibility, and guarantees zero-weight batches never emit NaN.

### D3. Per-Row Symmetric INT8 Engram Quantization & `mmap` Host-RAM Contract (`src/model/engram.py`, `src/eval/quantize.py`, `src/train/checkpoint.py`, `scripts/quantize_checkpoint.py`, `mlx_backend.py`, `cuda_backend.py`)
- **Decision:**
  - Use **per-row symmetric INT8** quantization for `engram_tables.*.weight` (`shape=(P, head_dim)`):
    - `absmax = max(|row|, axis=-1)`
    - `scale = where(absmax == 0, 1.0, absmax / 127.0)` stored as `float16` (or `float32` if requested) of shape `(P,)`
    - `q = clip(round(row / scale[:, None]), -127, 127).astype(int8)` of shape `(P, head_dim)`
    - Dequantization: `q.astype(float32) * scale.astype(float32)[:, None]`
  - **Why per-row symmetric INT8 instead of `mlx_affine_quantize` (`group_size=64`)?**
    - `engram_head_dim` is `32` (`< 64`), so `group_size=64` cannot tile rows without breaking row independence.
    - Per-row INT8 yields contiguous `head_dim`-byte rows (`32 B/row` × `16 rows/layer` × `2 layers` = `1.0 KB/token` vs `2.0 KB/token` BF16), directly matching `gorgon-serve`'s deterministic host-RAM/`mmap` row-prefetch layout (`docs/design/26-local-candle-serving-harness.md` §5, `docs/design/27-capacity-and-small-model-scaling.md` §2.2).
    - At `table_size=1,048,573`, `2 × 16 × 1,048,573 × 32 B = 1.074 GB` for `int8` weights plus `2 × 16 × 1,048,573 × 2 B = 67.1 MB` for `float16` scales (`~1.14 GB` total vs `~2.15 GB` BF16 / `~4.29 GB` FP32).
  - **Sidecar contract (`<weights>.config.json`):**
    ```json
    {
      "quant": {
        "mode": "affine",
        "group_size": 64,
        "targets": { "...": 4 },
        "engram_int8": {
          "mode": "symmetric_row_int8",
          "scale_dtype": "float16",
          "targets": ["engram_blocks.0.engram_tables.0", "..."]
        }
      }
    }
    ```
    When only Engram tables are quantized (`scripts/quantize_checkpoint.py --engram-int8-only`), `"targets"` is `{}` and `"engram_int8"` carries the Engram table list. When `--engram-int8` is combined with `--w4-kv8-policy` or `--bits 4|8`, both `"targets"` and `"engram_int8"` coexist in `"quant"` cleanly.
  - **Portable `mmap` host-RAM lookup (`src/model/engram.py::MmapEngramTableStore`):**
    - Opens a `.safetensors` file via `safetensors.safe_open(path, framework="numpy")` (which uses OS `mmap` under the hood) and uses `f.get_slice(key)[row_indices]` to read only the requested `len(orders) * n_heads` rows per token, dequantizing on the fly without loading full tables into RAM.
  - **Backend INT8 serving (`mlx_backend.py`, `cuda_backend.py`):**
    - Standard `load_weights(model, path)` continues to dequantize `engram_int8` tables to float32 via `dequantize_portable_state_dict` so training/parity/eval work transparently with zero model-API breakage.
    - Add `load_weights(model, path, *, keep_engram_int8: bool = False)` and `EngramBlock.load_int8_tables(int8_weights, scales)` on both MLX and CUDA backends so inference/benchmarking can retain `int8` tables + `float16` scales in memory and dequantize only gathered rows during `_gather()`.

### D4. Stage 2 Small-Rung Gate Scripts & Configs
- **`scripts/eval_selective_loss_gate.py` (`#549`):**
  - Runs matched-budget small-rung paired MoE training (`off` vs `eslm` vs `rho1` with a frozen small-rung reference model) with ID Balancing (`moe_balance_mode="id"`) and Muon (when CUDA is active; AdamW on MLX with explicit backend note).
  - Reports held-out validation BPB, max grad norm, finite-loss status, effective kept-token fraction, and promote/reject verdict.
- **`scripts/eval_engram_scale_ablation.py` (`#550`):**
  - Pairs small-rung configs `config/ablation-v2-engram-6pct.yaml` and `config/ablation-v2-engram-20pct.yaml` (matching the `6%` vs `~20%` sparse-parameter ratio on a laptop-runnable scale, plus optional `--scale-check` for `1,048,573` parameter-breakdown and hash-parity verification).
  - Compares `6%` vs `~20%` Engram sparse share on held-out code BPB, `src/eval/code_recall.py`, INT8 vs FP32 table BPB delta (`<= 0.02` relative gate), and local batch-1 decode latency overhead (`< 3.0%` gate), emitting a JSON promote/reject verdict.

## Risks / Trade-offs

- **[Risk] Extra forward pass cost in `eslm` / `rho1` when scoring via `eval_token_ce`** → Mitigation: `eval_token_ce` runs under no-grad (no activation retention or backward) and is config-gated (`selective_loss_mode="off"` by default); Stage 2 gate measures step wall-clock overhead alongside BPB gains before any Stage 3 adoption.
- **[Risk] `eslm` EMA cold-start instability on step 0** → Mitigation: Support `selective_loss_warmup_steps` (default `0`, recommended `5–20` in Stage 2 gate) and initialize EMA baseline from the first batch's finite mean CE so step-0 excess losses are centered around `0.0`.
- **[Risk] All-zero weight mask causing NaN gradients in fp16/fp32** → Mitigation: Both `SelectiveLossController` (`keep_ratio > 0` guarantees `>= 1` kept token) and backend `make_train_step` (explicit zero-sum guard returning `0.0 * ce.sum()`) prevent division by zero.
- **[Risk] `engram_table_size: 1048573` OOM in CI tests** → Mitigation: Test SplitMix64 `uint64` hash parity and `parameter_breakdown()` at the exact `1,048,573` prime without allocating 1B-param tensors in CI; test full forward/step/INT8-export/mmap/MLX-vs-CUDA parity at compact prime table sizes (`101` / `1031`).
- **[Risk] Portable CI job (`portable (pytest, no backend)`) failing on backend-dependent tests** → Mitigation: Guard every MLX/torch test with `@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), ...)` or `requires_both_backends` so pure-NumPy tests run on the no-backend job while backend tests skip cleanly.

## Migration Plan

1. Land all changes config-gated (`selective_loss_mode="off"`, `config/code-large-v2.yaml` unchanged at `engram_table_size: 262139`).
2. Run Stage 2 gate scripts (`eval_selective_loss_gate.py`, `eval_engram_scale_ablation.py`) and record empirical results in `docs/design/19-engram-conditional-memory.md`, `docs/design/27-capacity-and-small-model-scaling.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
3. Rollback is trivial: default configs remain untouched; disabling flags restores byte-identical baseline behavior.
