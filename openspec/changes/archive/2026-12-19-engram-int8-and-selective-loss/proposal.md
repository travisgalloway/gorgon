# Proposal

## Why

Gorgon v2's `~1.14B` active / `~5.11B` total backbone is preparing for its 50B–70B token Stage 3 cloud pretraining run (`docs/design/27-capacity-and-small-model-scaling.md`). Two remaining Tier-1 Stage 2 ablation gates must be implemented and empirically validated before freezing `config/code-large-v2.yaml`:
1. **Selective token loss weighting (`#549`):** Masking or down-weighting pretraining cross-entropy loss on low-excess-loss boilerplate/mastered tokens (`Rho-1` reference-scored and online reference-free `ESLM`) concentrates the fixed 50B–70B token budget on high-signal code and reasoning tokens without skipping Mamba-2 forward recurrence.
2. **Scaled Engram sparse share & INT8 table serving (`#550`):** Scaling `engram_table_size` from `262,139` (`6.0%` of sparse budget, `268.4M` params) toward `1,048,573` (`~20%`, `~1.07B` inactive params) recovers DeepSeek's optimal U-shaped sparsity allocation while INT8 table quantization (`~1.07 GB` total, constant `1.0 KB/token` INT8 read) preserves local host-RAM/`mmap` serving in `gorgon-serve` at `< 2–3%` decode latency overhead.

## What Changes

### Scope (Issues `#549`, `#550`)
- **Portable selective token loss hook (`#549`):**
  - Add a new portable module `src/train/selective_loss.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining `SelectiveLossConfig` (disabled by default: `mode="off"`), reference-scored excess loss (`mode="rho1"`), and online reference-free excess-loss scoring (`mode="eslm"` using an EMA baseline / per-position excess-loss threshold or soft weighting), plus serializable state (`state_dict()` / `load_state_dict()`) for exact checkpoint resume.
  - Extend `TrainConfig` and `train()` in `src/train/loop.py` with an optional `selective_loss` hook/config that annotates pretraining micro-batches with per-token loss weights while keeping forward routing, Mamba-2 SSM state evolution, and Engram/attention recurrence untouched.
  - Extend `src/model/interface.py` (optional per-token CE helper / contract documentation), `src/model/mlx_train_step.py`, and `src/model/cuda_train_step.py` so `make_train_step` accepts optional per-token loss weights `(inputs, targets, loss_weights)` alongside the default 2-tuple `(inputs, targets)` (keeping the disabled default byte-identical and passing `scripts/smoke_test.py` exact resume), with fp32 MLX/CUDA gradient parity and weighted-loss normalization across gradient accumulation.
  - Add a Stage 2 small-rung stability gate script (`scripts/eval_selective_loss_gate.py`) validating `off` vs `eslm` vs `rho1` stability alongside Muon + ID Balancing on held-out code validation BPB.
- **Scaled Engram sparse share (`6% -> ~20%`) & INT8 quantized table serving (`#550`):**
  - Verify and harden `src/model/engram.py`, `src/model/blocks.py`, `src/model/mlx_backend.py`, and `src/model/cuda_backend.py` for scaled prime table sizes (`engram_table_size: 1048573`, `~1.07B` params across `engram_layers: [2, 14]`) with preserved SplitMix64 (`0x474F52474F4E5F45`) `uint64` hashing parity across Python/MLX/CUDA and accurate `parameter_breakdown()` / `sizing.py` accounting.
  - Implement portable per-row symmetric INT8 Engram table quantization, export, `mmap`-friendly host-RAM loading, and dequantized/INT8 row lookup (`~1.07 GB` total footprint at `1,048,573`, constant `16` rows/layer = `1,024` elements = `1.0 KB/token` INT8 read vs `2.0 KB/token` BF16) across `src/model/engram.py`, `src/eval/quantize.py`, `src/train/checkpoint.py`, `scripts/quantize_checkpoint.py`, `src/model/mlx_backend.py`, and `src/model/cuda_backend.py`.
  - Add a Stage 2 small-rung A/B gate script (`scripts/eval_engram_scale_ablation.py`) and ablation configs comparing `6%` vs `~20%` Engram sparse share on held-out code BPB, `src/eval/code_recall.py`, INT8 vs FP32/BF16 table quality, and local decode latency overhead (`< 2–3%`), emitting an explicit promote/reject decision.

### Explicit Non-Goals
- Do **not** flip `config/code-large-v2.yaml` defaults (`engram_table_size` stays `262139`; selective token loss remains disabled by default) until Stage 2 empirical gates pass and are reviewed.
- Do **not** implement token early-exit or sequence-skipping on Mamba-2 (explicitly rejected in `docs/design/27-capacity-and-small-model-scaling.md` §5 due to SSM recurrent-state cache holes).
- Do **not** implement Rust `gorgon-serve` runtime code in this change; this change defines and verifies the Python/safetensors INT8 Engram table export and `mmap` host-RAM lookup contract that `gorgon-serve` will consume in Stage 6.
- Do **not** modify `src/lsp/` or introduce any hardware backend imports (`mlx`, `torch`, `bitsandbytes`) above `src/model/interface.py`.

## Capabilities

### New Capabilities
- `training/selective-token-loss`: Config-gated portable selective token loss weighting (`Rho-1` reference-scored and online `ESLM` reference-free excess-loss masking/weighting) in `src/train/loop.py` with per-token weight pass-through in MLX/CUDA train steps, exact checkpoint resume, fp32 MLX/CUDA parity, and Stage 2 Muon + ID Balancing stability gating (`#549`).

### Modified Capabilities
- `architecture/engram-conditional-memory`: Add scaled prime table sizing (`1048573`, `~20%` sparse share), INT8 quantized Engram table export/loading with host-RAM/`mmap`-friendly row lookup contract (`1.0 KB/token`), and Stage 2 `6% -> ~20%` sparse-share A/B gating (`#550`).

## Impact

- **Affected GitHub issues:** `#549`, `#550` (Phase 2 of `docs/design/27-capacity-and-small-model-scaling.md` §2.2, §2.4).
- **Portable modules (above seam):** `src/train/selective_loss.py` (new, registered in `tests/test_import_guard.py::PORTABLE_MODULES`), `src/train/loop.py`, `src/train/checkpoint.py`, `src/model/interface.py`, `src/model/engram.py`, `src/model/blocks.py`, `src/eval/quantize.py`.
- **Backend modules (below seam):** `src/model/mlx_train_step.py`, `src/model/cuda_train_step.py`, `src/model/mlx_backend.py`, `src/model/cuda_backend.py`.
- **Scripts & configs:** `scripts/quantize_checkpoint.py`, `scripts/eval_selective_loss_gate.py` (new), `scripts/eval_engram_scale_ablation.py` (new), small-rung ablation YAMLs under `config/`.
- **Tests & docs:** `tests/test_selective_loss.py` (new), `tests/test_engram.py`, `tests/test_backend_parity.py`, `tests/test_import_guard.py`, `tests/test_quantize_mlx_format.py`, `docs/design/19-engram-conditional-memory.md`, `docs/design/27-capacity-and-small-model-scaling.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
