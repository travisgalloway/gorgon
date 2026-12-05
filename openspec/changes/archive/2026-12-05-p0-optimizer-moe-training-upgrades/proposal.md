# Proposal

## Why

Before launching Gorgon's 50B–70B token MVP pretraining run on cloud GPUs, three P0 training stability and convergence bottlenecks identified in `docs/design/21-p0-p1-training-and-quantization-upgrades.md` must be resolved:
1. **Optimizer stability & convergence (`#457`):** Fixed 5-step Newton-Schulz coefficients in `src/model/cuda_muon.py` converge more slowly and accumulate larger BF16 orthogonalization error than minimax-optimal Polar Express polynomials, and Muon currently lacks decoupled weight decay + RMS update-norm scaling verification and `QK-clip` protection against attention logit explosions on hybrid attention layers.
2. **MoE domain specialization & 64-expert balance (`#458`):** Micro-batch-only sign-step bias updates suppress domain specialization across documents and oscillate at larger expert counts; global-batch count accumulation with exact quantile and PID load-balancing modes is needed while keeping the default `"sign"` mode byte-identical.
3. **Step-0 MoE expert symmetry (`#459`):** Pure dense-to-MoE replication in `src/train/upcycle.py` leaves all routed experts identical at step 0, delaying specialization; Drop-Upcycling partial per-expert FFN re-initialization breaks symmetry deterministically while preserving dense knowledge and keeping shared experts intact.

## What Changes

- **Polar Express + MuonClip `QK-clip` (`#457`):**
  - Replace the fixed 5-step Newton-Schulz coefficients in `src/model/cuda_muon.py` with Polar Express minimax-optimal per-iteration polynomial coefficients (`arXiv:2505.16932`) that maintain tighter orthogonality in BF16/FP32.
  - Add decoupled weight decay (`muon_weight_decay`) and RMS update-norm scaling (`0.2 * sqrt(max(m, n))` / aspect-ratio-safe Moonlight scaling, `arXiv:2502.16982`) across heterogeneous 2D weight shapes while keeping `is_muon_param` strictly on 2D hidden projections.
  - Add optional `qk_clip_threshold: Optional[float] = None` (MuonClip, `arXiv:2507.20534`) to `MambaConfig`, `AttentionBlock`, `Muon`/`HybridOptimizer`, and `cuda_train_step.py` to track max pre-softmax attention logits per head on hybrid attention layers (both standard MHA `qkv_proj` and MLA `q_proj`/`w_uk`/`q_rope_proj`/`w_kr`) and adaptively rescale `W_Q` and `W_K` projections after `optimizer.step()` whenever a head exceeds `qk_clip_threshold`.
- **Global-batch count sync + Quantile / PID MoE load balancing (`#458`):**
  - Add `moe_balance_mode: str = "sign"` (`"sign" | "quantile" | "pid"`) and optional PID gains (`moe_balance_ki`, `moe_balance_kd`) to `MambaConfig` and `src/train/moe_balance.py`.
  - Guarantee global-batch expert load accumulation across all micro-batches in a step (and across ranks via the `load_reduce` `all_reduce` hook under FSDP2/EP) before invoking `MoEBalancer.update()`, with explicit `accumulate()` / `step()` support on `MoEBalancer` for callers that accumulate micro-batch counts above the seam.
  - Implement exact global-batch quantile margin updates (`"quantile"`) and integral/derivative-damped updates (`"pid"`) while keeping `"sign"` byte-identical to existing behavior.
- **Drop-Upcycling partial FFN re-initialization (`#459`):**
  - Add `drop_reinit_frac: float = 0.0` to `upcycle_dense_to_moe()` and `upcycle_manifest()` in `src/train/upcycle.py`, and `--drop-reinit-frac` (default `0.0`) to `scripts/upcycle.py`.
  - Deterministically re-initialize a per-expert seeded fraction of routed FFN (`gate`, `up`, `down`) neurons/rows for each routed expert `e in 0..E-1` while leaving shared experts (`shared_experts.*`) untouched and preserving byte-identical behavior when `drop_reinit_frac == 0.0`.

### Explicit Scope & Non-Goals

- **In scope:** GitHub issues `#457`, `#458`, and `#459` (P0.4, P0.3, and P0.2 from `docs/design/21-p0-p1-training-and-quantization-upgrades.md`), including portable config validation, backend wiring, deterministic unit tests on CPU torch / portable Python, and documentation/manifest updates.
- **Non-goals:**
  - P0.1 GSPO + DAPO dynamic sampling in `src/train/grpo.py` (separate issue/change).
  - P1 architecture or quantization upgrades (Engram `#19`, Quamba2/MambaQuant W4+KV8, Soft-MTP).
  - MLX implementation of Muon/MuonClip (Muon remains CUDA/PyTorch-only; MLX continues to raise `NotImplementedError`).
  - Changing `is_muon_param` taxonomy or widening dense checkpoints (`d_model` expansion).
  - Multi-node cloud pretraining execution (`#430`) or live GPU benchmark runs.

## Capabilities

### New Capabilities
- `training/muon-optimizer`: Polar Express minimax-optimal orthogonalization, decoupled weight decay with RMS update-norm scaling, and optional MuonClip `QK-clip` adaptive attention projection rescaling for hybrid attention layers.
- `training/moe-load-balancing`: Global-batch MoE expert load accumulation with distributed reduction hook and configurable `sign`, `quantile`, and `pid` Loss-Free-Balancing policies.
- `training/moe-drop-upcycling`: Deterministic per-expert partial FFN weight re-initialization during dense-to-MoE sparse upcycling with intact shared experts and byte-identical `0.0` default.

### Modified Capabilities
<!-- None — no existing specs under openspec/specs/ are modified. -->

## Impact

- **Portable config & training modules (must remain free of `torch`/`mlx` imports):**
  - `src/model/blocks.py` (`MambaConfig` fields & `validate()`)
  - `src/train/moe_balance.py` (`MoEBalancer`, `balancer_for_config`)
  - `src/train/upcycle.py` (`upcycle_dense_to_moe`, `upcycle_manifest`)
  - `scripts/upcycle.py` (`--drop-reinit-frac` CLI flag)
- **CUDA/PyTorch backend modules (below the hardware seam):**
  - `src/model/cuda_muon.py` (`_polar_express`, `Muon`, `apply_qk_clip`, `HybridOptimizer`)
  - `src/model/cuda_backend.py` (`AttentionBlock` optional max-logit tracking for `QK-clip`, `CUDAMambaModel` helper to pop max attention logits / collect attention blocks)
  - `src/model/cuda_train_step.py` (invoke `QK-clip` post-step when enabled; ensure global-batch MoE load sync)
  - `src/model/backend.py` and `scripts/train_dist.py` (forward new Muon config fields to `Muon`)
- **Tests:**
  - `tests/test_cuda_muon.py` (Polar Express BF16 orthogonality vs NS-5, decoupled weight decay & RMS scaling, `QK-clip` trigger/no-op on CPU torch)
  - `tests/test_moe_balance.py` and `tests/test_cuda_moe_balance.py` (global-batch accumulation, `sign` byte-identity, `quantile` & `pid` skewed-domain specialization + load balance)
  - `tests/test_upcycle.py` (`--drop-reinit-frac 0.0` byte-identity, determinism, symmetry-breaking divergence, shared expert preservation)
  - `tests/test_import_guard.py` (verify zero backend imports leaked into portable modules)
