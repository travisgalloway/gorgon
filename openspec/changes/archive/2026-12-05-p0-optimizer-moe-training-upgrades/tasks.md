# Tasks

## 1. Polar Express & MuonClip QK-clip (`#457`)

- [x] 1.1 Add `muon_weight_decay: float = 0.0`, `muon_rms_scale: bool = False`, and `qk_clip_threshold: Optional[float] = None` with validation to `MambaConfig` in `src/model/blocks.py` and forward them in `src/model/backend.py` and `scripts/train_dist.py`. Verify config validation and portable import seam with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_muon_taxonomy.py -q`.
- [x] 1.2 Upgrade `src/model/cuda_muon.py` to Polar Express minimax-optimal BF16-safe polynomial coefficients (`_polar_express`, delegating `_newton_schulz5` to it and keeping `_newton_schulz5_fixed` for comparison), add decoupled weight decay and optional Moonlight RMS update-norm scaling (`0.2 * sqrt(max(m, n))`) to `Muon.step()`, and extend `tests/test_cuda_muon.py` to assert BF16 orthogonality improvement over fixed NS-5, decoupled weight decay behavior, RMS update-norm consistency across 2D shapes, and existing `test_cuda_muon.py` compatibility. Verify with `.venv/bin/python -m pytest tests/test_cuda_muon.py -q`.
- [x] 1.3 Add opt-in per-head max pre-softmax attention logit tracking (`set_qk_clip_tracking`, `pop_attention_max_logits`) to `AttentionBlock` and `CUDAMambaModel` in `src/model/cuda_backend.py`, implement `apply_qk_clip()` (supporting both standard MHA `qkv_proj` and MLA projections) in `src/model/cuda_muon.py`, wire post-step `QK-clip` invocation (with distributed max reduction when initialized) into `src/model/cuda_train_step.py`, and add CPU-torch unit tests in `tests/test_cuda_muon.py` covering trigger, no-op, and disabled (`None`) paths. Verify with `.venv/bin/python -m pytest tests/test_cuda_muon.py -q`.

## 2. Global-Batch Count Sync & Quantile/PID MoE Load Balancing (`#458`)

- [x] 2.1 Add `moe_balance_mode: str = "sign"`, `moe_balance_ki: float = 0.1`, and `moe_balance_kd: float = 0.05` with validation (`"sign" | "quantile" | "pid"`) to `MambaConfig` in `src/model/blocks.py`, and wire them through `balancer_for_config()` in `src/train/moe_balance.py`. Verify with `.venv/bin/python -m pytest tests/test_moe_balance.py tests/test_import_guard.py -q`.
- [x] 2.2 Implement global-batch accumulation (`accumulate()` / `flush_and_update(load_reduce=None)`), `"quantile"` mode, and `"pid"` mode (with anti-windup integral clamping and backward-compatible `state_dict()` / `load_state_dict()`) in `src/train/moe_balance.py`, keeping default `"sign"` mode byte-identical. Verify portable tests in `tests/test_moe_balance.py` covering global-batch accumulation, `load_reduce` hook, `"sign"` byte-identity, and skewed-domain specialization + load balance under `"quantile"` and `"pid"` with `.venv/bin/python -m pytest tests/test_moe_balance.py -q`.
- [x] 2.3 Verify end-to-end CUDA training step integration for global-batch accumulation and `"quantile"` / `"pid"` modes in `tests/test_cuda_moe_balance.py` (including multi-micro-batch steps and `load_reduce` hook). Verify with `.venv/bin/python -m pytest tests/test_cuda_moe_balance.py -q`.

## 3. Drop-Upcycling Partial FFN Re-Initialization (`#459`)

- [x] 3.1 Add `drop_reinit_frac: float = 0.0` (validated in `[0.0, 1.0]`) to `upcycle_dense_to_moe()` and `upcycle_manifest()` in `src/train/upcycle.py`, using isolated per-`(seed, layer, expert)` RNG streams to re-initialize routed `gate`/`up`/`down` neuron slices while leaving `shared_experts.*` intact and keeping `drop_reinit_frac == 0.0` byte-identical. Add `--drop-reinit-frac` to `scripts/upcycle.py` with pre-IO validation and dry-run reporting. Verify with `.venv/bin/python -m pytest tests/test_upcycle.py -q`.
- [x] 3.2 Extend `tests/test_upcycle.py` with tests asserting `--drop-reinit-frac 0.0` byte-identity, same-seed determinism across repeated runs, routed-expert symmetry-breaking divergence when `drop_reinit_frac > 0.0`, shared-expert preservation, and validation failure on out-of-range fractions. Verify with `.venv/bin/python -m pytest tests/test_upcycle.py tests/test_import_guard.py -q`.

## 4. Full Integration & Seam Verification

- [x] 4.1 Update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect shipped status for `#457`, `#458`, and `#459`, and run the portable import guard and full test suite to verify zero regressions. Verify with `.venv/bin/python -m pytest tests/test_import_guard.py -q && .venv/bin/python -m pytest -q -rs`.
