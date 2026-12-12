# Proposal

## Why

*Muon Meets Mamba* (arXiv:2608.03941) demonstrates that applying Muon gradient orthogonalization to Mamba-2's fused `in_proj` (which concatenates heterogeneous `z, x, B, C, dt` channels) degrades validation loss and token efficiency compared to applying Muon exclusively to `out_proj` while keeping `in_proj` and `x_proj` on AdamW. Currently `src/model/blocks.py::is_muon_param` routes Mamba `in_proj` and `x_proj` to Muon, pretraining configs (`config/code-small-dense.yaml`, `config/code-small-moe.yaml`, `config/code-large-a.yaml`) omit Moonlight RMS scaling / decoupled weight decay / QK-clip defaults, and first-MoE-layer load-violation span (`MaxVio` / `MinVio`) is not yet logged during Muon runs where the earliest MoE layer is hardest to balance.

## What Changes

- **Exclude Mamba `in_proj` and `x_proj` from Muon (`#487`):** Update `src/model/blocks.py::_MUON_EXCLUDE_SUFFIX` and `is_muon_param()` so Mamba `*.in_proj.weight` and `*.x_proj.weight` route to AdamW while `*.out_proj.weight`, sparse attention projections (`qkv_proj`, `o_proj`, MLA projections), MoE routed/shared expert linears (`gate`, `up`, `down`), and Engram `w_k`/`w_v` continue routing to Muon.
- **Enable Moonlight RMS & QK-clip defaults in pretraining configs (`#487`):** Set `muon_rms_scale: true` (`0.2 * sqrt(max(m, n))`), `muon_weight_decay: 0.1`, and `qk_clip_threshold: 100.0` in `config/code-small-dense.yaml`, `config/code-small-moe.yaml`, and `config/code-large-a.yaml` so Muon shares the AdamW learning rate cleanly without changing backward-compatible `MambaConfig` dataclass defaults or toy exact-resume configs.
- **Log first-MoE-layer `MaxVio`/`MinVio` load span (`#487`):** Extend portable `src/train/moe_balance.py::moe_routing_metrics()` and `src/train/logging.py::JsonlLogger` to compute and surface `moe_max_vio`, `moe_first_layer_max_vio`, `moe_first_layer_min_vio`, and `moe_first_layer_load_span` whenever MoE routing stats carry non-zero token counts.
- **Verification & living docs:** Update `tests/test_muon_taxonomy.py`, `tests/test_cuda_muon.py`, `tests/test_moe.py` (or `tests/test_moe_balance.py`), `docs/feature-matrix.md`, and `docs/test-plan.md`, and run a deterministic small-rung CPU A/B check confirming equal or lower validation BPB vs. routing `in_proj` to Muon.

### Explicit Scope & Non-Goals

- **In scope (`#487`):** Muon parameter taxonomy (`is_muon_param`), Moonlight RMS/WD/QK-clip pretraining config defaults, portable first-MoE-layer `MaxVio`/`MinVio`/load-span telemetry, unit/integration tests, and small-rung A/B validation.
- **Non-goals:** Changing `MambaConfig` dataclass defaults (`muon_rms_scale=False`, `muon_weight_decay=0.0`, `qk_clip_threshold=None`) or `config/toy-*.yaml` exact-resume baselines; implementing MLX Muon support; altering GDN-2 `is_muon_param` routing (`qkv_proj`/`g_proj`/`out_proj`); changing MoE load-balancing update algorithms (`#491` ID Balancing); changing backbone dimensions (`#489`).

## Capabilities

### New Capabilities
<!-- None: all changes extend existing training capabilities. -->

### Modified Capabilities
- `training/muon-optimizer`: Exclude Mamba-2 `in_proj` and `x_proj` from Muon parameter routing (keeping `out_proj`, attention, MoE experts, and Engram `w_k`/`w_v` on Muon) and require Moonlight RMS scaling, decoupled weight decay, and QK-clip defaults in pretraining configs.
- `training/moe-load-balancing`: Emit first-MoE-layer `MaxVio`, `MinVio`, and load-span telemetry (`moe_first_layer_max_vio`, `moe_first_layer_min_vio`, `moe_first_layer_load_span`, `moe_max_vio`) from `moe_routing_metrics` and echo them in `JsonlLogger`.

## Impact

- **Portable core (above hardware seam):** `src/model/blocks.py`, `src/train/moe_balance.py`, `src/train/logging.py` (no `torch`/`mlx` imports; guarded by `tests/test_import_guard.py`).
- **Pretraining configs:** `config/code-small-dense.yaml`, `config/code-small-moe.yaml`, `config/code-large-a.yaml` (preserving all 15 `_MUST_MATCH` upcycle compatibility fields).
- **Tests & docs:** `tests/test_muon_taxonomy.py`, `tests/test_cuda_muon.py`, `tests/test_moe_balance.py` / `tests/test_moe.py`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Affected GitHub issue:** `#487` (refs `docs/design/24-architecture-research-review.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md`).
