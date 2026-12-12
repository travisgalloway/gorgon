# Design

## Context

See [proposal.md](proposal.md) for the research motivation (*Muon Meets Mamba*, arXiv:2608.03941; *Moonlight*, arXiv:2502.16982; *MuonClip*, arXiv:2507.20534) and issue `#487` scope.

In Gorgon's current architecture:
- `src/model/blocks.py::is_muon_param(name, ndim)` is the single portable source of truth above the hardware seam that partitions 2D parameters into Muon vs. AdamW. Both `src/model/backend.py` (single-process CUDA) and `scripts/train_dist.py` (FSDP2/EP) import and apply `is_muon_param` directly.
- `src/model/cuda_muon.py::Muon` already implements Moonlight RMS update scaling (`rms_scale=True` → `0.2 * sqrt(max(m, n))`) and decoupled weight decay (`weight_decay`), and `src/model/cuda_train_step.py::_accumulate_and_step` already runs `apply_qk_clip(model, max_logits, float(qk_thresh))` when `config.qk_clip_threshold` is set.
- `src/train/moe_balance.py::moe_routing_metrics(stats)` is the portable metrics aggregator invoked by both `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` on every training step when MoE load counting is active, and `src/train/logging.py::JsonlLogger` echoes selected metric keys to stdout.

```mermaid
flowchart LR
    CFG["Pretraining Configs<br/>code-small-dense / code-small-moe / code-large-a<br/>muon_rms_scale=true, muon_weight_decay=0.1,<br/>qk_clip_threshold=100.0"] --> TAX["src/model/blocks.py<br/>is_muon_param(name, ndim)"]
    TAX -->|"out_proj, attn, MoE experts,<br/>Engram w_k/w_v"| MUON["cuda_muon.Muon<br/>Polar Express + Moonlight RMS + WD"]
    TAX -->|"in_proj, x_proj, dt_proj, router,<br/>embedding, norms, conv, engram_tables"| ADAM["AdamW<br/>(shared base_lr)"]
    MUON --> STEP["cuda_train_step._accumulate_and_step<br/>+ apply_qk_clip(threshold=100.0)"]
    ADAM --> STEP
    STEP --> STATS["pop_moe_routing_stats()"]
    STATS --> METRICS["src/train/moe_balance.py<br/>moe_routing_metrics()<br/>+ MaxVio/MinVio/load_span"]
    METRICS --> LOG["src/train/logging.py<br/>JsonlLogger (JSONL + stdout)"]
```

## Goals / Non-Goals

**Goals:**
- Route Mamba-2 `*.in_proj.weight` and `*.x_proj.weight` to AdamW via `src/model/blocks.py::_MUON_EXCLUDE_SUFFIX` without changing routing for `out_proj`, attention (MHA + MLA), MoE experts (routed + shared), Engram `w_k`/`w_v`, or GDN-2 projections.
- Enable `muon_rms_scale: true`, `muon_weight_decay: 0.1`, and `qk_clip_threshold: 100.0` in `config/code-small-dense.yaml`, `config/code-small-moe.yaml`, and `config/code-large-a.yaml` while preserving `MambaConfig` defaults and all 15 `_MUST_MATCH` upcycle compatibility fields.
- Compute and emit `moe_max_vio`, `moe_first_layer_max_vio`, `moe_first_layer_min_vio`, and `moe_first_layer_load_span` in `src/train/moe_balance.py::moe_routing_metrics()` and surface the first-layer keys in `src/train/logging.py::JsonlLogger`.
- Maintain strict portable-seam compliance (`tests/test_import_guard.py`: zero `torch`/`mlx` imports in `src/model/blocks.py`, `src/train/moe_balance.py`, `src/train/logging.py`).

**Non-Goals:**
- Changing `MambaConfig` dataclass defaults (`muon_rms_scale=False`, `muon_weight_decay=0.0`, `qk_clip_threshold=None`) or `config/toy-muon.yaml` / `config/toy-moe-muon.yaml` (keeps existing smoke/resume/unit baselines intact).
- Switching `config/code-*.yaml` from default `optimizer: adamw` to `optimizer: muon` globally (some local MLX scripts load `code-small-dense.yaml` directly, and MLX raises `NotImplementedError` for `optimizer: muon`; Muon runs select `optimizer: muon` explicitly or via CLI override).
- Modifying `cuda_muon.py` math or adding ID Balancing (`#491`).

## Decisions

### 1. Suffix-based exclusion in `src/model/blocks.py::_MUON_EXCLUDE_SUFFIX`
- **Choice:** Extend `_MUON_EXCLUDE_SUFFIX` from `(".router.weight", ".dt_proj.weight")` to `(".router.weight", ".dt_proj.weight", ".in_proj.weight", ".x_proj.weight")`.
- **Rationale:** Matches both top-level Mamba block names (`layers.<i>.in_proj.weight`, `layers.<i>.x_proj.weight`) and nested SSM/MTP names (`layers.<i>.ssm.x_proj.weight`, `mtp_blocks.<k>.layer.in_proj.weight`) in both CUDA and MLX backends. Does not match `out_proj.weight`, attention `qkv_proj`/`o_proj`/MLA projections, MoE `experts.*`/`shared_experts.*`, Engram `w_k`/`w_v`, or GDN-2 `qkv_proj`/`g_proj`/`alpha_proj`/`out_proj`.
- **Alternative considered:** Allow-listing only specific suffixes for Muon. Rejected because an allow-list would silently drop future 2D hidden projections (e.g., MLA or Gated GQA projections in `#489`) onto AdamW, whereas Gorgon's established contract (`#237`, `#461`, `#464`) uses an explicit exclusion list with exhaustive taxonomy tests.

### 2. Config-level Moonlight & QK-clip defaults in `config/code-*.yaml`
- **Choice:** Add `muon_rms_scale: true`, `muon_weight_decay: 0.1`, and `qk_clip_threshold: 100.0` explicitly to:
  - `config/code-small-dense.yaml`
  - `config/code-small-moe.yaml`
  - `config/code-large-a.yaml`
  while keeping `MambaConfig` dataclass defaults unchanged (`False`, `0.0`, `None`).
- **Rationale:** Preserves backward compatibility with all existing unit tests (`test_cuda_muon.py`, `test_smoke`) and `toy-*.yaml` exact-resume checks, and keeps all 15 `_MUST_MATCH` fields in `src/train/upcycle.py` identical across the three configs.
- **Alternative considered:** Changing `MambaConfig` dataclass defaults directly. Rejected because existing tests (`test_qk_clip_trigger_noop_and_disabled`, `test_effective_lr_is_group_lr_times_lr_scale`) and toy smoke configs assert the off-by-default behavior when those fields are omitted.

### 3. Portable `MaxVio` / `MinVio` / load-span computation in `src/train/moe_balance.py`
- **Choice:** Add a pure-Python static helper `MoEBalancer.load_violations(loads: list) -> tuple[list[float], list[float]]` returning `(max_vios, min_vios)` per layer where for each layer with positive total load $T = \sum_i c_i$ and mean $\bar{c} = T / E$:
  $$\text{MaxVio} = \frac{\max_i c_i - \bar{c}}{\bar{c}} \ge 0, \qquad \text{MinVio} = \frac{\bar{c} - \min_i c_i}{\bar{c}} \ge 0$$
  and in `moe_routing_metrics(stats)` emit:
  - `moe_max_vio`: `max(max_vios)` across observed layers
  - `moe_first_layer_max_vio`: `max_vios[0]` (when `sum(loads[0]) > 0`)
  - `moe_first_layer_min_vio`: `min_vios[0]` (when `sum(loads[0]) > 0`)
  - `moe_first_layer_load_span`: `max_vios[0] + min_vios[0]` (`(max(c) - min(c)) / mean`) (when `sum(loads[0]) > 0`)
  and add `"moe_first_layer_max_vio"`, `"moe_first_layer_min_vio"`, `"moe_first_layer_load_span"` to `JsonlLogger`'s echo keys in `src/train/logging.py`.
- **Rationale:** Zero hardware imports, automatically captured in both CUDA (`cuda_train_step.py`) and MLX (`mlx_train_step.py`) training steps whenever MoE load counting is enabled, and omits keys on zero-load steps (preserving the no-signal contract). Non-negative `MinVio` makes `load_span = MaxVio + MinVio >= 0` unambiguous and 0.0 at perfect balance.
- **Alternative considered:** Gating `MaxVio`/`MinVio` emission strictly on `optimizer == "muon"`. Rejected because emitting from `moe_routing_metrics()` is O(E) pure-Python arithmetic (negligible overhead) and enables direct apples-to-apples comparison between AdamW and Muon runs in `metrics.jsonl`.

### 4. Local small-rung A/B verification
- **Choice:** Run a deterministic small-rung CPU PyTorch A/B experiment (tiny hybrid Mamba-2 + Attention + MoE model, `optimizer: muon`, `muon_rms_scale: true`, `muon_weight_decay: 0.1`, `qk_clip_threshold: 100.0`) comparing `out_proj`-only Muon (`is_muon_param` with `in_proj`/`x_proj` excluded) against the legacy partition (routing `in_proj`/`x_proj` to Muon) on local split shards (`data/split` if available, or deterministic synthetic structured sequences) over a fixed step budget, verifying equal or lower validation BPB (`val_loss / ln(2)`) and finite first-MoE-layer `MaxVio`/`MinVio`/load-span telemetry.

## Risks / Trade-offs

- **Existing taxonomy tests break until updated** → `tests/test_muon_taxonomy.py` currently asserts `in_proj.weight` and `x_proj.weight` are in `MUON_TRUE` and uses `in_proj.weight` in `test_ndim_gate_alone_excludes_non_2d()`. Update `tests/test_muon_taxonomy.py` in the same change to move `in_proj`/`x_proj` to `MUON_FALSE`, switch the ndim gate test to `out_proj.weight`, and update the real-MLX-model exclusion check.
- **Enabling `qk_clip_threshold: 100.0` on `code-small-dense.yaml` / `code-small-moe.yaml` / `code-large-a.yaml`** → Only activates `_record_qk_max` during `.train()` on CUDA attention layers (`cuda_backend.py`); `.eval()` and MLX paths have zero overhead. Existing config tests (`test_dense_poc_run.py`, `test_small_moe_run.py`, `test_large_moe_run.py`, `test_upcycle.py`) remain green because none of the 15 `_MUST_MATCH` upcycle fields change.
- **Small-rung CPU A/B statistical noise** → Keep the A/B seed, model init, and batch stream strictly identical across both arms so the comparison measures only the `in_proj`/`x_proj` optimizer routing delta.
