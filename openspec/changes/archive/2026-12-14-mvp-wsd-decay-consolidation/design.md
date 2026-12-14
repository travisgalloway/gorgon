# Design: MVP Pretraining WSD Decay Completion and Weight Consolidation (#432)

## Architecture Overview

All new orchestration, completion verification, and portable/Swift-contract conformance logic lives strictly **above the single hardware seam** (`src/model/interface.py`) inside existing portable modules (`src/train/mvp_pretrain.py` and `src/train/consolidate.py`), with zero top-level `torch`, `mlx`, or `bitsandbytes` imports. Runtime backend smoke loading continues to resolve `cuda` (PyTorch) and `mlx` lazily via `src/model/backend.py::get_backend`.

```mermaid
flowchart TD
    A["Stable-Phase Checkpoint<br/>(CheckpointStore / R2 URI)"] --> B["scripts/mvp_pretrain.py decay-plan<br/>build_decay_torchrun_command()"]
    B --> C["torchrun scripts/train_dist.py<br/>--lr-schedule wsd --decay-frac 0.2<br/>--decay-shape cosine --freeze-router-bias-at-decay"]
    C --> D["Final CheckpointStore + dcp_meta.json<br/>+ metrics.jsonl"]
    D --> E["scripts/mvp_pretrain.py verify-completion<br/>evaluate_completion_file()"]
    E -->|50B-70B tokens + WSD cosine decay<br/>+ target val_ppl / val_bpb| F["scripts/consolidate_checkpoint.py<br/>consolidate_checkpoint()"]
    F --> G["1. verify_portable_conformance()<br/>dtypes, conv1d layout, tie_embeddings,<br/>moe_route_bias, param count, sidecar"]
    G --> H["2. verify_swift_mlx_contract()<br/>Config.swift + Checkpoint.swift invariants<br/>(+ optional live swift_verify_cmd)"]
    H --> I["3. verify_backend_load()<br/>PyTorch CUDA/CPU + Python MLX<br/>strict key check + finite forward"]
    I --> J["Canonical Output Dir<br/>weights.safetensors<br/>weights.safetensors.config.json<br/>consolidation_manifest.json"]
    J --> K["Optional R2 Publish (upload_dir)<br/>payloads first, manifest last<br/>s3://gorgon-training/baselines/mvp/"]
```

## Component Design

### 1. WSD 20% Cosine Decay Orchestration & Completion Gate (`src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`)

- **Decay-phase command builders** (`src/train/mvp_pretrain.py`):
  - `validate_decay_plan(validated: ValidatedPlan) -> None`: enforces `plan.lr_schedule == "wsd"`, `plan.decay_shape == "cosine"`, `0.0 < plan.decay_frac <= 0.5` (default `0.2`), and `plan.freeze_router_bias_at_decay is True` (unless explicitly overridden for testing).
  - `build_decay_torchrun_command(validated: ValidatedPlan, *, resume_dir: str | None = None, init_weights: str | None = None) -> list[str]`: calls `validate_decay_plan`, builds the base `torchrun` command from `build_torchrun_command`, and appends `--resume <resume_dir>` (or `--init <init_weights>` when branching from a portable stable checkpoint without DCP state). Rejects specifying both `resume_dir` and `init_weights`.
  - `build_consolidate_command(validated: ValidatedPlan, *, baseline_out: str, publish_uri: str | None = None, verify_backends: str = "auto", require_completion: bool = True, max_val_perplexity: float | None = None, max_val_bpb: float | None = None) -> list[str]`: emits the paired `python scripts/consolidate_checkpoint.py` invocation wired to `<out_dir>/resume`, `<out_dir>/metrics.jsonl`, `--require-completion`, and optional `--publish-uri`.
- **Completion verification** (`src/train/mvp_pretrain.py`):
  - `CompletionThresholds` (frozen dataclass):
    - `min_tokens: int = MIN_MVP_TOKENS` (`50_000_000_000`)
    - `max_tokens: Optional[int] = MAX_MVP_TOKENS` (`70_000_000_000`, optional upper sanity bound; `None` disables upper cap)
    - `expected_total_steps: Optional[int] = None`
    - `decay_frac: float = 0.2`
    - `min_lr_ratio: float = 0.1`
    - `lr_floor_rel_tol: float = 0.10` (relative tolerance around `peak_lr * min_lr_ratio` at final step)
    - `lr_monotonic_tol: float = 1e-12` (small fp tolerance for non-increasing decay steps)
    - `max_val_perplexity: Optional[float] = None`
    - `max_val_bpb: Optional[float] = None`
    - `require_val_improvement: bool = True`
    - `require_stability_checks: bool = True` (runs grad-norm and LFB stability checks from `MonitorThresholds`)
    - `monitor_thresholds: Optional[MonitorThresholds] = None`
  - `CompletionReport` (frozen dataclass with `passed`, `n_records`, `tokens_completed`, `final_step`, `final_lr`, `peak_lr`, `wsd_decay_verified`, `final_val_perplexity`, `final_val_bpb`, `checks`, `failures`, `summary`, `to_dict()`).
  - `evaluate_completion_log(records, thresholds=None) -> CompletionReport` and `evaluate_completion_file(path, thresholds=None) -> CompletionReport`:
    1. **Token budget check**: extracts finite `tokens` (falling back to `tokens_seen`), verifies `max(tokens) >= min_tokens` (and `<= max_tokens` when set) and `final_step >= expected_total_steps` when specified.
    2. **WSD cosine decay check**: extracts `(step, lr)` pairs (requiring finite positive values), determines `peak_lr = max(lr)` and `total_steps = max(step)` (or `expected_total_steps`), slices the trailing `decay_frac` window (`step >= round(total_steps * (1 - decay_frac))`), verifies:
       - at least 2 logged points exist in the decay window (or final point if sparse),
       - `lr` is monotonically non-increasing across the decay window (`lr[i+1] <= lr[i] + lr_monotonic_tol`),
       - `final_lr < peak_lr` and `abs(final_lr - peak_lr * min_lr_ratio) <= lr_floor_rel_tol * peak_lr` (confirming cosine decay reached the configured floor).
    3. **Validation perplexity / BPB check**: collects `val_perplexity` (or computes `math.exp(val_loss)` when `val_loss` is present and `val_perplexity` is absent) and `val_bpb` across step rows:
       - fails on any non-finite validation metric,
       - when `max_val_perplexity` is set, requires at least one finite validation perplexity and `final_val_perplexity <= max_val_perplexity`,
       - when `max_val_bpb` is set, requires at least one finite `val_bpb` and `final_val_bpb <= max_val_bpb`,
       - when `require_val_improvement` is `True` and >= 2 validation points exist, verifies `final_val <= initial_val` (no post-decay regression).
    4. **Stability health**: when `require_stability_checks` is `True`, verifies finite bounded `grad_norm` and LFB (`moe_max_vio`, `moe_first_layer_max_vio`, `moe_util_var`) via the same ceilings as `MonitorThresholds`.
- **CLI subcommands** (`scripts/mvp_pretrain.py`):
  - `decay-plan`: validates an MVP WSD cosine decay plan and prints (or emits `--json`) the `torchrun` decay command and paired `consolidate_checkpoint.py` command.
  - `verify-completion <metrics_path>`: runs `evaluate_completion_file` with `--min-tokens`, `--max-tokens`, `--decay-frac`, `--min-lr-ratio`, `--max-val-ppl`, `--max-val-bpb`, `--strict`, `--json`.

### 2. Portable Architecture Conformance & Swift MLX Contract (`src/train/consolidate.py`, `scripts/consolidate_checkpoint.py`)

- **Constants**:
  - `DEFAULT_R2_BASELINE_URI = "s3://gorgon-training/baselines/mvp/"`
  - `_PORTABLE_FLOAT_DTYPES = {np.dtype("float32"), np.dtype("float16")}`
- **`verify_portable_conformance(weights, cfg, *, sidecar_path=None, where="consolidate") -> dict`**:
  1. **Finiteness & portable dtypes**: every tensor in `weights` must be finite; every floating-point tensor must have dtype in `_PORTABLE_FLOAT_DTYPES` (`float32` or `float16`) — rejecting `float64` or non-portable dtypes.
  2. **Tied-embedding contract**: if `cfg.tie_embeddings` is `True`, `"lm_head.weight"` MUST NOT appear in `weights`; if `False`, `"lm_head.weight"` MUST appear with shape `(cfg.vocab_size, cfg.d_model)`. `"embedding.weight"` MUST appear with shape `(cfg.vocab_size, cfg.d_model)`.
  3. **MLX-canonical depthwise conv1d layout**: every key ending in `.conv1d.weight` MUST have 3D shape `(d_inner, cfg.d_conv, 1)` (where `d_inner == cfg.d_inner` for Mamba/SSM convs, or `(engram_conv_dim, cfg.engram_conv_width, 1)` for Engram convs — specifically `shape[2] == 1` and `shape[1] == expected_kernel_width`, catching PyTorch's untransposed `(C, 1, K)` layout whenever `K > 1`).
  4. **MoE route bias validation**: every `moe_route_bias.{i}` key must parse as an integer `i` with `0 <= i < cfg.n_layers`, `cfg.is_moe_layer(i)` true, shape `(cfg.n_experts,)`, dtype `float32`, and finite values.
  5. **Parameter count parity**: sum of `arr.size` across all non-`moe_route_bias.*` keys must equal `cfg.num_parameters()`, catching missing or duplicated tensors even when no backend is instantiated.
  6. **Sidecar completeness**: when `sidecar_path` is provided, verify the JSON file parses as a dict, contains every `MambaConfig` dataclass field name, and round-trips through `load_config_sidecar` to a `MambaConfig` equal to `cfg`.
  - Returns a structured dict `{"status": "passed", "n_tensors": ..., "total_parameters": ..., "dtypes": [...], "conv1d_tensors_checked": ..., "moe_bias_layers": [...]}`.
- **`verify_swift_mlx_contract(weights_path, cfg, *, swift_verify_cmd=None) -> dict`**:
  - Hermetically validates the consolidated `weights.safetensors` + `weights.safetensors.config.json` against `swift/engine/Sources/GorgonEngine/Config.swift` and `Checkpoint.swift`:
    1. All 25 `CodingKeys` in `Config.swift` (`d_model`, `n_layers`, `d_state`, `expand`, `d_conv`, `head_dim`, `dt_rank`, `vocab_size`, `seq_len`, `tie_embeddings`, `precision`, `chunk_size`, `long_ctx_factor`, `attn_every`, `n_attn_heads`, `moe_every`, `n_experts`, `top_k`, `moe_d_ff`, `moe_impl`, `dt_min`, `dt_max`, `dt_init_floor`, `optimizer`, `optimizer_8bit`) are present in the sidecar JSON with Swift-decodable types (`dt_rank` is `int` or `"auto"`).
    2. All `Config.swift::validate()` invariants hold (`n_layers > 0`, `d_model > 0`, `precision in {"fp32", "fp16", "bf16"}`, `moe_impl in {"auto", "dense", "gather"}`, `d_conv >= 1`, `d_inner % head_dim == 0`, `long_ctx_factor >= 1.0`, attention `d_model % n_attn_heads == 0` and `attn_head_dim % 2 == 0`, MoE `n_experts >= 2` and `1 <= top_k <= n_experts` when `moe_every` is set).
    3. All `Checkpoint.swift::loadInto` invariants hold: no `bfloat16` tensors, MLX conv1d `(out, k, 1)` layout, tied-embedding `lm_head.weight` absent when `tie_embeddings=True`, and `moe_route_bias.{i}` keys valid.
  - Optional live Swift MLX check: if `swift_verify_cmd` (a sequence of argv tokens or path to a verifier executable) is provided, executes it with `[weights_path]` via `subprocess.run(..., check=True)` and records `"live_verification": "passed"`; otherwise records `"live_verification": "not_run"` (never claiming a live run occurred when only the hermetic contract check ran).
- **Distributed metadata & completion-gated consolidation (`consolidate_checkpoint`)**:
  - In `resolve_source_weights`: when `local_path / "dcp_meta.json"` exists, read `world_size`, `ep_size`, `step` into `source_meta["distributed"]`.
  - Add optional parameters to `consolidate_checkpoint`:
    - `metrics_path: Optional[Path | str] = None`
    - `completion_thresholds: Optional[CompletionThresholds] = None`
    - `require_completion: bool = False`
    - `swift_verify_cmd: Optional[Sequence[str]] = None`
  - When `metrics_path` is provided, run `evaluate_completion_file(metrics_path, thresholds=completion_thresholds)` BEFORE writing outputs or publishing; if `require_completion=True` and `not report.passed`, raise `ValueError` listing `report.failures`. Embed `report.to_dict()` under `manifest["completion"]`.
  - Always run `verify_portable_conformance` and `verify_swift_mlx_contract` on the staged weights before committing to `out_dir` or calling `upload_dir(out_root, publish_uri)`.
  - `upload_dir` in `src/data/r2_sync.py` already enforces two-phase atomic ordering with `consolidation_manifest.json` in `_POINTER_FILENAMES`, guaranteeing the manifest is published strictly after `weights.safetensors` and `weights.safetensors.config.json`.
- **CLI flags (`scripts/consolidate_checkpoint.py`)**:
  - Add `--metrics <path>`, `--require-completion`, `--min-tokens`, `--max-tokens`, `--max-val-ppl`, `--max-val-bpb`, `--swift-verify-cmd <cmd>`.

## Exact Files Modified

| File | Role |
|---|---|
| `src/train/mvp_pretrain.py` | Add `validate_decay_plan`, `build_decay_torchrun_command`, `build_consolidate_command`, `CompletionThresholds`, `CompletionReport`, `evaluate_completion_log`, `evaluate_completion_file`. |
| `scripts/mvp_pretrain.py` | Add `decay-plan` and `verify-completion` subcommands. |
| `src/train/consolidate.py` | Add `DEFAULT_R2_BASELINE_URI`, `verify_portable_conformance`, `verify_swift_mlx_contract`, `dcp_meta.json` provenance extraction, and optional completion-gated `consolidate_checkpoint`. |
| `scripts/consolidate_checkpoint.py` | Add `--metrics`, `--require-completion`, `--min-tokens`, `--max-tokens`, `--max-val-ppl`, `--max-val-bpb`, `--swift-verify-cmd`. |
| `tests/test_mvp_pretrain.py` | Add tests for `decay-plan` and `verify-completion` (pass & negative cases, CLI exit codes). |
| `tests/test_preemption_and_consolidation.py` | Extend consolidation tests for portable conformance (bad conv1d layout, bad dtype, bad `moe_route_bias`, extra `lm_head`, param count mismatch), Swift MLX contract + mock live hook, `dcp_meta.json` provenance, completion-gated publish block/pass, and manifest-last R2 upload ordering. |
| `docs/feature-matrix.md` | Update #432 row status and capabilities. |
| `docs/test-plan.md` | Document new completion-gate and cross-runtime consolidation test coverage. |
