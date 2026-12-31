# Design

## Context

See `proposal.md` for `#645` motivation. `src/train/rollout_client.py` is registered in `tests/test_import_guard.py::PORTABLE_MODULES` and MUST NEVER import `torch`, `mlx`, or `bitsandbytes`.

## Architecture & Wave Flow

```mermaid
flowchart LR
    GEN["Generate M prompt groups<br/>POST /v1/rlvr/rollout_group x M"] --> SLEEP["Optional /v1/admin/sleep<br/>(once per wave)"]
    SLEEP --> VER["Parallel CPU verify<br/>ThreadPoolExecutor(verifier_workers)"]
    VER --> UPD["Apply M GSPO/TIS updates<br/>(in-process trainer)"]
    UPD --> SYNC{"policy_version % reload_every == 0?"}
    SYNC -- "yes" --> EXP["Export bf16/fp16/fp32 safetensors<br/>+ /v1/admin/reload_weights or wake"]
    SYNC -- "no & slept" --> WAKE["/v1/admin/wake (no re-export)"]
```

## Decisions

1. **Pure-NumPy `BF16` / `FP16` safetensors export (`src/train/rollout_client.py`):**
   - Implement `convert_safetensors_dtype(src_path, dst_path, sync_dtype)` using `safetensors.numpy.load_file` + `safetensors.serialize` (pure Rust `safetensors` Python binding + NumPy, zero `torch`/`mlx` imports).
   - For `bf16`, round `float32` to `bfloat16` via IEEE round-to-nearest-even bit manipulation (`uint32 -> uint16`) and serialize tensor metadata with `"dtype": "BF16"` (natively loaded by `gorgon-serve`'s `StDtype::BF16`). Non-floating-point tensors (`int*`, `uint*`) pass through untouched.
   - For `fp16`, cast floating-point tensors to `np.float16`.
   - For `fp32` (default), pass through unchanged with zero conversion overhead.

2. **Amortized `M`-prompt wave loop (`scripts/rlvr.py`):**
   - Add `--rollout-prompts-per-sync` (int `>= 1`, default `1`), `--reload-every` (int `>= 1`, default `1`), and `--rollout-sync-dtype` (`fp32|bf16|fp16`, default `fp32`).
   - Refactor the synchronous loop in `scripts/rlvr.py` to process steps in waves of size `M = args.rollout_prompts_per_sync`:
     - Collect up to `M` rollout items via `_generate_rollout(step, allow_colocated_sleep=False)`.
     - Call `rollout_client.sleep()` ONCE after wave generation (when `--rollout-colocated-sleep`).
     - Verify all `M` items in parallel via `ThreadPoolExecutor(max_workers=max(args.verifier_workers, 1))` (or inline when `M == 1`).
     - Apply `_apply_policy_update(..., sync_weights=False)` for each item in the wave, tracking whether any update incremented `policy_version`.
     - After the wave, if `rollout_client is not None`: export & sync once if `updated_in_wave` and `(policy_version % args.reload_every == 0 or wave_end >= args.steps)`, else if `slept_in_wave` call `rollout_client.wake()`.

3. **Per-phase wall-time breakdown (`src/train/rollout_client.py`, `scripts/rlvr.py`):**
   - Record `last_sync_timing = {"weight_export_s": ..., "weight_reload_s": ...}` on `RolloutClient` inside `export_and_sync_weights`.
   - Accumulate `rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, and `weight_reload_s` in `scripts/rlvr.py` and write them under `"step_timing_breakdown"` in `telemetry.json`.

## Risks / Trade-offs

- **[Off-policy drift when `M > 1` or `reload_every > 1`]** → Mitigated by warning when `--use-tis` is disabled alongside `M > 1` or `reload_every > 1`, and preserving `M = 1, reload_every = 1` as defaults.
- **[`bf16` conversion RAM overhead on 5.11B]** → Converting tensor-by-tensor directly from `safe_open` keeps peak overhead to a single tensor rather than duplicating the full 20 GB state dict.
