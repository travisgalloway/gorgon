# Tasks

## 1. Portable Half-Precision Weight Sync & Timing in `RolloutClient`

- [x] 1.1 Add `convert_safetensors_dtype` (`fp32`, `bf16`, `fp16`, zero `torch`/`mlx` imports) and `sync_dtype` + `last_sync_timing` (`weight_export_s`, `weight_reload_s`) to `RolloutClient.export_and_sync_weights` in `src/train/rollout_client.py`; verify portable seam (`pytest tests/test_import_guard.py -q`) and unit tests covering `bf16`/`fp16`/`fp32` size reduction and round-trip validity.

## 2. Amortized M-Prompt Waves, Reload Cadence & Wall-Time Breakdown in `scripts/rlvr.py`

- [x] 2.1 Add `--rollout-prompts-per-sync`, `--reload-every`, and `--rollout-sync-dtype` CLI flags to `scripts/rlvr.py`, implement amortized `M`-prompt wave generation + parallel verification + single-sync/wake per wave, and emit `step_timing_breakdown` (`rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, `weight_reload_s`) into `telemetry.json`.
- [x] 2.2 Extend `tests/test_rollout_client.py` (or existing RLVR rollout tests) with hermetic tests verifying `M`-prompt wave amortization, `--reload-every N`, `bf16`/`fp16` safetensors sync readability by `gorgon-serve` / `safetensors`, and `step_timing_breakdown` telemetry (`pytest tests/test_rollout_client.py tests/test_import_guard.py -q`).
