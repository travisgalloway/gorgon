## ADDED Requirements

### Requirement: Amortized Multi-Prompt Rollout Waves and Reload Cadence
The RLVR training driver SHALL support generating waves of `M >= 1` prompt groups before sleeping and updating (`--rollout-prompts-per-sync M`, default `1`) and reloading rollout-server weights every `N >= 1` policy updates (`--reload-every N`, default `1`), overlapping verification across worker threads while preserving exact colocated sleep/wake safety.

#### Scenario: Amortized M-prompt wave performs one sleep/sync cycle per wave
- **WHEN** `scripts/rlvr.py` runs with `--rollout-server`, `--rollout-colocated-sleep`, and `--rollout-prompts-per-sync M` (`M > 1`)
- **THEN** the trainer generates up to `M` prompt groups from the rollout server before invoking `/v1/admin/sleep`, verifies the wave in parallel, applies up to `M` policy updates, and performs at most one weight export/wake cycle at the end of the wave

#### Scenario: Reload cadence skips redundant weight syncs between intervals
- **WHEN** `scripts/rlvr.py` runs with `--rollout-server` and `--reload-every N` (`N > 1`)
- **THEN** policy weights are exported and reloaded only when `policy_version % N == 0` (or at the final wave if colocated sleep is active), and if colocated sleep paused the server on a non-reload step it wakes the server without re-exporting weights

### Requirement: Portable Half-Precision Weight Sync and Per-Phase Timing Telemetry
The portable rollout client SHALL support casting exported policy weights to `fp32`, `bf16`, or `fp16` (`--rollout-sync-dtype`) without importing `torch` or `mlx`, and SHALL report per-phase wall-time breakdown telemetry (`rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, `weight_reload_s`).

#### Scenario: BF16 and FP16 portable weight sync halves safetensors payload
- **WHEN** `RolloutClient.export_and_sync_weights` exports a float32 checkpoint with `sync_dtype="bf16"` or `sync_dtype="fp16"`
- **THEN** the written `.safetensors` file stores floating-point tensors in `BF16` or `F16` (approximately half the byte size of `F32`) while remaining readable by `gorgon-serve` and `safetensors` with zero `torch`/`mlx` imports

#### Scenario: Wall-time breakdown telemetry is recorded per run
- **WHEN** an RLVR run completes with `--rollout-server`
- **THEN** `telemetry.json` includes cumulative wall-clock breakdown fields `rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, and `weight_reload_s`
