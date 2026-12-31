## Purpose
Define batched grouped-prompt decoding, on-device MoE routing with `old_logp` and `R3` routing capture, hot weight reload and colocated sleep/wake admin routes in `gorgon-serve`, and portable Python `RolloutClient` integration for Stage 4 RLVR (`#608`).

# Delta for `serving/rlvr-rollout-offload`

## Requirements

### Requirement: Batched Grouped-Prompt Rollout Decoding
The rollout server SHALL accept a single prompt token sequence and group size `G >= 1`, prefill the prompt once (reusing any cached prefix state when available), clone or broadcast the resulting model state across `G` independent decoding lanes, and decode all `G` completions with per-lane deterministic seeding and per-lane EOS stopping.

#### Scenario: Grouped decode numerical parity with single-sequence decode
- **WHEN** the server executes a grouped rollout request with `G = 4` using identical deterministic seeds in `fp32` mode
- **THEN** each lane's logits SHALL match a single-sequence (`B = 1`) decode of the same prompt and seed within `1e-4` relative tolerance
- **AND** the prompt SHALL be prefilled once rather than `G` times.

#### Scenario: Per-lane early EOS termination
- **WHEN** lane `i` emits an EOS token before `max_new_tokens` while lane `j` continues generating
- **THEN** lane `i` SHALL stop appending tokens and keep its exact completion length and sequence log-probability while lane `j` finishes up to EOS or `max_new_tokens`.

### Requirement: Rollout Log-Probability and MoE Routing Telemetry Capture
When requested by the caller, the rollout endpoint SHALL return per-token and sequence-summed log-probabilities (`old_logp`) computed in `fp32`/`fp64` alongside per-layer MoE top-k expert indices (`rollout_routing`) aligned to the generated token sequence.

#### Scenario: On-device MoE routing matches Python reference
- **WHEN** a grouped rollout runs with `return_logprobs = true` and `return_routing = true` on a deterministic `fp32` MoE fixture
- **THEN** the returned `rollout_routing` top-k expert indices SHALL match the Python reference MoE router bit-for-bit
- **AND** the returned `seq_logp` SHALL match the sum of returned `token_logps` within floating-point precision.

### Requirement: Atomic Policy Weight Hot-Reload and Colocated Sleep/Wake
The rollout server SHALL expose administrative endpoints to atomically reload policy weights from a local `.safetensors` file path, release active model weights and caches from device memory on sleep, and restore weights on wake.

#### Scenario: Weight reload invalidates stale prefix cache
- **WHEN** the trainer invokes `/v1/admin/reload_weights` with a new `.safetensors` path and `policy_version = N`
- **THEN** the server SHALL atomically swap the active model weights, update the reported `policy_version` to `N`, and evict all cached prefix states from prior policy versions
- **AND** subsequent rollout responses SHALL report `policy_version = N`.

#### Scenario: Colocated sleep and wake VRAM lifecycle
- **WHEN** the trainer invokes `/v1/admin/sleep`
- **THEN** the server SHALL drop active model weights and prefix cache entries and reject rollout requests with HTTP `503 Service Unavailable` until `/v1/admin/wake` reloads weights successfully.

### Requirement: Portable Python Rollout Client and Fallback Seam
The RLVR training driver SHALL support an optional external rollout server flag (`--rollout-server`) backed by a portable Python client that never imports `torch`, `mlx`, or `bitsandbytes`, and SHALL preserve the existing in-process generator as the default fallback when `--rollout-server` is omitted.

#### Scenario: Portable seam and fallback preservation
- **WHEN** `--rollout-server` is omitted
- **THEN** `scripts/rlvr.py` SHALL run using the existing in-process generator with zero behavioral change
- **AND** when `--rollout-server` is supplied, the client SHALL populate `(prompt_ids, gen_ids)`, `old_logp`, and `rollout_routing` into `collate_rollouts` without importing backend hardware libraries.

### Requirement: Cross-Platform Safe Compilation and SemVer Metadata
The rollout extensions in `harness/crates/gorgon-serve` SHALL preserve workspace-wide `unsafe_code = "forbid"`, compile and pass tests on Linux, macOS, and Windows CPU CI runners, and reference `Gorgon 0.1.0` rather than the legacy `"Gorgon v2"` moniker.

#### Scenario: Workspace lint and 3-OS CI compliance
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` run on Linux, macOS, or Windows
- **THEN** all checks SHALL pass with `unsafe_code = "forbid"` enforced.

### Requirement: Amortized Multi-Prompt Rollout Waves and Reload Cadence
The RLVR training driver SHALL support generating waves of `M >= 1` prompt groups before sleeping and updating (`--rollout-prompts-per-sync M`, default `1`) and reloading rollout-server weights every `N >= 1` policy updates (`--reload-every N`, default `1`), overlapping verification across worker threads while preserving exact colocated sleep/wake safety.

#### Scenario: Amortized M-prompt wave performs one sleep/sync cycle per wave
- **WHEN** `scripts/rlvr.py` runs with `--rollout-server`, `--rollout-colocated-sleep`, and `--rollout-prompts-per-sync M` (`M > 1`)
- **THEN** the trainer generates up to `M` prompt groups from the rollout server before invoking `/v1/admin/sleep`, verifies the wave in parallel, applies up to `M` policy updates, and performs at most one weight export/wake cycle at the end of the wave

#### Scenario: Reload cadence skips redundant weight syncs between intervals
- **WHEN** `scripts/rlvr.py` runs with `--rollout-server` and `--reload-every N` (`N > 1`)
- **THEN** policy weights are exported and reloaded only when the policy version delta since the last sync reaches `N` (or at the final wave if colocated sleep is active), and if colocated sleep paused the server on a non-reload step it wakes the server without re-exporting weights

### Requirement: Portable Half-Precision Weight Sync and Per-Phase Timing Telemetry
The portable rollout client SHALL support casting exported policy weights to `fp32`, `bf16`, or `fp16` (`--rollout-sync-dtype`) without importing `torch` or `mlx`, and SHALL report per-phase wall-time breakdown telemetry (`rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, `weight_reload_s`).

#### Scenario: BF16 and FP16 portable weight sync halves safetensors payload
- **WHEN** `RolloutClient.export_and_sync_weights` exports a float32 checkpoint with `sync_dtype="bf16"` or `sync_dtype="fp16"`
- **THEN** the written `.safetensors` file stores floating-point tensors in `BF16` or `F16` (approximately half the byte size of `F32`) while remaining readable by `gorgon-serve` and `safetensors` with zero `torch`/`mlx` imports

#### Scenario: Wall-time breakdown telemetry is recorded per run
- **WHEN** an RLVR run completes with `--rollout-server`
- **THEN** `telemetry.json` includes cumulative wall-clock breakdown fields `rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, and `weight_reload_s`
