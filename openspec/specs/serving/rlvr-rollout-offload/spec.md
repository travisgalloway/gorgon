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
The rollout server SHALL expose admin endpoints to atomically reload policy weights from an allowlisted local `.safetensors` file, release weights/caches on sleep, and restore weights on wake. Path inputs (`weights_path`, `config_path`) SHALL be canonicalized and confined to the configured allowlist root, rejecting traversal or out-of-root paths with HTTP `400`. `POST /v1/admin/reload_weights` SHALL enforce monotonic and idempotent `policy_version` transitions.

#### Scenario: Weight reload invalidates stale prefix cache
- **WHEN** the trainer invokes `POST /v1/admin/reload_weights` with an allowlisted `.safetensors` path and `policy_version = N` where `N > active.policy_version`
- **THEN** the server SHALL atomically swap the active model weights, update the reported `policy_version` to `N`, and evict all cached prefix states from prior policy versions
- **AND** subsequent rollout responses SHALL report `policy_version = N`.

#### Scenario: Colocated sleep and wake VRAM lifecycle
- **WHEN** the trainer invokes `POST /v1/admin/sleep`
- **THEN** the server SHALL drop active model weights and prefix cache entries and reject rollout requests with HTTP `503 Service Unavailable` until `POST /v1/admin/wake` reloads allowlisted weights successfully.

#### Scenario: Path traversal or out-of-allowlist weights path is rejected
- **WHEN** a client sends `POST /v1/admin/reload_weights` or `POST /v1/admin/wake` with a `weights_path` or `config_path` containing `..` traversal or a symlink resolving outside the configured weights allowlist root
- **THEN** the server SHALL reject the request with HTTP `400 Bad Request` and a structured JSON error envelope (`code: "invalid_path"`) without loading the file or modifying active policy state.

#### Scenario: Duplicate policy_version reload with identical canonical path is idempotent
- **WHEN** a client sends `POST /v1/admin/reload_weights` with `policy_version == active.policy_version` while the engine is active and the canonical `weights_path` (and optional `config_path`) matches the currently loaded policy
- **THEN** the server SHALL return HTTP `200 OK` with `"idempotent": true` and `"cache_evicted": false` without reloading weights or evicting the prefix cache.

#### Scenario: Stale or conflicting policy_version reload is rejected
- **WHEN** a client sends `POST /v1/admin/reload_weights` with `policy_version < active.policy_version`, or with `policy_version == active.policy_version` pointing to different weights or while the engine is sleeping
- **THEN** the server SHALL reject the request with HTTP `409 Conflict` and a structured JSON error envelope (`code: "stale_policy_version"`) without modifying active weights or evicting the prefix cache.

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

### Requirement: Structured RLVR JSON Error Envelopes and Health Endpoint Parity
All RLVR rollout and admin endpoints SHALL deserialize request bodies from raw bytes and return structured JSON error envelopes (`{"error": {"code": "<code_str>", "message": "<msg>"}}`) on all `4xx`/`5xx` failures, including malformed JSON. Standalone RLVR `GET /healthz` SHALL include canonical `status` and `model` fields alongside RLVR status fields (`policy_version`, `sleeping`, `cache_entries`).

#### Scenario: Malformed JSON payload on RLVR routes returns structured error envelope
- **WHEN** a client sends invalid JSON or missing required fields to `POST /v1/rlvr/rollout_group`, `POST /v1/admin/reload_weights`, or `POST /v1/admin/wake`
- **THEN** the server SHALL respond with HTTP `400 Bad Request`, `Content-Type: application/json`, and `{"error": {"code": "invalid_json", "message": "..."}}`.

#### Scenario: Sleeping engine returns structured 503 JSON error envelope
- **WHEN** a client sends `POST /v1/rlvr/rollout_group` while the engine is sleeping
- **THEN** the server SHALL respond with HTTP `503 Service Unavailable` containing `{"error": {"code": "engine_sleeping", "message": "..."}}` alongside `"sleeping": true` and the current `"policy_version"`.

#### Scenario: Standalone RLVR healthz matches canonical base health schema
- **WHEN** a client calls `GET /healthz` on the standalone RLVR router
- **THEN** the response SHALL return HTTP `200 OK` with JSON containing `"status"` (`"ok"` or `"sleeping"`), `"model"` (defaulting to `"gorgon-0.1.0"`), `"policy_version"`, `"sleeping"`, and `"cache_entries"`.
