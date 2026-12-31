## MODIFIED Requirements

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

## ADDED Requirements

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
