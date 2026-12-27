# Proposal: Migrate `scripts/cloud_pod.py` to RunPod REST API v2 (`api.runpod.io/v2`)

**Issue:** `#587`

## Why

RunPod retired REST API v1 (`https://rest.runpod.io/v1`) on 2026-11-15 and scheduled its legacy GraphQL endpoint (`https://api.runpod.io/graphql`) for retirement. `scripts/cloud_pod.py` currently defaults to `api_mode="graphql"` and targets retired `v1/pods` paths when `api_mode="rest"` is selected, which breaks REST provisioning and leaves default cloud pod operations exposed to GraphQL shutdown.

Migrating `RunPodClient` and `scripts/cloud_pod.py` to RunPod REST API v2 (`https://api.runpod.io/v2`) as the default transport restores supported pod lifecycle management, adds cursor-paginated pod listing and v2 GPU catalog pricing/stock queries, and enables server-side `stopAt` auto-stop timestamps derived from `--max-runtime-hours` as an extra billing safeguard alongside in-pod self-termination.

## What Changes

1. **Default REST API v2 client transport (`scripts/cloud_pod.py`):**
   - Switch `RunPodClient` and `main()` (`RUNPOD_API_MODE`) default from `"graphql"` to `"rest"` targeting `https://api.runpod.io/v2` (normalizing base URLs so `/v2` is never double-prefixed and legacy `https://rest.runpod.io` defaults cleanly).
   - Extend `execute_rest()` to encode optional query parameters safely (`urllib.parse.urlencode`) while remaining compatible with injected test transports.
2. **Pod creation with strict schema validation, `args`, and server-side `stopAt` (`POST /v2/pods`):**
   - Validate pod creation inputs (`gpu_count >= 1`, `cloud_type`, `volume_in_gb >= 0`, `container_disk_in_gb >= 1`, non-empty `name`/`image_name`/`gpu_type_id`, and RFC 3339 UTC `stopAt` format) before issuing requests.
   - Map `docker_args` to REST v2 `args` (`list[str]`) and optionally serialize `stopAt` (RFC 3339 UTC timestamp) when `--max-runtime-hours` is provided on `cloud_pod.py launch`.
3. **Pod retrieval, cursor pagination, and status normalization (`GET /v2/pods`, `GET /v2/pods/{id}`):**
   - Query `GET /v2/pods` following `pagination.nextCursor` across pages (with cycle and page-count guards) and `GET /v2/pods/{id}` (returning `None` on HTTP 404).
   - Normalize REST v2 `status` alongside legacy GraphQL `desiredStatus` across `list`, `status`, `watch`, `launch`, `find_active_pod_by_name`, and `verify_pod_terminated`.
4. **Pod lifecycle actions & termination (`POST /v2/pods/{id}/action`, `DELETE /v2/pods/{id}`):**
   - Add `pod_action(pod_id, action)` supporting `start`, `stop`, `restart`, and `terminate` via `POST /v2/pods/{id}/action`, with `stop_pod()` using `action="stop"` and `terminate_pod()` using `DELETE /v2/pods/{id}`.
   - Update the in-pod self-termination Python fallback in `build_self_terminating_command()` to target REST API v2 (`DELETE /v2/pods/{id}` + `GET /v2/pods/{id}` status verification).
5. **GPU pricing & stock catalog (`GET /v2/catalog/gpus`):**
   - Query `GET /v2/catalog/gpus` in `api_mode="rest"` (with query-parameter filtering and pagination support) and normalize catalog rows into the canonical fields consumed by `cloud_pod.py prices` and `select_in_stock_candidate()`.
6. **Tests & operational docs (`tests/test_cloud_pod.py`, `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`):**
   - Update and expand hermetic unit tests in `tests/test_cloud_pod.py` for all REST v2 endpoints, cursor pagination, `stopAt` formatting/validation, `args` serialization, `status` normalization, and v2 catalog pricing/stock filtering; preserve explicit legacy `api_mode="graphql"` and `api_mode="sdk"` compatibility tests.
   - Update `docs/infrastructure.md`, `docs/feature-matrix.md` (`OPS-4`), and `docs/test-plan.md` (`OPS-4`) to reflect REST API v2 defaults and `--max-runtime-hours` server-side `stopAt`.

## Non-Goals

- Removing `api_mode="graphql"` or `api_mode="sdk"` opt-in fallbacks in this issue (retain them for explicit rollback until RunPod completes GraphQL shutdown).
- Provisioning billable GPU pods during automated tests or CI (all unit tests are strictly hermetic/mocked; live verification is read-only `list` / `prices` when `RUNPOD_API_KEY` is locally configured).
- Modifying Python model/training code under `src/`, SkyPilot YAML recipes, or the Rust `harness/` workspace.

## Capabilities

### New Capabilities

- `cloud-ops/runpod-rest-v2`: RunPod REST API v2 (`api.runpod.io/v2`) transport for `scripts/cloud_pod.py` covering `POST /v2/pods` (strict schema validation, `args`, optional server-side RFC 3339 `stopAt`), `GET /v2/pods` (`pagination.nextCursor` & `status` normalization), `GET /v2/pods/{id}`, `POST /v2/pods/{id}/action` (`start`/`stop`/`restart`/`terminate`), `DELETE /v2/pods/{id}`, and `GET /v2/catalog/gpus`.

### Modified Capabilities

_(None — additive capability under `cloud-ops/runpod-rest-v2` preserving `cloud-ops/runpod-provisioning` invariants.)_

## Impact

- **Scripts:** `scripts/cloud_pod.py`
- **Tests:** `tests/test_cloud_pod.py`
- **Docs:** `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`
- **Hardware seam:** No changes to `src/` or `harness/`; `tests/test_import_guard.py` remains untouched and green.
