# Tasks: Migrate `scripts/cloud_pod.py` to RunPod REST API v2 (`#587`)

## 1. REST API v2 Transport, Validation, and Pod Lifecycle (`scripts/cloud_pod.py`)

- [x] 1.1 Switch `RunPodClient` and `main()` (`RUNPOD_API_MODE`) default from `"graphql"` to `"rest"` targeting `https://api.runpod.io/v2`, normalize base URLs (stripping trailing `/v2`/`/v1` and retired `rest.runpod.io`), and extend `execute_rest()` to encode optional `params` via `urllib.parse.urlencode`; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k "rest"`.
- [x] 1.2 Migrate `create_pod()` REST mode to `POST /v2/pods` with strict pre-flight schema validation (`gpu_count`, `cloud_type`, `volume_in_gb`, `container_disk_in_gb`, non-empty identifiers, RFC 3339 UTC `stop_at`), `docker_args` -> `args` (`list[str]`) conversion, and `--max-runtime-hours` -> server-side `stopAt` wiring in `cloud_pod.py launch`; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k "create_pod or launch"`.
- [x] 1.3 Migrate `get_pods()` and `get_pod()` REST mode to `GET /v2/pods` (following `pagination.nextCursor` with cycle/page-cap guards) and `GET /v2/pods/{id}` (HTTP 404 -> `None`), and add `_pod_status()` / `_pod_gpu_name()` normalization across `find_active_pod_by_name`, `verify_pod_terminated`, `watch_pod`, `list`, `status`, and `launch`; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k "pod or watch or status or list"`.
- [x] 1.4 Migrate `stop_pod()`, `terminate_pod()`, and add `pod_action()` (`start`/`stop`/`restart`/`terminate`) + `start_pod()`/`restart_pod()` using `POST /v2/pods/{id}/action` and `DELETE /v2/pods/{id}`, and update `build_self_terminating_command()` inline Python teardown fallback to REST API v2; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k "rest or self_terminating or stop or terminate"`.

## 2. REST API v2 GPU Catalog Pricing & Stock (`scripts/cloud_pod.py`)

- [x] 2.1 Implement `GET /v2/catalog/gpus` in `RunPodClient.get_gpu_prices()` for `api_mode="rest"` (with query params, pagination support, v2-to-canonical row normalization, and live v2 query-parameter verification when `RUNPOD_API_KEY` is present while preserving GraphQL/SDK fallback); verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k "prices or stock"`.

## 3. Hermetic Unit Tests, Live Read-Only Verification, and Living Docs

- [x] 3.1 Update and expand `tests/test_cloud_pod.py` to cover all REST API v2 endpoints (`POST /v2/pods`, `GET /v2/pods` cursor pagination + cycle guard, `GET /v2/pods/{id}`, `POST /v2/pods/{id}/action`, `DELETE /v2/pods/{id}`, `GET /v2/catalog/gpus`), strict schema validation, `args` & `stopAt` formatting/rejection, `status` normalization, and legacy GraphQL/SDK opt-in compatibility; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py tests/test_import_guard.py -q`.
- [x] 3.2 Update `docs/infrastructure.md`, `docs/feature-matrix.md` (`OPS-4`), and `docs/test-plan.md` (`OPS-4`) to document RunPod REST API v2 (`https://api.runpod.io/v2`) defaults, `--max-runtime-hours` server-side `stopAt`, and `GET /v2/catalog/gpus`.
- [x] 3.3 Run live read-only verification (`.venv/bin/python scripts/cloud_pod.py list` and `.venv/bin/python scripts/cloud_pod.py prices --filter H100`) when `RUNPOD_API_KEY` is available locally, and confirm `.venv/bin/python -m pytest tests/test_cloud_pod.py tests/test_import_guard.py -q` passes with zero regressions.
