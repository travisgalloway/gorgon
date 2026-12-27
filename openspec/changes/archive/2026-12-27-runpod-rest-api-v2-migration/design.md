# Design: RunPod REST API v2 Migration (`#587`)

## Architecture & Request Flow

`scripts/cloud_pod.py` switches `RunPodClient` and CLI defaults from legacy GraphQL (`api.runpod.io/graphql`) and retired REST v1 (`rest.runpod.io/v1`) to RunPod REST API v2 (`https://api.runpod.io/v2`), while retaining `RUNPOD_API_MODE=graphql` and `RUNPOD_API_MODE=sdk` as explicit opt-in fallbacks.

```mermaid
flowchart LR
    CLI["scripts/cloud_pod.py CLI<br/>launch | list | status | watch | stop | terminate | prices"] --> Client["RunPodClient<br/>default api_mode='rest'<br/>api_url='https://api.runpod.io'"]
    Client -->|"POST /v2/pods<br/>(strict validation, args, stopAt)"| V2Pods["api.runpod.io/v2/pods"]
    Client -->|"GET /v2/pods?cursor=..."| V2Pods
    Client -->|"GET /v2/pods/{id}"| V2PodId["api.runpod.io/v2/pods/{id}"]
    Client -->|"POST /v2/pods/{id}/action<br/>(start|stop|restart|terminate)"| V2Action["api.runpod.io/v2/pods/{id}/action"]
    Client -->|"DELETE /v2/pods/{id}"| V2PodId
    Client -->|"GET /v2/catalog/gpus?..."| V2Catalog["api.runpod.io/v2/catalog/gpus"]
    Client -.->|"opt-in RUNPOD_API_MODE=graphql"| GQL["api.runpod.io/graphql"]
```

## Exact File Paths & Configuration Flags

- **Primary implementation:** `scripts/cloud_pod.py`
- **Unit tests:** `tests/test_cloud_pod.py`
- **Documentation:** `docs/infrastructure.md`, `docs/feature-matrix.md` (`OPS-4`), `docs/test-plan.md` (`OPS-4`)
- **Environment variables & CLI flags:**
  - `RUNPOD_API_MODE`: defaults to `"rest"` (previously `"graphql"`); accepts `"rest"`, `"graphql"`, `"sdk"`.
  - `RUNPOD_API_BASE_URL`: defaults to `"https://api.runpod.io"`. Trailing `/v2` or `/v1` suffixes are stripped when composing `v2/...` paths so `https://api.runpod.io/v2` and `https://api.runpod.io` both resolve cleanly to `https://api.runpod.io/v2/...`. If set to retired `https://rest.runpod.io` (with or without `/v1`), REST v2 normalizes the base URL to `https://api.runpod.io`.
  - `cloud_pod.py launch --max-runtime-hours <H>`: in addition to tracking `max_runtime_seconds` in `LifecycleTracker` and propagating into `--wrap-command`, computes a UTC RFC 3339 `stopAt` timestamp (`datetime.now(timezone.utc) + timedelta(hours=H)`, formatted `YYYY-MM-DDTHH:MM:SSZ`) and passes `stop_at` to `RunPodClient.create_pod()`.
  - `cloud_pod.py prices [--filter <str>] [--gpu-count <N>] [--cloud-type ALL|COMMUNITY|SECURE] [--in-stock] [--json]`: queries `GET /v2/catalog/gpus` in `rest` mode.

## Endpoint Mapping & Payload Contracts

### 1. `execute_rest(path, method="GET", body=None, params=None)`
- Strips leading `/` from `path` and joins against normalized `rest_base_url`.
- When `params` is provided, filters out `None` entries and encodes query parameters via `urllib.parse.urlencode(clean_params)` appended to `path` before invoking `self.transport` or `urllib.request.urlopen`. Encoding into `path` preserves backward compatibility with existing test transports accepting `(mode, path=..., method=..., body=...)`.
- Sends `Authorization: Bearer <api_key>`, `Content-Type: application/json`, and `User-Agent: gorgon-cloud-pod/1.0`.
- Handles empty `204 No Content` / empty-body responses by returning `{}`.

### 2. `POST /v2/pods` (`RunPodClient.create_pod`)
- **Strict pre-flight validation** (raises `ValueError` before any HTTP call):
  - `name`, `image_name`, `gpu_type_id`: non-empty strings after `.strip()`.
  - `gpu_count`: non-bool `int >= 1`.
  - `cloud_type`: one of `("ALL", "COMMUNITY", "SECURE")`.
  - `volume_in_gb`: non-bool `int >= 0`.
  - `container_disk_in_gb`: non-bool `int >= 1`.
  - `stop_at` (optional `str | None`): validated RFC 3339 timestamp with explicit timezone (`Z` or `±HH:MM`, parsed via `datetime.fromisoformat`); rejects naive timestamps or unparseable strings.
- **REST v2 payload fields:**
  - `name`, `imageName`, `gpuTypeId`, `gpuCount`, `cloudType`, `volumeInGb`, `containerDiskInGb`, `ports`, `env` (`dict[str, str]`, with `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` auto-injected when `gpu_count > 1`).
  - `volumeMountPath: "/workspace"` only when `volume_in_gb > 0`.
  - `networkVolumeId` only when non-empty after `.strip()`.
  - `args`: `list[str]` derived from `docker_args` (via `shlex.split(docker_args)` when `str`, or validated `list[str]` directly) — never empty/unset unless supplied.
  - `stopAt`: RFC 3339 UTC timestamp string when `stop_at` is provided.

### 3. `GET /v2/pods` & `GET /v2/pods/{id}` (`get_pods`, `get_pod`)
- **`get_pods()` cursor pagination:**
  - Requests `GET v2/pods` (with `cursor=<token>` on subsequent pages).
  - Extracts pod items from `res["pods"]` (falling back to `res["data"]` or bare `list`).
  - Reads `next_cursor = (res.get("pagination") or {}).get("nextCursor")`.
  - Loops while `next_cursor` is a non-empty string not previously seen (cycle guard) and page count `< 100` (runaway guard).
- **`get_pod(pod_id)`:**
  - Requests `GET v2/pods/{pod_id}`, unwrapping `res.get("pod", res)` when wrapped.
  - Returns `None` on HTTP 404.
- **Status & field normalization:**
  - Helper `_pod_status(pod)` reads `pod.get("status") or pod.get("desiredStatus") or ""` (uppercased) so `find_active_pod_by_name`, `verify_pod_terminated`, `watch_pod`, `list`, `status`, and `launch` handle both REST v2 `status` and legacy GraphQL `desiredStatus` seamlessly.
  - Helper `_pod_gpu_name(pod)` falls back cleanly across `machine.gpuDisplayName`, `gpu.displayName`, `gpuDisplayName`, and `gpuTypeId`.

### 4. `POST /v2/pods/{id}/action` & `DELETE /v2/pods/{id}`
- `pod_action(pod_id: str, action: str) -> dict[str, Any]`:
  - Validates `action in ("start", "stop", "restart", "terminate")` (raises `ValueError` otherwise).
  - In `rest` mode: calls `POST v2/pods/{pod_id}/action` with `body={"action": action}`.
- `start_pod(pod_id)` / `restart_pod(pod_id)` delegate to `pod_action(..., "start")` / `pod_action(..., "restart")`.
- `stop_pod(pod_id)` in `rest` mode delegates to `pod_action(pod_id, "stop")` (`POST v2/pods/{pod_id}/action` with `{"action": "stop"}`).
- `terminate_pod(pod_id)` in `rest` mode calls `DELETE v2/pods/{pod_id}` (returning `{"id": pod_id, "status": "TERMINATED"}` if the response body is empty).
- In `build_self_terminating_command()`, the inline Python fallback when `runpodctl` is absent or fails uses REST API v2 (`DELETE https://api.runpod.io/v2/pods/{pod_id}` and `GET https://api.runpod.io/v2/pods/{pod_id}` checking `status`/`desiredStatus` with `Authorization: Bearer <RUNPOD_API_KEY>`).

### 5. `GET /v2/catalog/gpus` (`get_gpu_prices`)
- In `api_mode == "rest"`:
  - Issues `GET v2/catalog/gpus` with validated query parameters (e.g., `gpuCount`, plus `cloudType` when `cloud_type != "ALL"`, and stock filter param verified against live v2 API when credentials are present; also applies client-side `gpu_filter` and `in_stock_only` filtering so behavior is deterministic regardless of server-side filter strictness).
  - Follows `pagination.nextCursor` if present.
  - Normalizes v2 GPU catalog entries into canonical fields (`id`, `displayName`, `memoryInGb`, `communityPrice`, `securePrice`, `communitySpotPrice`, `secureSpotPrice`, `communityLowest`, `secureLowest`) so `cloud_pod.py prices` and `select_in_stock_candidate()` work identically across `rest` and `graphql` modes.
- In `api_mode in ("graphql", "sdk")`: retains existing GraphQL `gpuTypes` query.

## Verification Strategy

1. **Hermetic unit tests:** `.venv/bin/python -m pytest tests/test_cloud_pod.py -q` covering every REST v2 endpoint, schema validation error path, cursor pagination + cycle guard, `status` normalization, `args` & `stopAt` serialization, `POST /v2/pods/{id}/action`, `DELETE /v2/pods/{id}`, `GET /v2/catalog/gpus` normalization, in-pod REST v2 self-termination script syntax, and legacy GraphQL/SDK fallback parity.
2. **Import guard:** `.venv/bin/python -m pytest tests/test_import_guard.py -q`.
3. **Live read-only verification (when `RUNPOD_API_KEY` is configured locally):**
   - `.venv/bin/python scripts/cloud_pod.py list`
   - `.venv/bin/python scripts/cloud_pod.py prices --filter H100`
   - Confirm zero errors, live v2 query-parameter acceptance, and accurate formatted output without creating or mutating any pods.
