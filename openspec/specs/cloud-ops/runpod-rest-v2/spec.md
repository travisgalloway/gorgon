## Purpose
Define the RunPod REST API v2 transport, pod lifecycle endpoints, server-side auto-stop (`stopAt`), and GPU catalog pricing/stock normalization for `scripts/cloud_pod.py`.

## Requirements

### Requirement: RunPod REST API v2 default transport and base URL normalization
`RunPodClient` and `scripts/cloud_pod.py` MUST default to `api_mode="rest"` targeting RunPod REST API v2 (`https://api.runpod.io/v2`) with `Authorization: Bearer <RUNPOD_API_KEY>` headers, while continuing to support explicit `RUNPOD_API_MODE=graphql` and `RUNPOD_API_MODE=sdk` opt-in fallbacks.

#### Scenario: Default client mode targets REST API v2
- **WHEN** `RunPodClient(api_key="rk_test")` is instantiated without an explicit `api_mode` or `scripts/cloud_pod.py` runs without `RUNPOD_API_MODE` set
- **THEN** `client.api_mode` defaults to `"rest"` and requests target `https://api.runpod.io/v2/...` with `Authorization: Bearer rk_test`

#### Scenario: Base URL with trailing `/v2` or retired `rest.runpod.io` host normalizes cleanly
- **WHEN** `RunPodClient` is configured with `api_url="https://api.runpod.io/v2"` or `api_url="https://rest.runpod.io"`
- **THEN** REST v2 requests resolve to `https://api.runpod.io/v2/...` without double `/v2/v2` prefixes or calls to the retired `rest.runpod.io/v1` endpoint

### Requirement: Pod creation via `POST /v2/pods` with strict schema validation, `args`, and server-side `stopAt`
`RunPodClient.create_pod()` in REST mode MUST validate request parameters before network dispatch, submit `POST /v2/pods` with `args` (list of strings) when a container command is supplied, and optionally include a validated RFC 3339 UTC `stopAt` timestamp. When `scripts/cloud_pod.py launch` is invoked with `--max-runtime-hours`, it MUST compute and forward `stopAt` to `create_pod()`.

#### Scenario: Launching a pod with `--max-runtime-hours` populates server-side `stopAt`
- **WHEN** `scripts/cloud_pod.py launch --template a40 --name gorgon-v2 --max-runtime-hours 2.5 --no-wait` runs in default REST v2 mode
- **THEN** `POST /v2/pods` includes a valid RFC 3339 UTC `stopAt` timestamp approximately 2.5 hours in the future alongside `gpuTypeId`, `gpuCount`, `imageName`, and `env`

#### Scenario: Wrapped in-pod command serializes to REST v2 `args` list
- **WHEN** `create_pod()` is called in REST v2 mode with `docker_args="bash -c 'echo hello'"`
- **THEN** the `POST /v2/pods` JSON body sends `"args": ["bash", "-c", "echo hello"]` instead of legacy `dockerArgs`

#### Scenario: Invalid pod creation schema or malformed `stopAt` fails fast
- **WHEN** `create_pod()` receives `gpu_count <= 0`, an unsupported `cloud_type`, a negative `volume_in_gb`, an empty `image_name`, or a non-RFC-3339/naive `stop_at` string
- **THEN** `create_pod()` raises `ValueError` without issuing an HTTP request

### Requirement: Pod listing and status lookup via `GET /v2/pods` and `GET /v2/pods/{id}`
`RunPodClient.get_pods()` MUST query `GET /v2/pods` and follow `pagination.nextCursor` until exhausted (with cycle and page-cap guards). `RunPodClient.get_pod(pod_id)` MUST query `GET /v2/pods/{id}` and return `None` on HTTP 404. All pod status consumers (`list`, `status`, `watch`, `launch`, `find_active_pod_by_name`, `verify_pod_terminated`) MUST read REST v2 `status` as well as legacy `desiredStatus`.

#### Scenario: Cursor-paginated `GET /v2/pods` aggregates all pages
- **WHEN** `GET /v2/pods` returns page 1 with `{"pods": [pod_1], "pagination": {"nextCursor": "cur-2"}}` and page 2 (`GET /v2/pods?cursor=cur-2`) returns `{"pods": [pod_2], "pagination": {"nextCursor": null}}`
- **THEN** `client.get_pods()` returns `[pod_1, pod_2]` in order

#### Scenario: REST v2 `status` field drives lifecycle checks and CLI output
- **WHEN** `GET /v2/pods/{id}` returns `{"id": "pod-1", "name": "run-1", "status": "RUNNING", "costPerHr": 0.40}` without a `desiredStatus` key
- **THEN** `find_active_pod_by_name()`, `watch_pod()`, `verify_pod_terminated()`, and `cloud_pod.py status` recognize the pod status as `RUNNING`

#### Scenario: `GET /v2/pods/{id}` returns `None` for HTTP 404
- **WHEN** `GET /v2/pods/missing-id` fails with HTTP 404
- **THEN** `client.get_pod("missing-id")` returns `None`

### Requirement: Pod lifecycle actions via `POST /v2/pods/{id}/action` and `DELETE /v2/pods/{id}`
`RunPodClient` in REST mode MUST support lifecycle transitions via `POST /v2/pods/{id}/action` for `start`, `stop`, `restart`, and `terminate`, and pod deletion via `DELETE /v2/pods/{id}`. The in-pod self-termination fallback in `build_self_terminating_command()` MUST target REST API v2.

#### Scenario: Stopping and terminating a pod use REST API v2 endpoints
- **WHEN** `client.stop_pod("pod-1")` and `client.terminate_pod("pod-1")` are called in REST mode
- **THEN** `stop_pod` issues `POST /v2/pods/pod-1/action` with `{"action": "stop"}` and `terminate_pod` issues `DELETE /v2/pods/pod-1`

#### Scenario: `pod_action` validates allowed actions and dispatches `start` and `restart`
- **WHEN** `client.pod_action("pod-1", "restart")` is called
- **THEN** it issues `POST /v2/pods/pod-1/action` with `{"action": "restart"}`
- **AND** calling `client.pod_action("pod-1", "invalid")` raises `ValueError` without making a network request

### Requirement: Live GPU pricing and stock catalog via `GET /v2/catalog/gpus`
`RunPodClient.get_gpu_prices()` in REST mode MUST query `GET /v2/catalog/gpus` with query parameters for GPU count, cloud tier, and stock filtering, normalize v2 catalog entries into canonical pricing and stock fields, and support `cloud_pod.py prices` and `select_in_stock_candidate()`.

#### Scenario: Querying filtered in-stock GPUs over REST API v2
- **WHEN** `client.get_gpu_prices(gpu_filter="H100", gpu_count=4, cloud_type="COMMUNITY", in_stock_only=True)` runs in REST mode
- **THEN** the client queries `GET /v2/catalog/gpus`, normalizes the returned GPU entries, filters case-insensitively to matching in-stock GPUs, and sorts ascending by hourly rate
