# Proposal

## Why

Gorgon's cloud GPU orchestration (`scripts/cloud_pod.py` and `src/train/mvp_pretrain.py`) is currently coupled directly to RunPod's API, lifecycle tracker schema, and in-pod teardown commands. When RunPod GPU inventory is out of stock or priced uncompetitively—or when an operator wants to use Shadeform, Vast.ai, SkyPilot Managed Jobs, or Google Colab Pro/Pro+ for lightweight single-GPU experiments—there is no portable provider abstraction to compare prices, fail over across clouds, or enforce capability guardrails before launching billable workloads (GitHub issue `#614`).

## What Changes

- **Portable cloud compute provider package (`src/ops/cloud/`)**: Introduce a hardware-seam-compliant provider package (zero `torch`/`mlx`/`bitsandbytes`/`fla`/`triton` imports; every new module registered in `tests/test_import_guard.py::PORTABLE_MODULES`) defining:
  - Normalized dataclasses: `GpuOffer`, `InstanceSpec`, `InstanceInfo`, and `ProviderCapabilities` (`supports_multi_gpu`, `supports_docker`, `supports_api_provision`, `supports_self_terminate`, `max_session_hours`).
  - `ComputeProvider` protocol: `list_prices(...)`, `find_active_by_name(...)`, `create_instance(...)`, `get_instance(...)`, `list_instances(...)`, `stop_instance(...)`, `terminate_instance(...)`, and `build_self_terminate_hook(...)`.
  - Provider registry / factory (`get_provider(...)`, `list_configured_providers(...)`) resolving providers by name (`runpod`, `shadeform`, `vast`, `skypilot`, `colab`).
- **Five concrete provider implementations**:
  - `RunPodProvider`: wraps RunPod REST API v2 (`#587`, `RUNPOD_API_KEY`, Community/Secure cloud selection, and `runpodctl` + REST v2 `DELETE /v2/pods/{id}` self-termination hook) while preserving existing `RunPodClient` compatibility.
  - `ShadeformProvider`: targets `https://api.shadeform.ai/v1` (`SHADEFORM_API_KEY`: `GET /instances/types`, `POST /instances/create`, `GET /instances/{id}/info`, `POST /instances/{id}/delete`, and in-pod self-termination hook).
  - `VastProvider`: targets `https://console.vast.ai/api/v0` (`VAST_API_KEY`: `GET /bundles/?q=...`, `PUT /asks/{offer_id}/`, `GET /instances/`, `DELETE /instances/{id}/`, and in-pod self-termination hook).
  - `SkyPilotProvider`: optional CLI adapter wrapping `sky jobs launch`, `sky status`, and `sky jobs cancel` for `deploy/skypilot/*.yaml` recipes.
  - `ColabProvider`: bootstrap and notebook generator (`supports_api_provision=False`, `supports_multi_gpu=False`, `supports_docker=False`, `supports_self_terminate=False`, `max_session_hours=24`) with fail-fast guards rejecting `gpu_count > 1`, `config/gorgon-0.1.0.yaml` full pretraining, and Docker-sandbox RLVR.
- **Provider-agnostic self-termination, lifecycle tracking, and multi-provider routing**:
  - Decouple `build_self_terminating_command()` in `scripts/cloud_pod.py` so teardown delegates to `provider.build_self_terminate_hook(...)` (defaulting to RunPod for backwards compatibility).
  - Extend `LifecycleTracker` (`runs/cloud_pod_tracker.json`) to store `provider` alongside `pod_id`/`instance_id`, migrating legacy entries without a `provider` field cleanly to `"runpod"`.
  - Support cross-provider pricing comparison (`prices --provider all`) that gracefully skips unconfigured providers whose API keys are absent.
  - Support ordered provider/template fallback (`launch --fallback-providers runpod,shadeform,vast`).
- **CLI and pretraining planner integration**:
  - Preserve 100% backwards compatibility in `scripts/cloud_pod.py` (default `--provider runpod`; all existing subcommands, flags, and RunPod behaviors unchanged).
  - Add `--provider` to `scripts/cloud_pod.py` (`prices`, `launch`, `list`, `status`, `watch`, `stop`, `terminate`) and add the `colab-bootstrap` subcommand.
  - Wire `--provider` into `src/train/mvp_pretrain.py::MVPPretrainPlan` and `scripts/mvp_pretrain.py plan`, rejecting `colab` for multi-GPU 30B/MVP pretraining with exit code `2`.
  - Document `VAST_API_KEY` and `SHADEFORM_API_KEY` in `.env.example` and update `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

### Scope & Non-Goals

- **In scope (`#614`)**: Portable `src/ops/cloud/` provider abstraction and models; `RunPodProvider`, `ShadeformProvider`, `VastProvider`, `SkyPilotProvider`, and `ColabProvider`; provider-agnostic self-termination hook delegation; provider-aware `LifecycleTracker` with legacy migration; `scripts/cloud_pod.py` `--provider`, `--fallback-providers`, `prices --provider all`, and `colab-bootstrap`; `MVPPretrainPlan` / `scripts/mvp_pretrain.py plan` `--provider` validation; unit tests with mocked HTTP/CLI transports; `.env.example` and `docs/infrastructure.md` updates.
- **Non-goals**: Live billable cloud provisioning in CI or unit tests; removing or breaking `RunPodClient` GraphQL/SDK fallbacks (`#587`); modifying training kernels, R2 storage schemas, or the Rust harness; implementing browser automation or unofficial API provisioning for Google Colab; adding third-party provider SDKs as mandatory runtime dependencies (use stdlib `urllib.request` / `subprocess` to keep portable installs lightweight).

## Capabilities

### New Capabilities

- `cloud-ops/multi-provider-compute`: Portable multi-provider GPU compute abstraction (`ComputeProvider`, normalized offer/instance/capability models, RunPod/Shadeform/Vast/SkyPilot/Colab adapters, provider-agnostic self-termination and lifecycle tracking, cross-provider pricing and fallback launch, Colab bootstrap guardrails, and MVP pretraining planner provider validation).

### Modified Capabilities

<!-- None: existing `cloud-ops/runpod-provisioning`, `cloud-ops/runpod-rest-v2`, and `cloud-ops/skypilot-spot-failover` requirements remain 100% backwards-compatible. -->

## Impact

- **New package**: `src/ops/__init__.py`, `src/ops/cloud/` (`__init__.py`, `models.py`, `protocol.py`, `http.py`, `registry.py`, `runpod.py`, `shadeform.py`, `vast.py`, `skypilot.py`, `colab.py`).
- **Modified scripts & training planner**: `scripts/cloud_pod.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`.
- **Tests & seam guard**: `tests/test_import_guard.py`, `tests/test_cloud_providers.py` (or extended `tests/test_cloud_pod.py` + `tests/test_mvp_pretrain.py`).
- **Configuration & docs**: `.env.example`, `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Dependencies**: Zero new mandatory Python dependencies (HTTP adapters use `urllib.request`; `SkyPilotProvider` invokes the optional `sky` CLI via `subprocess`).
