## Purpose

Provide a portable, provider-agnostic remote GPU compute abstraction (`src/ops/cloud/`) supporting RunPod, Shadeform, Vast.ai, SkyPilot, and Google Colab with normalized pricing, lifecycle tracking, self-termination hooks, and pretraining planner integration.

## Requirements

### Requirement: Portable multi-provider compute abstraction and normalized models
The system MUST expose a portable compute provider package in `src/ops/cloud/` above `src/model/interface.py` with zero `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` imports, with every module registered in `tests/test_import_guard.py::PORTABLE_MODULES`. It MUST define normalized models (`GpuOffer`, `InstanceSpec`, `InstanceInfo`, `ProviderCapabilities`) and a `ComputeProvider` protocol covering pricing, instance lifecycle, active-name lookup, and self-termination hook generation.

#### Scenario: Importing all `src/ops/cloud/` modules preserves hardware seam isolation
- **WHEN** `tests/test_import_guard.py` imports every module in `PORTABLE_MODULES` in a fresh Python interpreter
- **THEN** all `src/ops/cloud/` modules import cleanly without loading `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton`

#### Scenario: Provider capabilities and models normalize cross-cloud metadata
- **WHEN** any concrete provider returns offers from `list_prices(...)` or instances from `list_instances(...)` / `get_instance(...)`
- **THEN** offers are returned as `GpuOffer` records with provider name, GPU model/type, GPU count, hourly rate, cloud tier, and stock availability
- **AND** instances are returned as `InstanceInfo` records with `provider`, `instance_id`, `name`, normalized uppercase `status`, `gpu`, `gpu_count`, `cost_per_hr`, `uptime_seconds`, and optional SSH connection info

### Requirement: RunPod provider adapter preserves REST v2 and backwards compatibility
The system MUST provide a `RunPodProvider` implementing `ComputeProvider` backed by `RUNPOD_API_KEY` and RunPod REST API v2 (`https://api.runpod.io/v2`) with Community and Secure cloud selection and a self-termination hook using `runpodctl` with REST v2 `DELETE /v2/pods/{id}` fallback.

#### Scenario: RunPodProvider lists prices and provisions instances via REST v2
- **WHEN** `RunPodProvider` executes `list_prices(gpu_filter="H100", gpu_count=4, cloud_type="COMMUNITY", in_stock_only=True)` or `create_instance(spec)`
- **THEN** it queries RunPod REST v2 (`GET /v2/catalog/gpus` or `POST /v2/pods`) with `Authorization: Bearer <RUNPOD_API_KEY>` and returns normalized `GpuOffer` or `InstanceInfo` records

#### Scenario: RunPodProvider generates RunPod self-termination shell hook
- **WHEN** `RunPodProvider.build_self_terminate_hook(verify_terminated=True)` is called
- **THEN** the returned shell snippet attempts `runpodctl pod delete "$RUNPOD_POD_ID"` (or `runpodctl remove pod`) and falls back to RunPod REST v2 `DELETE /v2/pods/{id}` with optional `GET /v2/pods/{id}` verification

### Requirement: Shadeform provider adapter over Shadeform REST v1
The system MUST provide a `ShadeformProvider` implementing `ComputeProvider` backed by `SHADEFORM_API_KEY` targeting `https://api.shadeform.ai/v1` with `X-API-KEY` authentication. It MUST query `GET /instances/types` for normalized offers, provision via `POST /instances/create`, inspect via `GET /instances/{id}/info` and `GET /instances`, terminate via `POST /instances/{id}/delete`, and emit an in-pod self-termination hook targeting `POST https://api.shadeform.ai/v1/instances/{id}/delete`.

#### Scenario: ShadeformProvider queries offers and provisions an instance
- **WHEN** `ShadeformProvider` executes `list_prices(gpu_filter="H100", gpu_count=1, in_stock_only=True)` and `create_instance(spec)`
- **THEN** it sends `GET https://api.shadeform.ai/v1/instances/types` and `POST https://api.shadeform.ai/v1/instances/create` with `X-API-KEY` header
- **AND** normalizes availability, hourly pricing (cents-per-hour or dollars-per-hour), and instance metadata into `GpuOffer` and `InstanceInfo`

#### Scenario: ShadeformProvider terminates and builds in-pod self-termination hook
- **WHEN** `ShadeformProvider.terminate_instance(instance_id)` or `build_self_terminate_hook()` is called
- **THEN** `terminate_instance` issues `POST https://api.shadeform.ai/v1/instances/{instance_id}/delete`
- **AND** the self-termination hook invokes `POST https://api.shadeform.ai/v1/instances/${SHADEFORM_INSTANCE_ID}/delete` using `SHADEFORM_API_KEY`

### Requirement: Vast.ai provider adapter over Vast REST v0
The system MUST provide a `VastProvider` implementing `ComputeProvider` backed by `VAST_API_KEY` targeting `https://console.vast.ai/api/v0` with `Authorization: Bearer <VAST_API_KEY>` authentication. It MUST search offers via `GET /bundles/?q=...`, accept offers via `PUT /asks/{offer_id}/`, list/inspect instances via `GET /instances/`, terminate via `DELETE /instances/{id}/`, and emit an in-pod self-termination hook targeting `DELETE https://console.vast.ai/api/v0/instances/{id}/`.

#### Scenario: VastProvider searches bundles and provisions from a matching offer
- **WHEN** `VastProvider` executes `list_prices(gpu_filter="RTX 4090", gpu_count=1, in_stock_only=True)` and `create_instance(spec)`
- **THEN** it queries `GET https://console.vast.ai/api/v0/bundles/?q=...` with JSON-encoded filter criteria and creates the instance via `PUT https://console.vast.ai/api/v0/asks/{offer_id}/`

#### Scenario: VastProvider lists, terminates, and builds self-termination hook
- **WHEN** `VastProvider.list_instances()`, `VastProvider.terminate_instance(instance_id)`, or `VastProvider.build_self_terminate_hook()` is called
- **THEN** `list_instances` queries `GET /instances/`, `terminate_instance` sends `DELETE /instances/{instance_id}/`, and the self-termination hook deletes `${VAST_CONTAINERLABEL:-${CONTAINER_ID:-}}` via `DELETE https://console.vast.ai/api/v0/instances/{id}/`

### Requirement: Optional SkyPilot Managed Jobs CLI adapter
The system MUST provide a `SkyPilotProvider` implementing `ComputeProvider` as an optional CLI adapter wrapping `sky jobs launch`, `sky status`, and `sky jobs cancel` for `deploy/skypilot/*.yaml` recipes without requiring `skypilot` to be installed for other providers.

#### Scenario: SkyPilotProvider dispatches `sky` CLI commands for Managed Jobs
- **WHEN** `SkyPilotProvider` executes `create_instance(spec)`, `list_instances()`, or `terminate_instance(job_id)` with `sky` available on `PATH`
- **THEN** it invokes `sky jobs launch`, `sky status` (or `sky jobs queue`), and `sky jobs cancel` with structured argument lists (no shell injection) and parses job status into `InstanceInfo`

#### Scenario: Missing `sky` CLI fails with actionable error
- **WHEN** `SkyPilotProvider` is invoked in an environment where the `sky` executable is not installed
- **THEN** it raises a clear `RuntimeError` explaining how to install SkyPilot or choose an API provider

### Requirement: Google Colab bootstrap generator and fail-fast capability guardrails
The system MUST provide a `ColabProvider` declaring `supports_api_provision=False`, `supports_multi_gpu=False`, `supports_docker=False`, `supports_self_terminate=False`, and `max_session_hours=24`, plus `scripts/cloud_pod.py colab-bootstrap` to generate a reproducible `.ipynb` notebook or shell script with R2 sync and resume steps. Both MUST fail fast on `gpu_count > 1`, `config/gorgon-0.1.0.yaml` full pretraining, or Docker-sandbox RLVR.

#### Scenario: Generating a Colab bootstrap notebook for a supported single-GPU experiment
- **WHEN** an operator runs `scripts/cloud_pod.py colab-bootstrap --config config/code-small-poc.yaml --out runs/colab/poc.ipynb`
- **THEN** the command writes a valid JSON `.ipynb` notebook (or shell script when `--format sh`) containing repository setup, R2 credential placeholders (zero hardcoded secrets), and checkpoint resume commands

#### Scenario: Colab rejects unsupported workloads and API provisioning calls
- **WHEN** `ColabProvider` or `scripts/cloud_pod.py colab-bootstrap` is invoked with `gpu_count > 1`, `--config config/gorgon-0.1.0.yaml`, or `--workload rlvr` (Docker-sandbox RLVR), OR `ColabProvider.create_instance(...)` is called directly
- **THEN** it fails fast with a descriptive validation error explaining Colab's single-GPU, non-Docker, 24h session constraints and does not emit a broken notebook or attempt API provisioning

### Requirement: Provider-agnostic self-termination command wrapper
`build_self_terminating_command()` in `scripts/cloud_pod.py` MUST delegate instance teardown to `provider.build_self_terminate_hook(...)` (defaulting to `RunPodProvider` when `provider` is omitted) while preserving the existing EXIT/TERM/INT trap, atomic R2 checkpoint flush, file/process heartbeat modes, and hard wall-clock runtime cap.

#### Scenario: Self-terminating command delegates teardown to the selected provider
- **WHEN** `build_self_terminating_command("python train.py", provider=ShadeformProvider(...))` or `build_self_terminating_command("python train.py", provider=VastProvider(...))` is called
- **THEN** the generated bash script preserves `_gorgon_flush_r2`, EXIT/TERM/INT traps, and watchdog loops while embedding the selected provider's teardown hook instead of RunPod-specific calls

#### Scenario: Calling `build_self_terminating_command` without `provider` preserves RunPod behavior
- **WHEN** existing callers invoke `build_self_terminating_command("python train.py")` without a `provider` argument
- **THEN** the generated bash script emits the RunPod `runpodctl` + REST v2 `DELETE /v2/pods/{id}` teardown hook identically to prior behavior

### Requirement: Provider-aware lifecycle tracker with legacy migration
`LifecycleTracker` (`runs/cloud_pod_tracker.json`) MUST store a `"provider"` field (and `"instance_id"` alias matching `"pod_id"`) on every tracked record. When loading legacy tracker files whose records omit `"provider"`, `LifecycleTracker` MUST migrate them cleanly in memory and on save to `"provider": "runpod"` without data loss.

#### Scenario: Legacy tracker JSON migrates cleanly to `"runpod"`
- **WHEN** `LifecycleTracker` loads an existing `cloud_pod_tracker.json` containing records without a `"provider"` key
- **THEN** each loaded record has `record["provider"] == "runpod"` and preserves all existing budget, runtime, heartbeat, and status fields

#### Scenario: Tracking a non-RunPod instance persists its provider name
- **WHEN** `tracker.track_pod(pod_id="sf-123", provider="shadeform", ...)` is called and saved
- **THEN** the persisted JSON record stores `"provider": "shadeform"`, `"pod_id": "sf-123"`, and `"instance_id": "sf-123"`

### Requirement: Cross-provider pricing lookup and ordered provider fallback
`scripts/cloud_pod.py prices --provider all` MUST aggregate live GPU offers across all configured API providers (RunPod, Shadeform, Vast) sorted ascending by hourly rate, skipping unconfigured providers whose API keys are absent without failing. `scripts/cloud_pod.py launch --fallback-providers <csv>` MUST try providers in the specified order (combined with any `--fallback-templates`) until an in-stock offer is provisioned, failing fast with a summary of tried providers if none succeed.

#### Scenario: `prices --provider all` skips unconfigured providers gracefully
- **WHEN** only `RUNPOD_API_KEY` and `VAST_API_KEY` are set (and `SHADEFORM_API_KEY` is unset) and an operator runs `scripts/cloud_pod.py prices --provider all --filter H100`
- **THEN** the command queries RunPod and Vast, skips Shadeform with a non-fatal notice, and outputs a combined price-sorted table (or JSON array) tagged with each offer's `provider`

#### Scenario: `launch --fallback-providers` fails over when the primary provider is out of stock
- **WHEN** `scripts/cloud_pod.py launch --template h100-sxm --fallback-providers runpod,shadeform,vast` runs and RunPod has no stock for the requested GPU while Shadeform has stock
- **THEN** the launcher logs the RunPod miss, provisions on Shadeform, and records `"provider": "shadeform"` in `LifecycleTracker`

### Requirement: Backwards-compatible CLI and MVP pretraining planner provider integration
`scripts/cloud_pod.py` MUST remain backwards-compatible by defaulting `--provider` to `"runpod"` across `prices`, `launch`, `list`, `status`, `watch`, `stop`, and `terminate` (auto-resolving tracked providers when omitted). `MVPPretrainPlan` and `scripts/mvp_pretrain.py plan` MUST accept `--provider`, forward non-default providers to `cloud_pod.py launch`, and reject `--provider colab` for multi-GPU 30B/MVP pretraining with exit code `2`.

#### Scenario: Existing `cloud_pod.py` invocations without `--provider` default to RunPod
- **WHEN** `scripts/cloud_pod.py launch --template a40 --name test-pod` or `scripts/cloud_pod.py prices --filter A40` is run without `--provider`
- **THEN** it selects `runpod` and executes identically to pre-change behavior

#### Scenario: `mvp_pretrain.py plan` rejects `--provider colab` with exit code 2
- **WHEN** `scripts/mvp_pretrain.py plan --config config/gorgon-0.1.0.yaml --template 4x-a100-sxm4 --total-tokens 30000000000 --provider colab` is executed
- **THEN** `validate_plan` raises `ValueError` citing Colab's single-GPU/non-30B constraint and `scripts/mvp_pretrain.py` exits with code `2`

#### Scenario: `mvp_pretrain.py plan` emits provider-aware launch command for Shadeform or Vast
- **WHEN** `scripts/mvp_pretrain.py plan --config config/gorgon-0.1.0.yaml --template 4x-h100-sxm --total-tokens 30000000000 --provider shadeform` is executed
- **THEN** the generated `cloud_pod.py launch` command includes `--provider shadeform` alongside the template, GPU count, and pod name

### Requirement: Multi-provider environment and infrastructure documentation
`.env.example` MUST document `VAST_API_KEY` and `SHADEFORM_API_KEY` with placeholder values (zero real secrets), and `docs/infrastructure.md` MUST document provider selection (`--provider`), cross-provider pricing (`prices --provider all`), provider fallback (`--fallback-providers`), SkyPilot CLI adapter usage, and Google Colab bootstrap limitations.

#### Scenario: Operator configures non-RunPod API keys from `.env.example`
- **WHEN** an operator inspects `.env.example` and `docs/infrastructure.md`
- **THEN** `.env.example` includes `SHADEFORM_API_KEY` and `VAST_API_KEY` placeholders alongside `RUNPOD_API_KEY`, and `docs/infrastructure.md` documents exact CLI commands and capability limits for all five providers
