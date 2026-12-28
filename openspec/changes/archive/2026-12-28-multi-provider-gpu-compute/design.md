# Design

## Context

Gorgon's cloud GPU provisioning currently lives in a monolithic `scripts/cloud_pod.py` (2,507 lines) coupled to `RunPodClient`, RunPod's `cloud_pod_tracker.json` record format, and RunPod-specific teardown commands inside `build_self_terminating_command()`. `src/train/mvp_pretrain.py` and `scripts/mvp_pretrain.py` also emit RunPod-only `scripts/cloud_pod.py launch` commands. See `proposal.md` for motivation and scope (`#614`).

Hard architectural constraints from `AGENTS.md` and `openspec/config.yaml`:
- **Single hardware seam**: All portable Python modules above `src/model/interface.py` MUST NEVER import `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton`, and MUST be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Zero mandatory third-party cloud SDKs**: HTTP providers MUST use Python stdlib `urllib.request` (matching `RunPodClient`), and `SkyPilotProvider` MUST wrap the optional `sky` CLI via `subprocess.run`.
- **100% backwards compatibility**: Existing `scripts/cloud_pod.py` invocations, `RunPodClient` methods/tests (`tests/test_cloud_pod.py`), and `cloud_pod_tracker.json` files MUST continue working without modification.

## Goals / Non-Goals

**Goals:**
- Define a clean, typed `ComputeProvider` protocol and normalized dataclasses in `src/ops/cloud/`.
- Implement `RunPodProvider`, `ShadeformProvider`, `VastProvider`, `SkyPilotProvider`, and `ColabProvider` behind a unified factory/registry.
- Decouple in-pod self-termination hooks from `build_self_terminating_command()` so every API provider owns its own teardown snippet.
- Upgrade `LifecycleTracker` to track `"provider"` per instance with seamless legacy migration to `"runpod"`.
- Enable cross-provider `prices --provider all`, ordered `--fallback-providers`, `colab-bootstrap`, and `MVPPretrainPlan` `--provider` validation.

**Non-Goals:**
- Rewriting or removing `RunPodClient`'s existing REST v2 / GraphQL / SDK implementation (instead, `RunPodProvider` wraps/delegates to it or shares its core HTTP client cleanly).
- Adding live cloud integration tests that spend money in CI; all verification uses hermetic mocked HTTP/CLI transports.
- Supporting automated API provisioning or multi-GPU distributed training on Google Colab.

## Architecture

```mermaid
flowchart TD
    CLI["scripts/cloud_pod.py\n(prices, launch, list, status, watch, stop, terminate, colab-bootstrap)"]
    MVP["src/train/mvp_pretrain.py\nscripts/mvp_pretrain.py"]
    TRACKER["LifecycleTracker\n(runs/cloud_pod_tracker.json)"]

    subgraph Portable["src/ops/cloud/ (Above Hardware Seam)"]
        REG["registry.py\nget_provider / list_configured_providers"]
        PROTO["protocol.py\nComputeProvider Protocol"]
        MOD["models.py\nGpuOffer, InstanceSpec,\nInstanceInfo, ProviderCapabilities"]
        HTTP["http.py\nStdlib JSON HTTP Helper"]

        RP["runpod.py\nRunPodProvider"]
        SF["shadeform.py\nShadeformProvider"]
        VS["vast.py\nVastProvider"]
        SP["skypilot.py\nSkyPilotProvider"]
        CB["colab.py\nColabProvider"]
    end

    MVP -->|"validates provider capabilities\nemits --provider flag"| CLI
    CLI --> REG
    CLI --> TRACKER
    REG --> RP & SF & VS & SP & CB
    RP & SF & VS & SP & CB -.->|"implements"| PROTO
    PROTO --> MOD
    RP & SF & VS --> HTTP
```

### Module Layout (`src/ops/cloud/`)

| File | Responsibility |
|---|---|
| `src/ops/__init__.py` | Package marker for portable ops utilities. |
| `src/ops/cloud/__init__.py` | Re-exports normalized models, `ComputeProvider`, concrete providers, and registry helpers. |
| `src/ops/cloud/models.py` | Frozen dataclasses: `ProviderCapabilities`, `GpuOffer`, `InstanceSpec`, `InstanceInfo`, plus canonical GPU name normalization helpers (mapping template GPUs like `"NVIDIA H100 80GB HBM3"` to provider-specific IDs/queries). |
| `src/ops/cloud/protocol.py` | `@runtime_checkable class ComputeProvider(Protocol)` defining `name`, `capabilities`, `list_prices`, `find_active_by_name`, `create_instance`, `get_instance`, `list_instances`, `stop_instance`, `terminate_instance`, and `build_self_terminate_hook`. |
| `src/ops/cloud/http.py` | Shared stdlib `urllib.request` JSON transport helper with timeout, bearer/custom header support, HTTP 404 handling, and redacted error messages (never leaking API keys). |
| `src/ops/cloud/runpod.py` | `RunPodProvider` (`RUNPOD_API_KEY`, REST v2 `https://api.runpod.io/v2`, Community/Secure cloud selection, `runpodctl` + REST v2 `DELETE /v2/pods/{id}` self-termination hook). |
| `src/ops/cloud/shadeform.py` | `ShadeformProvider` (`SHADEFORM_API_KEY`, `https://api.shadeform.ai/v1`: `GET /instances/types`, `POST /instances/create`, `GET /instances/{id}/info`, `GET /instances`, `POST /instances/{id}/delete`, in-pod self-termination hook). |
| `src/ops/cloud/vast.py` | `VastProvider` (`VAST_API_KEY`, `https://console.vast.ai/api/v0`: `GET /bundles/?q=...`, `PUT /asks/{offer_id}/`, `GET /instances/`, `DELETE /instances/{id}/`, in-pod self-termination hook). |
| `src/ops/cloud/skypilot.py` | `SkyPilotProvider` wrapping `sky jobs launch`, `sky status` / `sky jobs queue`, and `sky jobs cancel` for `deploy/skypilot/*.yaml` via `subprocess.run` with explicit argv lists. |
| `src/ops/cloud/colab.py` | `ColabProvider` (`supports_api_provision=False`, `supports_multi_gpu=False`, `supports_docker=False`, `supports_self_terminate=False`, `max_session_hours=24.0`), fail-fast workload validator, and `.ipynb` / `.sh` bootstrap generator. |
| `src/ops/cloud/registry.py` | `VALID_PROVIDERS`, `get_provider(name, env=...)`, `list_configured_providers(env=...)`, `get_provider_capabilities(name)` (allowing static capability checks in `mvp_pretrain.py` without requiring API keys). |

## Decisions

### 1. Keep `RunPodClient` intact in `scripts/cloud_pod.py` while backing `RunPodProvider` with clean REST v2 logic
- **Choice**: Implement `RunPodProvider` directly in `src/ops/cloud/runpod.py` targeting RunPod REST v2 (`https://api.runpod.io/v2`) using `src/ops/cloud/http.py`, while retaining `RunPodClient` in `scripts/cloud_pod.py` (and allowing `RunPodProvider` to accept an optional injected client or custom `opener` for tests).
- **Rationale**: `src/ops/cloud/` must be importable as a library package without importing `scripts/cloud_pod.py` (which is a CLI script). Keeping `RunPodClient` intact guarantees 100% compatibility with existing `tests/test_cloud_pod.py` unit tests and callers that import `RunPodClient` directly.
- **Alternative considered**: Moving all of `RunPodClient` (including GraphQL and SDK modes) into `src/ops/cloud/runpod.py`. Rejected because GraphQL/SDK fallbacks are RunPod-legacy concerns best kept isolated in `scripts/cloud_pod.py` while `RunPodProvider` stays clean and REST-v2-native.

### 2. Provider-owned self-termination hooks via `build_self_terminate_hook()`
- **Choice**: Add an optional `provider: ComputeProvider | None = None` parameter to `build_self_terminating_command(...)` in `scripts/cloud_pod.py`. When `provider` is `None`, default to `RunPodProvider.build_self_terminate_hook(...)` so existing callers get identical output. Each provider returns the body of `_gorgon_terminate_pod()` as a bash snippet using only stdlib `python3` (`urllib.request`) or provider CLI (`runpodctl`).
- **Rationale**: Keeps the EXIT/TERM/INT trap, `_gorgon_flush_r2()`, `heartbeat_mode="file"|"process"`, and `max_runtime_seconds` watchdog 100% provider-agnostic while cleanly isolating provider-specific teardown APIs:
  - RunPod: `runpodctl pod delete "$RUNPOD_POD_ID"` + REST v2 `DELETE /v2/pods/{id}` (`RUNPOD_API_KEY`).
  - Shadeform: `POST https://api.shadeform.ai/v1/instances/${SHADEFORM_INSTANCE_ID}/delete` (`SHADEFORM_API_KEY`).
  - Vast.ai: `DELETE https://console.vast.ai/api/v0/instances/${VAST_CONTAINERLABEL:-${CONTAINER_ID:-}}/` (`VAST_API_KEY`).
  - SkyPilot: no-op / log note (SkyPilot Managed Jobs controller manages cluster teardown on job exit).
  - Colab: raises `NotImplementedError` / `ValueError` (`supports_self_terminate=False`).

### 3. Provider-aware `LifecycleTracker` with automatic legacy migration
- **Choice**: Add `provider: str = "runpod"` to `LifecycleTracker.track_pod(...)`, store `"provider"` and `"instance_id"` (equal to `"pod_id"`) in each record, and normalize legacy records missing `"provider"` to `"runpod"` inside `LifecycleTracker._load()`.
- **Rationale**: `status`, `watch`, `stop`, and `terminate` can resolve the instance's provider automatically from `tracker.get_pod(pod_id)` when `--provider` is not explicitly passed, while remaining 100% backwards-compatible with existing `runs/cloud_pod_tracker.json` files.

### 4. Cross-provider pricing (`prices --provider all`) and fallback launch (`--fallback-providers`)
- **Choice**:
  - `prices --provider all` iterates `("runpod", "shadeform", "vast")`, skips any provider whose API key is missing from `env` (printing a stderr notice in table mode, omitting silently in `--json` mode), collects normalized `GpuOffer` objects, and sorts ascending by `hourly_rate_usd`.
  - `launch --fallback-providers runpod,shadeform,vast` evaluates `(provider, candidate_template)` pairs in provider-first order (checking live stock via `provider.list_prices(..., in_stock_only=True)`), skips unconfigured or out-of-stock providers, and provisions on the first available match.
- **Rationale**: Prevents `prices --provider all` from breaking for operators who only hold a `RUNPOD_API_KEY` (or only `SHADEFORM_API_KEY`), and ensures fallback launches never hang on missing keys.

### 5. Static capability validation in `MVPPretrainPlan` and `ColabProvider`
- **Choice**:
  - Add `provider: str = "runpod"` to `MVPPretrainPlan` (`src/train/mvp_pretrain.py`) and `--provider` (`choices=("runpod", "shadeform", "vast", "skypilot", "colab")`, default `"runpod"`) to `scripts/mvp_pretrain.py plan` and `decay-plan`.
  - `validate_plan()` queries `get_provider_capabilities(plan.provider)` (no API key required). If `plan.provider == "colab"` or (`world_size > 1` and `not caps.supports_multi_gpu`), `validate_plan()` raises `ValueError`, which `scripts/mvp_pretrain.py` already maps to exit code `2`.
  - `build_cloud_pod_command()` appends `["--provider", p.provider]` when `p.provider != "runpod"` (keeping default RunPod commands identical to existing golden tests, while explicitly propagating non-default providers).
  - `ColabProvider.validate_workload(gpu_count=..., config_path=..., workload=...)` rejects `gpu_count > 1`, `Path(config_path).name == "gorgon-0.1.0.yaml"` (or any config with `total_tokens >= 30B` full pretraining), and `workload == "rlvr"` (Docker-sandbox RLVR).

### 6. CLI flags & configuration surface
- `scripts/cloud_pod.py`:
  - `--provider {runpod,shadeform,vast,skypilot,colab}` on `launch`, `list`, `status`, `watch`, `stop`, `terminate` (default `runpod`, with tracker lookup fallback on `status`/`watch`/`stop`/`terminate`).
  - `--provider {runpod,shadeform,vast,all}` on `prices` (default `runpod`).
  - `--fallback-providers <csv>` on `launch` (e.g. `runpod,shadeform,vast`).
  - New subcommand `colab-bootstrap` with `--config`, `--gpu-count` (default `1`), `--workload` (`poc|sft|dpo|eval|rlvr`, default `poc`), `--r2-ckpt-uri`, `--format` (`ipynb|sh`, default `ipynb`), and `--out`.
- Environment variables (documented in `.env.example` and `docs/infrastructure.md`):
  - `RUNPOD_API_KEY` (existing)
  - `SHADEFORM_API_KEY` (new)
  - `VAST_API_KEY` (new)

## Risks / Trade-offs

- **[Provider API schema drift]** Shadeform (`/v1/instances/types`) and Vast (`/api/v0/bundles/`) return nested fields that vary across regions/hosts (e.g., Shadeform `hourly_price` in cents vs. Vast `dph_total` in dollars) → Normalize defensively with explicit unit conversion helpers and comprehensive unit tests covering both real-world payload shapes and missing optional fields.
- **[GPU naming mismatch across clouds]** RunPod uses `"NVIDIA H100 80GB HBM3"`, Shadeform uses `"H100"` / `"H100_80GB"`, Vast uses `"H100 SXM"` / `"RTX 4090"` → Centralize a canonical GPU matcher in `src/ops/cloud/models.py` that maps `POD_TEMPLATES` GPU strings to provider-specific filter tokens and validates VRAM/GPU count before provisioning.
- **[Secret leakage in shell hooks or error logs]** In-pod teardown hooks read `RUNPOD_API_KEY`, `SHADEFORM_API_KEY`, or `VAST_API_KEY` from environment variables → Never interpolate raw API key literals into generated bash scripts or exception messages; reference `${SHADEFORM_API_KEY}` / `${VAST_API_KEY}` at runtime inside the container environment and redact headers in `http.py` error formatting.
- **[Backwards-compatibility regressions in `scripts/cloud_pod.py`]** `tests/test_cloud_pod.py` asserts exact RunPod CLI and `RunPodClient` behavior → Keep `RunPodClient` untouched, default `--provider` to `"runpod"`, and only emit `--provider` in `build_cloud_pod_command()` when non-default so existing `tests/test_mvp_pretrain.py` assertions remain green.

## Migration Plan

1. Add `src/ops/cloud/` modules and register them in `tests/test_import_guard.py::PORTABLE_MODULES`.
2. Update `scripts/cloud_pod.py` (`LifecycleTracker`, `build_self_terminating_command`, `--provider`, `--fallback-providers`, `prices --provider all`, `colab-bootstrap`) with default `runpod` behavior preserved. Existing `runs/cloud_pod_tracker.json` files auto-migrate on first load without manual intervention.
3. Wire `--provider` into `src/train/mvp_pretrain.py` and `scripts/mvp_pretrain.py`.
4. Update `.env.example`, `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
5. Rollback: Since default behavior is `runpod` and legacy tracker files remain readable, reverting the commit cleanly restores single-provider RunPod operation.
