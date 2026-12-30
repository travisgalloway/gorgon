#!/usr/bin/env python3
"""CLI utility to manage on-demand RunPod CUDA instances for Gorgon (#198, #354).

Supports:
    python scripts/cloud_pod.py launch --template rtx4090 --name gorgon-cuda-poc --max-budget 10.0 --idle-timeout 30
    python scripts/cloud_pod.py list
    python scripts/cloud_pod.py status <pod_id>
    python scripts/cloud_pod.py heartbeat <pod_id>
    python scripts/cloud_pod.py watch <pod_id> [--max-budget 10.0] [--idle-timeout 30] [--auto-action terminate]
    python scripts/cloud_pod.py stop <pod_id>
    python scripts/cloud_pod.py terminate <pod_id>
    python scripts/cloud_pod.py templates
    python scripts/cloud_pod.py prices [--filter H100] [--json]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ops.cloud import (  # noqa: E402
    API_PRICE_PROVIDERS,
    PROVIDER_API_KEY_ENV,
    VALID_PROVIDERS,
    ColabProvider,
    ComputeProvider,
    GpuOffer,
    InstanceInfo,
    InstanceSpec,
    build_runpod_self_terminate_hook,
    get_provider,
    list_configured_providers,
    normalize_provider_name,
)

DEFAULT_TRACKER_FILE = REPO_ROOT / "runs" / "cloud_pod_tracker.json"
PREBAKED_SPOT_IMAGE = os.environ.get(
    "GORGON_PREBAKED_IMAGE",
    "ghcr.io/travisgalloway/gorgon-cuda:0.1.0",
)

DEFAULT_PYTORCH_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
DEFAULT_CUDA_VERSION = "12.4"

POD_TEMPLATES: dict[str, dict[str, Any]] = {
    "rtx4090": {
        "name": "rtx4090",
        "gpu": "NVIDIA GeForce RTX 4090",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 50,
        "volume_gb": 0,
        "cloud_type": "ALL",
        "approx_hourly_cost": 0.44,
        "description": "Single-GPU consumer tier for small POC training and fast iteration (24GB VRAM)",
    },
    "a40": {
        "name": "a40",
        "gpu": "NVIDIA A40",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 50,
        "volume_gb": 0,
        "cloud_type": "COMMUNITY",
        "approx_hourly_cost": 0.40,
        "description": "Single-GPU datacenter tier for Tier 1 POC training with 48GB VRAM headroom",
    },
    "l40s": {
        "name": "l40s",
        "gpu": "NVIDIA L40S",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 100,
        "volume_gb": 0,
        "cloud_type": "ALL",
        "approx_hourly_cost": 0.75,
        "description": "Single-GPU Ada datacenter tier (48GB VRAM, ~$0.71-$0.79/hr) for SFT/DPO/evals (#532)",
    },
    "a100-pcie": {
        "name": "a100-pcie",
        "gpu": "NVIDIA A100-PCIE-80GB",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 100,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 1.89,
        "description": "High-memory single-GPU datacenter tier for 1B dense training (80GB VRAM)",
    },
    "a100-sxm4": {
        "name": "a100-sxm4",
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 100,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 2.49,
        "description": "SXM4 NVLink multi-GPU candidate for FSDP2 + Expert Parallelism",
    },
    "h100-sxm": {
        "name": "h100-sxm",
        "gpu": "NVIDIA H100 80GB HBM3",
        "gpu_count": 1,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 100,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 3.89,
        "description": "Hopper architecture tier for FP8 expert GEMM verification (#240)",
    },
    "4x-a40": {
        "name": "4x-a40",
        "gpu": "NVIDIA A40",
        "gpu_count": 4,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 150,
        "volume_gb": 0,
        "cloud_type": "COMMUNITY",
        "approx_hourly_cost": 1.60,
        "description": "4x A40 budget multi-GPU node (192GB total VRAM) for FSDP2 + EP pretraining (#430)",
    },
    "4x-a100-sxm4": {
        "name": "4x-a100-sxm4",
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 4,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 200,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 9.96,
        "description": "4x A100-SXM4 NVLink node (320GB VRAM) for 50B-70B MVP pretraining (#430)",
    },
    "8x-a100-sxm4": {
        "name": "8x-a100-sxm4",
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 8,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 400,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 19.92,
        "description": "8x A100-SXM4 NVLink node (640GB VRAM) for high-throughput MVP pretraining (#430)",
    },
    "4x-h100-sxm": {
        "name": "4x-h100-sxm",
        "gpu": "NVIDIA H100 80GB HBM3",
        "gpu_count": 4,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 200,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 15.56,
        "description": "4x H100-SXM NVLink node (320GB HBM3) for fast 50B-70B MVP pretraining (#430)",
    },
    "8x-h100-sxm": {
        "name": "8x-h100-sxm",
        "gpu": "NVIDIA H100 80GB HBM3",
        "gpu_count": 8,
        "image": DEFAULT_PYTORCH_IMAGE,
        "cuda_version": DEFAULT_CUDA_VERSION,
        "disk_gb": 400,
        "volume_gb": 0,
        "cloud_type": "SECURE",
        "approx_hourly_cost": 31.12,
        "description": "8x H100-SXM NVLink node (640GB HBM3) for peak-throughput MVP pretraining (#430)",
    },
}


def load_env() -> dict[str, str]:
    """Load configuration from .env file and environment variables."""
    env: dict[str, str] = {}
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                clean_k = k.strip()
                clean_v = v.strip("'\"")
                env[clean_k] = clean_v
                if clean_k not in os.environ:
                    os.environ[clean_k] = clean_v
    for k, v in os.environ.items():
        env[k] = v
    return env


def get_ssh_key() -> str:
    """Retrieve public SSH key from environment or ~/.ssh standard paths."""
    env_key = os.environ.get("RUNPOD_SSH_KEY")
    if env_key:
        return env_key.strip()
    key_path = Path.home() / ".ssh" / "id_ed25519.pub"
    if key_path.exists():
        return key_path.read_text(encoding="utf-8").strip()
    rsa_path = Path.home() / ".ssh" / "id_rsa.pub"
    if rsa_path.exists():
        return rsa_path.read_text(encoding="utf-8").strip()
    return ""


class LifecycleTracker:
    """Tracks pod lifecycle, heartbeat activity, and cumulative expenditure."""

    def __init__(self, tracker_file: Path | str | None = None) -> None:
        if tracker_file is None:
            env_path = os.environ.get("RUNPOD_TRACKER_FILE")
            self.tracker_file = Path(env_path) if env_path else DEFAULT_TRACKER_FILE
        else:
            self.tracker_file = Path(tracker_file)
        self.records: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.tracker_file.exists():
            try:
                data = json.loads(self.tracker_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    migrated: dict[str, dict[str, Any]] = {}
                    for key, rec in data.items():
                        if isinstance(rec, dict):
                            item = dict(rec)
                            item.setdefault("provider", "runpod")
                            item.setdefault("pod_id", str(key))
                            item.setdefault("instance_id", str(item.get("pod_id") or key))
                            migrated[str(key)] = item
                    return migrated
            except Exception:
                return {}
        return {}

    def save(self) -> None:
        self.tracker_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.tracker_file.with_name(f".{self.tracker_file.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.tracker_file)

    def _resolve_key(self, pod_id: str, provider: str | None = None) -> str:
        """Resolve storage key for `(pod_id, provider)`, avoiding cross-provider collisions."""
        norm_prov = normalize_provider_name(provider) if provider is not None else None
        if norm_prov is not None:
            scoped = f"{norm_prov}:{pod_id}"
            if scoped in self.records:
                return scoped
            existing = self.records.get(pod_id)
            if existing is None:
                return pod_id
            if str(existing.get("provider") or "runpod") == norm_prov:
                return pod_id
            return scoped
        if pod_id in self.records:
            return pod_id
        for key, rec in self.records.items():
            if rec.get("pod_id") == pod_id or rec.get("instance_id") == pod_id:
                return key
        return pod_id

    def track_pod(
        self,
        pod_id: str,
        name: str = "",
        gpu: str = "",
        gpu_count: int | None = None,
        cost_per_hr: float = 0.0,
        max_runtime_seconds: float = 0.0,
        max_budget_usd: float = 0.0,
        idle_timeout_seconds: float = 0.0,
        auto_action: str = "terminate",
        provider: str | None = None,
    ) -> dict[str, Any]:
        self.records = self._load()
        now = time.time()
        key = self._resolve_key(pod_id, provider=provider)
        record = dict(self.records.get(key, {}))
        resolved_gpu_count = (
            int(gpu_count)
            if (gpu_count is not None and int(gpu_count) >= 1)
            else int(record.get("gpu_count", 1))
        )
        resolved_provider = (
            normalize_provider_name(provider)
            if provider is not None
            else str(record.get("provider") or "runpod")
        )
        record.update(
            {
                "pod_id": pod_id,
                "instance_id": pod_id,
                "provider": resolved_provider,
                "name": name or record.get("name", ""),
                "gpu": gpu or record.get("gpu", ""),
                "gpu_count": resolved_gpu_count,
                "cost_per_hr": cost_per_hr if cost_per_hr > 0 else record.get("cost_per_hr", 0.0),
                "created_at": record.get("created_at", now),
                "started_at": record.get("started_at", now),
                "last_heartbeat": record.get("last_heartbeat", now),
                "max_runtime_seconds": (
                    max_runtime_seconds if max_runtime_seconds > 0 else record.get("max_runtime_seconds", 0.0)
                ),
                "max_budget_usd": max_budget_usd if max_budget_usd > 0 else record.get("max_budget_usd", 0.0),
                "idle_timeout_seconds": (
                    idle_timeout_seconds if idle_timeout_seconds > 0 else record.get("idle_timeout_seconds", 0.0)
                ),
                "auto_action": auto_action or record.get("auto_action", "terminate"),
                "status": record.get("status", "RUNNING"),
                "action_taken": record.get("action_taken", None),
                "action_timestamp": record.get("action_timestamp", None),
                "total_spend_usd": record.get("total_spend_usd", 0.0),
                "total_runtime_seconds": record.get("total_runtime_seconds", 0.0),
            }
        )
        self.records[key] = record
        self.save()
        return record

    def record_heartbeat(
        self,
        pod_id: str,
        timestamp: float | None = None,
        *,
        provider: str | None = None,
    ) -> bool:
        self.records = self._load()
        now = timestamp if timestamp is not None else time.time()
        key = self._resolve_key(pod_id, provider=provider)
        if key not in self.records:
            self.track_pod(pod_id, provider=provider)
            key = self._resolve_key(pod_id, provider=provider)
        self.records[key]["last_heartbeat"] = now
        self.save()
        return True

    def get_pod(self, pod_id: str, *, provider: str | None = None) -> dict[str, Any] | None:
        self.records = self._load()
        key = self._resolve_key(pod_id, provider=provider)
        return self.records.get(key)

    def update_status(
        self,
        pod_id: str,
        status: str,
        action_taken: str | None = None,
        spend: float | None = None,
        runtime: float | None = None,
        *,
        provider: str | None = None,
    ) -> None:
        self.records = self._load()
        key = self._resolve_key(pod_id, provider=provider)
        if key not in self.records:
            self.track_pod(pod_id, provider=provider)
            key = self._resolve_key(pod_id, provider=provider)
        rec = self.records[key]
        rec["status"] = status
        if action_taken is not None:
            rec["action_taken"] = action_taken
            rec["action_timestamp"] = time.time()
        if spend is not None:
            rec["total_spend_usd"] = spend
        if runtime is not None:
            rec["total_runtime_seconds"] = runtime
        self.save()


def evaluate_limits(
    record: dict[str, Any],
    uptime_seconds: float,
    cost_per_hr: float,
    now: float | None = None,
) -> tuple[bool, str | None, str | None]:
    """Evaluate whether runtime, budget, or idle thresholds have been breached.

    Returns:
        (is_breached, breach_reason, breach_details)
        Breach reasons: 'BUDGET_EXCEEDED', 'MAX_RUNTIME_EXCEEDED', 'IDLE_TIMEOUT'.
    """
    now = now if now is not None else time.time()
    max_budget = float(record.get("max_budget_usd") or 0.0)
    max_runtime = float(record.get("max_runtime_seconds") or 0.0)
    idle_timeout = float(record.get("idle_timeout_seconds") or 0.0)

    # 1. Hard Budget Limit
    effective_rate = cost_per_hr if cost_per_hr > 0 else float(record.get("cost_per_hr") or 0.0)
    estimated_spend = (max(0.0, uptime_seconds) / 3600.0) * effective_rate
    if max_budget > 0.0 and estimated_spend >= max_budget:
        return (
            True,
            "BUDGET_EXCEEDED",
            f"Estimated spend ${estimated_spend:.2f} reached or exceeded budget limit of ${max_budget:.2f} "
            f"(rate: ${effective_rate:.2f}/hr, uptime: {uptime_seconds:.0f}s)",
        )

    # 2. Max Runtime Limit
    if max_runtime > 0.0 and uptime_seconds >= max_runtime:
        return (
            True,
            "MAX_RUNTIME_EXCEEDED",
            f"Total runtime {uptime_seconds:.1f}s reached or exceeded max runtime limit of {max_runtime:.1f}s "
            f"({max_runtime / 3600.0:.2f}h)",
        )

    # 3. Idle Timeout Limit
    last_heartbeat = float(record.get("last_heartbeat") or record.get("started_at") or now)
    idle_duration = max(0.0, now - last_heartbeat)
    if idle_timeout > 0.0 and idle_duration >= idle_timeout:
        return (
            True,
            "IDLE_TIMEOUT",
            f"No activity heartbeat received for {idle_duration:.1f}s (idle timeout threshold: {idle_timeout:.1f}s)",
        )

    return False, None, None


def _parse_positive_float(val: Any) -> float | None:
    """Return a finite positive float, or None for null/zero/negative/non-numeric values."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _format_vram_gb(val: Any) -> str:
    """Format GPU VRAM in GB safely for display."""
    num = _parse_positive_float(val)
    if num is None:
        return "-"
    return f"{int(num)}GB"


def _normalize_rest_base_url(api_url: str) -> str:
    """Normalize a RunPod REST API base URL so `v2/...` paths never double-prefix or hit retired v1 hosts."""
    cleaned = (api_url or "").strip().rstrip("/")
    if not cleaned:
        return "https://api.runpod.io"
    parsed = urllib.parse.urlparse(cleaned)
    if (parsed.hostname or "").lower() == "rest.runpod.io":
        return "https://api.runpod.io"
    path = parsed.path.rstrip("/")
    for suffix in ("/v2", "/v1", "/graphql"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    if parsed.scheme and parsed.netloc:
        return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, path, "", "", "")).rstrip("/")
    return cleaned


def _pod_status(pod: dict[str, Any] | None) -> str:
    """Normalize pod status across REST API v2 (`status`) and legacy GraphQL (`desiredStatus`)."""
    if not isinstance(pod, dict):
        return ""
    raw = pod.get("status") or pod.get("desiredStatus") or ""
    return str(raw).strip().upper()


def _pod_gpu_name(pod: dict[str, Any] | None) -> str:
    """Extract human-readable GPU name across REST API v2 and legacy GraphQL pod payloads."""
    if not isinstance(pod, dict):
        return "Unknown"
    machine = pod.get("machine")
    if isinstance(machine, dict) and machine.get("gpuDisplayName"):
        return str(machine["gpuDisplayName"])
    gpu = pod.get("gpu")
    if isinstance(gpu, dict):
        if gpu.get("displayName"):
            return str(gpu["displayName"])
        if gpu.get("name"):
            return str(gpu["name"])
    if pod.get("gpuDisplayName"):
        return str(pod["gpuDisplayName"])
    if pod.get("gpuTypeId"):
        return str(pod["gpuTypeId"])
    return "Unknown"


_RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})$"
)


def _validate_rfc3339_timestamp(value: Any, field_name: str = "stop_at") -> str:
    """Validate that `value` is a timezone-aware RFC 3339 date-time string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty RFC 3339 timestamp string")
    cleaned = value.strip()
    if not _RFC3339_RE.match(cleaned):
        raise ValueError(f"{field_name} must be a full RFC 3339 date-time with timezone, got {value!r}")
    iso_candidate = cleaned[:-1] + "+00:00" if cleaned[-1] in ("Z", "z") else cleaned
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid RFC 3339 timestamp, got {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include an explicit UTC/offset timezone, got {value!r}")
    return cleaned


def _compute_stop_at(max_runtime_hours: float, now: datetime | None = None) -> str:
    """Compute a UTC RFC 3339 `stopAt` timestamp `max_runtime_hours` from `now`."""
    if isinstance(max_runtime_hours, bool) or not isinstance(max_runtime_hours, (int, float)):
        raise ValueError(f"max_runtime_hours must be a positive finite number, got {max_runtime_hours!r}")
    hours = float(max_runtime_hours)
    if not math.isfinite(hours) or hours <= 0.0:
        raise ValueError(f"max_runtime_hours must be a positive finite number, got {max_runtime_hours!r}")
    base = now if now is not None else datetime.now(timezone.utc)
    target = (base.astimezone(timezone.utc) + timedelta(hours=hours)).replace(microsecond=0)
    return target.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_non_negative_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = int(val)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _derive_v2_stock_label(available_flag: Any, max_count: int | None, gpu_count: int) -> str | None:
    """Derive a RunPod stock label from REST v2 boolean availability and `maxCount`."""
    if available_flag is False:
        return None
    if available_flag is None and max_count is None:
        return None
    if max_count is not None and max_count < gpu_count:
        return None
    if max_count is None:
        return "Available"
    if max_count >= max(8, gpu_count * 2):
        return "High"
    if max_count >= max(4, gpu_count):
        return "Medium"
    return "Low"


def _normalize_v2_gpu_row(row: dict[str, Any], *, gpu_count: int = 1) -> dict[str, Any]:
    """Normalize a REST API v2 `/v2/catalog/gpus` entry into canonical pricing & stock fields."""
    out = dict(row)
    price_obj = row.get("price") if isinstance(row.get("price"), dict) else {}
    max_count_obj = row.get("maxCount") if isinstance(row.get("maxCount"), dict) else {}

    out["id"] = row.get("id")
    out["displayName"] = row.get("displayName") or row.get("name") or row.get("id") or ""
    if "memoryInGb" not in row:
        out["memoryInGb"] = row.get("memory")
    if "communityPrice" not in row:
        out["communityPrice"] = price_obj.get("community")
    if "securePrice" not in row:
        out["securePrice"] = price_obj.get("secure")
    if "communitySpotPrice" not in row:
        out["communitySpotPrice"] = price_obj.get("communitySpot")
    if "secureSpotPrice" not in row:
        out["secureSpotPrice"] = price_obj.get("secureSpot")

    if not isinstance(row.get("communityLowest"), dict):
        comm_max = _parse_non_negative_int(max_count_obj.get("community"))
        comm_label = _derive_v2_stock_label(row.get("community"), comm_max, gpu_count)
        comm_price = _parse_positive_float(out.get("communityPrice"))
        out["communityLowest"] = {
            "stockStatus": comm_label,
            "uninterruptablePrice": comm_price if comm_label is not None else None,
        }
    if not isinstance(row.get("secureLowest"), dict):
        sec_max = _parse_non_negative_int(max_count_obj.get("secure"))
        sec_label = _derive_v2_stock_label(row.get("secure"), sec_max, gpu_count)
        sec_price = _parse_positive_float(out.get("securePrice"))
        out["secureLowest"] = {
            "stockStatus": sec_label,
            "uninterruptablePrice": sec_price if sec_label is not None else None,
        }
    return out


_ALLOWED_API_MODES = frozenset({"rest", "graphql", "sdk"})
_ALLOWED_POD_ACTIONS = frozenset({"start", "stop", "restart", "terminate"})
_MAX_PAGINATION_PAGES = 100


def _validate_pod_id(pod_id: Any) -> str:
    """Validate and return a stripped non-empty pod ID."""
    if not isinstance(pod_id, str) or not pod_id.strip():
        raise ValueError("pod_id must be a non-empty string")
    return pod_id.strip()


class RunPodHTTPError(RuntimeError):
    """HTTP error raised by RunPod API requests with structured status code."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


class RunPodClient:
    """Client for RunPod REST API v2 (default) and legacy GraphQL / SDK fallbacks."""

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://api.runpod.io",
        api_mode: str = "rest",
        transport: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.api_url = (api_url or "").strip().rstrip("/")
        self.rest_base_url = _normalize_rest_base_url(self.api_url)
        normalized_mode = (api_mode or "rest").strip().lower() if isinstance(api_mode, str) else ""
        if normalized_mode not in _ALLOWED_API_MODES:
            allowed = ", ".join(sorted(_ALLOWED_API_MODES))
            raise ValueError(f"api_mode must be one of ({allowed}), got {api_mode!r}")
        self.api_mode = normalized_mode  # "rest" (default), "graphql", or "sdk"
        self.transport = transport

    def execute_graphql(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.transport is not None:
            res = self.transport("graphql", query=query, variables=variables)
        else:
            gql_base = self.rest_base_url
            url = f"{gql_base}/graphql"
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "gorgon-cloud-pod/1.0",
                "Authorization": f"Bearer {self.api_key}",
            }
            payload: dict[str, Any] = {"query": query}
            if variables is not None:
                payload["variables"] = variables
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"GraphQL request failed with HTTP {exc.code}: {body}") from exc
            except Exception as exc:
                raise RuntimeError(f"GraphQL request failed: {exc}") from exc

        if "errors" in res and res["errors"]:
            msg = res["errors"][0].get("message", "Unknown GraphQL error")
            raise RuntimeError(f"RunPod GraphQL error: {msg}")
        return res

    def execute_rest(
        self,
        path: str,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        clean_path = path.lstrip("/")
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None}
            if clean_params:
                qs = urllib.parse.urlencode(clean_params)
                sep = "&" if "?" in clean_path else "?"
                clean_path = f"{clean_path}{sep}{qs}"
        if self.transport is not None:
            return self.transport("rest", path=clean_path, method=method, body=body)
        url = f"{self.rest_base_url}/{clean_path}"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "gorgon-cloud-pod/1.0",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=payload, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RunPodHTTPError(
                f"REST request {method} {url} failed with HTTP {exc.code}: {err_body}",
                status_code=exc.code,
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"REST request {method} {url} failed: {exc}") from exc

    def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        clean_pod_id = _validate_pod_id(pod_id)
        if self.api_mode == "sdk":
            try:
                import runpod

                runpod.api_key = self.api_key
                return runpod.get_pod(clean_pod_id)
            except ImportError:
                pass

        if self.api_mode == "rest":
            quoted_id = urllib.parse.quote(clean_pod_id, safe="")
            try:
                res = self.execute_rest(f"v2/pods/{quoted_id}", method="GET")
                if isinstance(res, dict):
                    return res.get("pod", res)
                return None
            except Exception as e:
                if getattr(e, "status_code", None) == 404 or "HTTP 404" in str(e):
                    return None
                raise

        query = """
        query GetPod($input: PodFilter!) {
            pod(input: $input) {
                id
                name
                desiredStatus
                costPerHr
                uptimeSeconds
                containerDiskInGb
                volumeInGb
                imageName
                machine {
                    gpuDisplayName
                    costPerHr
                }
                runtime {
                    uptimeInSeconds
                    ports {
                        ip
                        isIpPublic
                        privatePort
                        publicPort
                        type
                    }
                }
            }
        }
        """
        res = self.execute_graphql(query, variables={"input": {"podId": clean_pod_id}})
        return res.get("data", {}).get("pod")

    def get_pods(self) -> list[dict[str, Any]]:
        if self.api_mode == "sdk":
            try:
                import runpod

                runpod.api_key = self.api_key
                return runpod.get_pods()
            except ImportError:
                pass

        if self.api_mode == "rest":
            all_pods: list[dict[str, Any]] = []
            cursor: str | None = None
            seen_cursors: set[str] = set()
            for _ in range(_MAX_PAGINATION_PAGES):
                params = {"cursor": cursor} if cursor else None
                res = self.execute_rest("v2/pods", method="GET", params=params)
                if isinstance(res, list):
                    all_pods.extend(p for p in res if isinstance(p, dict))
                    break
                if not isinstance(res, dict):
                    break
                items = res.get("pods") if "pods" in res else res.get("data")
                if isinstance(items, list):
                    all_pods.extend(p for p in items if isinstance(p, dict))
                pagination = res.get("pagination") if isinstance(res.get("pagination"), dict) else {}
                next_cursor = pagination.get("nextCursor")
                if not isinstance(next_cursor, str) or not next_cursor.strip() or next_cursor in seen_cursors:
                    break
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            return all_pods

        query = """
        query {
            myself {
                pods {
                    id
                    name
                    desiredStatus
                    costPerHr
                    uptimeSeconds
                    machine {
                        gpuDisplayName
                        costPerHr
                    }
                    runtime {
                        uptimeInSeconds
                        ports {
                            ip
                            isIpPublic
                            privatePort
                            publicPort
                            type
                        }
                    }
                }
            }
        }
        """
        res = self.execute_graphql(query)
        myself = res.get("data", {}).get("myself") or {}
        return myself.get("pods", [])

    def pod_action(self, pod_id: str, action: str) -> dict[str, Any]:
        """Dispatch a RunPod REST API v2 lifecycle action (`start`, `stop`, `restart`, `terminate`)."""
        clean_pod_id = _validate_pod_id(pod_id)
        if action not in _ALLOWED_POD_ACTIONS:
            allowed = ", ".join(sorted(_ALLOWED_POD_ACTIONS))
            raise ValueError(f"action must be one of ({allowed}), got {action!r}")

        if self.api_mode == "rest":
            quoted_id = urllib.parse.quote(clean_pod_id, safe="")
            res = self.execute_rest(f"v2/pods/{quoted_id}/action", method="POST", body={"action": action})
            if isinstance(res, dict) and isinstance(res.get("pod"), dict):
                return res["pod"]
            return res if isinstance(res, dict) else {"id": clean_pod_id, "action": action}

        if action == "stop":
            return self.stop_pod(clean_pod_id)
        if action == "terminate":
            return self.terminate_pod(clean_pod_id)
        raise RuntimeError(f"pod_action({action!r}) requires REST API v2 mode (api_mode='rest')")

    def start_pod(self, pod_id: str) -> dict[str, Any]:
        return self.pod_action(pod_id, "start")

    def restart_pod(self, pod_id: str) -> dict[str, Any]:
        return self.pod_action(pod_id, "restart")

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        if self.api_mode == "sdk":
            try:
                import runpod

                runpod.api_key = self.api_key
                return runpod.stop_pod(pod_id)
            except ImportError:
                pass

        if self.api_mode == "rest":
            return self.pod_action(pod_id, "stop")

        mutation = """
        mutation StopPod($input: PodStopInput!) {
            podStop(input: $input) {
                id
                desiredStatus
            }
        }
        """
        res = self.execute_graphql(mutation, variables={"input": {"podId": pod_id}})
        return res.get("data", {}).get("podStop", {})

    def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        clean_pod_id = _validate_pod_id(pod_id)
        if self.api_mode == "sdk":
            try:
                import runpod

                runpod.api_key = self.api_key
                res = runpod.terminate_pod(clean_pod_id)
                return res if isinstance(res, dict) else {"id": clean_pod_id, "status": "TERMINATED"}
            except ImportError:
                pass

        if self.api_mode == "rest":
            quoted_id = urllib.parse.quote(clean_pod_id, safe="")
            res = self.execute_rest(f"v2/pods/{quoted_id}", method="DELETE")
            return res if (isinstance(res, dict) and res) else {"id": clean_pod_id, "status": "TERMINATED"}

        mutation = """
        mutation TerminatePod($input: PodTerminateInput!) {
            podTerminate(input: $input)
        }
        """
        res = self.execute_graphql(mutation, variables={"input": {"podId": clean_pod_id}})
        return res.get("data", {}).get("podTerminate") or {"id": clean_pod_id, "status": "TERMINATED"}

    def create_pod(
        self,
        name: str,
        image_name: str,
        gpu_type_id: str,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        volume_in_gb: int = 0,
        container_disk_in_gb: int = 50,
        ports: str = "22/tcp",
        env: dict[str, str] | None = None,
        network_volume_id: str | None = None,
        docker_args: str | list[str] | None = None,
        stop_at: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(image_name, str) or not image_name.strip():
            raise ValueError("image_name must be a non-empty string")
        if not isinstance(gpu_type_id, str) or not gpu_type_id.strip():
            raise ValueError("gpu_type_id must be a non-empty string")
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {gpu_count}")
        if cloud_type not in ("ALL", "COMMUNITY", "SECURE"):
            raise ValueError(f"cloud_type must be one of ('ALL', 'COMMUNITY', 'SECURE'), got {cloud_type!r}")
        if isinstance(volume_in_gb, bool) or not isinstance(volume_in_gb, int) or volume_in_gb < 0:
            raise ValueError(f"volume_in_gb must be >= 0, got {volume_in_gb}")
        if isinstance(container_disk_in_gb, bool) or not isinstance(container_disk_in_gb, int) or container_disk_in_gb < 1:
            raise ValueError(f"container_disk_in_gb must be >= 1, got {container_disk_in_gb}")
        clean_stop_at = _validate_rfc3339_timestamp(stop_at, "stop_at") if stop_at is not None else None

        clean_name = name.strip()
        clean_image_name = image_name.strip()
        clean_gpu_type_id = gpu_type_id.strip()
        clean_network_volume_id = (
            network_volume_id.strip()
            if isinstance(network_volume_id, str) and network_volume_id.strip()
            else None
        )

        rest_args: list[str] | None = None
        docker_args_str: str | None = None
        if isinstance(docker_args, list):
            if any(not isinstance(item, str) for item in docker_args):
                raise ValueError("docker_args list elements must be strings")
            if docker_args:
                rest_args = list(docker_args)
                docker_args_str = shlex.join(docker_args)
        elif isinstance(docker_args, str):
            if docker_args.strip():
                rest_args = shlex.split(docker_args)
                docker_args_str = docker_args
        elif docker_args is not None:
            raise ValueError("docker_args must be a string, list of strings, or None")

        # Normalize env without mutating caller input; ensure NCCL stability for multi-GPU pods.
        env_dict: dict[str, str] = {}
        if isinstance(env, dict):
            env_dict = {str(k): str(v) for k, v in env.items()}
        elif isinstance(env, list):
            for item in env:
                if isinstance(item, dict) and item.get("key") is not None:
                    env_dict[str(item["key"])] = str(item.get("value", ""))
        if gpu_count > 1:
            env_dict.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            env_dict.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
            env_dict.setdefault("GORGON_DIST_TIMEOUT_SEC", "1800")

        if self.api_mode == "sdk":
            try:
                import runpod

                runpod.api_key = self.api_key
                sdk_kwargs: dict[str, Any] = {
                    "name": clean_name,
                    "image_name": clean_image_name,
                    "gpu_type_id": clean_gpu_type_id,
                    "gpu_count": gpu_count,
                    "cloud_type": cloud_type,
                    "volume_in_gb": volume_in_gb,
                    "container_disk_in_gb": container_disk_in_gb,
                    "start_ssh": True,
                    "ports": ports,
                    "env": env_dict,
                }
                if volume_in_gb > 0:
                    sdk_kwargs["volume_mount_path"] = "/workspace"
                if clean_network_volume_id:
                    sdk_kwargs["network_volume_id"] = clean_network_volume_id
                if docker_args_str:
                    sdk_kwargs["docker_args"] = docker_args_str
                return runpod.create_pod(**sdk_kwargs)
            except ImportError:
                pass

        if self.api_mode == "rest":
            from src.ops.cloud.runpod import _normalize_rest_ports

            body: dict[str, Any] = {
                "name": clean_name,
                "imageName": clean_image_name,
                "gpuTypeId": clean_gpu_type_id,
                "gpuCount": gpu_count,
                "cloudType": cloud_type,
                "volumeInGb": volume_in_gb,
                "containerDiskInGb": container_disk_in_gb,
                "ports": _normalize_rest_ports(ports),
                "env": env_dict,
            }
            if volume_in_gb > 0:
                body["volumeMountPath"] = "/workspace"
            if clean_network_volume_id:
                body["networkVolumeId"] = clean_network_volume_id
            if rest_args:
                body["args"] = rest_args
            if clean_stop_at is not None:
                body["stopAt"] = clean_stop_at
            res = self.execute_rest("v2/pods", method="POST", body=body)
            if isinstance(res, dict) and isinstance(res.get("pod"), dict):
                return res["pod"]
            return res if isinstance(res, dict) else {}

        env_list: list[dict[str, str]] = [{"key": k, "value": v} for k, v in env_dict.items()]

        mutation = """
        mutation CreatePod($input: PodFindAndDeployOnDemandInput!) {
            podFindAndDeployOnDemand(input: $input) {
                id
                name
                desiredStatus
                costPerHr
            }
        }
        """
        input_vars: dict[str, Any] = {
            "name": clean_name,
            "imageName": clean_image_name,
            "gpuTypeId": clean_gpu_type_id,
            "gpuCount": gpu_count,
            "cloudType": cloud_type,
            "volumeInGb": volume_in_gb,
            "containerDiskInGb": container_disk_in_gb,
            "startSsh": True,
            "ports": ports,
            "env": env_list,
        }
        if volume_in_gb > 0:
            input_vars["volumeMountPath"] = "/workspace"
        if clean_network_volume_id:
            input_vars["networkVolumeId"] = clean_network_volume_id
        if docker_args_str:
            input_vars["dockerArgs"] = docker_args_str
        variables = {"input": input_vars}
        res = self.execute_graphql(mutation, variables=variables)
        return res.get("data", {}).get("podFindAndDeployOnDemand", {}) or {}

    def get_gpu_prices(
        self,
        gpu_filter: str | None = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Query live RunPod GPU pricing and stock status (Community Cloud vs. Secure Cloud).

        Uses RunPod REST API v2 (`GET /v2/catalog/gpus`) in `rest` mode, and retains
        the GraphQL `gpuTypes` query for explicit `graphql`/`sdk` fallbacks.
        """
        if isinstance(gpu_count, bool) or int(gpu_count) < 1:
            raise ValueError(f"gpu_count must be >= 1, got {gpu_count}")
        gpu_count = int(gpu_count)
        if cloud_type not in ("ALL", "COMMUNITY", "SECURE"):
            raise ValueError(f"cloud_type must be one of ('ALL', 'COMMUNITY', 'SECURE'), got {cloud_type!r}")

        if self.api_mode == "rest":
            raw_gpus: list[Any] = []
            cursor: str | None = None
            seen_cursors: set[str] = set()
            for _ in range(_MAX_PAGINATION_PAGES):
                params: dict[str, Any] = {"gpuCount": gpu_count}
                if cloud_type != "ALL":
                    params["cloudType"] = cloud_type
                if in_stock_only:
                    params["inStock"] = "true"
                if cursor:
                    params["cursor"] = cursor
                res = self.execute_rest("v2/catalog/gpus", method="GET", params=params)
                if isinstance(res, list):
                    raw_gpus.extend(res)
                    break
                if not isinstance(res, dict):
                    break
                items = res.get("gpus") if "gpus" in res else res.get("data")
                if isinstance(items, list):
                    raw_gpus.extend(items)
                pagination = res.get("pagination") if isinstance(res.get("pagination"), dict) else {}
                next_cursor = pagination.get("nextCursor")
                if not isinstance(next_cursor, str) or not next_cursor.strip() or next_cursor in seen_cursors:
                    break
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            gpus = [_normalize_v2_gpu_row(g, gpu_count=gpu_count) for g in raw_gpus if isinstance(g, dict)]
        else:
            query = """
            query GpuTypes($gpuCount: Int!) {
                gpuTypes {
                    id
                    displayName
                    memoryInGb
                    communityPrice
                    securePrice
                    communitySpotPrice
                    secureSpotPrice
                    communityLowest: lowestPrice(input: {gpuCount: $gpuCount, secureCloud: false}) {
                        stockStatus
                        uninterruptablePrice
                    }
                    secureLowest: lowestPrice(input: {gpuCount: $gpuCount, secureCloud: true}) {
                        stockStatus
                        uninterruptablePrice
                    }
                }
            }
            """
            res = self.execute_graphql(query, variables={"gpuCount": gpu_count})
            raw_gpus = (res.get("data") or {}).get("gpuTypes") or []
            gpus = [g for g in raw_gpus if isinstance(g, dict)]

        if gpu_filter is not None:
            needle = gpu_filter.strip().lower()
            if needle:
                gpus = [
                    g
                    for g in gpus
                    if needle in str(g.get("displayName") or "").lower()
                    or needle in str(g.get("id") or "").lower()
                ]
        if in_stock_only:
            gpus = [g for g in gpus if is_gpu_in_stock(g, cloud_type=cloud_type)]

        def _sort_key(g: dict[str, Any]) -> tuple[float, str]:
            comm = _parse_positive_float(g.get("communityPrice"))
            sec = _parse_positive_float(g.get("securePrice"))
            if cloud_type == "SECURE":
                price = sec if sec is not None else (comm if comm is not None else float("inf"))
            else:
                price = comm if comm is not None else (sec if sec is not None else float("inf"))
            return (price, str(g.get("displayName") or ""))

        return sorted(gpus, key=_sort_key)


_UNAVAILABLE_STOCK_LABELS = frozenset({"", "none", "null", "out of stock", "out_of_stock", "unavailable"})


def _stock_status_label(lowest: Any) -> str | None:
    """Extract normalized RunPod stockStatus label ('Low', 'Medium', 'High') or None if unavailable."""
    if not isinstance(lowest, dict):
        return None
    raw = lowest.get("stockStatus")
    if raw is None:
        return None
    label = str(raw).strip()
    if label.lower() in _UNAVAILABLE_STOCK_LABELS:
        return None
    return label


def is_gpu_in_stock(gpu_row: dict[str, Any], *, cloud_type: str = "ALL") -> bool:
    """Return True if a RunPod `gpuTypes` row has live stock for `cloud_type`."""
    comm_stock = _stock_status_label(gpu_row.get("communityLowest"))
    sec_stock = _stock_status_label(gpu_row.get("secureLowest"))
    if cloud_type == "COMMUNITY":
        return comm_stock is not None
    if cloud_type == "SECURE":
        return sec_stock is not None
    return (comm_stock is not None) or (sec_stock is not None)


def select_in_stock_candidate(
    client: RunPodClient,
    candidates: list[dict[str, Any]],
    *,
    cloud_type: str = "ALL",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Down-select the first in-stock `(gpu, gpu_count)` candidate from `candidates`.

    Queries RunPod's live catalog once per unique `gpu_count` and evaluates candidates
    in preference order. Returns `(selected_candidate, checked_log)` where `selected_candidate`
    is augmented with `stock_status` and live `hourly_rate_usd` when available, or `None` if
    no candidate is in stock.
    """
    if cloud_type not in ("ALL", "COMMUNITY", "SECURE"):
        raise ValueError(f"cloud_type must be one of ('ALL', 'COMMUNITY', 'SECURE'), got {cloud_type!r}")

    catalog_by_key: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    checked: list[dict[str, Any]] = []

    for cand in candidates:
        cnt = int(cand["gpu_count"])
        gpu_id = str(cand["gpu"])
        cand_cloud = str(cand.get("cloud_type") or cloud_type)
        cache_key = (cnt, cand_cloud)
        if cache_key not in catalog_by_key:
            rows = client.get_gpu_prices(gpu_count=cnt, cloud_type=cand_cloud, in_stock_only=False)
            by_id: dict[str, dict[str, Any]] = {}
            for row in rows:
                rid = str(row.get("id") or "").strip()
                if rid:
                    by_id[rid.lower()] = row
                dn = str(row.get("displayName") or "").strip()
                if dn:
                    by_id.setdefault(dn.lower(), row)
            catalog_by_key[cache_key] = by_id

        row = catalog_by_key[cache_key].get(gpu_id.lower())
        comm_stock = _stock_status_label((row or {}).get("communityLowest")) if row else None
        sec_stock = _stock_status_label((row or {}).get("secureLowest")) if row else None

        if cand_cloud == "COMMUNITY":
            matched_stock = comm_stock
            lowest = (row or {}).get("communityLowest") if row else None
        elif cand_cloud == "SECURE":
            matched_stock = sec_stock
            lowest = (row or {}).get("secureLowest") if row else None
        else:
            if comm_stock is not None:
                matched_stock = comm_stock
                lowest = (row or {}).get("communityLowest")
            elif sec_stock is not None:
                matched_stock = sec_stock
                lowest = (row or {}).get("secureLowest")
            else:
                matched_stock = None
                lowest = None

        # RunPod's `lowestPrice.uninterruptablePrice` is per-GPU even when gpuCount > 1;
        # scale by `cnt` so `approx_hourly_cost` and `GORGON_HOURLY_RATE_USD` reflect total pod burn.
        live_per_gpu_rate = _parse_positive_float((lowest or {}).get("uninterruptablePrice")) if isinstance(lowest, dict) else None
        live_rate = round(live_per_gpu_rate * cnt, 4) if live_per_gpu_rate is not None else None
        entry = {
            "template": cand.get("template"),
            "gpu": gpu_id,
            "gpu_count": cnt,
            "cloud_type": cand_cloud,
            "in_stock": matched_stock is not None,
            "stock_status": matched_stock,
            "live_hourly_rate_usd": live_rate,
        }
        checked.append(entry)
        if matched_stock is not None:
            selected = dict(cand)
            selected["stock_status"] = matched_stock
            if live_rate is not None:
                selected["approx_hourly_cost"] = live_rate
            return selected, checked

    return None, checked


_INACTIVE_POD_STATUSES = frozenset({"TERMINATED", "EXITED", "STOPPED"})


def verify_pod_terminated(
    client: RunPodClient,
    pod_id: str,
    *,
    retries: int = 3,
    delay_seconds: float = 0.0,
) -> bool:
    """Confirm that `pod_id` has reached `TERMINATED` (or disappeared) on RunPod (#576)."""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            info = client.get_pod(pod_id)
        except Exception:
            info = {"desiredStatus": "ERROR"}
        else:
            if not info:
                return True
            status = _pod_status(info)
            if status == "TERMINATED":
                return True
        if attempt + 1 < attempts and delay_seconds > 0:
            time.sleep(delay_seconds)
    return False


def build_self_terminating_command(
    command: str,
    *,
    r2_ckpt_uri: str | None = None,
    local_ckpt_dir: str = "/tmp/gorgon-spot-run",
    heartbeat_file: str = "/tmp/gorgon-spot-run/heartbeat.json",
    heartbeat_mode: str = "file",
    idle_timeout_seconds: int = 1800,
    max_runtime_seconds: int = 0,
    verify_terminated: bool = True,
    provider: ComputeProvider | None = None,
) -> str:
    """Wrap `command` with an in-pod EXIT/TERM/INT trap and internal idle/runtime watchdog (#576, #570, #614).

    Ensures the instance flushes pending atomic R2 checkpoint syncs and terminates itself via
    `provider.build_self_terminate_hook(...)` (defaulting to RunPod's `runpodctl` + REST API v2
    `DELETE /v2/pods/{id}` hook when `provider` is omitted) even if the initiating workstation
    sleeps or disconnects.

    `heartbeat_mode`:
      - `"file"` (default): monitors `heartbeat_file` mtime (for training pods).
      - `"process"`: keeps `heartbeat_file` fresh while the wrapped child process is alive
        (for non-training data-pipeline pods that do not emit training `heartbeat.json`),
        while still terminating immediately on child completion, non-zero exit, or SIGTERM.
    `max_runtime_seconds`:
      - Optional hard wall-clock runtime cap enforced in-pod for both `"file"` and `"process"`
        modes (0 = disabled). Bounds hung jobs (e.g., stalled R2 requests) even if the child PID
        remains alive and the initiating workstation disconnects.
    """
    if not command or not command.strip():
        raise ValueError("command must be a non-empty shell command")
    if idle_timeout_seconds < 0:
        raise ValueError(f"idle_timeout_seconds must be >= 0, got {idle_timeout_seconds}")
    if max_runtime_seconds < 0:
        raise ValueError(f"max_runtime_seconds must be >= 0, got {max_runtime_seconds}")
    if heartbeat_mode not in ("file", "process"):
        raise ValueError(f"heartbeat_mode must be 'file' or 'process', got {heartbeat_mode!r}")

    teardown_hook = (
        provider.build_self_terminate_hook(verify_terminated=verify_terminated)
        if provider is not None
        else build_runpod_self_terminate_hook(verify_terminated=verify_terminated)
    )

    r2_uri = (r2_ckpt_uri or "").strip()
    verify_flag = "1" if verify_terminated else "0"
    positive_limits = [v for v in (int(idle_timeout_seconds), int(max_runtime_seconds)) if v > 0]
    poll_interval = min(30, max(1, min(positive_limits) // 2)) if positive_limits else 30
    lines = [
        "set -uo pipefail",
        f"export GORGON_R2_CKPT_URI={shlex.quote(r2_uri)}",
        f"export GORGON_LOCAL_CKPT_DIR={shlex.quote(local_ckpt_dir)}",
        f"export GORGON_HEARTBEAT_FILE={shlex.quote(heartbeat_file)}",
        f"export GORGON_HEARTBEAT_MODE={shlex.quote(heartbeat_mode)}",
        f"export GORGON_IDLE_TIMEOUT_SECONDS={int(idle_timeout_seconds)}",
        f"export GORGON_MAX_RUNTIME_SECONDS={int(max_runtime_seconds)}",
        f"export GORGON_VERIFY_TERMINATED={verify_flag}",
        "_GORGON_CLEANED_UP=0",
        "_GORGON_WATCHDOG_PID=''",
        "_GORGON_CHILD_PID=''",
        "",
        "_gorgon_flush_r2() {",
        '  if [ -n "${GORGON_R2_CKPT_URI}" ] && [ -d "${GORGON_LOCAL_CKPT_DIR}" ]; then',
        '    python3 -c "import os; from src.data.r2_sync import sync_checkpoint_to_r2; '
        'sync_checkpoint_to_r2(os.environ[\'GORGON_LOCAL_CKPT_DIR\'], os.environ[\'GORGON_R2_CKPT_URI\'])" || true',
        "  fi",
        "}",
        "",
        "_gorgon_terminate_pod() {",
        teardown_hook,
        "}",
        "",
        "_gorgon_on_exit() {",
        '  if [ "${_GORGON_CLEANED_UP}" = "1" ]; then',
        "    return 0",
        "  fi",
        "  _GORGON_CLEANED_UP=1",
        '  if [ -n "${_GORGON_WATCHDOG_PID}" ]; then',
        '    kill -TERM "${_GORGON_WATCHDOG_PID}" 2>/dev/null || true',
        '    wait "${_GORGON_WATCHDOG_PID}" 2>/dev/null || true',
        "  fi",
        '  if [ -n "${_GORGON_CHILD_PID}" ] && kill -0 "${_GORGON_CHILD_PID}" 2>/dev/null; then',
        '    kill -TERM "${_GORGON_CHILD_PID}" 2>/dev/null || true',
        '    wait "${_GORGON_CHILD_PID}" 2>/dev/null || true',
        "  fi",
        "  _gorgon_flush_r2",
        "  _gorgon_terminate_pod",
        "}",
        "",
        "trap '_gorgon_on_exit' EXIT TERM INT",
        "",
        f"({command.strip()}) &",
        "_GORGON_CHILD_PID=$!",
        "",
        'if [ "${GORGON_IDLE_TIMEOUT_SECONDS}" -gt 0 ] || [ "${GORGON_MAX_RUNTIME_SECONDS}" -gt 0 ]; then',
        "  (",
        "    _GORGON_SLEEP_PID=''",
        "    trap 'if [ -n \"${_GORGON_SLEEP_PID}\" ]; then kill \"${_GORGON_SLEEP_PID}\" 2>/dev/null || true; fi; exit 0' TERM INT EXIT",
        "    _gorgon_wd_start=$(date +%s)",
        "    while true; do",
        f"      sleep {poll_interval} &",
        "      _GORGON_SLEEP_PID=$!",
        '      wait "${_GORGON_SLEEP_PID}" 2>/dev/null || true',
        '      now=$(date +%s)',
        '      elapsed=$((now - _gorgon_wd_start))',
        '      if [ "${GORGON_MAX_RUNTIME_SECONDS}" -gt 0 ] && [ "${elapsed}" -ge "${GORGON_MAX_RUNTIME_SECONDS}" ]; then',
        '        echo "[gorgon-watchdog] runtime=${elapsed}s >= ${GORGON_MAX_RUNTIME_SECONDS}s; triggering self-termination"',
        '        if [ -n "${_GORGON_CHILD_PID}" ]; then kill -TERM "${_GORGON_CHILD_PID}" 2>/dev/null || true; fi',
        '        kill -TERM $$ 2>/dev/null || true',
        "        exit 0",
        "      fi",
        '      if [ "${GORGON_HEARTBEAT_MODE}" = "process" ]; then',
        '        if [ -n "${_GORGON_CHILD_PID}" ] && kill -0 "${_GORGON_CHILD_PID}" 2>/dev/null; then',
        '          if [ -n "${GORGON_HEARTBEAT_FILE}" ]; then',
        '            mkdir -p "$(dirname "${GORGON_HEARTBEAT_FILE}")" 2>/dev/null || true',
        '            touch "${GORGON_HEARTBEAT_FILE}" 2>/dev/null || true',
        "          fi",
        "          continue",
        "        else",
        "          exit 0",
        "        fi",
        "      fi",
        '      if [ "${GORGON_IDLE_TIMEOUT_SECONDS}" -gt 0 ]; then',
        '        if [ -f "${GORGON_HEARTBEAT_FILE}" ]; then',
        '          mtime=$(python3 -c "import os, sys; print(int(os.path.getmtime(sys.argv[1])))" "${GORGON_HEARTBEAT_FILE}" 2>/dev/null || echo "${now}")',
        "        else",
        '          mtime="${_gorgon_wd_start}"',
        "        fi",
        '        idle=$((now - mtime))',
        '        if [ "${idle}" -ge "${GORGON_IDLE_TIMEOUT_SECONDS}" ]; then',
        '          echo "[gorgon-watchdog] idle=${idle}s >= ${GORGON_IDLE_TIMEOUT_SECONDS}s; triggering self-termination"',
        '          if [ -n "${_GORGON_CHILD_PID}" ]; then kill -TERM "${_GORGON_CHILD_PID}" 2>/dev/null || true; fi',
        '          kill -TERM $$ 2>/dev/null || true',
        "          exit 0",
        "        fi",
        "      fi",
        "    done",
        "  ) &",
        "  _GORGON_WATCHDOG_PID=$!",
        "fi",
        "",
        'wait "${_GORGON_CHILD_PID}"',
        "_GORGON_RC=$?",
        'exit "${_GORGON_RC}"',
    ]
    return "\n".join(lines) + "\n"


def build_delta_569_offload_command(
    *,
    r2_bucket_uri: str = "s3://gorgon-training",
    workspace_dir: str = "/workspace/delta-569",
    tokenizer_uri: str | None = None,
    only_doc_sources: str = "nodejs-docs,nextjs-docs,docker-docs,llvm-docs",
    stage_a_sources: str = "stack-github-issues,finepdfs-edu,official-docs",
    stage_b_sources: str = "commitpackft,official-docs-anneal",
    stage1_uri: str | None = None,
    stage2_uri: str | None = None,
    stage3_uri: str | None = None,
    idle_timeout_seconds: int = 1800,
    max_runtime_seconds: int = 21600,
    verify_terminated: bool = True,
    python_bin: str = "python3",
) -> str:
    """Build a self-terminating RunPod offload script for the #569/#570 delta corpus build & R2 merge.

    Composes:
      1. `src.data.official_docs_stager` for the 4 new `UPSTREAM_OFFICIAL_DOCS` repos
      2. Stage A (`base-delta-569` -> AST-FIM 8k -> atomic merge into `stage1-8k`)
      3. Stage B (`anneal-delta-569` -> AST-FIM 32k -> atomic merge into `stage2-32k`)
      4. Stage B (`anneal-delta-569` -> AST-FIM 64k -> atomic merge into `stage3-64k`)
      5. Bounded-cache streaming smoke verification (`src.data.r2_shard_stream --verify-uri`)
         across `stage1-8k`, `stage2-32k`, and `stage3-64k`
    Wrapped with `heartbeat_mode="process"` and verified `TERMINATED` teardown on completion or failure.
    """
    import shlex

    root_uri = r2_bucket_uri.rstrip("/")
    tok_uri = tokenizer_uri or f"{root_uri}/tokenizer/tokenizer.json"
    docs_uri = f"{root_uri}/data/official-docs-delta-569"
    base_clean_uri = f"{root_uri}/data/cleaned/base-delta-569"
    anneal_clean_uri = f"{root_uri}/data/cleaned/anneal-delta-569"
    s1_uri = stage1_uri or f"{root_uri}/data/shards/stage1-8k"
    s2_uri = stage2_uri or f"{root_uri}/data/shards/stage2-32k"
    s3_uri = stage3_uri or f"{root_uri}/data/shards/stage3-64k"

    q = shlex.quote
    py = q(python_bin)
    ws = workspace_dir.rstrip("/")

    inner_steps = [
        "set -euo pipefail",
        f"mkdir -p {q(ws)}",
        (
            f"{py} -m src.data.official_docs_stager "
            f"--out {q(docs_uri)} "
            f"--only-doc-sources {q(only_doc_sources)}"
        ),
        (
            f"{py} scripts/build_corpus.py "
            f"--stage base --pretokenize --tokenize-pack "
            f"--only-sources {q(stage_a_sources)} "
            f"--official-docs-dir {q(docs_uri)} "
            f"--fim-mode ast --seq-len 8192 "
            f"--shard-prefix delta-569-stage1-part- "
            f"--tokenizer {q(tok_uri)} "
            f"--out {q(base_clean_uri)} "
            f"--shards-out {q(f'{ws}/shards/stage1-8k')} "
            f"--delta-merge-target {q(f'stage1-8k={s1_uri}')}"
        ),
        (
            f"{py} scripts/build_corpus.py "
            f"--stage anneal --pretokenize --tokenize-pack "
            f"--only-sources {q(stage_b_sources)} "
            f"--official-docs-dir {q(docs_uri)} "
            f"--fim-mode ast --seq-len 32768 "
            f"--shard-prefix delta-569-stage2-part- "
            f"--tokenizer {q(tok_uri)} "
            f"--out {q(anneal_clean_uri)} "
            f"--shards-out {q(f'{ws}/shards/stage2-32k')} "
            f"--delta-merge-target {q(f'stage2-32k={s2_uri}')}"
        ),
        (
            f"{py} scripts/build_corpus.py "
            f"--stage anneal --tokenize-pack "
            f"--from-cleaned {q(anneal_clean_uri)} "
            f"--only-sources {q(stage_b_sources)} "
            f"--fim-mode ast --seq-len 65536 "
            f"--shard-prefix delta-569-stage3-part- "
            f"--tokenizer {q(tok_uri)} "
            f"--out {q(f'{ws}/stage3-64k')} "
            f"--shards-out {q(f'{ws}/shards/stage3-64k')} "
            f"--delta-merge-target {q(f'stage3-64k={s3_uri}')}"
        ),
        (
            f"{py} -m src.data.r2_shard_stream "
            f"--verify-uri {q(s1_uri)} --seq-len 8192 --max-cache-shards 2"
        ),
        (
            f"{py} -m src.data.r2_shard_stream "
            f"--verify-uri {q(s2_uri)} --seq-len 32768 --max-cache-shards 2"
        ),
        (
            f"{py} -m src.data.r2_shard_stream "
            f"--verify-uri {q(s3_uri)} --seq-len 65536 --max-cache-shards 2"
        ),
    ]
    return build_self_terminating_command(
        "\n".join(inner_steps),
        local_ckpt_dir=ws,
        heartbeat_file=f"{ws}/heartbeat.json",
        heartbeat_mode="process",
        idle_timeout_seconds=idle_timeout_seconds,
        max_runtime_seconds=max_runtime_seconds,
        verify_terminated=verify_terminated,
    )


def build_sft_dpo_delta_569_offload_command(
    *,
    r2_bucket_uri: str = "s3://gorgon-training",
    tokenizer_uri: str | None = None,
    sft_out_uri: str | None = None,
    dpo_out_uri: str | None = None,
    sft_sources: tuple[str, ...] = ("oasst2", "aya_dataset", "taco_sft"),
    dpo_sources: tuple[str, ...] = ("oasst2", "helpsteer2"),
    seq_len: int = 8192,
    max_seq_len: int = 8192,
    workspace_dir: str = "/workspace/sft-dpo-delta-569",
    idle_timeout_seconds: int = 1800,
    max_runtime_seconds: int = 21600,
    verify_terminated: bool = True,
    python_bin: str = "python3",
) -> str:
    """Build a self-terminating RunPod offload script for #571 SFT & DPO delta-569 materialization.

    Composes `python3 -m src.data.posttrain_delta` over the clean-license #569 SFT (`oasst2`,
    `aya_dataset`, `taco_sft`) and DPO (`oasst2`, `helpsteer2`) sources using the frozen M12
    49,152-vocab tokenizer on R2, atomic payload-before-manifest publication, and `--verify`
    smoke validation through `SFTLoader`/`DPOLoader`, wrapped in `heartbeat_mode="process"` with
    verified `TERMINATED` teardown on completion or failure.
    """
    import shlex

    if not sft_sources:
        raise ValueError("sft_sources must contain at least one source")
    if not dpo_sources:
        raise ValueError("dpo_sources must contain at least one source")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError(f"seq_len must be a positive int, got {seq_len!r}")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}")
    if isinstance(max_runtime_seconds, bool) or not isinstance(max_runtime_seconds, int) or max_runtime_seconds <= 0:
        raise ValueError(f"max_runtime_seconds must be a positive int in process mode, got {max_runtime_seconds!r}")

    root_uri = r2_bucket_uri.rstrip("/")
    tok_uri = tokenizer_uri or f"{root_uri}/tokenizer/tokenizer.json"
    sft_uri = sft_out_uri or f"{root_uri}/data/sft/delta-569"
    dpo_uri = dpo_out_uri or f"{root_uri}/data/dpo/delta-569"

    q = shlex.quote
    py = q(python_bin)
    ws = workspace_dir.rstrip("/")
    sft_src_args = " ".join(q(s) for s in sft_sources)
    dpo_src_args = " ".join(q(s) for s in dpo_sources)

    inner_steps = [
        "set -euo pipefail",
        f"mkdir -p {q(ws)}",
        (
            f"{py} -m src.data.posttrain_delta "
            f"--sft-sources {sft_src_args} "
            f"--dpo-sources {dpo_src_args} "
            f"--tokenizer m12 "
            f"--tokenizer-uri {q(tok_uri)} "
            f"--seq-len {int(seq_len)} "
            f"--max-seq-len {int(max_seq_len)} "
            f"--sft-out {q(sft_uri)} "
            f"--dpo-out {q(dpo_uri)} "
            f"--verify"
        ),
    ]
    return build_self_terminating_command(
        "\n".join(inner_steps),
        local_ckpt_dir=ws,
        heartbeat_file=f"{ws}/heartbeat.json",
        heartbeat_mode="process",
        idle_timeout_seconds=idle_timeout_seconds,
        max_runtime_seconds=max_runtime_seconds,
        verify_terminated=verify_terminated,
    )


def build_rlvr_569_offload_command(
    *,
    r2_bucket_uri: str = "s3://gorgon-training",
    rlvr_out_uri: str | None = None,
    sources: tuple[str, ...] = (
        "swe_rebench_v2",
        "multi_swe_rl",
        "swe_gym_env",
        "swe_smith_env",
        "commit0",
        "ultraterminal",
    ),
    swe_smith_langs: tuple[str, ...] = ("python", "typescript", "rust"),
    eval_blocklist: str | None = None,
    max_per_source: int | None = None,
    preflight_engine: str = "docker",
    preflight_sample_per_stratum: int = 5,
    preflight_repeats: int = 2,
    preflight_timeout_s: float = 60.0,
    pull_missing_images: bool = False,
    workspace_dir: str = "/workspace/rlvr-569",
    idle_timeout_seconds: int = 1800,
    max_runtime_seconds: int = 21600,
    verify_terminated: bool = True,
    python_bin: str = "python3",
) -> str:
    """Build a self-terminating RunPod offload script for #572 RLVR 0.1.0-569 build & pre-flight.

    Composes `python3 -m src.data.rlvr_569` with multi-source ingestion, 5-benchmark Stage 6
    decontamination, stratified Docker/Podman sandbox pre-flight & quarantine, atomic
    payload-before-manifest R2 publication, and `--verify`, wrapped in `heartbeat_mode="process"`
    with verified `TERMINATED` teardown on completion or failure.
    """
    import math
    import shlex

    if not sources or any(not isinstance(s, str) or not s.strip() for s in sources):
        raise ValueError("sources must contain at least one non-empty RLVR source")
    if "swe_smith_env" in sources and (
        not swe_smith_langs or any(not isinstance(l, str) or not l.strip() for l in swe_smith_langs)
    ):
        raise ValueError("swe_smith_langs must contain at least one language when swe_smith_env is enabled")
    if preflight_engine not in ("docker", "podman", "auto"):
        raise ValueError(
            f"preflight_engine must be 'docker', 'podman', or 'auto', got {preflight_engine!r}"
        )
    if (
        isinstance(preflight_sample_per_stratum, bool)
        or not isinstance(preflight_sample_per_stratum, int)
        or preflight_sample_per_stratum < 1
    ):
        raise ValueError(
            f"preflight_sample_per_stratum must be an int >= 1, got {preflight_sample_per_stratum!r}"
        )
    if (
        isinstance(preflight_repeats, bool)
        or not isinstance(preflight_repeats, int)
        or preflight_repeats < 2
    ):
        raise ValueError(
            f"preflight_repeats must be an int >= 2, got {preflight_repeats!r}"
        )
    if (
        isinstance(preflight_timeout_s, bool)
        or not isinstance(preflight_timeout_s, (int, float))
        or not math.isfinite(float(preflight_timeout_s))
        or float(preflight_timeout_s) <= 0.0
    ):
        raise ValueError(
            f"preflight_timeout_s must be finite and > 0, got {preflight_timeout_s!r}"
        )
    if max_per_source is not None and (
        isinstance(max_per_source, bool)
        or not isinstance(max_per_source, int)
        or max_per_source < 1
    ):
        raise ValueError(f"max_per_source must be a positive int, got {max_per_source!r}")
    if (
        isinstance(max_runtime_seconds, bool)
        or not isinstance(max_runtime_seconds, int)
        or max_runtime_seconds <= 0
    ):
        raise ValueError(
            f"max_runtime_seconds must be a positive int in process mode, got {max_runtime_seconds!r}"
        )

    root_uri = r2_bucket_uri.rstrip("/")
    out_uri = rlvr_out_uri or f"{root_uri}/data/rlvr/0.1.0-569"

    q = shlex.quote
    py = q(python_bin)
    ws = workspace_dir.rstrip("/")
    src_args = " ".join(q(s) for s in sources)
    lang_args = " ".join(q(lang) for lang in swe_smith_langs)

    cmd_parts = [
        f"{py} -m src.data.rlvr_569",
        f"--sources {src_args}",
        f"--swe-smith-langs {lang_args}" if swe_smith_langs else "",
        f"--out {q(out_uri)}",
        f"--max-per-source {int(max_per_source)}" if max_per_source is not None else "",
        f"--eval-blocklist {q(eval_blocklist)}" if eval_blocklist else "",
        f"--preflight-engine {q(preflight_engine)}",
        f"--preflight-sample-per-stratum {int(preflight_sample_per_stratum)}",
        f"--preflight-repeats {int(preflight_repeats)}",
        f"--preflight-timeout-s {float(preflight_timeout_s):g}",
        "--pull-missing-images" if pull_missing_images else "",
        "--verify",
    ]
    rlvr_cmd = " ".join(part for part in cmd_parts if part)

    inner_steps = [
        "set -euo pipefail",
        f"mkdir -p {q(ws)}",
        rlvr_cmd,
    ]
    return build_self_terminating_command(
        "\n".join(inner_steps),
        local_ckpt_dir=ws,
        heartbeat_file=f"{ws}/heartbeat.json",
        heartbeat_mode="process",
        idle_timeout_seconds=idle_timeout_seconds,
        max_runtime_seconds=max_runtime_seconds,
        verify_terminated=verify_terminated,
    )


def find_active_pod_by_name(client: RunPodClient, name: str) -> dict[str, Any] | None:
    """Return the first active (non-terminated/non-stopped) pod matching `name`, or None (#441)."""
    for pod in client.get_pods():
        if pod.get("name") != name:
            continue
        status = _pod_status(pod)
        if status not in _INACTIVE_POD_STATUSES:
            return pod
    return None


def watch_pod(
    client: RunPodClient,
    tracker: LifecycleTracker,
    pod_id: str,
    max_runtime_hours: float | None = None,
    max_budget: float | None = None,
    idle_timeout_minutes: float | None = None,
    auto_action: str | None = None,
    poll_interval: int = 30,
    once: bool = False,
    dry_run: bool = False,
    heartbeat_uri: str | None = None,
    provider: str | None = None,
) -> int:
    """Watch a pod and enforce lifecycle limits (max runtime, budget cap, idle timeout).

    Returns:
        0 if watching completed or limits healthy
        1 if pod not found or API error
        2 if limit breached and action executed
    """
    record = tracker.get_pod(pod_id, provider=provider)
    if record is None:
        record = tracker.track_pod(pod_id, provider=provider)

    if max_runtime_hours is not None:
        record["max_runtime_seconds"] = max_runtime_hours * 3600.0
    if max_budget is not None:
        record["max_budget_usd"] = max_budget
    if idle_timeout_minutes is not None:
        record["idle_timeout_seconds"] = idle_timeout_minutes * 60.0
    if auto_action is not None:
        record["auto_action"] = auto_action
    tracker.save()

    while True:
        try:
            info = client.get_pod(pod_id)
        except Exception as e:
            print(f"Error fetching status for pod {pod_id}: {e}", file=sys.stderr)
            return 1

        if not info:
            print(f"Pod {pod_id} not found on RunPod.")
            tracker.update_status(pod_id, "NOT_FOUND", provider=provider)
            return 1

        desired_status = _pod_status(info)
        if desired_status in ("TERMINATED", "EXITED"):
            print(f"Pod {pod_id} has terminated ({desired_status}).")
            tracker.update_status(pod_id, desired_status, provider=provider)
            return 0
        if desired_status == "STOPPED" and record.get("auto_action") == "stop":
            print(f"Pod {pod_id} is stopped.")
            tracker.update_status(pod_id, "STOPPED", provider=provider)
            return 0

        runtime_dict = info.get("runtime") or {}
        uptime = runtime_dict.get("uptimeInSeconds")
        if uptime is None:
            uptime = info.get("uptimeSeconds")
        if uptime is None:
            uptime = max(0.0, time.time() - float(record.get("started_at", time.time())))
        else:
            uptime = float(uptime)

        cost_per_hr = info.get("costPerHr")
        if cost_per_hr is None:
            cost_per_hr = (info.get("machine") or {}).get("costPerHr")
        if cost_per_hr is None:
            cost_per_hr = record.get("cost_per_hr", 0.44)
        cost_per_hr = float(cost_per_hr)

        now = time.time()
        if heartbeat_uri:
            try:
                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from src.data.r2_sync import read_json_if_exists

                remote_hb = read_json_if_exists(heartbeat_uri)
                if isinstance(remote_hb, dict):
                    raw_ts = remote_hb.get("timestamp")
                    if (
                        isinstance(raw_ts, (int, float))
                        and not isinstance(raw_ts, bool)
                        and raw_ts == raw_ts  # finite check (NaN != NaN)
                        and float(raw_ts) != float("inf")
                        and float(raw_ts) != float("-inf")
                    ):
                        remote_ts = float(raw_ts)
                        baseline_ts = float(
                            record.get("last_heartbeat") or record.get("started_at") or 0.0
                        )
                        if remote_ts > 0.0 and remote_ts > baseline_ts:
                            tracker.record_heartbeat(pod_id, timestamp=remote_ts, provider=provider)
                            record = tracker.get_pod(pod_id, provider=provider) or record
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[warn] Failed to read remote heartbeat {heartbeat_uri}: {exc}",
                    file=sys.stderr,
                )

        is_breached, reason, details = evaluate_limits(record, uptime, cost_per_hr, now=now)

        if is_breached and reason:
            action = record.get("auto_action", "terminate")
            spend = (uptime / 3600.0) * cost_per_hr
            print(f"\n[ALERT] Limit breached for pod {pod_id}!")
            print(f"  Reason: {reason}")
            print(f"  Details: {details}")
            print(f"  Enforcing action: {action} (dry_run={dry_run})")
            if not dry_run:
                if action == "stop":
                    client.stop_pod(pod_id)
                else:
                    client.terminate_pod(pod_id)
                tracker.update_status(
                    pod_id, reason, action_taken=action, spend=spend, runtime=uptime, provider=provider
                )
            else:
                tracker.update_status(
                    pod_id,
                    f"DRY_RUN_{reason}",
                    action_taken=f"DRY_RUN_{action}",
                    spend=spend,
                    runtime=uptime,
                    provider=provider,
                )
            return 2

        spend = (uptime / 3600.0) * cost_per_hr
        last_hb = float(record.get("last_heartbeat") or record.get("started_at") or now)
        idle_s = max(0.0, now - last_hb)
        budget_str = (
            f"${spend:.2f}/${record.get('max_budget_usd', 0.0):.2f}"
            if record.get("max_budget_usd")
            else f"${spend:.2f}"
        )
        idle_str = (
            f"{idle_s:.0f}s/{record.get('idle_timeout_seconds', 0.0):.0f}s"
            if record.get("idle_timeout_seconds")
            else f"{idle_s:.0f}s"
        )
        print(
            f"Pod {pod_id} healthy: status={desired_status} | uptime={uptime:.0f}s | "
            f"spend={budget_str} | idle={idle_str}"
        )

        if once:
            return 0
        time.sleep(poll_interval)


class _ProviderClientAdapter:
    """Adapt a `ComputeProvider` to the minimal pod-client interface expected by `watch_pod()`."""

    def __init__(self, provider: ComputeProvider) -> None:
        self.provider = provider

    def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        info = self.provider.get_instance(pod_id)
        if info is None:
            return None
        ports = []
        if info.ssh_host and info.ssh_port:
            ports.append({"privatePort": 22, "publicPort": info.ssh_port, "ip": info.ssh_host})
        cost_per_hr = info.cost_per_hr if info.cost_per_hr > 0 else None
        uptime_seconds = info.uptime_seconds if info.uptime_seconds > 0 else None
        return {
            "id": info.instance_id,
            "name": info.name,
            "status": info.status,
            "desiredStatus": info.status,
            "costPerHr": cost_per_hr,
            "uptimeSeconds": uptime_seconds,
            "gpuDisplayName": info.gpu,
            "gpuCount": info.gpu_count,
            "runtime": {"uptimeInSeconds": uptime_seconds, "ports": ports},
        }

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        return self.provider.stop_instance(pod_id)

    def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        return self.provider.terminate_instance(pod_id)


def _print_offers_table(offers: list[GpuOffer], *, gpu_count: int = 1) -> None:
    if not offers:
        print("No matching GPU offers found.")
        return
    print(
        f"{'Provider':<11} {'GPU':<24} {'ID':<22} {'GPUs':<5} {'VRAM':<7} "
        f"{'Rate/hr':<10} {'Tier':<10} {'Stock':<10} {'Region'}"
    )
    print("-" * 116)
    for o in offers:
        vram_str = f"{o.vram_gb}GB" if o.vram_gb is not None else "-"
        stock_str = o.stock_status or ("Yes" if o.in_stock else "-")
        region_str = o.region or "-"
        print(
            f"{o.provider:<11} {o.gpu_type[:24]:<24} {o.gpu_id[:22]:<22} "
            f"{f'{o.gpu_count}x':<5} {vram_str:<7} ${o.hourly_rate_usd:<9.2f} "
            f"{o.cloud_type:<10} {stock_str:<10} {region_str}"
        )


def select_in_stock_provider_candidate(
    provider_names: list[str],
    candidates: list[dict[str, Any]],
    *,
    env: dict[str, str],
    cloud_type: str = "ALL",
    provider_factory: Any = None,
) -> tuple[tuple[str, ComputeProvider, dict[str, Any], GpuOffer] | None, list[dict[str, Any]]]:
    """Try `(provider, candidate)` pairs in provider-first order, returning the first in-stock match."""
    factory = provider_factory or get_provider
    checked: list[dict[str, Any]] = []
    for pname in provider_names:
        norm_name = normalize_provider_name(pname)
        env_var = PROVIDER_API_KEY_ENV.get(norm_name)
        if env_var and not (env.get(env_var) or "").strip():
            checked.append(
                {
                    "provider": norm_name,
                    "template": None,
                    "gpu": None,
                    "gpu_count": None,
                    "in_stock": False,
                    "reason": f"missing {env_var}",
                }
            )
            continue
        try:
            provider = factory(norm_name, env=env)
        except Exception as exc:
            checked.append(
                {
                    "provider": norm_name,
                    "template": None,
                    "gpu": None,
                    "gpu_count": None,
                    "in_stock": False,
                    "reason": f"error: {exc}",
                }
            )
            continue
        if not provider.capabilities.supports_api_provision:
            checked.append(
                {
                    "provider": norm_name,
                    "template": None,
                    "gpu": None,
                    "gpu_count": None,
                    "in_stock": False,
                    "reason": "provider does not support API provisioning",
                }
            )
            continue
        for cand in candidates:
            cnt = int(cand["gpu_count"])
            gpu_id = str(cand["gpu"])
            cand_cloud = str(cand.get("cloud_type") or cloud_type)
            try:
                offers = provider.list_prices(
                    gpu_filter=gpu_id,
                    gpu_count=cnt,
                    cloud_type=cand_cloud,
                    in_stock_only=True,
                )
            except Exception as exc:
                checked.append(
                    {
                        "provider": norm_name,
                        "template": cand.get("template"),
                        "gpu": gpu_id,
                        "gpu_count": cnt,
                        "cloud_type": cand_cloud,
                        "in_stock": False,
                        "hourly_rate_usd": None,
                        "reason": f"error: {exc}",
                    }
                )
                break
            in_stock = bool(offers)
            best = offers[0] if offers else None
            checked.append(
                {
                    "provider": norm_name,
                    "template": cand.get("template"),
                    "gpu": gpu_id,
                    "gpu_count": cnt,
                    "cloud_type": cand_cloud,
                    "in_stock": in_stock,
                    "hourly_rate_usd": best.hourly_rate_usd if best else None,
                    "reason": None if in_stock else "out of stock",
                }
            )
            if best is not None:
                selected = dict(cand)
                selected["approx_hourly_cost"] = best.hourly_rate_usd
                selected["stock_status"] = best.stock_status or "Available"
                return (norm_name, provider, selected, best), checked
    return None, checked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    # Launch
    p_launch = sub.add_parser("launch", help="Launch a cloud GPU instance")
    p_launch.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default="runpod",
        help="Compute provider (default: runpod)",
    )
    p_launch.add_argument(
        "--fallback-providers",
        default=None,
        help="Comma-separated providers to try in order if the primary provider is out of stock (e.g. 'runpod,shadeform,vast')",
    )
    p_launch.add_argument("--template", choices=list(POD_TEMPLATES.keys()), help="Hardware template preset")
    p_launch.add_argument("--name", help="Pod name (default from RUNPOD_POD_NAME or 'gorgon-cuda-poc')")
    p_launch.add_argument("--gpu", help="GPU type ID (default from RUNPOD_GPU_TYPE or template)")
    p_launch.add_argument("--gpu-count", type=int, help="Number of GPUs per pod (default from template or 1)")
    p_launch.add_argument("--network-volume-id", help="Optional RunPod network volume ID to attach")
    p_launch.add_argument("--image", help="Docker image (default from RUNPOD_IMAGE_NAME or template)")
    p_launch.add_argument(
        "--prebaked-image",
        action="store_true",
        default=False,
        help="Use the pre-baked Gorgon CUDA spot image (< 90s cold start)",
    )
    p_launch.add_argument(
        "--wrap-command",
        default=None,
        help="Optional in-pod command wrapped with EXIT trap + internal idle watchdog self-termination",
    )
    p_launch.add_argument(
        "--heartbeat-mode",
        choices=("file", "process"),
        default="file",
        help="In-pod watchdog heartbeat mode: 'file' (training heartbeat.json) or 'process' (data-pipeline liveness; #570)",
    )
    p_launch.add_argument(
        "--r2-ckpt-uri",
        default=None,
        help="Optional R2 checkpoint URI flushed by the in-pod EXIT trap before self-termination",
    )
    p_launch.add_argument("--volume-gb", type=int, help="Volume size in GB (0 = standalone, default 0)")
    p_launch.add_argument("--disk-gb", type=int, help="Container disk in GB (default from template or 50)")
    p_launch.add_argument("--cloud-type", choices=("ALL", "COMMUNITY", "SECURE"), help="Cloud type")
    p_launch.add_argument(
        "--check-stock",
        action="store_true",
        default=False,
        help="Verify live stock before provisioning (fail fast if out of stock)",
    )
    p_launch.add_argument(
        "--fallback-templates",
        default=None,
        help="Comma-separated hardware template keys to try in order if the primary template/GPU is out of stock (e.g. '8x-a100-sxm4,4x-a100-sxm4')",
    )
    p_launch.add_argument("--recipe", default=None, help="Optional SkyPilot YAML recipe path (for --provider skypilot)")
    p_launch.add_argument("--max-runtime-hours", type=float, help="Max runtime in hours before auto stop/terminate")
    p_launch.add_argument(
        "--max-runtime-seconds",
        type=int,
        default=None,
        help="In-pod watchdog hard runtime cap in seconds (overrides --max-runtime-hours for --wrap-command; defaults to 21600 in --heartbeat-mode process)",
    )
    p_launch.add_argument("--max-budget", type=float, help="Max budget in USD before auto stop/terminate")
    p_launch.add_argument("--idle-timeout", type=float, help="Idle timeout in minutes before auto stop/terminate")
    p_launch.add_argument(
        "--auto-action",
        choices=("stop", "terminate"),
        help="Action on limit breach (default from RUNPOD_AUTO_ACTION or 'terminate')",
    )
    p_launch.add_argument(
        "--wait",
        action="store_true",
        default=True,
        help="Wait until pod is RUNNING and print SSH command (default: True)",
    )
    p_launch.add_argument(
        "--no-wait",
        action="store_false",
        dest="wait",
        help="Do not wait for pod to become RUNNING",
    )
    p_launch.add_argument(
        "--watch",
        action="store_true",
        default=False,
        help="Enter lifecycle watch loop immediately after launch",
    )
    p_launch.add_argument(
        "--force-new",
        action="store_true",
        default=False,
        help="Provision a new pod even if an active pod with the same name already exists",
    )

    # List
    p_list = sub.add_parser("list", help="List active instances")
    p_list.add_argument("--provider", choices=VALID_PROVIDERS, default="runpod", help="Compute provider (default: runpod)")
    p_list.add_argument("--json", action="store_true", help="Output raw JSON")

    # Status
    p_status = sub.add_parser("status", help="Get instance status and lifecycle limits")
    p_status.add_argument("pod_id", help="Instance / Pod ID")
    p_status.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Compute provider (default: tracked provider or runpod)")
    p_status.add_argument("--json", action="store_true", help="Output raw JSON")

    # Heartbeat
    p_hb = sub.add_parser("heartbeat", help="Record activity heartbeat for pod")
    p_hb.add_argument("pod_id", help="Pod ID")
    p_hb.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Compute provider (default: tracked provider or runpod)")
    p_hb.add_argument("--timestamp", type=float, default=None, help="Explicit epoch timestamp")

    # Watch
    p_watch = sub.add_parser("watch", help="Watch instance and enforce automated lifecycle limits")
    p_watch.add_argument("pod_id", help="Instance / Pod ID")
    p_watch.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Compute provider (default: tracked provider or runpod)")
    p_watch.add_argument("--max-runtime-hours", type=float, help="Max runtime in hours")
    p_watch.add_argument("--max-budget", type=float, help="Max budget in USD")
    p_watch.add_argument("--idle-timeout", type=float, help="Idle timeout in minutes")
    p_watch.add_argument("--auto-action", choices=("stop", "terminate"), help="Action on limit breach")
    p_watch.add_argument("--poll-interval", type=int, default=30, help="Polling interval in seconds (default: 30)")
    p_watch.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Evaluate limits once and exit (exit code 2 if breached, 0 if healthy)",
    )
    p_watch.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Report breaches without executing stop or terminate",
    )
    p_watch.add_argument(
        "--heartbeat-uri",
        type=str,
        default=None,
        help="Optional remote fsspec/R2 URI for training heartbeat.json ingestion",
    )

    # Stop
    p_stop = sub.add_parser("stop", help="Stop instance (preserves disk, pauses compute billing)")
    p_stop.add_argument("pod_id", help="Instance / Pod ID")
    p_stop.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Compute provider (default: tracked provider or runpod)")

    # Terminate
    p_term = sub.add_parser("terminate", help="Terminate instance (ceases all billing)")
    p_term.add_argument("pod_id", help="Instance / Pod ID")
    p_term.add_argument("--provider", choices=VALID_PROVIDERS, default=None, help="Compute provider (default: tracked provider or runpod)")

    # Templates
    p_tmpl = sub.add_parser("templates", help="List formalized hardware templates")
    p_tmpl.add_argument("--json", action="store_true", help="Output JSON")

    # Prices
    p_prices = sub.add_parser("prices", help="Query live GPU pricing and stock across providers")
    p_prices.add_argument(
        "--provider",
        choices=("runpod", "shadeform", "vast", "all"),
        default="runpod",
        help="Compute provider or 'all' to compare all configured providers (default: runpod)",
    )
    p_prices.add_argument("--filter", dest="gpu_filter", help="Case-insensitive substring filter on GPU name or ID")
    p_prices.add_argument("--gpu-count", type=int, default=1, help="GPU count for stock and multi-GPU rate check (default: 1)")
    p_prices.add_argument(
        "--cloud-type",
        choices=("ALL", "COMMUNITY", "SECURE"),
        default="ALL",
        help="Cloud tier for stock filtering and sorting (default: ALL)",
    )
    p_prices.add_argument(
        "--in-stock",
        action="store_true",
        default=False,
        help="Down-select to only GPUs currently in stock for --gpu-count and --cloud-type",
    )
    p_prices.add_argument("--json", action="store_true", help="Output raw JSON")

    # Colab Bootstrap
    p_colab = sub.add_parser(
        "colab-bootstrap",
        help="Generate a reproducible single-GPU Google Colab .ipynb notebook or .sh bootstrap script",
    )
    p_colab.add_argument("--config", default="config/code-small-poc.yaml", help="Model YAML config path")
    p_colab.add_argument("--gpu-count", type=int, default=1, help="GPU count (Colab only supports 1)")
    p_colab.add_argument(
        "--workload",
        choices=("poc", "sft", "dpo", "eval", "rlvr"),
        default="poc",
        help="Workload type (rlvr is rejected because Colab lacks Docker)",
    )
    p_colab.add_argument("--r2-ckpt-uri", default=None, help="Optional R2 checkpoint URI for resume/sync")
    p_colab.add_argument("--format", dest="fmt", choices=("ipynb", "sh"), default="ipynb", help="Output format (default: ipynb)")
    p_colab.add_argument("--out", type=Path, default=None, help="Output file path (prints to stdout if omitted)")

    args = ap.parse_args()

    # Templates command requires no API credentials
    if args.command == "templates":
        if args.json:
            print(json.dumps(POD_TEMPLATES, indent=2))
            return
        print(f"{'Template':<14} {'GPUs':<5} {'GPU':<28} {'Disk/Vol':<10} {'CUDA':<8} {'Cost/hr':<9} {'Description'}")
        print("-" * 114)
        for key, tmpl in POD_TEMPLATES.items():
            disk_str = f"{tmpl['disk_gb']}/{tmpl['volume_gb']}GB"
            cost_str = f"${tmpl['approx_hourly_cost']:.2f}"
            gpus_str = f"{tmpl.get('gpu_count', 1)}x"
            print(
                f"{key:<14} {gpus_str:<5} {tmpl['gpu']:<28} "
                f"{disk_str:<10} "
                f"{tmpl['cuda_version']:<8} "
                f"{cost_str:<9} "
                f"{tmpl['description']}"
            )
        return

    # Colab bootstrap requires no API credentials
    if args.command == "colab-bootstrap":
        colab = ColabProvider()
        try:
            rendered = colab.generate_bootstrap(
                config_path=args.config,
                gpu_count=args.gpu_count,
                workload=args.workload,
                r2_ckpt_uri=args.r2_ckpt_uri,
                fmt=args.fmt,
            )
        except ValueError as exc:
            print(f"Colab validation error: {exc}", file=sys.stderr)
            sys.exit(2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
            print(f"Wrote Google Colab bootstrap ({args.fmt}) to {args.out}")
        else:
            print(rendered, end="")
        return

    tracker = LifecycleTracker()

    # Heartbeat command requires no API credentials
    if args.command == "heartbeat":
        tracker.record_heartbeat(args.pod_id, timestamp=args.timestamp, provider=args.provider)
        print(f"Recorded activity heartbeat for pod {args.pod_id}.")
        return

    env = load_env()

    def _make_runpod_client() -> RunPodClient:
        api_key = env.get("RUNPOD_API_KEY")
        if not api_key:
            sys.exit("RUNPOD_API_KEY not found in .env or environment.")
        api_mode = (env.get("RUNPOD_API_MODE") or "rest").strip().lower()
        api_url = (env.get("RUNPOD_API_BASE_URL") or "https://api.runpod.io").strip()
        return RunPodClient(api_key=api_key, api_url=api_url, api_mode=api_mode)

    def _resolve_pod_provider(explicit_provider: str | None, pod_id: str | None = None) -> str:
        if explicit_provider:
            return normalize_provider_name(explicit_provider)
        if pod_id:
            rec = tracker.get_pod(pod_id)
            if rec and rec.get("provider"):
                return normalize_provider_name(str(rec["provider"]))
        return "runpod"

    if args.command == "prices":
        if args.gpu_count < 1:
            ap.error(f"--gpu-count must be >= 1, got {args.gpu_count}")

        if args.provider == "all":
            configured = list_configured_providers(env=env, candidates=API_PRICE_PROVIDERS)
            skipped = [p for p in API_PRICE_PROVIDERS if p not in configured]
            if skipped and not args.json:
                for sp in skipped:
                    env_var = PROVIDER_API_KEY_ENV.get(sp, "")
                    print(f"[skip] {sp}: {env_var} not set", file=sys.stderr)
            if not configured:
                sys.exit(
                    "No cloud provider API keys configured. Set at least one of: "
                    + ", ".join(PROVIDER_API_KEY_ENV.values())
                )
            all_offers: list[GpuOffer] = []
            failed_providers: list[str] = []
            for pname in configured:
                try:
                    prov = get_provider(pname, env=env)
                    all_offers.extend(
                        prov.list_prices(
                            gpu_filter=args.gpu_filter,
                            gpu_count=args.gpu_count,
                            cloud_type=args.cloud_type,
                            in_stock_only=args.in_stock,
                        )
                    )
                except Exception as exc:
                    failed_providers.append(f"{pname}: {exc}")
                    print(f"[warn] {pname}: {exc}", file=sys.stderr)
            if failed_providers and len(failed_providers) == len(configured):
                sys.exit("All configured cloud providers failed to return pricing: " + "; ".join(failed_providers))
            all_offers.sort(key=lambda o: (o.hourly_rate_usd, o.provider, o.gpu_type))
            if args.json:
                print(json.dumps([o.to_dict() for o in all_offers], indent=2))
                return
            _print_offers_table(all_offers, gpu_count=args.gpu_count)
            return

        if args.provider != "runpod":
            try:
                prov = get_provider(args.provider, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            offers = prov.list_prices(
                gpu_filter=args.gpu_filter,
                gpu_count=args.gpu_count,
                cloud_type=args.cloud_type,
                in_stock_only=args.in_stock,
            )
            if args.json:
                print(json.dumps([o.to_dict() for o in offers], indent=2))
                return
            _print_offers_table(offers, gpu_count=args.gpu_count)
            return

        client = _make_runpod_client()
        gpus = client.get_gpu_prices(
            gpu_filter=args.gpu_filter,
            gpu_count=args.gpu_count,
            cloud_type=args.cloud_type,
            in_stock_only=args.in_stock,
        )
        if args.json:
            print(json.dumps(gpus, indent=2))
            return
        if not gpus:
            stock_note = f" in stock ({args.gpu_count}x, {args.cloud_type})" if args.in_stock else ""
            if args.gpu_filter and args.gpu_filter.strip():
                print(f"No GPUs{stock_note} matched filter {args.gpu_filter!r}.")
            elif args.in_stock:
                print(f"No GPUs currently in stock for {args.gpu_count}x ({args.cloud_type}).")
            else:
                print("No GPU types returned by RunPod.")
            return
        cnt_label = f"{args.gpu_count}x Comm/hr"
        print(
            f"{'GPU':<18} {'RunPod ID':<32} {'VRAM':<7} {'Comm/hr':<9} {'CommStk':<9} "
            f"{'Sec/hr':<9} {'SecStk':<9} {cnt_label}"
        )
        print("-" * 108)
        spot_count = 0
        for g in gpus:
            comm = _parse_positive_float(g.get("communityPrice"))
            sec = _parse_positive_float(g.get("securePrice"))
            if (
                _parse_positive_float(g.get("communitySpotPrice")) is not None
                or _parse_positive_float(g.get("secureSpotPrice")) is not None
            ):
                spot_count += 1
            comm_str = f"${comm:.2f}" if comm is not None else "-"
            sec_str = f"${sec:.2f}" if sec is not None else "-"
            comm_stock = _stock_status_label(g.get("communityLowest")) or "-"
            sec_stock = _stock_status_label(g.get("secureLowest")) or "-"
            comm_nx = f"${comm * args.gpu_count:.2f}" if comm is not None else "-"
            vram_str = _format_vram_gb(g.get("memoryInGb"))
            print(
                f"{str(g.get('displayName') or ''):<18} "
                f"{str(g.get('id') or ''):<32} "
                f"{vram_str:<7} {comm_str:<9} {comm_stock:<9} "
                f"{sec_str:<9} {sec_stock:<9} {comm_nx}"
            )
        if spot_count == 0:
            print("\nNote: RunPod currently exposes 0 GPUs with spot pricing; use --cloud-type COMMUNITY for lowest rates.")
        return

    if args.command == "list":
        provider_name = _resolve_pod_provider(args.provider)
        if provider_name != "runpod":
            try:
                prov = get_provider(provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            instances = prov.list_instances()
            if args.json:
                print(json.dumps([i.to_dict() for i in instances], indent=2))
                return
            print(f"Active {provider_name} instances ({len(instances)}):")
            for inst in instances:
                rec = tracker.get_pod(inst.instance_id, provider=provider_name)
                extra = ""
                if rec:
                    spend = rec.get("total_spend_usd", 0.0)
                    limit = rec.get("max_budget_usd", 0.0)
                    extra = f" | Tracked Spend: ${spend:.2f} (Cap: ${limit:.2f})"
                print(
                    f"  - ID: {inst.instance_id} | Name: {inst.name} | "
                    f"Status: {inst.status} | GPU: {inst.gpu_count}x {inst.gpu}{extra}"
                )
            return

        client = _make_runpod_client()
        pods = client.get_pods()
        if args.json:
            print(json.dumps(pods, indent=2))
            return
        print(f"Active pods ({len(pods)}):")
        for p in pods:
            pid = p.get("id")
            gpu_name = _pod_gpu_name(p)
            pod_status = _pod_status(p) or "UNKNOWN"
            rec = tracker.get_pod(pid) if pid else None
            extra = ""
            if rec:
                spend = rec.get("total_spend_usd", 0.0)
                limit = rec.get("max_budget_usd", 0.0)
                extra = f" | Tracked Spend: ${spend:.2f} (Cap: ${limit:.2f})"
            print(
                f"  - ID: {pid} | Name: {p.get('name')} | "
                f"Status: {pod_status} | GPU: {gpu_name}{extra}"
            )
        return

    if args.command == "status":
        provider_name = _resolve_pod_provider(args.provider, args.pod_id)
        if provider_name != "runpod":
            try:
                prov = get_provider(provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            inst = prov.get_instance(args.pod_id)
            if not inst:
                sys.exit(f"Instance {args.pod_id} not found on {provider_name}.")
            if args.json:
                print(json.dumps(inst.to_dict(), indent=2))
                return
            rec = tracker.get_pod(args.pod_id, provider=provider_name) or {}
            rate = inst.cost_per_hr or float(rec.get("cost_per_hr", 0.0))
            spend = (float(inst.uptime_seconds) / 3600.0) * float(rate)
            print(f"=== {provider_name.title()} Instance Status ===")
            print(f"Instance ID:        {inst.instance_id}")
            print(f"Provider:           {inst.provider}")
            print(f"Name:               {inst.name}")
            print(f"Status:             {inst.status}")
            print(f"GPU:                {inst.gpu_count}x {inst.gpu}")
            print(f"Hourly Rate:        ${float(rate):.2f}/hr")
            print(f"Uptime:             {inst.uptime_seconds:.0f}s ({inst.uptime_seconds / 3600.0:.2f}h)")
            print(f"Estimated Spend:    ${spend:.2f}")
            if inst.ssh_host and inst.ssh_port:
                print(f"SSH:                ssh {inst.ssh_user}@{inst.ssh_host} -p {inst.ssh_port}")
            return

        client = _make_runpod_client()
        pod = client.get_pod(args.pod_id)
        if not pod:
            sys.exit(f"Pod {args.pod_id} not found.")
        if args.json:
            print(json.dumps(pod, indent=2))
            return
        rec = tracker.get_pod(args.pod_id) or {}
        runtime_dict = pod.get("runtime") or {}
        uptime = runtime_dict.get("uptimeInSeconds") or pod.get("uptimeSeconds") or 0
        rate = pod.get("costPerHr") or (pod.get("machine") or {}).get("costPerHr") or rec.get("cost_per_hr", 0.44)
        spend = (float(uptime) / 3600.0) * float(rate)
        now = time.time()
        last_hb = float(rec.get("last_heartbeat") or rec.get("started_at") or now)
        idle_s = max(0.0, now - last_hb)

        print("=== RunPod Instance Status ===")
        print(f"Pod ID:             {pod.get('id')}")
        print(f"Name:               {pod.get('name')}")
        print(f"Status:             {_pod_status(pod) or 'UNKNOWN'}")
        print(f"GPU:                {_pod_gpu_name(pod)}")
        print(f"Hourly Rate:        ${float(rate):.2f}/hr")
        print(f"Uptime:             {uptime}s ({uptime / 3600.0:.2f}h)")
        print(f"Estimated Spend:    ${spend:.2f}")
        print(f"Last Heartbeat:     {idle_s:.0f}s ago")
        if rec:
            print("--- Lifecycle Guard Limits ---")
            print(f"Max Budget:         ${float(rec.get('max_budget_usd', 0.0)):.2f}")
            print(f"Max Runtime:        {float(rec.get('max_runtime_seconds', 0.0)) / 3600.0:.2f}h")
            print(f"Idle Timeout:       {float(rec.get('idle_timeout_seconds', 0.0)) / 60.0:.1f}m")
            print(f"Auto Action:        {rec.get('auto_action')}")
            print(f"Tracker Status:     {rec.get('status')}")
            if rec.get("action_taken"):
                print(f"Action Executed:    {rec.get('action_taken')}")
        return

    if args.command == "stop":
        provider_name = _resolve_pod_provider(args.provider, args.pod_id)
        if provider_name != "runpod":
            try:
                prov = get_provider(provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            print(f"Stopping {provider_name} instance {args.pod_id}...")
            res = prov.stop_instance(args.pod_id)
            tracker.update_status(args.pod_id, "STOPPED", action_taken="stop", provider=provider_name)
            print("Result:", res)
            return
        client = _make_runpod_client()
        print(f"Stopping pod {args.pod_id}...")
        res = client.stop_pod(args.pod_id)
        tracker.update_status(args.pod_id, "STOPPED", action_taken="stop")
        print("Result:", res)
        return

    if args.command == "terminate":
        provider_name = _resolve_pod_provider(args.provider, args.pod_id)
        if provider_name != "runpod":
            try:
                prov = get_provider(provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            print(f"Terminating {provider_name} instance {args.pod_id}...")
            res = prov.terminate_instance(args.pod_id)
            tracker.update_status(args.pod_id, "TERMINATED", action_taken="terminate", provider=provider_name)
            print("Result:", res)
            return
        client = _make_runpod_client()
        print(f"Terminating pod {args.pod_id}...")
        res = client.terminate_pod(args.pod_id)
        tracker.update_status(args.pod_id, "TERMINATED", action_taken="terminate")
        print("Result:", res)
        return

    if args.command == "watch":
        provider_name = _resolve_pod_provider(args.provider, args.pod_id)
        if provider_name != "runpod":
            try:
                prov = get_provider(provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))
            watch_client: Any = _ProviderClientAdapter(prov)
        else:
            watch_client = _make_runpod_client()
        code = watch_pod(
            client=watch_client,
            tracker=tracker,
            pod_id=args.pod_id,
            max_runtime_hours=args.max_runtime_hours,
            max_budget=args.max_budget,
            idle_timeout_minutes=args.idle_timeout,
            auto_action=args.auto_action,
            poll_interval=args.poll_interval,
            once=args.once,
            dry_run=args.dry_run,
            heartbeat_uri=args.heartbeat_uri,
            provider=provider_name,
        )
        sys.exit(code)

    if args.command == "launch":
        # Resolve defaults from template, environment, and CLI flags
        tmpl_key = args.template or env.get("RUNPOD_TEMPLATE")
        tmpl = POD_TEMPLATES.get(tmpl_key, {}) if tmpl_key else {}

        name = args.name or env.get("RUNPOD_POD_NAME") or env.get("RUNPOD_DEFAULT_NAME") or "gorgon-cuda-poc"
        gpu = args.gpu or env.get("RUNPOD_GPU_TYPE") or tmpl.get("gpu") or "NVIDIA GeForce RTX 4090"
        gpu_count = (
            args.gpu_count
            if args.gpu_count is not None
            else int(env.get("RUNPOD_GPU_COUNT") or tmpl.get("gpu_count", 1))
        )
        if gpu_count < 1:
            ap.error(f"--gpu-count must be >= 1, got {gpu_count}")
        network_volume_id = args.network_volume_id or env.get("RUNPOD_NETWORK_VOLUME_ID") or None
        tmpl_gpu_count = int(tmpl.get("gpu_count", 1)) if tmpl else 1
        tmpl_cost = float(tmpl.get("approx_hourly_cost", 0.44)) if tmpl else 0.44
        estimated_hourly_rate = (
            tmpl_cost
            if gpu_count == tmpl_gpu_count
            else round((tmpl_cost / max(1, tmpl_gpu_count)) * gpu_count, 4)
        )
        image = (
            args.image
            or (PREBAKED_SPOT_IMAGE if getattr(args, "prebaked_image", False) else None)
            or env.get("RUNPOD_IMAGE_NAME")
            or tmpl.get("image")
            or DEFAULT_PYTORCH_IMAGE
        )
        volume_gb = (
            args.volume_gb
            if args.volume_gb is not None
            else int(env.get("RUNPOD_VOLUME_GB") or tmpl.get("volume_gb", 0))
        )
        disk_gb = (
            args.disk_gb
            if args.disk_gb is not None
            else int(env.get("RUNPOD_CONTAINER_DISK_GB") or env.get("RUNPOD_DISK_GB") or tmpl.get("disk_gb", 50))
        )
        cloud_type = args.cloud_type or env.get("RUNPOD_CLOUD_TYPE") or tmpl.get("cloud_type", "ALL")

        max_runtime_hours = (
            args.max_runtime_hours
            if args.max_runtime_hours is not None
            else float(env.get("RUNPOD_MAX_RUNTIME_HOURS") or 0.0)
        )
        max_budget = (
            args.max_budget if args.max_budget is not None else float(env.get("RUNPOD_MAX_BUDGET_USD") or 0.0)
        )
        idle_timeout_min = (
            args.idle_timeout
            if args.idle_timeout is not None
            else float(env.get("RUNPOD_IDLE_TIMEOUT_MINUTES") or 0.0)
        )
        auto_action = args.auto_action or env.get("RUNPOD_AUTO_ACTION") or "terminate"

        raw_fallback_providers = getattr(args, "fallback_providers", None) or ""
        fallback_provider_list = [p.strip().lower() for p in raw_fallback_providers.split(",") if p.strip()]
        for fp in fallback_provider_list:
            if fp not in VALID_PROVIDERS:
                ap.error(f"Unknown provider {fp!r} in --fallback-providers; expected one of: {', '.join(VALID_PROVIDERS)}")

        raw_fallbacks = getattr(args, "fallback_templates", None) or ""
        fallback_keys = [k.strip() for k in raw_fallbacks.split(",") if k.strip()]
        for fk in fallback_keys:
            if fk not in POD_TEMPLATES:
                valid = ", ".join(sorted(POD_TEMPLATES))
                ap.error(f"Unknown template {fk!r} in --fallback-templates; expected one of: {valid}")

        selected_provider_name = normalize_provider_name(getattr(args, "provider", "runpod"))
        selected_provider_obj: ComputeProvider | None = None
        selected_offer: GpuOffer | None = None

        provider_search_list: list[str] = []
        if fallback_provider_list:
            provider_search_list = fallback_provider_list
        elif (
            selected_provider_name in API_PRICE_PROVIDERS
            and selected_provider_name != "runpod"
            and (getattr(args, "check_stock", False) or fallback_keys)
        ):
            provider_search_list = [selected_provider_name]

        if provider_search_list:
            candidates: list[dict[str, Any]] = [
                {
                    "template": tmpl_key,
                    "gpu": gpu,
                    "gpu_count": gpu_count,
                    "cloud_type": cloud_type,
                    "disk_gb": disk_gb,
                    "volume_gb": volume_gb,
                    "image": image,
                    "approx_hourly_cost": estimated_hourly_rate,
                }
            ]
            for fk in fallback_keys:
                ft = POD_TEMPLATES[fk]
                candidates.append(
                    {
                        "template": fk,
                        "gpu": ft["gpu"],
                        "gpu_count": int(ft.get("gpu_count", 1)),
                        "cloud_type": cloud_type,
                        "disk_gb": args.disk_gb if args.disk_gb is not None else int(ft.get("disk_gb", 50)),
                        "volume_gb": args.volume_gb if args.volume_gb is not None else int(ft.get("volume_gb", 0)),
                        "image": (
                            args.image
                            or (PREBAKED_SPOT_IMAGE if getattr(args, "prebaked_image", False) else None)
                            or env.get("RUNPOD_IMAGE_NAME")
                            or ft.get("image")
                            or image
                        ),
                        "approx_hourly_cost": float(ft.get("approx_hourly_cost", estimated_hourly_rate)),
                    }
                )
            match, checked_log = select_in_stock_provider_candidate(
                provider_search_list,
                candidates,
                env=env,
                cloud_type=cloud_type,
            )
            for chk in checked_log:
                if not chk["in_stock"]:
                    label = chk.get("template") or chk.get("gpu") or "provider"
                    reason = chk.get("reason") or "out of stock"
                    print(f"Skipping {chk['provider']} ({label}): {reason}.")
            if match is None:
                summary = ", ".join(
                    f"{c['provider']}:{c.get('template') or c.get('gpu') or 'n/a'} ({c.get('reason') or 'out of stock'})"
                    for c in checked_log
                )
                if fallback_provider_list:
                    sys.exit(f"No in-stock GPU found across fallback providers: {summary}")
                sys.exit(f"No in-stock GPU found on {selected_provider_name}: {summary}")
            selected_provider_name, selected_provider_obj, selected_cand, selected_offer = match
            tmpl_key = selected_cand.get("template")
            gpu = str(selected_cand["gpu"])
            gpu_count = int(selected_cand["gpu_count"])
            disk_gb = int(selected_cand["disk_gb"])
            volume_gb = int(selected_cand["volume_gb"])
            image = str(selected_cand["image"])
            estimated_hourly_rate = float(selected_cand["approx_hourly_cost"])
            print(
                f"Selected provider '{selected_provider_name}' ({tmpl_key or gpu}): "
                f"{gpu_count}x {gpu} (est=${estimated_hourly_rate:.2f}/hr)."
            )

        if selected_provider_name != "runpod":
            try:
                prov = selected_provider_obj or get_provider(selected_provider_name, env=env)
            except ValueError as exc:
                sys.exit(str(exc))

            if not prov.capabilities.supports_api_provision:
                try:
                    prov.create_instance(InstanceSpec(name=name, gpu_type=gpu, gpu_count=gpu_count))
                except (NotImplementedError, ValueError) as exc:
                    print(f"Provider error: {exc}", file=sys.stderr)
                    sys.exit(2)

            existing_inst = None if args.force_new else prov.find_active_by_name(name)
            if existing_inst is not None:
                pod_id = existing_inst.instance_id
                rate = existing_inst.cost_per_hr or estimated_hourly_rate
                if tracker.get_pod(pod_id, provider=selected_provider_name) is None:
                    tracker.track_pod(
                        pod_id=pod_id,
                        name=name,
                        gpu=existing_inst.gpu or gpu,
                        gpu_count=existing_inst.gpu_count or gpu_count,
                        cost_per_hr=rate,
                        max_runtime_seconds=max_runtime_hours * 3600.0,
                        max_budget_usd=max_budget,
                        idle_timeout_seconds=idle_timeout_min * 60.0,
                        auto_action=auto_action,
                        provider=selected_provider_name,
                    )
                print(
                    f"Reusing existing active {selected_provider_name} instance '{name}'! ID: {pod_id} "
                    f"(status: {existing_inst.status}, estimated rate: ${rate:.2f}/hr)."
                )
            else:
                pub_key = get_ssh_key()
                pod_env = {
                    "PUBLIC_KEY": pub_key,
                    "SSH_PUBLIC_KEY": pub_key,
                    "GORGON_GPU_COUNT": str(gpu_count),
                    "GORGON_HOURLY_RATE_USD": f"{estimated_hourly_rate:.2f}",
                    "R2_ACCESS_KEY_ID": env.get("R2_ACCESS_KEY_ID", ""),
                    "R2_SECRET_ACCESS_KEY": env.get("R2_SECRET_ACCESS_KEY", ""),
                    "R2_ENDPOINT_URL_S3": env.get("R2_ENDPOINT_URL_S3", ""),
                    "R2_DEFAULT_REGION": env.get("R2_DEFAULT_REGION", "auto"),
                    "R2_BUCKET": env.get("R2_BUCKET", "gorgon-training"),
                    "HF_TOKEN": env.get("HF_TOKEN", ""),
                }
                if gpu_count > 1:
                    pod_env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = env.get("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
                    pod_env["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = env.get("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
                    pod_env["GORGON_DIST_TIMEOUT_SEC"] = env.get("GORGON_DIST_TIMEOUT_SEC", "1800")
                docker_args: str | None = None
                if getattr(args, "wrap_command", None):
                    key_var = PROVIDER_API_KEY_ENV.get(selected_provider_name)
                    if key_var and env.get(key_var):
                        pod_env[key_var] = env[key_var]
                    hb_mode = getattr(args, "heartbeat_mode", "file")
                    raw_max_rt_s = getattr(args, "max_runtime_seconds", None)
                    if raw_max_rt_s is not None:
                        wrap_max_runtime_seconds = int(raw_max_rt_s)
                    elif max_runtime_hours > 0:
                        wrap_max_runtime_seconds = int(max_runtime_hours * 3600.0)
                    elif hb_mode == "process":
                        wrap_max_runtime_seconds = 21600
                    else:
                        wrap_max_runtime_seconds = 0
                    wrapped = build_self_terminating_command(
                        args.wrap_command,
                        r2_ckpt_uri=getattr(args, "r2_ckpt_uri", None),
                        heartbeat_mode=hb_mode,
                        idle_timeout_seconds=int(idle_timeout_min * 60.0) if idle_timeout_min > 0 else 1800,
                        max_runtime_seconds=wrap_max_runtime_seconds,
                        provider=prov,
                    )
                    docker_args = f"bash -c {shlex.quote(wrapped)}"

                extra: dict[str, Any] = {}
                if selected_offer is not None:
                    if selected_offer.cloud_provider:
                        extra["cloud"] = selected_offer.cloud_provider
                    if selected_offer.region:
                        extra["region"] = selected_offer.region

                spec = InstanceSpec(
                    name=name,
                    gpu_type=gpu,
                    gpu_count=gpu_count,
                    image=image,
                    cloud_type=cloud_type,
                    disk_gb=disk_gb,
                    volume_gb=volume_gb,
                    env=pod_env,
                    docker_args=docker_args,
                    region=selected_offer.region if selected_offer else None,
                    offer_id=selected_offer.gpu_id if selected_offer else None,
                    recipe_path=getattr(args, "recipe", None),
                    extra=extra,
                )
                print(
                    f"Launching {selected_provider_name} instance '{name}' with {gpu_count}x GPU '{gpu}' "
                    f"(template: {tmpl_key or 'custom'})..."
                )
                inst = prov.create_instance(spec)
                pod_id = inst.instance_id
                rate = inst.cost_per_hr or estimated_hourly_rate
                tracker.track_pod(
                    pod_id=pod_id,
                    name=name,
                    gpu=inst.gpu or gpu,
                    gpu_count=inst.gpu_count or gpu_count,
                    cost_per_hr=rate,
                    max_runtime_seconds=max_runtime_hours * 3600.0,
                    max_budget_usd=max_budget,
                    idle_timeout_seconds=idle_timeout_min * 60.0,
                    auto_action=auto_action,
                    provider=selected_provider_name,
                )
                print(f"Instance created on {selected_provider_name}! ID: {pod_id} (estimated rate: ${rate:.2f}/hr)")

            if args.wait or args.watch:
                print(f"Waiting for {selected_provider_name} instance {pod_id} to be RUNNING...")
                for _ in range(60):
                    time.sleep(5)
                    info = prov.get_instance(pod_id)
                    if not info:
                        continue
                    if info.ssh_host and info.ssh_port:
                        print(f"\n=== {selected_provider_name.upper()} INSTANCE IS READY ===")
                        print(f"Instance ID: {pod_id}")
                        print(f"SSH Command: ssh {info.ssh_user}@{info.ssh_host} -p {info.ssh_port}")
                        break
                    if info.status == "RUNNING":
                        break
                    print(f"  Current status: {info.status} ...")
            if args.watch:
                sys.exit(
                    watch_pod(
                        client=_ProviderClientAdapter(prov),
                        tracker=tracker,
                        pod_id=pod_id,
                        max_runtime_hours=max_runtime_hours,
                        max_budget=max_budget,
                        idle_timeout_minutes=idle_timeout_min,
                        auto_action=auto_action,
                        provider=selected_provider_name,
                    )
                )
            return

        client = _make_runpod_client()
        existing = None if args.force_new else find_active_pod_by_name(client, name)
        if existing is not None:
            pod = existing
            pod_id = pod.get("id")
            if not pod_id:
                sys.exit(f"Found matching pod '{name}' without an ID: {pod}")
            status = _pod_status(pod) or "UNKNOWN"
            rate = float(
                pod.get("costPerHr")
                or (pod.get("machine") or {}).get("costPerHr")
                or estimated_hourly_rate
            )
            if tracker.get_pod(pod_id) is None:
                tracker.track_pod(
                    pod_id=pod_id,
                    name=name,
                    gpu=gpu,
                    gpu_count=gpu_count,
                    cost_per_hr=rate,
                    max_runtime_seconds=max_runtime_hours * 3600.0,
                    max_budget_usd=max_budget,
                    idle_timeout_seconds=idle_timeout_min * 60.0,
                    auto_action=auto_action,
                    provider="runpod",
                )
            print(
                f"Reusing existing active pod '{name}'! ID: {pod_id} "
                f"(status: {status}, estimated rate: ${rate:.2f}/hr). "
                "Pass --force-new to provision a duplicate pod."
            )
        else:
            if (getattr(args, "check_stock", False) or fallback_keys) and not fallback_provider_list:
                candidates = [
                    {
                        "template": tmpl_key,
                        "gpu": gpu,
                        "gpu_count": gpu_count,
                        "cloud_type": cloud_type,
                        "disk_gb": disk_gb,
                        "volume_gb": volume_gb,
                        "image": image,
                        "approx_hourly_cost": estimated_hourly_rate,
                    }
                ]
                for fk in fallback_keys:
                    ft = POD_TEMPLATES[fk]
                    candidates.append(
                        {
                            "template": fk,
                            "gpu": ft["gpu"],
                            "gpu_count": int(ft.get("gpu_count", 1)),
                            "cloud_type": cloud_type,
                            "disk_gb": args.disk_gb if args.disk_gb is not None else int(ft.get("disk_gb", 50)),
                            "volume_gb": args.volume_gb if args.volume_gb is not None else int(ft.get("volume_gb", 0)),
                            "image": (
                                args.image
                                or (PREBAKED_SPOT_IMAGE if getattr(args, "prebaked_image", False) else None)
                                or env.get("RUNPOD_IMAGE_NAME")
                                or ft.get("image")
                                or image
                            ),
                            "approx_hourly_cost": float(ft.get("approx_hourly_cost", estimated_hourly_rate)),
                        }
                    )
                selected, checked_log = select_in_stock_candidate(client, candidates, cloud_type=cloud_type)
                for chk in checked_log:
                    label = chk["template"] or chk["gpu"]
                    if not chk["in_stock"]:
                        print(
                            f"Skipping out-of-stock candidate '{label}' "
                            f"({chk['gpu_count']}x {chk['gpu']}, cloud={chk['cloud_type']})."
                        )
                if selected is None:
                    summary = ", ".join(
                        f"{c['template'] or c['gpu']} ({c['gpu_count']}x {c['cloud_type']})"
                        for c in checked_log
                    )
                    sys.exit(
                        f"No requested GPU candidates are currently in stock: {summary}. "
                        f"Run `python scripts/cloud_pod.py prices --in-stock --cloud-type {cloud_type}` to see available GPUs."
                    )
                tmpl_key = selected.get("template")
                gpu = str(selected["gpu"])
                gpu_count = int(selected["gpu_count"])
                disk_gb = int(selected["disk_gb"])
                volume_gb = int(selected["volume_gb"])
                image = str(selected["image"])
                estimated_hourly_rate = float(selected["approx_hourly_cost"])
                print(
                    f"Selected in-stock candidate '{tmpl_key or gpu}': {gpu_count}x {gpu} "
                    f"(cloud={cloud_type}, stock={selected.get('stock_status')}, est=${estimated_hourly_rate:.2f}/hr)."
                )

            pub_key = get_ssh_key()
            pod_env = {
                "PUBLIC_KEY": pub_key,
                "SSH_PUBLIC_KEY": pub_key,
                "GORGON_GPU_COUNT": str(gpu_count),
                "GORGON_HOURLY_RATE_USD": f"{estimated_hourly_rate:.2f}",
                "R2_ACCESS_KEY_ID": env.get("R2_ACCESS_KEY_ID", ""),
                "R2_SECRET_ACCESS_KEY": env.get("R2_SECRET_ACCESS_KEY", ""),
                "R2_ENDPOINT_URL_S3": env.get("R2_ENDPOINT_URL_S3", ""),
                "R2_DEFAULT_REGION": env.get("R2_DEFAULT_REGION", "auto"),
                "R2_BUCKET": env.get("R2_BUCKET", "gorgon-training"),
                "R2_TOKEN": env.get("R2_TOKEN", ""),
                "AWS_ACCESS_KEY_ID": env.get("AWS_ACCESS_KEY_ID", ""),
                "AWS_SECRET_ACCESS_KEY": env.get("AWS_SECRET_ACCESS_KEY", ""),
                "AWS_DEFAULT_REGION": env.get("AWS_DEFAULT_REGION", "us-east-1"),
                "AWS_ENDPOINT_URL_S3": env.get("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com"),
                "HF_TOKEN": env.get("HF_TOKEN", ""),
            }
            if gpu_count > 1:
                pod_env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = env.get("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
                pod_env["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = env.get("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
                pod_env["GORGON_DIST_TIMEOUT_SEC"] = env.get("GORGON_DIST_TIMEOUT_SEC", "1800")
            docker_args: str | None = None
            if getattr(args, "wrap_command", None):
                pod_env["RUNPOD_API_KEY"] = env.get("RUNPOD_API_KEY", "")
                hb_mode = getattr(args, "heartbeat_mode", "file")
                raw_max_rt_s = getattr(args, "max_runtime_seconds", None)
                if raw_max_rt_s is not None:
                    if raw_max_rt_s < 0:
                        ap.error(f"--max-runtime-seconds must be >= 0, got {raw_max_rt_s}")
                    wrap_max_runtime_seconds = int(raw_max_rt_s)
                elif max_runtime_hours > 0:
                    wrap_max_runtime_seconds = int(max_runtime_hours * 3600.0)
                elif hb_mode == "process":
                    wrap_max_runtime_seconds = 21600
                else:
                    wrap_max_runtime_seconds = 0
                if hb_mode == "process" and wrap_max_runtime_seconds <= 0:
                    ap.error(
                        "--heartbeat-mode process requires a positive --max-runtime-seconds or --max-runtime-hours"
                    )
                wrapped = build_self_terminating_command(
                    args.wrap_command,
                    r2_ckpt_uri=getattr(args, "r2_ckpt_uri", None),
                    heartbeat_mode=hb_mode,
                    idle_timeout_seconds=int(idle_timeout_min * 60.0) if idle_timeout_min > 0 else 1800,
                    max_runtime_seconds=wrap_max_runtime_seconds,
                )
                docker_args = f"bash -c {shlex.quote(wrapped)}"

            print(
                f"Launching pod '{name}' with {gpu_count}x GPU '{gpu}' "
                f"(template: {tmpl_key or 'custom'})..."
            )
            create_kwargs: dict[str, Any] = {
                "name": name,
                "image_name": image,
                "gpu_type_id": gpu,
                "gpu_count": gpu_count,
                "cloud_type": cloud_type,
                "volume_in_gb": volume_gb,
                "container_disk_in_gb": disk_gb,
                "ports": "22/tcp",
                "env": pod_env,
                "network_volume_id": network_volume_id,
            }
            if docker_args is not None:
                create_kwargs["docker_args"] = docker_args
            if max_runtime_hours > 0:
                create_kwargs["stop_at"] = _compute_stop_at(max_runtime_hours)
            pod = client.create_pod(**create_kwargs)
            pod_id = pod.get("id")
            if not pod_id:
                sys.exit(f"Failed to create pod: {pod}")

            rate = float(pod.get("costPerHr") or estimated_hourly_rate)
            tracker.track_pod(
                pod_id=pod_id,
                name=name,
                gpu=gpu,
                gpu_count=gpu_count,
                cost_per_hr=rate,
                max_runtime_seconds=max_runtime_hours * 3600.0,
                max_budget_usd=max_budget,
                idle_timeout_seconds=idle_timeout_min * 60.0,
                auto_action=auto_action,
                provider="runpod",
            )
            print(f"Pod created! ID: {pod_id} (estimated rate: ${rate:.2f}/hr)")
        if max_budget > 0:
            print(f"  Hard budget cap: ${max_budget:.2f} ({auto_action})")
        if max_runtime_hours > 0:
            print(f"  Max runtime: {max_runtime_hours:.1f}h ({auto_action})")
        if idle_timeout_min > 0:
            print(f"  Idle timeout: {idle_timeout_min:.1f}m ({auto_action})")

        if args.wait or args.watch:
            print("Waiting for pod to be RUNNING...")
            for _ in range(60):
                time.sleep(5)
                info = client.get_pod(pod_id)
                if not info:
                    continue
                status = _pod_status(info)
                runtime = info.get("runtime") or {}
                ports = runtime.get("ports", [])
                if runtime and ports:
                    ssh_port = None
                    ip = None
                    for p in ports:
                        if p.get("privatePort") == 22:
                            ssh_port = p.get("publicPort")
                            ip = p.get("ip")
                            break
                    if ssh_port and ip:
                        print("\n=== POD IS READY ===")
                        print(f"Pod ID:      {pod_id}")
                        print(f"IP:          {ip}")
                        print(f"SSH Port:    {ssh_port}")
                        print("SSH Command:")
                        print(f"  ssh root@{ip} -p {ssh_port} -i ~/.ssh/id_ed25519")
                        break
                print(f"  Current status: {status} ...")
            else:
                print("Timed out waiting for SSH port. Check status via: python scripts/cloud_pod.py status", pod_id)

        if args.watch:
            print(f"\nEntering lifecycle watch loop for pod {pod_id}...")
            sys.exit(
                watch_pod(
                    client=client,
                    tracker=tracker,
                    pod_id=pod_id,
                    max_runtime_hours=max_runtime_hours,
                    max_budget=max_budget,
                    idle_timeout_minutes=idle_timeout_min,
                    auto_action=auto_action,
                    provider="runpod",
                )
            )


if __name__ == "__main__":
    main()
