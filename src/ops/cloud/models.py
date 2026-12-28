"""Normalized data models and canonical GPU matching for multi-provider GPU compute (#614).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

INACTIVE_INSTANCE_STATUSES = frozenset({"TERMINATED", "EXITED", "STOPPED", "DELETED", "CANCELLED", "FAILED"})


@dataclass(frozen=True)
class ProviderCapabilities:
    """Static capability descriptor for a compute provider."""

    supports_multi_gpu: bool = True
    supports_docker: bool = True
    supports_api_provision: bool = True
    supports_self_terminate: bool = True
    max_session_hours: Optional[float] = None


@dataclass(frozen=True)
class GpuOffer:
    """Normalized GPU pricing and availability offer across cloud providers."""

    provider: str
    gpu_type: str
    gpu_id: str
    gpu_count: int = 1
    hourly_rate_usd: float = 0.0
    vram_gb: Optional[int] = None
    cloud_type: str = "ALL"
    region: Optional[str] = None
    in_stock: bool = True
    stock_status: Optional[str] = None
    cloud_provider: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.provider or not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if not self.gpu_type or not self.gpu_type.strip():
            raise ValueError("gpu_type must be non-empty")
        if isinstance(self.gpu_count, bool) or self.gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {self.gpu_count}")
        if not math.isfinite(self.hourly_rate_usd) or self.hourly_rate_usd < 0.0:
            raise ValueError(f"hourly_rate_usd must be finite and >= 0, got {self.hourly_rate_usd}")

    @property
    def per_gpu_hourly_rate_usd(self) -> float:
        return round(self.hourly_rate_usd / max(1, self.gpu_count), 4)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["per_gpu_hourly_rate_usd"] = self.per_gpu_hourly_rate_usd
        return data


@dataclass(frozen=True)
class InstanceSpec:
    """Provider-agnostic instance provisioning specification."""

    name: str
    gpu_type: str
    gpu_count: int = 1
    image: str = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
    cloud_type: str = "ALL"
    disk_gb: int = 50
    volume_gb: int = 0
    ports: str = "22/tcp"
    env: dict[str, str] = field(default_factory=dict)
    network_volume_id: Optional[str] = None
    docker_args: Optional[str] = None
    stop_at: Optional[str] = None
    region: Optional[str] = None
    ssh_key_id: Optional[str] = None
    offer_id: Optional[str] = None
    recipe_path: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("name must be non-empty")
        if not self.gpu_type or not self.gpu_type.strip():
            raise ValueError("gpu_type must be non-empty")
        if isinstance(self.gpu_count, bool) or self.gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {self.gpu_count}")
        if isinstance(self.disk_gb, bool) or self.disk_gb < 1:
            raise ValueError(f"disk_gb must be >= 1, got {self.disk_gb}")
        if isinstance(self.volume_gb, bool) or self.volume_gb < 0:
            raise ValueError(f"volume_gb must be >= 0, got {self.volume_gb}")


@dataclass(frozen=True)
class InstanceInfo:
    """Normalized cloud compute instance metadata."""

    provider: str
    instance_id: str
    name: str
    status: str
    gpu: str = "Unknown"
    gpu_count: int = 1
    cost_per_hr: float = 0.0
    uptime_seconds: float = 0.0
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    ssh_user: str = "root"
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", normalize_status(self.status))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_STATUS_MAP: dict[str, str] = {
    "RUNNING": "RUNNING",
    "ACTIVE": "RUNNING",
    "UP": "RUNNING",
    "READY": "RUNNING",
    "ONLINE": "RUNNING",
    "PENDING": "PENDING",
    "STARTING": "PENDING",
    "CREATING": "PENDING",
    "LOADING": "PENDING",
    "PROVISIONING": "PENDING",
    "INIT": "PENDING",
    "SUBMITTED": "PENDING",
    "RECOVERING": "PENDING",
    "STOPPED": "STOPPED",
    "INACTIVE": "STOPPED",
    "OFFLINE": "STOPPED",
    "EXITED": "EXITED",
    "SUCCEEDED": "EXITED",
    "COMPLETED": "EXITED",
    "TERMINATED": "TERMINATED",
    "DELETED": "TERMINATED",
    "DESTROYED": "TERMINATED",
    "CANCELLED": "TERMINATED",
    "CANCELED": "TERMINATED",
    "FAILED": "FAILED",
    "ERROR": "FAILED",
}


def normalize_status(raw: Any) -> str:
    """Normalize provider-specific instance status strings to uppercase canonical values."""
    if raw is None:
        return "UNKNOWN"
    cleaned = str(raw).strip().upper()
    if not cleaned:
        return "UNKNOWN"
    return _STATUS_MAP.get(cleaned, cleaned)


_GPU_NOISE_RE = re.compile(r"\b(nvidia|geforce|tesla|quadro|gpu)\b", re.IGNORECASE)
_SEP_RE = re.compile(r"[^a-z0-9]+")

_GPU_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("h200", re.compile(r"\bh200\b", re.IGNORECASE)),
    ("h100", re.compile(r"\bh100\b", re.IGNORECASE)),
    ("a100", re.compile(r"\ba100\b", re.IGNORECASE)),
    ("l40s", re.compile(r"\bl40s\b", re.IGNORECASE)),
    ("l40", re.compile(r"\bl40\b", re.IGNORECASE)),
    ("l4", re.compile(r"\bl4\b", re.IGNORECASE)),
    ("a40", re.compile(r"\ba40\b", re.IGNORECASE)),
    ("rtx 5090", re.compile(r"\b(?:rtx\s*)?5090\b", re.IGNORECASE)),
    ("rtx 4090", re.compile(r"\b(?:rtx\s*)?4090\b", re.IGNORECASE)),
    ("rtx 3090", re.compile(r"\b(?:rtx\s*)?3090\b", re.IGNORECASE)),
    ("a6000", re.compile(r"\ba6000\b", re.IGNORECASE)),
    ("b200", re.compile(r"\bb200\b", re.IGNORECASE)),
)


def normalize_gpu_token(gpu: str) -> str:
    """Normalize a GPU name into lowercase space-separated alphanumeric tokens."""
    stripped = _GPU_NOISE_RE.sub(" ", str(gpu or ""))
    tokens = [tok for tok in _SEP_RE.split(stripped.lower()) if tok]
    return " ".join(tokens)


def _known_gpu_family(gpu: str) -> Optional[str]:
    norm = normalize_gpu_token(gpu)
    for family, pattern in _GPU_FAMILIES:
        if pattern.search(norm):
            return family
    return None


def canonical_gpu_family(gpu: str) -> str:
    """Extract the canonical GPU model family (e.g. 'h100', 'a100', 'rtx 4090')."""
    known = _known_gpu_family(gpu)
    return known if known is not None else normalize_gpu_token(gpu)


def gpu_matches_filter(gpu_name: str, gpu_filter: Optional[str]) -> bool:
    """Return True if `gpu_name` matches `gpu_filter` by canonical GPU family or substring."""
    if gpu_filter is None or not gpu_filter.strip():
        return True
    norm_name = normalize_gpu_token(gpu_name)
    norm_filter = normalize_gpu_token(gpu_filter)
    if not norm_filter:
        return True

    fam_name = _known_gpu_family(gpu_name)
    fam_filter = _known_gpu_family(gpu_filter)
    if fam_name is not None and fam_filter is not None:
        if fam_name != fam_filter:
            return False
        for variant in ("sxm", "pcie"):
            if variant in norm_filter and any(v in norm_name for v in ("sxm", "pcie")) and variant not in norm_name:
                return False
        return True

    raw_name = str(gpu_name or "").lower()
    raw_filter = gpu_filter.strip().lower()
    return (raw_filter in raw_name) or (norm_filter in norm_name)


def parse_positive_float(val: Any) -> Optional[float]:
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


def parse_non_negative_float(val: Any, default: float = 0.0) -> float:
    """Return a finite non-negative float, or `default` for malformed/negative values."""
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num < 0.0:
        return default
    return num


def parse_positive_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Return a positive int, or `default` for null/bool/non-integer/<=0 values."""
    if val is None or isinstance(val, bool):
        return default
    try:
        num = int(val)
    except (TypeError, ValueError):
        return default
    return num if num >= 1 else default
