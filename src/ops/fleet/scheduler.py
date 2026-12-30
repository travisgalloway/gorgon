"""Deterministic `$/B tok` multi-provider GPU scheduler and 72h quarantine filter (#623).

Queries `#614` `ComputeProvider` adapters (`RunPodProvider`, `ShadeformProvider`,
`VastProvider`), filters offers by GPU topology/count, local NVMe capacity, hourly
price cap, stock availability, and active 72h `(provider, machine_id)` quarantine,
and ranks candidates deterministically by estimated `$/B tokens`.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

from src.ops.cloud.models import (
    GpuOffer,
    InstanceInfo,
    canonical_gpu_family,
    gpu_matches_filter,
    normalize_gpu_token,
    parse_positive_float,
)
from src.ops.cloud.protocol import ComputeProvider

from .state import DEFAULT_QUARANTINE_HOURS, QuarantineEntry

# Default per-GPU pretraining throughput priors (tokens/sec) used when no
# measured SKU prior is yet recorded in `fleet_state.json`.
DEFAULT_SKU_TOK_PER_SEC: dict[str, float] = {
    "b200": 220_000.0,
    "h200": 140_000.0,
    "h100-sxm": 120_000.0,
    "h100-pcie": 85_000.0,
    "h100": 100_000.0,
    "a100-sxm": 65_000.0,
    "a100-pcie": 50_000.0,
    "a100": 58_000.0,
    "l40s": 45_000.0,
    "rtx 5090": 60_000.0,
    "rtx 4090": 42_000.0,
    "a6000": 32_000.0,
    "a40": 25_000.0,
    "l4": 18_000.0,
    "rtx 3090": 22_000.0,
}
DEFAULT_FALLBACK_TOK_PER_SEC = 30_000.0

# Verified bad hosts observed during 0.1.0 pretraining (#629); always skipped by default.
DEFAULT_BAD_HOST_DENYLIST: dict[tuple[str, str], str] = {
    ("vast", "140139"): "0.68 GB/s NCCL",
    ("vast", "161177"): "100 W / 210 MHz power cap",
    ("vast", "162125"): "repeated unannounced restarts + 526 Mbps link",
    ("runpod", "caamjkifeh6u"): "broken nvidia-fabricmanager (CUDA Error 802)",
}

_MACHINE_ID_KEYS = (
    "machine_id",
    "machineId",
    "host_id",
    "hostId",
    "offer_id",
    "offerId",
    "id",
)

_NVME_CAPACITY_KEYS = (
    "nvme_gb",
    "local_nvme_gb",
    "disk_space",
    "disk_gb",
    "storage_gb",
    "max_disk_gb",
    "diskSpaceGb",
)


def sku_key_for_offer(gpu_type: str, gpu_count: int) -> str:
    """Return a canonical SKU key such as `h100-sxm:8x` or `a100:4x`."""
    if isinstance(gpu_count, bool) or gpu_count < 1:
        raise ValueError(f"gpu_count must be >= 1, got {gpu_count!r}")
    family = canonical_gpu_family(gpu_type) or "unknown"
    norm = normalize_gpu_token(gpu_type)
    tier: Optional[str] = None
    if "sxm" in norm:
        tier = "sxm"
    elif "pcie" in norm:
        tier = "pcie"
    base = f"{family}-{tier}" if tier else family
    return f"{base}:{int(gpu_count)}x"


def resolve_sku_tok_per_sec(
    gpu_type: str,
    gpu_count: int,
    sku_priors: Optional[Mapping[str, float]] = None,
) -> tuple[str, float]:
    """Resolve `(sku_key, estimated_tok_per_sec)` from learned priors or defaults."""
    key = sku_key_for_offer(gpu_type, gpu_count)
    if sku_priors:
        prior = parse_positive_float(sku_priors.get(key))
        if prior is not None:
            return key, prior

    base = key.rsplit(":", 1)[0]
    family = canonical_gpu_family(gpu_type)
    per_gpu = (
        DEFAULT_SKU_TOK_PER_SEC.get(base)
        or DEFAULT_SKU_TOK_PER_SEC.get(family)
        or DEFAULT_FALLBACK_TOK_PER_SEC
    )
    return key, float(per_gpu) * int(gpu_count)


def extract_machine_id(offer_or_instance: GpuOffer | InstanceInfo | Mapping[str, Any]) -> str:
    """Deterministically extract a host/machine identifier for quarantine tracking."""
    if isinstance(offer_or_instance, Mapping):
        raw = offer_or_instance
        fallback = str(raw.get("gpu_id") or raw.get("instance_id") or "unknown")
    elif isinstance(offer_or_instance, GpuOffer):
        raw = offer_or_instance.raw or {}
        fallback = str(offer_or_instance.gpu_id or offer_or_instance.gpu_type)
    elif isinstance(offer_or_instance, InstanceInfo):
        raw = offer_or_instance.raw or {}
        fallback = str(offer_or_instance.instance_id)
    else:
        raise TypeError(f"unsupported type for extract_machine_id: {type(offer_or_instance).__name__}")

    for key in _MACHINE_ID_KEYS:
        val = raw.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return fallback.strip()


def extract_nvme_gb(offer: GpuOffer) -> Optional[float]:
    """Extract reported local NVMe/disk capacity in GB from `offer.raw`, if present."""
    raw = offer.raw or {}
    for key in _NVME_CAPACITY_KEYS:
        val = parse_positive_float(raw.get(key))
        if val is not None:
            return val
    return None


def estimate_cost_per_billion_tokens(hourly_rate_usd: float, tok_per_sec: float) -> float:
    """Compute estimated USD per 1B tokens: `(hourly_rate_usd / 3600) * (1e9 / tok_per_sec)`."""
    if (
        isinstance(hourly_rate_usd, bool)
        or not isinstance(hourly_rate_usd, (int, float))
        or not math.isfinite(float(hourly_rate_usd))
        or float(hourly_rate_usd) < 0.0
    ):
        raise ValueError(f"hourly_rate_usd must be finite and >= 0, got {hourly_rate_usd!r}")
    if (
        isinstance(tok_per_sec, bool)
        or not isinstance(tok_per_sec, (int, float))
        or not math.isfinite(float(tok_per_sec))
        or float(tok_per_sec) <= 0.0
    ):
        raise ValueError(f"tok_per_sec must be finite and > 0, got {tok_per_sec!r}")
    return (float(hourly_rate_usd) / 3600.0) * (1_000_000_000.0 / float(tok_per_sec))


def update_sku_prior(
    priors: dict[str, float],
    sku_key: str,
    measured_tok_per_sec: float,
    *,
    alpha: float = 0.3,
) -> float:
    """Update per-SKU throughput prior using an exponential moving average."""
    if not isinstance(sku_key, str) or not sku_key.strip():
        raise ValueError(f"sku_key must be non-empty, got {sku_key!r}")
    if (
        isinstance(measured_tok_per_sec, bool)
        or not isinstance(measured_tok_per_sec, (int, float))
        or not math.isfinite(float(measured_tok_per_sec))
        or float(measured_tok_per_sec) <= 0.0
    ):
        raise ValueError(
            f"measured_tok_per_sec must be finite and > 0, got {measured_tok_per_sec!r}"
        )
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) <= 1.0)
    ):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")

    existing = parse_positive_float(priors.get(sku_key))
    measured = float(measured_tok_per_sec)
    if existing is None:
        updated = measured
    else:
        updated = (1.0 - float(alpha)) * existing + float(alpha) * measured
    priors[sku_key] = updated
    return updated


@dataclass(frozen=True)
class SchedulerConfig:
    """Filtering and ranking configuration for `FleetScheduler`."""

    gpu_filter: Optional[str] = None
    gpu_count: int = 1
    min_nvme_gb: float = 400.0
    max_hourly_usd: Optional[float] = None
    cloud_type: str = "ALL"
    in_stock_only: bool = True
    quarantine_hours: float = DEFAULT_QUARANTINE_HOURS
    denylist: tuple[tuple[str, str], ...] = tuple(DEFAULT_BAD_HOST_DENYLIST.keys())

    def __post_init__(self) -> None:
        if isinstance(self.gpu_count, bool) or self.gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {self.gpu_count!r}")
        if (
            isinstance(self.min_nvme_gb, bool)
            or not math.isfinite(float(self.min_nvme_gb))
            or float(self.min_nvme_gb) < 0.0
        ):
            raise ValueError(f"min_nvme_gb must be finite and >= 0, got {self.min_nvme_gb!r}")
        if self.max_hourly_usd is not None and (
            isinstance(self.max_hourly_usd, bool)
            or not math.isfinite(float(self.max_hourly_usd))
            or float(self.max_hourly_usd) <= 0.0
        ):
            raise ValueError(
                f"max_hourly_usd must be finite and > 0, got {self.max_hourly_usd!r}"
            )
        if (
            isinstance(self.quarantine_hours, bool)
            or not math.isfinite(float(self.quarantine_hours))
            or float(self.quarantine_hours) < 0.0
        ):
            raise ValueError(
                f"quarantine_hours must be finite and >= 0, got {self.quarantine_hours!r}"
            )


@dataclass(frozen=True)
class OfferRanking:
    """Ranked candidate GPU offer with deterministic `$/B tok` estimate."""

    offer: GpuOffer
    machine_id: str
    sku_key: str
    estimated_tok_per_sec: float
    estimated_usd_per_b_tokens: float
    nvme_gb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.offer.provider,
            "gpu_type": self.offer.gpu_type,
            "gpu_id": self.offer.gpu_id,
            "gpu_count": self.offer.gpu_count,
            "hourly_rate_usd": self.offer.hourly_rate_usd,
            "machine_id": self.machine_id,
            "sku_key": self.sku_key,
            "estimated_tok_per_sec": round(self.estimated_tok_per_sec, 2),
            "estimated_usd_per_b_tokens": round(self.estimated_usd_per_b_tokens, 6),
            "nvme_gb": self.nvme_gb,
            "region": self.offer.region,
            "cloud_type": self.offer.cloud_type,
        }


class FleetScheduler:
    """Multi-provider deterministic GPU offer filter and `$/B tok` ranker."""

    def __init__(
        self,
        providers: Sequence[ComputeProvider],
        config: Optional[SchedulerConfig] = None,
    ) -> None:
        self.providers: list[ComputeProvider] = list(providers)
        self.config: SchedulerConfig = config or SchedulerConfig()
        self.last_provider_errors: dict[str, str] = {}

    def rank_offers(
        self,
        *,
        now: float,
        quarantine: Sequence[QuarantineEntry] = (),
        sku_priors: Optional[Mapping[str, float]] = None,
        exclude_keys: Optional[set[tuple[str, str]]] = None,
    ) -> list[OfferRanking]:
        """Query all configured providers, filter ineligible offers, and rank by `$/B tok`."""
        cfg = self.config
        active_quarantine: set[tuple[str, str]] = {
            entry.key for entry in quarantine if not entry.is_expired(now)
        }
        for provider_name, machine_id in cfg.denylist:
            p_clean = str(provider_name).strip().lower()
            m_clean = str(machine_id).strip()
            if p_clean and m_clean:
                active_quarantine.add((p_clean, m_clean))
        if exclude_keys:
            active_quarantine.update((p.strip().lower(), m.strip()) for p, m in exclude_keys)

        self.last_provider_errors = {}
        rankings: list[OfferRanking] = []

        for provider in self.providers:
            try:
                offers = provider.list_prices(
                    gpu_filter=cfg.gpu_filter,
                    gpu_count=cfg.gpu_count,
                    cloud_type=cfg.cloud_type,
                    in_stock_only=cfg.in_stock_only,
                )
            except Exception as exc:  # noqa: BLE001
                self.last_provider_errors[provider.name] = f"{type(exc).__name__}: {exc}"
                continue

            for offer in offers:
                if offer.gpu_count != cfg.gpu_count:
                    continue
                if not gpu_matches_filter(offer.gpu_type, cfg.gpu_filter):
                    continue
                if cfg.in_stock_only and not offer.in_stock:
                    continue
                if not math.isfinite(offer.hourly_rate_usd) or offer.hourly_rate_usd <= 0.0:
                    continue
                if cfg.max_hourly_usd is not None and offer.hourly_rate_usd > cfg.max_hourly_usd:
                    continue

                nvme_gb = extract_nvme_gb(offer)
                if nvme_gb is not None and nvme_gb < cfg.min_nvme_gb:
                    continue

                machine_id = extract_machine_id(offer)
                q_key = (offer.provider.strip().lower(), machine_id)
                if q_key in active_quarantine:
                    continue

                sku_key, est_tps = resolve_sku_tok_per_sec(
                    offer.gpu_type,
                    offer.gpu_count,
                    sku_priors=sku_priors,
                )
                usd_per_b = estimate_cost_per_billion_tokens(offer.hourly_rate_usd, est_tps)
                rankings.append(
                    OfferRanking(
                        offer=offer,
                        machine_id=machine_id,
                        sku_key=sku_key,
                        estimated_tok_per_sec=est_tps,
                        estimated_usd_per_b_tokens=usd_per_b,
                        nvme_gb=nvme_gb,
                    )
                )

        rankings.sort(
            key=lambda r: (
                round(r.estimated_usd_per_b_tokens, 9),
                round(r.offer.hourly_rate_usd, 9),
                r.offer.provider.strip().lower(),
                r.offer.gpu_id,
                r.machine_id,
                r.offer.region or "",
                r.offer.cloud_type or "",
            )
        )
        return rankings
