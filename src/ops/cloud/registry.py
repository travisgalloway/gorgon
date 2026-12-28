"""Provider factory, registry, and static capability lookup (#614).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Mapping, Optional

from .colab import ColabProvider
from .models import ProviderCapabilities
from .protocol import ComputeProvider
from .runpod import DEFAULT_RUNPOD_REST_URL, RunPodProvider
from .shadeform import DEFAULT_SHADEFORM_URL, ShadeformProvider
from .skypilot import SkyPilotProvider
from .vast import DEFAULT_VAST_URL, VastProvider

VALID_PROVIDERS: tuple[str, ...] = ("runpod", "shadeform", "vast", "skypilot", "colab")
API_PRICE_PROVIDERS: tuple[str, ...] = ("runpod", "shadeform", "vast")

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "runpod": "RUNPOD_API_KEY",
    "shadeform": "SHADEFORM_API_KEY",
    "vast": "VAST_API_KEY",
}

_STATIC_CAPABILITIES: dict[str, ProviderCapabilities] = {
    "runpod": RunPodProvider.capabilities,
    "shadeform": ShadeformProvider.capabilities,
    "vast": VastProvider.capabilities,
    "skypilot": SkyPilotProvider.capabilities,
    "colab": ColabProvider.capabilities,
}


def normalize_provider_name(name: Optional[str]) -> str:
    cleaned = (name or "runpod").strip().lower()
    if cleaned not in _STATIC_CAPABILITIES:
        valid = ", ".join(VALID_PROVIDERS)
        raise ValueError(f"Unknown compute provider {name!r}; expected one of: {valid}")
    return cleaned


def get_provider_capabilities(name: str) -> ProviderCapabilities:
    """Return static `ProviderCapabilities` for `name` without requiring API keys."""
    key = normalize_provider_name(name)
    return _STATIC_CAPABILITIES[key]


def list_configured_providers(
    env: Optional[Mapping[str, str]] = None,
    *,
    candidates: tuple[str, ...] = API_PRICE_PROVIDERS,
) -> list[str]:
    """Return the subset of `candidates` whose required API key is set in `env`."""
    source = env if env is not None else os.environ
    configured: list[str] = []
    for name in candidates:
        key = normalize_provider_name(name)
        env_var = PROVIDER_API_KEY_ENV.get(key)
        if env_var is None or (source.get(env_var) or "").strip():
            configured.append(key)
    return configured


def get_provider(
    name: str = "runpod",
    *,
    env: Optional[Mapping[str, str]] = None,
    opener: Optional[Callable[..., Any]] = None,
) -> ComputeProvider:
    """Instantiate a concrete `ComputeProvider` by name using credentials from `env`."""
    key = normalize_provider_name(name)
    source = env if env is not None else os.environ

    if key == "runpod":
        api_key = (source.get("RUNPOD_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("RUNPOD_API_KEY not found in .env or environment.")
        base_url = (source.get("RUNPOD_API_BASE_URL") or DEFAULT_RUNPOD_REST_URL).strip()
        return RunPodProvider(api_key=api_key, base_url=base_url, opener=opener)

    if key == "shadeform":
        api_key = (source.get("SHADEFORM_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("SHADEFORM_API_KEY not found in .env or environment.")
        base_url = (source.get("SHADEFORM_API_BASE_URL") or DEFAULT_SHADEFORM_URL).strip()
        return ShadeformProvider(api_key=api_key, base_url=base_url, opener=opener)

    if key == "vast":
        api_key = (source.get("VAST_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("VAST_API_KEY not found in .env or environment.")
        base_url = (source.get("VAST_API_BASE_URL") or DEFAULT_VAST_URL).strip()
        return VastProvider(api_key=api_key, base_url=base_url, opener=opener)

    if key == "skypilot":
        return SkyPilotProvider()

    if key == "colab":
        return ColabProvider()

    raise ValueError(f"Unhandled provider {key!r}")
