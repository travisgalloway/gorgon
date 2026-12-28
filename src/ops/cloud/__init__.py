"""Portable multi-provider GPU compute abstraction (#614).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from .colab import (
    COLAB_DISALLOWED_CONFIGS,
    COLAB_MAX_SESSION_HOURS,
    ColabProvider,
    generate_colab_notebook,
    generate_colab_shell_script,
    validate_colab_workload,
)
from .http import CloudHTTPError, redact_secrets, request_json
from .models import (
    INACTIVE_INSTANCE_STATUSES,
    GpuOffer,
    InstanceInfo,
    InstanceSpec,
    ProviderCapabilities,
    canonical_gpu_family,
    gpu_matches_filter,
    normalize_gpu_token,
    normalize_status,
    parse_positive_float,
)
from .protocol import ComputeProvider
from .registry import (
    API_PRICE_PROVIDERS,
    PROVIDER_API_KEY_ENV,
    VALID_PROVIDERS,
    get_provider,
    get_provider_capabilities,
    list_configured_providers,
    normalize_provider_name,
)
from .runpod import DEFAULT_RUNPOD_REST_URL, RunPodProvider, build_runpod_self_terminate_hook
from .shadeform import DEFAULT_SHADEFORM_URL, ShadeformProvider
from .skypilot import DEFAULT_SKYPILOT_RECIPE, SkyPilotProvider
from .vast import DEFAULT_VAST_URL, VastProvider

__all__ = [
    "API_PRICE_PROVIDERS",
    "COLAB_DISALLOWED_CONFIGS",
    "COLAB_MAX_SESSION_HOURS",
    "CloudHTTPError",
    "ColabProvider",
    "ComputeProvider",
    "DEFAULT_RUNPOD_REST_URL",
    "DEFAULT_SHADEFORM_URL",
    "DEFAULT_SKYPILOT_RECIPE",
    "DEFAULT_VAST_URL",
    "GpuOffer",
    "INACTIVE_INSTANCE_STATUSES",
    "InstanceInfo",
    "InstanceSpec",
    "PROVIDER_API_KEY_ENV",
    "ProviderCapabilities",
    "RunPodProvider",
    "ShadeformProvider",
    "SkyPilotProvider",
    "VALID_PROVIDERS",
    "VastProvider",
    "build_runpod_self_terminate_hook",
    "canonical_gpu_family",
    "generate_colab_notebook",
    "generate_colab_shell_script",
    "get_provider",
    "get_provider_capabilities",
    "gpu_matches_filter",
    "list_configured_providers",
    "normalize_gpu_token",
    "normalize_provider_name",
    "normalize_status",
    "parse_positive_float",
    "redact_secrets",
    "request_json",
    "validate_colab_workload",
]
