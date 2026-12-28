"""Runtime-checkable `ComputeProvider` protocol for multi-provider GPU orchestration (#614).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from .models import GpuOffer, InstanceInfo, InstanceSpec, ProviderCapabilities


@runtime_checkable
class ComputeProvider(Protocol):
    """Unified interface implemented by every Gorgon cloud compute provider."""

    name: str
    capabilities: ProviderCapabilities

    def list_prices(
        self,
        gpu_filter: Optional[str] = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[GpuOffer]:
        """Query available GPU offers and normalize them into `GpuOffer` records."""
        ...

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        """Return the first active (non-terminated/non-stopped) instance matching `name`."""
        ...

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        """Provision a new compute instance matching `spec`."""
        ...

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        """Fetch current status and connection info for `instance_id`, or None if not found."""
        ...

    def list_instances(self) -> list[InstanceInfo]:
        """List all instances visible to the configured account."""
        ...

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        """Stop an instance without deleting persistent storage where supported."""
        ...

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        """Terminate/delete an instance to halt all billing."""
        ...

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        """Return a bash snippet implementing the body of `_gorgon_terminate_pod()`."""
        ...
