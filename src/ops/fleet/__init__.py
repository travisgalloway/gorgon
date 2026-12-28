"""Portable fleet coordination primitives above the hardware seam (#621, #622).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from .lease import (
    DEFAULT_LEASE_FILENAME,
    DEFAULT_LEASE_TTL_SECONDS,
    FencingTokenError,
    LEASE_VERSION,
    LeaseConflictError,
    LeaseRecord,
    R2FencingLease,
)
from .preflight import (
    EXIT_CODES,
    PreflightConfig,
    PreflightFailureCode,
    PreflightVerdict,
    run_preflight,
)

__all__ = [
    "DEFAULT_LEASE_FILENAME",
    "DEFAULT_LEASE_TTL_SECONDS",
    "EXIT_CODES",
    "FencingTokenError",
    "LEASE_VERSION",
    "LeaseConflictError",
    "LeaseRecord",
    "PreflightConfig",
    "PreflightFailureCode",
    "PreflightVerdict",
    "R2FencingLease",
    "run_preflight",
]
