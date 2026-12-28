"""Optional SkyPilot Managed Jobs CLI compute provider adapter (#614).

Wraps `sky jobs launch`, `sky jobs queue` / `sky status`, and `sky jobs cancel`
using structured `subprocess.run` argv lists (zero shell injection, no mandatory
`skypilot` Python dependency).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any, Callable, Optional

from .http import redact_secrets
from .models import (
    INACTIVE_INSTANCE_STATUSES,
    GpuOffer,
    InstanceInfo,
    InstanceSpec,
    ProviderCapabilities,
    normalize_status,
)

DEFAULT_SKYPILOT_RECIPE = "deploy/skypilot/gorgon-spot-pretrain.yaml"
_JOB_ID_RE = re.compile(r"(?:Managed job ID|Job ID)\s*:\s*([A-Za-z0-9_.\-]+)", re.IGNORECASE)


def _parse_sky_jobs_output(stdout: str) -> list[InstanceInfo]:
    """Parse tabular output from `sky jobs queue` or `sky status` into `InstanceInfo` records."""
    instances: list[InstanceInfo] = []
    lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
    header_seen = False
    for line in lines:
        if line.startswith(("ID ", "NAME ")):
            header_seen = True
            continue
        if set(line) <= {"-", "=", " "}:
            continue
        if not header_seen:
            # Tolerate output without a header if lines start with a numeric job ID
            parts = line.split()
            if not parts or not parts[0].isdigit():
                continue
        parts = line.split()
        if len(parts) < 3:
            continue
        job_id = parts[0]
        name = parts[1]
        # Find a recognizable status token in the row
        status = "UNKNOWN"
        for tok in parts[2:]:
            upper = tok.upper()
            if upper in (
                "PENDING",
                "SUBMITTED",
                "STARTING",
                "RUNNING",
                "RECOVERING",
                "SUCCEEDED",
                "COMPLETED",
                "FAILED",
                "CANCELLED",
                "CANCELED",
                "STOPPED",
                "UP",
                "INIT",
            ):
                status = normalize_status(upper)
                break
        instances.append(
            InstanceInfo(
                provider="skypilot",
                instance_id=job_id,
                name=name,
                status=status,
                gpu="SkyPilot-Managed",
                gpu_count=1,
                raw={"line": line},
            )
        )
    return instances


class SkyPilotProvider:
    """Optional ComputeProvider wrapping the `sky` CLI for Managed Jobs."""

    name: str = "skypilot"
    capabilities: ProviderCapabilities = ProviderCapabilities(
        supports_multi_gpu=True,
        supports_docker=True,
        supports_api_provision=True,
        supports_self_terminate=True,
        max_session_hours=None,
    )

    def __init__(
        self,
        *,
        sky_bin: Optional[str] = None,
        default_recipe: str = DEFAULT_SKYPILOT_RECIPE,
        runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        self.sky_bin = sky_bin or "sky"
        self.default_recipe = default_recipe
        self._runner = runner or subprocess.run

    def _resolve_sky_bin(self) -> str:
        resolved = shutil.which(self.sky_bin)
        if not resolved:
            raise RuntimeError(
                f"SkyPilot CLI ({self.sky_bin!r}) is not installed or not on PATH. "
                "Install it with `pip install skypilot` or select an API provider "
                "(`--provider runpod`, `--provider shadeform`, or `--provider vast`)."
            )
        return resolved

    def _run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        res = self._runner(argv, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            safe_argv: list[str] = []
            secrets: list[str] = []
            i = 0
            while i < len(argv):
                arg = argv[i]
                if arg == "--env" and i + 1 < len(argv):
                    pair = argv[i + 1]
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        safe_argv.extend(["--env", f"{k}=[REDACTED]"])
                        if v:
                            secrets.append(v)
                    else:
                        safe_argv.extend(["--env", pair])
                    i += 2
                elif arg.startswith("--env=") and "=" in arg[6:]:
                    k, v = arg[6:].split("=", 1)
                    safe_argv.append(f"--env={k}=[REDACTED]")
                    if v:
                        secrets.append(v)
                    i += 1
                else:
                    safe_argv.append(arg)
                    i += 1
            err = redact_secrets((res.stderr or res.stdout or "").strip(), secrets)
            raise RuntimeError(
                f"SkyPilot command {' '.join(safe_argv)} failed (exit {res.returncode}): {err}"
            )
        return res

    def list_prices(
        self,
        gpu_filter: Optional[str] = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[GpuOffer]:
        # SkyPilot's optimizer dynamically selects the cheapest available cloud/region at launch.
        _ = (gpu_filter, gpu_count, cloud_type, in_stock_only)
        return []

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        sky_exe = self._resolve_sky_bin()
        recipe = spec.recipe_path or str(spec.extra.get("recipe_path") or self.default_recipe)
        argv = [
            sky_exe,
            "jobs",
            "launch",
            "-n",
            spec.name.strip(),
            "-y",
            "--detach-run",
        ]
        for k, v in sorted(spec.env.items()):
            if v:
                argv.extend(["--env", f"{k}={v}"])
        argv.append(recipe)
        res = self._run(argv)
        match = _JOB_ID_RE.search((res.stdout or "") + "\n" + (res.stderr or ""))
        job_id = match.group(1) if match else spec.name.strip()
        return InstanceInfo(
            provider=self.name,
            instance_id=job_id,
            name=spec.name.strip(),
            status="PENDING",
            gpu=spec.gpu_type,
            gpu_count=spec.gpu_count,
            raw={"stdout": res.stdout, "recipe": recipe},
        )

    def list_instances(self) -> list[InstanceInfo]:
        sky_exe = self._resolve_sky_bin()
        res = self._run([sky_exe, "jobs", "queue"])
        return _parse_sky_jobs_output(res.stdout)

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        for inst in self.list_instances():
            if inst.instance_id == clean_id or inst.name == clean_id:
                return inst
        return None

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        for inst in self.list_instances():
            if inst.name == name and inst.status not in INACTIVE_INSTANCE_STATUSES:
                return inst
        return None

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        return self.terminate_instance(instance_id)

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        sky_exe = self._resolve_sky_bin()
        res = self._run([sky_exe, "jobs", "cancel", "-y", clean_id])
        return {"id": clean_id, "status": "TERMINATED", "stdout": (res.stdout or "").strip()}

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        _ = verify_terminated
        return '  echo "[gorgon-teardown] SkyPilot Managed Jobs controller manages cluster teardown on exit"'
