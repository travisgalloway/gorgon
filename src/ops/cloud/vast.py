"""Vast.ai REST API v0 compute provider adapter (#614).

Targets `https://console.vast.ai/api/v0` with `Authorization: Bearer <VAST_API_KEY>`.
ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any, Callable, Optional

from .http import request_json
from .models import (
    INACTIVE_INSTANCE_STATUSES,
    GpuOffer,
    InstanceInfo,
    InstanceSpec,
    ProviderCapabilities,
    gpu_matches_filter,
    normalize_status,
    parse_non_negative_float,
    parse_positive_float,
    parse_positive_int,
)

DEFAULT_VAST_URL = "https://console.vast.ai/api/v0"


def _vast_vram_gb(raw_vram: Any) -> Optional[int]:
    val = parse_positive_float(raw_vram)
    if val is None:
        return None
    # Vast.ai reports `gpu_ram` in MB (e.g. 24576 or 81920); convert to GB when > 256.
    if val > 256.0:
        return max(1, int(round(val / 1024.0)))
    return int(round(val))


def _vast_instance_to_info(row: dict[str, Any]) -> InstanceInfo:
    inst_id = str(row.get("id") or row.get("new_contract") or "")
    name = str(row.get("label") or row.get("name") or inst_id)
    status = normalize_status(row.get("actual_status") or row.get("cur_state") or row.get("status"))
    gpu_name = str(row.get("gpu_name") or row.get("gpu") or "Unknown")
    gpu_count = parse_positive_int(row.get("num_gpus"), default=1) or 1
    cost = parse_positive_float(row.get("dph_total")) or parse_positive_float(row.get("cost_per_hr")) or 0.0
    uptime = parse_non_negative_float(row.get("duration") if row.get("duration") is not None else row.get("uptime_seconds"), default=0.0)
    ssh_host = row.get("ssh_host") or row.get("public_ipaddr")
    ssh_port_raw = row.get("ssh_port")
    ssh_port = parse_positive_int(ssh_port_raw) if ssh_port_raw is not None else None
    return InstanceInfo(
        provider="vast",
        instance_id=inst_id,
        name=name,
        status=status,
        gpu=gpu_name,
        gpu_count=gpu_count,
        cost_per_hr=round(cost, 4),
        uptime_seconds=uptime,
        ssh_host=str(ssh_host) if ssh_host else None,
        ssh_port=ssh_port,
        ssh_user="root",
        raw=dict(row),
    )


class VastProvider:
    """ComputeProvider implementation backed by Vast.ai REST API v0."""

    name: str = "vast"
    capabilities: ProviderCapabilities = ProviderCapabilities(
        supports_multi_gpu=True,
        supports_docker=True,
        supports_api_provision=True,
        supports_self_terminate=True,
        max_session_hours=None,
    )

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_VAST_URL,
        timeout: float = 30.0,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("VAST_API_KEY must be non-empty")
        self.api_key = api_key.strip()
        self.base_url = (base_url or DEFAULT_VAST_URL).strip().rstrip("/")
        self.timeout = timeout
        self._opener = opener

    def _resolve_url(self, path: str, *, api_version: Optional[str] = None) -> str:
        base = self.base_url.rstrip("/")
        if api_version in ("v0", "v1"):
            if base.endswith("/api/v0") or base.endswith("/api/v1"):
                base = base[:-2] + api_version
            elif base.endswith("/v0") or base.endswith("/v1"):
                base = base[:-2] + api_version
        return f"{base}/{path.lstrip('/')}"

    def _request(
        self,
        path: str,
        *,
        method: str = "GET",
        params: Optional[dict[str, Any]] = None,
        body: Any = None,
        allow_404: bool = False,
        api_version: Optional[str] = None,
    ) -> Any:
        url = self._resolve_url(path, api_version=api_version)
        return request_json(
            url,
            method=method,
            headers={"Authorization": f"Bearer {self.api_key}"},
            params=params,
            body=body,
            timeout=self.timeout,
            allow_404=allow_404,
            provider=self.name,
            secrets_to_redact=(self.api_key,),
            opener=self._opener,
        )

    def list_prices(
        self,
        gpu_filter: Optional[str] = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[GpuOffer]:
        if isinstance(gpu_count, bool) or int(gpu_count) < 1:
            raise ValueError(f"gpu_count must be >= 1, got {gpu_count}")
        gpu_count = int(gpu_count)

        query: dict[str, Any] = {
            "num_gpus": {"eq": gpu_count},
            "type": "on-demand",
            "order": [["dph_total", "asc"]],
        }
        if in_stock_only:
            query["rentable"] = {"eq": True}
            query["rented"] = {"eq": False}

        res = self._request("bundles/", method="GET", params={"q": json.dumps(query)})
        if isinstance(res, list):
            rows = res
        elif isinstance(res, dict):
            raw_rows = res.get("offers") if "offers" in res else res.get("bundles")
            rows = raw_rows if isinstance(raw_rows, list) else []
        else:
            rows = []

        offers: list[GpuOffer] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_gpus = parse_positive_int(row.get("num_gpus"), default=1)
            if row_gpus != gpu_count:
                continue
            gpu_name = str(row.get("gpu_name") or "").strip()
            if not gpu_name:
                continue
            if gpu_filter and not gpu_matches_filter(gpu_name, gpu_filter):
                continue

            dph = parse_positive_float(row.get("dph_total"))
            if dph is None:
                continue

            rentable = bool(row.get("rentable", True))
            rented = bool(row.get("rented", False))
            in_stock = rentable and not rented
            if in_stock_only and not in_stock:
                continue

            offer_id = str(row.get("id") or "")
            offers.append(
                GpuOffer(
                    provider=self.name,
                    gpu_type=gpu_name,
                    gpu_id=offer_id or gpu_name,
                    gpu_count=row_gpus,
                    hourly_rate_usd=round(dph, 4),
                    vram_gb=_vast_vram_gb(row.get("gpu_ram")),
                    cloud_type=str(cloud_type or "ALL").upper(),
                    region=str(row.get("geolocation") or "") or None,
                    in_stock=in_stock,
                    stock_status="Available" if in_stock else None,
                    cloud_provider="vast",
                    raw=dict(row),
                )
            )

        return sorted(offers, key=lambda o: (o.hourly_rate_usd, o.gpu_type))

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        offer_id = spec.offer_id
        matched_rate = 0.0
        if not offer_id:
            offers = self.list_prices(
                gpu_filter=spec.gpu_type,
                gpu_count=spec.gpu_count,
                cloud_type=spec.cloud_type,
                in_stock_only=True,
            )
            if not offers:
                raise RuntimeError(
                    f"Vast.ai has no rentable {spec.gpu_count}x {spec.gpu_type} offers matching request."
                )
            offer_id = offers[0].gpu_id
            matched_rate = offers[0].hourly_rate_usd

        env_dict = {str(k): str(v) for k, v in spec.env.items()}
        if spec.gpu_count > 1:
            env_dict.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            env_dict.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
            env_dict.setdefault("GORGON_DIST_TIMEOUT_SEC", "1800")

        body: dict[str, Any] = {
            "client_id": "me",
            "image": spec.image.strip(),
            "disk": spec.disk_gb,
            "label": spec.name.strip(),
            "env": env_dict,
            "runtype": "ssh",
        }
        if spec.docker_args:
            body["onstart"] = spec.docker_args

        quoted_offer = urllib.parse.quote(str(offer_id).strip(), safe="")
        res = self._request(f"asks/{quoted_offer}/", method="PUT", body=body)
        if not isinstance(res, dict) or not (res.get("new_contract") or res.get("id")):
            raise RuntimeError(f"Vast.ai create_instance returned unexpected payload: {res!r}")

        inst_id = str(res.get("new_contract") or res.get("id"))
        return InstanceInfo(
            provider=self.name,
            instance_id=inst_id,
            name=spec.name.strip(),
            status=normalize_status(res.get("status") or "PENDING"),
            gpu=spec.gpu_type,
            gpu_count=spec.gpu_count,
            cost_per_hr=matched_rate,
            raw=dict(res),
        )

    def list_instances(self) -> list[InstanceInfo]:
        # Vast.ai retired GET /api/v0/instances/ (410 Gone); use GET /api/v1/instances/ (#629).
        res = self._request("instances/", method="GET", api_version="v1")
        if isinstance(res, list):
            rows = res
        elif isinstance(res, dict):
            raw_rows = res.get("instances") if "instances" in res else res.get("data")
            rows = raw_rows if isinstance(raw_rows, list) else []
        else:
            rows = []
        return [_vast_instance_to_info(r) for r in rows if isinstance(r, dict)]

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        for inst in self.list_instances():
            if inst.instance_id == clean_id:
                return inst
        return None

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        for inst in self.list_instances():
            if inst.name == name and inst.status not in INACTIVE_INSTANCE_STATUSES:
                return inst
        return None

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"instances/{quoted}/", method="PUT", body={"state": "stopped"}, api_version="v0")
        return res if (isinstance(res, dict) and res) else {"id": clean_id, "status": "STOPPED"}

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        # Vast.ai DELETE /api/v1/instances/{id}/ returns 404; keep DELETE /api/v0/instances/{id}/ (#629).
        res = self._request(f"instances/{quoted}/", method="DELETE", allow_404=True, api_version="v0")
        return res if (isinstance(res, dict) and res) else {"id": clean_id, "status": "TERMINATED"}

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        """Return the Vast.ai in-pod self-termination hook targeting `DELETE /api/v0/instances/{id}/`."""
        _ = verify_terminated  # Vast DELETE /instances/{id}/ is idempotent and returns HTTP status directly
        lines = [
            '  _gorgon_vast_id="${VAST_CONTAINERLABEL:-${CONTAINER_ID:-}}"',
            '  if [ -z "${_gorgon_vast_id}" ] || [ -z "${VAST_API_KEY:-}" ]; then',
            "    return 0",
            "  fi",
            '  GORGON_VAST_ID="${_gorgon_vast_id}" python3 - <<\'PYEOF\' || true',
            "import os, sys, urllib.error, urllib.parse, urllib.request",
            'inst_id = os.environ.get("GORGON_VAST_ID", "").strip()',
            'if inst_id.startswith("C.") and inst_id[2:].isdigit():',
            "    inst_id = inst_id[2:]",
            'api_key = os.environ.get("VAST_API_KEY", "").strip()',
            "if inst_id and api_key:",
            '    quoted_id = urllib.parse.quote(inst_id, safe="")',
            '    url = f"https://console.vast.ai/api/v0/instances/{quoted_id}/"',
            '    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}", "User-Agent": "gorgon-cloud-ops/1.0"}, method="DELETE")',
            "    try:",
            "        with urllib.request.urlopen(req, timeout=20) as resp:",
            '            print(f"[gorgon-teardown] vast instance={inst_id} status={resp.status}")',
            "    except urllib.error.HTTPError as exc:",
            "        if exc.code != 404:",
            '            print(f"[gorgon-teardown] Vast HTTP error status={exc.code}", file=sys.stderr)',
            "            raise",
            "    except urllib.error.URLError as exc:",
            '        print(f"[gorgon-teardown] Vast transport error: {type(exc.reason).__name__}", file=sys.stderr)',
            "        raise",
            "PYEOF",
        ]
        return "\n".join(lines)
