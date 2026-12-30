"""Shadeform REST API v1 compute provider adapter (#614).

Targets `https://api.shadeform.ai/v1` with `X-API-KEY` authentication.
ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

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

DEFAULT_SHADEFORM_URL = "https://api.shadeform.ai/v1"


def _shadeform_hourly_usd(row: dict[str, Any]) -> Optional[float]:
    """Normalize Shadeform hourly price (dollars if `hourly_price_usd`, else cents in `hourly_price`)."""
    usd = parse_positive_float(row.get("hourly_price_usd"))
    if usd is not None:
        return round(usd, 4)
    raw_cents = parse_positive_float(row.get("hourly_price"))
    if raw_cents is None:
        return None
    # Shadeform v1 returns `hourly_price` in cents/hr (e.g. 249 -> $2.49/hr).
    return round(raw_cents / 100.0, 4)


def _shadeform_instance_to_info(data: dict[str, Any]) -> InstanceInfo:
    cfg = data.get("configuration") if isinstance(data.get("configuration"), dict) else {}
    gpu_name = (
        cfg.get("gpu_type")
        or data.get("gpu_type")
        or data.get("shade_instance_type")
        or "Unknown"
    )
    gpu_count = parse_positive_int(cfg.get("num_gpus") or data.get("num_gpus"), default=1) or 1
    hourly_usd = _shadeform_hourly_usd(data) or 0.0
    ssh_host = data.get("ip") or data.get("ssh_host")
    ssh_port_raw = data.get("ssh_port")
    ssh_port = parse_positive_int(ssh_port_raw) if ssh_port_raw is not None else (22 if ssh_host else None)
    ssh_user = str(data.get("ssh_user") or "shadeform")
    return InstanceInfo(
        provider="shadeform",
        instance_id=str(data.get("id") or ""),
        name=str(data.get("name") or ""),
        status=normalize_status(data.get("status")),
        gpu=str(gpu_name),
        gpu_count=gpu_count,
        cost_per_hr=float(hourly_usd),
        uptime_seconds=parse_non_negative_float(data.get("uptime_seconds"), default=0.0),
        ssh_host=str(ssh_host) if ssh_host else None,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        raw=dict(data),
    )


class ShadeformProvider:
    """ComputeProvider implementation backed by Shadeform REST API v1."""

    name: str = "shadeform"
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
        base_url: str = DEFAULT_SHADEFORM_URL,
        timeout: float = 30.0,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("SHADEFORM_API_KEY must be non-empty")
        self.api_key = api_key.strip()
        self.base_url = (base_url or DEFAULT_SHADEFORM_URL).strip().rstrip("/")
        self.timeout = timeout
        self._opener = opener

    def _request(
        self,
        path: str,
        *,
        method: str = "GET",
        params: Optional[dict[str, Any]] = None,
        body: Any = None,
        allow_404: bool = False,
    ) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        return request_json(
            url,
            method=method,
            headers={"X-API-KEY": self.api_key},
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

        params: dict[str, Any] = {"num_gpus": gpu_count}
        if in_stock_only:
            params["available"] = "true"
        res = self._request("instances/types", method="GET", params=params)
        if isinstance(res, list):
            rows = res
        elif isinstance(res, dict):
            raw_rows = res.get("instance_types") if "instance_types" in res else res.get("data")
            rows = raw_rows if isinstance(raw_rows, list) else []
        else:
            rows = []

        offers: list[GpuOffer] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            cfg = row.get("configuration") if isinstance(row.get("configuration"), dict) else {}
            row_gpus = parse_positive_int(cfg.get("num_gpus") or row.get("num_gpus"), default=1)
            if row_gpus != gpu_count:
                continue

            gpu_name = str(cfg.get("gpu_type") or row.get("gpu_type") or row.get("shade_instance_type") or "").strip()
            shade_id = str(row.get("shade_instance_type") or row.get("cloud_instance_type") or gpu_name).strip()
            if not gpu_name:
                continue
            if gpu_filter and not (gpu_matches_filter(gpu_name, gpu_filter) or gpu_matches_filter(shade_id, gpu_filter)):
                continue

            hourly_usd = _shadeform_hourly_usd(row)
            if hourly_usd is None:
                continue

            avail_list = row.get("availability")
            region: Optional[str] = None
            in_stock = False
            if isinstance(avail_list, list):
                for entry in avail_list:
                    if isinstance(entry, dict) and entry.get("available"):
                        in_stock = True
                        region = str(entry.get("region") or entry.get("display_name") or "") or None
                        break
            else:
                in_stock = bool(row.get("available", True))
                region = str(row.get("region") or "") or None

            if in_stock_only and not in_stock:
                continue

            vram_val = parse_positive_float(cfg.get("vram_per_gpu_in_gb") or row.get("vram_per_gpu_in_gb"))
            offers.append(
                GpuOffer(
                    provider=self.name,
                    gpu_type=gpu_name,
                    gpu_id=shade_id,
                    gpu_count=row_gpus,
                    hourly_rate_usd=hourly_usd,
                    vram_gb=int(vram_val) if vram_val is not None else None,
                    cloud_type=str(cloud_type or "ALL").upper(),
                    region=region,
                    in_stock=in_stock,
                    stock_status="Available" if in_stock else None,
                    cloud_provider=str(row.get("cloud") or "shadeform"),
                    raw=dict(row),
                )
            )

        return sorted(offers, key=lambda o: (o.hourly_rate_usd, o.gpu_type))

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        cloud = spec.extra.get("cloud")
        region = spec.region or spec.extra.get("region")
        shade_instance_type = spec.offer_id or spec.extra.get("shade_instance_type")

        if not (cloud and region and shade_instance_type):
            offers = self.list_prices(
                gpu_filter=spec.gpu_type,
                gpu_count=spec.gpu_count,
                cloud_type=spec.cloud_type,
                in_stock_only=True,
            )
            if not offers:
                raise RuntimeError(
                    f"Shadeform has no available {spec.gpu_count}x {spec.gpu_type} offers in stock."
                )
            best = offers[0]
            cloud = cloud or best.cloud_provider or best.raw.get("cloud") or "nebius"
            region = region or best.region or "us-east-1"
            shade_instance_type = shade_instance_type or best.gpu_id

        body: dict[str, Any] = {
            "cloud": cloud,
            "region": region,
            "shade_instance_type": shade_instance_type,
            "shade_cloud": True,
            "name": spec.name.strip(),
        }
        if spec.ssh_key_id:
            body["ssh_key_id"] = spec.ssh_key_id

        env_dict = {str(k): str(v) for k, v in spec.env.items()}
        if spec.gpu_count > 1:
            env_dict.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            env_dict.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
            env_dict.setdefault("GORGON_DIST_TIMEOUT_SEC", "1800")
        if spec.image or spec.docker_args or env_dict:
            docker_cfg: dict[str, Any] = {"image": spec.image}
            if spec.docker_args:
                docker_cfg["args"] = spec.docker_args
            if env_dict:
                docker_cfg["envs"] = [{"name": k, "value": v} for k, v in env_dict.items()]
            body["launch_configuration"] = {
                "type": "docker",
                "docker_configuration": docker_cfg,
            }

        res = self._request("instances/create", method="POST", body=body)
        if not isinstance(res, dict) or not res.get("id"):
            raise RuntimeError(f"Shadeform create_instance returned unexpected payload: {res!r}")

        inst_id = str(res["id"])
        return InstanceInfo(
            provider=self.name,
            instance_id=inst_id,
            name=spec.name.strip(),
            status=normalize_status(res.get("status") or "PENDING"),
            gpu=spec.gpu_type,
            gpu_count=spec.gpu_count,
            cost_per_hr=_shadeform_hourly_usd(res) or 0.0,
            raw=dict(res),
        )

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"instances/{quoted}/info", method="GET", allow_404=True)
        if not isinstance(res, dict) or not res.get("id"):
            return None
        return _shadeform_instance_to_info(res)

    def list_instances(self) -> list[InstanceInfo]:
        res = self._request("instances", method="GET")
        if isinstance(res, list):
            items = res
        elif isinstance(res, dict):
            raw_items = res.get("instances") if "instances" in res else res.get("data")
            items = raw_items if isinstance(raw_items, list) else []
        else:
            items = []
        return [_shadeform_instance_to_info(item) for item in items if isinstance(item, dict)]

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        for inst in self.list_instances():
            if inst.name == name and inst.status not in INACTIVE_INSTANCE_STATUSES:
                return inst
        return None

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        # Shadeform v1 does not expose a separate pause/stop endpoint; delete to prevent idle billing.
        res = self.terminate_instance(instance_id)
        res.setdefault("note", "Shadeform v1 does not support pause/stop; instance deleted")
        return res

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"instances/{quoted}/delete", method="POST", allow_404=True)
        return res if (isinstance(res, dict) and res) else {"id": clean_id, "status": "TERMINATED"}

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        """Return the Shadeform in-pod self-termination hook targeting `POST /v1/instances/{id}/delete`."""
        default_verify = "1" if verify_terminated else "0"
        lines = [
            '  if [ -z "${SHADEFORM_INSTANCE_ID:-}" ] || [ -z "${SHADEFORM_API_KEY:-}" ]; then',
            "    return 0",
            "  fi",
            "  python3 - <<'PYEOF' || true",
            "import json, os, sys, urllib.error, urllib.parse, urllib.request",
            'inst_id = os.environ.get("SHADEFORM_INSTANCE_ID", "").strip()',
            'api_key = os.environ.get("SHADEFORM_API_KEY", "").strip()',
            f'verify = os.environ.get("GORGON_VERIFY_TERMINATED", "{default_verify}") == "1"',
            "if inst_id and api_key:",
            '    base_url = "https://api.shadeform.ai/v1"',
            '    quoted_id = urllib.parse.quote(inst_id, safe="")',
            '    def _req(path, method="POST"):',
            '        req = urllib.request.Request(f"{base_url}/{path}", headers={"Content-Type": "application/json", "X-API-KEY": api_key, "User-Agent": "gorgon-cloud-ops/1.0"}, method=method)',
            "        try:",
            "            with urllib.request.urlopen(req, timeout=20) as resp:",
            '                raw = resp.read().decode("utf-8", errors="replace")',
            "                return json.loads(raw) if raw.strip() else {}",
            "        except urllib.error.HTTPError as exc:",
            "            if exc.code == 404:",
            "                return None",
            '            print(f"[gorgon-teardown] Shadeform HTTP error status={exc.code}", file=sys.stderr)',
            "            raise",
            "        except urllib.error.URLError as exc:",
            '            print(f"[gorgon-teardown] Shadeform transport error: {type(exc.reason).__name__}", file=sys.stderr)',
            "            raise",
            '    _req(f"instances/{quoted_id}/delete", method="POST")',
            "    if verify:",
            '        info = _req(f"instances/{quoted_id}/info", method="GET")',
            '        status = str((info or {}).get("status") or "TERMINATED").upper()',
            '        print(f"[gorgon-teardown] shadeform instance={inst_id} status={status}")',
            "PYEOF",
        ]
        return "\n".join(lines)
