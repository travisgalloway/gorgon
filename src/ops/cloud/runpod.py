"""RunPod REST API v2 compute provider adapter (#614, #587).

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import shlex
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

DEFAULT_RUNPOD_REST_URL = "https://api.runpod.io/v2"
_UNAVAILABLE_STOCK = frozenset({"", "none", "null", "out of stock", "out_of_stock", "unavailable"})
_MAX_PAGES = 50


def _normalize_runpod_base_url(base_url: str) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return DEFAULT_RUNPOD_REST_URL
    parsed = urllib.parse.urlparse(cleaned)
    if (parsed.hostname or "").lower() == "rest.runpod.io":
        return DEFAULT_RUNPOD_REST_URL
    path = parsed.path.rstrip("/")
    if path.lower().endswith("/v2"):
        return f"{parsed.scheme}://{parsed.netloc}{path}" if parsed.scheme else cleaned
    for suffix in ("/v1", "/graphql"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{path}/v2"
    return f"{cleaned}/v2"


def _stock_label(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("stockStatus") or raw.get("status")
    if raw is None:
        return None
    label = str(raw).strip()
    if label.lower() in _UNAVAILABLE_STOCK:
        return None
    return label


def _normalize_rest_ports(ports: Any) -> list[str]:
    """Normalize RunPod REST v2 `ports` into a list of non-empty port spec strings (#629)."""
    if ports is None:
        return []
    if isinstance(ports, str):
        return [part.strip() for part in ports.split(",") if part.strip()]
    if isinstance(ports, (list, tuple)):
        out: list[str] = []
        for item in ports:
            if item is None:
                continue
            for part in str(item).split(","):
                cleaned = part.strip()
                if cleaned:
                    out.append(cleaned)
        return out
    cleaned = str(ports).strip()
    return [cleaned] if cleaned else []


def _extract_pod_ssh(pod: dict[str, Any]) -> tuple[Optional[str], Optional[int]]:
    runtime = pod.get("runtime")
    if isinstance(runtime, dict):
        ports = runtime.get("ports")
        if isinstance(ports, list):
            for port in ports:
                if isinstance(port, dict) and port.get("privatePort") == 22:
                    host = port.get("ip")
                    pub = parse_positive_int(port.get("publicPort"))
                    if host and pub is not None:
                        return str(host), pub
    return None, None


def _pod_to_instance_info(pod: dict[str, Any]) -> InstanceInfo:
    machine = pod.get("machine") if isinstance(pod.get("machine"), dict) else {}
    gpu_obj = pod.get("gpu") if isinstance(pod.get("gpu"), dict) else {}
    gpu_name = (
        machine.get("gpuDisplayName")
        or gpu_obj.get("displayName")
        or gpu_obj.get("name")
        or pod.get("gpuDisplayName")
        or pod.get("gpuTypeId")
        or "Unknown"
    )
    runtime = pod.get("runtime") if isinstance(pod.get("runtime"), dict) else {}
    uptime = runtime.get("uptimeInSeconds")
    if uptime is None:
        uptime = pod.get("uptimeSeconds")
    cost = pod.get("costPerHr")
    if cost is None:
        cost = machine.get("costPerHr")
    ssh_host, ssh_port = _extract_pod_ssh(pod)
    return InstanceInfo(
        provider="runpod",
        instance_id=str(pod.get("id") or ""),
        name=str(pod.get("name") or ""),
        status=normalize_status(pod.get("status") or pod.get("desiredStatus")),
        gpu=str(gpu_name),
        gpu_count=parse_positive_int(pod.get("gpuCount"), default=1) or 1,
        cost_per_hr=parse_non_negative_float(cost, default=0.0),
        uptime_seconds=parse_non_negative_float(uptime, default=0.0),
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user="root",
        raw=dict(pod),
    )


class RunPodProvider:
    """ComputeProvider implementation backed by RunPod REST API v2."""

    name: str = "runpod"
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
        base_url: str = DEFAULT_RUNPOD_REST_URL,
        timeout: float = 30.0,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("RUNPOD_API_KEY must be non-empty")
        self.api_key = api_key.strip()
        self.base_url = _normalize_runpod_base_url(base_url)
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
        cloud_upper = str(cloud_type or "ALL").upper()
        if cloud_upper not in ("ALL", "COMMUNITY", "SECURE"):
            raise ValueError(f"cloud_type must be ALL, COMMUNITY, or SECURE, got {cloud_type!r}")

        raw_gpus: list[dict[str, Any]] = []
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGES):
            params: dict[str, Any] = {"gpuCount": gpu_count}
            if cloud_upper != "ALL":
                params["cloudType"] = cloud_upper
            if in_stock_only:
                params["inStock"] = "true"
            if cursor:
                params["cursor"] = cursor
            res = self._request("catalog/gpus", method="GET", params=params)
            if isinstance(res, list):
                raw_gpus.extend(g for g in res if isinstance(g, dict))
                break
            if not isinstance(res, dict):
                break
            items = res.get("gpus") if "gpus" in res else res.get("data")
            if isinstance(items, list):
                raw_gpus.extend(g for g in items if isinstance(g, dict))
            pagination = res.get("pagination") if isinstance(res.get("pagination"), dict) else {}
            next_cursor = pagination.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor.strip() or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        offers: list[GpuOffer] = []
        for row in raw_gpus:
            gpu_id = str(row.get("id") or row.get("gpuTypeId") or "").strip()
            display = str(row.get("displayName") or row.get("name") or gpu_id).strip()
            if not display:
                continue
            if gpu_filter and not (gpu_matches_filter(display, gpu_filter) or gpu_matches_filter(gpu_id, gpu_filter)):
                continue

            pricing = (
                row.get("price")
                if isinstance(row.get("price"), dict)
                else (row.get("pricing") if isinstance(row.get("pricing"), dict) else {})
            )
            avail = row.get("availability") if isinstance(row.get("availability"), dict) else {}
            max_count = row.get("maxCount") if isinstance(row.get("maxCount"), dict) else {}
            comm_price = parse_positive_float(
                row.get("communityPrice") if row.get("communityPrice") is not None else pricing.get("community")
            )
            sec_price = parse_positive_float(
                row.get("securePrice") if row.get("securePrice") is not None else pricing.get("secure")
            )
            comm_stock = _stock_label(row.get("communityLowest") or avail.get("community"))
            if comm_stock is None and row.get("community") is True:
                mc_comm = parse_positive_int(max_count.get("community"))
                if mc_comm is not None:
                    comm_stock = "Available" if mc_comm >= gpu_count else None
                elif "community" not in max_count:
                    comm_stock = "Available"
            sec_stock = _stock_label(row.get("secureLowest") or avail.get("secure"))
            if sec_stock is None and row.get("secure") is True:
                mc_sec = parse_positive_int(max_count.get("secure"))
                if mc_sec is not None:
                    sec_stock = "Available" if mc_sec >= gpu_count else None
                elif "secure" not in max_count:
                    sec_stock = "Available"

            if cloud_upper == "COMMUNITY":
                per_gpu = comm_price
                stock = comm_stock
                chosen_tier = "COMMUNITY"
            elif cloud_upper == "SECURE":
                per_gpu = sec_price
                stock = sec_stock
                chosen_tier = "SECURE"
            else:
                if comm_stock is not None and comm_price is not None:
                    per_gpu = comm_price
                    stock = comm_stock
                    chosen_tier = "COMMUNITY"
                elif sec_stock is not None and sec_price is not None:
                    per_gpu = sec_price
                    stock = sec_stock
                    chosen_tier = "SECURE"
                elif comm_price is not None:
                    per_gpu = comm_price
                    stock = comm_stock
                    chosen_tier = "COMMUNITY"
                else:
                    per_gpu = sec_price
                    stock = sec_stock
                    chosen_tier = "SECURE"

            in_stock = stock is not None
            if in_stock_only and not in_stock:
                continue
            if per_gpu is None:
                continue

            vram_val = parse_positive_float(
                row.get("memory") if row.get("memory") is not None else (row.get("memoryInGb") or row.get("vramGb"))
            )
            offers.append(
                GpuOffer(
                    provider=self.name,
                    gpu_type=display,
                    gpu_id=gpu_id or display,
                    gpu_count=gpu_count,
                    hourly_rate_usd=round(per_gpu * gpu_count, 4),
                    vram_gb=int(vram_val) if vram_val is not None else None,
                    cloud_type=chosen_tier,
                    in_stock=in_stock,
                    stock_status=stock,
                    cloud_provider="runpod",
                    raw=dict(row),
                )
            )

        return sorted(offers, key=lambda o: (o.hourly_rate_usd, o.gpu_type))

    def list_instances(self) -> list[InstanceInfo]:
        pods: list[dict[str, Any]] = []
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGES):
            params: Optional[dict[str, Any]] = {"cursor": cursor} if cursor else None
            res = self._request("pods", method="GET", params=params)
            if isinstance(res, list):
                pods.extend(p for p in res if isinstance(p, dict))
                break
            if not isinstance(res, dict):
                break
            raw_pods = res.get("pods") if "pods" in res else res.get("data")
            if isinstance(raw_pods, list):
                pods.extend(p for p in raw_pods if isinstance(p, dict))
            pagination = res.get("pagination") if isinstance(res.get("pagination"), dict) else {}
            next_cursor = pagination.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor.strip() or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return [_pod_to_instance_info(p) for p in pods]

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"pods/{quoted}", method="GET", allow_404=True)
        if not res:
            return None
        pod = res.get("pod", res) if isinstance(res, dict) else None
        if not isinstance(pod, dict) or not pod.get("id"):
            return None
        return _pod_to_instance_info(pod)

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        for inst in self.list_instances():
            if inst.name == name and inst.status not in INACTIVE_INSTANCE_STATUSES:
                return inst
        return None

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        env_dict = {str(k): str(v) for k, v in spec.env.items()}
        if spec.gpu_count > 1:
            env_dict.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            env_dict.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
            env_dict.setdefault("GORGON_DIST_TIMEOUT_SEC", "1800")

        body: dict[str, Any] = {
            "name": spec.name.strip(),
            "imageName": spec.image.strip(),
            "gpuTypeId": spec.gpu_type.strip(),
            "gpuCount": spec.gpu_count,
            "cloudType": str(spec.cloud_type or "ALL").upper(),
            "volumeInGb": spec.volume_gb,
            "containerDiskInGb": spec.disk_gb,
            "ports": _normalize_rest_ports(spec.ports),
            "env": env_dict,
        }
        if spec.volume_gb > 0:
            body["volumeMountPath"] = "/workspace"
        if spec.network_volume_id:
            body["networkVolumeId"] = spec.network_volume_id.strip()
        if spec.docker_args and spec.docker_args.strip():
            body["args"] = shlex.split(spec.docker_args)
        if spec.stop_at:
            body["stopAt"] = spec.stop_at

        res = self._request("pods", method="POST", body=body)
        pod = res.get("pod", res) if isinstance(res, dict) else {}
        if not isinstance(pod, dict) or not pod.get("id"):
            raise RuntimeError(f"RunPod create_instance returned unexpected payload: {res!r}")
        return _pod_to_instance_info(pod)

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"pods/{quoted}/action", method="POST", body={"action": "stop"})
        return res if (isinstance(res, dict) and res) else {"id": clean_id, "status": "STOPPED"}

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        clean_id = str(instance_id or "").strip()
        if not clean_id:
            raise ValueError("instance_id must be non-empty")
        quoted = urllib.parse.quote(clean_id, safe="")
        res = self._request(f"pods/{quoted}", method="DELETE", allow_404=True)
        return res if (isinstance(res, dict) and res) else {"id": clean_id, "status": "TERMINATED"}

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        """Return the RunPod bash body for `_gorgon_terminate_pod()`."""
        return build_runpod_self_terminate_hook(verify_terminated=verify_terminated)


def build_runpod_self_terminate_hook(*, verify_terminated: bool = True) -> str:
    """Standalone helper returning the RunPod `runpodctl` + REST v2 teardown hook body."""
    default_verify = "1" if verify_terminated else "0"
    lines = [
        '  if [ -z "${RUNPOD_POD_ID:-}" ]; then',
        "    return 0",
        "  fi",
        "  _gorgon_ctl_ok=0",
        "  if command -v runpodctl >/dev/null 2>&1; then",
        '    if runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID"; then _gorgon_ctl_ok=1; fi',
        "  fi",
        '  if [ -n "${RUNPOD_API_KEY:-}" ]; then',
        '    GORGON_CTL_OK="${_gorgon_ctl_ok}" python3 - <<\'PYEOF\' || true',
        "import json, os, sys, urllib.error, urllib.parse, urllib.request",
        'pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()',
        'api_key = os.environ.get("RUNPOD_API_KEY", "").strip()',
        f'verify = os.environ.get("GORGON_VERIFY_TERMINATED", "{default_verify}") == "1"',
        'ctl_ok = os.environ.get("GORGON_CTL_OK", "0") == "1"',
        "if pod_id and api_key:",
        '    base_url = "https://api.runpod.io/v2"',
        '    quoted_id = urllib.parse.quote(pod_id, safe="")',
        '    def _rest(path, method="GET"):',
        '        req = urllib.request.Request(f"{base_url}/{path}", headers={"Content-Type": "application/json", "User-Agent": "gorgon-cloud-pod/1.0", "Authorization": f"Bearer {api_key}"}, method=method)',
        "        try:",
        "            with urllib.request.urlopen(req, timeout=20) as resp:",
        '                raw = resp.read().decode("utf-8")',
        "                return json.loads(raw) if raw else {}",
        "        except urllib.error.HTTPError as exc:",
        '            if exc.code == 404 and method in ("GET", "DELETE"):',
        '                return None if method == "GET" else {}',
        '            print(f"[gorgon-teardown] REST v2 HTTP error status={exc.code}", file=sys.stderr)',
        "            raise",
        "        except urllib.error.URLError as exc:",
        '            print(f"[gorgon-teardown] REST v2 transport error: {type(exc.reason).__name__}", file=sys.stderr)',
        "            raise",
        "    if not ctl_ok:",
        '        _rest(f"pods/{quoted_id}", method="DELETE")',
        "    if verify:",
        '        res = _rest(f"pods/{quoted_id}", method="GET")',
        '        pod = res.get("pod", res) if isinstance(res, dict) else None',
        '        status = str((pod or {}).get("status") or (pod or {}).get("desiredStatus") or "TERMINATED").upper()',
        '        print(f"[gorgon-teardown] pod={pod_id} status={status}")',
        "PYEOF",
        "  fi",
    ]
    return "\n".join(lines)
