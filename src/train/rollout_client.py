"""Portable HTTP / Unix-domain-socket client for `gorgon-serve` RLVR rollout offload (#608).

ABOVE THE SEAM — strictly portable (pure Python stdlib + NumPy; zero `mlx`, `torch`,
`bitsandbytes`, `fla`, or `triton` imports). Registered in `tests/test_import_guard.py`.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import numpy as np

DEFAULT_MIN_SHM_FREE_BYTES = 25 * (1024**3)
VALID_SYNC_DTYPES = ("fp32", "bf16", "fp16")


_NP_TO_ST_DTYPE: Dict[str, str] = {
    "bool": "BOOL",
    "int8": "I8",
    "uint8": "U8",
    "int16": "I16",
    "uint16": "U16",
    "float16": "F16",
    "int32": "I32",
    "uint32": "U32",
    "float32": "F32",
    "int64": "I64",
    "uint64": "U64",
    "float64": "F64",
}


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Pure-NumPy IEEE round-to-nearest-even float32 -> bfloat16 little-endian bytes."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # Preserve NaNs cleanly; round-to-nearest-even for finite/inf values.
    is_nan = np.isnan(f32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        bf16_u16 = np.where(is_nan, np.uint16(0x7FC0), bf16_u16).astype("<u2")
    return bf16_u16.tobytes()


_ST_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_ST_ITEMSIZE: Dict[str, int] = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def convert_safetensors_dtype(
    src_path: Path | str,
    dst_path: Path | str,
    sync_dtype: str = "fp32",
) -> Path:
    """Stream-convert floating-point tensors in `src_path` safetensors to `fp32`, `bf16`, or `fp16`.

    Pure portable NumPy + stdlib safetensors writer (zero `torch`/`mlx` imports). Computes output
    header offsets from the source header first, then streams one tensor at a time directly to
    `dst_path` so peak RAM is bounded to a single tensor rather than the full model.
    """
    norm = str(sync_dtype).strip().lower()
    if norm not in VALID_SYNC_DTYPES:
        raise ValueError(
            f"unsupported sync_dtype {sync_dtype!r}; expected one of {VALID_SYNC_DTYPES}"
        )
    src = Path(src_path)
    dst = Path(dst_path)
    if norm == "fp32":
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    from safetensors import safe_open  # lazy portable import

    with open(src, "rb") as in_f:
        src_hdr_len = struct.unpack("<Q", in_f.read(8))[0]
        src_header = json.loads(in_f.read(src_hdr_len).decode("utf-8"))

    target_st_dtype = "BF16" if norm == "bf16" else "F16"
    out_header: Dict[str, Any] = {}
    tensor_keys: List[str] = []
    if "__metadata__" in src_header:
        out_header["__metadata__"] = dict(src_header["__metadata__"])

    offset = 0
    for key, info in src_header.items():
        if key == "__metadata__":
            continue
        orig_dtype = str(info["dtype"])
        shape = [int(d) for d in info["shape"]]
        n_elems = 1
        for d in shape:
            n_elems *= d
        out_dtype = target_st_dtype if orig_dtype in _ST_FLOAT_DTYPES else orig_dtype
        itemsize = _ST_ITEMSIZE.get(out_dtype)
        if itemsize is None:
            raise ValueError(f"unsupported safetensors dtype {out_dtype!r} for key {key!r}")
        nbytes = n_elems * itemsize
        out_header[key] = {
            "dtype": out_dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        tensor_keys.append(key)
        offset += nbytes

    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    with open(dst, "wb") as out_f, safe_open(str(src), framework="numpy") as sf:
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        for key in tensor_keys:
            arr = sf.get_tensor(key)
            if np.issubdtype(arr.dtype, np.floating):
                if norm == "bf16":
                    out_f.write(_f32_to_bf16_bytes(arr))
                else:
                    out_f.write(np.ascontiguousarray(arr, dtype="<f2").tobytes())
            else:
                out_f.write(np.ascontiguousarray(arr).tobytes())
        out_f.flush()
    return dst


class RolloutServerError(RuntimeError):
    """Error returned by a remote or local `gorgon-serve` RLVR rollout server."""

    def __init__(self, status: int, message: str, payload: Optional[dict[str, Any]] = None):
        super().__init__(f"gorgon-serve HTTP {status}: {message}")
        self.status = int(status)
        self.message = str(message)
        self.payload = payload or {}


@dataclass(frozen=True)
class RolloutGroupResult:
    """Structured response from `POST /v1/rlvr/rollout_group`."""

    policy_version: int
    prompt_prefill_count: int
    completions: List[List[int]]
    token_logps: List[List[float]]
    seq_logp: np.ndarray
    finish_reasons: List[str]
    recorded_routing: Optional[List[List[np.ndarray]]] = None


def resolve_rollout_weight_dir(
    requested: Optional[Path] = None,
    *,
    min_shm_free_bytes: int = DEFAULT_MIN_SHM_FREE_BYTES,
) -> Path:
    """Resolve the local directory for atomic `safetensors` policy weight swaps.

    When `requested` is omitted, prefers `/dev/shm/gorgon-policy-sync` if `/dev/shm`
    exists with at least `min_shm_free_bytes` (default 25 GiB for two 5.11B bf16 snapshots),
    otherwise falls back cleanly to `<tempdir>/gorgon-policy-sync` on ephemeral NVMe/disk.
    """
    if requested is not None:
        out = Path(requested)
        out.mkdir(parents=True, exist_ok=True)
        return out

    shm_root = Path("/dev/shm")
    if shm_root.is_dir():
        try:
            usage = shutil.disk_usage(shm_root)
            if usage.free >= min_shm_free_bytes:
                out = shm_root / "gorgon-policy-sync"
                out.mkdir(parents=True, exist_ok=True)
                return out
        except OSError:
            pass

    out = Path(tempfile.gettempdir()) / "gorgon-policy-sync"
    out.mkdir(parents=True, exist_ok=True)
    return out


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Stdlib `HTTPConnection` talking over a local `AF_UNIX` stream socket."""

    def __init__(self, socket_path: str, timeout: float = 120.0):
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("Unix domain sockets are not supported on this platform")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _parse_routing_capture(raw: Optional[dict[str, Any]]) -> Optional[List[List[np.ndarray]]]:
    """Convert `gorgon-serve` packed `(n_layers, G, seq_len, top_k)` routing into the
    `list[list[np.ndarray]]` format consumed by `align_rollout_routing_for_training`."""
    if not raw:
        return None
    n_layers = int(raw["n_layers"])
    group_size = int(raw["group_size"])
    seq_len = int(raw["seq_len"])
    top_k = int(raw["top_k"])
    data = raw.get("data", [])
    arr = np.asarray(data, dtype=np.int32)
    expected = n_layers * group_size * seq_len * top_k
    if arr.size != expected:
        raise ValueError(
            f"rollout routing payload size mismatch: got {arr.size}, expected {expected} "
            f"for shape ({n_layers}, {group_size}, {seq_len}, {top_k})"
        )
    reshaped = arr.reshape((n_layers, group_size, seq_len, top_k))
    return [[np.ascontiguousarray(reshaped[layer_idx], dtype=np.int32)] for layer_idx in range(n_layers)]


def validate_rollout_endpoint(endpoint: str) -> str:
    """Validate that `endpoint` is a supported `http://`, `https://`, or `unix://` URL."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("rollout_server endpoint must be a non-empty string")
    ep = endpoint.strip()
    if ep.startswith("unix://"):
        sock_path = ep[len("unix://") :]
        if not sock_path:
            raise ValueError("unix:// rollout_server endpoint must include a socket path")
        return ep
    parsed = urlparse(ep)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"unsupported rollout_server endpoint {endpoint!r}; "
            "expected 'http://<host>:<port>', 'https://<host>:<port>', or 'unix://<path>'"
        )
    return ep


class RolloutClient:
    """Synchronous HTTP/UDS client for `gorgon-serve` RLVR rollout and admin routes (#608)."""

    def __init__(self, endpoint: str, *, timeout_s: float = 120.0):
        self.endpoint = validate_rollout_endpoint(endpoint)
        self.timeout_s = float(timeout_s)
        self._unix_socket: Optional[str] = None
        self._host: Optional[str] = None
        self._port: Optional[int] = None
        self._https: bool = False
        self._base_path: str = ""
        self.last_sync_timing: Dict[str, float] = {
            "weight_export_s": 0.0,
            "weight_reload_s": 0.0,
        }

        if self.endpoint.startswith("unix://"):
            self._unix_socket = self.endpoint[len("unix://") :]
        else:
            parsed = urlparse(self.endpoint)
            self._https = parsed.scheme == "https"
            self._host = parsed.hostname
            self._port = parsed.port or (443 if self._https else 80)
            self._base_path = parsed.path.rstrip("/")

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._unix_socket is not None:
            return _UnixHTTPConnection(self._unix_socket, timeout=self.timeout_s)
        assert self._host is not None
        if self._https:
            return http.client.HTTPSConnection(
                self._host, self._port, timeout=self.timeout_s
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)

    def _request_json(
        self, method: str, path: str, body: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        conn = self._open_connection()
        try:
            full_path = f"{self._base_path}{path}"
            headers = {"Accept": "application/json"}
            payload_bytes: Optional[bytes] = None
            if body is not None:
                payload_bytes = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, full_path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
        finally:
            conn.close()

        parsed: dict[str, Any] = {}
        if raw_bytes:
            try:
                decoded = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(decoded, dict):
                    parsed = decoded
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = {"raw": raw_bytes.decode("utf-8", errors="replace")}

        if resp.status >= 400:
            msg = str(parsed.get("error") or resp.reason or "request failed")
            raise RolloutServerError(resp.status, msg, parsed)
        return parsed

    def healthz(self) -> dict[str, Any]:
        """Query `GET /healthz` on the rollout server."""
        return self._request_json("GET", "/healthz")

    def rollout_group(
        self,
        prompt_ids: Sequence[int],
        *,
        group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        eos_ids: Sequence[int] = (),
        seeds: Optional[Sequence[int]] = None,
        return_logprobs: bool = True,
        return_routing: bool = False,
    ) -> RolloutGroupResult:
        """Execute a grouped rollout (`POST /v1/rlvr/rollout_group`)."""
        req_body: dict[str, Any] = {
            "prompt_ids": [int(t) for t in prompt_ids],
            "group_size": int(group_size),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "eos_ids": [int(t) for t in eos_ids],
            "seeds": [int(s) for s in seeds] if seeds is not None else [],
            "return_logprobs": bool(return_logprobs),
            "return_routing": bool(return_routing),
        }
        data = self._request_json("POST", "/v1/rlvr/rollout_group", req_body)
        lanes = data.get("lanes", [])
        completions = [[int(t) for t in lane.get("token_ids", [])] for lane in lanes]
        token_logps = [[float(lp) for lp in lane.get("token_logps", [])] for lane in lanes]
        seq_logp = np.asarray(
            [float(lane.get("seq_logp", 0.0)) for lane in lanes],
            dtype=np.float64,
        )
        finish_reasons = [str(lane.get("finish_reason", "length")) for lane in lanes]
        recorded_routing = _parse_routing_capture(data.get("routing"))
        return RolloutGroupResult(
            policy_version=int(data.get("policy_version", 0)),
            prompt_prefill_count=int(data.get("prompt_prefill_count", 1)),
            completions=completions,
            token_logps=token_logps,
            seq_logp=seq_logp,
            finish_reasons=finish_reasons,
            recorded_routing=recorded_routing,
        )

    def reload_weights(
        self,
        weights_path: Path | str,
        *,
        policy_version: int,
        config_path: Optional[Path | str] = None,
    ) -> dict[str, Any]:
        """Atomically swap policy weights and evict stale prefix cache (`POST /v1/admin/reload_weights`)."""
        body: dict[str, Any] = {
            "weights_path": str(Path(weights_path).resolve()),
            "policy_version": int(policy_version),
        }
        if config_path is not None:
            body["config_path"] = str(Path(config_path).resolve())
        return self._request_json("POST", "/v1/admin/reload_weights", body)

    def sleep(self) -> dict[str, Any]:
        """Release active model weights and caches from device memory (`POST /v1/admin/sleep`)."""
        return self._request_json("POST", "/v1/admin/sleep", {})

    def wake(
        self,
        *,
        weights_path: Optional[Path | str] = None,
        policy_version: Optional[int] = None,
        config_path: Optional[Path | str] = None,
    ) -> dict[str, Any]:
        """Restore weights on device after sleep (`POST /v1/admin/wake`)."""
        body: dict[str, Any] = {}
        if weights_path is not None:
            body["weights_path"] = str(Path(weights_path).resolve())
        if config_path is not None:
            body["config_path"] = str(Path(config_path).resolve())
        if policy_version is not None:
            body["policy_version"] = int(policy_version)
        return self._request_json("POST", "/v1/admin/wake", body)

    def export_and_sync_weights(
        self,
        save_fn: Callable[[str], None],
        weight_dir: Path,
        *,
        policy_version: int,
        colocated_sleep: bool = False,
        sync_dtype: str = "fp32",
    ) -> Path:
        """Atomically export policy weights via `save_fn` and trigger reload/wake.

        Writes to a temporary staging file in `weight_dir`, optionally converts floating-point
        tensors to `bf16`/`fp16` via `convert_safetensors_dtype`, renames atomically to
        `policy_v{policy_version}.safetensors` (along with its `.config.json` sidecar if
        emitted by `save_fn`), invokes `/v1/admin/wake` (when `colocated_sleep=True`) or
        `/v1/admin/reload_weights`, records `self.last_sync_timing`, and cleans up older
        snapshots in `weight_dir`.
        """
        norm_dtype = str(sync_dtype).strip().lower()
        if norm_dtype not in VALID_SYNC_DTYPES:
            raise ValueError(
                f"unsupported sync_dtype {sync_dtype!r}; expected one of {VALID_SYNC_DTYPES}"
            )
        weight_dir = Path(weight_dir)
        weight_dir.mkdir(parents=True, exist_ok=True)
        tmp_weights = weight_dir / f".policy_v{policy_version}.tmp.safetensors"
        tmp_cast = weight_dir / f".policy_v{policy_version}.{norm_dtype}.tmp.safetensors"
        final_weights = weight_dir / f"policy_v{policy_version}.safetensors"
        tmp_cfg = Path(f"{tmp_weights}.config.json")
        final_cfg = Path(f"{final_weights}.config.json")

        t_exp0 = time.monotonic()
        try:
            save_fn(str(tmp_weights))
            if norm_dtype != "fp32":
                convert_safetensors_dtype(tmp_weights, tmp_cast, sync_dtype=norm_dtype)
                tmp_weights.unlink(missing_ok=True)
                if tmp_cfg.exists():
                    os.replace(tmp_cfg, final_cfg)
                os.replace(tmp_cast, final_weights)
            else:
                if tmp_cfg.exists():
                    os.replace(tmp_cfg, final_cfg)
                os.replace(tmp_weights, final_weights)
        except BaseException:
            for orphan in (tmp_weights, tmp_cast, tmp_cfg):
                try:
                    orphan.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        export_s = time.monotonic() - t_exp0

        cfg_arg = final_cfg if final_cfg.exists() else None
        t_rel0 = time.monotonic()
        if colocated_sleep:
            self.wake(
                weights_path=final_weights,
                policy_version=policy_version,
                config_path=cfg_arg,
            )
        else:
            self.reload_weights(
                final_weights,
                policy_version=policy_version,
                config_path=cfg_arg,
            )
        reload_s = time.monotonic() - t_rel0
        self.last_sync_timing = {
            "weight_export_s": float(export_s),
            "weight_reload_s": float(reload_s),
        }

        # Prune older policy_v*.safetensors snapshots in weight_dir to bound /dev/shm usage.
        for old in weight_dir.glob("policy_v*.safetensors*"):
            if old not in (final_weights, final_cfg):
                try:
                    old.unlink()
                except OSError:
                    pass
        return final_weights
