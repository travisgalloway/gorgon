"""Automated GPU host pre-flight gate above the hardware seam (#622).

Validates newly provisioned cloud GPU hosts in ~15 seconds before dependency
installation or dataset downloads:

  1. ``gcc --version`` (catches ``-runtime`` CUDA images missing Triton JIT compiler)
  2. ``nvidia-smi`` + isolated CUDA init subprocess probe (catches driver errors,
     broken ``nvidia-fabricmanager`` / CUDA Error 802, and GPU count mismatches)
  3. Per-GPU ``power.limit`` and ``clocks.max.sm`` ceilings (catches operator
     power/clock caps such as 100 W / 210 MHz)
  4. ``df -BG <cache_dir>`` free space (catches undersized local NVMe volumes)
  5. Multi-GPU ``torchrun`` 128 MB NCCL AllReduce bus bandwidth (catches crippled
     dual-NUMA PCIe interconnects; skipped cleanly on single-GPU hosts or with
     ``--skip-nccl``)

ABOVE THE SEAM — stdlib only; no ``mlx``, ``torch``, ``bitsandbytes``, ``fla``,
or ``triton`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from typing import Any, Callable, Mapping, Optional, Sequence


class PreflightFailureCode(str, Enum):
    """Deterministic classification codes for GPU pre-flight outcomes."""

    PASS = "PASS"
    PREFLIGHT_NO_GCC = "PREFLIGHT_NO_GCC"
    PREFLIGHT_CUDA_ERROR = "PREFLIGHT_CUDA_ERROR"
    PREFLIGHT_LOW_POWER = "PREFLIGHT_LOW_POWER"
    PREFLIGHT_LOW_DISK = "PREFLIGHT_LOW_DISK"
    PREFLIGHT_LOW_NCCL = "PREFLIGHT_LOW_NCCL"


EXIT_CODES: dict[PreflightFailureCode, int] = {
    PreflightFailureCode.PASS: 0,
    PreflightFailureCode.PREFLIGHT_NO_GCC: 10,
    PreflightFailureCode.PREFLIGHT_CUDA_ERROR: 11,
    PreflightFailureCode.PREFLIGHT_LOW_POWER: 12,
    PreflightFailureCode.PREFLIGHT_LOW_DISK: 13,
    PreflightFailureCode.PREFLIGHT_LOW_NCCL: 14,
}

NCCL_JSON_PREFIX = "PREFLIGHT_NCCL_JSON:"

CUDA_INIT_PROBE_CODE = (
    "import json, sys\n"
    "try:\n"
    "    import torch\n"
    "except Exception as exc:\n"
    "    sys.stderr.write(f'torch import failed: {exc}\\n')\n"
    "    sys.exit(2)\n"
    "try:\n"
    "    available = bool(torch.cuda.is_available())\n"
    "    count = int(torch.cuda.device_count()) if available else 0\n"
    "    if available and count > 0:\n"
    "        _t = torch.zeros(1, device='cuda:0')\n"
    "        torch.cuda.synchronize()\n"
    "    payload = {\n"
    "        'cuda_available': available,\n"
    "        'device_count': count,\n"
    "        'cuda_version': getattr(torch.version, 'cuda', None),\n"
    "    }\n"
    "    print(json.dumps(payload, allow_nan=False))\n"
    "except Exception as exc:\n"
    "    sys.stderr.write(f'cuda init failed: {exc}\\n')\n"
    "    sys.exit(3)\n"
)

_FABRICMANAGER_ERROR_PATTERNS = (
    re.compile(r"\berror\s*:?\s*802\b", re.IGNORECASE),
    re.compile(r"cudaerror\s*\(\s*802\s*\)", re.IGNORECASE),
    re.compile(r"cudaErrorSystemNotReady", re.IGNORECASE),
    re.compile(r"system\s+not\s+yet\s+initialized", re.IGNORECASE),
    re.compile(r"nvidia-fabricmanager|fabricmanager", re.IGNORECASE),
    re.compile(r"driver/library\s+version\s+mismatch", re.IGNORECASE),
    re.compile(r"nvidia-smi\s+has\s+failed", re.IGNORECASE),
)

_CUDA_VERSION_RE = re.compile(r"CUDA\s+Version:\s*([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)
_NUMERIC_TOKEN_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")
_DF_GB_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)(?:[Gg][Bb]?)?$")


@dataclass(frozen=True)
class CommandResult:
    """Captured result from an external pre-flight probe command."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    not_found: bool = False


CommandRunner = Callable[
    [Sequence[str], float, Optional[Mapping[str, str]]],
    CommandResult,
]


def default_command_runner(
    cmd: Sequence[str],
    timeout_s: float,
    env: Optional[Mapping[str, str]] = None,
) -> CommandResult:
    """Execute a subprocess command with bounded timeout and safe error capture."""
    run_env: Optional[dict[str, str]] = None
    if env is not None:
        run_env = os.environ.copy()
        run_env.update(env)
    use_new_session = os.name == "posix"
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=run_env,
            start_new_session=use_new_session,
        )
    except FileNotFoundError as exc:
        return CommandResult(
            returncode=127,
            stdout="",
            stderr=str(exc),
            not_found=True,
        )
    except OSError as exc:
        return CommandResult(
            returncode=126,
            stdout="",
            stderr=str(exc),
        )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return CommandResult(
            returncode=int(proc.returncode),
            stdout=stdout or "",
            stderr=stderr or "",
        )
    except subprocess.TimeoutExpired:
        if use_new_session:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        else:
            proc.kill()
        try:
            out, err = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = "", ""
        return CommandResult(
            returncode=124,
            stdout=out or "",
            stderr=err or f"command timed out after {timeout_s:.1f}s",
            timed_out=True,
        )


@dataclass(frozen=True)
class GpuReading:
    """Per-GPU telemetry parsed from ``nvidia-smi --query-gpu``."""

    name: str
    power_limit_w: Optional[float]
    max_sm_clock_mhz: Optional[int]


@dataclass(frozen=True)
class PreflightConfig:
    """Threshold and execution parameters for ``run_preflight``."""

    expected_gpus: Optional[int] = None
    min_power_w: float = 350.0
    min_sm_clock_mhz: int = 500
    cache_dir: str = "/tmp"
    min_disk_gb: float = 400.0
    min_busbw_gbps: float = 100.0
    nccl_size_mb: int = 128
    nccl_duration_s: float = 5.0
    nccl_timeout_s: float = 30.0
    skip_nccl: bool = False
    probe_timeout_s: float = 15.0
    worker_script: Optional[str] = None
    python_executable: Optional[str] = None

    def __post_init__(self) -> None:
        if self.expected_gpus is not None:
            if isinstance(self.expected_gpus, bool) or self.expected_gpus < 1:
                raise ValueError(f"expected_gpus must be >= 1, got {self.expected_gpus!r}")

        for name in ("min_power_w", "min_disk_gb", "min_busbw_gbps", "min_sm_clock_mhz"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")

        for name in ("nccl_size_mb", "nccl_duration_s", "nccl_timeout_s", "probe_timeout_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")


def _finite_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return fval


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


@dataclass(frozen=True)
class PreflightVerdict:
    """Structured machine-readable GPU host pre-flight verdict."""

    passed: bool
    failure_code: PreflightFailureCode
    gpu_name: Optional[str] = None
    gpu_count: Optional[int] = None
    min_power_limit_w: Optional[float] = None
    free_nvme_gb: Optional[float] = None
    nccl_busbw_gbps: Optional[float] = None
    cuda_version: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.failure_code]

    def to_dict(self) -> dict[str, Any]:
        details_out = _sanitize_json_value(dict(self.details))
        details_out.setdefault("exit_code", self.exit_code)
        return {
            "passed": bool(self.passed),
            "failure_code": self.failure_code.value,
            "gpu_name": self.gpu_name,
            "gpu_count": self.gpu_count,
            "min_power_limit_w": _finite_float(self.min_power_limit_w),
            "free_nvme_gb": _finite_float(self.free_nvme_gb),
            "nccl_busbw_gbps": _finite_float(self.nccl_busbw_gbps),
            "cuda_version": self.cuda_version,
            "details": details_out,
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: Optional[int] = None) -> str:
        """Serialize verdict to strict RFC 8259 JSON (rejecting NaN/Infinity)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreflightVerdict":
        if not isinstance(data, Mapping):
            raise ValueError(f"verdict must be a JSON object, got {type(data).__name__}")
        raw_code = data.get("failure_code")
        try:
            failure_code = PreflightFailureCode(str(raw_code))
        except ValueError as exc:
            raise ValueError(f"unknown failure_code: {raw_code!r}") from exc
        return cls(
            passed=bool(data.get("passed", False)),
            failure_code=failure_code,
            gpu_name=data.get("gpu_name"),
            gpu_count=int(data["gpu_count"]) if data.get("gpu_count") is not None else None,
            min_power_limit_w=(
                float(data["min_power_limit_w"])
                if data.get("min_power_limit_w") is not None
                else None
            ),
            free_nvme_gb=(
                float(data["free_nvme_gb"])
                if data.get("free_nvme_gb") is not None
                else None
            ),
            nccl_busbw_gbps=(
                float(data["nccl_busbw_gbps"])
                if data.get("nccl_busbw_gbps") is not None
                else None
            ),
            cuda_version=data.get("cuda_version"),
            details=dict(data.get("details") or {}),
            warnings=list(data.get("warnings") or []),
        )


def is_cuda_fabricmanager_error(text: str) -> bool:
    """Return True if command output indicates CUDA Error 802 or driver/fabricmanager fault."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _FABRICMANAGER_ERROR_PATTERNS)


def _parse_optional_float(token: str) -> Optional[float]:
    cleaned = token.strip()
    if not cleaned or cleaned.startswith("[") or cleaned.upper() in {"N/A", "NA", "NONE"}:
        return None
    match = _NUMERIC_TOKEN_RE.match(cleaned)
    if not match:
        raise ValueError(f"cannot parse numeric value from {token!r}")
    val = float(match.group(1))
    if not math.isfinite(val):
        raise ValueError(f"non-finite numeric value from {token!r}")
    return val


def parse_nvidia_smi_output(stdout: str) -> list[GpuReading]:
    """Parse ``nvidia-smi --query-gpu=name,power.limit,clocks.max.sm --format=csv,noheader,nounits``."""
    readings: list[GpuReading] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"unexpected nvidia-smi CSV row: {raw_line!r}")
        name = parts[0]
        if not name:
            raise ValueError(f"empty GPU name in nvidia-smi row: {raw_line!r}")
        power_limit_w = _parse_optional_float(parts[1])
        sm_clock_f = _parse_optional_float(parts[2])
        max_sm_clock_mhz = int(round(sm_clock_f)) if sm_clock_f is not None else None
        readings.append(
            GpuReading(
                name=name,
                power_limit_w=power_limit_w,
                max_sm_clock_mhz=max_sm_clock_mhz,
            )
        )
    if not readings:
        raise ValueError("nvidia-smi produced no GPU rows")
    return readings


def parse_cuda_version(stdout: str) -> Optional[str]:
    """Extract ``CUDA Version: X.Y`` from ``nvidia-smi`` banner output."""
    match = _CUDA_VERSION_RE.search(stdout or "")
    return match.group(1) if match else None


def parse_df_bg_output(stdout: str) -> float:
    """Parse available gigabytes from GNU ``df -BG <path>`` output.

    Handles both standard single-line rows and wrapped rows where a long
    filesystem device name appears on its own line.
    """
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"unexpected df -BG output: {stdout!r}")
    # Skip header line; flatten remaining tokens to handle wrapped device names.
    tokens: list[str] = []
    for line in lines[1:]:
        tokens.extend(line.split())
    if len(tokens) < 4:
        raise ValueError(f"insufficient columns in df -BG output: {stdout!r}")
    avail_token = tokens[3]
    match = _DF_GB_RE.match(avail_token)
    if not match:
        raise ValueError(f"cannot parse available GB from df -BG token {avail_token!r}")
    val = float(match.group(1))
    if not math.isfinite(val):
        raise ValueError(f"non-finite disk space value: {avail_token!r}")
    return val


def compute_nccl_busbw_gbps(
    *,
    size_bytes: int,
    elapsed_s: float,
    iters: int,
    world_size: int,
) -> tuple[float, float]:
    """Compute ``(algbw_gbps, busbw_gbps)`` for NCCL AllReduce using standard nccl-tests math.

    ``algbw = (size_bytes / (elapsed_s / iters)) / 1e9``
    ``busbw = algbw * 2 * (world_size - 1) / world_size`` (for ``world_size > 1``).
    """
    if size_bytes <= 0:
        raise ValueError(f"size_bytes must be positive, got {size_bytes}")
    if iters <= 0:
        raise ValueError(f"iters must be positive, got {iters}")
    if elapsed_s <= 0.0 or not math.isfinite(elapsed_s):
        raise ValueError(f"elapsed_s must be finite and positive, got {elapsed_s}")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")

    avg_s = elapsed_s / iters
    algbw_gbps = (size_bytes / avg_s) / 1e9
    busbw_gbps = (
        algbw_gbps * (2.0 * (world_size - 1) / world_size)
        if world_size > 1
        else algbw_gbps
    )
    return algbw_gbps, busbw_gbps


def parse_nccl_worker_output(stdout: str) -> dict[str, Any]:
    """Parse the structured JSON telemetry emitted by ``scripts/preflight_gpu.py --nccl-worker``."""
    for raw_line in reversed(stdout.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        candidate: Optional[str] = None
        if line.startswith(NCCL_JSON_PREFIX):
            candidate = line[len(NCCL_JSON_PREFIX) :].strip()
        elif line.startswith("{") and line.endswith("}"):
            candidate = line
        if candidate is None:
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "busbw_gbps" in payload:
            raw_busbw = payload["busbw_gbps"]
            if isinstance(raw_busbw, bool) or not isinstance(raw_busbw, (int, float, str)):
                raise ValueError(f"invalid busbw_gbps value: {raw_busbw!r}")
            try:
                busbw = float(raw_busbw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid busbw_gbps value: {raw_busbw!r}") from exc
            if not math.isfinite(busbw) or busbw < 0.0:
                raise ValueError(f"invalid busbw_gbps value: {raw_busbw!r}")
            payload["busbw_gbps"] = busbw
            return payload
    raise ValueError("no valid NCCL worker JSON payload found in stdout")


def _default_worker_script() -> str:
    repo_root = Path(__file__).resolve().parents[3]
    return str(repo_root / "scripts" / "preflight_gpu.py")


def _summarize_error(res: CommandResult, default_msg: str) -> str:
    if res.timed_out:
        return res.stderr.strip() or f"{default_msg} (timed out)"
    if res.not_found:
        return res.stderr.strip() or f"{default_msg} (command not found)"
    text = (res.stderr or res.stdout).strip()
    if text:
        # Keep concise single-line or bounded summary for JSON details.
        return text[:500]
    return f"{default_msg} (exit {res.returncode})"


def run_preflight(
    config: Optional[PreflightConfig] = None,
    *,
    runner: Optional[CommandRunner] = None,
) -> PreflightVerdict:
    """Execute the fail-fast GPU host pre-flight gate and return a ``PreflightVerdict``."""
    cfg = config or PreflightConfig()
    exec_cmd = runner or default_command_runner
    warnings: list[str] = []

    # 1. Compiler check (gcc --version) for Triton JIT
    gcc_res = exec_cmd(["gcc", "--version"], cfg.probe_timeout_s, None)
    if gcc_res.not_found or gcc_res.timed_out or gcc_res.returncode != 0:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_NO_GCC,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_NO_GCC],
                "stage": "gcc",
                "error": _summarize_error(gcc_res, "gcc --version failed"),
            },
            warnings=warnings,
        )

    # 2a. nvidia-smi telemetry & driver health
    smi_query_cmd = [
        "nvidia-smi",
        "--query-gpu=name,power.limit,clocks.max.sm",
        "--format=csv,noheader,nounits",
    ]
    smi_res = exec_cmd(smi_query_cmd, cfg.probe_timeout_s, None)
    smi_combined = f"{smi_res.stdout}\n{smi_res.stderr}"
    if (
        smi_res.not_found
        or smi_res.timed_out
        or smi_res.returncode != 0
        or is_cuda_fabricmanager_error(smi_combined)
    ):
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "nvidia_smi",
                "error": _summarize_error(smi_res, "nvidia-smi query failed"),
            },
            warnings=warnings,
        )

    try:
        readings = parse_nvidia_smi_output(smi_res.stdout)
    except ValueError as exc:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "nvidia_smi_parse",
                "error": str(exc),
            },
            warnings=warnings,
        )

    gpu_count = len(readings)
    gpu_name = readings[0].name
    distinct_names = sorted({r.name for r in readings})
    if len(distinct_names) > 1:
        warnings.append(f"heterogeneous GPUs detected: {', '.join(distinct_names)}")

    power_values = [r.power_limit_w for r in readings if r.power_limit_w is not None]
    min_power_limit_w = min(power_values) if power_values else None
    clock_values = [r.max_sm_clock_mhz for r in readings if r.max_sm_clock_mhz is not None]
    min_max_sm_clock_mhz = min(clock_values) if clock_values else None

    # Query banner for CUDA version (also catches fabricmanager/driver errors).
    cuda_version: Optional[str] = None
    banner_res = exec_cmd(["nvidia-smi"], cfg.probe_timeout_s, None)
    banner_combined = f"{banner_res.stdout}\n{banner_res.stderr}"
    if (
        banner_res.not_found
        or banner_res.timed_out
        or banner_res.returncode != 0
        or is_cuda_fabricmanager_error(banner_combined)
    ):
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=parse_cuda_version(banner_res.stdout),
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "nvidia_smi_banner",
                "error": _summarize_error(banner_res, "nvidia-smi failed"),
            },
            warnings=warnings,
        )
    cuda_version = parse_cuda_version(banner_res.stdout)

    if cfg.expected_gpus is not None and gpu_count != cfg.expected_gpus:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "gpu_count",
                "expected_gpus": cfg.expected_gpus,
                "observed_gpus": gpu_count,
                "error": f"expected {cfg.expected_gpus} GPUs, observed {gpu_count}",
            },
            warnings=warnings,
        )

    # 2b. Isolated CUDA runtime / fabricmanager initialization subprocess probe
    python_exe = cfg.python_executable or sys.executable
    cuda_probe_res = exec_cmd(
        [python_exe, "-c", CUDA_INIT_PROBE_CODE],
        cfg.probe_timeout_s,
        None,
    )
    probe_combined = f"{cuda_probe_res.stdout}\n{cuda_probe_res.stderr}"
    if (
        cuda_probe_res.not_found
        or cuda_probe_res.timed_out
        or cuda_probe_res.returncode != 0
        or is_cuda_fabricmanager_error(probe_combined)
    ):
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "cuda_init",
                "error": _summarize_error(cuda_probe_res, "CUDA initialization probe failed"),
            },
            warnings=warnings,
        )

    try:
        probe_payload = json.loads(cuda_probe_res.stdout.strip().splitlines()[-1])
        if not isinstance(probe_payload, dict):
            raise ValueError(f"expected JSON object, got {type(probe_payload).__name__}")
        cuda_available = bool(probe_payload.get("cuda_available", False))
        raw_device_count = probe_payload.get("device_count", 0)
        if isinstance(raw_device_count, bool) or raw_device_count is None:
            raise ValueError(f"invalid device_count: {raw_device_count!r}")
        cuda_device_count = int(raw_device_count)
    except (IndexError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "cuda_init_parse",
                "error": f"invalid CUDA init probe output: {exc}",
            },
            warnings=warnings,
        )

    if cuda_version is None and probe_payload.get("cuda_version"):
        cuda_version = str(probe_payload["cuda_version"])

    if not cuda_available or cuda_device_count <= 0 or cuda_device_count != gpu_count:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                "stage": "cuda_init",
                "cuda_available": cuda_available,
                "cuda_device_count": cuda_device_count,
                "error": (
                    f"CUDA runtime unhealthy: available={cuda_available}, "
                    f"device_count={cuda_device_count} (nvidia-smi={gpu_count})"
                ),
            },
            warnings=warnings,
        )

    # 3. Power limit & SM clock ceiling checks
    missing_power = any(r.power_limit_w is None for r in readings)
    if missing_power or min_power_limit_w is None or min_power_limit_w < cfg.min_power_w:
        if min_power_limit_w is not None and min_power_limit_w < cfg.min_power_w:
            power_err = (
                f"GPU power.limit {min_power_limit_w} W is below threshold "
                f"{cfg.min_power_w} W"
            )
        else:
            power_err = (
                "one or more GPUs reported unavailable power.limit "
                "([N/A] or [Not Supported])"
            )
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_POWER,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_POWER],
                "stage": "power_limit",
                "min_power_w_threshold": cfg.min_power_w,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "error": power_err,
            },
            warnings=warnings,
        )

    missing_clock = any(r.max_sm_clock_mhz is None for r in readings)
    if missing_clock or min_max_sm_clock_mhz is None or min_max_sm_clock_mhz < cfg.min_sm_clock_mhz:
        if min_max_sm_clock_mhz is not None and min_max_sm_clock_mhz < cfg.min_sm_clock_mhz:
            clock_err = (
                f"GPU max SM clock {min_max_sm_clock_mhz} MHz is below threshold "
                f"{cfg.min_sm_clock_mhz} MHz"
            )
        else:
            clock_err = (
                "one or more GPUs reported unavailable max SM clock "
                "([N/A] or [Not Supported])"
            )
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_POWER,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_POWER],
                "stage": "sm_clock",
                "min_sm_clock_mhz_threshold": cfg.min_sm_clock_mhz,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "error": clock_err,
            },
            warnings=warnings,
        )

    # 4. Local NVMe free disk space (df -BG <cache_dir>)
    df_res = exec_cmd(["df", "-BG", cfg.cache_dir], cfg.probe_timeout_s, None)
    if df_res.not_found or df_res.timed_out or df_res.returncode != 0:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_DISK,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_DISK],
                "stage": "disk",
                "cache_dir": cfg.cache_dir,
                "min_disk_gb_threshold": cfg.min_disk_gb,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "error": _summarize_error(df_res, f"df -BG {cfg.cache_dir} failed"),
            },
            warnings=warnings,
        )

    try:
        free_nvme_gb = parse_df_bg_output(df_res.stdout)
    except ValueError as exc:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_DISK,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_DISK],
                "stage": "disk_parse",
                "cache_dir": cfg.cache_dir,
                "min_disk_gb_threshold": cfg.min_disk_gb,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "error": str(exc),
            },
            warnings=warnings,
        )

    if free_nvme_gb < cfg.min_disk_gb:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_DISK,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            free_nvme_gb=free_nvme_gb,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_DISK],
                "stage": "disk",
                "cache_dir": cfg.cache_dir,
                "min_disk_gb_threshold": cfg.min_disk_gb,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "error": (
                    f"free disk on {cfg.cache_dir} ({free_nvme_gb:.1f} GB) is below "
                    f"threshold ({cfg.min_disk_gb:.1f} GB)"
                ),
            },
            warnings=warnings,
        )

    # 5. Multi-GPU NCCL AllReduce bus bandwidth (torchrun)
    if cfg.skip_nccl or gpu_count <= 1:
        skip_reason = "skip_nccl flag set" if cfg.skip_nccl else "single_gpu"
        return PreflightVerdict(
            passed=True,
            failure_code=PreflightFailureCode.PASS,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            free_nvme_gb=free_nvme_gb,
            nccl_busbw_gbps=None,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PASS],
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "nccl_skipped": True,
                "nccl_skip_reason": skip_reason,
            },
            warnings=warnings,
        )

    worker_script = cfg.worker_script or _default_worker_script()
    nccl_args = [
        "--standalone",
        f"--nproc_per_node={gpu_count}",
        worker_script,
        "--nccl-worker",
        "--nccl-size-mb",
        str(cfg.nccl_size_mb),
        "--nccl-duration-s",
        str(cfg.nccl_duration_s),
    ]
    torchrun_candidate = Path(python_exe).with_name("torchrun")
    torchrun_exe = (
        str(torchrun_candidate)
        if torchrun_candidate.is_file() and os.access(torchrun_candidate, os.X_OK)
        else "torchrun"
    )
    nccl_env = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"}
    nccl_res = exec_cmd(
        [torchrun_exe, *nccl_args],
        cfg.nccl_timeout_s,
        nccl_env,
    )
    if nccl_res.not_found:
        nccl_res = exec_cmd(
            [python_exe, "-m", "torch.distributed.run", *nccl_args],
            cfg.nccl_timeout_s,
            nccl_env,
        )
    nccl_combined = f"{nccl_res.stdout}\n{nccl_res.stderr}"

    if nccl_res.not_found or nccl_res.timed_out or nccl_res.returncode != 0:
        if is_cuda_fabricmanager_error(nccl_combined):
            return PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                min_power_limit_w=min_power_limit_w,
                free_nvme_gb=free_nvme_gb,
                nccl_busbw_gbps=None,
                cuda_version=cuda_version,
                details={
                    "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_CUDA_ERROR],
                    "stage": "nccl_cuda_error",
                    "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                    "nccl_skipped": False,
                    "error": _summarize_error(nccl_res, "NCCL worker hit CUDA/fabricmanager error"),
                },
                warnings=warnings,
            )

        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_NCCL,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            free_nvme_gb=free_nvme_gb,
            nccl_busbw_gbps=None,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_NCCL],
                "stage": "nccl",
                "min_busbw_gbps_threshold": cfg.min_busbw_gbps,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "nccl_skipped": False,
                "timed_out": nccl_res.timed_out,
                "error": _summarize_error(nccl_res, "torchrun NCCL AllReduce failed"),
            },
            warnings=warnings,
        )

    try:
        nccl_payload = parse_nccl_worker_output(nccl_res.stdout)
    except ValueError as exc:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_NCCL,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            free_nvme_gb=free_nvme_gb,
            nccl_busbw_gbps=None,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_NCCL],
                "stage": "nccl_parse",
                "min_busbw_gbps_threshold": cfg.min_busbw_gbps,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "nccl_skipped": False,
                "error": str(exc),
            },
            warnings=warnings,
        )

    nccl_busbw_gbps = float(nccl_payload["busbw_gbps"])
    if nccl_busbw_gbps < cfg.min_busbw_gbps:
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_LOW_NCCL,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            min_power_limit_w=min_power_limit_w,
            free_nvme_gb=free_nvme_gb,
            nccl_busbw_gbps=nccl_busbw_gbps,
            cuda_version=cuda_version,
            details={
                "exit_code": EXIT_CODES[PreflightFailureCode.PREFLIGHT_LOW_NCCL],
                "stage": "nccl",
                "min_busbw_gbps_threshold": cfg.min_busbw_gbps,
                "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
                "nccl_skipped": False,
                "error": (
                    f"NCCL AllReduce busbw ({nccl_busbw_gbps:.2f} GB/s) is below "
                    f"threshold ({cfg.min_busbw_gbps:.2f} GB/s)"
                ),
            },
            warnings=warnings,
        )

    return PreflightVerdict(
        passed=True,
        failure_code=PreflightFailureCode.PASS,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        min_power_limit_w=min_power_limit_w,
        free_nvme_gb=free_nvme_gb,
        nccl_busbw_gbps=nccl_busbw_gbps,
        cuda_version=cuda_version,
        details={
            "exit_code": EXIT_CODES[PreflightFailureCode.PASS],
            "min_max_sm_clock_mhz": min_max_sm_clock_mhz,
            "nccl_skipped": False,
        },
        warnings=warnings,
    )
