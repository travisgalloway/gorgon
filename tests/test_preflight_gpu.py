"""Hermetic unit tests for the GPU host pre-flight gate (#622)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import types
from typing import Mapping, Optional, Sequence

import pytest

from scripts import preflight_gpu
from src.ops.fleet import (
    EXIT_CODES,
    PreflightConfig,
    PreflightFailureCode,
    PreflightVerdict,
    run_preflight,
)
from src.ops.fleet.preflight import (
    CommandResult,
    NCCL_JSON_PREFIX,
    compute_nccl_busbw_gbps,
    default_command_runner,
    is_cuda_fabricmanager_error,
    parse_cuda_version,
    parse_df_bg_output,
    parse_nccl_worker_output,
    parse_nvidia_smi_output,
)

REQUIRED_VERDICT_KEYS = {
    "passed",
    "failure_code",
    "gpu_name",
    "gpu_count",
    "min_power_limit_w",
    "free_nvme_gb",
    "nccl_busbw_gbps",
    "cuda_version",
    "details",
    "warnings",
}

HEALTHY_SMI_BANNER = """\
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.90.07              Driver Version: 550.90.07      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
"""


def _smi_rows(
    count: int = 8,
    *,
    name: str = "NVIDIA A100-SXM4-80GB",
    power_w: float = 400.0,
    sm_clock_mhz: int = 1410,
) -> str:
    return "\n".join(f"{name}, {power_w:.2f}, {sm_clock_mhz}" for _ in range(count)) + "\n"


def _df_output(avail_gb: int = 720, *, wrapped: bool = False) -> str:
    header = "Filesystem     1G-blocks  Used Available Use% Mounted on"
    if wrapped:
        return f"{header}\n/dev/mapper/nvme0n1p1-very-long-volume\n               1000G  280G      {avail_gb}G  28% /tmp\n"
    return f"{header}\n/dev/nvme0n1   1000G  280G      {avail_gb}G  28% /tmp\n"


def _make_runner(
    *,
    gcc: Optional[CommandResult] = None,
    smi_query: Optional[CommandResult] = None,
    smi_banner: Optional[CommandResult] = None,
    cuda_probe: Optional[CommandResult] = None,
    df_res: Optional[CommandResult] = None,
    nccl: Optional[CommandResult] = None,
    gpu_count: int = 8,
    busbw_gbps: float = 198.03,
    recorded_cmds: Optional[list[list[str]]] = None,
):
    default_gcc = CommandResult(returncode=0, stdout="gcc (Ubuntu 11.4.0) 11.4.0\n")
    default_smi_query = CommandResult(returncode=0, stdout=_smi_rows(gpu_count))
    default_smi_banner = CommandResult(returncode=0, stdout=HEALTHY_SMI_BANNER)
    default_cuda_probe = CommandResult(
        returncode=0,
        stdout=json.dumps(
            {
                "cuda_available": True,
                "device_count": gpu_count,
                "cuda_version": "12.4",
            }
        )
        + "\n",
    )
    default_df = CommandResult(returncode=0, stdout=_df_output(720))
    default_nccl = CommandResult(
        returncode=0,
        stdout=(
            "INFO: launching nccl worker\n"
            f"{NCCL_JSON_PREFIX}"
            + json.dumps({"world_size": gpu_count, "size_mb": 128, "busbw_gbps": busbw_gbps})
            + "\n"
        ),
    )

    def _runner(
        cmd: Sequence[str],
        timeout_s: float,
        env: Optional[Mapping[str, str]] = None,
    ) -> CommandResult:
        cmd_list = list(cmd)
        if recorded_cmds is not None:
            recorded_cmds.append(cmd_list)
        exe = Path(cmd_list[0]).name
        if exe == "gcc":
            return gcc if gcc is not None else default_gcc
        if exe == "nvidia-smi":
            if any(arg.startswith("--query-gpu=") for arg in cmd_list):
                return smi_query if smi_query is not None else default_smi_query
            return smi_banner if smi_banner is not None else default_smi_banner
        if len(cmd_list) >= 2 and cmd_list[1] == "-c":
            return cuda_probe if cuda_probe is not None else default_cuda_probe
        if exe == "df":
            return df_res if df_res is not None else default_df
        if exe == "torchrun":
            return nccl if nccl is not None else default_nccl
        raise AssertionError(f"unexpected command invoked in test: {cmd_list}")

    return _runner


# ---------------------------------------------------------------------------
# Pure parser & helper tests
# ---------------------------------------------------------------------------


def test_parsers_handle_valid_and_edge_inputs():
    readings = parse_nvidia_smi_output(
        "NVIDIA H200, 700.00 W, 1980 MHz\nNVIDIA H200, [N/A], 1980\n"
    )
    assert len(readings) == 2
    assert readings[0].name == "NVIDIA H200"
    assert readings[0].power_limit_w == 700.0
    assert readings[0].max_sm_clock_mhz == 1980
    assert readings[1].power_limit_w is None

    assert parse_cuda_version(HEALTHY_SMI_BANNER) == "12.4"
    assert parse_cuda_version("no version here") is None

    assert parse_df_bg_output(_df_output(650)) == 650.0
    assert parse_df_bg_output(_df_output(512, wrapped=True)) == 512.0

    parsed_prefixed = parse_nccl_worker_output(
        f"noise\n{NCCL_JSON_PREFIX}{{\"busbw_gbps\": 331.4}}\n"
    )
    assert parsed_prefixed["busbw_gbps"] == pytest.approx(331.4)

    parsed_bare = parse_nccl_worker_output('{"busbw_gbps": 42.5}\n')
    assert parsed_bare["busbw_gbps"] == pytest.approx(42.5)

    assert is_cuda_fabricmanager_error("CUDA Error 802: system not yet initialized")
    assert not is_cuda_fabricmanager_error("all checks green")


def test_parsers_reject_malformed_inputs():
    with pytest.raises(ValueError):
        parse_nvidia_smi_output("")
    with pytest.raises(ValueError):
        parse_df_bg_output("Filesystem\n")
    with pytest.raises(ValueError):
        parse_nccl_worker_output("no json here\n")


# ---------------------------------------------------------------------------
# Stage 1–4 failure classifications: gcc, cuda, power, disk
# ---------------------------------------------------------------------------


def test_gcc_missing_fails_fast_with_exit_10():
    cmds: list[list[str]] = []
    runner = _make_runner(
        gcc=CommandResult(returncode=127, stderr="No such file or directory: 'gcc'", not_found=True),
        recorded_cmds=cmds,
    )
    verdict = run_preflight(PreflightConfig(), runner=runner)
    assert verdict.passed is False
    assert verdict.failure_code is PreflightFailureCode.PREFLIGHT_NO_GCC
    assert verdict.exit_code == 10
    assert EXIT_CODES[verdict.failure_code] == 10
    # Fail-fast: must not probe nvidia-smi or df after gcc fails.
    assert len(cmds) == 1
    assert cmds[0][0] == "gcc"


def test_cuda_fabricmanager_error_802_fails_with_exit_11():
    runner = _make_runner(
        cuda_probe=CommandResult(
            returncode=3,
            stderr="cuda init failed: CUDA error: system not yet initialized (Error 802)\n",
        ),
    )
    verdict = run_preflight(PreflightConfig(expected_gpus=8), runner=runner)
    assert verdict.passed is False
    assert verdict.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert verdict.exit_code == 11
    assert verdict.gpu_count == 8
    assert verdict.cuda_version == "12.4"


def test_cuda_nvidia_smi_failure_and_gpu_count_mismatch_fail_with_exit_11():
    smi_fail_runner = _make_runner(
        smi_query=CommandResult(
            returncode=9,
            stderr="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
        ),
    )
    v1 = run_preflight(PreflightConfig(), runner=smi_fail_runner)
    assert v1.passed is False
    assert v1.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert v1.exit_code == 11

    mismatch_runner = _make_runner(gpu_count=4)
    v2 = run_preflight(PreflightConfig(expected_gpus=8), runner=mismatch_runner)
    assert v2.passed is False
    assert v2.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert v2.exit_code == 11
    assert v2.gpu_count == 4


def test_power_cap_and_sm_clock_cap_fail_with_exit_12():
    # One GPU hard-capped at 100 W (Vast.ai mach=161177 incident)
    mixed_power = (
        "NVIDIA A100-SXM4-80GB, 400.00, 1410\n"
        "NVIDIA A100-SXM4-80GB, 100.00, 1410\n"
    )
    v_power = run_preflight(
        PreflightConfig(min_power_w=350.0),
        runner=_make_runner(
            gpu_count=2,
            smi_query=CommandResult(returncode=0, stdout=mixed_power),
        ),
    )
    assert v_power.passed is False
    assert v_power.failure_code is PreflightFailureCode.PREFLIGHT_LOW_POWER
    assert v_power.exit_code == 12
    assert v_power.min_power_limit_w == 100.0

    # Stuck 210 MHz max SM clock cap
    low_clock = _smi_rows(count=2, power_w=400.0, sm_clock_mhz=210)
    v_clock = run_preflight(
        PreflightConfig(min_power_w=350.0, min_sm_clock_mhz=500),
        runner=_make_runner(
            gpu_count=2,
            smi_query=CommandResult(returncode=0, stdout=low_clock),
        ),
    )
    assert v_clock.passed is False
    assert v_clock.failure_code is PreflightFailureCode.PREFLIGHT_LOW_POWER
    assert v_clock.exit_code == 12
    assert v_clock.details["min_max_sm_clock_mhz"] == 210


def test_disk_below_threshold_and_df_error_fail_with_exit_13():
    v_low = run_preflight(
        PreflightConfig(min_disk_gb=400.0),
        runner=_make_runner(df_res=CommandResult(returncode=0, stdout=_df_output(120))),
    )
    assert v_low.passed is False
    assert v_low.failure_code is PreflightFailureCode.PREFLIGHT_LOW_DISK
    assert v_low.exit_code == 13
    assert v_low.free_nvme_gb == 120.0

    v_err = run_preflight(
        PreflightConfig(cache_dir="/nonexistent"),
        runner=_make_runner(df_res=CommandResult(returncode=1, stderr="df: /nonexistent: No such file")),
    )
    assert v_err.passed is False
    assert v_err.failure_code is PreflightFailureCode.PREFLIGHT_LOW_DISK
    assert v_err.exit_code == 13
    assert v_err.free_nvme_gb is None


# ---------------------------------------------------------------------------
# Stage 5: NCCL AllReduce, PASS, single-GPU / --skip-nccl, timeouts, Error 802
# ---------------------------------------------------------------------------


def test_nccl_low_busbw_fails_with_exit_14():
    # Dual-NUMA PCIe SYS interconnect (0.68 GB/s on Vast.ai mach=140139)
    verdict = run_preflight(
        PreflightConfig(expected_gpus=8, min_busbw_gbps=100.0),
        runner=_make_runner(gpu_count=8, busbw_gbps=0.68),
    )
    assert verdict.passed is False
    assert verdict.failure_code is PreflightFailureCode.PREFLIGHT_LOW_NCCL
    assert verdict.exit_code == 14
    assert verdict.nccl_busbw_gbps == pytest.approx(0.68)


def test_nccl_timeout_and_error_802_reclassification():
    v_timeout = run_preflight(
        PreflightConfig(expected_gpus=8),
        runner=_make_runner(
            gpu_count=8,
            nccl=CommandResult(returncode=124, stderr="timed out", timed_out=True),
        ),
    )
    assert v_timeout.passed is False
    assert v_timeout.failure_code is PreflightFailureCode.PREFLIGHT_LOW_NCCL
    assert v_timeout.exit_code == 14
    assert v_timeout.details["timed_out"] is True

    # Error 802 during torchrun NCCL init must reclassify as PREFLIGHT_CUDA_ERROR (11)
    v_802 = run_preflight(
        PreflightConfig(expected_gpus=8),
        runner=_make_runner(
            gpu_count=8,
            nccl=CommandResult(
                returncode=1,
                stderr="NCCL error: unhandled cuda error (CUDA Error 802: system not yet initialized)",
            ),
        ),
    )
    assert v_802.passed is False
    assert v_802.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert v_802.exit_code == 11


def test_pass_healthy_nvswitch_and_pcie_thresholds():
    verdict = run_preflight(
        PreflightConfig(expected_gpus=8, min_busbw_gbps=100.0),
        runner=_make_runner(gpu_count=8, busbw_gbps=198.03),
    )
    assert verdict.passed is True
    assert verdict.failure_code is PreflightFailureCode.PASS
    assert verdict.exit_code == 0
    assert verdict.gpu_name == "NVIDIA A100-SXM4-80GB"
    assert verdict.gpu_count == 8
    assert verdict.min_power_limit_w == 400.0
    assert verdict.free_nvme_gb == 720.0
    assert verdict.nccl_busbw_gbps == pytest.approx(198.03)
    assert verdict.cuda_version == "12.4"

    pcie_verdict = run_preflight(
        PreflightConfig(expected_gpus=4, min_busbw_gbps=15.0),
        runner=_make_runner(gpu_count=4, busbw_gbps=18.5),
    )
    assert pcie_verdict.passed is True
    assert pcie_verdict.failure_code is PreflightFailureCode.PASS


def test_single_gpu_and_skip_nccl_bypass_torchrun_cleanly():
    cmds_single: list[list[str]] = []
    v_single = run_preflight(
        PreflightConfig(expected_gpus=1),
        runner=_make_runner(gpu_count=1, recorded_cmds=cmds_single),
    )
    assert v_single.passed is True
    assert v_single.failure_code is PreflightFailureCode.PASS
    assert v_single.exit_code == 0
    assert v_single.nccl_busbw_gbps is None
    assert v_single.details["nccl_skipped"] is True
    assert not any(Path(c[0]).name == "torchrun" for c in cmds_single)

    cmds_skip: list[list[str]] = []
    v_skip = run_preflight(
        PreflightConfig(expected_gpus=8, skip_nccl=True),
        runner=_make_runner(gpu_count=8, recorded_cmds=cmds_skip),
    )
    assert v_skip.passed is True
    assert v_skip.failure_code is PreflightFailureCode.PASS
    assert v_skip.exit_code == 0
    assert v_skip.nccl_busbw_gbps is None
    assert v_skip.details["nccl_skipped"] is True
    assert not any(Path(c[0]).name == "torchrun" for c in cmds_skip)


# ---------------------------------------------------------------------------
# CLI invocation & JSON schema stability
# ---------------------------------------------------------------------------


def test_cli_json_schema_stability_for_pass_and_fail(capsys):
    rc_pass = preflight_gpu.main(
        ["--json", "--expected-gpus", "8"],
        runner=_make_runner(gpu_count=8, busbw_gbps=198.03),
    )
    assert rc_pass == 0
    out_pass = capsys.readouterr().out.strip()
    data_pass = json.loads(out_pass)
    assert set(data_pass.keys()) == REQUIRED_VERDICT_KEYS
    assert data_pass["passed"] is True
    assert data_pass["failure_code"] == "PASS"
    assert data_pass["nccl_busbw_gbps"] == pytest.approx(198.03)
    assert PreflightVerdict.from_dict(data_pass).failure_code is PreflightFailureCode.PASS

    # Failing run preserves all required keys with unmeasured metrics set to null
    rc_fail = preflight_gpu.main(
        ["--json", "--min-power-w", "350"],
        runner=_make_runner(
            gpu_count=4,
            smi_query=CommandResult(returncode=0, stdout=_smi_rows(4, power_w=100.0)),
        ),
    )
    assert rc_fail == 12
    out_fail = capsys.readouterr().out.strip()
    data_fail = json.loads(out_fail)
    assert set(data_fail.keys()) == REQUIRED_VERDICT_KEYS
    assert data_fail["passed"] is False
    assert data_fail["failure_code"] == "PREFLIGHT_LOW_POWER"
    assert data_fail["min_power_limit_w"] == 100.0
    assert data_fail["free_nvme_gb"] is None
    assert data_fail["nccl_busbw_gbps"] is None


def test_cli_help_runs_without_torch_or_cuda():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "preflight_gpu.py"
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--min-busbw-gbps" in res.stdout
    assert "--skip-nccl" in res.stdout


# ---------------------------------------------------------------------------
# Adversarial regression tests (subprocess errors, parsers, busbw math, JSON)
# ---------------------------------------------------------------------------


def test_default_command_runner_handles_not_found_timeout_nonzero_and_oserror(monkeypatch):
    # FileNotFoundError -> not_found=True, rc=127
    r_missing = default_command_runner(["__gorgon_nonexistent_binary_xyz__"], timeout_s=2.0)
    assert r_missing.not_found is True
    assert r_missing.returncode == 127

    # Non-zero exit -> captured cleanly
    r_nonzero = default_command_runner([sys.executable, "-c", "import sys; sys.exit(7)"], timeout_s=5.0)
    assert r_nonzero.returncode == 7
    assert r_nonzero.not_found is False
    assert r_nonzero.timed_out is False

    # TimeoutExpired -> timed_out=True, rc=124
    r_timeout = default_command_runner(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_s=0.1,
    )
    assert r_timeout.timed_out is True
    assert r_timeout.returncode == 124

    # PermissionError (OSError) -> captured cleanly instead of raising
    def _raise_perm(*args, **kwargs):
        raise PermissionError("Permission denied: 'gcc'")

    monkeypatch.setattr(subprocess, "Popen", _raise_perm)
    r_perm = default_command_runner(["gcc", "--version"], timeout_s=2.0)
    assert r_perm.returncode == 126
    assert "Permission denied" in r_perm.stderr


@pytest.mark.parametrize(
    "gcc_result",
    [
        CommandResult(returncode=127, stderr="No such file or directory", not_found=True),
        CommandResult(returncode=1, stderr="gcc: internal error"),
        CommandResult(returncode=124, stderr="timed out", timed_out=True),
        CommandResult(returncode=126, stderr="Permission denied"),
    ],
)
def test_gcc_failure_modes_emit_valid_json_exit_10(gcc_result, capsys):
    rc = preflight_gpu.main(["--json"], runner=_make_runner(gcc=gcc_result))
    assert rc == 10
    data = json.loads(capsys.readouterr().out.strip())
    assert set(data.keys()) == REQUIRED_VERDICT_KEYS
    assert data["passed"] is False
    assert data["failure_code"] == "PREFLIGHT_NO_GCC"


def test_nvidia_smi_not_supported_units_heterogeneous_and_malformed_cuda_probe():
    # Whitespace + units + [Not Supported]
    readings = parse_nvidia_smi_output(
        "NVIDIA A100-SXM4-80GB ,   350.00 W  ,  1410 MHz \n"
        "NVIDIA H100 80GB HBM3, [Not Supported], 1980\n"
    )
    assert readings[0].power_limit_w == 350.0
    assert readings[0].max_sm_clock_mhz == 1410
    assert readings[1].power_limit_w is None

    # Mixed [Not Supported] power must report unavailable power (not "350.0 W < 350.0 W")
    v_na = run_preflight(
        PreflightConfig(min_power_w=350.0),
        runner=_make_runner(
            gpu_count=2,
            smi_query=CommandResult(
                returncode=0,
                stdout=(
                    "NVIDIA A100-SXM4-80GB, 400.00 W, 1410 MHz\n"
                    "NVIDIA H100 80GB HBM3, [Not Supported], 1980 MHz\n"
                ),
            ),
        ),
    )
    assert v_na.failure_code is PreflightFailureCode.PREFLIGHT_LOW_POWER
    assert v_na.exit_code == 12
    assert "unavailable power.limit" in v_na.details["error"]
    assert any("heterogeneous GPUs" in w for w in v_na.warnings)

    # Malformed non-dict CUDA probe JSON must classify as PREFLIGHT_CUDA_ERROR (not crash)
    v_bad_probe = run_preflight(
        PreflightConfig(),
        runner=_make_runner(
            gpu_count=2,
            cuda_probe=CommandResult(returncode=0, stdout="null\n"),
        ),
    )
    assert v_bad_probe.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert v_bad_probe.exit_code == 11


def test_df_non_numeric_values_fail_cleanly_with_exit_13():
    bad_df = "Filesystem 1G-blocks Used Available Use% Mounted on\n/dev/nvme0n1 1000G 280G - 28% /tmp\n"
    with pytest.raises(ValueError):
        parse_df_bg_output(bad_df)

    verdict = run_preflight(
        PreflightConfig(),
        runner=_make_runner(df_res=CommandResult(returncode=0, stdout=bad_df)),
    )
    assert verdict.passed is False
    assert verdict.failure_code is PreflightFailureCode.PREFLIGHT_LOW_DISK
    assert verdict.exit_code == 13
    assert verdict.free_nvme_gb is None


def test_compute_nccl_busbw_formula_and_worker_edge_cases():
    size_bytes = 128 * 1024 * 1024  # 134,217,728 bytes
    algbw, busbw_8 = compute_nccl_busbw_gbps(
        size_bytes=size_bytes,
        elapsed_s=1.0,
        iters=1000,
        world_size=8,
    )
    expected_algbw = (size_bytes / 0.001) / 1e9
    assert algbw == pytest.approx(expected_algbw)
    assert busbw_8 == pytest.approx(expected_algbw * 2.0 * 7 / 8)

    _, busbw_2 = compute_nccl_busbw_gbps(
        size_bytes=size_bytes,
        elapsed_s=1.0,
        iters=1000,
        world_size=2,
    )
    assert busbw_2 == pytest.approx(expected_algbw * 1.0)

    _, busbw_4 = compute_nccl_busbw_gbps(
        size_bytes=size_bytes,
        elapsed_s=1.0,
        iters=1000,
        world_size=4,
    )
    assert busbw_4 == pytest.approx(expected_algbw * 1.5)

    with pytest.raises(ValueError):
        compute_nccl_busbw_gbps(size_bytes=0, elapsed_s=1.0, iters=1, world_size=8)
    with pytest.raises(ValueError):
        compute_nccl_busbw_gbps(size_bytes=1024, elapsed_s=0.0, iters=1, world_size=8)

    # cudaErrorSystemNotReady in NCCL worker must reclassify to PREFLIGHT_CUDA_ERROR (11)
    assert is_cuda_fabricmanager_error("ncclUnhandledCudaError: cudaErrorSystemNotReady")
    v_sys_not_ready = run_preflight(
        PreflightConfig(expected_gpus=8),
        runner=_make_runner(
            gpu_count=8,
            nccl=CommandResult(
                returncode=1,
                stderr="RuntimeError: NCCL error: cudaErrorSystemNotReady",
            ),
        ),
    )
    assert v_sys_not_ready.failure_code is PreflightFailureCode.PREFLIGHT_CUDA_ERROR
    assert v_sys_not_ready.exit_code == 11

    # Non-numeric / null / bool busbw_gbps in worker JSON must raise ValueError -> PREFLIGHT_LOW_NCCL
    for bad_line in (
        f'{NCCL_JSON_PREFIX}{{"busbw_gbps": null}}\n',
        f'{NCCL_JSON_PREFIX}{{"busbw_gbps": true}}\n',
        f'{NCCL_JSON_PREFIX}{{"busbw_gbps": "fast"}}\n',
    ):
        with pytest.raises(ValueError):
            parse_nccl_worker_output(bad_line)

    v_null_busbw = run_preflight(
        PreflightConfig(expected_gpus=8),
        runner=_make_runner(
            gpu_count=8,
            nccl=CommandResult(returncode=0, stdout=f'{NCCL_JSON_PREFIX}{{"busbw_gbps": null}}\n'),
        ),
    )
    assert v_null_busbw.failure_code is PreflightFailureCode.PREFLIGHT_LOW_NCCL
    assert v_null_busbw.exit_code == 14


@pytest.mark.parametrize(
    ("expected_code", "expected_rc", "runner_kwargs"),
    [
        (PreflightFailureCode.PASS, 0, {"gpu_count": 8, "busbw_gbps": 198.03}),
        (
            PreflightFailureCode.PREFLIGHT_NO_GCC,
            10,
            {"gcc": CommandResult(returncode=127, stderr="not found", not_found=True)},
        ),
        (
            PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            11,
            {"cuda_probe": CommandResult(returncode=3, stderr="cudaErrorSystemNotReady")},
        ),
        (
            PreflightFailureCode.PREFLIGHT_LOW_POWER,
            12,
            {"gpu_count": 2, "smi_query": CommandResult(returncode=0, stdout=_smi_rows(2, power_w=100.0))},
        ),
        (
            PreflightFailureCode.PREFLIGHT_LOW_DISK,
            13,
            {"df_res": CommandResult(returncode=0, stdout=_df_output(120))},
        ),
        (
            PreflightFailureCode.PREFLIGHT_LOW_NCCL,
            14,
            {"gpu_count": 8, "busbw_gbps": 0.68},
        ),
    ],
)
def test_cli_json_schema_all_six_verdict_classes(expected_code, expected_rc, runner_kwargs, capsys):
    rc = preflight_gpu.main(["--json"], runner=_make_runner(**runner_kwargs))
    assert rc == expected_rc
    data = json.loads(capsys.readouterr().out.strip())
    assert set(data.keys()) == REQUIRED_VERDICT_KEYS
    assert data["failure_code"] == expected_code.value
    assert data["passed"] is (expected_code is PreflightFailureCode.PASS)
    round_tripped = PreflightVerdict.from_dict(data)
    assert round_tripped.failure_code is expected_code
    assert round_tripped.exit_code == expected_rc


# ---------------------------------------------------------------------------
# Code review regression tests (process-group kill, NCCL worker, config, torchrun)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group killpg test")
def test_default_command_runner_kills_process_group_on_timeout(tmp_path):
    pid_file = tmp_path / "child.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    res = default_command_runner([sys.executable, "-c", parent_script], timeout_s=0.4)
    assert res.timed_out is True
    assert res.returncode == 124
    assert pid_file.exists(), "child process did not start before timeout"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())

    # Poll briefly for kernel to reap SIGKILLed process group member.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"child process {child_pid} was orphaned after timeout"


def test_nccl_worker_stays_finite_and_clamps_slow_interconnect_to_one_iter(monkeypatch, capsys):
    class _FakeTensor:
        def __init__(self, value: float, *, count: int = 1):
            self.value = value
            self.count = count

        def item(self) -> int:
            return int(self.value)

    all_reduce_calls = 0
    seen_values: list[float] = []
    initialized = False

    fake_cuda = types.SimpleNamespace(
        set_device=lambda rank: None,
        synchronize=lambda: None,
    )

    def _fake_zeros(numel: int, *, dtype=None, device=None):
        return _FakeTensor(0.0, count=numel)

    def _fake_ones(*args, **kwargs):
        raise AssertionError("run_nccl_worker must not allocate ones (overflows float32 under sum all_reduce)")

    def _fake_tensor(values, *, dtype=None, device=None):
        return _FakeTensor(float(values[0]), count=len(values))

    def _init_pg(backend: str):
        nonlocal initialized
        initialized = True

    def _destroy_pg():
        nonlocal initialized
        initialized = False

    def _all_reduce(t: _FakeTensor):
        nonlocal all_reduce_calls
        all_reduce_calls += 1
        # Simulate in-place SUM across 8 ranks; zeros remain 0.0 (finite), ones would explode to inf.
        t.value *= 8.0
        seen_values.append(t.value)

    fake_dist = types.SimpleNamespace(
        init_process_group=_init_pg,
        destroy_process_group=_destroy_pg,
        is_initialized=lambda: initialized,
        get_world_size=lambda: 8,
        get_rank=lambda: 0,
        all_reduce=_all_reduce,
        barrier=lambda: None,
        broadcast=lambda t, src=0: None,
    )
    fake_torch = types.SimpleNamespace(
        float32="float32",
        int64="int64",
        cuda=fake_cuda,
        distributed=fake_dist,
        zeros=_fake_zeros,
        ones=_fake_ones,
        tensor=_fake_tensor,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)

    # Simulate severely degraded interconnect: calibration takes 10s > duration_s=5s.
    perf_ticks = iter([0.0, 10.0, 10.0, 20.0])
    monkeypatch.setattr(preflight_gpu.time, "perf_counter", lambda: next(perf_ticks))

    rc = preflight_gpu.run_nccl_worker(size_mb=1, duration_s=5.0)
    assert rc == 0
    assert all(math.isfinite(v) for v in seen_values)
    # 3 warmup + 1 calibration + 1 timed iteration (clamped to min=1, not 5)
    assert all_reduce_calls == 5

    out = capsys.readouterr().out
    payload = parse_nccl_worker_output(out)
    assert payload["iters"] == 1
    assert payload["world_size"] == 8
    assert initialized is False


def test_nccl_passing_run_with_fabricmanager_debug_info_does_not_misclassify():
    passing_with_debug = CommandResult(
        returncode=0,
        stdout=(
            "INFO: nvidia-fabricmanager check ok\n"
            f"{NCCL_JSON_PREFIX}"
            + json.dumps({"world_size": 8, "size_mb": 128, "busbw_gbps": 210.5})
            + "\n"
        ),
        stderr="NCCL INFO NCCL_DEBUG=INFO probing fabricmanager error 802 handler\n",
    )
    verdict = run_preflight(
        PreflightConfig(expected_gpus=8, min_busbw_gbps=100.0),
        runner=_make_runner(gpu_count=8, nccl=passing_with_debug),
    )
    assert verdict.passed is True
    assert verdict.failure_code is PreflightFailureCode.PASS
    assert verdict.exit_code == 0
    assert verdict.nccl_busbw_gbps == pytest.approx(210.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expected_gpus": 0},
        {"expected_gpus": -2},
        {"min_power_w": -1.0},
        {"min_power_w": float("nan")},
        {"min_power_w": float("inf")},
        {"min_disk_gb": -0.1},
        {"min_disk_gb": float("inf")},
        {"min_busbw_gbps": -5.0},
        {"min_busbw_gbps": float("nan")},
        {"min_sm_clock_mhz": -1},
        {"nccl_size_mb": 0},
        {"nccl_size_mb": -16},
        {"nccl_duration_s": 0.0},
        {"nccl_duration_s": float("nan")},
        {"nccl_timeout_s": 0.0},
        {"nccl_timeout_s": float("inf")},
        {"probe_timeout_s": -1.0},
    ],
)
def test_preflight_config_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        PreflightConfig(**kwargs)


def test_preflight_config_allows_zero_floor_thresholds_and_cli_exits_2_on_invalid(capsys):
    cfg = PreflightConfig(
        min_power_w=0.0,
        min_sm_clock_mhz=0,
        min_disk_gb=0.0,
        min_busbw_gbps=0.0,
    )
    assert cfg.min_power_w == 0.0

    rc_cli = preflight_gpu.main(["--expected-gpus", "0"])
    assert rc_cli == 2
    assert "expected_gpus" in capsys.readouterr().err

    rc_neg = preflight_gpu.main(["--min-power-w", "-10"])
    assert rc_neg == 2
    assert "min_power_w" in capsys.readouterr().err


def test_torchrun_resolution_prefers_sibling_executable_and_falls_back_to_module(tmp_path):
    # Case 1: sibling torchrun next to python_executable is preferred.
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    fake_torchrun = venv_bin / "torchrun"
    fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_torchrun.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)
    fake_torchrun.chmod(fake_torchrun.stat().st_mode | stat.S_IXUSR)

    cmds_sibling: list[list[str]] = []
    v_sibling = run_preflight(
        PreflightConfig(expected_gpus=4, python_executable=str(fake_python)),
        runner=_make_runner(gpu_count=4, busbw_gbps=180.0, recorded_cmds=cmds_sibling),
    )
    assert v_sibling.passed is True
    nccl_cmds = [c for c in cmds_sibling if Path(c[0]).name == "torchrun"]
    assert len(nccl_cmds) == 1
    assert nccl_cmds[0][0] == str(fake_torchrun)

    # Case 2: no sibling torchrun and bare "torchrun" returns not_found -> fall back to python -m torch.distributed.run.
    bare_bin = tmp_path / "bare" / "bin"
    bare_bin.mkdir(parents=True)
    bare_python = bare_bin / "python"
    bare_python.write_text("#!/bin/sh\n", encoding="utf-8")
    bare_python.chmod(bare_python.stat().st_mode | stat.S_IXUSR)

    cmds_fallback: list[list[str]] = []
    base_runner = _make_runner(gpu_count=4, busbw_gbps=175.0)

    def _fallback_runner(
        cmd: Sequence[str],
        timeout_s: float,
        env: Optional[Mapping[str, str]] = None,
    ) -> CommandResult:
        cmd_list = list(cmd)
        cmds_fallback.append(cmd_list)
        if cmd_list[0] == "torchrun":
            return CommandResult(returncode=127, stderr="No such file or directory: 'torchrun'", not_found=True)
        if len(cmd_list) >= 3 and cmd_list[1:3] == ["-m", "torch.distributed.run"]:
            return CommandResult(
                returncode=0,
                stdout=(
                    f"{NCCL_JSON_PREFIX}"
                    + json.dumps({"world_size": 4, "size_mb": 128, "busbw_gbps": 175.0})
                    + "\n"
                ),
            )
        return base_runner(cmd_list, timeout_s, env)

    v_fallback = run_preflight(
        PreflightConfig(expected_gpus=4, python_executable=str(bare_python)),
        runner=_fallback_runner,
    )
    assert v_fallback.passed is True
    assert v_fallback.nccl_busbw_gbps == pytest.approx(175.0)
    assert any(c[0] == "torchrun" for c in cmds_fallback)
    assert any(c[:3] == [str(bare_python), "-m", "torch.distributed.run"] for c in cmds_fallback)
