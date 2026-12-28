#!/usr/bin/env python3
"""15-second automated GPU host pre-flight gate (#622).

Runs fail-fast hardware and container checks on freshly provisioned cloud GPU
hosts before dependency installation or shard staging:

  0  PASS                 All applicable checks succeeded
  10 PREFLIGHT_NO_GCC     Missing/broken gcc (-runtime CUDA image)
  11 PREFLIGHT_CUDA_ERROR Driver/CUDA/fabricmanager fault (Error 802) or GPU count mismatch
  12 PREFLIGHT_LOW_POWER  GPU power.limit or max SM clock cap below threshold
  13 PREFLIGHT_LOW_DISK   Local NVMe free space on --cache-dir below threshold
  14 PREFLIGHT_LOW_NCCL   Multi-GPU 128 MB NCCL AllReduce busbw below threshold or failed

Do NOT import ``torch`` at module top level: ``--help`` and mocked unit tests
must run in portable environments without CUDA or PyTorch installed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ops.fleet.preflight import (  # noqa: E402
    CommandRunner,
    EXIT_CODES,
    NCCL_JSON_PREFIX,
    PreflightConfig,
    PreflightVerdict,
    compute_nccl_busbw_gbps,
    run_preflight,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preflight_gpu.py",
        description="Automated 15-second GPU host pre-flight gate (gcc, CUDA, power, disk, NCCL).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a single RFC 8259 JSON verdict object to stdout.",
    )
    parser.add_argument(
        "--expected-gpus",
        type=int,
        default=None,
        help="Exact expected GPU count (default: any count >= 1).",
    )
    parser.add_argument(
        "--min-power-w",
        type=float,
        default=350.0,
        help="Minimum per-GPU power.limit in watts (default: 350.0).",
    )
    parser.add_argument(
        "--min-sm-clock-mhz",
        type=int,
        default=500,
        help="Minimum per-GPU max SM clock in MHz (default: 500).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="/tmp",
        help="Local NVMe directory checked via df -BG (default: /tmp).",
    )
    parser.add_argument(
        "--min-disk-gb",
        type=float,
        default=400.0,
        help="Minimum free disk space in GB on --cache-dir (default: 400.0).",
    )
    parser.add_argument(
        "--min-busbw-gbps",
        type=float,
        default=100.0,
        help="Minimum NCCL AllReduce bus bandwidth in GB/s (default: 100.0; use 15 for PCIe).",
    )
    parser.add_argument(
        "--nccl-size-mb",
        type=int,
        default=128,
        help="Payload size in MiB for NCCL AllReduce benchmark (default: 128).",
    )
    parser.add_argument(
        "--nccl-duration-s",
        type=float,
        default=5.0,
        help="Target timed duration in seconds for NCCL AllReduce worker (default: 5.0).",
    )
    parser.add_argument(
        "--nccl-timeout-s",
        type=float,
        default=30.0,
        help="Hard wall-clock timeout in seconds for the torchrun subprocess (default: 30.0).",
    )
    parser.add_argument(
        "--skip-nccl",
        action="store_true",
        help="Skip the multi-GPU NCCL AllReduce benchmark.",
    )
    parser.add_argument(
        "--nccl-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def run_nccl_worker(*, size_mb: int, duration_s: float) -> int:
    """Isolated torchrun worker executing a bounded NCCL AllReduce busbw benchmark."""
    import torch
    import torch.distributed as dist

    if size_mb <= 0:
        raise ValueError(f"nccl_size_mb must be positive, got {size_mb}")
    if duration_s <= 0:
        raise ValueError(f"nccl_duration_s must be positive, got {duration_s}")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    try:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        size_bytes = size_mb * 1024 * 1024
        numel = size_bytes // 4  # float32 (4 bytes/elem)
        tensor = torch.zeros(numel, dtype=torch.float32, device=f"cuda:{local_rank}")

        # Warmup iterations to initialize NCCL rings/trees.
        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        dist.barrier()

        # Calibrate iteration count on rank 0 and broadcast so all ranks run
        # identical collective counts with zero clock-skew deadlock risk.
        t_cal0 = time.perf_counter()
        dist.all_reduce(tensor)
        torch.cuda.synchronize()
        cal_elapsed = max(time.perf_counter() - t_cal0, 1e-4)

        iters_tensor = torch.tensor(
            [max(1, min(2000, int(duration_s / cal_elapsed)))],
            dtype=torch.int64,
            device=f"cuda:{local_rank}",
        )
        dist.broadcast(iters_tensor, src=0)
        iters = int(iters_tensor.item())

        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)

        algbw_gbps, busbw_gbps = compute_nccl_busbw_gbps(
            size_bytes=size_bytes,
            elapsed_s=elapsed,
            iters=iters,
            world_size=world_size,
        )

        if rank == 0:
            payload = {
                "world_size": world_size,
                "size_mb": size_mb,
                "iters": iters,
                "elapsed_s": round(elapsed, 4),
                "algbw_gbps": round(algbw_gbps, 4),
                "busbw_gbps": round(busbw_gbps, 4),
            }
            print(f"{NCCL_JSON_PREFIX}{json.dumps(payload, allow_nan=False)}", flush=True)
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def format_human_summary(verdict: PreflightVerdict) -> str:
    status = "PASS" if verdict.passed else f"FAIL ({verdict.failure_code.value})"
    lines = [f"GPU Pre-Flight: {status} [exit={verdict.exit_code}]"]
    if verdict.gpu_name is not None or verdict.gpu_count is not None:
        lines.append(
            f"  GPUs: {verdict.gpu_count}x {verdict.gpu_name or 'unknown'} "
            f"(CUDA {verdict.cuda_version or 'unknown'})"
        )
    if verdict.min_power_limit_w is not None:
        lines.append(f"  Min power limit: {verdict.min_power_limit_w:.1f} W")
    if verdict.free_nvme_gb is not None:
        lines.append(f"  Free local disk: {verdict.free_nvme_gb:.1f} GB")
    if verdict.nccl_busbw_gbps is not None:
        lines.append(f"  NCCL AllReduce busbw: {verdict.nccl_busbw_gbps:.2f} GB/s")
    elif verdict.details.get("nccl_skipped"):
        reason = verdict.details.get("nccl_skip_reason", "skipped")
        lines.append(f"  NCCL AllReduce busbw: skipped ({reason})")
    if verdict.details.get("error"):
        lines.append(f"  Error: {verdict.details['error']}")
    for warning in verdict.warnings:
        lines.append(f"  Warning: {warning}")
    return "\n".join(lines)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Optional[CommandRunner] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.nccl_worker:
        try:
            return run_nccl_worker(
                size_mb=args.nccl_size_mb,
                duration_s=args.nccl_duration_s,
            )
        except ValueError as exc:
            print(f"preflight_gpu.py: error: {exc}", file=sys.stderr)
            return 2

    try:
        config = PreflightConfig(
            expected_gpus=args.expected_gpus,
            min_power_w=args.min_power_w,
            min_sm_clock_mhz=args.min_sm_clock_mhz,
            cache_dir=args.cache_dir,
            min_disk_gb=args.min_disk_gb,
            min_busbw_gbps=args.min_busbw_gbps,
            nccl_size_mb=args.nccl_size_mb,
            nccl_duration_s=args.nccl_duration_s,
            nccl_timeout_s=args.nccl_timeout_s,
            skip_nccl=args.skip_nccl,
            worker_script=str(Path(__file__).resolve()),
        )
    except ValueError as exc:
        print(f"preflight_gpu.py: error: {exc}", file=sys.stderr)
        return 2
    verdict = run_preflight(config, runner=runner)

    if args.json:
        print(verdict.to_json())
    else:
        print(format_human_summary(verdict))

    return EXIT_CODES[verdict.failure_code]


if __name__ == "__main__":
    raise SystemExit(main())
