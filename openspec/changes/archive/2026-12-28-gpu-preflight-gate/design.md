# Design

## Context

See `proposal.md` for motivation and Stage 1 (`#573`) failure incidents, and `specs/cloud-ops/gpu-preflight-gate/spec.md` for normative behavior contracts.

Gorgon enforces a hard architectural boundary (`tests/test_import_guard.py::PORTABLE_MODULES`): portable modules under `src/ops/` must never import `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton`. At the same time, the Phase 2 pre-flight gate (`#622`) must run on freshly provisioned Linux GPU containers (RunPod, Vast.ai, Shadeform, SkyPilot) before `pip install` or shard staging, and feed structured telemetry into `#614` (`ComputeProvider`) and Phase 3 (`#623`, `scripts/fleet_runner.py`).

## Goals / Non-Goals

**Goals:**
- Provide a portable, stdlib-only pre-flight evaluation engine and schema in `src/ops/fleet/preflight.py` (exported by `src/ops/fleet/__init__.py`) that stays strictly above the hardware seam.
- Provide an executable CLI `scripts/preflight_gpu.py` with `--json` output, distinct deterministic exit codes per failure class, and an isolated `--nccl-worker` mode launched via `torchrun` for the 5-second 128 MB NCCL AllReduce benchmark.
- Make every external probe (`gcc`, `nvidia-smi`, CUDA init check, `df -BG`, `torchrun` NCCL benchmark) injectable via a `CommandRunner` callable so unit tests in `tests/test_preflight_gpu.py` are 100% hermetic and require no GPU hardware.

**Non-Goals:**
- Implementing fleet provisioning, machine quarantine persistence, or budget enforcement (`#623`).
- Modifying existing `src/ops/cloud/` provider adapters (`#614`).
- Requiring `nvidia-smi` or `torch` in CI — all CI verification runs against mocked subprocess outputs.

## Architecture & Control Flow

```mermaid
flowchart TD
    CLI["scripts/preflight_gpu.py (CLI)"] -->|"parses flags -> PreflightConfig"| Engine["src/ops/fleet/preflight.py::run_preflight()"]
    Engine -->|"1. gcc --version"| GCC{"gcc OK?"}
    GCC -->|"No"| F10["PREFLIGHT_NO_GCC (exit 10)"]
    GCC -->|"Yes"| SMI["2. nvidia-smi + CUDA init subprocess probe"]
    SMI -->|"Error 802 / driver / count mismatch"| F11["PREFLIGHT_CUDA_ERROR (exit 11)"]
    SMI -->|"OK (gpu_name, gpu_count, cuda_version, power, clocks)"| PWR{"power >= min_power_w & sm_clock >= min_sm_clock_mhz?"}
    PWR -->|"No"| F12["PREFLIGHT_LOW_POWER (exit 12)"]
    PWR -->|"Yes"| DISK["3. df -BG <cache_dir>"]
    DISK -->|"free_gb < min_disk_gb or error"| F13["PREFLIGHT_LOW_DISK (exit 13)"]
    DISK -->|"Yes"| SKIP{"gpu_count <= 1 or --skip-nccl?"}
    SKIP -->|"Yes"| PASS["PASS (exit 0, nccl_busbw_gbps=null)"]
    SKIP -->|"No"| NCCL["4. torchrun --nproc_per_node=N scripts/preflight_gpu.py --nccl-worker"]
    NCCL -->|"CUDA Error 802 / fabricmanager"| F11
    NCCL -->|"timeout / error / busbw < min_busbw_gbps"| F14["PREFLIGHT_LOW_NCCL (exit 14)"]
    NCCL -->|"busbw >= min_busbw_gbps"| PASS
    F10 --> JSON["Emit PreflightVerdict (--json or summary) + sys.exit(code)"]
    F11 --> JSON
    F12 --> JSON
    F13 --> JSON
    F14 --> JSON
    PASS --> JSON
```

## Exact File Paths

- **Create:** `src/ops/fleet/preflight.py` — Portable dataclasses (`PreflightFailureCode`, `EXIT_CODES`, `PreflightConfig`, `PreflightVerdict`, `CommandResult`), pure parsers (`parse_nvidia_smi_output`, `parse_cuda_version`, `parse_df_bg_output`, `parse_nccl_worker_output`), and `run_preflight(config, runner=...)`.
- **Modify:** `src/ops/fleet/__init__.py` — Re-export `EXIT_CODES`, `PreflightConfig`, `PreflightFailureCode`, `PreflightVerdict`, and `run_preflight`.
- **Create:** `scripts/preflight_gpu.py` — Executable CLI entrypoint (`--json`, threshold flags, `--skip-nccl`) plus isolated `--nccl-worker` branch that imports `torch` / `torch.distributed` only when launched under `torchrun`.
- **Modify:** `tests/test_import_guard.py` — Register `"src.ops.fleet.preflight"` in `PORTABLE_MODULES`.
- **Create:** `tests/test_preflight_gpu.py` — Hermetic unit tests covering all 6 classifications (`PASS`, `PREFLIGHT_NO_GCC`, `PREFLIGHT_CUDA_ERROR`, `PREFLIGHT_LOW_POWER`, `PREFLIGHT_LOW_DISK`, `PREFLIGHT_LOW_NCCL`), exit codes, CLI `--json` schema stability, single-GPU / `--skip-nccl` skipping, and edge cases.
- **Modify:** `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md` — Document `scripts/preflight_gpu.py`, CLI flags, exit code table, JSON schema, and test coverage.

## CLI Flags & Exit Codes

### CLI Flags (`scripts/preflight_gpu.py`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--json` | `False` | Emit single RFC 8259 JSON verdict object to stdout |
| `--expected-gpus` | `None` | Exact expected GPU count (`None` requires `>= 1`) |
| `--min-power-w` | `350.0` | Minimum per-GPU `power.limit` in watts (SXM A100/H100/H200 default) |
| `--min-sm-clock-mhz` | `500` | Minimum per-GPU max SM clock in MHz (catches `210 MHz` stuck caps) |
| `--cache-dir` | `/tmp` | Local NVMe path checked via `df -BG <cache_dir>` |
| `--min-disk-gb` | `400.0` | Minimum free disk space in GB on `--cache-dir` |
| `--min-busbw-gbps` | `100.0` | Minimum NCCL AllReduce bus bandwidth in GB/s (`100` SXM/NVSwitch; `15` PCIe) |
| `--nccl-size-mb` | `128` | Payload size in MiB for the NCCL AllReduce benchmark |
| `--nccl-duration-s` | `5.0` | Target timed loop duration in seconds for the NCCL worker |
| `--nccl-timeout-s` | `30.0` | Hard wall-clock timeout for the `torchrun` subprocess |
| `--skip-nccl` | `False` | Explicitly skip the NCCL AllReduce benchmark |
| `--nccl-worker` | `False` | Internal worker mode invoked by `torchrun` (never needed by users) |

### Exit Code Contract

| `failure_code` | Exit Code | Trigger |
|----------------|-----------|---------|
| `PASS` | `0` | All applicable checks succeeded |
| `PREFLIGHT_NO_GCC` | `10` | `gcc` missing or `gcc --version` failed (`-runtime` image) |
| `PREFLIGHT_CUDA_ERROR` | `11` | `nvidia-smi` failed, CUDA Error 802 / fabricmanager failure, `0` GPUs, or GPU count mismatch |
| `PREFLIGHT_LOW_POWER` | `12` | Any GPU `power.limit < --min-power-w` or max SM clock `< --min-sm-clock-mhz` |
| `PREFLIGHT_LOW_DISK` | `13` | `df -BG <cache_dir>` failed or available GB `< --min-disk-gb` |
| `PREFLIGHT_LOW_NCCL` | `14` | `torchrun` 128 MB AllReduce `busbw < --min-busbw-gbps`, non-zero exit, or timeout |

Using `10–14` avoids collision with Python/argparse exit codes (`1`, `2`) and POSIX signal exits (`128+N`), allowing `#623` (`fleet_runner.py`) to classify quarantine reasons directly from process exit status even if stdout is truncated.

### JSON Verdict Schema

```json
{
  "passed": true,
  "failure_code": "PASS",
  "gpu_name": "NVIDIA A100-SXM4-80GB",
  "gpu_count": 8,
  "min_power_limit_w": 400.0,
  "free_nvme_gb": 720.0,
  "nccl_busbw_gbps": 198.03,
  "cuda_version": "12.4",
  "details": {
    "exit_code": 0,
    "min_max_sm_clock_mhz": 1410,
    "nccl_skipped": false
  },
  "warnings": []
}
```

## Decisions

1. **Split portable engine (`src/ops/fleet/preflight.py`) from CLI/worker (`scripts/preflight_gpu.py`)**
   - *Rationale:* Allows `#614` (`ComputeProvider`) and `#623` (`fleet_runner.py`) to import `PreflightVerdict`, `PreflightFailureCode`, `EXIT_CODES`, and `run_preflight` directly above the hardware seam without violating `tests/test_import_guard.py`.
   - *Alternative considered:* Putting everything in `scripts/preflight_gpu.py`. Rejected because `src/ops/` modules cannot cleanly import from `scripts/`, and Phase 3 (`#623`) needs typed verdict parsing.

2. **Subprocess isolation for CUDA init probe and NCCL AllReduce worker**
   - *Rationale:* On RunPod `caamjkifeh6u`, `nvidia-smi` can still list GPUs while `nvidia-fabricmanager` is broken and `torch.cuda.is_available()` / CUDA init raises `CUDA Error 802: system not yet initialized`. Running a lightweight `sys.executable -c ...` CUDA probe and `torchrun --standalone --nproc_per_node=<N> scripts/preflight_gpu.py --nccl-worker` keeps `src/ops/fleet/preflight.py` 100% free of `torch` imports, enforces a hard `subprocess` timeout against hung NCCL/fabricmanager calls, and cleanly catches `Error 802` / `system not yet initialized` as `PREFLIGHT_CUDA_ERROR`.
   - *Alternative considered:* Importing `torch` in-process inside `preflight.py`. Rejected because it violates the hardware seam and cannot survive a hung CUDA/NCCL driver call.

3. **Bus bandwidth formula for 128 MB NCCL AllReduce**
   - *Rationale:* Standard `nccl-tests` bus bandwidth formula: `algbw = size_bytes / elapsed_s`, `busbw = algbw * 2 * (world_size - 1) / world_size` (reported in GB/s using `1e9`). Running warmup iterations followed by timed iterations for `--nccl-duration-s` (default `5.0s`) reproduces the empirical Stage 1 numbers (`0.68 GB/s` broken PCIe vs `198 GB/s` A100 NVSwitch vs `331–397 GB/s` H200 NVSwitch).
   - *Alternative considered:* External `all_reduce_perf` binary from `nccl-tests`. Rejected because `nccl-tests` is not pre-installed on stock `pytorch:*-devel` containers, whereas `torchrun` is always present.

4. **Check `clocks.max.sm` (with fallback to `clocks.gr` / `clocks.sm`) for SM clock sanity**
   - *Rationale:* Idle GPUs on healthy hosts drop `clocks.current.sm` to `210 MHz` when no kernel is running, whereas `clocks.max.sm` reports `1410+ MHz` on healthy A100/H100/H200 GPUs and `210 MHz` on hard-throttled hosts like Vast.ai `mach=161177`. Checking `clocks.max.sm` avoids false positives on idle healthy GPUs while still catching hard operator clock caps.
   - *Alternative considered:* Checking only `clocks.current.sm`. Rejected due to idle P8-state false positives.

## Risks / Trade-offs

- **[Risk] `df -BG` output format differences across GNU coreutils (Linux) vs BSD `df` (macOS)** → *Mitigation:* On Linux GPU hosts (the production target), GNU `df -BG <path>` outputs `Available` in `<int>G` format; parse flexibly (handling `G`/`GB` suffixes and multi-line wrapped device names) and fall back cleanly to `shutil.disk_usage` only if explicitly desired or keep `df -BG` as the primary probed command per `#622` with clear error reporting on parse failure.
- **[Risk] `torch` not installed yet when pre-flight runs on a bare non-PyTorch image** → *Mitigation:* Gorgon cloud templates always boot a `pytorch/pytorch:*-devel` image (which includes `torch` and `torchrun` before `pip install -e .`). If the CUDA init probe reports `No module named 'torch'`, emit a clear diagnostic in `details` and classify as `PREFLIGHT_CUDA_ERROR` (or allow `--skip-nccl` when validating bare driver hosts).
- **[Risk] Hung NCCL AllReduce on broken NVSwitch/fabricmanager** → *Mitigation:* Enforce `--nccl-timeout-s` (default `30s`) on the `torchrun` subprocess and set `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` in the worker environment so hangs terminate deterministically with `PREFLIGHT_LOW_NCCL` (or `PREFLIGHT_CUDA_ERROR` if stderr contains `Error 802` / `fabricmanager`).
