# cloud-ops/gpu-preflight-gate Specification

## Purpose

Validate newly provisioned cloud GPU hosts in ~15 seconds before dependency installation or dataset downloads by checking compiler tooling, CUDA/driver/fabricmanager health, power and SM clock ceilings, local NVMe free space, and multi-GPU NCCL AllReduce bus bandwidth, returning distinct exit codes and a stable machine-readable JSON verdict.

## Requirements

### Requirement: Compiler toolchain verification for Triton JIT
The GPU pre-flight gate MUST verify that `gcc` is present and executable in the container environment before training dependencies are installed, failing with failure code `PREFLIGHT_NO_GCC` and exit code `10` when `gcc` is missing or unusable.

#### Scenario: Missing gcc on a runtime CUDA image fails pre-flight
- **WHEN** the pre-flight gate runs in a container where `gcc` is absent from `PATH` or returns a non-zero exit code
- **THEN** the gate fails immediately with `failure_code == "PREFLIGHT_NO_GCC"`, `passed == false`, and process exit code `10`

#### Scenario: Installed gcc passes the compiler check
- **WHEN** `gcc --version` succeeds on a `-devel` CUDA image
- **THEN** the compiler check passes and the gate proceeds to GPU driver and CUDA verification

### Requirement: Driver, CUDA runtime, fabricmanager, and GPU count verification
The GPU pre-flight gate MUST query `nvidia-smi` and verify CUDA runtime initialization and observed GPU count, failing with `PREFLIGHT_CUDA_ERROR` and exit code `11` on driver errors, broken `nvidia-fabricmanager` (including CUDA Error 802), zero visible GPUs, or a mismatch with `--expected-gpus`.

#### Scenario: Broken nvidia-fabricmanager returning CUDA Error 802 fails pre-flight
- **WHEN** `nvidia-smi` or the isolated CUDA initialization probe reports `CUDA Error 802` or `system not yet initialized`
- **THEN** the gate fails with `failure_code == "PREFLIGHT_CUDA_ERROR"`, `passed == false`, and process exit code `11`

#### Scenario: GPU count mismatch fails pre-flight
- **WHEN** `--expected-gpus 8` is specified and `nvidia-smi` reports only `4` GPUs
- **THEN** the gate fails with `failure_code == "PREFLIGHT_CUDA_ERROR"`, `gpu_count == 4`, `passed == false`, and process exit code `11`

#### Scenario: Healthy GPUs and matching count pass CUDA verification
- **WHEN** `nvidia-smi` reports the expected GPU count with valid driver and CUDA version and the CUDA probe succeeds
- **THEN** the gate records `gpu_name`, `gpu_count`, and `cuda_version` and proceeds to power and clock validation

### Requirement: GPU power limit and SM clock sanity check
The GPU pre-flight gate MUST verify that every visible GPU reports a power limit at or above `--min-power-w` (default `350 W`) and a sane SM clock frequency at or above `--min-sm-clock-mhz` (default `500 MHz`), failing with `PREFLIGHT_LOW_POWER` and exit code `12` when any GPU is power-capped or clock-throttled.

#### Scenario: Operator power cap below threshold fails pre-flight
- **WHEN** any GPU reports `power.limit` of `100 W` while `--min-power-w` is `350`
- **THEN** the gate fails with `failure_code == "PREFLIGHT_LOW_POWER"`, `min_power_limit_w == 100.0`, `passed == false`, and process exit code `12`

#### Scenario: Stuck low SM clock cap fails pre-flight
- **WHEN** any GPU reports a maximum SM clock of `210 MHz` below `--min-sm-clock-mhz` (`500 MHz`)
- **THEN** the gate fails with `failure_code == "PREFLIGHT_LOW_POWER"`, `passed == false`, and process exit code `12`

#### Scenario: Full-power SXM GPUs pass power and clock checks
- **WHEN** all GPUs report `power.limit >= 350 W` and maximum SM clock `>= 500 MHz`
- **THEN** `min_power_limit_w` records the minimum observed power limit across GPUs and the gate proceeds to disk verification

### Requirement: Local NVMe free disk space verification
The GPU pre-flight gate MUST check available free space on `--cache-dir` (default `/tmp`) using `df -BG` and fail with `PREFLIGHT_LOW_DISK` and exit code `13` when free space is below `--min-disk-gb` (default `400 GB`) or the disk probe fails.

#### Scenario: Undersized cache volume fails pre-flight
- **WHEN** `df -BG <cache_dir>` reports `120G` available and `--min-disk-gb` is `400`
- **THEN** the gate fails with `failure_code == "PREFLIGHT_LOW_DISK"`, `free_nvme_gb == 120.0`, `passed == false`, and process exit code `13`

#### Scenario: Sufficient NVMe free space passes disk check
- **WHEN** `df -BG <cache_dir>` reports `650G` available and `--min-disk-gb` is `400`
- **THEN** `free_nvme_gb` records `650.0` and the gate proceeds to the NCCL AllReduce check

### Requirement: Multi-GPU NCCL AllReduce bus bandwidth verification
The GPU pre-flight gate MUST run a bounded 5-second `torchrun` 128 MB NCCL AllReduce benchmark when `gpu_count > 1` (unless `--skip-nccl` is passed), failing with `PREFLIGHT_LOW_NCCL` and exit code `14` when measured `busbw` is below `--min-busbw-gbps` (default `100 GB/s`, configurable e.g. `15 GB/s` for PCIe tiers) or when the benchmark times out or fails.

#### Scenario: Crippled dual-NUMA PCIe interconnect fails NCCL check
- **WHEN** an 8-GPU host measures `0.68 GB/s` NCCL AllReduce bus bandwidth against `--min-busbw-gbps 100`
- **THEN** the gate fails with `failure_code == "PREFLIGHT_LOW_NCCL"`, `nccl_busbw_gbps == 0.68`, `passed == false`, and process exit code `14`

#### Scenario: Healthy NVSwitch host passes NCCL check
- **WHEN** an 8-GPU host measures `198.03 GB/s` NCCL AllReduce bus bandwidth against `--min-busbw-gbps 100`
- **THEN** the gate succeeds with `failure_code == "PASS"`, `nccl_busbw_gbps == 198.03`, `passed == true`, and process exit code `0`

#### Scenario: Single-GPU host skips NCCL benchmark cleanly
- **WHEN** the gate runs on a 1-GPU host (`--expected-gpus 1` or observed `gpu_count == 1`) with all prior checks passing
- **THEN** the NCCL AllReduce benchmark is skipped, `nccl_busbw_gbps` is `null`, `failure_code == "PASS"`, `passed == true`, and process exit code `0`

#### Scenario: Explicit skip flag bypasses NCCL benchmark
- **WHEN** `--skip-nccl` is passed on a multi-GPU host with all prior checks passing
- **THEN** the NCCL AllReduce benchmark is skipped, `nccl_busbw_gbps` is `null`, `failure_code == "PASS"`, `passed == true`, and process exit code `0`

### Requirement: Stable machine-readable JSON verdict contract
When invoked with `--json`, the GPU pre-flight gate MUST emit a single valid RFC 8259 JSON object on stdout containing `passed`, `failure_code`, `gpu_name`, `gpu_count`, `min_power_limit_w`, `free_nvme_gb`, `nccl_busbw_gbps`, `cuda_version`, `details`, and `warnings` for both passing and failing runs.

#### Scenario: Passing run emits complete JSON verdict
- **WHEN** `scripts/preflight_gpu.py --json` completes with all checks passing
- **THEN** stdout parses as a single JSON object with `passed == true`, `failure_code == "PASS"`, all required schema keys present, and process exit code `0`

#### Scenario: Failing run preserves schema stability with partial telemetry
- **WHEN** `scripts/preflight_gpu.py --json` fails on an early check such as `PREFLIGHT_LOW_POWER`
- **THEN** stdout parses as a single JSON object containing all required schema keys with already-collected metrics populated, unmeasured metrics set to `null`, `passed == false`, and `failure_code == "PREFLIGHT_LOW_POWER"`

### Requirement: Hardware-seam isolation for portable pre-flight modules
Any portable pre-flight module added under `src/ops/fleet/` MUST reside strictly above the hardware seam with zero imports of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton`, and MUST be registered in the repository's portable import guard.

#### Scenario: Importing portable pre-flight module leaks no backend libraries
- **WHEN** `src.ops.fleet.preflight` is imported in a fresh Python interpreter
- **THEN** none of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` appear in `sys.modules`
