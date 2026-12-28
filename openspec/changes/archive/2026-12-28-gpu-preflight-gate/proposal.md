# Proposal

## Why

Stage 1 pretraining (`#573`) showed that cheap marketplace GPU hosts frequently ship with silent hardware or image defects that only surface after paying for dependency installation and shard staging—such as dual-NUMA PCIe `SYS` interconnects (`0.68 GB/s` NCCL busbw on Vast.ai `mach=140139`), hard operator power/clock caps (`100 W / 210 MHz` on Vast.ai `mach=161177`), broken `nvidia-fabricmanager` (`CUDA Error 802` on RunPod `caamjkifeh6u`), and `-runtime` CUDA containers missing `gcc` for Triton JIT. Adding an automated 15-second GPU pre-flight gate (`#622`, Phase 2 of the Deterministic Preemptible Fleet Runner) catches defective hosts immediately for pennies and emits structured failure verdicts for `#614` (`ComputeProvider`) and Phase 3 (`#623`, `scripts/fleet_runner.py`) machine quarantine.

## What Changes

- Add portable pre-flight evaluation engine and schema in `src/ops/fleet/preflight.py` (re-exported from `src/ops/fleet/__init__.py` and registered in `tests/test_import_guard.py::PORTABLE_MODULES` above the hardware seam with zero `torch`/`mlx`/`triton`/`bitsandbytes`/`fla` imports).
- Add executable CLI `scripts/preflight_gpu.py` running a fail-fast ~15-second hardware/image gate with `--json` structured output and distinct non-zero exit codes per failure class:
  - `PASS` (`0`)
  - `PREFLIGHT_NO_GCC` (`10`) — verifies `gcc` is installed (`-devel` CUDA image check for Triton JIT)
  - `PREFLIGHT_CUDA_ERROR` (`11`) — verifies `nvidia-smi`, CUDA runtime/fabricmanager health (catches CUDA Error 802), and expected GPU count
  - `PREFLIGHT_LOW_POWER` (`12`) — verifies per-GPU `power.limit >= --min-power-w` (default `350 W` for SXM A100/H100/H200) and SM clock sanity
  - `PREFLIGHT_LOW_DISK` (`13`) — verifies local NVMe free space via `df -BG <cache_dir> >= --min-disk-gb` (default `400 GB`)
  - `PREFLIGHT_LOW_NCCL` (`14`) — runs a 5-second `torchrun` 128 MB NCCL AllReduce benchmark verifying `busbw >= --min-busbw-gbps` (default `100 GB/s` for SXM/NVSwitch, configurable `15 GB/s` for PCIe tiers; cleanly skipped for single-GPU `--expected-gpus 1` / `gpu_count == 1` or `--skip-nccl`)
- Emit a stable machine-readable JSON verdict (`passed`, `failure_code`, `gpu_name`, `gpu_count`, `min_power_limit_w`, `free_nvme_gb`, `nccl_busbw_gbps`, `cuda_version`, plus `details` and `warnings`) suitable for downstream ingestion by `#614` (`ComputeProvider`) and `#623` (`fleet_runner.py`).
- Add comprehensive unit tests (`tests/test_preflight_gpu.py`) with mocked `gcc`, `nvidia-smi`, CUDA init probe, `df`, and `torchrun` AllReduce outputs covering every pass/fail classification, exit code, CLI `--json` schema stability, and single-GPU skip semantics.
- Document `scripts/preflight_gpu.py` and its exit codes / JSON contract in `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

### Scope & Non-Goals

- **In scope (`#622`):** Portable pre-flight orchestration/parsers (`src/ops/fleet/preflight.py`), CLI + `torchrun` NCCL worker (`scripts/preflight_gpu.py`), seam guard registration, mocked unit tests, and living documentation updates.
- **Non-goals:** Automated multi-provider provisioning/termination loops, persistent quarantine databases, budget ledger enforcement, and Gemini escalation advisor (`#623`, Phase 3 `scripts/fleet_runner.py`); modifying `src/ops/cloud/` provider adapters (`#614`); live multi-GPU CI execution (hermetic mocked tests cover all failure classes in CI).

## Capabilities

### New Capabilities
- `cloud-ops/gpu-preflight-gate`: Automated 15-second GPU host pre-flight gate (`gcc`, `nvidia-smi`/CUDA/fabricmanager health, power limit and SM clock sanity, local NVMe free disk space, and multi-GPU `torchrun` 128 MB NCCL AllReduce bus bandwidth) with deterministic exit codes and a stable machine-readable JSON verdict above the hardware seam.

### Modified Capabilities
<!-- None: no existing capability requirements are changing. -->

## Impact

- **Affected issues:** `#622` (implements Phase 2 of Deterministic Preemptible Fleet Runner); pairs with `#614` (`ComputeProvider`) and feeds quarantine telemetry into `#623` (`fleet_runner.py`).
- **Code:** New `src/ops/fleet/preflight.py`, updated `src/ops/fleet/__init__.py`, new `scripts/preflight_gpu.py`, updated `tests/test_import_guard.py`, new `tests/test_preflight_gpu.py`.
- **Docs:** Updated `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
- **Hardware seam:** `src/ops/fleet/preflight.py` stays strictly above `src/model/interface.py` (stdlib only); `torch` is only imported inside the isolated subprocess worker (`scripts/preflight_gpu.py --nccl-worker` and the CUDA init subprocess probe).
