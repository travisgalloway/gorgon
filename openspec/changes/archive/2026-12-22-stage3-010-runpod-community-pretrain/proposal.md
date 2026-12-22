# Proposal

## Why

Before launching the billable Stage 3 `0.1.0` lean `30B`-token WSD pretraining run on RunPod (`#573`), live verification against RunPod's GraphQL API and SkyPilot `0.15.0` revealed three operational gaps:
1. RunPod retired Spot/Interruptible pods across its entire catalog (`GPUs with spot pricing: 0`), causing `deploy/skypilot/gorgon-spot-pretrain.yaml` and `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml` (`cloud: runpod` + `use_spot: true`) to fail `sky launch --dryrun` with `ResourcesUnavailableError`, and `sky jobs launch --dryrun` was removed in SkyPilot `0.15.0`.
2. RunPod's lowest-cost tier is now **Community Cloud** (`$2.69/GPU/hr` = `$21.52/hr` for `8x H100 SXM` vs. `$4.39/GPU/hr` = `$35.12/hr` Secure Cloud), but `scripts/cloud_pod.py` lacked a live `prices` command to inspect Community vs. Secure rates and `src/train/mvp_pretrain.py` did not forward `--cloud-type` into generated `cloud_pod.py launch` commands.
3. `#573` Task 1 requires completing a zero-cost local MLX POC sanity check (`code-small-dense` -> `code-small-moe` + smoke resume exactness) before provisioning RunPod `8x H100` Community Cloud GPUs.

Affected GitHub issues: `#573` (Stage 3 `0.1.0` lean `30B` WSD pretraining readiness, local MLX sanity check, and RunPod Community Cloud launch).

## What Changes

- **Live RunPod pricing lookup (`scripts/cloud_pod.py`):** Add `RunPodClient.get_gpu_prices(gpu_filter=None)` and `scripts/cloud_pod.py prices [--filter <str>] [--json]` to inspect live Community Cloud vs. Secure Cloud pricing and `8x` Community hourly totals.
- **SkyPilot RunPod compatibility (`deploy/skypilot/gorgon-spot-pretrain.yaml`, `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`):** Set `use_spot: false` when `cloud: runpod` is selected (documenting `--use-spot --cloud any` for spot-capable clouds) and update dry-run commands/tests (`tests/test_logging.py`) to `sky launch --dryrun -y`.
- **Community Cloud forwarding in MVP pretrain planner (`src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`):** Support optional `cloud_type` (`ALL` / `COMMUNITY` / `SECURE`) on `MVPPretrainPlan` and `build_cloud_pod_command` so Stage 3 `0.1.0` plans emit `--cloud-type COMMUNITY` and accurate Community hourly rates.
- **Local MLX POC sanity check (`#573` Task 1):** Execute the zero-cost local Apple Silicon MLX sanity check (`scripts/smoke_test.py --data data/split` and local dense -> MoE upcycle/step verification) prior to launching RunPod Community Cloud training.
- **Living documentation (`docs/infrastructure.md`):** Document RunPod's spot retirement, Community Cloud pricing (`cloud_pod.py prices`), and updated SkyPilot `0.15+` dry-run commands.

## Capabilities

### Modified Capabilities
- `cloud-ops/runpod-provisioning`: Add live RunPod Community vs. Secure GPU pricing lookup (`get_gpu_prices` / `cloud_pod.py prices`) and Community Cloud forwarding in `mvp_pretrain` launch commands.
- `cloud-ops/skypilot-spot-failover`: Align RunPod-pinned SkyPilot YAML defaults with RunPod's on-demand catalog (`use_spot: false` when `cloud: runpod`, opt-in `--use-spot --cloud any` for spot-capable clouds) and SkyPilot `0.15+` `sky launch --dryrun -y` validation.

## Impact

- **Modified files:** `scripts/cloud_pod.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`, `deploy/skypilot/gorgon-spot-pretrain.yaml`, `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`, `docs/infrastructure.md`, `tests/test_cloud_pod.py`, `tests/test_logging.py`, `tests/test_cuda_moe_fp8_bench.py`, `tests/test_mvp_pretrain.py`.
- **Portable seam:** `src/train/mvp_pretrain.py` remains strictly above `src/model/interface.py` (zero `torch`/`mlx` imports).
