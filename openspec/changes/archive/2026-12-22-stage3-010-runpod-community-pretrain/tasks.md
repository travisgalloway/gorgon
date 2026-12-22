# Tasks

- [x] 1.1 Add `RunPodClient.get_gpu_prices()` and `scripts/cloud_pod.py prices [--filter] [--json]`, set `use_spot: false` for RunPod-pinned SkyPilot recipes (`deploy/skypilot/gorgon-spot-pretrain.yaml`, `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`), update `docs/infrastructure.md`, and update/extend `tests/test_cloud_pod.py`, `tests/test_logging.py` (`sky launch --dryrun -y`), and `tests/test_cuda_moe_fp8_bench.py`.
- [x] 1.2 Add optional `cloud_type` (`ALL`, `COMMUNITY`, `SECURE`) to `src/train/mvp_pretrain.py` (`MVPPretrainPlan`, `validate_plan`, `build_cloud_pod_command`) and `scripts/mvp_pretrain.py`, and add unit tests in `tests/test_mvp_pretrain.py`.
- [x] 1.3 Run local MLX POC sanity check (`#573` Task 1): execute `.venv/bin/python scripts/smoke_test.py --data data/split` and verify dense + small-MoE MLX forward/step sanity on Apple Silicon (`$0` cost).
- [x] 1.4 Run targeted pytest verification (`tests/test_cloud_pod.py`, `tests/test_logging.py`, `tests/test_cuda_moe_fp8_bench.py`, `tests/test_mvp_pretrain.py`, `tests/test_import_guard.py`) and confirm `sky launch --dryrun -y` passes on both recipes with zero active clusters.
