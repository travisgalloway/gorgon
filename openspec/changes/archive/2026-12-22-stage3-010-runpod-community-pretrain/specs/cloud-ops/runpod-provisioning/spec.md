## ADDED Requirements

### Requirement: Live RunPod GPU pricing lookup and Community Cloud selection
The cloud pod launcher MUST provide a read-only `prices` subcommand (`RunPodClient.get_gpu_prices`) that queries RunPod's live `gpuTypes` catalog and displays sorted Community Cloud vs. Secure Cloud hourly rates (with optional substring filtering and JSON output), and the MVP pretraining planner MUST support forwarding `--cloud-type` (such as `COMMUNITY`) into generated `cloud_pod.py launch` commands.

#### Scenario: Operator inspects live RunPod H100 pricing before launch
- **WHEN** `scripts/cloud_pod.py prices --filter H100` is executed
- **THEN** the CLI queries RunPod's `gpuTypes` GraphQL catalog, filters matching GPUs case-insensitively, prints Community/hr, Secure/hr, and `8x` Community/hr rates sorted by price, and notes when `0` GPUs expose spot pricing

#### Scenario: MVP pretraining plan emits Community Cloud launch command
- **WHEN** `scripts/mvp_pretrain.py plan` is invoked with `--cloud-type COMMUNITY`
- **THEN** the generated `cloud_pod.py launch` command includes `--cloud-type COMMUNITY` alongside the hardware template, GPU count, pod name, and optional budget cap
