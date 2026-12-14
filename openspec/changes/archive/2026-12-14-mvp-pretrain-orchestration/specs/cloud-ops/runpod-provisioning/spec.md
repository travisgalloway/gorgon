## ADDED Requirements

### Requirement: Multi-GPU pod provisioning and hardware templates
The cloud pod launcher MUST support provisioning multi-GPU instances (such as 4x/8x A100-SXM4, 4x/8x H100-SXM, and 4x A40) by passing a positive `gpu_count` through all RunPod API modes (GraphQL, REST, and SDK), providing multi-GPU hardware templates, and tracking aggregate hourly cost across all allocated GPUs.

#### Scenario: Launching a 4x A100-SXM4 pod via multi-GPU template
- **WHEN** `cloud_pod.py launch` is invoked with `--template 4x-a100-sxm4`
- **THEN** the launcher submits a pod creation request with `gpuCount: 4` and GPU type `NVIDIA A100-SXM4-80GB`
- **AND** the lifecycle tracker records `gpu_count == 4` and an aggregate hourly cost equal to the 4-GPU template rate

#### Scenario: Overriding GPU count via CLI flag
- **WHEN** `cloud_pod.py launch` is invoked with `--template h100-sxm --gpu-count 8`
- **THEN** the launcher submits a pod creation request with `gpuCount: 8` via structured GraphQL variables (or REST/SDK equivalent)
- **AND** rejects any `--gpu-count` value less than `1` with a validation error

#### Scenario: Multi-GPU pod forwards NCCL stability and optional network volume configuration
- **WHEN** a pod is launched with `gpu_count > 1` and an optional `--network-volume-id`
- **THEN** the pod creation payload includes `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` in the container environment alongside R2 credentials
- **AND** passes `networkVolumeId` in the structured request variables when provided
