# runpod-provisioning Specification

## Purpose

Ensures cloud GPU pod provisioning via RunPod is idempotent on retries and immune to GraphQL query injection from caller-supplied CLI parameters.

## Requirements

### Requirement: Idempotent pod launch on retry
Before provisioning a new billable GPU pod, the launcher MUST query existing pods and reuse or report any active pod matching the requested pod name instead of creating a duplicate pod.

#### Scenario: Retrying launch after a client timeout
- **WHEN** a launch command is invoked with a pod name that already exists as an active pod in the account
- **THEN** the launcher MUST NOT call pod creation again and MUST return the existing pod identifier and status

#### Scenario: Launching a brand-new pod name
- **WHEN** a launch command is invoked with a pod name that does not match any active pod
- **THEN** the launcher creates exactly one pod with that name and returns its identifier

### Requirement: Parameterized GraphQL mutations
All GraphQL requests issued by the cloud pod client MUST transmit user-supplied values (including pod identifiers, pod names, container images, GPU types, cloud types, ports, and environment variables) via structured GraphQL variables rather than string interpolation into the query document.

#### Scenario: Input containing quotes or GraphQL control characters
- **WHEN** a caller supplies a pod name or environment variable value containing quotes, newlines, or braces
- **THEN** the request serializes those values safely inside the JSON `variables` payload without altering the GraphQL query syntax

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
