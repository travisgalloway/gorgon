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

### Requirement: Remote R2 heartbeat ingestion during lifecycle watching
When `scripts/cloud_pod.py watch` is invoked with an optional remote `--heartbeat-uri` pointing to a training run's `heartbeat.json` on R2/fsspec storage, the watcher MUST read the remote heartbeat on each poll cycle and advance the tracked pod's `last_heartbeat` timestamp whenever the remote heartbeat is newer before evaluating `idle_timeout`, `max_budget_usd`, and `max_runtime_hours` limits.

#### Scenario: Fresh remote R2 heartbeat prevents false idle timeout termination
- **WHEN** `watch_pod` runs with `idle_timeout_minutes=10`, a stale local tracker `last_heartbeat`, and a `--heartbeat-uri` containing a recent `heartbeat.json` timestamp
- **THEN** `watch_pod` updates the tracker's `last_heartbeat` from the remote heartbeat and treats the pod as healthy without terminating it

#### Scenario: Missing or stale remote heartbeat still enforces idle timeout and budget limits
- **WHEN** `watch_pod` runs with `--heartbeat-uri` pointing to a missing or stale heartbeat file (or when `max_budget_usd` is exceeded)
- **THEN** `watch_pod` does not crash on a missing remote heartbeat and still enforces `IDLE_TIMEOUT`, `BUDGET_EXCEEDED`, and `MAX_RUNTIME_EXCEEDED` limits deterministically

### Requirement: In-pod EXIT trap and internal idle watchdog self-termination
The pod launch wrapper MUST inject an in-pod `EXIT` trap and internal idle watchdog that flushes pending atomic R2 syncs and terminates the pod to `TERMINATED` via RunPod GraphQL or `runpodctl remove pod "$RUNPOD_POD_ID"`, even when the workstation disconnects. It MUST also support process-liveness heartbeating for non-training data-pipeline pods so healthy long-running jobs are not falsely killed while still self-terminating on completion or failure.

#### Scenario: Pod exits on completion or SIGTERM with workstation disconnected
- **WHEN** a launched training or data-pipeline pod finishes or receives `SIGTERM` while no external laptop watcher is connected
- **THEN** the in-pod `EXIT` trap flushes atomic R2 checkpoint sync (when configured), invokes RunPod termination for `RUNPOD_POD_ID`, and verifies `TERMINATED` teardown status

#### Scenario: Pod exceeds internal idle timeout without active training progress
- **WHEN** a launched training pod remains idle past its configured internal idle timeout threshold with no heartbeat updates
- **THEN** the internal watchdog flushes any pending R2 state and self-terminates the pod to `TERMINATED` status

#### Scenario: Long-running data-pipeline pod stays alive while active and self-terminates on completion or failure
- **WHEN** a data-pipeline pod (such as delta-569 extraction, AST-FIM packing, and atomic R2 manifest merge) is wrapped with process-liveness heartbeating enabled
- **THEN** the wrapper MUST keep the watchdog heartbeat fresh while the wrapped command is actively running past the default 30-minute threshold, and MUST immediately invoke the `EXIT` trap to terminate the pod to `TERMINATED` status upon either successful manifest-last completion or non-zero exit

### Requirement: Pre-baked CUDA spot Docker image recipe
The repository SHALL provide a reproducible Docker image recipe bundling PyTorch, `flash-linear-attention`, `torchao`, Gorgon Python dependencies, and the native `gorgon-tok` binary so spot GPU pods boot without installing heavy native wheels at runtime, targeting `< 90s` spot cold starts.

#### Scenario: Cloud pod launcher selects pre-baked spot image
- **WHEN** a spot pretraining or RLVR pod is launched using the pre-baked CUDA image configuration
- **THEN** the image includes pre-installed PyTorch, `flash-linear-attention`, `torchao`, Gorgon dependencies, and `gorgon-tok` without requiring runtime compilation

### Requirement: Live RunPod GPU pricing lookup and Community Cloud selection
The cloud pod launcher MUST provide a read-only `prices` subcommand (`RunPodClient.get_gpu_prices`) that queries RunPod's live `gpuTypes` catalog and displays sorted Community Cloud vs. Secure Cloud hourly rates (with optional substring filtering and JSON output), and the MVP pretraining planner MUST support forwarding `--cloud-type` (such as `COMMUNITY`) into generated `cloud_pod.py launch` commands.

#### Scenario: Operator inspects live RunPod H100 pricing before launch
- **WHEN** `scripts/cloud_pod.py prices --filter H100` is executed
- **THEN** the CLI queries RunPod's `gpuTypes` GraphQL catalog, filters matching GPUs case-insensitively, prints Community/hr, Secure/hr, and `8x` Community/hr rates sorted by price, and notes when `0` GPUs expose spot pricing

#### Scenario: MVP pretraining plan emits Community Cloud launch command
- **WHEN** `scripts/mvp_pretrain.py plan` is invoked with `--cloud-type COMMUNITY`
- **THEN** the generated `cloud_pod.py launch` command includes `--cloud-type COMMUNITY` alongside the hardware template, GPU count, pod name, and optional budget cap
