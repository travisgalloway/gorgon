# Spec Delta

## ADDED Requirements

### Requirement: In-pod EXIT trap and internal idle watchdog self-termination
The pod launch wrapper MUST inject an in-pod `EXIT` trap and internal idle watchdog that flushes pending atomic R2 checkpoint syncs and terminates the pod via RunPod GraphQL or `runpodctl remove pod "$RUNPOD_POD_ID"`, ensuring the pod reaches `TERMINATED` status even when the initiating workstation disconnects or sleeps.

#### Scenario: Pod exits on completion or SIGTERM with workstation disconnected
- **WHEN** a launched training pod finishes or receives `SIGTERM` while no external laptop watcher is connected
- **THEN** the in-pod `EXIT` trap flushes atomic R2 checkpoint sync, invokes RunPod termination for `RUNPOD_POD_ID`, and verifies `TERMINATED` teardown status

#### Scenario: Pod exceeds internal idle timeout without active training progress
- **WHEN** a launched pod remains idle past its configured internal idle timeout threshold
- **THEN** the internal watchdog flushes any pending R2 state and self-terminates the pod to `TERMINATED` status

### Requirement: Pre-baked CUDA spot Docker image recipe
The repository SHALL provide a reproducible Docker image recipe bundling PyTorch, `flash-linear-attention`, `torchao`, Gorgon Python dependencies, and the native `gorgon-tok` binary so spot GPU pods boot without installing heavy native wheels at runtime, targeting `< 90s` spot cold starts.

#### Scenario: Cloud pod launcher selects pre-baked spot image
- **WHEN** a spot pretraining or RLVR pod is launched using the pre-baked CUDA image configuration
- **THEN** the image includes pre-installed PyTorch, `flash-linear-attention`, `torchao`, Gorgon dependencies, and `gorgon-tok` without requiring runtime compilation
