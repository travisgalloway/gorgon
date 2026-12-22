# Delta for runpod-provisioning

## MODIFIED Requirements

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
