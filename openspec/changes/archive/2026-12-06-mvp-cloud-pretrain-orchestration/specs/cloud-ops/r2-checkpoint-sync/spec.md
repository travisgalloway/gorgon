# Spec Delta

## ADDED Requirements

### Requirement: Asynchronous background checkpoint synchronization
The R2 checkpoint synchronizer MUST provide a background sync worker that uploads committed checkpoint directories asynchronously without blocking training steps, coalesces superseded pending sync requests, preserves two-phase atomic `LATEST`-last ordering, surfaces upload errors deterministically, and drains cleanly on close.

#### Scenario: Coalescing rapid checkpoint uploads
- **WHEN** multiple checkpoint sync requests are submitted while an earlier upload is still in flight
- **THEN** the worker finishes the in-flight upload and executes at most one follow-up upload for the latest snapshot rather than queuing stale snapshots

#### Scenario: Background upload failure propagates on drain or next submission
- **WHEN** an asynchronous checkpoint upload fails due to a storage error
- **THEN** the background worker records the error and raises it on the next sync check or `close()` call without silently swallowing the failure

### Requirement: Remote checkpoint bootstrap on fresh instance startup
When a training run is configured with a remote checkpoint URI (`--r2-ckpt-uri`) and no committed local checkpoint exists, the primary rank MUST check the remote URI and download the latest committed checkpoint bundle (both `CheckpointStore` slots and DCP resume files) before initializing the training loop.

#### Scenario: Spot instance restarts on empty local disk
- **WHEN** training starts on a fresh host with an empty local resume directory and a valid committed checkpoint exists at `--r2-ckpt-uri`
- **THEN** the primary rank downloads the remote checkpoint bundle to the local resume directory and resumes from the committed step with zero lost progress

#### Scenario: Fresh run with no remote checkpoint yet
- **WHEN** training starts with `--r2-ckpt-uri` pointing to an empty or non-existent remote prefix
- **THEN** training starts cleanly from step 0 without raising an error

### Requirement: Preemption signal handling and lifecycle budget guard
The training loop MUST support a cooperative preemption and budget guard that intercepts `SIGTERM`/`SIGINT` signals or exceeded budget/runtime limits, finishes the current optimizer step, saves an emergency checkpoint, flushes any pending R2 synchronization, and exits cleanly while updating a lifecycle heartbeat record.

#### Scenario: Simulated SIGTERM triggers emergency checkpoint and clean exit
- **WHEN** a preemption signal is raised mid-run
- **THEN** the training loop completes the current step, invokes the checkpoint callback with the exact post-step `data_state`, drains background R2 sync, and exits with a preemption-recorded return status

#### Scenario: Exceeded budget limit halts run cleanly
- **WHEN** the lifecycle budget guard detects that elapsed cost has reached or exceeded the configured `max_budget_usd`
- **THEN** the training loop triggers a final checkpoint and stops cleanly before starting another step
