# runpod-provisioning Delta Specification

## ADDED Requirements

### Requirement: Remote R2 heartbeat ingestion during lifecycle watching
When `scripts/cloud_pod.py watch` is invoked with an optional remote `--heartbeat-uri` pointing to a training run's `heartbeat.json` on R2/fsspec storage, the watcher MUST read the remote heartbeat on each poll cycle and advance the tracked pod's `last_heartbeat` timestamp whenever the remote heartbeat is newer before evaluating `idle_timeout`, `max_budget_usd`, and `max_runtime_hours` limits.

#### Scenario: Fresh remote R2 heartbeat prevents false idle timeout termination
- **WHEN** `watch_pod` runs with `idle_timeout_minutes=10`, a stale local tracker `last_heartbeat`, and a `--heartbeat-uri` containing a recent `heartbeat.json` timestamp
- **THEN** `watch_pod` updates the tracker's `last_heartbeat` from the remote heartbeat and treats the pod as healthy without terminating it

#### Scenario: Missing or stale remote heartbeat still enforces idle timeout and budget limits
- **WHEN** `watch_pod` runs with `--heartbeat-uri` pointing to a missing or stale heartbeat file (or when `max_budget_usd` is exceeded)
- **THEN** `watch_pod` does not crash on a missing remote heartbeat and still enforces `IDLE_TIMEOUT`, `BUDGET_EXCEEDED`, and `MAX_RUNTIME_EXCEEDED` limits deterministically
