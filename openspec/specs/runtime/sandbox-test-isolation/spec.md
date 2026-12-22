# sandbox-test-isolation Specification

## Purpose

Enforces tamper-resistant RLVR evaluation by mounting verification test harnesses strictly read-only outside the agent's writable workspace inside containerized execution sandboxes.

## Requirements

### Requirement: Read-Only Test-Harness Container Mounting
Containerized execution sandboxes SHALL support mounting a host test-harness directory into the container strictly read-only (`:ro`) at a configured container mount point (default `/tests`), independent of whether the agent workspace itself is mounted read-write.

#### Scenario: Ephemeral and persistent container commands bind-mount test harness read-only
- **WHEN** a container sandbox is configured with a writable `workspace_dir` (`read_only=False`) and a `test_harness_dir`
- **THEN** both ephemeral `run` arguments and persistent container `start` arguments mount the workspace `:rw` at `container_workdir` and mount `test_harness_dir` `:ro` at `container_test_dir`

#### Scenario: Container sandbox without test_harness_dir preserves existing mount behavior
- **WHEN** a container sandbox is configured with `test_harness_dir=None`
- **THEN** only the configured workspace mount is emitted and no test-harness bind mount is added

### Requirement: Disjoint Workspace and Test-Harness Path Enforcement
Containerized execution sandboxes SHALL reject configurations where the test-harness mount point overlaps or nests with the writable workspace path on either the container filesystem or the host filesystem.

#### Scenario: Overlapping or nested container mount paths are rejected
- **WHEN** `container_test_dir` is relative, equals `container_workdir`, is a subdirectory of `container_workdir`, or is a parent directory of `container_workdir`
- **THEN** sandbox construction raises `ValueError`

#### Scenario: Test harness nested inside writable host workspace is rejected
- **WHEN** `workspace_dir` and `test_harness_dir` are both provided and the resolved `test_harness_dir` equals or lies inside the resolved `workspace_dir` (or vice versa)
- **THEN** sandbox construction raises `ValueError`

### Requirement: Local AST and tsc fast pre-filter before container execution
The portable execution verifier MUST support an opt-in local fast pre-filter that validates Python AST syntax or TypeScript `tsc --noEmit` syntax/type errors before dispatching a rollout to containerized test execution, immediately assigning a zero execution reward on syntax failure without consuming a container slot.

#### Scenario: Syntax-broken rollout rejected before container dispatch
- **WHEN** a generated Python or TypeScript rollout fails the local AST or `tsc` fast pre-filter
- **THEN** the verifier short-circuits with zero execution reward, skips container execution, and increments the pre-filter rejection counter

### Requirement: OverlayFS warm container pool with sub-10ms workspace reset
The containerized execution sandbox MUST support a warm container pool backed by ephemeral writable `OverlayFS` upper/work layers over a read-only base workspace so decoupled CPU verifiers reset container workspaces in `< 10 ms` between rollouts without cold container creation and without importing hardware ML libraries above the seam.

#### Scenario: Warm pool resets workspace state between consecutive rollouts
- **WHEN** a rollout writes temporary files into a pooled container workspace and releases the container back to the warm pool
- **THEN** the pool discards and recreates the ephemeral upper/work overlay layer so the next rollout observes a clean workspace with sub-10ms reset overhead and read-only `/tests` isolation preserved
