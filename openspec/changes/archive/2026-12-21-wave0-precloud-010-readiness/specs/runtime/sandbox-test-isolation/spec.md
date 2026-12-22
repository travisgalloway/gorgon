# Spec Delta

## ADDED Requirements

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
