# cross-platform-python Specification

## Purpose

Ensures Gorgon's backend-free portable Python modules and tests execute and pass continuously across Linux, macOS, and Windows in CI while enforcing the single hardware seam and workflow trigger contracts.

## Requirements

### Requirement: Three-OS portable Python CI matrix
The continuous integration workflow MUST execute the backend-free portable Python test suite across Linux, macOS, and Windows on every pull request, push to main, manual dispatch, and scheduled health check without installing hardware backend libraries.

#### Scenario: Pull request triggers portable Python tests on all three operating systems
- **WHEN** a pull request or push to main triggers the primary CI workflow
- **THEN** the portable Python job runs on `ubuntu-latest`, `macos-latest`, and `windows-latest` with `fail-fast: false` and neither `torch` nor `mlx` installed

#### Scenario: Hardware seam guard enforced on every operating system
- **WHEN** the portable Python test suite runs on Linux, macOS, or Windows
- **THEN** the portable import guard passes with zero hardware backend modules loaded

### Requirement: Workflow matrix contract verification
Automated workflow contract tests MUST verify that the portable CI job covers Linux, macOS, and Windows while preserving the existing file split between pull-request CI and scheduled heavy parity workflows.

#### Scenario: Removing an operating system from the portable matrix fails contract tests
- **WHEN** `ubuntu-latest`, `macos-latest`, or `windows-latest` is removed from the portable CI job matrix
- **THEN** the workflow trigger contract test suite fails loudly naming the missing runner OS

### Requirement: Explicit Windows portability and POSIX-only test gating
Portable Python modules and tests MUST handle cross-platform UTF-8 encoding, path separators, and temporary file lifetimes cleanly on Windows, while tests for strictly Linux/POSIX-only subsystems MUST be explicitly skipped on Windows with a clear reason.

#### Scenario: Portable Python test suite passes on Windows
- **WHEN** the backend-free test suite executes on `windows-latest`
- **THEN** all cross-platform portable tests pass with zero encoding, path-separator, or file-locking failures, and only explicitly marked POSIX-only tests are skipped
