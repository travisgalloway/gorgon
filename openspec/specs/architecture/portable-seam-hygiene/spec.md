# portable-seam-hygiene Specification

## Purpose

Maintains Monica's single hardware seam invariant, acyclic Python package imports, and benchmark-backed retention of optional hardware-specific kernels.

## Requirements

### Requirement: Acyclic verifier package imports
Importing the RLVR verifier package and any of its domain submodules MUST succeed cleanly in any order without circular import errors or runtime `__path__` mutation hacks.

#### Scenario: Importing a domain verifier submodule directly
- **WHEN** a caller imports any individual verifier submodule before importing the top-level verifier package
- **THEN** the import succeeds without circular import errors and exposes its public verifier interface

### Requirement: Complete portable import-guard coverage
Every portable Python module above the hardware seam — including the execution sandbox and all verifier submodules — MUST be registered in the automated import-guard test suite and MUST import with zero `mlx` or `torch` modules loaded.

#### Scenario: Running the portable import guard without hardware libraries
- **WHEN** the portable import-guard suite executes in an environment without `mlx` or `torch`
- **THEN** every registered portable module (including sandbox and verifier submodules) imports cleanly without loading any backend library

### Requirement: Benchmark-backed retention for optional fused Metal kernels
An optional fused Metal kernel MUST have a recorded Apple Silicon throughput or prefill-latency measurement demonstrating a net gain over the standard MLX path, or it MUST be removed from the codebase.

#### Scenario: Recording Apple Silicon benchmark results for the fused Metal kernel
- **WHEN** the fused Metal kernel benchmark is executed on Apple Silicon against the standard MLX path
- **THEN** the measured throughput and latency comparison is recorded in the benchmark ledger, and the kernel is retained only if it shows a measurable win
