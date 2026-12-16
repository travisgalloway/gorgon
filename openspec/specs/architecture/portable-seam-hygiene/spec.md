# portable-seam-hygiene Specification

## Purpose

Maintains Gorgon's single hardware seam invariant, acyclic Python package imports, and benchmark-backed retention of optional hardware-specific kernels.

## Requirements

### Requirement: Acyclic verifier package imports
Importing the RLVR verifier package and any of its domain submodules MUST succeed cleanly in any order without circular import errors or runtime `__path__` mutation hacks.

#### Scenario: Importing a domain verifier submodule directly
- **WHEN** a caller imports any individual verifier submodule before importing the top-level verifier package
- **THEN** the import succeeds without circular import errors and exposes its public verifier interface

### Requirement: Complete portable import-guard coverage
Every portable Python module above the hardware seam — including the execution sandbox and all verifier submodules — MUST be registered in the automated import-guard test suite and MUST import with zero `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` modules loaded.

#### Scenario: Running the portable import guard without hardware libraries
- **WHEN** the portable import-guard suite executes in an environment without `mlx` or `torch`
- **THEN** every registered portable module (including sandbox and verifier submodules) imports cleanly without loading any backend library

#### Scenario: Portable import guard blocks FLA and Triton above the seam
- **WHEN** the portable import-guard suite executes in a fresh Python subprocess importing all registered portable modules
- **THEN** `fla`, `triton`, `mlx`, `torch`, and `bitsandbytes` are all listed as forbidden roots and remain absent from `sys.modules`

### Requirement: Benchmark-backed retention for optional fused Metal kernels
An optional fused Metal kernel MUST have a recorded Apple Silicon throughput or prefill-latency measurement demonstrating a net gain over the standard MLX path, or it MUST be removed from the codebase.

#### Scenario: Recording Apple Silicon benchmark results for the fused Metal kernel
- **WHEN** the fused Metal kernel benchmark is executed on Apple Silicon against the standard MLX path
- **THEN** the measured throughput and latency comparison is recorded in the benchmark ledger, and the kernel is retained only if it shows a measurable win

### Requirement: Strict RLVR-Only Isolation for `src/lsp/`
The `src/lsp/` package SHALL remain strictly isolated to Python/Linux RLVR verification and offline evaluation; live user-facing inference modules (`src/serve/*`), agent modules (`src/agent/*`), runtime sandbox modules (`src/runtime/*`), and the Rust harness MUST NOT import `src/lsp/`.

#### Scenario: Importing serving, agent, and runtime modules never loads `src.lsp`
- **WHEN** the automated import-guard test suite imports all registered `src.serve.*`, `src.agent.*`, and `src.runtime.*` modules in a fresh Python interpreter subprocess
- **THEN** `src.lsp` and all `src.lsp.*` submodules remain completely absent from `sys.modules`

#### Scenario: New RLVR process-reward modules pass the hardware seam guard
- **WHEN** `tests/test_import_guard.py` executes with `src.lsp.process_reward` and `src.lsp.cli_diagnostics` registered in `PORTABLE_MODULES`
- **THEN** both modules import cleanly in a fresh subprocess with zero `mlx`, `torch`, or `bitsandbytes` modules loaded
