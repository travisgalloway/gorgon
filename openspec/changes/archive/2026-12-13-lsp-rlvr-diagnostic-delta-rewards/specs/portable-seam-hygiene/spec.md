## ADDED Requirements

### Requirement: Strict RLVR-Only Isolation for `src/lsp/`
The `src/lsp/` package SHALL remain strictly isolated to Python/Linux RLVR verification and offline evaluation; live user-facing inference modules (`src/serve/*`), agent modules (`src/agent/*`), runtime sandbox modules (`src/runtime/*`), and the Rust harness MUST NOT import `src/lsp/`.

#### Scenario: Importing serving, agent, and runtime modules never loads `src.lsp`
- **WHEN** the automated import-guard test suite imports all registered `src.serve.*`, `src.agent.*`, and `src.runtime.*` modules in a fresh Python interpreter subprocess
- **THEN** `src.lsp` and all `src.lsp.*` submodules remain completely absent from `sys.modules`

#### Scenario: New RLVR process-reward modules pass the hardware seam guard
- **WHEN** `tests/test_import_guard.py` executes with `src.lsp.process_reward` and `src.lsp.cli_diagnostics` registered in `PORTABLE_MODULES`
- **THEN** both modules import cleanly in a fresh subprocess with zero `mlx`, `torch`, or `bitsandbytes` modules loaded
