# portable-seam-hygiene Delta Specification

## MODIFIED Requirements

### Requirement: Complete portable import-guard coverage
Every portable Python module above the hardware seam — including the execution sandbox and all verifier submodules — MUST be registered in the automated import-guard test suite and MUST import with zero `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` modules loaded.

#### Scenario: Running the portable import guard without hardware libraries
- **WHEN** the portable import-guard suite executes in an environment without `mlx` or `torch`
- **THEN** every registered portable module (including sandbox and verifier submodules) imports cleanly without loading any backend library

#### Scenario: Portable import guard blocks FLA and Triton above the seam
- **WHEN** the portable import-guard suite executes in a fresh Python subprocess importing all registered portable modules
- **THEN** `fla`, `triton`, `mlx`, `torch`, and `bitsandbytes` are all listed as forbidden roots and remain absent from `sys.modules`
