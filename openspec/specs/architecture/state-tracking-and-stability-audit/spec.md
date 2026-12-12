# State Tracking And Stability Audit Specification

## Purpose

Establishes Stage 3 verification for Gorgon's recurrent mixers, providing pure-NumPy synthetic state-tracking probes (Parity, Modular Arithmetic, $S_5$) with $2\times\text{–}4\times$ length extrapolation, a $1\times \to 16\times$ recurrent state-norm $\|S_t\|_F$ boundedness audit, an fp64-reference scalar numerical stability audit with overflow-safe GDN-2 L2 normalization, and a unified CLI driver recording `mamba2` vs. `gdn2` results.

## Requirements

### Requirement: Portable synthetic state-tracking probes with length extrapolation
The evaluation suite MUST provide pure-NumPy, backend-free generators and evaluators for Parity ($\mathbb{Z}_2$), Modular Arithmetic ($\mathbb{Z}_m$, configurable modulus $m \ge 2$), and $S_5$ Permutation Composition (120-element symmetric group) supporting configurable training sequence lengths and $2\times\text{–}4\times$ length-extrapolation evaluation lengths under a masked next-token `(inputs, targets, mask)` contract.

#### Scenario: State-tracking probe generators emit mathematically exact targets and masks
- **WHEN** batches are generated for `parity`, `mod_arith`, and `s5` at both training and extrapolated sequence lengths
- **THEN** token IDs stay within each task's vocabulary range, running targets equal the exact cumulative group product at every step, masks align with supervised positions, and no hardware backend library is imported

#### Scenario: Evaluator reports accuracy metrics and rejects vacuous masks
- **WHEN** logits are evaluated against targets and supervision masks
- **THEN** the evaluator returns token accuracy, final-position accuracy, and exact-sequence accuracy, and returns `NaN` rather than a false `1.0` when zero positions are supervised

### Requirement: Long-context recurrent state-norm boundedness audit
A portable conformance harness MUST measure per-layer recurrent state Frobenius norms $\|S_t\|_F$ across both Mamba-2 and Option C GDN-2 layers over $1\times$ through $16\times$ training context lengths (via parallel prefill checkpoints and single-token step rollouts) and assert that all norms remain finite, bounded, and free of exponential blow-up.

#### Scenario: Mamba-2 and GDN-2 models stay bounded across 1x to 16x context lengths
- **WHEN** tiny `mamba2` and `gdn2` models process sequences up to $4\times\text{–}16\times$ their configured training `seq_len` on CPU torch or MLX
- **THEN** every recurrent layer's $\|S_t\|_F$ remains finite and within the configured upper bound and growth-ratio threshold, while attention and stateless MoE layers are skipped cleanly

#### Scenario: State-norm audit fails loudly on blow-up, non-finite norms, or empty trajectories
- **WHEN** the conformance checker is given an empty trajectory, a non-finite state norm, or a synthetically diverging trajectory exceeding the norm ceiling or growth-ratio limit
- **THEN** it raises an explicit assertion error naming the failing layer and length multiple

### Requirement: Scalar nonlinear numerical stability audit and GDN-2 L2-norm overflow guard
A portable numerical stability harness MUST audit `dt_bias` inverse-softplus, GDN-2 L2 query/key normalization (`q_t / ||q_t||_2`), and `RMSNorm` against fp64 references across normal, zero, subnormal, and extreme-magnitude inputs, and both CUDA and MLX GDN-2 implementations MUST guard L2 normalization against both zero-norm division and fp32 square overflow.

#### Scenario: Scalar audit detects cancellation/overflow defects and verifies stable implementations
- **WHEN** the fp64-reference scalar audit evaluates `dt_bias` inverse-softplus, GDN-2 L2 normalization, and `RMSNorm` across normal, zero, subnormal, and large-magnitude (`1e20`) inputs
- **THEN** it reports maximum ULP and relative error against fp64, confirms zero-norm and subnormal safety, and verifies that the hardened formulas eliminate `Inf`/`NaN` overflow without regressing normal-range accuracy

#### Scenario: Hardened GDN-2 L2 normalization prevents fp32 overflow while preserving backend parity
- **WHEN** GDN-2 L2 normalization is called on zero vectors, normal vectors, and extreme-magnitude vectors (`|q| = 1e20`) on both CUDA and MLX backends
- **THEN** zero vectors return exact zeros, extreme-magnitude vectors return finite unit vectors with zero `NaN`/`Inf`, normal-range outputs remain bit-identical for `max(|q|) <= 1.0`, and CUDA/MLX fp32 parity stays within `1e-4` relative tolerance

### Requirement: Reproducible CLI benchmark driver and recorded backbone comparison
A runnable CLI driver MUST compare `recurrent_mixer: "mamba2"` vs. `"gdn2"` across state-tracking synthetics (in-distribution and extrapolated lengths), $1\times \to 16\times$ recurrent state-norm audits, and scalar stability audits on CPU torch or MLX, emitting deterministic ASCII tables and optional JSON output, with measured comparison results recorded in project benchmark and roadmap documentation.

#### Scenario: CLI driver executes all audit modes and emits structured JSON
- **WHEN** `scripts/eval_state_tracking.py` runs with `--mode all` and `--json-out` on tiny configs
- **THEN** it completes state-tracking training/extrapolation, $1\times\text{–}16\times$ state-norm audits, and scalar stability checks for `mamba2` and `gdn2`, prints formatted comparison tables, and writes valid JSON containing all metrics

### Requirement: Portable seam isolation and CI execution
All newly added evaluation and conformance modules above `src/model/interface.py` MUST import only NumPy and the Python standard library, MUST be registered in the portable seam import guard, and the new test suite MUST run in both the backend-free `portable` CI job and the CPU-torch `cuda-cpu` CI job.

#### Scenario: Seam guard and CI jobs exercise portable and backend tests
- **WHEN** `tests/test_import_guard.py` and the `portable` and `cuda-cpu` CI jobs execute
- **THEN** importing the new portable modules introduces zero `torch`, `mlx`, or `bitsandbytes` entries into `sys.modules`, and all portable and CPU-torch tests in `tests/test_state_tracking.py` run without being silently skipped
