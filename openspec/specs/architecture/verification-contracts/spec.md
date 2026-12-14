# Verification Contracts Specification

## Purpose

Hardens Gorgon's verification contracts across configuration validation, unaligned `seg_ids` and tail-length document boundary isolation, cross-backend Engram `uint64` prime hashing wraparound parity, portable `jaxtyping`/`beartype` `ModelInterface` shape/dtype contracts, and a single shared JSON parity tolerance contract consumed by both Python and Swift.

## Requirements

### Requirement: Complete architecture configuration bounds validation
Model configuration validation MUST reject invalid dimension, vocabulary, sequence-length, discretization-range, and type combinations with a `ValueError`, while accepting all valid single-backend and hybrid architecture configurations.

#### Scenario: Rejecting non-positive core dimensions and boolean integers
- **WHEN** a configuration specifies `vocab_size <= 0`, `seq_len <= 0`, `expand <= 0`, `dt_rank <= 0` (when not `"auto"`), or passes a boolean value for an integer dimension field
- **THEN** configuration validation raises `ValueError` describing the violated bound

#### Scenario: Enforcing dt initialization ordering and finiteness
- **WHEN** a configuration specifies non-positive, non-finite, or misordered `dt_init_floor`, `dt_min`, or `dt_max` values violating `0 < dt_init_floor <= dt_min <= dt_max`
- **THEN** configuration validation raises `ValueError`

#### Scenario: Property-based fuzzing of valid and invalid configuration spaces
- **WHEN** property-based tests generate valid configurations across Mamba-2, GDN-2, hybrid attention, MLA, GQA, MoE, Engram, and MTP toggles alongside invalid mutations of those configurations
- **THEN** every valid configuration passes validation with positive total and active parameter counts (`active <= total`), every invalid mutation raises `ValueError`, and every checked-in YAML configuration file validates cleanly

### Requirement: Unaligned segment-ID and tail-length document boundary isolation
Packed multi-document forward passes carrying `seg_ids` MUST produce logits matching each document's standalone forward pass within fp32 conformance tolerance (`rtol=1e-4, atol=1e-5`) even when total sequence length is not divisible by `chunk_size` (`L % chunk_size != 0`) or when document boundaries fall mid-chunk, across both Mamba-2 and Option C GDN-2 backbones on both CUDA and MLX backends.

#### Scenario: Packed multi-document sequence with unpadded tail length
- **WHEN** multiple documents are packed with `seg_ids` such that total sequence length `L` satisfies `L % chunk_size != 0` and evaluated on Mamba-2 or GDN-2 on CUDA or MLX
- **THEN** every document's output logit slice matches its standalone forward pass within `rtol=1e-4, atol=1e-5`

#### Scenario: Packed multi-document sequence with mid-chunk unaligned boundaries
- **WHEN** property-based tests generate arbitrary multi-document sequences whose boundaries occur at non-multiples of `chunk_size` (including multiple documents within a single chunk) and evaluate them on Mamba-2 or GDN-2 on CUDA or MLX
- **THEN** no recurrent SSM, conv, attention, or Engram state leaks across document boundaries, and every document's output logits match its standalone forward pass within `rtol=1e-4, atol=1e-5`

### Requirement: Cross-backend Engram uint64 prime hashing wraparound parity
Engram multi-head N-gram prime hashing MUST produce bit-identical table indices across the portable NumPy reference, PyTorch (CUDA/CPU `int64` split-word modulo), and MLX (`uint64`) implementations across the full 64-bit unsigned arithmetic range, including wraparound near $2^{63} - 1$, $2^{63}$, and $2^{64} - 1$.

#### Scenario: Unsigned 64-bit modular arithmetic near wraparound boundaries
- **WHEN** property-based tests evaluate unsigned 64-bit modular reduction with values near $0$, $2^{63}-1$, $2^{63}$, and $2^{64}-1$ across prime table sizes in $[2, 2^{31}-1]$
- **THEN** the portable NumPy implementation, the PyTorch signed-int64 split-word reduction, and native MLX `uint64` modulo return bit-identical indices

#### Scenario: End-to-end Engram sequence and step index parity with large token IDs
- **WHEN** property-based tests generate batches with large token IDs (up to `uint32` ceilings), short sequences (`L < max_order`), and arbitrary `seg_ids` / `reset_mask` patterns
- **THEN** NumPy, PyTorch, and MLX compute bit-identical Engram table indices for both parallel sequence and single-step recurrence paths

### Requirement: Portable shape and dtype contracts at the model interface boundary
Core model interface methods (`forward`, `step`, `prefill`, `forward_hidden`) MUST enforce lightweight runtime shape and dtype contracts uniformly across NumPy, PyTorch, and MLX array inputs and outputs without importing any hardware backend library above the portable seam.

#### Scenario: Valid backend and NumPy arrays satisfy interface contracts
- **WHEN** callers invoke `forward`, `step`, `prefill`, or `forward_hidden` with valid integer token arrays (and optional integer `seg_ids` matching `(batch, seq_len)`) on either CUDA or MLX
- **THEN** the boundary contract validates input and output ranks, shared symbolic dimensions (`batch`, `seq_len`, `vocab_size`, `d_model`), and integer/floating dtype categories without error

#### Scenario: Malformed rank, shape mismatch, or wrong dtype is rejected at the seam
- **WHEN** a caller passes a floating-point token batch, a 1D or 3D `token_batch` to `forward`/`prefill`, a `seg_ids` array whose shape disagrees with `token_batch`, or a non-1D token array to `step`
- **THEN** the model interface boundary raises a contract violation (`TypeError` or `ValueError`) before executing backend compute

#### Scenario: Seam import guard remains clean with runtime contracts active
- **WHEN** the portable import guard executes in a fresh Python interpreter without `mlx` or `torch`
- **THEN** all portable modules (including the model interface and contract definitions) import cleanly with zero backend modules loaded

### Requirement: Single shared Python and Swift parity tolerance contract
Numerical parity tolerance constants (`PARITY_TOLERANCES`, `LOWP_MEAN_KL_MAX`, `LOWP_TOP1_MIN`, and `QUANT_THRESHOLDS`) MUST be defined in a single checked-in JSON contract consumed by both Python conformance modules and the Swift parity runner, and verified in CI against drift.

#### Scenario: Python and Swift runners load tolerances from the shared contract
- **WHEN** Python conformance modules or the Swift `gorgon-parity` runner initialize
- **THEN** both decode the exact same elementwise `(rtol, atol)`, low-precision mean-KL/top-1 thresholds, and quantization thresholds from the shared JSON contract file

#### Scenario: Missing or malformed shared tolerance contract fails loudly
- **WHEN** the shared tolerance contract file is absent or malformed at runtime
- **THEN** both Python and Swift fail loudly with an explicit error rather than falling back to hardcoded tolerance defaults

#### Scenario: Portable CI verifies Python and Swift alignment with the shared contract
- **WHEN** the portable Linux CI test suite runs without Swift or MLX installed
- **THEN** automated contract tests verify that Python constants match the shared JSON contract bit-for-bit and that the Swift parity runner loads the shared contract rather than duplicating hardcoded tolerance tables
