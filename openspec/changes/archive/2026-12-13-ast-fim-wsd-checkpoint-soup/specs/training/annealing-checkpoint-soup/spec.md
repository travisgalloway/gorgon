# annealing-checkpoint-soup Specification

## Purpose

Defines portable `safetensors` weight averaging above the hardware seam for 2–3x OLMo-2 annealing checkpoint souping (arXiv:2501.00656), with strict validation, provenance manifest emission, and finite validation-loss verification.

## ADDED Requirements

### Requirement: Portable safetensors checkpoint averaging above the hardware seam
The checkpoint-souping utility SHALL average two or more `.safetensors` checkpoints (or `CheckpointStore` roots) using pure `numpy` and `safetensors` with zero `torch` or `mlx` imports at module load, accumulating floating-point tensors in `fp32` and casting back to each tensor's original dtype.

#### Scenario: Uniform and custom-weighted averaging match exact fp32 arithmetic
- **WHEN** three checkpoints with identical keys, shapes, and dtypes are averaged uniformly or with positive weights summing to `1.0`
- **THEN** every output tensor MUST match the exact fp32 weighted mean cast to the original dtype, and the output directory MUST contain `weights.safetensors`, `weights.safetensors.config.json`, and `soup_manifest.json` with valid SHA-256 digests

#### Scenario: Portable seam guard passes with checkpoint souping registered
- **WHEN** `tests/test_import_guard.py` imports `src.train.checkpoint_soup` in a fresh subprocess
- **THEN** neither `mlx`, `torch`, nor `bitsandbytes` may appear in `sys.modules`

### Requirement: Strict key, shape, dtype, finiteness, and weight validation
The checkpoint-souping utility MUST validate that at least two checkpoints are provided, all input checkpoints share identical tensor keys, shapes, and compatible configs, all tensors are finite, and custom weights are positive and normalized.

#### Scenario: Mismatched keys, shapes, or non-finite tensors abort cleanly
- **WHEN** souping is invoked with mismatched tensor keys, mismatched tensor shapes, fewer than two checkpoints, non-positive weights, or a NaN/Inf tensor
- **THEN** the utility MUST raise a descriptive `ValueError` and write no partial output checkpoint

### Requirement: Optional backend loadability and finite validation-loss verification
The checkpoint-souping utility and CLI SHALL support verifying that the souped `weights.safetensors` loads into an available backend and produces finite forward logits and finite validation loss on a token batch.

#### Scenario: Souped checkpoint passes finite val-loss verification
- **WHEN** souping runs on two or more valid model checkpoints with validation-loss verification enabled on a fixture token batch
- **THEN** the souped model MUST load strictly, compute a finite scalar validation loss, and record the verified loss and backend in `soup_manifest.json`
