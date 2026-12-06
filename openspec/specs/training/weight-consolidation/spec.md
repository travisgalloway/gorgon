# weight-consolidation Specification

## Purpose

Defines the post-training checkpoint consolidation workflow that converts distributed or slot-based checkpoints into canonical standalone portable weights with strict architecture conformance checks, cross-backend load verification, and optional remote publication.

## Requirements

### Requirement: Canonical weight consolidation with complete sidecar and manifest
The consolidation workflow MUST resolve the latest committed checkpoint from a `CheckpointStore` root, a direct `.safetensors` path, or a remote R2 URI, write a canonical `weights.safetensors` alongside its complete `weights.safetensors.config.json` sidecar, and emit a `consolidation_manifest.json` containing SHA-256 digests, tensor count, parameter count, and source metadata.

#### Scenario: Consolidating from a double-buffered CheckpointStore
- **WHEN** consolidation is invoked on a `CheckpointStore` directory containing `LATEST` pointing to `slot-b`
- **THEN** it reads `slot-b/weights.safetensors` and its config sidecar, writes canonical `weights.safetensors` and `weights.safetensors.config.json` to the output directory, and records valid SHA-256 digests in `consolidation_manifest.json`

#### Scenario: Missing committed checkpoint fails fast
- **WHEN** consolidation is invoked on a directory with no `LATEST` pointer and no `weights.safetensors` file
- **THEN** consolidation fails with a clear `FileNotFoundError` or `RuntimeError`

### Requirement: Strict architecture weight-key conformance verification
Before publishing or declaring consolidation complete, the verifier MUST validate that the consolidated weight dictionary matches the expected tensor key set and shapes of the target `MambaConfig` with zero missing, unexpected, or mis-shaped keys.

#### Scenario: Missing or mis-shaped tensor fails consolidation
- **WHEN** a source checkpoint is missing a required weight tensor or has a shape mismatch against its `MambaConfig`
- **THEN** consolidation aborts with a `ValueError` listing the missing, unexpected, or mis-shaped keys and does not publish to R2

### Requirement: Cross-backend loadability verification and optional R2 publication
The consolidation workflow MUST support verifying that the consolidated `weights.safetensors` loads cleanly into every available local runtime backend (PyTorch CPU/CUDA and MLX) and produces finite forward-pass logits, and MUST support publishing the verified output directory to a target R2 URI with atomic pointer ordering.

#### Scenario: Verified weights load cleanly across available backends
- **WHEN** consolidation runs with backend verification enabled on a host with PyTorch and/or MLX installed
- **THEN** each available backend instantiates the model from the consolidated config sidecar, loads `weights.safetensors` strictly, runs a smoke forward pass producing finite logits, and records the verified backends in `consolidation_manifest.json`

#### Scenario: Publishing verified baseline to remote storage
- **WHEN** consolidation succeeds with `--publish-uri` specified
- **THEN** the consolidated output directory is uploaded to the remote URI with `consolidation_manifest.json` published after `weights.safetensors`
