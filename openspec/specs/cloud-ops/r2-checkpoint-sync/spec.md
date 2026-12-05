# r2-checkpoint-sync Specification

## Purpose

Guarantees atomic publication ordering when synchronizing training checkpoint directories to remote object storage (Cloudflare R2) so interrupted uploads never leave a pointer to incomplete checkpoint files.

## Requirements

### Requirement: Checkpoint payloads upload before pointer publication
When uploading a checkpoint directory containing both payload files (such as checkpoint slot archives, weight files, and optimizer state) and a pointer or commit file (`LATEST`), the synchronizer MUST complete uploading all non-pointer payload files before uploading the pointer file.

#### Scenario: Normal checkpoint directory upload
- **WHEN** a checkpoint directory containing slot payload files and a `LATEST` pointer file is synchronized to remote object storage
- **THEN** every slot payload file finishes uploading before the `LATEST` pointer file upload begins

#### Scenario: Upload failure mid-sync
- **WHEN** any payload file upload fails or raises an error during synchronization
- **THEN** the `LATEST` pointer file MUST NOT be uploaded and the sync operation fails with a non-zero error

### Requirement: Deterministic non-pointer ordering
The synchronizer SHALL upload all non-pointer payload files in deterministic sorted order while deferring all pointer/commit files (`LATEST`) to the final upload phase.

#### Scenario: Mixed ASCII names where LATEST sorts before slot files
- **WHEN** a directory contains files whose lexicographical names sort after `LATEST` (for example `slot-a/weights.safetensors` and `slot-b/state.bin`)
- **THEN** `slot-a/weights.safetensors` and `slot-b/state.bin` are uploaded before `LATEST`
