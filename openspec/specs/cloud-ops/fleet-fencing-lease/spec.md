# cloud-ops/fleet-fencing-lease Specification

## Purpose

Coordinate single-writer ownership over remote R2 checkpoint prefixes via a monotonic `fencing_token` lease (`lease.json`) above the hardware seam so partitioned or zombie GPU hosts can never clobber newer training progress.

## Requirements

### Requirement: Single-writer R2 fencing lease lifecycle
The fleet lease manager SHALL coordinate single-writer ownership over a remote checkpoint prefix using `lease.json` (`owner_id`, `host_id`, `expires_at`, monotonic `fencing_token`). Acquisition MUST increment `fencing_token` when unowned or expired, and MUST fail fast while another owner holds an unexpired lease.

#### Scenario: First writer acquires an unowned lease
- **WHEN** a host acquires a lease against a remote checkpoint prefix with no existing `lease.json`
- **THEN** `lease.json` is written with `owner_id`, `host_id`, `expires_at` in the future, and `fencing_token == 1`

#### Scenario: Active unexpired lease blocks a competing writer
- **WHEN** host B attempts to acquire a lease while host A holds an unexpired `lease.json`
- **THEN** acquisition raises a lease-conflict error and leaves host A's `lease.json` and `fencing_token` unchanged

#### Scenario: New writer takes over an expired lease with a higher fencing token
- **WHEN** host A's lease has passed `expires_at` and host B acquires the lease
- **THEN** `lease.json` is updated with host B's `owner_id` and `host_id`, a fresh `expires_at`, and `fencing_token == previous_fencing_token + 1`

#### Scenario: Active owner renews its lease without changing fencing token
- **WHEN** the active lease owner renews its lease before `expires_at` while still matching `owner_id` and `fencing_token`
- **THEN** `expires_at` is extended and `fencing_token` remains unchanged

### Requirement: Fencing token verification before pointer publication
Before flipping `COMMIT_LATEST` for a remote checkpoint prefix, the publisher MUST re-read `lease.json` from remote storage and verify that both `owner_id` and `fencing_token` match the active writer's lease and that the lease has not been superseded by a higher `fencing_token`. If verification fails, the publisher MUST abort without modifying `COMMIT_LATEST`.

#### Scenario: Partitioned zombie host with stale fencing token is rejected
- **WHEN** host A holds `fencing_token == 1`, loses connectivity until its lease expires, host B acquires `fencing_token == 2` and publishes a newer commit, and host A later attempts to flip `COMMIT_LATEST`
- **THEN** fencing verification rejects host A's stale token with a fencing error and `COMMIT_LATEST` continues pointing to host B's commit

#### Scenario: Valid fencing token permits COMMIT_LATEST publication
- **WHEN** the active lease holder finishes uploading and verifying all commit manifest objects and passes fencing verification against remote `lease.json`
- **THEN** `COMMIT_LATEST` is atomically updated to the new commit identifier

### Requirement: Hardware-seam isolation for fleet lease modules
The fleet lease package (`src.ops.fleet` and `src.ops.fleet.lease`) MUST reside above the hardware seam with zero imports of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton`, and MUST be registered in the repository's portable import guard.

#### Scenario: Importing fleet lease modules in a fresh interpreter leaks no backend libraries
- **WHEN** `src.ops.fleet` and `src.ops.fleet.lease` are imported in a clean Python subprocess
- **THEN** none of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` appear in `sys.modules`
