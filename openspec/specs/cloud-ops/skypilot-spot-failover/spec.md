# skypilot-spot-failover Specification

## Purpose

Defines Gorgon's optional declarative SkyPilot Managed Jobs recipe for automated spot-GPU failover against Cloudflare R2, secret hygiene requirements, and coexistence with the thin RunPod GraphQL launcher.

## Requirements

### Requirement: Declarative SkyPilot Managed Jobs spot failover recipe
The repository MUST provide an optional SkyPilot Managed Jobs YAML recipe for distributed pretraining configuring `FAILOVER` recovery, stateless R2 shard streaming, Trackio snapshotting, and zero hardcoded secrets. When `cloud: runpod`, the recipe MUST set `use_spot: false` while documenting `--use-spot --cloud any` for spot-capable clouds.

#### Scenario: SkyPilot YAML recipe satisfies Managed Jobs schema contract
- **WHEN** the SkyPilot recipe YAML is parsed and validated
- **THEN** it defines `name`, `resources` with `accelerators`, `use_spot: false` when `cloud: runpod` (or boolean `use_spot` on spot-capable clouds), `num_nodes`, `envs` declaring required non-secret placeholders/defaults, `setup`, and `run` sections
- **AND** its `run` command invokes `torchrun` with `scripts/train_dist.py`, `--stream-r2-shards`, `--r2-ckpt-uri`, and `--tracker trackio`
- **AND** it contains zero hardcoded secret values (such as live AWS/R2 keys or API tokens)

#### Scenario: Spot failover preserves stateless R2 resume contract
- **WHEN** a preempted or failed instance provisioned by the SkyPilot recipe is relaunched on a fresh host
- **THEN** the recipe's `run` command automatically boots against the same `--r2-ckpt-uri` and `--data-uri` without requiring a region-locked persistent network volume

### Requirement: Coexistence with manual RunPod GraphQL launcher and runbook documentation
The cloud infrastructure runbook MUST document how to dry-run (`sky launch --dryrun`), launch, monitor, and cancel SkyPilot Managed Jobs runs against Cloudflare R2, while explicitly retaining `scripts/cloud_pod.py` (including `prices` and `--cloud-type COMMUNITY`) as the supported thin RunPod launcher for manual Community and Secure Cloud runs.

#### Scenario: Runbook documents both SkyPilot spot failover and RunPod manual workflows
- **WHEN** an operator consults `docs/infrastructure.md` for cloud GPU pretraining
- **THEN** the runbook provides exact commands for checking live RunPod prices (`scripts/cloud_pod.py prices`), validating the SkyPilot recipe with `sky launch --dryrun`, injecting R2 secrets via environment variables, and launching on RunPod Community Cloud or SkyPilot

### Requirement: Pre-cloud 0.1.0 SkyPilot spot recipe defaults
The SkyPilot Managed Jobs pretraining recipe MUST target `config/gorgon-0.1.0.yaml`, support the pre-baked CUDA image for `< 90s` cold starts, cache R2 shards strictly in ephemeral local NVMe (`/tmp/gorgon-cache`), default to a 15–20 minute atomic R2 checkpoint cadence, and install an in-pod `EXIT` trap for final R2 flush and teardown.

#### Scenario: SkyPilot spot recipe dry-run validation for 0.1.0
- **WHEN** the SkyPilot pretraining YAML is inspected or validated with `sky launch --dryrun -y`
- **THEN** it resolves cleanly against RunPod's catalog and references `config/gorgon-0.1.0.yaml`, `/tmp/gorgon-cache`, 15–20 minute checkpoint cadence, pre-baked image configuration, and an in-pod `EXIT` trap with zero hardcoded secrets
