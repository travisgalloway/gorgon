# skypilot-spot-failover Specification

## Purpose

Defines Gorgon's optional declarative SkyPilot Managed Jobs recipe for automated spot-GPU failover against Cloudflare R2, secret hygiene requirements, and coexistence with the thin RunPod GraphQL launcher.

## Requirements

### Requirement: Declarative SkyPilot Managed Jobs spot failover recipe
The repository MUST provide an optional SkyPilot Managed Jobs YAML recipe for spot-GPU distributed pretraining that configures spot provisioning with automatic failover recovery, stateless Cloudflare R2 shard streaming and checkpoint synchronization, local-first Trackio metrics snapshotting, and environment-injected credentials with zero hardcoded secrets.

#### Scenario: SkyPilot YAML recipe satisfies Managed Jobs schema contract
- **WHEN** the SkyPilot recipe YAML is parsed and validated
- **THEN** it defines `name`, `resources` with `use_spot: true` and `accelerators`, `num_nodes`, `envs` declaring required non-secret placeholders/defaults, `setup`, and `run` sections
- **AND** its `run` command invokes `torchrun` with `scripts/train_dist.py`, `--stream-r2-shards`, `--r2-ckpt-uri`, and `--tracker trackio`
- **AND** it contains zero hardcoded secret values (such as live AWS/R2 keys or API tokens)

#### Scenario: Spot failover preserves stateless R2 resume contract
- **WHEN** a spot instance provisioned by the SkyPilot recipe is preempted and relaunched on a fresh host
- **THEN** the recipe's `run` command automatically boots against the same `--r2-ckpt-uri` and `--data-uri` without requiring a region-locked persistent network volume

### Requirement: Coexistence with manual RunPod GraphQL launcher and runbook documentation
The cloud infrastructure runbook MUST document how to dry-run (`sky jobs launch --dryrun` / `sky launch --dryrun`), launch, monitor, and cancel SkyPilot Managed Jobs spot runs against Cloudflare R2, while explicitly retaining `scripts/cloud_pod.py` as the supported thin RunPod launcher for manual on-demand runs.

#### Scenario: Runbook documents both SkyPilot spot failover and RunPod manual workflows
- **WHEN** an operator consults `docs/infrastructure.md` for spot-GPU failover
- **THEN** the runbook provides exact commands for validating the SkyPilot recipe with `--dryrun`, injecting R2 secrets via environment variables, launching a managed spot job, and choosing between SkyPilot spot failover and `scripts/cloud_pod.py` on-demand pods

### Requirement: Pre-cloud 0.1.0 SkyPilot spot recipe defaults
The SkyPilot Managed Jobs spot pretraining recipe MUST target `config/gorgon-0.1.0.yaml`, support the pre-baked CUDA image for `< 90s` spot cold starts, cache R2 shards strictly in ephemeral local NVMe (`/tmp/gorgon-cache`), default to a 15–20 minute atomic R2 checkpoint cadence, and install an in-pod `EXIT` trap for final R2 flush and teardown.

#### Scenario: SkyPilot spot recipe dry-run validation for 0.1.0
- **WHEN** the SkyPilot spot pretraining YAML is inspected or validated with `sky jobs launch --dryrun`
- **THEN** it references `config/gorgon-0.1.0.yaml`, `/tmp/gorgon-cache`, 15–20 minute checkpoint cadence, pre-baked image configuration, and an in-pod `EXIT` trap with zero hardcoded secrets
