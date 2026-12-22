# Spec Delta

## ADDED Requirements

### Requirement: Pre-cloud 0.1.0 SkyPilot spot recipe defaults
The SkyPilot Managed Jobs spot pretraining recipe MUST target `config/gorgon-0.1.0.yaml`, support the pre-baked CUDA image for `< 90s` spot cold starts, cache R2 shards strictly in ephemeral local NVMe (`/tmp/gorgon-cache`), default to a 15–20 minute atomic R2 checkpoint cadence, and install an in-pod `EXIT` trap for final R2 flush and teardown.

#### Scenario: SkyPilot spot recipe dry-run validation for 0.1.0
- **WHEN** the SkyPilot spot pretraining YAML is inspected or validated with `sky jobs launch --dryrun`
- **THEN** it references `config/gorgon-0.1.0.yaml`, `/tmp/gorgon-cache`, 15–20 minute checkpoint cadence, pre-baked image configuration, and an in-pod `EXIT` trap with zero hardcoded secrets
