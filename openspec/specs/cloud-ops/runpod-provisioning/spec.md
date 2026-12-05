# runpod-provisioning Specification

## Purpose

Ensures cloud GPU pod provisioning via RunPod is idempotent on retries and immune to GraphQL query injection from caller-supplied CLI parameters.

## Requirements

### Requirement: Idempotent pod launch on retry
Before provisioning a new billable GPU pod, the launcher MUST query existing pods and reuse or report any active pod matching the requested pod name instead of creating a duplicate pod.

#### Scenario: Retrying launch after a client timeout
- **WHEN** a launch command is invoked with a pod name that already exists as an active pod in the account
- **THEN** the launcher MUST NOT call pod creation again and MUST return the existing pod identifier and status

#### Scenario: Launching a brand-new pod name
- **WHEN** a launch command is invoked with a pod name that does not match any active pod
- **THEN** the launcher creates exactly one pod with that name and returns its identifier

### Requirement: Parameterized GraphQL mutations
All GraphQL requests issued by the cloud pod client MUST transmit user-supplied values (including pod identifiers, pod names, container images, GPU types, cloud types, ports, and environment variables) via structured GraphQL variables rather than string interpolation into the query document.

#### Scenario: Input containing quotes or GraphQL control characters
- **WHEN** a caller supplies a pod name or environment variable value containing quotes, newlines, or braces
- **THEN** the request serializes those values safely inside the JSON `variables` payload without altering the GraphQL query syntax
