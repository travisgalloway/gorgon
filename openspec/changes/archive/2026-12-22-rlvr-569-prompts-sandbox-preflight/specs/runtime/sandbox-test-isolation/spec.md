# Spec Delta

## ADDED Requirements

### Requirement: Stratified Sandbox Verifier Pre-Flight and Container Image Availability Check
The sandbox verifier pre-flight engine SHALL deterministically draw a stratified sample across `(source, language)` buckets (covering TypeScript, Rust, Python, and Bash/CLI when present) and verify Docker/Podman container image availability for `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, `commit0`, `ultraterminal`, and `swe_smith_env` prior to Stage 4 RLVR rollouts.

#### Scenario: Stratified sampler covers every source and language stratum deterministically
- **WHEN** the pre-flight sampler is invoked with a fixed seed over multi-source records spanning TypeScript, Rust, Python, and Bash/CLI
- **THEN** it MUST select up to `sample_per_stratum` deterministic tasks from every `(source, language)` bucket present in the input and produce identical sample ordering across repeated runs with the same seed

#### Scenario: Missing or unavailable container image is detected and quarantined
- **WHEN** the container image availability probe inspects a sampled task whose configured Docker/Podman image is absent (and auto-pull is disabled or fails)
- **THEN** the pre-flight engine MUST classify the task as `image_missing` and record it in the quarantine log without crashing the remaining pre-flight checks

### Requirement: Automated Read-Only Test-Mount Probe and Flaky Harness Quarantine
The sandbox verifier pre-flight engine SHALL verify read-only `/tests:ro` mount enforcement and run repeated isolated baseline health checks inside Docker/Podman sandboxes (`--network none`, `--cap-drop ALL`, bounded CPU/memory/PIDs/timeout) to detect and quarantine read-only mount violations, timeouts, harness crashes, and non-deterministic flaky tests before Stage 4 GSPO RLVR rollouts.

#### Scenario: Read-only test mount enforcement probe verifies tamper resistance
- **WHEN** the pre-flight engine probes a container image with a disjoint host workspace (`:rw`) and host test-harness directory (`:ro` at `/tests`)
- **THEN** it MUST confirm that writing to `/tests` inside the container fails while `/workspace` remains writable, and MUST quarantine any task whose container fails read-only `/tests` isolation as `ro_mount_violation`

#### Scenario: Brittle, timing-out, or flaky test harnesses are quarantined with structured diagnostics
- **WHEN** repeated baseline health checks (`repeat_runs >= 2`) observe inconsistent exit codes across runs, a command timeout, or a harness runtime crash (such as brittle `SWE-Gym` or `UltraTerminal` harnesses)
- **THEN** the pre-flight engine MUST classify the task as `flaky_nondeterministic`, `harness_timeout`, or `harness_crash`, emit a structured quarantine record containing task ID, source, language, image, reason, and diagnostic summary, and mark healthy deterministic tasks as verified
