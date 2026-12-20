# Spec Delta

## Purpose

Define Gorgon's Stage 4 post-SFT ordering guard (`arXiv:2504.13837`), clean-license zero-external-data AZR proposer–solver self-play (`arXiv:2505.03335`) wired through isolated sandboxes, `AsyncVerifierQueue`, and GSPO/R3/DAPO, and on-policy token-level self-distillation (`SDPO` / `GKD`) with `pass@k` coverage and entropy-collapse telemetry across CUDA and MLX.

## Purpose

Clean-license Absolute Zero Reasoner (AZR) proposer-solver self-play RLVR and on-policy token-level SDPO/GKD self-distillation strictly post-SFT, wired onto read-only sandbox mounts, AsyncVerifierQueue, RLVR-only LSP verification, and GSPO/R3/DAPO.

## Requirements

### Requirement: Post-SFT Checkpoint Provenance Persistence
Portable checkpoints produced by SFT training SHALL record durable stage provenance metadata (`stage_meta`) in the checkpoint config sidecar without breaking config deserialization for downstream readers.

#### Scenario: SFT completion writes post-SFT provenance to checkpoint sidecar
- **WHEN** an SFT training run writes its canonical portable weights and config sidecar
- **THEN** the sidecar contains `stage_meta` with `stage: "sft"`, `sft_completed: true`, and positive `sft_steps`, while `load_config_sidecar` reconstructs the model configuration cleanly without warning about unknown fields

#### Scenario: Pretraining and quantization sidecars remain backward-compatible
- **WHEN** a pretraining or quantized checkpoint sidecar without `stage_meta` is loaded
- **THEN** stage provenance lookup returns `None` and existing config and quantization sidecar readers behave identically

### Requirement: Mandatory Post-SFT Ordering Guard for Stage 4 RLVR, AZR, and SDPO
Stage 4 RLVR, AZR self-play, and SDPO self-distillation entrypoints SHALL verify SFT completion provenance before initializing policy updates and MUST explicitly reject zero-SFT or pretraining-only checkpoints.

#### Scenario: Zero-SFT or pretraining checkpoint is explicitly rejected
- **WHEN** an AZR, SDPO, or post-SFT-guarded RLVR run is initialized with a checkpoint marked `stage: "pretrain"`, `sft_completed: false`, or missing SFT provenance
- **THEN** initialization raises a provenance error naming the checkpoint and refusing zero-SFT RLVR before any rollout or gradient step runs

#### Scenario: Verified post-SFT checkpoint is accepted
- **WHEN** an AZR, SDPO, or post-SFT-guarded RLVR run is initialized with a checkpoint whose provenance records `sft_completed: true` and `stage` in `{"sft", "rlvr", "azr", "sdpo", "dpo"}`
- **THEN** the guard succeeds and returns the parsed provenance record, and multi-turn enforcement additionally verifies `multi_turn: true` when requested

### Requirement: Clean-License AZR Proposer-Solver Task Generation
The AZR self-play engine SHALL generate and validate self-contained deduction, abduction, and induction coding tasks in Python and TypeScript using only self-play rollouts and minimal built-in clean-license primitives, rejecting external proprietary or Claude-generated data.

#### Scenario: Structured deduction, abduction, and induction tasks parse and validate cleanly
- **WHEN** the proposer emits a syntactically valid Python or TypeScript task for deduction, abduction, or induction
- **THEN** the task validator verifies determinism and sandbox executability before admitting the task to the bounded self-play buffer

#### Scenario: Proprietary or non-clean-license task provenance is rejected
- **WHEN** a task or buffer seed carries disallowed provenance markers (such as proprietary teacher or Claude-generated attribution) or fails self-verification
- **THEN** the task is rejected from the AZR buffer and never enters solver training batches

### Requirement: AZR Proposer Learnability Reward Shaping
Proposer rewards SHALL peak at intermediate solver pass rates ($0 < p < 1$), assign zero reward to trivial ($p = 1$) and impossible ($p = 0$) tasks, and assign a negative penalty to invalid or non-deterministic proposed tasks.

#### Scenario: Intermediate solver pass rate earns positive learnability reward
- **WHEN** a valid proposed task achieves empirical solver pass rate $0 < p < 1$ across $K \ge 2$ solver rollouts
- **THEN** the proposer reward is strictly positive and attains its maximum at the target intermediate pass rate (e.g., $p = 0.5$ under balanced shaping)

#### Scenario: Trivial, impossible, and invalid proposed tasks are penalized or zeroed
- **WHEN** a proposed task yields solver pass rate $p = 1.0$, $p = 0.0$, or fails syntax/determinism/sandbox validity checks
- **THEN** trivial ($p = 1.0$) and impossible ($p = 0.0$) tasks receive reward `0.0`, while invalid or non-deterministic tasks receive strictly negative penalty (`invalid_task_penalty < 0`)

### Requirement: Sandboxed Execution and AsyncVerifierQueue Wiring for AZR
AZR solver verification SHALL execute candidate code inside isolated sandboxes with disjoint read-only test harness mounts, gate optional Python/Linux RLVR-only LSP static signals behind functional execution pass/fail, and dispatch verification through `AsyncVerifierQueue` with GSPO + R3 + DAPO policy updates.

#### Scenario: Solver verification enforces isolated read-only test mounts and execution-gated LSP rewards
- **WHEN** an AZR solver rollout group is verified through the sandbox provider and optional TypeScript LSP verifier
- **THEN** test harnesses are mounted read-only at a disjoint path from the writable workspace, and any failing rollout receives zero static/LSP reward contribution

#### Scenario: AZR solver rollouts flow through AsyncVerifierQueue into GSPO, R3, and DAPO updates
- **WHEN** solver rollout groups are submitted to `AsyncVerifierQueue` during an AZR step
- **THEN** stale batches exceeding `max_staleness` are dropped, zero-variance solver groups are filtered via DAPO before gradient updates, and policy updates apply GSPO sequence ratios with optional R3 routing replay

### Requirement: On-Policy Token-Level Self-Distillation (SDPO / GKD)
On-policy self-distillation SHALL distill token-level distributions strictly from Gorgon's own verified or refined rollouts (frozen Gorgon policy or EMA snapshot) back into the student policy post-SFT without any external teacher model, supporting `reverse_kl`, `forward_kl`, and `jsd` modes with CUDA/MLX numerical parity.

#### Scenario: Portable SDPO KL reference matches CUDA and MLX train steps in fp32
- **WHEN** `make_sdpo_train_step` runs on either the CUDA/PyTorch or MLX backend with a frozen Gorgon teacher model and masked completion tokens under `reverse_kl`, `forward_kl`, or `jsd`
- **THEN** the initial step loss matches the portable numpy reference within `1e-4` relative tolerance, teacher parameters receive zero updates, and student parameters update with finite gradients

#### Scenario: Identical student and teacher logits produce zero KL divergence
- **WHEN** student and teacher policies produce identical logits over all masked completion positions
- **THEN** `reverse_kl`, `forward_kl`, and `jsd` all evaluate to `0.0` (within floating-point epsilon)

### Requirement: Pass@k Coverage and Entropy-Collapse Telemetry
Stage 4 AZR and SDPO loops SHALL compute and emit unbiased `pass@k` coverage estimates alongside token-level policy entropy and entropy-collapse warning indicators to guard against small-model collapse.

#### Scenario: Unbiased pass@k and entropy metrics detect coverage retention and collapse
- **WHEN** a rollout batch is evaluated for coverage and token-level logit entropy
- **THEN** `pass@k` matches the unbiased combinatorial estimator $1 - \binom{n - c}{k} / \binom{n}{k}$, mean token entropy is finite and non-negative, and an entropy-collapse flag is raised whenever mean entropy drops below the configured `min_entropy_threshold`

### Requirement: Portable Seam and LSP Isolation Boundaries
All new Stage 4 portable modules above `src/model/interface.py` SHALL be registered in `PORTABLE_MODULES` with zero hardware backend imports (`mlx`, `torch`, `bitsandbytes`), and `src/lsp/` SHALL remain strictly confined to Python/Linux RLVR verification.

#### Scenario: Seam and LSP isolation guards pass with Stage 4 modules registered
- **WHEN** `tests/test_import_guard.py` executes in a fresh Python interpreter
- **THEN** `src.train.post_sft_guard`, `src.train.azr`, and `src.train.sdpo` import with zero backend modules in `sys.modules`, and no `src.serve.*` or `src.runtime.*` module imports `src.lsp`
