## Purpose

Portable, config-gated selective token loss weighting (Rho-1 and online ESLM) in the pretraining loop with MLX/CUDA fp32 parity, exact checkpoint resume, and Stage 2 Muon + ID Balancing stability gating.

## Requirements

### Requirement: Config-gated selective token loss with byte-identical disabled default
Pretraining MUST support an optional selective token loss configuration defaulting to disabled (`mode="off"`). When disabled, the training loop MUST leave micro-batches, loss computation, gradient updates, and `scripts/smoke_test.py` exact checkpoint resume numerically identical to the unmodified loop. Invalid configuration parameters (unsupported mode, `keep_ratio` outside `(0.0, 1.0]`, negative `min_weight`, invalid EMA decay, or `rho1` without reference scores) MUST raise `ValueError`.

#### Scenario: Disabled default preserves byte-identical pretraining and exact resume
- **WHEN** pretraining runs with selective token loss disabled (`mode="off"`, the default)
- **THEN** per-step loss, gradient norms, parameter updates, and resumed checkpoints match the unmodified training loop identically

#### Scenario: Invalid selective token loss configuration is rejected
- **WHEN** a caller constructs a selective token loss configuration with an unknown mode, `keep_ratio <= 0.0`, `keep_ratio > 1.0`, or `min_weight < 0.0`
- **THEN** validation raises `ValueError` describing the violated constraint

### Requirement: Reference-scored (Rho-1) and online reference-free (ESLM) excess-loss weighting
When enabled, selective token loss MUST support both reference-scored excess loss (`mode="rho1"`, `L_train - L_ref`) and online reference-free excess-loss scoring (`mode="eslm"`, using a causal EMA baseline). Both modes MUST produce non-negative `(B, L)` per-token weights via hard top-k masking or smooth down-weighting while preserving full-sequence forward routing and Mamba-2 SSM state evolution (zero token skipping).

#### Scenario: Rho-1 masks low-excess-loss tokens using reference CE scores
- **WHEN** `mode="rho1"` scores a batch with current-model per-token CE and reference-model per-token CE at `keep_ratio=0.5`
- **THEN** tokens in the top 50% of excess loss `L_train - L_ref` receive weight `1.0`, lower-excess-loss tokens receive `min_weight` (default `0.0`), and all tokens still traverse the full forward pass

#### Scenario: Online ESLM computes excess-loss weights without a reference model
- **WHEN** `mode="eslm"` scores a batch with no external reference model
- **THEN** it updates its running baseline state deterministically, assigns higher weights to above-baseline excess-loss tokens, and guarantees at least one non-zero weighted token per batch (never producing NaN or division by zero)

### Requirement: Per-token weighted CE pass-through and fp32 MLX/CUDA gradient parity
Pretraining train steps on both MLX and CUDA MUST accept optional per-token loss weights `(inputs, targets, loss_weights)` alongside standard `(inputs, targets)` micro-batches. Weighted cross-entropy MUST be computed in fp32 as `sum(w * CE) / max(sum(w), eps)` and support optional MTP heads consistently. Given identical portable weights, micro-batches, and per-token weights, MLX and CUDA MUST produce matching scalar loss and parameter gradients within fp32 tolerance (`rtol=1e-4, atol=1e-5`).

#### Scenario: Uniform all-ones loss weights match unweighted pretraining CE
- **WHEN** a pretraining train step receives `(inputs, targets, ones_like(targets))` on MLX or CUDA
- **THEN** scalar loss and parameter gradients match the 2-tuple `(inputs, targets)` train step within fp32 tolerance (`rtol=1e-5, atol=1e-6`)

#### Scenario: MLX and CUDA masked-loss gradient parity in fp32
- **WHEN** identical portable weights, `(inputs, targets)`, and sparse per-token loss weights are passed to MLX and CUDA pretraining train steps in fp32
- **THEN** both backends produce matching weighted loss and parameter gradients within fp32 parity tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: Zero-weight micro-batch falls back safely without NaN
- **WHEN** a micro-batch carries an all-zero loss weight mask
- **THEN** the train step produces a finite `0.0` weighted loss and finite zero gradients without NaN or division by zero

### Requirement: Exact checkpoint resume and portable seam hygiene for selective token loss
Stateful selective token loss policies (including `ESLM` EMA statistics) MUST expose JSON-serializable `state_dict()` / `load_state_dict()` persisted in checkpoint resume bundles so resumed runs reproduce uninterrupted runs identically. All selective token loss modules above `src/model/interface.py` MUST be registered in `tests/test_import_guard.py::PORTABLE_MODULES` and MUST NEVER import `mlx`, `torch`, or `bitsandbytes`.

#### Scenario: Interrupted ESLM run resumes identically to uninterrupted run
- **WHEN** an `ESLM` pretraining run checkpoints at step `K` and resumes to step `2K`
- **THEN** the resumed run restores the exact `ESLM` EMA state and reproduces the final weights and losses of an uninterrupted `2K`-step run

#### Scenario: Portable import guard enforces seam hygiene
- **WHEN** `tests/test_import_guard.py` imports all registered portable modules in a fresh Python interpreter
- **THEN** the selective token loss module imports cleanly with zero hardware backend modules loaded

### Requirement: Stage 2 small-rung stability gate with Muon and ID Balancing
A reproducible Stage 2 gate script MUST compare `mode="off"`, `mode="eslm"`, and `mode="rho1"` on a small-rung paired MoE model with Muon (where available) and ID Balancing, reporting held-out validation BPB, gradient-norm stability, effective kept-token fraction, and an explicit promote/reject verdict while leaving production `config/code-large-v2.yaml` disabled by default.

#### Scenario: Stage 2 selective loss gate reports structured stability metrics
- **WHEN** the Stage 2 selective token loss gate script runs across `off`, `eslm`, and `rho1` arms
- **THEN** it emits structured JSON metrics containing held-out val BPB, max gradient norm, kept-token fraction, finite-loss check, and an explicit promote/reject decision without modifying production configs
