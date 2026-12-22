# rlvr-gspo-dapo Specification

## Purpose

Define the portable RLVR policy-optimization objective and reward-shaping contracts for GSPO sequence-level importance ratios with asymmetric clip-higher bounds, DAPO zero-variance group filtering, optional Dr. GRPO standard-deviation bias removal, execution-gated static/LSP rewards, and CUDA/MLX training-step parity.

## Requirements

### Requirement: GSPO Sequence-Level Importance Ratios and Asymmetric Clip-Higher Objective
The RLVR objective SHALL compute length-normalized geometric mean sequence importance ratios $s_i(\theta) = \exp((\log \pi_\theta(y_i \mid x) - \log \pi_{\text{old}}(y_i \mid x)) / \max(|y_i|, 1))$ with bounded exponentiation and apply tight asymmetric clipping $[1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}]$ (default $\epsilon_{\text{low}} = 3\times 10^{-4}$, $\epsilon_{\text{high}} = 4\times 10^{-4}$) to the pessimistic surrogate plus optional KL regularization.

#### Scenario: Length-normalized geometric mean ratio matches analytical formula
- **WHEN** policy sequence log-probabilities, old-policy sequence log-probabilities, and positive completion token lengths are supplied
- **THEN** each sequence's importance ratio equals $\exp((\log p_i - \log p_{\text{old}, i}) / |y_i|)$ and stays invariant under uniform scaling of both log-probability delta and sequence length

#### Scenario: Asymmetric clip-higher preserves upper exploration headroom while capping lower drift
- **WHEN** sequences have positive advantage with ratios $s_0 = 1.00035$ and $s_1 = 1.00060$, and negative advantage with ratio $s_2 = 0.99950$, under default bounds $\epsilon_{\text{low}} = 3\times 10^{-4}, \epsilon_{\text{high}} = 4\times 10^{-4}$
- **THEN** $s_0 = 1.00035$ is NOT clipped (unlike symmetric $\epsilon = 3\times 10^{-4}$), whereas $s_1 = 1.00060$ with positive advantage IS clipped to $1.00040$ and $s_2 = 0.99950$ with negative advantage IS clipped to $0.99970$

#### Scenario: Invalid clipping bounds are rejected
- **WHEN** `eps_low < 0.0`, `eps_low >= 1.0`, or `eps_high < 0.0` (or NaN) is provided
- **THEN** a `ValueError` is raised before computing the objective

#### Scenario: CUDA and MLX GSPO training steps match portable reference and remain stable on MoE models
- **WHEN** `make_grpo_train_step` is configured with `use_gspo=True` on either the CUDA/PyTorch or MLX backend with a synthetic MoE model and optional `old_logp` / `ref_logp`
- **THEN** the initial step loss matches the portable numpy GSPO reference within `1e-4` relative tolerance and multi-step synthetic RLVR updates produce finite losses, finite parameters, and non-collapsed expert routing

### Requirement: DAPO Zero-Variance Group Filtering and Optional Dr. GRPO Advantages
The RLVR advantage pipeline SHALL support dropping zero-variance rollout groups (all-pass, all-fail, or constant-reward groups whose spread is within `atol`) prior to policy updates and SHALL support an opt-in `normalize_std=False` (Dr. GRPO) mode that computes mean-centered advantages `r - mean` without dividing by group standard deviation while keeping `normalize_std=True` as the backward-compatible default.

#### Scenario: Zero-variance groups are filtered out while mixed groups are preserved
- **WHEN** a batch of rollout groups contains all-pass (`[1, 1, 1, 1]`), all-fail (`[0, 0, 0, 0]`), constant partial (`[0.5, 0.5, 0.5, 0.5]`), and mixed (`[0, 1, 0, 1]`) reward groups along with group-aligned payloads
- **THEN** only the mixed groups are retained in both rewards and all aligned payloads, and filter diagnostics report exact `n_total`, `n_kept`, `n_dropped`, and `drop_frac`

#### Scenario: All-zero-variance batch returns empty filtered outputs cleanly
- **WHEN** every rollout group in a batch has zero variance
- **THEN** filtering returns empty arrays with `n_kept == 0`, `drop_frac == 1.0`, and no division-by-zero or NaN errors

#### Scenario: Dr. GRPO disables group standard-deviation division bias
- **WHEN** group advantages are computed with `normalize_std=False`
- **THEN** advantages equal `r - mean_g` per group (mean-centered, linearly proportional to reward differences) rather than `(r - mean_g) / (std_g + eps)`, while `normalize_std=True` remains identical to existing GRPO behavior

### Requirement: Execution-Gated Static and LSP Rewards
Static analysis, LSP, and linter rewards SHALL be strictly gated behind functional execution pass/fail so that any rollout failing execution receives zero static reward or static penalty contribution.

#### Scenario: Failed execution strictly zeros static LSP bonus and penalty
- **WHEN** two rollouts both fail functional execution (`exec_reward < pass_threshold`) with one having perfect static/LSP cleanliness (`1.0`) and the other having static errors (`-1.0` or `0.0`)
- **THEN** both rollouts receive zero static contribution and identical gated reward, preventing lint-clean trivial stubs from outranking failing functional attempts

#### Scenario: Passed execution combines functional reward with weighted static quality
- **WHEN** two rollouts both pass functional execution (`exec_reward >= pass_threshold`) with different static/LSP scores and `static_weight > 0`
- **THEN** both receive their execution reward plus `static_weight * static_reward`, ranking the cleaner passing solution strictly higher

### Requirement: SAPO Smooth Asymmetric Soft-Gated Policy Objective
The RLVR objective SHALL support an opt-in Soft Adaptive Policy Optimization (SAPO) mode that replaces hard clipping with a smooth asymmetric temperature-controlled soft gate $f(s_i; \tau_i) = \frac{4}{\tau_i}\sigma(\tau_i(s_i - 1))$ where $\tau_i = \tau_{\text{pos}}$ for $\hat{A}_i > 0$ and $\tau_i = \tau_{\text{neg}}$ for $\hat{A}_i \le 0$ (defaults $\tau_{\text{pos}} = 1.0$, $\tau_{\text{neg}} = 1.05$).

#### Scenario: On-policy SAPO gate derivative equals unity and decays smoothly off-policy
- **WHEN** a sequence has ratio $s_i = 1.0$ under valid positive temperatures $\tau_{\text{pos}}, \tau_{\text{neg}}$
- **THEN** the analytical derivative $\partial f / \partial s_i$ equals $1.0$, and as $|s_i - 1|$ increases the derivative decays smoothly into $(0, 1)$ without abrupt zeroing

#### Scenario: Asymmetric temperatures attenuate negative-advantage drift faster than positive-advantage drift
- **WHEN** two sequences have equal off-policy ratio deviation $|s_i - 1| > 0$ with opposite advantage signs under $\tau_{\text{neg}} > \tau_{\text{pos}}$
- **THEN** the negative-advantage sequence has a strictly smaller effective gate gradient weight than the positive-advantage sequence

#### Scenario: Invalid SAPO temperatures or mutually exclusive objective flags are rejected
- **WHEN** `tau_pos <= 0`, `tau_neg <= 0`, non-finite temperatures, or both `use_gspo=True` and `use_sapo=True` are provided
- **THEN** a `ValueError` is raised before computing the objective

#### Scenario: CUDA and MLX SAPO training steps match portable reference
- **WHEN** `make_grpo_train_step` is configured with `use_sapo=True` on either the CUDA/PyTorch or MLX backend
- **THEN** the initial step loss matches the portable numpy SAPO reference within `1e-4` relative tolerance and updates policy parameters with finite gradients

### Requirement: FP32 MoE Router Projection Guard
MoE routing layers on both CUDA/PyTorch and MLX backends SHALL compute router logits strictly in FP32 precision regardless of the model's configured compute precision (`fp32`, `bf16`, or `fp16`).

#### Scenario: Low-precision compute mode preserves FP32 router logits
- **WHEN** a MoE block runs under `bf16` or `fp16` precision on CUDA/PyTorch or MLX
- **THEN** router logits are computed by promoting both normalized hidden activations and router weights to FP32 prior to the linear projection and match a direct FP32 matrix multiplication within `1e-5` relative tolerance

### Requirement: Rollout Routing Replay (R3) with Live Router Gradients
MoE models on both CUDA/PyTorch and MLX backends SHALL support recording discrete top-$k$ expert selections during rollout generation and replaying those selections during training forward passes while keeping gradients live through the router softmax gate weights.

#### Scenario: Replayed routing overrides live top-k selection while preserving router weight gradients
- **WHEN** an explicit rollout top-$k$ expert selection differing from the current policy's top-$k$ selection is supplied for replay during a training forward and backward pass
- **THEN** expert dispatch uses the replayed expert indices, output matches the replayed-expert combination, and the router weight receives finite non-zero gradients

#### Scenario: Multi-step synthetic MoE RLVR with R3 maintains bounded train-vs-rollout KL and prevents routing collapse
- **WHEN** a multi-step synthetic MoE RLVR loop records rollout top-$k$ routing during `prefill` and `step` decode and replays aligned routing during training steps
- **THEN** train-vs-rollout KL remains finite and bounded, all parameters remain finite, and no MoE layer collapses to a single expert

#### Scenario: Replay routing state is cleared after each training step even on error
- **WHEN** a training step executes with replay routing enabled (or raises an exception during the step)
- **THEN** replay routing state on all MoE layers is cleared upon exit so subsequent inference or training passes revert to normal dynamic routing

### Requirement: Train-vs-Rollout KL Telemetry
The RLVR training pipeline SHALL compute and report train-vs-rollout KL divergence telemetry comparing training-pass sequence log-probabilities against rollout-pass sequence log-probabilities whenever rollout log-probabilities are supplied.

#### Scenario: Train-vs-rollout KL telemetry reports zero for identical distributions and non-negative divergence under drift
- **WHEN** training-pass and rollout-pass log-probabilities are identical, and when they diverge
- **THEN** the Schulman KL telemetry reports `0.0` for identical inputs and finite non-negative mean/max KL values when distributions diverge

### Requirement: GRESO pre-rollout zero-variance prompt filtering
The portable RLVR pipeline MUST support `GRESO` pre-rollout filtering that tracks per-prompt historical pass-rate statistics and skips or down-samples prompts predicted to produce zero-variance (all-pass or all-fail) rollout groups before spending generation compute, while retaining a periodic exploration probe rate.

#### Scenario: Consistently trivial or impossible prompts are skipped pre-rollout
- **WHEN** a prompt has exhibited repeated zero-variance outcomes across prior RLVR epochs and is not selected for periodic re-probing
- **THEN** the GRESO filter skips rollout generation for that prompt and records the skipped count in RLVR telemetry

### Requirement: AR3PO adaptive group sizing and verified-rollout replay buffer
The portable RLVR pipeline MUST support `AR3PO` adaptive group sizing (allocating smaller rollout groups to high-confidence prompts and larger groups to uncertain prompts) paired with a bounded verified-rollout replay buffer that reuses verified positive trajectories for prompts yielding all-fail fresh rollouts.

#### Scenario: All-fail fresh rollout group backfills from verified replay buffer
- **WHEN** a prompt produces an all-fail fresh rollout group and a verified passing trajectory exists in the AR3PO replay buffer
- **THEN** the pipeline injects the buffered verified rollout to restore non-zero advantage variance and records the replay hit in telemetry

### Requirement: Dr. GRPO length-unbiased loss and progressive max-length curriculum
The RLVR training pipeline MUST support `Dr. GRPO` length-unbiased loss aggregation (fixed max-length denominator without per-sequence length bias or std division) alongside a progressive max-length generation curriculum (`2k -> 4k -> 8k -> 16k`) configurable via `scripts/mvp_rlvr.py`.

#### Scenario: Progressive max-length curriculum advances across RLVR steps
- **WHEN** an RLVR run is configured with the `2k -> 4k -> 8k -> 16k` progressive max-length schedule
- **THEN** the rollout generator enforces the active stage's `max_new_tokens` cap, advances monotonically across configured step boundaries, and computes length-unbiased Dr. GRPO loss normalized by the stage constant
