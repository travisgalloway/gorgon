# rlvr-gspo-dapo Specification

## Purpose

Define the portable RLVR policy-optimization objective and reward-shaping contracts for GSPO sequence-level importance ratios with asymmetric clip-higher bounds, DAPO zero-variance group filtering, optional Dr. GRPO standard-deviation bias removal, execution-gated static/LSP rewards, and CUDA/MLX training-step parity.

## Requirements

### Requirement: GSPO Sequence-Level Importance Ratios and Asymmetric Clip-Higher Objective
The RLVR objective SHALL compute sequence-level length-normalized geometric mean importance ratios $s_i(\theta) = \exp((\log \pi_\theta(y_i \mid x) - \log \pi_{\text{old}}(y_i \mid x)) / \max(|y_i|, 1))$ with bounded log-ratio exponentiation and apply asymmetric clipping bounds $[1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}]$ (default $\epsilon_{\text{low}} = 0.2$, $\epsilon_{\text{high}} = 0.28$) to the pessimistic clipped surrogate objective $-\text{mean}(\min(s_i \hat{A}_i, \text{clip}(s_i, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}) \hat{A}_i))$ plus optional KL regularization.

#### Scenario: Length-normalized geometric mean ratio matches analytical formula
- **WHEN** policy sequence log-probabilities, old-policy sequence log-probabilities, and positive completion token lengths are supplied
- **THEN** each sequence's importance ratio equals $\exp((\log p_i - \log p_{\text{old}, i}) / |y_i|)$ and stays invariant under uniform scaling of both log-probability delta and sequence length

#### Scenario: Asymmetric clip-higher preserves upper exploration headroom while capping lower drift
- **WHEN** a sequence has positive advantage and ratio $s_i = 1.25$ under default bounds $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$
- **THEN** the ratio is NOT clipped (unlike symmetric $\epsilon = 0.2$), whereas a ratio $s_i = 1.35$ with positive advantage IS clipped to $1.28$ and a ratio $s_i = 0.70$ with negative advantage IS clipped to $0.80$

#### Scenario: Invalid clipping bounds are rejected
- **WHEN** `eps_low < 0.0`, `eps_low >= 1.0`, or `eps_high < 0.0` is provided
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
