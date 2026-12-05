# Design

## Context

See `proposal.md` for motivation. Gorgon's RLVR math lives in the portable numpy module `src/train/grpo.py` (above the `src/model/interface.py` hardware seam, verified free of `torch`/`mlx` imports by `tests/test_import_guard.py`), while the autodiff policy-gradient steps live in `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` (`make_grpo_train_step`), orchestrated by `scripts/rlvr.py`.

```mermaid
flowchart LR
    R["Rollout Rewards<br/>(exec_reward, static_reward)"] --> G["execution_gated_reward()<br/>(src/train/grpo.py)"]
    G --> F["DAPO Dynamic Sampling<br/>filter_zero_variance_groups()"]
    F --> A["group_advantages()<br/>(GRPO or Dr. GRPO)"]
    A --> S["make_grpo_train_step(use_gspo=True)<br/>(cuda_train_step.py / mlx_train_step.py)"]
    S --> L["GSPO Sequence-Level Clipped Loss<br/>+ Optional Schulman KL"]
```

## Goals / Non-Goals

**Goals:**
- Provide pure-numpy reference implementations in `src/train/grpo.py` for GSPO sequence-level importance ratios, asymmetric `clip-higher` surrogate loss, DAPO zero-variance group filtering, Dr. GRPO `normalize_std=False`, and `execution_gated_reward`.
- Implement identical GSPO objective math in both `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` behind `use_gspo: bool = False`, `eps_low: float = 0.2`, `eps_high: float = 0.28` with fp32 parity (`rtol=1e-4`).
- Wire opt-in CLI flags (`--use-gspo`, `--gspo-eps-low`, `--gspo-eps-high`, `--dapo-filter`, `--no-normalize-std`) and telemetry into `scripts/rlvr.py`.

**Non-Goals:**
- Changing default behavior when `use_gspo=False`, `normalize_std=True`, and `--dapo-filter` is disabled.
- Adding token-level PPO ratios or routing-replay buffers (GSPO eliminates the need for both).

## Decisions

1. **Sequence-level log-ratio formulation using existing `_masked_seq_logprob`:**
   - `_masked_seq_logprob(model, inputs, targets, mask)` already computes $\sum_{t \in \text{gen}} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$. Dividing `logp - old_logp` by `seq_lens = max(mask.sum(-1), 1.0)` gives the exact length-normalized geometric mean log-ratio $\frac{1}{|y_i|} \sum_t \log \frac{\pi_\theta}{\pi_{\text{old}}}$ without changing `_masked_seq_logprob` (which DPO and vanilla GRPO share).
   - Clamp the per-sequence log-ratio to `[-20.0, 20.0]` before `exp()` to prevent overflow/NaN while remaining exact well beyond any valid clipping range.
   - *Alternative considered:* Token-level geometric mean via a separate token-logprob helper. Rejected because it duplicates forward/log-softmax logic and offers zero mathematical difference from summing first and dividing by $|y_i|$.

2. **Micro-batch tuple layout for `old_logp` in `make_grpo_train_step`:**
   - Existing callers pass 4-tuples `(inputs, targets, mask, advantages)` or 5-tuples `(inputs, targets, mask, advantages, ref_logp)`.
   - Extend to an optional 6th element `old_logp`: `(inputs, targets, mask, advantages, ref_logp, old_logp)` where `ref_logp` may be `None`.
   - When `use_gspo=True` and `old_logp` is omitted/`None`, fall back to detached current log-probs (`logp.detach()` in PyTorch, `mx.stop_gradient(logp)` in MLX), giving exact on-policy length-normalized GSPO gradients ($\nabla_\theta s_i = \frac{1}{|y_i|} \nabla_\theta \log \pi_\theta(y_i \mid x)$) with zero extra forward pass.
   - *Alternative considered:* Requiring a dict micro-batch format. Rejected to avoid breaking existing tuple callers and tests.

3. **DAPO zero-variance filtering API:**
   - Provide `nonzero_variance_group_mask(rewards, atol=1e-8)` (checks `(max - min) > atol` per group so constant-reward groups of any magnitude are caught cleanly without floating-point catastrophic cancellation), `is_zero_variance_group(rewards, atol=1e-8)` for single-group drivers like `scripts/rlvr.py`, and `filter_zero_variance_groups(rewards, *aligned, atol=1e-8)` returning `(filtered_rewards, *filtered_aligned, stats)` for multi-group batched training.

4. **Execution-gated static/LSP reward semantics:**
   - `execution_gated_reward(exec_reward, static_reward, *, pass_threshold=1.0, static_weight=0.2, fail_reward=None)`:
     - Validates `static_weight >= 0.0`.
     - Computes `passed = exec_arr >= pass_threshold`.
     - For passing rollouts: `exec_arr + static_weight * static_arr`.
     - For failing rollouts: `fail_reward` if provided, else `exec_arr` (strictly `0.0` static contribution in both cases).
   - *Alternative considered:* Multiplicative `exec_reward * (1 + w * static_reward)`. Rejected when `exec_reward` is partial (e.g. `0.5` on failing tests), because static bonuses/penalties would still leak into failing rollouts; threshold gating strictly enforces zero static signal unless functional execution passes.

## Risks / Trade-offs

- [All groups dropped under DAPO filtering on very hard/easy prompts] → `scripts/rlvr.py` skips the optimizer step and increments `n_skipped_zero_var` telemetry rather than crashing or applying a zero-gradient weight-decay step.
- [Float32 vs float64 precision in `exp(log_ratio)`] → Clamping log-ratio to `[-20.0, 20.0]` prevents overflow in fp32 while matching fp64 numpy reference well within `1e-4` rel tolerance.
