# Design

## Context

See `proposal.md` for motivation (`#488`, `docs/design/24-architecture-research-review.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md`).

Current state in Gorgon:
- `src/train/grpo.py` implements portable numpy GSPO (`gspo_sequence_ratios`, `gspo_clip_stats`, `gspo_loss_from_logprobs`), DAPO filtering, Dr. GRPO, and execution-gated rewards, with `eps_low=0.2, eps_high=0.28` defaults mirrored in `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`, and `scripts/rlvr.py`.
- `MoEBlock._moe` in `src/model/cuda_backend.py` and `src/model/mlx_backend.py` currently computes `logits = _f32(_linear(self.router, xn, cd))`, which casts `xn` and `router.weight` to `cd` (`bf16`/`fp16`) *before* the matmul and only promotes the output to `fp32`. It also has no mechanism to record rollout `topk_ids` or replay them during training.
- `src/runtime/sandbox.py` (`SandboxConfig`, `ContainerSandbox`) mounts only `workspace_dir -> container_workdir` (`:rw` or `:ro`) and has no test-harness mount or disjoint-path guard.
- Hard architectural invariant: `src/train/grpo.py` and `src/runtime/sandbox.py` live above `src/model/interface.py` and are enforced backend-free by `tests/test_import_guard.py`.

## Goals / Non-Goals

**Goals:**
- Tighten default GSPO sequence-level clipping bounds to `eps_low=3e-4, eps_high=4e-4` everywhere.
- Implement SAPO smooth asymmetric soft gating in portable numpy and both CUDA/MLX training steps behind `use_sapo` / `--use-sapo`.
- Enforce strictly FP32 router linear projections in `MoEBlock._moe` on both backends without altering FP32 bit-exactness.
- Implement Rollout Routing Replay (R3) across rollout (`prefill` + `step`) and training (`forward`) on both backends with live gradients through router softmax weights, plus portable alignment and train-vs-rollout KL telemetry.
- Enforce read-only test-harness mounting outside the writable workspace in `src/runtime/sandbox.py`.

**Non-Goals:**
- Changing portable checkpoint weight keys or `MambaConfig` architecture fields.
- Adding new hardware dependencies or requiring a live Docker daemon in CI.

## Architecture Overview

```mermaid
flowchart TB
    subgraph Rollout["Rollout Phase (scripts/rlvr.py)"]
        PRE["model.prefill(prompt)<br/>record topk_ids"] --> DEC["model.step(token, state)<br/>record topk_ids per step"]
        DEC --> POP["pop_moe_recorded_routing()"]
        DEC --> VER["Verifier in ContainerSandbox<br/>/workspace:rw + /tests:ro"]
    end

    subgraph Portable["Above Seam (src/train/grpo.py, numpy-only)"]
        ALIGN["align_rollout_routing_for_training()"]
        ADV["DAPO filter + group_advantages(Dr. GRPO)"]
        OBJ["GSPO (3e-4 / 4e-4) or SAPO (tau_pos / tau_neg)"]
        KL["train_rollout_kl_stats()"]
    end

    subgraph Train["Training Step (cuda_train_step.py / mlx_train_step.py)"]
        SET["try: set_moe_replay_routing(replay)<br/>finally: set_moe_replay_routing(None)"]
        MOE["MoEBlock._moe()<br/>FP32 router matmul -> softmax (live grad)<br/>replayed topk_ids -> renormalized gate"]
        STEP["Optimizer step + telemetry<br/>(loss, train_rollout_kl, moe_util_var)"]
    end

    POP --> ALIGN
    VER --> ADV
    ALIGN --> SET
    ADV --> SET
    OBJ -. "parity reference" .-> STEP
    SET --> MOE --> STEP
    STEP --> KL
```

## Decisions

### 1. Default GSPO Clip Bounds (`3e-4 / 4e-4`)
- **Decision:** Define `DEFAULT_GSPO_EPS_LOW = 3e-4` and `DEFAULT_GSPO_EPS_HIGH = 4e-4` in `src/train/grpo.py` and use them as defaults in `gspo_clip_stats`, `gspo_loss_from_logprobs`, `cuda_train_step.make_grpo_train_step`, `mlx_train_step.make_grpo_train_step`, and `scripts/rlvr.py` (`--gspo-eps-low`, `--gspo-eps-high`).
- **Rationale:** Sequence-level geometric mean ratios scale as $\exp(\frac{1}{L}\sum_t \Delta \log p_t)$, so token-level `0.2 / 0.28` never triggers clipping on realistic code rollouts (arXiv:2507.18071). Existing tests that explicitly test larger custom bounds can still pass explicit `eps_low`/`eps_high`, while default-bound tests verify `3e-4 / 4e-4`.

### 2. SAPO Objective Formulation and Flag Mutually Exclusivity
- **Decision:** Implement SAPO (arXiv:2511.20347) over the sequence-level length-normalized geometric mean ratio $s_i(\theta)$:
  - $\tau_i = \tau_{\text{pos}}$ if $\hat{A}_i > 0$ else $\tau_{\text{neg}}$ (defaults `tau_pos = 1.0`, `tau_neg = 1.05`; must be finite and $> 0$).
  - Soft gate: $f(s_i; \tau_i) = \frac{4}{\tau_i}\,\sigma(\tau_i (s_i - 1))$, with derivative $\frac{\partial f}{\partial s_i} = 4\sigma(u)(1 - \sigma(u)) \in (0, 1]$ and $\frac{\partial f}{\partial s_i}\big|_{s_i=1} = 1.0$.
  - Loss: $\mathcal{L}_{\text{SAPO}} = -\text{mean}(f(s_i; \tau_i) \cdot \hat{A}_i) + \beta \cdot \text{mean}(\text{KL})$.
  - Expose `use_sapo: bool = False, sapo_tau_pos: float = 1.0, sapo_tau_neg: float = 1.05` on `make_grpo_train_step` (both backends) and `--use-sapo`, `--sapo-tau-pos`, `--sapo-tau-neg` in `scripts/rlvr.py`. Raise `ValueError` if both `use_gspo=True` and `use_sapo=True`.
- **Alternative considered:** Replacing `use_gspo` with a string enum `objective="grpo"|"gspo"|"sapo"`. Rejected to preserve full backward compatibility with existing `use_gspo=True` callers and CLI `--use-gspo`.

### 3. FP32 Router Projection Guard
- **Decision:** Replace `logits = _f32(_linear(self.router, xn, cd))` in `MoEBlock._moe` with:
  - `src/model/cuda_backend.py`: `logits = F.linear(_f32(xn), _f32(self.router.weight))`
  - `src/model/mlx_backend.py`: `logits = _f32(xn) @ _f32(self.router.weight).T`
- **Rationale:** `_linear` casts both operands to `cd` (`bf16`/`fp16`) before the matmul. Promoting both `xn` and `self.router.weight` to `fp32` before the matmul ensures router logits never suffer low-precision tie flips between decode and training, while remaining identical to `self.router(xn)` when `precision="fp32"`.

### 4. Rollout Routing Replay (R3) Interface and Gradient Preservation
- **Decision:** Mirror the existing `MoEBlock` instrumentation pattern (`set_moe_load_counting` / `pop_moe_load`) on both `MLXMambaModel` and `TorchMambaModel`:
  - `MoEBlock` state: `_record_routing: bool = False`, `_recorded_routing: list[np.ndarray] = []`, `_replay_topk_ids: Optional[Array] = None`.
  - Model methods:
    - `set_moe_routing_record(flag: bool) -> None`
    - `pop_moe_recorded_routing() -> list[list[np.ndarray]]`
    - `set_moe_replay_routing(routing: Optional[Sequence[Optional[np.ndarray]]]) -> None`
  - During `_moe(xn)`:
    - Always compute FP32 `logits` and unbiased `probs = softmax(logits, dim=-1)` **with gradients live**.
    - If `self._replay_topk_ids is not None` (and `k < E`): validate shape matches `(*lead_shape, k)` and indices lie in `[0, E)`, then use `_replay_topk_ids` in place of `argsort(-sel)`. Renormalize gathered/masked `probs` with a `1e-12` denominator guard (`gate_kept / (gate_kept.sum(...) + 1e-12)` when replaying, or standard renormalization when nonzero) so gradients always flow cleanly into `self.router.weight`.
    - If `self._record_routing` (and `k < E`): append detached `topk_ids` as `np.ndarray` (`int32`, shape `(B, L, k)` for prefill/forward or `(B, k)` for step).
  - In `make_grpo_train_step` (both backends): accept optional 7th micro-batch element `replay_routing` (`(inputs, targets, mask, advantages, ref_logp, old_logp, replay_routing)`). Set `model.set_moe_replay_routing(replay_routing)` inside a `try ... finally: model.set_moe_replay_routing(None)` wrapper around forward+backward so gradient checkpointing recomputations see the same replay indices and replay state can never leak across steps.
  - Portable alignment helper in `src/train/grpo.py`: `align_rollout_routing_for_training(layer_recordings, seq_len, top_k)` stitches prefill `(B, L_p, k)` + step `(B, k)` arrays into `(B, seq_len, k)` aligned with `inputs`, right-padding with valid `[0..k-1]` indices on masked-out pad tokens.
  - Portable telemetry helper in `src/train/grpo.py`: `train_rollout_kl_stats(train_logp, rollout_logp, estimator="schulman")` returns `train_rollout_kl_mean`, `train_rollout_kl_max`, and `train_rollout_log_ratio_abs_mean`; `make_grpo_train_step` also returns `train_rollout_kl` in its metrics dict when `old_logp` is present, and `scripts/rlvr.py` logs it under `telemetry["grpo"]["train_rollout_kl"]` when `--use-r3` (or `old_logp`) is active.
- **Alternative considered:** Passing `replay_routing` through `ModelInterface.forward(token_batch, seg_ids, replay_routing=...)`. Rejected because it would bloat the core `ModelInterface.forward` signature for all non-MoE callers and conformance wrappers; using the existing `MoEBlock` hook pattern (matching `set_moe_load_counting` / `set_moe_biases`) keeps `ModelInterface.forward` clean and works seamlessly with `nn.value_and_grad` in MLX and `grad_checkpoint` in PyTorch.

### 5. Read-Only Test-Harness Mounting in `src/runtime/sandbox.py`
- **Decision:** Extend `SandboxConfig` and `ContainerSandbox.__init__` with:
  - `test_harness_dir: str | Path | None = None`
  - `container_test_dir: str = "/tests"`
- Add `_validate_test_harness_mount()` called in `ContainerSandbox.__init__`:
  - Verify `PurePosixPath(container_test_dir).is_absolute()`.
  - Normalize `container_workdir` and `container_test_dir` with `posixpath.normpath`; reject if equal or either is an ancestor of the other (`ValueError`).
  - If `workspace_dir` is set, resolve both host paths via `Path(...).resolve()` and reject if equal or either is relative to the other (`ValueError`).
- Emit `["-v", f"{self.test_harness_dir}:{self.config.container_test_dir}:ro"]` in both `build_run_args()` and `start()` whenever `self.test_harness_dir is not None`, unconditionally using `:ro` even when `self.config.read_only is False`.

## Risks / Trade-offs

- **[Risk] Tight `3e-4 / 4e-4` defaults break existing tests that assumed `0.2 / 0.28`** → Mitigation: Update default-bound assertions in `tests/test_grpo.py`, `tests/test_grpo_train_step.py`, `tests/test_cuda_post_training.py`, and `tests/test_rlvr_math.py`, while retaining explicit-bound tests for custom `eps_low`/`eps_high`.
- **[Risk] Replayed `topk_ids` on a heavily drifted policy could select experts with near-zero `probs`, causing `0/0` NaN during renormalization** → Mitigation: Guard renormalization denominator with `mx.maximum(denom, 1e-12)` / `torch.clamp(denom, min=1e-12)` in the replay branch only (preserving exact unguarded arithmetic in the standard non-replay path).
- **[Risk] `mlx.nn.value_and_grad` traces `loss_fn` lazily; clearing `_replay_topk_ids` before `mx.eval` could lose replay state if mutated lazily** → Mitigation: In MLX, `_moe` captures the `mx.array` reference during the forward trace inside `value_and_grad`, so clearing `block._replay_topk_ids = None` in `finally:` after `loss_and_grad` returns is completely safe while the traced graph retains the captured array.
- **[Risk] Symlinked host paths hiding `test_harness_dir` inside `workspace_dir`** → Mitigation: Always resolve both host paths with `Path.resolve()` before checking containment via `is_relative_to`.
