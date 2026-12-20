# Design

## Context

See `proposal.md` for motivation (`#551`, `docs/design/27-capacity-and-small-model-scaling.md` §3.2, §5).

Existing Stage 4 building blocks already shipped in this repository:
- `src/train/grpo.py`: GSPO sequence importance ratios, asymmetric clip-higher, DAPO zero-variance group filtering, Dr. GRPO, SAPO, TIS, R3 routing alignment, and `execution_gated_reward`.
- `src/train/async_rlvr.py`: portable bounded `AsyncVerifierQueue` with backpressure, policy-version staleness drops, and deterministic `derive_task_seed`.
- `src/runtime/sandbox.py`: `SandboxProvider`, `LocalSandboxProvider`, and `ContainerSandbox` with disjoint read-only `test_harness_dir` mounts (`/tests:ro`), `network="none"`, `cap_drop=["ALL"]`, and resource limits.
- `src/model/mlx_train_step.py`, `src/model/cuda_train_step.py`, `src/model/backend.py`: dual-backend `make_sft_train_step`, `make_dpo_train_step`, and `make_grpo_train_step` behind `ModelInterface`.
- `src/train/checkpoint.py`: atomic `save_weights` / `load_config_sidecar` / `load_quant_sidecar` using `<weights>.config.json` with `_NON_CONFIG_SIDECAR_KEYS = {"quant"}`.

Hard architectural invariants enforced throughout:
1. Single hardware seam: `src/train/post_sft_guard.py`, `src/train/azr.py`, and `src/train/sdpo.py` live strictly above `src/model/interface.py` (stdlib + numpy only) and are registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
2. `src/lsp/` is imported lazily only inside Python/Linux RLVR verification paths—never at top level in `src/runtime/`, `src/serve/`, or the Rust `harness/`.
3. Zero external proprietary teachers or Claude-generated text; all AZR tasks and SDPO teacher distributions originate from Gorgon itself + clean-license CC0 seed primitives.
4. Backend tests requiring `mlx` or `torch` carry explicit `pytest.mark.skipif` guards so the `portable (pytest, no backend)` CI job passes cleanly.

## Architecture Overview

```mermaid
flowchart TD
    SFT["scripts/sft.py<br/>Writes weights.safetensors + stage_meta"] --> Guard["src/train/post_sft_guard.py<br/>verify_post_sft_checkpoint()"]
    Guard -->|"Rejects pretrain / zero-SFT"| Err["StageProvenanceError"]
    Guard -->|"Verified sft_completed=True"| Stage4["scripts/azr_sdpo.py"]

    subgraph AZR["AZR Proposer-Solver Self-Play (src/train/azr.py)"]
        Buf["AZRTaskBuffer<br/>(Deduction / Abduction / Induction<br/>Python & TypeScript, CC0 seeds)"]
        Prop["Proposer Rollouts<br/>r_propose = learnability(p)"]
        Solv["Solver Rollouts (K samples)"]
        AVQ["AsyncVerifierQueue<br/>(src/train/async_rlvr.py)"]
        SB["SandboxProvider / ContainerSandbox<br/>(src/runtime/sandbox.py, /tests:ro)"]
        LSP["Optional Lazy RLVR LSP Oracle<br/>(src/lsp/, execution_gated_reward)"]
        Buf --> Prop --> AVQ
        Prop --> Solv --> AVQ
        AVQ --> SB --> LSP
        LSP -->|"Verified Tasks + Rewards"| Buf
    end

    subgraph SDPO["On-Policy Self-Distillation (src/train/sdpo.py)"]
        Teacher["Frozen Gorgon Policy / EMA Snapshot<br/>(Verified/Refined Rollouts)"]
        SDPOKL["Token-Level KL / JSD<br/>(reverse_kl | forward_kl | jsd)"]
        Metrics["pass@k Coverage &<br/>Token Entropy Monitor"]
        Teacher --> SDPOKL
    end

    Stage4 --> AZR
    Stage4 --> SDPO
    AZR -->|"DAPO + GSPO + R3 + TIS"| TrainStep["Backend make_grpo_train_step<br/>(CUDA / MLX)"]
    SDPO -->|"Masked Token KL + Optional CE"| SDPOStep["Backend make_sdpo_train_step<br/>(CUDA / MLX)"]
    TrainStep --> Metrics
    SDPOStep --> Metrics
```

## Goals / Non-Goals

**Goals:**
- Persist and validate durable `stage_meta` provenance in `<weights>.config.json` so zero-SFT RLVR/AZR/SDPO fails fast before any rollout or optimizer step.
- Implement portable, clean-license AZR proposer–solver self-play (`deduction`, `abduction`, `induction` for Python & TypeScript) with learnability-shaped proposer rewards, read-only test harness sandbox verification, `AsyncVerifierQueue` dispatch, and GSPO + R3 + DAPO updates.
- Implement portable + dual-backend (CUDA/MLX) on-policy token-level self-distillation (`make_sdpo_train_step`) strictly from Gorgon's own verified/refined rollouts, with fp32 `<= 1e-4` parity and `pass@k` + entropy-collapse telemetry.

**Non-Goals:**
- Modifying Mamba-2/GQA/MoE model architecture or `config/code-large-v2.yaml` defaults.
- Adding external LLM API clients, proprietary teacher distillation, or non-clean-license datasets.
- Coupling `src/lsp/` into `src/serve/`, `src/runtime/`, or `harness/`.

## Decisions

### 1. Stage Provenance Lives in `<weights>.config.json` Under `"stage_meta"`
- **Choice**: Extend `_NON_CONFIG_SIDECAR_KEYS = {"quant", "stage_meta"}` in `src/train/checkpoint.py`, add optional `stage_meta: Optional[dict] = None` to `save_weights()`, and provide `save_stage_provenance()` / `load_stage_provenance()`.
- **Rationale**: Reuses the existing atomic crash-safe sidecar (`os.replace` + `fsync`) without introducing a second sidecar file that could drift or get orphaned during checkpoint copies/syncs. Existing `load_config_sidecar()` and `load_quant_sidecar()` remain 100% backward-compatible.
- **Alternative considered**: Storing provenance inside safetensors `__metadata__` header. Rejected because rewriting a multi-GB `.safetensors` file just to attach stage metadata is expensive and risks corrupting weights, whereas `<weights>.config.json` is tiny and already carries non-config metadata (`"quant"`).

### 2. Strict Post-SFT Guard (`src/train/post_sft_guard.py`)
- **Choice**: `verify_post_sft_checkpoint(checkpoint_path, *, require_multi_turn=False, explicit_provenance=None) -> dict` raises `StageProvenanceError(ValueError)` whenever provenance is missing, `stage == "pretrain"`, `sft_completed` is not `True`, or (`require_multi_turn=True` and `multi_turn` is not `True`).
- **Config / CLI flags**:
  - `scripts/sft.py`: writes `stage_meta={"stage": "sft", "sft_completed": True, "sft_steps": total_steps, "multi_turn": True, "source_checkpoint": str(args.init)}` on canonical weight save.
  - `scripts/azr_sdpo.py`, `src/train/azr.py`, `src/train/sdpo.py`: unconditionally enforce `verify_post_sft_checkpoint` (zero-SFT cannot be bypassed).
  - `scripts/rlvr.py`: adds `--enforce-post-sft / --no-enforce-post-sft` (default `False` to avoid breaking existing legacy unit tests that pass synthetic checkpoints without sidecars, while `MVPRLVRPlan.enforce_post_sft: bool = True` enables it for Stage 4 runs).

### 3. AZR Proposer–Solver Architecture & Reward Shaping (`src/train/azr.py`)
- **Task representation**: `AZRTask` encapsulates `task_id`, `task_type` (`"deduction" | "abduction" | "induction"`), `language` (`"python" | "typescript"`), `program`, `inputs`, `expected_outputs`, `test_harness`, `prompt`, `provenance` (`"azr_self_play"` or `"cc0_seed"`), and `verified: bool`.
- **Clean-license provenance guard**: `validate_clean_provenance(provenance, text)` rejects any disallowed markers (`"claude"`, `"anthropic"`, `"openai"`, `"gpt-4"`, `"proprietary_teacher"`) and requires `provenance in {"azr_self_play", "cc0_seed"}`.
- **Proposer reward shaping (`compute_proposer_reward`)**:
  - Invalid / non-deterministic / unparseable / timeout task $\implies$ `invalid_task_penalty` (default `-1.0`).
  - Valid task with solver pass rate $p \in [0, 1]$:
    - $p \le 0.0$ or $p \ge 1.0 \implies 0.0$.
    - `"balanced"` (default): $r_{\text{propose}}(p) = 4 p (1 - p)$ (smooth, concave, peaks at `1.0` at $p = 0.5$).
    - `"azr_learnability"`: $r_{\text{propose}}(p) = 1.0 - p$ for $0 < p < 1$ (matches `arXiv:2505.03335` learnability reward, zeroed at $p \in \{0, 1\}$).
- **Sandbox & LSP wiring**:
  - `AZRVerifier` stages candidate solution in a writable temp workspace dir and writes the generated test harness into a **disjoint** host directory passed as `test_harness_dir` to `ContainerSandbox(..., container_test_dir="/tests", network="none", cap_drop=["ALL"])` (or an injected `SandboxProvider` for hermetic CI tests).
  - Optional TypeScript static/LSP verification is lazily imported from `src.lsp` only when `use_lsp_oracle=True` and `language == "typescript"`, and combined strictly via `execution_gated_reward(exec_reward, static_reward, pass_threshold=1.0, static_weight=...)`.
  - Solver rollout groups are submitted as `AsyncRolloutTask` items to `AsyncVerifierQueue`, filtered with `filter_zero_variance_groups` (DAPO), and trained with `make_grpo_train_step(..., use_gspo=True, use_tis=..., track_router_drift=...)` + R3 replay routing.

### 4. On-Policy Token-Level Self-Distillation (`src/train/sdpo.py` + Backend Train Steps)
- **Teacher source**: Frozen Gorgon policy snapshot (`teacher_model` loaded from the verified post-SFT or latest Stage 4 Gorgon checkpoint / EMA weights) evaluated on Gorgon's own verified/refined rollouts (e.g., passing solutions from solver/refinement rollouts). No external teacher model or external transcript is permitted.
- **Objective**: Token-level fp32 divergence over masked response tokens (`mask > 0`) at temperature $T > 0$:
  - `reverse_kl` (default, GKD/SDPO mode-seeking): $T^2 \cdot \frac{\sum_t m_t \sum_v p_S(v|t) (\log p_S(v|t) - \log p_T(v|t))}{\max(\sum_t m_t, 1)}$
  - `forward_kl`: $T^2 \cdot \frac{\sum_t m_t \sum_v p_T(v|t) (\log p_T(v|t) - \log p_S(v|t))}{\max(\sum_t m_t, 1)}$
  - `jsd`: $T^2 \cdot (\beta D_{\text{KL}}(p_T \| m_{\text{mix}}) + (1 - \beta) D_{\text{KL}}(p_S \| m_{\text{mix}}))$ where $m_{\text{mix}} = \beta p_T + (1 - \beta) p_S$.
  - Optional masked cross-entropy anchor `ce_weight >= 0`: `loss = (1 - ce_weight) * kl_loss + ce_weight * ce_loss` (or `kl_loss + ce_weight * ce_loss`, let's use `kl_loss + ce_weight * ce_loss` so `ce_weight=0.0` is pure KL and matches the portable reference cleanly).
- **Backend wiring**:
  - `make_sdpo_train_step(student_model, teacher_model, optimizer, *, grad_clip=1.0, scaler=None, balancer=None, load_reduce=None, ep_group=None, kl_mode="reverse_kl", temperature=1.0, jsd_beta=0.5, ce_weight=0.0)` in both `src/model/mlx_train_step.py` and `src/model/cuda_train_step.py`.
  - `Backend.make_sdpo_train_step` exposed lazily in `src/model/backend.py`.
  - Teacher forward runs with gradients disabled (`mx.stop_gradient` in MLX; `torch.no_grad()` in CUDA), and `balancer` strictly targets `student_model`.
- **Coverage & entropy telemetry**:
  - `compute_pass_at_k(n_total, n_correct, k)` uses exact log-comb / multiplicative formula $1 - \prod_{i=0}^{k-1} \frac{n - c - i}{n - i}$ (overflow-safe, zero NaN).
  - `token_entropy_from_logits(logits, mask)` computes mean masked Shannon entropy $H = -\sum_v p_v \log p_v$ in fp32, emitting `entropy_collapsed = mean_entropy < min_entropy_threshold`.

## Risks / Trade-offs

- **Risk: Proposer reward hacking (syntactically valid but degenerate/nondeterministic tasks)** → Mitigation: `AZRVerifier` runs a determinism double-check (2 executions with identical inputs must agree) and enforces strict timeouts, memory/PID limits, and `network="none"` inside `ContainerSandbox`; non-deterministic or timed-out tasks receive `invalid_task_penalty < 0` and are excluded from `AZRTaskBuffer`.
- **Risk: Token-level SDPO KL memory overhead on large vocabularies ($V = 50\text{k}+$)** → Mitigation: Compute `log_softmax` in fp32 per micro-batch inside `_accumulate_and_step` with `teacher_logits` detached/no-grad and small micro-batch size + gradient accumulation; expose `temperature` and `kl_mode` validation up front.
- **Risk: Breaking `portable (pytest, no backend)` CI job** → Mitigation: Keep `post_sft_guard.py`, `azr.py`, and `sdpo.py` 100% numpy/stdlib, register all three in `tests/test_import_guard.py::PORTABLE_MODULES`, and gate all MLX/CUDA tests in `tests/test_stage4_sdpo.py` with `pytest.mark.skipif(not HAVE_MLX, ...)` / `pytest.mark.skipif(not HAVE_TORCH, ...)`.
- **Risk: `src/lsp/` leaking into runtime or inference** → Mitigation: Import `src.lsp` only inside `AZRVerifier._score_lsp()` when `use_lsp_oracle=True` is explicitly enabled; verified by `tests/test_import_guard.py::test_inference_and_agent_modules_do_not_import_lsp`.
