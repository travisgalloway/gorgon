# Design: Post-RLVR On-Policy Self-Distillation of Soft-MTP Draft Head

## Architecture Overview

Stage 6 aligns the `Soft-MTP` sequential draft head (`mtp_blocks.*`) with a frozen post-RLVR Gorgon policy without touching the backbone or allocating extra `(B, L, V)` logit tensors.

```mermaid
flowchart LR
    P["Clean-License Prompts<br/>(Code / &lt;think&gt; / Repo-Edit / Tool-Call)"] --> C["Portable Rollout Collector<br/>src/train/mtp_distill.py"]
    subgraph RolloutSources["On-Policy Sampling (Zero External Teachers)"]
        RS["gorgon-serve RolloutClient<br/>(--rollout-server, #608)"]
        IP["In-Process SessionStore<br/>src/serve/generate.py"]
    end
    C --> RS
    C --> IP
    RS --> D["On-Policy JSONL Shards<br/>(prompt_ids, completion_ids, mask)"]
    IP --> D
    D --> T["scripts/train_mtp_draft.py<br/>Frozen-Trunk Soft-MTP Distillation"]
    CKPT["Post-RLVR Trunk Checkpoint<br/>(mtp_depth=0 or mtp_depth>=1)"] -->|"load_weights(allow_missing_mtp=True)"| T
    T -->|"freeze_trunk=True, detach_trunk=True<br/>KL(sg(q_t) || p_{k,t}) + optional CE"| EXP["Distilled Weights (.safetensors)<br/>+ .config.json (stage_meta)"]
    EXP --> GS["gorgon-serve (Rust/Candle)<br/>SuffixDecoding -> Soft-MTP + ReplaySSM"]
    GS --> GATE["Stage 6 Parity &amp; Cascade Gate<br/>(<=1e-4 fp32, exact greedy/sampled, tau, tok/s)"]
```

## Key Design Decisions

### 1. Zero-Overhead Frozen-Trunk Soft-MTP KL Gradient Recovery

In `forward_with_mtp` (`src/model/cuda_backend.py` and `src/model/mlx_backend.py`), Soft-MTP computes:
- `h_trunk = self.norm_f(self._run_layers(ids, embed, seg))`
- For each depth `k in 1..K`: `mtp_logit, next_h = mtp_block(h_in, e_in, shared_embedding_weight=shared_weight, ...)`
- Straight-through shift: `delta_k = c_k * (sg(next_h) - next_h)` padded by `k` on the left, accumulated into `kl_shift`.
- `h_ntp = f32(h_trunk) + kl_shift`, `logits = self._head(h_ntp)`.

When `detach_trunk=True` is passed to `forward_with_mtp`:
- **PyTorch (`cuda_backend.py`):** `h_trunk = h_trunk.detach()` and `embed = embed.detach()` (or trunk forward runs under `torch.no_grad()` when `not torch.is_grad_enabled()` is avoided for `mtp_blocks`, i.e., `with torch.no_grad():` around embedding + `_run_layers` + `norm_f`). `next_h` still carries `requires_grad=True` from `mtp_blocks`, so `h_ntp = _f32(h_trunk) + kl_shift` and `self._head(h_ntp)` STILL propagate the exact cancellation gradient `-c_k * (q_t - e_{y_t}) @ W_lm` into `next_h` and `mtp_blocks`!
- **MLX (`mlx_backend.py`):** `h_trunk = mx.stop_gradient(h_trunk)` and `embed = mx.stop_gradient(embed)`. `h_ntp = _f32(h_trunk) + kl_shift` propagates the exact same cancellation gradient into `mtp_blocks` when differentiated by `nn.value_and_grad(model, loss_fn)`.

```mermaid
sequenceDiagram
    participant Trunk as Frozen Trunk (no_grad / stop_gradient)
    participant MTP as Trainable mtp_blocks.*
    participant Head as Frozen Shared LM Head (W_lm)
    participant Loss as Masked SFT Loss (loss_next + lam * sum loss_k)

    Trunk->>MTP: h_trunk (detached), embed (detached)
    MTP->>MTP: mtp_logit_k, next_h_k = mtp_block_k(h_in, e_in, W_lm)
    MTP->>Head: h_ntp = h_trunk + sum_k c_k * (sg(next_h_k) - next_h_k)
    Head->>Loss: logits (NTP), aux_logits (MTP)
    Loss-->>MTP: d(loss_next)/d(next_h_k) + lam * d(loss_k)/d(next_h_k) = lam * (p_k - q_t) @ W_lm
    Note over Trunk: Zero trunk gradients, zero trunk activation retention
```

**Configurable `mtp_ce_weight` vs `mtp_soft_kl_weight`:**
- Existing Soft-MTP uses `alpha = mtp_soft_kl_weight in [0.0, 1.0]` to form the convex combination `(1 - alpha) * CE + alpha * KL` scaled by `mtp_loss_weight`.
- To also allow explicit `mtp_ce_weight >= 0.0` alongside `mtp_soft_kl_weight` (e.g., `mtp_soft_kl_weight=1.0, mtp_ce_weight=0.0` for pure KL, or `mtp_soft_kl_weight=1.0, mtp_ce_weight=0.2` for `KL + 0.2 * CE`):
  - Let `w_kl = alpha * lam` and `w_ce = (1 - alpha) * lam` by default (preserving 100% byte-identity when `mtp_ce_weight is None`).
  - When `mtp_ce_weight` is explicitly passed (`>= 0.0`), the effective MTP auxiliary CE scale is `w_total = alpha * lam + mtp_ce_weight` and the straight-through cancellation scale is `c_k = (alpha * lam) * (M_0 / M_k)`. Because `w_total * (p_k - e_y) - (alpha * lam) * (q - e_y) = (alpha * lam) * (p_k - q) + mtp_ce_weight * (p_k - e_y)`, this recovers the exact weighted sum `alpha * lam * KL(sg(q) || p_k) + mtp_ce_weight * CE(y, p_k)` with zero extra vocab-sized allocations!

**Parameter freezing (`freeze_trunk=True`):**
- **CUDA/PyTorch (`src/model/cuda_train_step.py`):**
  - Collect only `mtp_params = [p for n, p in model.named_parameters() if n.startswith("mtp_blocks.")]` (fail fast with `ValueError` if empty / `mtp_depth < 1`).
  - Temporarily/explicitly freeze non-MTP parameters (`requires_grad=False`) or ensure `_accumulate_and_step` only clips/steps `mtp_params`, and pass `detach_trunk=True` to `model.forward_with_mtp`.
  - Skip MoE `balancer` updates and `moe_seq_aux_loss` when `freeze_trunk=True` so trunk routing biases remain bit-identical.
- **MLX (`src/model/mlx_train_step.py`):**
  - Validate `getattr(model.config, "mtp_depth", 0) > 0` and `len(getattr(model, "mtp_blocks", ())) > 0`.
  - Freeze all non-`mtp_blocks` parameters via `model.freeze(recurse=True)` followed by `model.mtp_blocks.unfreeze(recurse=True)` (restoring prior trainable state or keeping trunk frozen for the step factory), pass `detach_trunk=True` to `model.forward_with_mtp`, and disable `balancer` / `moe_seq_aux_loss` so trunk weights and MoE biases remain bit-identical.

### 2. Detached MTP Head Attachment (`allow_missing_mtp=True`)

- `src/train/checkpoint.py::load_weights(model, path, *, keep_engram_int8=False, allow_missing_mtp=False)` forwards `allow_missing_mtp` to `model._load_portable(...)`.
- **`CUDAMambaModel._load_portable`:** When `allow_missing_mtp=True`, calls `load_state_dict(tensors, strict=False)` and explicitly asserts that `unexpected_keys == []` and every key in `missing_keys` starts with `"mtp_blocks."` (otherwise raises `RuntimeError` / `ValueError`). This guarantees `0.1.0` checkpoints (`mtp_depth: 0`) attach freshly initialized `mtp_blocks.*` safely without hiding any trunk key mismatch.
- **`MLXMambaModel._load_portable`:** Validates that no unexpected keys exist when `allow_missing_mtp=True` and updates the matching trunk parameter leaves cleanly, leaving freshly initialized `mtp_blocks.*` intact.
- When `mtp_blocks.*` keys ARE present in the checkpoint (`0.5.0` pretrain-initialized MTP `#605`), they are loaded verbatim and fine-tuned on-policy.

### 3. Portable On-Policy Rollout Collector (`src/train/mtp_distill.py`)

Strictly above `src/model/interface.py` (pure Python stdlib + NumPy + existing portable modules; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

- **Prompt ingestion:** Loads clean-license prompt JSONL files (supporting `eval_sets/humaneval_ts/humaneval_ts.jsonl`, `eval_sets/code_recall/fixture_repo.jsonl`, ChatML `messages` JSONL, or `{id, prompt, category}` JSONL). Validates against `HARD_EXCLUDED_DATASETS` / rejects any external teacher-completion fields so only on-policy Gorgon rollouts are written.
- **Two rollout backends behind one collector interface:**
  1. `RolloutClient` (`--rollout-server http://... | unix://...`, `src/train/rollout_client.py`): calls `rollout_group(prompt_ids, group_size=..., max_new_tokens=..., temperature=..., top_k=..., top_p=..., eos_ids=..., seeds=..., return_logprobs=False, return_routing=False)`.
  2. In-process portable generator (`src/serve/generate.py` / `SessionStore`): runs `prefill` + `step` with deterministic `np.random.default_rng(seed)` sampling (`temperature`, `top_k`, `top_p`, `eos_ids`).
- **Token-budget control:** Streams prompts (cycling deterministically with distinct per-sample seeds if prompt set is smaller than budget) until `collected_completion_tokens >= target_tokens` (configurable; default `100_000_000` for Stage 6 production `50M–150M`, e.g., `512` for local smoke).
- **Output format:** Atomic JSONL records with `{prompt_id, category, prompt_ids, completion_ids, input_ids, target_ids, mask, finish_reason, seed}` + companion `rollout_manifest.json` recording checkpoint path/SHA-256, total prompt/completion tokens, category counts (`code`, `think`, `repo_edit`, `tool_call`), sampling params, and `on_policy: true`.
- **Portable microbatch builder:** Packs/pads `(input_ids, target_ids, mask)` into fixed `seq_len` micro-batches with `mask=0` on prompt/pad tokens and `mask=1` strictly on generated on-policy completion tokens (response-only distillation).

### 4. CLI Driver (`scripts/train_mtp_draft.py`)

Flags and subcommands (`--mode {collect,train,all}`):
- `--config <yaml>` (e.g., `config/code-small-moe.yaml`, `config/gorgon-0.1.0.yaml`)
- `--checkpoint <weights.safetensors>` (post-trained trunk; may have `mtp_depth: 0` or `>= 1`)
- `--mtp-depth <int>` (default `1` if config has `0`, else config's `mtp_depth`)
- `--mtp-soft-kl-weight <float>` (default `1.0`)
- `--mtp-ce-weight <float>` (optional; default `None` -> convex combination via `mtp_soft_kl_weight`)
- `--mtp-loss-weight <float>` (default `1.0` when trunk is frozen so effective LR is direct)
- `--prompts <jsonl>` (default clean-license code/reasoning prompt set), `--rollout-server <url>` (optional `RolloutClient` offload), `--rollout-out <jsonl>`, `--target-tokens <int>`, `--max-new-tokens <int>`, `--temperature <float>`, `--top-k <int>`, `--top-p <float>`, `--group-size <int>`
- `--backend {auto,mlx,cuda}`, `--steps <int>`, `--batch-size <int>`, `--seq-len <int>`, `--lr <float>`, `--grad-clip <float>`, `--seed <int>`
- `--output <distilled_weights.safetensors>` (atomically writes `safetensors` + `.config.json` with `mtp_depth >= 1`, `mtp_soft_kl_weight`, and `stage_meta={"stage": "stage6_mtp_self_distill", ...}`)
- `--verify-trunk-invariance` (default `True`: verifies SHA-256 / exact bit-equality of trunk tensors before and after distillation).

### 5. Stage 6 `gorgon-serve` Lossless Parity & Cascade Benchmark Gate

- **Weight compatibility:** `scripts/train_mtp_draft.py` exports standard portable `safetensors` (`mtp_blocks.{k}.{norm_h,norm_e,proj,layer.*,norm_f}.*`) + `.config.json` with `mtp_depth >= 1`. `gorgon-serve`'s `CandleGorgonEngine::from_safetensors` loads `mtp_blocks` directly with `0` missing keys.
- **Rust `gorgon-serve` parity & cascade verification (`harness/crates/gorgon-serve/src/speculative.rs` / `tests/`):**
  - Verify `CandleGorgonEngine` loaded from exported `Soft-MTP` `safetensors` achieves `<= 1e-4` rel fp32 logit parity between `ReplaySSM` `verify_block` + `commit_verify_block` and unspeculated `step` decode.
  - Verify exact token-for-token lossless equivalence for BOTH greedy (`temperature = 0.0`) AND deterministic-seed sampled (`temperature > 0.0`, shared PRNG stream) decoding through `SpeculativeDecoder` (`SuffixDecoding -> Soft-MTP` cascade).
  - Expose/verify per-source acceptance telemetry (`suffix_drafted`, `suffix_accepted`, `mtp_drafted`, `mtp_accepted`, overall `tau`, `tok/s`).
- **Python benchmark bridge (`src/eval/mtp_code_bench.py`, `scripts/eval_mtp_code_bench.py`):**
  - Add optional `--gorgon-serve-url` / cascade benchmark summary support so Stage 6 reports record `tau` (mean accepted tokens per round), `SuffixDecoding` vs `Soft-MTP` acceptance breakdown, lossless greedy/sampled verification status, and tok/s speedup into `results/mtp_stage6_benchmark.json`.

## Exact File Inventory

| File | Action | Purpose |
|------|--------|---------|
| `src/model/interface.py` | Modify | Add `detach_trunk: bool = False` keyword argument to `ModelInterface.forward_with_mtp` |
| `src/model/cuda_backend.py` | Modify | Implement `detach_trunk` in `forward_with_mtp` and `allow_missing_mtp` in `_load_portable` |
| `src/model/mlx_backend.py` | Modify | Implement `detach_trunk` in `forward_with_mtp` and `allow_missing_mtp` in `_load_portable` |
| `src/model/cuda_train_step.py` | Modify | Add `freeze_trunk: bool = False` and `mtp_ce_weight: Optional[float] = None` to `make_sft_train_step` (and `make_train_step`) |
| `src/model/mlx_train_step.py` | Modify | Add `freeze_trunk: bool = False` and `mtp_ce_weight: Optional[float] = None` to `make_sft_train_step` (and `make_train_step`) |
| `src/train/checkpoint.py` | Modify | Add `allow_missing_mtp: bool = False` to `load_weights` |
| `src/train/mtp_distill.py` | Create | Portable on-policy rollout collector (`RolloutClient` + in-process), response-masked batching, trunk-invariance verification, Stage 6 metadata helpers |
| `scripts/train_mtp_draft.py` | Create | Stage 6 CLI driver (`collect` / `train` / `all`) for frozen-trunk `Soft-MTP` self-distillation & `safetensors` export |
| `src/eval/mtp_code_bench.py` | Modify | Add Stage 6 cascade telemetry fields (`tau`, suffix/MTP breakdown, sampled lossless check) |
| `scripts/eval_mtp_code_bench.py` | Modify | Support Stage 6 distilled checkpoint evaluation & optional `gorgon-serve` parity/cascade benchmark |
| `harness/crates/gorgon-serve/src/speculative.rs` | Modify | Track `SuffixDecoding` vs `Soft-MTP` draft/accept source counters and add greedy + sampled lossless cascade & `ReplaySSM` `<= 1e-4` parity tests |
| `tests/test_import_guard.py` | Modify | Register `src.train.mtp_distill` in `PORTABLE_MODULES` |
| `tests/test_mtp_self_distill.py` | Create | Unit & integration tests: frozen-trunk gradient masking & bit-exact trunk invariance (MLX + CUDA), MLX/CUDA fp32 gradient parity, `allow_missing_mtp=True` attachment, portable rollout collector (`RolloutClient` mock + in-process), `scripts/train_mtp_draft.py` E2E on `code-small-moe`-shaped / toy configs, and `gorgon-serve` exported weight load + lossless parity |
| `docs/benchmarks.md` | Modify | Record Stage 6 `Soft-MTP` self-distillation & `gorgon-serve` cascade benchmark provenance (local + hardware-pending `0.1.0` 30B) |
| `docs/feature-matrix.md` | Modify | Update `MODEL-13` / `MODEL-18` or add `POST-14` row for Stage 6 on-policy `Soft-MTP` self-distillation (`#595`) |
| `docs/test-plan.md` | Modify | Mirror `docs/feature-matrix.md` row with unit, integration, E2E, edge cases, and hardware-pending gaps |
