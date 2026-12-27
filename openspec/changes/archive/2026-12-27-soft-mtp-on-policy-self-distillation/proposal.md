# Proposal: Post-RLVR On-Policy Self-Distillation of Soft-MTP Draft Head

## Context & Problem

GitHub issue **#595** (`[0.1.0 / Stage 6] Post-RLVR on-policy self-distillation of Soft-MTP draft head`).

Gorgon's sequential Multi-Token Prediction (`Soft-MTP`) speculative decoding head (`#356`, `#446`, `#463`) and `gorgon-serve`'s cascaded `SuffixDecoding -> Soft-MTP` + `ReplaySSM` speculative verifier (`#552`, `#575`) are already implemented, but two gaps prevent high-acceptance (`τ`) speculative decoding on post-trained `0.1.0` checkpoints:

1. **Distribution shift after Stage 4 post-training (`#574`, `#592`):** Pretrained MTP heads (`0.5.0`, `#605`) are trained on base pretraining text, whereas Stage 4 SFT + RLVR + DPO shifts the target policy toward `<think>` reasoning traces, structured code edits, and `<tool_call>` payloads.
2. **Detached draft-head attachment for `0.1.0` (`mtp_depth: 0`):** The frozen `0.1.0` pretraining config (`config/gorgon-0.1.0.yaml`) trains the trunk with `mtp_depth: 0` to maximize pretraining MFU. A Stage 6 self-distillation pass must be able to attach freshly initialized `Soft-MTP` heads (`mtp_depth >= 1`) to a frozen `mtp_depth: 0` trunk and distill them strictly on-policy without modifying a single trunk weight.

Running a cheap, frozen-trunk on-policy self-distillation pass over `50M–150M` tokens of self-generated `<think>` reasoning, code edits, and tool calls realigns the `Soft-MTP` draft head with the exact post-RLVR target distribution using zero external or proprietary teacher data.

## Affected Issues

- **Primary:** `#595` — `[0.1.0 / Stage 6] Post-RLVR on-policy self-distillation of Soft-MTP draft head`
- **Related:** `#446` (MTP real-code acceptance benchmark), `#463` (Soft-MTP KL gradient recovery), `#552` / `#575` (`gorgon-serve` `ReplaySSM` & `SuffixDecoding -> Soft-MTP` cascade), `#574` / `#592` (Stage 4 RLVR/DPO post-training), `#605` (`0.5.0` pretrain-initialized MTP), `#608` (`RolloutClient` offload to `gorgon-serve`).

## Scope (In Scope)

1. **Frozen-trunk `Soft-MTP` backend support (MLX + CUDA/CPU):**
   - Extend `ModelInterface.forward_with_mtp` (`src/model/interface.py`), `CUDAMambaModel.forward_with_mtp` (`src/model/cuda_backend.py`), and `MLXMambaModel.forward_with_mtp` (`src/model/mlx_backend.py`) with `detach_trunk: bool = False` so frozen-trunk distillation skips backprop through the backbone while preserving exact zero-overhead straight-through Soft-MTP KL gradient recovery (`mtp_soft_kl_weight`).
   - Extend `make_sft_train_step` (and `make_train_step`) in `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` with `freeze_trunk: bool = False` and optional `mtp_ce_weight: Optional[float] = None` so only `mtp_blocks.*` parameters receive gradients and optimizer updates (trunk weights remain bit-identical).
   - Extend `src/train/checkpoint.py::load_weights` and backend `_load_portable` hooks with `allow_missing_mtp: bool = False` to attach freshly initialized `mtp_blocks.*` heads onto an `mtp_depth: 0` trunk checkpoint while failing fast on any missing trunk key or unexpected key.
2. **Portable on-policy rollout collector (`src/train/mtp_distill.py`):**
   - Strictly portable above `src/model/interface.py` (zero `torch`/`mlx`/`bitsandbytes` imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
   - Samples configurable token budgets (`50M–150M` production default; small budgets for local smoke) of on-policy completions from a post-trained Gorgon checkpoint over clean-license coding, `<think>` reasoning, repo-edit, and tool-calling prompts (zero external/proprietary teacher data).
   - Supports both remote/local `gorgon-serve` offload via `RolloutClient` (`--rollout-server`, `#608`) and in-process portable generation (`src/serve/generate.py` / `SessionStore`).
   - Emits SFT-compatible JSONL rollout shards (`prompt_ids`, `completion_ids`, `mask`, provenance metadata) for masked Soft-MTP distillation.
3. **Frozen-trunk distillation CLI (`scripts/train_mtp_draft.py`):**
   - End-to-end driver supporting `collect`, `train`, and `all` modes across MLX and CPU/CUDA backends (`config/code-small-moe.yaml`, `config/gorgon-0.1.0.yaml`, and toy smoke configs).
   - Supports both pretrain-initialized MTP heads (`0.5.0` `#605`) and detached draft heads attached to `mtp_depth: 0` trunks (`0.1.0`).
   - Exports distilled `safetensors` + `.config.json` sidecar (with `stage_meta` provenance) directly loadable by `gorgon-serve`.
4. **Stage 6 `gorgon-serve` lossless parity & cascade benchmark gate:**
   - Verify exported distilled `Soft-MTP` weights load cleanly in `gorgon-serve` (`0` missing keys) and satisfy `ReplaySSM` `<= 1e-4` rel fp32 parity + exact greedy and deterministic-seed sampled lossless equivalence against unspeculated decode.
   - Extend `src/eval/mtp_code_bench.py` / `scripts/eval_mtp_code_bench.py` (and `gorgon-serve` Rust tests) with acceptance-rate (`τ`) and `SuffixDecoding -> Soft-MTP` cascade tok/s benchmarking + JSON provenance output.
   - Update `docs/benchmarks.md`, `docs/feature-matrix.md`, and `docs/test-plan.md` with local `config/code-small-moe.yaml` + `gorgon-serve` synthetic-weight results and honest hardware-pending notes for live `0.1.0` 30B Stage 4 weights (`#574`).

## Non-Goals

- Running a live multi-GPU cloud training job on `0.1.0` 30B Stage 4 weights (`#574` weights are not yet trained; cloud execution is documented as hardware-pending).
- Training or distilling from any external or proprietary teacher model (strictly on-policy Gorgon self-distillation over clean-license prompts).
- Modifying trunk weights, MoE routing biases, or Engram tables during Stage 6 draft-head distillation.
- Changing `config/gorgon-0.1.0.yaml` pretraining defaults (`mtp_depth: 0` remains unchanged for Stage 3 pretraining).
- Targeting the retired `swift/engine/` track.
