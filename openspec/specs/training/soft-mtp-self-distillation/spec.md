## Purpose
Define Stage 6 post-RLVR on-policy self-distillation of the Soft-MTP speculative decoding draft head (`#595`), including frozen-trunk KL gradient recovery, detached MTP head attachment, clean-license on-policy rollout collection, and `gorgon-serve` `SuffixDecoding -> Soft-MTP` cascade lossless verification.

# training/soft-mtp-self-distillation Specification

## Purpose

Stage 6 post-RLVR on-policy self-distillation of Gorgon's `Soft-MTP` speculative decoding draft head (`#595`), realigning draft predictions with the post-trained target policy using a frozen trunk, zero external teacher data, and lossless `gorgon-serve` `SuffixDecoding -> Soft-MTP` + `ReplaySSM` serving verification.

## Requirements

### Requirement: Portable On-Policy Rollout Collection
The Stage 6 rollout collector (`src/train/mtp_distill.py`) SHALL remain strictly portable above `src/model/interface.py` (zero `torch`, `mlx`, or `bitsandbytes` imports, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and collect on-policy completions strictly from a Gorgon checkpoint over clean-license coding, `<think>` reasoning, repository-edit, and tool-calling prompts.

#### Scenario: In-process on-policy rollout collection respects token budget
- **WHEN** the collector runs in-process against a Gorgon model and clean-license prompts with a configured `--target-tokens` budget
- **THEN** it generates completions strictly from the Gorgon model via portable `SessionStore` / generation primitives
- **AND** stops once the collected completion token count meets or exceeds `--target-tokens`
- **AND** writes SFT-compatible JSONL records with `mask = 0` on prompt tokens and `mask = 1` on completion tokens plus a provenance manifest recording `on_policy: true`

#### Scenario: RolloutClient offload collects completions from gorgon-serve
- **WHEN** the collector is invoked with `--rollout-server` pointing to a `gorgon-serve` HTTP or Unix-domain-socket endpoint
- **THEN** it delegates grouped rollout generation to `src/train/rollout_client.py::RolloutClient.rollout_group`
- **AND** emits the same response-masked JSONL schema and provenance manifest as the in-process path

#### Scenario: External or proprietary teacher datasets are rejected
- **WHEN** the collector is given a dataset identifier in `HARD_EXCLUDED_DATASETS` or pre-baked external teacher completions
- **THEN** it raises a `ValueError` before writing rollout artifacts

#### Scenario: Fresh-subprocess import guard passes
- **WHEN** `tests/test_import_guard.py` imports `src.train.mtp_distill` in a fresh Python subprocess
- **THEN** the import succeeds without loading `mlx`, `torch`, or `bitsandbytes`

### Requirement: Frozen-Trunk Soft-MTP Distillation Across MLX and CUDA/CPU
`make_sft_train_step` (and `make_train_step`) in `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py` SHALL support `freeze_trunk=True` and optional `mtp_ce_weight` with `forward_with_mtp(..., detach_trunk=True)`, training only `mtp_blocks.*` via zero-overhead straight-through Soft-MTP KL gradient recovery while leaving every trunk parameter and MoE routing bias bit-identical.

#### Scenario: Trunk weights and MoE biases remain bit-identical after distillation steps
- **WHEN** a model with `mtp_depth >= 1` and `mtp_soft_kl_weight = 1.0` runs multiple `freeze_trunk=True` steps on either MLX or CUDA/CPU
- **THEN** all `mtp_blocks.*` parameters update with finite gradients and decreasing distillation loss
- **AND** every non-`mtp_blocks` parameter (embeddings, mixer/attention/MoE layers, Engram tables, `norm_f`, `lm_head`) and every active MoE routing bias is bit-identical before and after training

#### Scenario: Frozen-trunk KL gradients match unfrozen Soft-MTP KL gradients in fp32
- **WHEN** identical weights, inputs, targets, and response masks are differentiated with `freeze_trunk=True, detach_trunk=True` versus unfrozen `Soft-MTP` (`mtp_soft_kl_weight = 1.0`) in fp32
- **THEN** the gradients arriving at every `mtp_blocks.*` parameter agree within `1e-4` relative tolerance
- **AND** CUDA/PyTorch and MLX frozen-trunk `mtp_blocks.*` gradients agree within `1e-4` relative tolerance

#### Scenario: Configurable mtp_ce_weight combines KL and CE without extra logit matrices
- **WHEN** `freeze_trunk=True` is invoked with `mtp_soft_kl_weight = 1.0` and a positive `mtp_ce_weight` (such as `0.25`)
- **THEN** the gradient on `mtp_blocks.*` matches `mtp_loss_weight * D_KL(sg(q_t) || p_{k,t}) + mtp_ce_weight * CE(y_t, p_{k,t})` within fp32 tolerance (`~1e-4` rel)
- **AND** no extra vocabulary-sized `(B, L, V)` logit tensors are allocated

#### Scenario: Model without active MTP heads fails fast under freeze_trunk
- **WHEN** `make_sft_train_step(..., freeze_trunk=True)` is called on a model with `mtp_depth < 1`
- **THEN** it raises `ValueError` immediately before executing any training step

### Requirement: Detached Draft-Head Attachment and Pretrain-Initialized MTP Support
`src/train/checkpoint.py::load_weights` and `scripts/train_mtp_draft.py` SHALL support both loading pretrain-initialized `mtp_blocks.*` weights (`0.5.0` `#605`) and attaching freshly initialized `mtp_blocks.*` draft heads onto a frozen trunk trained with `mtp_depth: 0` (`0.1.0` weights).

#### Scenario: Attaching detached MTP head to an mtp_depth=0 trunk checkpoint
- **WHEN** `load_weights(model, trunk_ckpt_path, allow_missing_mtp=True)` loads an `mtp_depth: 0` checkpoint into a model constructed with `mtp_depth >= 1`
- **THEN** all trunk weights load identically from the checkpoint and `mtp_blocks.*` retain their fresh initialization
- **AND** any missing trunk key or unexpected key still raises an error immediately

#### Scenario: Loading a pretrain-initialized MTP checkpoint preserves MTP weights
- **WHEN** `scripts/train_mtp_draft.py` loads a checkpoint that already contains `mtp_blocks.*` tensors
- **THEN** all `mtp_blocks.*` tensors are loaded verbatim as the starting point for on-policy self-distillation

#### Scenario: Exported distilled checkpoint carries Stage 6 provenance
- **WHEN** `scripts/train_mtp_draft.py` completes training and exports to `--output`
- **THEN** it writes an atomic portable `.safetensors` file and `.config.json` sidecar with `mtp_depth >= 1`, `mtp_soft_kl_weight`, and `stage_meta` recording `stage: "stage6_mtp_self_distill"`, rollout token count, and verified trunk invariance

### Requirement: Stage 6 gorgon-serve Lossless Parity and Cascade Benchmarking
Exported distilled `Soft-MTP` checkpoints SHALL load cleanly in Rust `gorgon-serve` (`0` missing keys), preserve lossless greedy and deterministic-seed sampled decoding under the `SuffixDecoding -> Soft-MTP` cascade with `ReplaySSM` `<= 1e-4` rel fp32 parity, and report acceptance (`τ`) and throughput telemetry.

#### Scenario: Distilled safetensors loads in gorgon-serve with ReplaySSM fp32 parity
- **WHEN** `gorgon-serve` (`CandleGorgonEngine`) loads a distilled `Soft-MTP` `.safetensors` + `.config.json` checkpoint exported by `scripts/train_mtp_draft.py`
- **THEN** weight loading succeeds with zero missing keys
- **AND** `ReplaySSM` `verify_block` + `commit_verify_block` logits agree with unspeculated `step` decode within `1e-4` relative tolerance in fp32

#### Scenario: SuffixDecoding to Soft-MTP cascade is lossless for greedy and sampled decoding
- **WHEN** `SpeculativeDecoder` runs with both `SuffixDecoding` and `Soft-MTP` active on greedy (`temperature = 0.0`) and deterministic-seed sampled (`temperature > 0.0`) decoding
- **THEN** the emitted token sequence is 100% token-for-token identical to unspeculated decoding with the same sampler stream
- **AND** per-source draft/accept counters (`suffix_drafted`, `suffix_accepted`, `mtp_drafted`, `mtp_accepted`) and aggregate `τ` (tokens per round) are reported

#### Scenario: Documentation reflects honest local vs hardware-pending provenance
- **WHEN** Stage 6 verification completes on local `config/code-small-moe.yaml` / synthetic weights while live `0.1.0` 30B Stage 4 weights (`#574`) are not yet trained
- **THEN** `docs/benchmarks.md`, `docs/feature-matrix.md`, and `docs/test-plan.md` record the exact measured local acceptance/cascade metrics and explicitly note that live `0.1.0` 30B Stage 6 numbers remain hardware-pending on `#574`
