# training/mvp-sft-scaled-reasoning Specification

## Purpose

Define the scaled MVP post-training SFT orchestration, 32k-context driver overrides, strict ChatML and tool-calling schema validation, 1,000-dialogue held-out adherence gate, and 32k multi-file repository context retention verification for GitHub issue #433.

## ADDED Requirements

### Requirement: 32k Long-Context SFT Driver Overrides in Single Trainer
`scripts/sft.py` SHALL remain the single SFT training driver and SHALL accept optional `--seq-len` and `--rope-base` CLI overrides so MVP SFT runs targeting `config/code-large-v2.yaml` can scale from base `seq_len=2048` / `rope_base=10000.0` to `seq_len=32768` / `rope_base=1000000.0` without duplicating training loops or YAML config files.

#### Scenario: Explicit 32k seq-len and rope-base overrides configure SFTLoader and model config
- **WHEN** `scripts/sft.py` is invoked with `--seq-len 32768 --rope-base 1000000.0`
- **THEN** the loaded `MambaConfig` is updated with `seq_len=32768` and `rope_base=1000000.0`, `max_len` defaults to `32768` when `--max-len` is omitted, and `SFTLoader` receives `seq_len=32768`

#### Scenario: Invalid seq-len or rope-base overrides fail fast
- **WHEN** `scripts/sft.py` receives `--seq-len <= 0` or a non-positive/non-finite `--rope-base`
- **THEN** the driver raises a descriptive `ValueError` before loading corpus records or initializing a backend model

### Requirement: Strict Tool-Calling Schema Enforcement and Clean-License Multi-File Repo Sources
`src/data/dual_mode_sft.py` SHALL enforce strict `<tool_call>` schema validation via `validate_tool_calls_in_turn()` and `validate_dual_mode_record()`, and SHALL provide clean-license CC0 `mvp_repo` records spanning multi-file repository reasoning, code refactoring, test synthesis, architecture Q&A, and tool-calling dialogues.

#### Scenario: Valid tool calls pass schema and placement checks
- **WHEN** an assistant turn emits `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` after `</think>` matching a tool declared in the system turn's `<tools>[...]</tools>` block with all required parameters present
- **THEN** `validate_tool_calls_in_turn()` returns an empty violation list and `validate_dual_mode_record()` succeeds

#### Scenario: Unknown tool, missing required argument, unclosed tag, or tool call inside think block fails validation
- **WHEN** an assistant turn emits an unclosed `<tool_call>`, malformed JSON, an undeclared tool name, a missing required parameter, a live-LSP tool name (`tsserver`/`tsc`/`lsp`), or a `<tool_call>` inside `<think>...</think>`
- **THEN** `validate_tool_calls_in_turn()` returns descriptive violation messages and `validate_dual_mode_record()` raises `ValueError`

#### Scenario: Clean-license mvp_repo source builds valid 32k dual-mode corpus
- **WHEN** `compose_dual_mode_sources(["mvp_repo", "handauthored"])` is passed to `build_dual_mode_sft(..., seq_len=32768, max_seq_len=32768)`
- **THEN** every emitted record passes `assert_dataset_allowed()`, canary decontamination, ChatML validation, dual-mode `<think>` validation, and tool-call schema validation, writing a balanced `dual_mode.jsonl` and `dual_mode-manifest.json` with `chat_eos == "<|im_end|>"` and `seq_len == 32768`

### Requirement: MVP SFT Plan Validation and Deterministic Launch Orchestration
The portable orchestrator (`src/train/mvp_sft.py`, CLI `scripts/mvp_sft.py`) SHALL validate MVP SFT plans targeting `config/code-large-v2.yaml` at 32k context (`seq_len >= 32768` unless explicitly overridden for short-context smoke tests) and emit exact reproducible `scripts/sft.py` launch commands without importing hardware backends above the seam.

#### Scenario: Valid MVP SFT plan emits deterministic 32k scripts/sft.py command
- **WHEN** `MVPSFTPlan` is validated with `config/code-large-v2.yaml`, `seq_len=32768`, `rope_base=1_000_000.0`, an MVP base `--init` checkpoint path, and valid SFT hyperparameters
- **THEN** `validate()` returns the effective `MambaConfig` and `build_sft_command()` returns a deterministic `scripts/sft.py --config ... --seq-len 32768 --rope-base 1000000.0 --corpus-form ...` invocation

#### Scenario: Short context without override or invalid hyperparameters fail fast
- **WHEN** `MVPSFTPlan` specifies `seq_len < 32768` with `allow_short_context=False`, or `max_len > seq_len`, or non-positive `base_lr`/`grad_clip`/`rope_base`, or a packed pretraining form (`reasoning-packed`)
- **THEN** `validate()` raises a descriptive `ValueError`

### Requirement: 100% ChatML and Tool-Calling Schema Adherence Across 1,000 Held-Out Dialogues
`src/train/mvp_sft.py` SHALL provide `build_held_out_dialogue_battery(n_dialogues=1000, seed=42)` and `evaluate_chatml_and_tool_battery()` (exposed via `scripts/mvp_sft.py verify`) to evaluate 1,000 deterministic held-out dialogues under `AdaptiveReasoningGate` (#362) spanning code refactoring, test synthesis, multi-file architecture Q&A, tool-calling/abstention, and direct/FIM completions.

#### Scenario: Compliant model achieves 100% ChatML and tool-calling adherence across 1,000 dialogues
- **WHEN** `evaluate_chatml_and_tool_battery()` runs on 1,000 held-out dialogues against a compliant model
- **THEN** the report records `n_dialogues == 1000`, `chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`, `reasoning_activation_rate == 1.0`, `direct_think_leakage_count == 0`, and `passed == True`

#### Scenario: Any single ChatML, tool-schema, or reasoning-gate violation fails strict verification
- **WHEN** even 1 of the 1,000 held-out dialogues emits malformed ChatML, misses `<|im_end|>`, calls an invalid/missing-arg tool, emits an unclosed `<think>`, or leaks `<think>`/`</think>` on a direct/FIM prompt
- **THEN** `evaluate_chatml_and_tool_battery()` records the violation, sets `passed == False`, and `scripts/mvp_sft.py verify --strict` exits with code 1

### Requirement: Robust Multi-File Repository Context Retention Up to 32k Tokens
`src/train/mvp_sft.py` SHALL provide `build_multifile_context_probes()` and `evaluate_multifile_context_retention()` (exposed via `scripts/mvp_sft.py verify`) to test cross-file symbol and fact retention across multi-file repository windows scaling up to `32,768` tokens with target facts distributed across beginning, middle, and end file positions.

#### Scenario: Model retains cross-file repository facts up to 32,768 tokens
- **WHEN** `evaluate_multifile_context_retention()` evaluates multi-file repository probes across tiers up to `32,768` tokens against a model that recalls cross-file symbols and facts at every depth and position
- **THEN** the report records `max_verified_context_tokens >= 32768`, `overall_retention_rate >= min_retention_rate` (default `1.0`), `chatml_adherence_rate == 1.0`, and `passed == True`

#### Scenario: Context degradation before 32,768 tokens fails strict verification
- **WHEN** a model loses cross-file fact recall above a lower context threshold (e.g., `context_retention_limit=16384`) on the 32k probe tier
- **THEN** `evaluate_multifile_context_retention()` records the failed probe(s), sets `retention_rate < min_retention_rate`, sets `passed == False`, and `scripts/mvp_sft.py verify --strict` exits with code 1
