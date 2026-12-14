# training/poc-sft-dual-mode-gate Specification

## Purpose

TBD - created by archiving change poc-sft-dual-mode-gate. Update Purpose after archive.

## Requirements

### Requirement: Complete Reasoning Tag Suppression During FIM / Direct Completions
`src/serve/generate.py::AdaptiveReasoningGate` SHALL suppress both opening (`think_token_ids`) and closing (`think_close_ids`) reasoning tokens to `-inf` whenever the gate operates in `direct` or FIM mode, while preserving bounded `<think>...</think>` trace generation in `reasoning` mode.

#### Scenario: FIM prompt suppresses both opening and closing think tokens
- **WHEN** `AdaptiveReasoningGate.filter_logits` is called for a prompt containing a FIM prefix sentinel (`is_fim=True`) or explicit `mode="direct"`
- **THEN** every token ID in `think_token_ids` and every token ID in `think_close_ids` is masked to `-inf`, while non-reasoning logits remain unchanged

#### Scenario: Reasoning mode permits balanced trace and forbids reopening after close
- **WHEN** `AdaptiveReasoningGate` runs on a non-FIM ChatML instruction prompt with `max_reasoning_tokens=N`
- **THEN** `<think>` is permitted initially, `</think>` is forced once `N` reasoning tokens are emitted, and `<think>` is masked to `-inf` after `</think>` has been recorded

### Requirement: Small MoE POC SFT Plan Validation and Launch Orchestration
The portable orchestrator (`src/train/poc_sft.py`, CLI `scripts/poc_sft.py`) SHALL validate POC SFT plans targeting `config/code-small-moe.yaml` (or any valid MoE/hybrid YAML config), verify ChatML `<|im_end|>` and dual-mode corpus settings, and emit deterministic `scripts/sft.py --corpus-form dual_mode` launch commands without importing hardware backends above the seam.

#### Scenario: Valid Small MoE POC SFT plan emits deterministic scripts/sft.py command
- **WHEN** `POCSFTPlan` is validated with `config/code-small-moe.yaml`, a Small MoE `--init` checkpoint path, a dual-mode corpus directory, and valid SFT hyperparameters (`base_lr`, `batch_size`, `grad_accum`, `epochs`)
- **THEN** validation succeeds and `build_sft_command()` returns a reproducible `scripts/sft.py --config ... --data ... --corpus-form dual_mode --init ... --out ...` invocation

#### Scenario: Invalid SFT plan parameters fail fast before training
- **WHEN** `POCSFTPlan` specifies a non-positive `base_lr`, `batch_size`, `grad_accum`, `epochs`, or a `max_len` exceeding the model config's `seq_len`
- **THEN** plan validation raises a descriptive `ValueError`

### Requirement: Dual-Mode Prompt Battery Format Compliance and Sub-Second FIM Latency Gate
The orchestrator SHALL provide `evaluate_dual_mode_battery()` (and CLI `scripts/poc_sft.py verify`) to run a curated FIM, multi-turn refactor/bugfix, and direct codegen prompt battery under `AdaptiveReasoningGate`, enforcing 100% strict ChatML and dual-mode format compliance (zero FIM `<think>`/`</think>` leakage, balanced `<think>...</think>` on complex prompts) and sub-second FIM completion latency (`fim_p95_latency_ms < 1000.0 ms`).

#### Scenario: Compliant dual-mode model passes 100% format compliance and sub-second FIM gate
- **WHEN** `evaluate_dual_mode_battery()` executes against a model whose FIM completions emit zero `<think>`/`</think>` tokens in under `1000 ms` and whose complex refactor/bugfix completions emit balanced `<think>...</think>` traces followed by non-empty code terminating cleanly on `<|im_end|>`
- **THEN** the returned report records `format_compliance_rate == 1.0`, `fim_think_leakage_count == 0`, `complex_reasoning_activation_rate == 1.0`, `fim_p95_latency_ms < 1000.0`, and `passed == True`

#### Scenario: Leaked think token on FIM or malformed ChatML fails strict verification
- **WHEN** any FIM completion contains `<think>` or `</think>`, or any complex prompt emits an unclosed `<think>` tag, missing answer content, or invalid ChatML turn framing
- **THEN** `evaluate_dual_mode_battery()` records the specific per-prompt violation(s), sets `format_compliance_rate < 1.0`, sets `passed == False`, and `scripts/poc_sft.py verify --strict` exits with a non-zero exit code

#### Scenario: Slow FIM completion exceeding latency budget fails strict verification
- **WHEN** FIM completions exceed the configured `max_fim_latency_ms` threshold (default `1000.0 ms`)
- **THEN** `evaluate_dual_mode_battery()` sets `fim_latency_passed == False` and `passed == False`, and `scripts/poc_sft.py verify --strict` exits with a non-zero exit code
