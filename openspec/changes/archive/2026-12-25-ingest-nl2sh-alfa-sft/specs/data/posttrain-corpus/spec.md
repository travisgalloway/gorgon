# Delta Specification: data/posttrain-corpus

## ADDED Requirements

### Requirement: NL2SH-ALFA MIT Provenance and Held-Out Test Split Leakage Guard
The corpus registry SHALL register `westenfelder/NL2SH-ALFA` (`split="train"`, MIT license) as an approved clean-license Stage 4.1 SFT source and SHALL hard-exclude its 600-row `test` split from all training pipelines as `eval_only` so held-out CLI evaluation pairs never leak into SFT, DPO, or RLVR shards.

#### Scenario: Approved train split passes split guard while test split raises `ValueError`
- **WHEN** a caller checks `assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", "train")` versus `assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", "test")` (or passes `"westenfelder/NL2SH-ALFA:test"` to `assert_dataset_allowed`)
- **THEN** the `train` split is allowed and the `test` split raises `ValueError` citing `eval_only`

### Requirement: NL2SH-ALFA Stage 4.1 SFT Loader with Syntax and Safety Filtering
The SFT source pipeline SHALL provide an `nl2sh_alfa` loader streaming `westenfelder/NL2SH-ALFA` (`train` split only) that drops empty or malformed rows, validates shell syntax via `bash -n` (with graceful offline fallback if `bash` is unavailable), rejects destructive host commands (including `rm -rf /`, fork bombs, and raw block-device writes), formats a balanced mix of direct NL-to-Bash and `run_command` tool-call ChatML trajectories, and is wired into Stage 4.1 dual-mode SFT (`scripts/mvp_sft.py`).

#### Scenario: Syntax-invalid and destructive commands are filtered before emission
- **WHEN** `load_nl2sh_alfa` processes rows containing valid shell commands, unclosed-quote syntax errors, `rm -rf /`, fork bombs, or `dd of=/dev/sda`
- **THEN** only syntactically valid, non-destructive commands are emitted, tagged with `source="nl2sh_alfa"` and `license="mit"`

#### Scenario: Balanced direct and `run_command` tool-call ChatML formatting
- **WHEN** `load_nl2sh_alfa` emits multiple valid examples with default `tool_call_ratio=0.5`
- **THEN** it emits both direct NL-to-Bash assistant responses and `run_command` `<tool_call>` trajectories that render cleanly through `src/data/chat_template.py` and pass `validate_dual_mode_record`
