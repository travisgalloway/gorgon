# Design: Ingest `westenfelder/NL2SH-ALFA` (MIT) into Stage 4.1 SFT

## Context

See [proposal.md](proposal.md) for motivation (`#603`). All touched modules live strictly above the hardware seam (`src/model/interface.py`) with zero `mlx`/`torch`/`bitsandbytes` imports and zero live LSP coupling.

```mermaid
flowchart LR
    Reg["src/data/corpus_registry.py<br/>NL2SH_ALFA_TRAIN_SPEC (MIT)<br/>HELD_OUT_EVAL_SPLITS ('test')"] --> Guard["assert_dataset_split_allowed()"]
    Guard --> Loader["src/data/sft_sources.py<br/>load_nl2sh_alfa(split='train')"]
    Loader --> Filter["Shell Quality Gate<br/>empty/malformed + is_destructive_shell_command + bash -n"]
    Filter --> Fmt["Balanced Formatter (50/50)<br/>Direct NL->Bash & run_command <tool_call>"]
    Fmt --> Dual["src/data/dual_mode_sft.py<br/>DUAL_MODE_SOURCES + compose_dual_mode_sources"]
    Dual --> Stage4["scripts/mvp_sft.py build-data<br/>Stage 4.1 SFT (#574)"]
```

## Goals / Non-Goals

**Goals:**
- Enforce hard train/test split separation for `westenfelder/NL2SH-ALFA` at both the registry (`assert_dataset_split_allowed` / `HARD_EXCLUDED_DATASETS`) and loader (`load_nl2sh_alfa` rejecting any non-`train` split) layers.
- Never execute shell commands from training data; validate syntax solely via `bash -n -c <cmd>` with a bounded timeout and graceful fallback when `bash` is absent.
- Produce balanced direct NL-to-Bash and `run_command` tool-call trajectories using `src/data/chat_template.py` and `src/data/tool_sources.py` (`render_tool_system`, `format_tool_call`).
- Wire `nl2sh_alfa` into `DUAL_MODE_SOURCES` and `scripts/mvp_sft.py` for Stage 4.1 SFT (`#574`).

**Non-Goals:**
- Downloading or uploading remote Hugging Face shards during unit tests.
- Building a separate CLI eval harness for the 600-row held-out test split (that belongs to Stage 6 CLI eval).

## Decisions

1. **Split-aware leakage guard (`src/data/corpus_registry.py`):**
   - Add `HELD_OUT_EVAL_SPLITS: Mapping[str, Tuple[str, ...]] = {"westenfelder/nl2sh-alfa": ("test",)}` and add `"westenfelder/nl2sh-alfa:test"`, `"nl2sh-alfa:test"`, `"nl2sh-alfa/test"`, `"nl2sh_alfa_test"` to `HARD_EXCLUDED_DATASETS` / `_FORBIDDEN_SUBSTRINGS`.
   - Add `assert_dataset_split_allowed(dataset_id: str, split: Optional[str] = None)` which checks `assert_dataset_allowed(dataset_id)` and, when `split` is set, checks `assert_dataset_allowed(f"{dataset_id}:{split}")` plus `HELD_OUT_EVAL_SPLITS` (matching split prefixes like `"test[:100]"` or `"test+train"` so slice syntax cannot bypass the guard!).
   - Register `STAGE4_SFT_REGISTRY` / `NL2SH_ALFA_TRAIN_SPEC` (`SourceSpec` with `dataset="westenfelder/NL2SH-ALFA"`, `license="mit"`, `split="train"`).

2. **Destructive command & syntax gate (`src/data/sft_sources.py`):**
   - `is_destructive_shell_command(cmd: str) -> bool`: regex-based denylist blocking null bytes, `rm` with recursive+force targeting `/`, `/*`, `~`, `$HOME`, or `--no-preserve-root`, fork bombs (`:(){ :|:& };:` and variants), raw block-device writes (`dd ... of=/dev/(sd|hd|nvme|vd|xvd|disk|mmcblk)*`, redirects `> /dev/(sd|hd|nvme|vd|disk)*`, `mkfs*`, `wipefs`, `fdisk`, `parted`, `shred /dev/*`), recursive root `chmod`/`chown`, and host power commands (`shutdown`, `reboot`, `poweroff`, `halt`, `init 0/6`).
   - `validate_bash_syntax(cmd: str, *, check_syntax: bool = True) -> bool`: runs `bash -n -c <cmd>` (`timeout=2.0`, `stdin=DEVNULL`, never executes) when `bash` is on `PATH`; falls back to a pure-Python quote/bracket balance check if `bash` is unavailable.

3. **Balanced direct + `run_command` trajectory formatter (`src/data/sft_sources.py`):**
   - `RUN_COMMAND_TOOL_SCHEMA` matches `gorgon-tools`'s `run_command` schema (`cmd: array[string]` required, `timeout_secs: integer` optional).
   - `tool_call_ratio: float = 0.5` deterministically alternates direct (````bash\n...\n````) and `run_command` (`<tool_call>{"name": "run_command", "arguments": {"cmd": ["bash", "-lc", cmd]}}</tool_call>`) records, all tagged `source="nl2sh_alfa"`, `license="mit"`.

4. **Stage 4.1 SFT wiring (`src/data/dual_mode_sft.py`, `scripts/mvp_sft.py`):**
   - Add `"nl2sh_alfa"` to `DUAL_MODE_SOURCES` and `compose_dual_mode_sources` (validating each emitted record with `validate_dual_mode_record` as `MODE_DIRECT_CHAT`).
   - Expose `STAGE4_SFT_BLEND_SOURCES` in `scripts/mvp_sft.py` (including `"nl2sh_alfa"`) and allow `--sources ... nl2sh_alfa` on `scripts/mvp_sft.py build-data`.

## Risks / Trade-offs

- **HF split slice syntax bypass (`split="test[:10]"`)** → Normalize split strings in `assert_dataset_split_allowed` by splitting on `[`, `+`, `:`, and whitespace to catch any reference to `"test"`.
- **Subprocess overhead of `bash -n` on 40k rows** → Bounded by `timeout=2.0` per row; only invoked on non-empty, non-destructive rows, and unit tests can test both live `bash -n` and the offline fallback path.
