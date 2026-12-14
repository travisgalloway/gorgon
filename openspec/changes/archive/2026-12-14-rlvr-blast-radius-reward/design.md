# Design: RLVR Blast-Radius Verifier Reward Wiring (#439)

## Architecture & Data Flow

`scripts/rlvr.py` wires `--reward blast-radius` through the same fail-fast preflight, context-managed verifier, optional `MemoizedVerifier` cache, concurrent `score_rollouts`, and `group_advantages` pipeline used by the sibling static verifier families (#341–#348).

```mermaid
flowchart TD
    CLI["scripts/rlvr.py --reward blast-radius"] --> Parse["Parse CLI args<br/>(--blast-radius-toolchain, --blast-radius-timeout-s)"]
    Parse --> Preflight{"resolve_blast_radius_toolchain(toolchain)"}
    Preflight -- "None (tsc / pyright absent)" --> Exit["raise SystemExit naming missing tool<br/>(BEFORE backend/checkpoint load)"]
    Preflight -- "Found" --> Load["Load backend, config, --init weights, problems JSONL"]
    Load --> InitV["Instantiate BlastRadiusVerifier<br/>(wrap in MemoizedVerifier if --verifier-cache)"]
    InitV --> Loop["GRPO step loop"]
    Loop --> Extra["Forward extra_kwargs:<br/>repo, mutated_file, mutated_content, ground_truth"]
    Extra --> Score["score_rollouts -> BlastRadiusVerifier.reward"]
    Score --> GT{"Ground truth source"}
    GT -- "ground_truth / non-empty reference" --> ParseGT["Use explicit ground truth"]
    GT -- "empty reference + repo/mutated_*" --> Comp["run_compiler_diagnostics(tsc/in-process fallback)"]
    Comp -- "TimeoutExpired" --> Fallback["inprocess_blast_radius_diagnostics fallback"]
    ParseGT --> Metric["score_blast_radius_prediction (P/R/F1)"]
    Comp --> Metric
    Fallback --> Metric
    Metric --> Adv["group_advantages([rewards]) -> grpo_step"]
    Adv --> Telem["Write telemetry.json (verifier='blast_radius' + grpo)"]
```

## File-by-File Design

### 1. `src/train/verifiers/repository_context.py`
- **Add `resolve_blast_radius_toolchain(toolchain: str = "auto") -> list[str] | None`**:
  - Checks TypeScript compiler via `resolve_tsc()` (local `eval_sets/ts_error_injection/node_modules/.bin/tsc` + `node`) with fallback to `[shutil.which("tsc")]` when `tsc` is on `PATH`.
  - Checks Python type-checker via `[shutil.which("pyright")]` when `pyright` is on `PATH`.
  - Behavior by `toolchain`:
    - `"tsc"`: returns `tsc_cmd` or `None`.
    - `"pyright"`: returns `pyright_cmd` or `None`.
    - `"auto"`: returns `tsc_cmd or pyright_cmd` (returns `None` if neither is available).
    - Unknown value: raises `ValueError`.
- **Align `run_compiler_diagnostics`**:
  - Use the same `_resolve_tsc_command()` helper (local pinned `tsc` or `shutil.which("tsc")`) so preflight and runtime agree when `tsc` is installed on `PATH`.
  - Keep existing `except (subprocess.TimeoutExpired, OSError): pass` fallback to `inprocess_blast_radius_diagnostics(repo, mutated_file, mutated_content)`.
- **Minimal call-path hardening in `BlastRadiusVerifier.evaluate`** (preserving existing precision/recall/F1 scoring and anti-Goodhart rules unchanged):
  - Treat blank string `reference` (e.g. `""` passed by `scripts/rlvr.py` when a JSONL problem omits `"answer"`) as absent (`has_reference = reference is not None and (not isinstance(reference, str) or bool(reference.strip()))`) so evaluation falls through to `self.ground_truth_diagnostics(repo, mutated_file, mutated_content)`.
  - Guard `self.ground_truth_diagnostics(...)` with `except (subprocess.TimeoutExpired, TimeoutError):` to increment `self._n_timeouts` (reported in `telemetry()` as `"n_timeouts"`) and return `reward: 0.0, timed_out: True` cleanly instead of crashing a GRPO step.

### 2. `src/train/verifiers/__init__.py`
- Re-export `BlastRadiusVerifier`, `CallSiteLocation`, `inprocess_blast_radius_diagnostics`, `parse_predicted_locations`, `resolve_blast_radius_toolchain`, `run_compiler_diagnostics`, and `score_blast_radius_prediction` from `src.train.verifiers.repository_context` (matching sibling verifier families #341–#348).

### 3. `scripts/rlvr.py`
- **CLI flags**:
  - Add `"blast-radius"` to `--reward` choices.
  - Add `--blast-radius-toolchain` (`choices=("auto", "tsc", "pyright")`, `default="auto"`).
  - Add `--blast-radius-timeout-s` (`type=float`, `default=5.0`).
- **Pre-load toolchain preflight** (immediately alongside the other static verifier preflights, BEFORE importing `src.model.backend` or loading `--init`):
  ```python
  elif args.reward == "blast-radius":
      from src.train.verifiers.repository_context import resolve_blast_radius_toolchain
      if not resolve_blast_radius_toolchain(args.blast_radius_toolchain):
          tool_hint = (
              "tsc or pyright"
              if args.blast_radius_toolchain == "auto"
              else args.blast_radius_toolchain
          )
          raise SystemExit(
              f"no toolchain for --reward blast-radius ({tool_hint} required on PATH; "
              "run `npm install` in eval_sets/ts_error_injection for tsc or install pyright)"
          )
  ```
- **Verifier instantiation** (inside `ExitStack`):
  ```python
  elif args.reward == "blast-radius":
      from src.train.verifiers.repository_context import BlastRadiusVerifier
      raw_verifier = BlastRadiusVerifier(
          toolchain=args.blast_radius_toolchain,
          fail_fast=args.fail_fast,
          timeout_s=args.blast_radius_timeout_s,
      )
      stack.enter_context(raw_verifier)
      reward_fn = None
  ```
- **JSONL problem field forwarding** (in the step loop's `extra_kwargs`):
  - Forward `"repo"`, `"mutated_file"`, `"mutated_content"`, and `"ground_truth"` when present in `prob`.

### 4. `tests/test_rlvr_blast_radius.py`
- **Portable tests (no MLX/CUDA required — always run in `portable (pytest, no backend)` CI)**:
  1. `test_rlvr_blast_radius_preflight_fails_before_checkpoint_load`: Tests `scripts.rlvr.main` (and/or subprocess) with `--reward blast-radius`, nonexistent `--init`, and monkeypatched `resolve_blast_radius_toolchain` / missing `tsc`/`pyright` for `auto`, `tsc`, and `pyright`. Asserts `SystemExit` with nonzero code and error text naming the missing tool(s).
  2. `test_blast_radius_reward_and_group_advantages_on_fixture_repo`: Drives `BlastRadiusVerifier` + `score_rollouts` + `group_advantages` on a multi-file TS fixture repo with a mutated signature; asserts `reward == 1.0` for exact match, `0.0 < reward < 1.0` matching exact F1 for partial prediction, `reward == 0.0` for incorrect prediction, and positive/negative GRPO group advantages. Also verifies empty `reference=""` fallthrough to `repo`/`mutated_file`/`mutated_content`.
  3. `test_blast_radius_edge_case_empty_prediction_list`: Verifies `"[]"` and `'{"call_sites": []}'` yield `reward == 0.0` with no exception.
  4. `test_blast_radius_edge_case_outside_repo_prediction`: Verifies `"../outside.ts:5"`, `"/etc/passwd:1"`, and `"nonexistent/ghost.ts:12"` yield `reward == 0.0` (and lower precision when mixed with a valid site) with no exception.
  5. `test_blast_radius_edge_case_toolchain_timeout`: Verifies both (a) `subprocess.TimeoutExpired` inside `run_compiler_diagnostics` cleanly falling back to in-process AST diagnostics, and (b) an injected oracle raising `subprocess.TimeoutExpired` returning `reward == 0.0`, `timed_out == True`, and incrementing `telemetry()["n_timeouts"]`.
- **Backend-guarded E2E test (`pytest.skip` if neither `mlx` nor `torch` is installed)**:
  6. `test_rlvr_blast_radius_cli_e2e`: Saves a toy `config/toy-mhm.yaml` checkpoint, writes a 1-problem blast-radius JSONL (`prompt`, `repo`, `mutated_file`, `mutated_content`), runs `scripts.rlvr.main` with `--reward blast-radius --steps 1 --group-size 2 --byte-fallback --max-new-tokens 8` (monkeypatching `resolve_blast_radius_toolchain` to succeed if host lacks `tsc`/`pyright`), and asserts `weights.safetensors` and `telemetry.json` (`verifier == "blast_radius"`, `grpo` keys) are written.

### 5. Documentation Updates (Same Commit)
- `docs/design/11-post-training.md`: Update the `#345` section to state that `--reward blast-radius` is wired into `scripts/rlvr.py` with pre-load `tsc`/`pyright` toolchain preflight (#439).
- `docs/feature-matrix.md`: Confirm POST-3 row references `#439` and `tests/test_rlvr_blast_radius.py` (where test references are noted, or keep consistent with table schema).
- `docs/test-plan.md`: Update POST-3 row to include `test_rlvr_blast_radius.py` and note the blast-radius RLVR preflight, reward/advantage, edge-case, and E2E coverage.

## Risks & Invariants
- **Hardware seam (`tests/test_import_guard.py`)**: `src/train/verifiers/repository_context.py` is already in `PORTABLE_MODULES`; adding `shutil` and `resolve_blast_radius_toolchain` uses stdlib only and introduces zero backend imports.
- **LSP isolation**: Neither `src/serve/` nor `src/runtime/` is touched.
- **No scoring drift**: `score_blast_radius_prediction`, `parse_predicted_locations`, and anti-Goodhart escape-hatch / degeneracy checks are not modified.
