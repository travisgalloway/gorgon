# Design: RLCSF-Style Content-Hashed Diagnostic-Delta Process Rewards (#497)

## Context & Architectural Boundaries

Gorgon enforces two hard architectural boundaries (`AGENTS.md`):
1. **Single Hardware Seam (`src/model/interface.py`):** All modules in `src/lsp/` and `src/train/verifiers/` MUST remain portable stdlib/numpy Python with zero `mlx`, `torch`, or `bitsandbytes` imports, verified by `tests/test_import_guard.py`.
2. **RLVR-Only LSP Isolation:** `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`, and the new process-reward / CLI diagnostic modules) runs **exclusively** in Python/Linux RLVR reward verification and offline evaluation — **never** in live user-facing inference (`src/serve/`), the Python agent runtime (`src/agent/`, `src/runtime/`), or the cross-platform Rust harness (`gorgon-agent`).

This design upgrades `src/lsp/` and `src/train/verifiers/core.py` with RLCSF / Lanser-CLI (`arXiv:2510.22907`) step-level diagnostic-delta process rewards while aligning RLVR rollout observations with standard `execute_bash` CLI compiler outputs (`tsc --noEmit`, `cargo check`, `pytest`, `ruff check`).

## Architecture Overview

```mermaid
flowchart LR
    subgraph RLVR["Python/Linux RLVR Training Loop (scripts/rlvr.py)"]
        R["Multi-Step Edit Rollout<br/>(before_source -> after_source)"]
        EB["execute_bash Tool Output<br/>(tsc / cargo / pytest / ruff)"]
        V["LspVerifier.step_reward()<br/>src/train/verifiers/core.py"]
        G["execution_gated_reward()<br/>src/train/grpo.py"]
    end

    subgraph LSP["src/lsp/ (Strictly RLVR-Only, Portable Above Seam)"]
        O["CompositeOracle<br/>(tsserver / tsc / opengrep)<br/>src/lsp/oracle.py"]
        CLI["CLI Diagnostic Parsers<br/>src/lsp/cli_diagnostics.py"]
        SC["SnapshotCache + Hashing<br/>src/lsp/process_reward.py"]
        ES["Edit Safety Guards<br/>(symbols, anchors, hatches, shrink)"]
        PR["compute_diagnostic_delta_reward()<br/>bounded in [-1.0, 1.0]"]
    end

    subgraph Inference["Live Inference & Rust Harness (ZERO src/lsp imports)"]
        SRV["src/serve/* + src/agent/* + gorgon-agent"]
        RAW["Raw execute_bash CLI stdout/stderr"]
    end

    R --> V
    EB --> CLI
    V --> O
    O --> SC
    CLI --> SC
    SC --> PR
    R --> ES
    ES --> PR
    PR --> G
    SRV -. "Standard CLI tools only (no LSP)" .-> RAW
```

## Module & File Plan

| File | Action | Purpose |
|---|---|---|
| `src/lsp/process_reward.py` | Create | Content-hashed `DiagnosticEntry` / `DiagnosticSnapshot`, `SnapshotCache`, `extract_declared_symbols`, `assess_edit_safety`, `ProcessRewardConfig`, `StepProcessReward`, `compute_diagnostic_delta_reward`, `aggregate_rollout_process_rewards`. |
| `src/lsp/cli_diagnostics.py` | Create | Pure CLI output parsers (`parse_tsc_cli_output`, `parse_cargo_check_output`, `parse_ruff_output`, `parse_pytest_output`, `parse_cli_diagnostics`), canonical command specs (`CLI_DIAGNOSTIC_COMMANDS`), and `format_execute_bash_observation`. |
| `src/lsp/__init__.py` | Modify | Document `process_reward.py` and `cli_diagnostics.py` in package docstring. |
| `src/train/verifiers/core.py` | Modify | Extend `LspVerifier` with `step_reward(...)`, `step_reward_from_cli(...)`, optional `SnapshotCache` (bounded `snapshot_cache_size`), and process-reward telemetry fields. Preserve `LspVerifier.reward(...)` unchanged. |
| `src/train/verifiers/__init__.py` | Modify | Export `ProcessRewardConfig`, `StepProcessReward`, `DiagnosticSnapshot` (or helper wrappers if imported lazily/cleanly without cycles). |
| `tests/test_import_guard.py` | Modify | Register `src.lsp.process_reward` and `src.lsp.cli_diagnostics` in `PORTABLE_MODULES`; add `test_inference_and_agent_modules_do_not_import_lsp` fresh-subprocess isolation guard. |
| `tests/test_lsp_process_reward.py` | Create | Comprehensive CI-safe unit tests for deterministic content hashing, cache deduplication, diagnostic-delta scoring, anti-reward-hacking guards (symbol deletion, commenting out, escape hatches, bulk deletion, degenerate output), CLI parsers (`tsc`, `cargo check`, `ruff`, `pytest`), `execute_bash` observation alignment, and `LspVerifier.step_reward` / telemetry. |
| `docs/design/12-lsp-in-the-loop.md` | Modify | Add section documenting #497 RLCSF diagnostic-delta process rewards, anti-reward-hacking invariants, CLI alignment, and RLVR-only isolation. |
| `docs/feature-matrix.md` | Modify | Add `LSP-12` row tracking #497 RLVR diagnostic-delta process rewards. |
| `docs/test-plan.md` | Modify | Add `LSP-12` row and update `POST-3` with `test_lsp_process_reward.py` and LSP isolation guard coverage. |

## Detailed Component Design

### 1. Content-Hashed Diagnostic Snapshots (`src/lsp/process_reward.py`)

```mermaid
sequenceDiagram
    participant Rollout as RLVR Step
    participant Verifier as LspVerifier
    participant Cache as SnapshotCache
    participant Oracle as CompositeOracle / CLI Parser

    Rollout->>Verifier: step_reward(before_src, after_src, anchors)
    Verifier->>Cache: get(hash_source_content(before_src), sources)
    alt Cache Hit
        Cache-->>Verifier: before_snapshot
    else Cache Miss
        Verifier->>Oracle: diagnostics(before_src)
        Oracle-->>Verifier: list[Diagnostic]
        Verifier->>Cache: put(before_snapshot)
    end
    Verifier->>Cache: get(hash_source_content(after_src), sources)
    alt Cache Hit
        Cache-->>Verifier: after_snapshot
    else Cache Miss
        Verifier->>Oracle: diagnostics(after_src)
        Oracle-->>Verifier: list[Diagnostic]
        Verifier->>Cache: put(after_snapshot)
    end
    Verifier->>Verifier: assess_edit_safety(before_src, after_src, anchors)
    Verifier-->>Rollout: StepProcessReward(reward, snapshots, deltas, safety)
```

- **Source Normalization & `content_hash`:**
  - Single string: normalize `\r\n` and `\r` to `\n`, UTF-8 encode, SHA-256 hex digest.
  - Multi-file mapping (`Mapping[str, str]`): normalize path separators to POSIX (`/`), sort keys lexicographically, serialize canonical JSON list `[[path, normalized_content], ...]` with `separators=(",", ":")` and `ensure_ascii=False`, SHA-256 hex digest.
- **Canonical `DiagnosticEntry` & `diagnostics_hash`:**
  - Fields: `source: str`, `code: str`, `severity: int`, `line: int`, `col: int`, `message: str` (collapsed whitespace), `symbol: Optional[str] = None` (best-effort extracted identifier from quoted symbol in message, e.g. `Property 'foo'` or `` cannot find value `bar` ``).
  - Sorted deterministically by `(severity, source, code, line, col, message, symbol or "")`.
  - `diagnostics_hash`: SHA-256 over canonical JSON of sorted entries.
  - `bundle_hash`: SHA-256 over canonical JSON of `{"content_hash": ..., "diagnostics_hash": ..., "sources": list(sources)}`.
- **Snapshot Counters:**
  - `error_count` (`severity == 1`), `warning_count` (`severity == 2`), `info_count` (`severity == 3`), `hint_count` (`severity == 4`), `code_counts: Dict[str, int]` (sorted keys).
- **`SnapshotCache`:**
  - Bounded `OrderedDict[(content_hash, sources), DiagnosticSnapshot]` (default `max_entries: int = 4096`), thread-safe via `LspVerifier._lock`, tracking `hits` and `misses`.

### 2. Anti-Reward-Hacking Edit Safety Guards (`src/lsp/process_reward.py`)

Before any diagnostic reduction can earn positive reward, `assess_edit_safety(before_source, after_source, ...)` evaluates five independent checks:

1. **Degenerate Output Check (`degenerate_after`):**
   - Calls `is_degenerate_output(after_source)` (reusing `src/lsp/diagnostics.py::mask_strings_and_comments`). Rejects empty, whitespace-only, comment-only, or `< 2` non-comment char outputs.
2. **Newly Introduced Escape Hatches (`new_escape_hatch:<name>`):**
   - Computes TypeScript #225 escape hatches via `find_escape_hatches(after_source)` minus `find_escape_hatches(before_source)` (filtered by `hatches_mode`: `"superset"` | `"directives"` | `"none"`), so pre-existing boilerplate hatches in `before_source` do not falsely penalize a clean fix.
   - Adds multi-language CLI suppression/stub patterns (`CLI_ESCAPE_HATCH_PATTERNS`):
     - Python: `py_type_ignore` (`# type: ignore`), `py_noqa` (`# noqa`), `py_pass_stub` (`def ...:\n    pass` / `...` replacing a body), `py_not_implemented` (`raise NotImplementedError`).
     - Rust: `rust_allow` (`#[allow(...)]`), `rust_todo_stub` (`todo!()` / `unimplemented!()`).
   - Diffs `after - before` so only **newly introduced** hatches trigger `new_escape_hatch:<name>`.
3. **Caller-Injected Anchor Deletion (`deleted_anchor:<anchor>`):**
   - Calls `src/lsp/diagnostics.py::deletion_of_target(before_source, after_source, anchors=anchors)`. Catches both deletion and commenting-out of target symbols/call sites.
4. **Declared Symbol Deletion (`deleted_symbol:<name>`):**
   - When `guard_symbol_deletion=True` (default), `extract_declared_symbols(source)` scans `mask_strings_and_comments(source)` for top-level / named declarations across TS/JS (`function`, `class`, `interface`, `type`, `enum`, exported/const arrow functions), Python (`def`, `class`), and Rust (`fn`, `struct`, `enum`, `trait`).
   - Any symbol present in `extract_declared_symbols(before_source)` and absent in `extract_declared_symbols(after_source)` is flagged as `deleted_symbol:<name>`. This directly prevents the canonical reward hack where a model deletes or comments out a failing function to drop `error_count` to `0`.
5. **Excessive Code Shrinkage (`excessive_code_deletion`):**
   - Measures non-comment, non-whitespace code length in `before_source` vs `after_source`.
   - If `before_code_len >= min_before_chars_for_shrink` (default `40`), `after_code_len / before_code_len < min_code_retention_ratio` (default `0.5`), AND `(before_code_len - after_code_len) > max_abs_deleted_chars` (default `80`), flags `excessive_code_deletion`.

### 3. Shaped Step-Level Diagnostic-Delta Reward Formula

Configurable via `ProcessRewardConfig`:
- `severity_weights = {1: 1.0, 2: 0.25, 3: 0.05, 4: 0.05}`
- `code_overrides = {}`
- `resolve_scale = 0.25`
- `regress_scale = 0.35` (strictly `> resolve_scale` so introduce-then-fix loops yield negative net return)
- `clean_bonus = 0.15` (granted only when `before.error_count > 0` and `after.error_count == 0`)
- `max_step_reward = 1.0`, `min_step_reward = -1.0`
- `unsafe_penalty = -1.0`
- `noop_reward = 0.0`

Evaluation order:
1. If `before_snap.content_hash == after_snap.content_hash`: return `noop_reward` (`0.0`).
2. Run `safety = assess_edit_safety(before_source, after_source, ...)`.
3. If `not safety.safe`: return `clamp(unsafe_penalty, min_step_reward, max_step_reward)` with `capped_by_safety=True`.
4. Compute weighted diagnostic score $W(S) = \sum_{d \in S} w(d)$ and $\Delta W = W(\text{after}) - W(\text{before})$:
   - If $\Delta W < 0$: $r_{\text{raw}} = (-\Delta W) \cdot \text{resolve\_scale} + \mathbb{I}[\text{before.error\_count} > 0 \land \text{after.error\_count} == 0] \cdot \text{clean\_bonus}$
   - If $\Delta W > 0$: $r_{\text{raw}} = -\Delta W \cdot \text{regress\_scale}$
   - If $\Delta W == 0$: $r_{\text{raw}} = 0.0$
5. Return $\text{clamp}(r_{\text{raw}}, \text{min\_step\_reward}, \text{max\_step\_reward})$.

Validation: `ProcessRewardConfig.__post_init__` rejects non-finite values, `min_step_reward >= max_step_reward`, negative scales, or `regress_scale < resolve_scale` (unless explicitly overridden? No — require `regress_scale >= resolve_scale > 0` to enforce anti-oscillation invariant!).

### 4. CLI Compiler Diagnostic Alignment (`src/lsp/cli_diagnostics.py`)

Standard `execute_bash` commands supported for multi-language RLVR rollouts:
- `tsc`: `tsc --noEmit --pretty false`
  - Parses parenthesized `path(line,col): error|warning TSxxxx: message` and pretty `path:line:col - error|warning TSxxxx: message`.
- `cargo`: `cargo check --message-format=short` (and standard multi-line rustc diagnostics)
  - Short format: `src/lib.rs:12:5: error[E0308]: mismatched types` / `warning: unused variable`
  - Human format: `error[E0308]: mismatched types` followed by `--> src/lib.rs:12:5`.
- `ruff`: `ruff check --output-format=concise`
  - Concise format: `src/app.py:14:5: F401 [*] ...` (and `E`/`F` codes mapped to severity 1 or 2 by prefix / rule family).
- `pytest`: `pytest -q --tb=short`
  - Parses `FAILED path::test_name - Reason` and `ERROR collecting path` into `Diagnostic(code="PYTEST_FAIL"|"PYTEST_ERROR", line=1, col=1, message=..., offset=0, source="pytest", severity=1)`.

`format_execute_bash_observation(command, exit_code, stdout, stderr)` returns the exact `execute_bash` dict schema used by `src/agent/runtime.py` (`{"exit_code": int, "stdout": str, "stderr": str, "is_error": bool}`), ensuring RLVR coding rollouts expose standard CLI tool outputs to the policy with zero LSP wire-format leakage, transferring directly to the Rust `gorgon-agent` harness.

### 5. `LspVerifier` Integration & Config Flags (`src/train/verifiers/core.py`)

- Extend `LspVerifier.__init__` with optional keyword-only args (all defaulting to preserve 100% backward compatibility):
  - `process_config: Optional[ProcessRewardConfig] = None`
  - `snapshot_cache_size: int = 4096`
  - `guard_symbol_deletion: bool = True`
- New methods on `LspVerifier`:
  - `snapshot(source: str | Mapping[str, str]) -> DiagnosticSnapshot` (uses `SnapshotCache` + `CompositeOracle`)
  - `step_reward(before_source: str, after_source: str, *, anchors: Sequence[str] = (), config: Optional[ProcessRewardConfig] = None) -> StepProcessReward`
  - `step_reward_from_cli(before_source: str, after_source: str, *, tool: str, before_output: str, after_output: str, anchors: Sequence[str] = (), config: Optional[ProcessRewardConfig] = None) -> StepProcessReward`
- Telemetry additions in `LspVerifier.telemetry()`:
  - `n_steps`, `n_safety_blocked`, `cache_hits`, `cache_misses`, `mean_error_delta`, `mean_step_reward` (all initialized to `0`/`0.0` so existing callers checking original keys remain unaffected).

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Legitimate function refactoring/renaming triggers `deleted_symbol` false positive | `guard_symbol_deletion` is configurable (default `True` for RLVR bug-fixing rollouts) and callers can pass explicit `anchors` with `guard_symbol_deletion=False` for rename-refactoring tasks. |
| `src/lsp/` accidentally imported into `src/serve/` or `src/agent/` | Enforced by new fresh-subprocess test `test_inference_and_agent_modules_do_not_import_lsp` in `tests/test_import_guard.py`. |
| Circular imports between `src/lsp/process_reward.py` and `src/train/verifiers/core.py` | `src/lsp/process_reward.py` depends ONLY on stdlib + `src/lsp/diagnostics.py` (never imports `src.train.*`). `src/train/verifiers/core.py` imports `src.lsp.*` function-locally per repo convention. |
| Nondeterministic snapshot hashing across platforms/runs | Normalize line endings (`\r\n` -> `\n`), sort multi-file paths and diagnostic entries canonically, use `hashlib.sha256` with fixed JSON separators. |
