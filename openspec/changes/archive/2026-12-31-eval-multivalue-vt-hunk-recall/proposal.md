# Proposal

## Why

`src/eval/code_needle.py` currently covers only single-key (`single`) and 4-key (`multikey`) needle retrieval plus W4+KV8 state drift, omitting **multivalue NIAH (`multivalue`)** and **variable tracking (`var_tracking`)**—the two steepest RULER failure modes for 10–15% attention Mamba-2 hybrids—as well as **Hashline anchor copying (`anchor_copy`)** over `8K–64K` contexts. Similarly, `src/eval/code_recall.py` measures single-symbol discriminative ranking (`rank_top1`, `mrr`) but does not measure **verbatim multi-line `edit` hunk reproduction (`verbatim_hunk`)** versus **Hashline anchor targeting** after `k` distractor files/tool outputs, and retains a stale `swift/gorgon-tok` docstring reference. Extending both portable suites for Gorgon `0.2.0` (#599) directly measures coding-agent retrieval failure modes on `0.1.0` and `0.3.0` checkpoints and provides an objective architecture gate for `0.5.0` (#605, Option C Phase-Rotated GDN-2 + 3:1 Gated GQA).

## What Changes

- **`src/eval/code_needle.py`**:
  - Add `multivalue` needle variant (multiple distinct values registered to the same TypeScript key across the haystack, queried together in order) over the existing `context_len x depth` grid (`512..131072`).
  - Add `var_tracking` needle variant (chained TypeScript variable/alias assignments `v0 -> v1 -> ... -> v_{k-1}` planted monotonically across distractor code, querying the terminal alias's resolved value).
  - Add `anchor_copy` mode/variant formatting the haystack in `#596` `gorgon-tools::read.rs` Hashline format (`{line}:{hash}| {text}`, 4-hex lowercase SHA-256 of BOM/trailing-whitespace-normalized line, supporting 2–4 hex char anchors) with a dedicated `ANCHOR_COPY_CONTEXT_LENS = (8192, 16384, 32768, 65536)` ladder and scoring exact `{line}:{hash}` anchor reproduction.
  - Preserve anti-vacuous reporting (`None` for unreachable grid cells in `by_bucket`, never `0`; fail-closed on empty scored sets).
- **`src/eval/code_recall.py`**:
  - Add `verbatim_hunk` evaluation (`HunkRecallInstance`, `build_verbatim_hunk_instances`, `evaluate_verbatim_hunk_recall`) measuring teacher-forced exact-match reproduction of 3–8 line TypeScript blocks after `k` distractor files/tool outputs, comparing verbatim `old_text` reproduction against Hashline range anchor (`{start_line}:{start_hash}..{end_line}:{end_hash}`) targeting on the same context.
  - Update the stale `swift/gorgon-tok` docstring reference (line 45) to `harness/crates/gorgon-tok`.
- **Tests & living documentation**:
  - Extend `tests/test_code_needle.py` and `tests/test_code_recall.py` with deterministic, anti-vacuous unit tests for all new variants/tasks and Hashline parity with `gorgon-tools::read.rs`.
  - Keep both modules strictly above the hardware seam (`tests/test_import_guard.py`, zero `torch`/`mlx`/`bitsandbytes` imports).
  - Update `docs/test-plan.md` and `docs/feature-matrix.md` (`EVAL-6`) with coverage rows and target thresholds for `0.2.0` / `0.5.0` gating.

### Explicit Scope & Non-Goals

- **In scope**: Portable teacher-forced eval builders, scorers, Hashline normalization helper matching `harness/crates/gorgon-tools/src/read.rs`, unit tests, and living docs for GitHub issue `#599`.
- **Non-goals**:
  - Running live GPU/MLX checkpoint evaluations or checking in new model weights (zero-GPU `0.2.0` eval upgrade; checkpoint runs are tracked separately).
  - Modifying the Rust `gorgon-tools` crate or adding live LSP/tree-sitter hard dependencies.
  - Adding generative `pass@1` decoding loops to `code_needle.py` or `code_recall.py`.

## Capabilities

### New Capabilities

<!-- None: extends the existing eval specification surface. -->

### Modified Capabilities

- `eval/agentic-eval-suite`: Add requirements for `code_needle` (`multivalue`, `var_tracking`, and `anchor_copy` Hashline reproduction with anti-vacuous `None` reporting) and `code_recall` (`verbatim_hunk` multi-line `old_text` vs. Hashline anchor targeting) while preserving portable seam compliance.

## Impact

- **Affected code**: `src/eval/code_needle.py`, `src/eval/code_recall.py`.
- **Affected tests**: `tests/test_code_needle.py`, `tests/test_code_recall.py`, `tests/test_import_guard.py` (verification only; both modules already registered).
- **Affected docs**: `docs/test-plan.md`, `docs/feature-matrix.md`.
- **Affected GitHub issues**: `#599` (primary); aligns with `#596` (Hashline `read`/`edit` format) and gates `#605` (`0.5.0` GDN-2 + 3:1 Gated GQA).
- **Backward compatibility**: Additive APIs only. Existing `build_needle_instances(..., variants=("single", "multikey"))`, `evaluate_code_needle`, `evaluate_code_needle_state_drift`, `build_recall_instances`, and `evaluate_code_recall` keep their exact signatures and default behavior.
