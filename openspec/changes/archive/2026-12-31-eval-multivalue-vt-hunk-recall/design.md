# Design

## Context

See `proposal.md` for motivation and scope (#599). Both `src/eval/code_needle.py` and `src/eval/code_recall.py` sit strictly above the single hardware seam (`src/model/interface.py`), rely on injected `encode: Callable[[str], Sequence[int]]` tokenizers, and score spans via `src/eval/code_suite.py::score_rows` with canonical `RECORD_FIELDS` output and `summarize_bucketed` (`None` for empty buckets).

Hashline content anchors were standardized in `#596` (`harness/crates/gorgon-tools/src/read.rs`): line 1 strips a leading UTF-8 BOM (`\u{FEFF}`), every line strips trailing `' '`, `'\t'`, and `'\r'`, and the 4-character lowercase hex prefix of SHA-256 over the normalized UTF-8 bytes forms `{line_number}:{hash}| {display_text}` (empty lines hash `""` to `e3b0`).

## Goals / Non-Goals

**Goals:**
- Extend `src/eval/code_needle.py` with `multivalue`, `var_tracking`, and `anchor_copy` variants while keeping `NeedleInstance` and `evaluate_code_needle` backward-compatible.
- Extend `src/eval/code_recall.py` with `verbatim_hunk` paired evaluation (`old_text` exact-match vs. Hashline range-anchor targeting) sharing `code_suite.score_rows` and `RECORD_FIELDS`.
- Match `#596` `gorgon-tools::read.rs` Hashline normalization byte-for-byte in pure Python (`hashlib.sha256`).
- Enforce anti-vacuous reporting (`None` for unreachable cells/buckets, fail-closed on empty scored sets) and fresh-subprocess import-guard compliance.

**Non-Goals:**
- Modifying Rust crates under `harness/` or adding Python bindings to `gorgon-tools`.
- Adding live model generation (`generate` / `pass@1`) loops or hardware-backend dependencies.
- Changing existing default parameters of `build_needle_instances` (`variants=("single",)`) or `build_recall_instances`.

## Architecture & Data Flow

```mermaid
flowchart TD
    F["Fixture JSONL (haystack.jsonl / fixture_repo.jsonl)"] --> CN["src/eval/code_needle.py"]
    F --> CR["src/eval/code_recall.py"]

    subgraph CN_MOD["code_needle.py (above hardware seam)"]
        CN --> V1["single / multikey (existing)"]
        CN --> V2["multivalue (1 key, N values in order)"]
        CN --> V3["var_tracking (v0 -> v1 -> ... -> v_{k-1} chain)"]
        CN --> V4["anchor_copy (Hashline {line}:{hash}| text, 8K-64K)"]
        V1 & V2 & V3 & V4 --> NI["NeedleInstance (exact context_len)"]
    end

    subgraph CR_MOD["code_recall.py (above hardware seam)"]
        CR --> R1["build_recall_instances (existing symbol rank)"]
        CR --> R2["build_verbatim_hunk_instances (3-8 line TS block + k distractors)"]
        R2 --> HI["HunkRecallInstance (shared Hashline read context)"]
        HI --> M1["old_text row (verbatim 3-8 line span)"]
        HI --> M2["hashline_anchor row ({s}:{h}..{e}:{h} span)"]
    end

    NI --> SC["src/eval/code_suite.py::score_rows + summarize_bucketed"]
    M1 & M2 --> SC
    SC --> OUT["Canonical RECORD_FIELDS + by_bucket (None for empty) + comparison lift"]
```

## Decisions

### 1. Hashline Helper Parity (`src/eval/code_needle.py` & `src/eval/code_recall.py`)
- **Decision**: Implement pure-stdlib `normalize_line_for_hash(line: str, is_first_line: bool) -> str`, `hashline_hash(line: str, is_first_line: bool = False, *, hash_len: int = 4) -> str`, and `format_hashline_line(line_number: int, line: str, *, hash_len: int = 4) -> Tuple[str, str]` in `src/eval/code_needle.py` and import them in `src/eval/code_recall.py`.
- **Rationale**: Keeps a single source of truth above the hardware seam with zero Rust/FFI dependency, while matching `harness/crates/gorgon-tools/src/read.rs::line_hash` byte-for-byte (`hash_len=4` default; `2 <= hash_len <= 4` validated).
- **Alternatives considered**: Duplicating SHA-256 helpers in both files (drift risk) or shelling out to `gorgon-tools` (breaks portable/hermetic Python tests).

### 2. `code_needle.py` Variant Wire Formats & Budget Accounting
- **Decision**:
  - Constants: `SUPPORTED_VARIANTS = ("single", "multikey", "multivalue", "var_tracking", "anchor_copy")` and `ANCHOR_COPY_CONTEXT_LENS = (8192, 16384, 32768, 65536)`.
  - `build_needle_instances(..., variants=("single",), n_needles=4, n_per_cell=1, hash_len=4)`: validates `variant in SUPPORTED_VARIANTS`, `2 <= hash_len <= 4`, `n_needles >= 1`, and `n_needles >= 2` when `variant in ("multivalue", "var_tracking")`.
  - **`multivalue`**: Plants `n_needles` declarations `GORGON_NEEDLE_{key}.push("{val_i}");` (first at `depth`, remaining spread across haystack). Query: `\n// all values for GORGON_NEEDLE_{key}: `. Scored span (`value`): `", ".join(values)` (exact token sequence of all `n_needles` values in planted order).
  - **`var_tracking`**: Plants `const {v0} = "{value}";` at `depth` and `n_needles - 1` alias hops `const {v_i} = {v_{i-1}};` at strictly non-decreasing positions in `[depth * budget, budget]` so the chain is causally valid TypeScript. Query: `\nconst check = {v_{n-1}};\n// value: "`. Scored span (`value`): `value` (root value tokens). `NeedleInstance.key` stores `v_{n-1}` (the queried terminal alias).
  - **`anchor_copy`**: Formats filler lines cyclically as 1-based `{line_number}:{hash}| {text}` lines and inserts the target declaration `export const GORGON_ANCHOR_{key} = "{value}";` at the line position corresponding to `depth`, computing its exact `{line_number}:{hash}` anchor. Trims/pads filler lines to hit `context_len` tokens exactly (returning `None` if `budget < 1`). Query: `\n// edit anchor for GORGON_ANCHOR_{key}: `. Scored span (`value`): `"{line_number}:{hash}"`.
- **Rationale**: Reuses `NeedleInstance` and `evaluate_code_needle` unchanged, preserves exact `tokens.size == context_len`, and keeps `by_bucket[unreachable] = None`.
- **Alternatives considered**: Separate dataclass/evaluator for `anchor_copy` (unnecessary API fragmentation; harder to plot on the same `context_len x depth` RULER grid).

### 3. `code_recall.py` `verbatim_hunk` Paired Evaluation
- **Decision**:
  - Add frozen `HunkRecallInstance` dataclass (`id`, `context_tokens`, `old_text_query_tokens`, `hunk_tokens`, `anchor_query_tokens`, `anchor_tokens`, `hunk_text`, `anchor_text`, `start_line`, `end_line`, `n_lines`, `distance`, `bucket`, `source_file`, `n_distractor_files`).
  - Add `build_verbatim_hunk_instances(files, encode, rng, *, buckets=DEFAULT_BUCKETS, min_lines=3, max_lines=8, max_distractor_files=24, hash_len=4, max_instances=None) -> List[HunkRecallInstance]`:
    - Extracts deterministic contiguous 3–8 line non-empty TypeScript blocks (preferring exported/top-level function or interface blocks, falling back to contiguous non-blank windows of `min_lines..max_lines` lines) from each file.
    - Renders the source file as a Hashline-anchored `read` tool output (`// read {path}\n{line}:{hash}| {text}...`), then appends `k` distractor files/tool outputs until the measured token distance from the hunk's end to the query site lands in the target bucket (`DEFAULT_BUCKETS`).
    - Computes `anchor_text = f"{start_line}:{start_hash}..{end_line}:{end_hash}"` using `hashline_hash`.
  - Add `evaluate_verbatim_hunk_recall(model, instances, *, batch_size=8, pad_id=0, to_numpy=np.asarray, buckets=DEFAULT_BUCKETS) -> dict`:
    - Scores two `ScoreRow`s per instance (`old_text` and `hashline_anchor`) in one batched `score_rows` call.
    - Emits `RECORD_FIELDS`-compliant records (`suite="code_recall_verbatim_hunk"`, `meta={"mode": ..., "source_file": ..., "start_line": ..., "end_line": ..., "n_lines": ..., "n_distractor_files": ..., "anchor_text": ...}`).
    - Returns `{"records", "old_text": summarize_bucketed(...), "hashline_anchor": summarize_bucketed(...), "comparison": {...}}`.
    - Raises `ValueError` via `summarize_records` if `instances` is empty (anti-vacuous).
- **Rationale**: Evaluating both modes on the identical context prefix eliminates confounding from prompt length or distractor selection, directly quantifying the Hashline exact-match lift over verbatim `old_text` copying.
- **Alternatives considered**: Separate contexts for `old_text` vs. `hashline_anchor` (confounds comparison across different token distances).

### 4. Target Thresholds & Living Documentation (`docs/test-plan.md`, `docs/feature-matrix.md`)
- **Decision**: Document target `0.2.0` / `0.5.0` (#605) gating thresholds in `docs/test-plan.md` under `EVAL-6`:
  - `code_needle` (`multivalue`, `var_tracking`): track exact-match & token-accuracy degradation across `512..131072` (target for `0.5.0` GDN-2 + 3:1 GQA gate: `>= 0.85` exact-match at `<= 32K`, non-vacuous `None` for any untested cell).
  - `code_needle` (`anchor_copy`): `>= 0.95` exact-match on `{line}:{hash}` at `8K–64K`.
  - `code_recall` (`verbatim_hunk`): report both `old_text` and `hashline_anchor` exact-match and `exact_match_lift` across `short`/`medium`/`long`/`xlong` buckets (target: `hashline_anchor` `>= 0.90` exact-match at `long` distance).
  - Update `docs/feature-matrix.md` `EVAL-6` row to cite `#599`.

## Risks / Trade-offs

- **[BPE seam merge variance]** Encoding segments separately (`context + query + target`) can differ from full-string BPE tokenization at segment boundaries → Mitigation: Matches existing `code_needle.py` and `code_recall.py` contract so the scored span is guaranteed to be the exact target tokens across all tokenizers.
- **[Anchor-copy exact token-length trimming]** Truncating the last Hashline filler line mid-line to hit `context_len` tokens exactly could cut a trailing distractor line → Mitigation: Distractor lines are never scored, and the target needle line plus all preceding lines remain intact with exact 1-based line numbers; if `budget < 1`, `_build_one` returns `None`.
- **[Existing test `test_unknown_variant_is_rejected`]** Currently asserts `variants=("multivalue",)` raises `ValueError` in `tests/test_code_needle.py` → Mitigation: Update that assertion to use an invalid sentinel (`"bogus_variant"`) and add dedicated tests for `multivalue`, `var_tracking`, and `anchor_copy`.
