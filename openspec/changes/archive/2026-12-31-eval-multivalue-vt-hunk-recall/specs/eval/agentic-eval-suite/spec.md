## ADDED Requirements

### Requirement: Multivalue and Variable-Tracking Code Needle Probes
The code needle evaluation probe SHALL support `multivalue` (multiple distinct values bound to a single TypeScript key across a haystack) and `var_tracking` (chained TypeScript variable/alias assignments across distractor code) variants over the configurable `context_len x depth` grid (`512..131072`) with deterministic seeding and exact token-budget construction.

#### Scenario: Multivalue needle retrieval plants and scores all bound values in order
- **WHEN** the needle builder is invoked with the `multivalue` variant and `n_needles >= 2`
- **THEN** it MUST plant `n_needles` distinct values under the same TypeScript key/registry across the haystack while hitting `context_len` tokens exactly, and the scored span MUST cover all `n_needles` values in planted order

#### Scenario: Variable-tracking needle chains TypeScript aliases causally
- **WHEN** the needle builder is invoked with the `var_tracking` variant and `n_needles >= 2`
- **THEN** it MUST plant a root value declaration at `depth` followed by `n_needles - 1` monotonically ordered TypeScript alias assignments across distractor code, query the terminal alias, and score the root value's exact token span

#### Scenario: Unreachable context lengths are reported anti-vacuously as None
- **WHEN** a requested `(context_len, depth)` cell cannot fit the planted needles, query, and target span
- **THEN** the builder MUST emit no instance for that cell and the evaluator MUST report `None` (never `0.0`) for that cell in `by_bucket`

#### Scenario: Invalid variant or insufficient needle count fails fast
- **WHEN** the needle builder is called with an unknown variant name or with `n_needles < 2` for `multivalue` or `var_tracking`
- **THEN** it MUST raise a `ValueError` rather than silently producing vacuous single-needle instances

### Requirement: Hashline Anchor-Copy Needle Probe
The code needle evaluation probe SHALL support an `anchor_copy` mode that renders haystack lines using deterministic `#596` Hashline content anchors (`{line}:{hash}| {text}`, lowercase hex prefix of SHA-256 over BOM- and trailing-whitespace-normalized line text, configurable 2–4 hex characters, defaulting to 4) and scores exact `{line}:{hash}` anchor reproduction across `8K–64K` (or caller-specified) context lengths.

#### Scenario: Hashline anchor generation matches gorgon-tools read normalization
- **WHEN** an `anchor_copy` instance is built over TypeScript filler lines
- **THEN** each line's anchor MUST compute the lowercase SHA-256 hex prefix after stripping a leading UTF-8 BOM on line 1 and trailing `' '`, `'\t'`, and `'\r'`, matching `gorgon-tools` Hashline format, and the scored span MUST equal the target declaration's exact `{line}:{hash}` anchor

#### Scenario: Anchor length is bounded to 2–4 hex characters
- **WHEN** `anchor_copy` is invoked with `hash_len` outside `[2, 4]`
- **THEN** the builder MUST raise a `ValueError`

### Requirement: Verbatim Multi-Line Edit-Hunk vs Hashline Anchor Recall
The cross-file code recall evaluation probe SHALL provide a `verbatim_hunk` task that measures teacher-forced exact-match reproduction of a 3–8 line TypeScript block after `k` distractor files/tool outputs and directly compares verbatim `old_text` reproduction against Hashline range-anchor (`{start_line}:{start_hash}..{end_line}:{end_hash}`) targeting on the identical context.

#### Scenario: Paired old_text and Hashline anchor scoring share identical context and report lift
- **WHEN** the verbatim hunk evaluator scores instances built from a TypeScript file bundle across distance buckets
- **THEN** every instance MUST target a contiguous 3–8 line TypeScript block after `k` distractor files/tool outputs, emit shared-schema records for both `old_text` and `hashline_anchor` modes, report bucketed summaries with `None` for empty buckets, and include a `comparison` summary reporting `exact_match_lift`, `token_accuracy_lift`, and `ce_delta`

#### Scenario: Empty verbatim hunk instance set fails closed
- **WHEN** the verbatim hunk evaluator is invoked with an empty instance sequence
- **THEN** it MUST raise a `ValueError` rather than reporting a zero or perfect score

### Requirement: Portable Seam Compliance for Extended Needle and Recall Probes
All extended code needle and code recall probes MUST remain strictly above the hardware seam (`src/model/interface.py`) using only pure Python stdlib and `numpy` with zero `mlx`, `torch`, or `bitsandbytes` imports, and `src/eval/code_recall.py` documentation MUST reference `harness/crates/gorgon-tok` rather than retired Swift paths.

#### Scenario: Extended modules pass the fresh-subprocess import guard
- **WHEN** `tests/test_import_guard.py` imports `src.eval.code_needle` and `src.eval.code_recall` in a fresh Python subprocess
- **THEN** neither module MAY import `mlx`, `torch`, or `bitsandbytes`
