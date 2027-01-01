# agentic-eval-suite Specification

## Purpose

Provides portable, decontaminated evaluation adapters for MCP orchestration (MCP-Atlas, MCP-Universe), Agent Skills progressive disclosure (SkillsBench), and noisy-web content extraction (Firecrawl scrape-content-v1).

## Requirements

### Requirement: MCP-Atlas and MCP-Universe Evaluation Adapters
The evaluation suite SHALL provide portable harness adapters and deterministic scorers for `ScaleAI/MCP-Atlas` (`cc-by-4.0`, 36 real-world MCP servers) and `Salesforce/MCP-Universe` using namespaced `mcp__<server>__<tool>` conventions and an injected generation callable above the hardware seam.

#### Scenario: Multi-server MCP tool selection and schema validity are scored
- **WHEN** the MCP evaluation adapter runs over MCP-Atlas or MCP-Universe tasks with a generation callable emitting `<tool_call>` blocks
- **THEN** the scorer MUST compute overall task pass rate, tool-selection accuracy, schema-valid rate, and per-server accuracy breakdown without importing hardware backends

#### Scenario: Deferred MCP tool discovery is enforced for 20+ servers
- **WHEN** an MCP evaluation task attaches 20 or more MCP servers
- **THEN** the rendered system prompt MUST use deferred discovery (`list_mcp_tools`) and the scorer MUST track whether deferred tool discovery was invoked before calling unexpanded server tools

#### Scenario: Offline fixtures run without network access
- **WHEN** the MCP-Atlas or MCP-Universe loader is invoked with default offline settings (`fixture_only=True`)
- **THEN** it MUST return schema-valid synthetic fixture tasks with zero network requests and zero third-party benchmark rows committed to the repository

### Requirement: SkillsBench Paired Evaluation
The evaluation suite SHALL provide a paired evaluation adapter for `benchflow/skillsbench` and `benchflow/skillsbench-data` (`apache-2.0`) that evaluates every task both without skills and with `SKILL.md` progressive disclosure, reporting baseline pass rate, with-skill pass rate, and skill lift.

#### Scenario: Paired with-skill vs without-skill scoring computes skill lift
- **WHEN** the SkillsBench evaluator runs over a set of tasks with a generation callable
- **THEN** each task MUST be evaluated under both `without_skill` (no `<skills>` block) and `with_skill` (`<skills>` progressive-disclosure metadata block) conditions, and the summary MUST report `without_skill_pass_rate`, `with_skill_pass_rate`, and `skill_lift` (`with_skill_pass_rate - without_skill_pass_rate`)

#### Scenario: Progressive disclosure via view_file is measured
- **WHEN** a model running in the `with_skill` condition emits a `view_file` call targeting a declared `SKILL.md` path before solving the task
- **THEN** the evaluator MUST record progressive-disclosure compliance and include `progressive_disclosure_rate` in the summary

#### Scenario: Empty task input fails safely with NaN rates
- **WHEN** the SkillsBench evaluator is called with an empty task list
- **THEN** it MUST return `n_tasks: 0` with `NaN` pass rates rather than raising a division-by-zero error

### Requirement: Firecrawl Web Content Extraction Evaluation
The evaluation suite SHALL provide a portable evaluation adapter for `firecrawl/scrape-content-dataset-v1` (`mit`) that evaluates clean-markdown extraction from noisy HTML against reference markdown and boilerplate noise exclusion lists.

#### Scenario: Clean markdown extraction and noise rejection are scored
- **WHEN** the web extraction evaluator scores predicted markdown against gold clean markdown and known boilerplate noise strings (navbars, cookie banners, ads, footers)
- **THEN** the scorer MUST compute token-level `content_f1`, `noise_leakage_rate`, `noise_rejection_rate`, `structure_preservation`, and overall `pass_rate`

#### Scenario: Noisy extraction is penalized on leakage rate
- **WHEN** a model copies navigation boilerplate or cookie-banner text verbatim from noisy HTML into its extracted markdown
- **THEN** `noise_leakage_rate` MUST be strictly greater than `0.0` and `noise_rejection_rate` MUST decrease proportionally

### Requirement: Unified Agentic Suite Runner and Portable Seam Compliance
The evaluation suite SHALL expose a unified portable runner aggregating MCP-Atlas, MCP-Universe, SkillsBench, and Firecrawl `scrape-content-dataset-v1` results alongside an eval-only isolation check, and all new evaluation modules MUST remain strictly above the hardware seam with zero live-LSP tools.

#### Scenario: Unified runner aggregates all four benchmarks and verifies isolation
- **WHEN** the unified agentic suite runner executes across all four benchmarks
- **THEN** it MUST return a JSON-serializable report containing per-benchmark summaries and `eval_only_isolation_verified: true` confirming all four benchmarks are listed in `FORBIDDEN_DATASETS`

#### Scenario: New evaluation modules pass the fresh-subprocess import guard
- **WHEN** `tests/test_import_guard.py` imports all modules in `PORTABLE_MODULES`
- **THEN** every new agentic evaluation module MUST be registered in `PORTABLE_MODULES` and MUST NOT import `mlx`, `torch`, or `bitsandbytes`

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
