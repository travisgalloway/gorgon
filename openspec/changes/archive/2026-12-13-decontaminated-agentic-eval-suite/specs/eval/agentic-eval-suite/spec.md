# agentic-eval-suite Specification

## Purpose

Provides portable, decontaminated evaluation adapters, offline synthetic fixtures, deterministic scoring metrics, and a unified suite runner for Gorgon's 2025–2026 agentic benchmarks: MCP-Atlas, MCP-Universe, SkillsBench paired evaluation, and Firecrawl `scrape-content-dataset-v1`.

## ADDED Requirements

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
