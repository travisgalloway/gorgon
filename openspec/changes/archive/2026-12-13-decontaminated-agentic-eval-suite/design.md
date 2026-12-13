# Design: Decontaminated Agentic Eval Suite (#498)

## Context

Gorgon's post-training and runtime conventions (`#496`) introduce namespaced MCP tool calls (`mcp__<server>__<tool>`), deferred discovery (`list_mcp_tools` at 20+ servers), `SKILL.md` progressive disclosure (`<skills>` + `view_file`), and Firecrawl-style web extraction (`scrape_url`, `map_site`, `extract_structured`). Currently:

1. `src/eval/` contains `bfcl_adapter.py` for legacy function-calling and `external_sets.py` / `code_suite.py` for code benchmarks, but has no adapters for 2025–2026 agentic benchmarks (`ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`, `benchflow/skillsbench`, `firecrawl/scrape-content-dataset-v1`).
2. `src/data/corpus_registry.py` lists `benchflow/skillsbench`, `benchflow/skillsbench-data`, and `ScaleAI/MCP-Atlas` in `HARD_EXCLUDED_DATASETS` (`FORBIDDEN_DATASETS`), but is missing `MCP-Universe` and `firecrawl/scrape-content-dataset-v1`.
3. `src/data/dedup.py` defines `DEFAULT_CANARY_STRINGS` (`skills-bench-canary`, `scaleai/mcp-atlas`), but `src/data/corpus.py::build_corpus`, `src/data/datatrove_pipeline.py::clean_pipeline`, and the SFT builders (`src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, `src/data/tool_sft.py`) do **not** run canary decontamination by default when `decontaminator` is omitted.

## Goals & Non-Goals

### Goals
- Implement pure-Python, above-the-seam evaluation adapters and scorers for MCP-Atlas, MCP-Universe, SkillsBench (paired with/without skill), and Firecrawl `scrape-content-dataset-v1`.
- Register every new `src/eval/` module in `tests/test_import_guard.py::PORTABLE_MODULES` and preserve zero `mlx`/`torch`/`bitsandbytes` imports and zero live-LSP tools.
- Enforce strict eval-only isolation for all four benchmarks in `src/data/corpus_registry.py::FORBIDDEN_DATASETS`.
- Enforce default-on canary decontamination (`skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, `firecrawl/scrape-content-dataset-v1`) across pretrain, mid-train, and SFT builders.
- Update `scripts/build_decontam_blocklist.py`, `docs/feature-matrix.md` (`EVAL-16`), and `docs/test-plan.md` (`EVAL-16`).

### Non-Goals
- Live network downloads in CI (all loaders default to `fixture_only=True` using synthetic schema-matched fixtures; live HF pulls lazily import `datasets` and are opt-in).
- Running live third-party MCP servers or Docker containers in unit tests.
- Modifying MLX/CUDA backend modules or Rust harness crates.

## Architecture Overview

```mermaid
flowchart TD
    subgraph EvalSuite["src/eval/ (Portable — Above Hardware Seam)"]
        MCP["mcp_eval.py<br/>MCP-Atlas & MCP-Universe"]
        SKILLS["skillsbench_eval.py<br/>Paired with/without SKILL.md"]
        WEB["web_extract_eval.py<br/>Firecrawl scrape-content-v1"]
        RUNNER["agentic_suite.py<br/>Unified Runner & JSON Report"]
        MCP --> RUNNER
        SKILLS --> RUNNER
        WEB --> RUNNER
    end

    subgraph SharedConventions["Portable Shared Modules"]
        TOOLS["src/data/tool_sources.py<br/>MCP naming, deferred discovery, skills block"]
        BFCL["src/eval/bfcl_adapter.py<br/>parse_tool_calls"]
        REG["src/data/corpus_registry.py<br/>FORBIDDEN_DATASETS"]
        TOOLS --> MCP
        TOOLS --> SKILLS
        BFCL --> MCP
        BFCL --> SKILLS
        REG --> RUNNER
    end

    subgraph TrainingIsolation["Eval-Only Isolation & Default-On Decontamination"]
        DEDUP["src/data/dedup.py<br/>DEFAULT_CANARY_STRINGS + messages_contaminated"]
        PRETRAIN["src/data/corpus.py &<br/>datatrove_pipeline.py<br/>(Pretrain + Mid-Train WSD)"]
        SFT["src/data/instruct_sft.py<br/>reasoning_sft.py<br/>tool_sft.py"]
        BLOCK["scripts/build_decontam_blocklist.py<br/>eval_sets/decontam/"]
        DEDUP --> PRETRAIN
        DEDUP --> SFT
        BLOCK --> DEDUP
        REG --> PRETRAIN
        REG --> SFT
    end
```

## Detailed Design

### 1. MCP Evaluation (`src/eval/mcp_eval.py`)
- **Benchmarks covered**:
  - `ScaleAI/MCP-Atlas` (`cc-by-4.0`, 36 real-world MCP servers; multi-server tool selection & multi-turn orchestration).
  - `Salesforce/MCP-Universe` (multi-server MCP task execution & tool-call verification).
- **Data structures & loaders**:
  - `MCPTask` dataclass (`task_id`, `benchmark`, `category`, `servers`, `tools`, `messages`, `gold_calls`, `expected_answer`, `meta`).
  - `load_mcp_atlas(*, fixture_only: bool = True, path: Optional[Path] = None, split: str = "test") -> List[MCPTask]`
  - `load_mcp_universe(*, fixture_only: bool = True, path: Optional[Path] = None, split: str = "test") -> List[MCPTask]`
  - Synthetic offline fixtures (`MCP_ATLAS_FIXTURE`, `MCP_UNIVERSE_FIXTURE`) covering:
    1. Single-server and multi-server namespaced tool calls (`mcp__<server>__<tool>`).
    2. High-server-count deferred discovery (`>= 20` servers triggering `render_deferred_mcp_system` and `list_mcp_tools`).
    3. Schema-error recovery turn (`format_schema_error` feedback loop) when `tool_executor` is provided.
- **Scoring (`score_mcp_task`, `evaluate_mcp`)**:
  - Accepts `generate_fn(messages) -> str` and optional `tool_executor(server, tool, arguments) -> dict` with `max_turns: int = 4`.
  - Parses `<tool_call>` blocks via `bfcl_adapter.parse_tool_calls`, validates namespacing via `tool_sources.is_valid_mcp_tool_name` / `parse_mcp_tool_name`, and checks schema validity via `tool_sources.validate_call_against_tools`.
  - Returns `n_tasks`, `pass_rate`, `tool_selection_accuracy`, `schema_valid_rate`, `deferred_discovery_rate` (fraction of `>= 20`-server tasks that called `list_mcp_tools`), `per_server_accuracy`, and per-task `results`.
  - Empty task list returns `n_tasks: 0` with `float("nan")` rates (anti-vacuity).

### 2. SkillsBench Paired Evaluation (`src/eval/skillsbench_eval.py`)
- **Benchmark covered**: `benchflow/skillsbench` / `benchflow/skillsbench-data` (`apache-2.0`).
- **Data structures & loader**:
  - `SkillsBenchTask` dataclass (`task_id`, `domain`, `prompt`, `skills` — list of `{name, description, path, content}`, `expected_patterns` / `expected_answer`, `meta`).
  - `load_skillsbench(*, fixture_only: bool = True, path: Optional[Path] = None, split: str = "test") -> List[SkillsBenchTask]`
  - Offline synthetic fixture (`SKILLSBENCH_FIXTURE`) covering multiple domains (e.g., `repo_ops`, `data_transform`, `api_debug`) with concise `SKILL.md` entries.
- **Paired evaluation (`evaluate_skillsbench`)**:
  - For each task, runs two isolated conditions via `generate_fn`:
    1. `without_skill`: system prompt has standard coding-agent tools (no `<skills>` block).
    2. `with_skill`: system prompt appends `tool_sources.render_skills_block(task.skills)` (metadata only: `name`, `description`, `path` — progressive disclosure). If the model emits a `view_file` `<tool_call>` targeting a declared skill `path`, the harness serves the skill's `content` as a `<tool_response>` turn (bounded by `max_turns: int = 4`) and records `loaded_skill=True`.
  - Verification uses pluggable `verify_fn(response, task) -> bool` (default deterministic verifier checks `expected_patterns` / `expected_answer` against the final assistant response).
  - Summary metrics: `n_tasks`, `without_skill_pass_rate`, `with_skill_pass_rate`, `skill_lift` (`with_skill_pass_rate - without_skill_pass_rate`), `progressive_disclosure_rate`, `per_domain`, and per-task `results`.

### 3. Web Content Extraction Evaluation (`src/eval/web_extract_eval.py`)
- **Benchmark covered**: `firecrawl/scrape-content-dataset-v1` (`mit`).
- **Data structures & loader**:
  - `WebExtractTask` dataclass (`task_id`, `url`, `raw_html`, `gold_markdown`, `noise_snippets`, `required_headings`, `meta`).
  - `load_firecrawl_scrape_v1(*, fixture_only: bool = True, path: Optional[Path] = None, split: str = "test") -> List[WebExtractTask]`
  - Offline synthetic fixture (`FIRECRAWL_SCRAPE_FIXTURE`) with realistic noisy HTML (cookie consent banner, top nav, sidebar ads, footer copyright, main technical article with headings, code fences, and lists).
- **Scoring (`score_web_extraction`, `evaluate_web_extract`)**:
  - Pure-stdlib deterministic metrics:
    - `content_precision`, `content_recall`, `content_f1`: bag-of-tokens (lowercased word tokens) F1 between predicted markdown and `gold_markdown`.
    - `noise_leakage_rate`: fraction of `noise_snippets` (lowercased substring match) appearing in predicted markdown (`0.0` if `noise_snippets` is empty). `noise_rejection_rate = 1.0 - noise_leakage_rate`.
    - `structure_preservation`: fraction of `required_headings` / structural markers (headings, fenced code blocks) preserved in predicted markdown.
    - `passed`: `content_f1 >= min_f1` (default `0.70`) and `noise_rejection_rate >= min_noise_rejection` (default `0.90`).
  - Summary metrics: `n_tasks`, `mean_content_f1`, `mean_noise_leakage_rate`, `mean_noise_rejection_rate`, `mean_structure_preservation`, `pass_rate`, and per-task `results`.

### 4. Unified Runner (`src/eval/agentic_suite.py`)
- Exposes `verify_eval_only_isolation() -> dict` checking that every canonical ID in `corpus_registry.AGENTIC_EVAL_ONLY_DATASETS` is rejected by `corpus_registry.check_dataset_exclusion` with category `"eval_only"`.
- Exposes `evaluate_agentic_suite(generate_fn, *, benchmarks=None, fixture_only=True, tool_executor=None, verify_fn=None) -> dict` running any subset (default all four: `mcp_atlas`, `mcp_universe`, `skillsbench`, `firecrawl_scrape_v1`).
- Provides a thin CLI (`python -m src.eval.agentic_suite --fixture-only --json-out ...`) for offline smoke runs and reporting.

### 5. Eval-Only Isolation & Default-On Decontamination
- **`src/data/corpus_registry.py`**:
  - Add to `HARD_EXCLUDED_DATASETS` (`FORBIDDEN_DATASETS`):
    - `"salesforce/mcp-universe": ("eval_only", "held-out MCP-Universe evaluation benchmark")`
    - `"mcp-universe": ("eval_only", "held-out MCP-Universe evaluation benchmark")`
    - `"firecrawl/scrape-content-dataset-v1": ("eval_only", "held-out Firecrawl scrape-content-v1 evaluation benchmark")`
    - `"scrape-content-dataset-v1": ("eval_only", "held-out Firecrawl scrape-content-v1 evaluation benchmark")`
  - Add corresponding entries to `_FORBIDDEN_SUBSTRINGS`.
  - Export `AGENTIC_EVAL_ONLY_DATASETS: Tuple[str, ...] = ("ScaleAI/MCP-Atlas", "Salesforce/MCP-Universe", "benchflow/skillsbench", "benchflow/skillsbench-data", "firecrawl/scrape-content-dataset-v1")`.
- **`src/data/dedup.py`**:
  - Extend `DEFAULT_CANARY_STRINGS` to include `"skills-bench-canary"`, `"scaleai/mcp-atlas"`, `"mcp-universe"`, `"firecrawl/scrape-content-dataset-v1"`.
  - Add `default_canary_decontaminator() -> Decontaminator` returning `Decontaminator(set(), canaries=DEFAULT_CANARY_STRINGS)`.
  - Add `messages_contaminated(messages: Sequence[dict], decon: Decontaminator) -> bool` inspecting every message's `content` string.
- **Pretrain & Mid-Train Builders (`src/data/corpus.py`, `src/data/datatrove_pipeline.py`)**:
  - `build_corpus(..., decontaminator=None, enforce_canaries: bool = True, ...)`: when `decontaminator is None` and `enforce_canaries` is True, instantiate `default_canary_decontaminator()` and run `decontaminate(cleaned, active_decon, stats=dedup_stats)`.
  - `clean_pipeline(..., decontaminator=None, enforce_canaries: bool = True, ...)`: same default-on canary guard so Stage A (pretrain) and Stage B (WSD mid-train/annealing) pipelines always drop canary-contaminated documents.
- **SFT Builders (`src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, `src/data/tool_sft.py`)**:
  - Add optional `decontaminator=None` and `enforce_canaries: bool = True` keyword arguments to `build_instruct_sft`, `build_reasoning_sft`, and `build_tool_sft`.
  - Filter rows via `messages_contaminated(row["messages"], active_decon)` before writing cleaned/tokenized JSONL, and record `"n_decontam_dropped": n_decontam_dropped` in every manifest.
- **Decontamination Blocklist (`scripts/build_decontam_blocklist.py` + `eval_sets/decontam/`)**:
  - Add synthetic canary JSONL files `eval_sets/decontam/mcp_universe_canary.jsonl` and `eval_sets/decontam/firecrawl_scrape_canary.jsonl` and register `"mcp_universe"` and `"firecrawl_scrape_v1"` in `_BUILTIN`.

### 6. Seam Guard & Living Documentation
- Register `"src.eval.mcp_eval"`, `"src.eval.skillsbench_eval"`, `"src.eval.web_extract_eval"`, and `"src.eval.agentic_suite"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- Add `EVAL-16` row to `docs/feature-matrix.md` and `docs/test-plan.md` (mirroring row-for-row).

## Risks & Trade-Offs

- **Default-on canary filtering on existing corpus/SFT tests**: Existing tests use synthetic/handauthored data without benchmark canary strings, so `enforce_canaries=True` is backward-compatible with zero false positives while closing the silent bypass where `decontaminator=None` skipped canary checks.
- **Offline fixtures vs. live HF splits**: Checking in synthetic schema-matched fixtures avoids committing third-party benchmark data (preventing accidental self-contamination) while keeping CI fast and hermetic. Live pulls lazily import `datasets` only when `fixture_only=False`.
