# Tasks: Decontaminated Agentic Eval Suite (#498)

## 1. Eval-Only Isolation & Default-On Decontamination Across Builders

- [x] 1.1 Update `src/data/corpus_registry.py` to add `Salesforce/MCP-Universe`, `mcp-universe`, `firecrawl/scrape-content-dataset-v1`, and `scrape-content-dataset-v1` to `HARD_EXCLUDED_DATASETS` (`FORBIDDEN_DATASETS`) and `_FORBIDDEN_SUBSTRINGS` under category `"eval_only"`, and export `AGENTIC_EVAL_ONLY_DATASETS`.
- [x] 1.2 Extend `src/data/dedup.py` with `"mcp-universe"` and `"firecrawl/scrape-content-dataset-v1"` in `DEFAULT_CANARY_STRINGS`, plus `default_canary_decontaminator()` and `messages_contaminated(messages, decon)` helpers.
- [x] 1.3 Wire default-on canary decontamination (`enforce_canaries: bool = True`) into pretrain and mid-train corpus builders (`src/data/corpus.py::build_corpus` and `src/data/datatrove_pipeline.py::clean_pipeline`) so records containing `skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, or `firecrawl/scrape-content-dataset-v1` are dropped even when `decontaminator is None`.
- [x] 1.4 Wire default-on canary decontamination (`decontaminator=None`, `enforce_canaries: bool = True`) into SFT builders (`src/data/instruct_sft.py::build_instruct_sft`, `src/data/reasoning_sft.py::build_reasoning_sft`, `src/data/tool_sft.py::build_tool_sft`), dropping contaminated chat rows before writing cleaned/tokenized JSONL and recording `n_decontam_dropped` in each manifest.
- [x] 1.5 Add synthetic canary fixtures `eval_sets/decontam/mcp_universe_canary.jsonl` and `eval_sets/decontam/firecrawl_scrape_canary.jsonl` and register them in `scripts/build_decontam_blocklist.py::_BUILTIN`.
- [x] 1.6 Verify Slice 1 with `.venv/bin/python -m pytest tests/test_dedup.py tests/test_corpus.py tests/test_instruct_sft.py tests/test_reasoning_sft.py tests/test_tool_sft.py tests/test_build_decontam_blocklist.py -q`.

## 2. Portable Agentic Eval Adapters (`src/eval/`)

- [x] 2.1 Implement `src/eval/mcp_eval.py` with `MCPTask`, offline fixtures (`MCP_ATLAS_FIXTURE`, `MCP_UNIVERSE_FIXTURE`), `load_mcp_atlas`, `load_mcp_universe` (lazy `datasets` import when `fixture_only=False`), `score_mcp_task`, and `evaluate_mcp` supporting multi-server `mcp__<server>__<tool>` validation, 20+ server deferred discovery (`list_mcp_tools`), multi-turn `tool_executor` schema-error recovery, and anti-vacuity `NaN` on empty input.
- [x] 2.2 Implement `src/eval/skillsbench_eval.py` with `SkillsBenchTask`, `SKILLSBENCH_FIXTURE`, `load_skillsbench`, and paired `evaluate_skillsbench` running both `without_skill` and `with_skill` (`<skills>` progressive disclosure + `view_file` loading) and reporting `without_skill_pass_rate`, `with_skill_pass_rate`, `skill_lift`, `progressive_disclosure_rate`, and per-domain breakdown.
- [x] 2.3 Implement `src/eval/web_extract_eval.py` with `WebExtractTask`, `FIRECRAWL_SCRAPE_FIXTURE`, `load_firecrawl_scrape_v1`, `score_web_extraction`, and `evaluate_web_extract` computing token-level `content_f1`, `noise_leakage_rate`, `noise_rejection_rate`, `structure_preservation`, and `pass_rate`.
- [x] 2.4 Implement `src/eval/agentic_suite.py` providing `verify_eval_only_isolation()`, `evaluate_agentic_suite(...)`, and a CLI (`python -m src.eval.agentic_suite --fixture-only`) aggregating all four benchmarks with zero live-LSP tools.
- [x] 2.5 Register `"src.eval.mcp_eval"`, `"src.eval.skillsbench_eval"`, `"src.eval.web_extract_eval"`, and `"src.eval.agentic_suite"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] 2.6 Verify portable seam hygiene with `.venv/bin/python -m pytest tests/test_import_guard.py -q`.

## 3. Comprehensive Unit & Decontamination Tests

- [x] 3.1 Add `tests/test_agentic_eval_suite.py` covering:
  - MCP-Atlas and MCP-Universe single-server, multi-server, deferred-discovery (20+ servers), schema-error recovery, malformed call, and empty-input (`NaN`) scoring.
  - SkillsBench paired `without_skill` vs `with_skill` scoring, positive/zero `skill_lift`, `view_file` progressive-disclosure tracking, and empty-input (`NaN`) behavior.
  - Firecrawl `scrape-content-dataset-v1` clean extraction vs. boilerplate noise leakage penalty, structure preservation, and threshold gating.
  - Unified `evaluate_agentic_suite` report shape and `eval_only_isolation_verified == True`.
  - Eval-only isolation test asserting all four benchmarks (`ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`, `benchflow/skillsbench`, `benchflow/skillsbench-data`, `firecrawl/scrape-content-dataset-v1`) are in `FORBIDDEN_DATASETS` and rejected by training loaders (`sft_sources`, `tool_sources`, `reasoning_traces`, `dpo_sources`, `rlvr_sources`, `corpus_registry.assert_dataset_allowed`).
  - Decontamination test confirming `skills-bench-canary` and `ScaleAI/MCP-Atlas` prompts are dropped by default across pretrain (`build_corpus`), mid-train (`clean_pipeline` / `WSD_ANNEAL_BLEND` path), and SFT builders (`build_instruct_sft`, `build_reasoning_sft`, `build_tool_sft`) with accurate `n_decontam_dropped` / `dropped_decontam` counts.
- [x] 3.2 Run targeted test suite: `.venv/bin/python -m pytest tests/test_agentic_eval_suite.py tests/test_import_guard.py tests/test_dedup.py tests/test_build_decontam_blocklist.py -q`.

## 4. Living Documentation & Final Verification

- [x] 4.1 Update `docs/feature-matrix.md` to add `EVAL-16` (Decontaminated agentic eval suite: MCP-Atlas, MCP-Universe, SkillsBench paired eval, Firecrawl scrape-content-v1 + eval-only isolation, `#498`) under `## Evaluation`.
- [x] 4.2 Update `docs/test-plan.md` to add the matching `EVAL-16` row documenting `tests/test_agentic_eval_suite.py`, `tests/test_import_guard.py`, `tests/test_dedup.py`, edge cases covered, and offline-fixture CI scope.
- [x] 4.3 Run full verification suite before commit: `.venv/bin/python -m pytest tests/test_agentic_eval_suite.py tests/test_import_guard.py tests/test_dedup.py tests/test_corpus.py tests/test_instruct_sft.py tests/test_reasoning_sft.py tests/test_tool_sft.py tests/test_build_decontam_blocklist.py tests/test_sft_sources.py tests/test_tool_sft.py tests/test_dpo_sources.py tests/test_reasoning_traces.py -q -rs`.
