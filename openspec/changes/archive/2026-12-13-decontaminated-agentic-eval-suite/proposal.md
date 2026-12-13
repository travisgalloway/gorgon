# Proposal

## Why

Gorgon's post-training and runtime stack now targets modern agentic capabilities — namespaced multi-server MCP orchestration with deferred discovery, `SKILL.md` progressive disclosure, and Firecrawl-style noisy-web content extraction (`#496`) — yet `src/eval/` currently only covers legacy function calling (BFCL) and code/prose suites. Without uncontaminated 2025–2026 agentic benchmarks and default-on canary decontamination across pretrain, mid-train, and SFT builders, regressions in agentic tool orchestration or accidental benchmark leakage into training corpora would go undetected.

This change addresses GitHub issue **#498** (`[Eval / P1] Integrate decontaminated agentic eval suite (MCP-Atlas, MCP-Universe, SkillsBench, Firecrawl scrape-content-v1)`).

## What Changes

- **MCP Evaluation Adapters (`src/eval/mcp_eval.py`)**: Add portable, offline-testable harness adapters and scoring cores for `ScaleAI/MCP-Atlas` (`cc-by-4.0`, 36 real-world MCP servers) and `Salesforce/MCP-Universe`, reusing `src.data.tool_sources` MCP naming/deferred-discovery conventions and `src.eval.bfcl_adapter.parse_tool_calls`.
- **SkillsBench Paired Evaluation (`src/eval/skillsbench_eval.py`)**: Add paired `with_skill` vs. `without_skill` evaluation adapter for `benchflow/skillsbench` / `benchflow/skillsbench-data` (`apache-2.0`), measuring baseline pass rate, with-skill pass rate, skill lift, and `SKILL.md` progressive-disclosure (`view_file`) usage.
- **Web Content Extraction Evaluation (`src/eval/web_extract_eval.py`)**: Add clean-markdown vs. noise extraction eval adapter for `firecrawl/scrape-content-dataset-v1` (`mit`), scoring token F1, boilerplate noise leakage/rejection rate, and markdown structure preservation.
- **Unified Agentic Eval Suite Runner (`src/eval/agentic_suite.py`)**: Add a single portable runner and JSON summary aggregator combining all four benchmarks with an eval-only isolation self-check against `FORBIDDEN_DATASETS`.
- **Complete Eval-Only Isolation (`src/data/corpus_registry.py`)**: Extend `HARD_EXCLUDED_DATASETS` / `FORBIDDEN_DATASETS` and `_FORBIDDEN_SUBSTRINGS` so all four benchmarks (`ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`, `benchflow/skillsbench`, `benchflow/skillsbench-data`, `firecrawl/scrape-content-dataset-v1`) are hard-excluded from every training loader.
- **Default-On Canary Decontamination Across Builders (`src/data/dedup.py`, `src/data/corpus.py`, `src/data/datatrove_pipeline.py`, `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, `src/data/tool_sft.py`)**: Enforce `skills-bench-canary` and `ScaleAI/MCP-Atlas` (plus `MCP-Universe` and `firecrawl/scrape-content-dataset-v1`) canary decontamination by default across pretrain, mid-train, and SFT builders, recording drop counts in stats/manifests.
- **Portable Seam Registration & Living Docs**: Register all new `src/eval/` modules in `tests/test_import_guard.py::PORTABLE_MODULES` and update `docs/feature-matrix.md` and `docs/test-plan.md` with the new `EVAL-16` gate.

### Non-Goals

- Running live network downloads of full Hugging Face benchmark splits in default CI (live pulls remain opt-in; CI exercises deterministic synthetic offline fixtures matching upstream schemas).
- Executing real external third-party MCP servers or live Docker containers during unit tests (adapters accept pluggable `generate_fn` and `tool_executor` callables).
- Modifying hardware backends (`mlx` / `torch`) or adding live-LSP tools to agentic inference/eval.

## Capabilities

### New Capabilities
- `eval/agentic-eval-suite`: Portable evaluation adapters, scoring metrics, offline fixtures, and unified runner for MCP-Atlas, MCP-Universe, SkillsBench paired evaluation, and Firecrawl `scrape-content-dataset-v1` web content extraction.

### Modified Capabilities
- `data/corpus-hygiene-and-filtering`: Expand `FORBIDDEN_DATASETS` eval-only hard-exclusion coverage to include `MCP-Universe` and `firecrawl/scrape-content-dataset-v1` alongside `ScaleAI/MCP-Atlas` and `benchflow/skillsbench`, and enforce default-on benchmark canary decontamination across pretrain, mid-train, and SFT corpus builders.

## Impact

- **Affected modules**: `src/eval/mcp_eval.py`, `src/eval/skillsbench_eval.py`, `src/eval/web_extract_eval.py`, `src/eval/agentic_suite.py`, `src/data/corpus_registry.py`, `src/data/dedup.py`, `src/data/corpus.py`, `src/data/datatrove_pipeline.py`, `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, `src/data/tool_sft.py`, `scripts/build_decontam_blocklist.py`.
- **Affected tests**: `tests/test_import_guard.py`, `tests/test_agentic_eval_suite.py`, `tests/test_dedup.py`, `tests/test_corpus.py`, `tests/test_instruct_sft.py`, `tests/test_reasoning_sft.py`, `tests/test_tool_sft.py`, `tests/test_build_decontam_blocklist.py`.
- **Affected docs**: `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Invariants preserved**: Zero `mlx`/`torch`/`bitsandbytes` imports above the hardware seam; zero live-LSP tools in eval/inference; zero third-party benchmark rows committed to the repository (synthetic schema-matched fixtures only).
