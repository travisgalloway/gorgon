# Proposal

## Why

Gorgon's corpus registry, code loaders, SFT/tool-use sources, RLVR prompt loaders, and decontamination guards still pin 2025-era datasets (`bigcode/the-stack-v2-dedup` restricted to 8 languages, `HuggingFaceFW/fineweb` `CC-MAIN-2025-26`) and lack 2026 clean-license MCP, coding-agent, SkillMD, and web-search RLVR datasets. Upgrading the corpus pipeline for GitHub issue #494 brings full-language Stack v3 pretraining, 2026 web/docs/SkillMD freshness, open-weight agentic/MCP/SWE SFT trajectories, web-research RLVR prompts, and expanded hard-exclusion and decontamination guards before large-scale M12 training runs.

## What Changes

- **Pretraining & Mid-Training Freshness (`src/data/corpus_registry.py`, `src/data/stack_v2.py`, `src/data/datatrove_pipeline.py`, `src/data/shard.py`, `docs/design/08-corpus-pipeline.md`)**:
  - Replace `bigcode/the-stack-v2-dedup` in `BASE_PRETRAIN_BLEND` with permissive-filtered, full-dataset, all-language `HuggingFaceCode/stack-v3-train` (`odc-by`, filtered via `detected_licenses` to permissive licenses).
  - Remove the 8-language restriction (`STACK_V2_LANGUAGES`) across coding corpus loaders (`stack-v3-train`, `HuggingFaceTB/stack-edu`, `common-pile/stackv2_edu_filtered`) while retaining backward-compatible legacy symbols/exports where existing callers/tests import them.
  - Update `domain_id_for()` (accepting optional `is_code: bool = False` or record metadata) so any code language/record with `is_code=True` maps to `DOMAIN_IDS["code"]` while preserving arbitrary language tags.
  - Bump `HuggingFaceFW/fineweb` from `CC-MAIN-2025-26` to a configurable 2026 snapshot constant (`FINEWEB_DEFAULT_SNAPSHOT = "CC-MAIN-2026-04"`).
  - Expand `UPSTREAM_OFFICIAL_DOCS` and `UPSTREAM_OFFICIAL_DOCS_LICENSES` with 2026 snapshots of the MCP specification, Agent Skills spec, Firecrawl docs, Rust/Cargo, TypeScript, and Python docs.
  - Add permissive-filtered `FayeZC/SkillMD-138K` (`cc-by-4.0` compilation; individual files filtered by permissive repo license) to Stage B `WSD_ANNEAL_BLEND` with a dedicated loader/filter helper.
- **Coding Agent, MCP & Tool-Use SFT (`src/data/tool_sources.py`)**:
  - Add `Agent-Ark/Toucan-1.5M` (`apache-2.0`, open-weight teachers) converted to Gorgon's `<tools>` / `<tool_call>` / `<tool_response>` ChatML format with namespaced `mcp__<server>__<tool>` schemas reusing `format_mcp_tool_name` / `validate_mcp_tool_name`.
  - Add `nvidia/Nemotron-Agentic-v1` (`cc-by-4.0`, open-weight Qwen3 / GPT-OSS teachers).
  - Add `nvidia/Nemotron-SWE-v1` (`cc-by-4.0`, `Qwen3-Coder-480B-A35B-Instruct`) and `nvidia/Open-SWE-Traces` (`cc-by-4.0`, open-weight Qwen/DeepSeek/MiniMax/GLM) with a row-level model provenance filter asserting zero Claude or proprietary-model rows.
  - Enforce `assert_dataset_allowed()` on every new loader and register them in `SOURCE_LICENSES` and `_LOADERS`.
- **Web Search / Research RLVR (`src/data/rlvr_sources.py`)**:
  - Add `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, and `callanwu/WebWalkerQA` loaders for on-policy search/browse RLVR using Gorgon's `web_search` / `fetch_web_page` / Firecrawl tools, enforcing `assert_dataset_allowed()` and registering them in `SOURCE_LICENSES` and `_LOADERS`.
- **Exclusion & Decontamination Guards (`src/data/corpus_registry.py`, `src/data/dedup.py`, `scripts/build_decontam_blocklist.py`, `eval_sets/decontam/`)**:
  - Add `Salesforce/APIGen-MT-5k` (`cc-by-nc-4.0`), `nvidia/Nemotron-Pretraining-Code-v2`, `nvidia/Nemotron-Pretraining-Code-v3`, `benchflow/skillsbench`, `benchflow/skillsbench-data`, `ScaleAI/MCP-Atlas`, and `nvidia/Nemotron-AIQ-Agentic-Safety-Dataset` to `HARD_EXCLUDED_DATASETS` / `FORBIDDEN_DATASETS` and `_FORBIDDEN_SUBSTRINGS`.
  - Add `skills-bench-canary` and `ScaleAI/MCP-Atlas` decontamination markers/entries to the decontamination filter and blocklist builder so they remain clean eval-only benchmarks.

## Scope & Non-Goals

- **Scope**: GitHub issue #494 — corpus registry, pretrain/anneal loaders, SFT tool/agent loaders, RLVR web-search loaders, hard-exclusion guards, decontamination blocklist/canary filters, unit tests, and `docs/design/08-corpus-pipeline.md` updates.
- **Non-Goals**: Downloading multi-terabyte live Hugging Face datasets during CI/tests, modifying model architecture or hardware backends (`mlx`/`torch`), altering Rust harness code, or changing RLVR reward execution infrastructure.

## Capabilities

### New Capabilities
<!-- None; all changes extend existing data capabilities. -->

### Modified Capabilities
- `data/pretrain-and-anneal-corpus`: Replace Stack v2 with full-dataset all-language permissive-filtered Stack v3, remove 8-language restrictions, generalize `domain_id_for()` for arbitrary code languages, bump FineWeb to `CC-MAIN-2026-04`, expand upstream official docs, and add permissive-filtered `FayeZC/SkillMD-138K` to Stage B `WSD_ANNEAL_BLEND`.
- `data/posttrain-corpus`: Add `Toucan-1.5M` (MCP-namespaced), `Nemotron-Agentic-v1`, `Nemotron-SWE-v1`, and provenance-filtered `Open-SWE-Traces` SFT tool loaders, plus `ASearcher-train-data`, `Search-R1-Data`, and `WebWalkerQA` web-search RLVR loaders.
- `data/corpus-hygiene-and-filtering`: Expand `HARD_EXCLUDED_DATASETS` with 7 newly excluded/eval-only/NC/gated datasets and add `skills-bench-canary` and `ScaleAI/MCP-Atlas` decontamination guards.

## Impact

- **Affected modules**: `src/data/corpus_registry.py`, `src/data/stack_v2.py`, `src/data/datatrove_pipeline.py`, `src/data/shard.py`, `src/data/tool_sources.py`, `src/data/rlvr_sources.py`, `src/data/dedup.py`, `scripts/build_decontam_blocklist.py`.
- **Affected docs & eval artifacts**: `docs/design/08-corpus-pipeline.md`, `eval_sets/decontam/blocklist.txt`, `eval_sets/decontam/blocklist.manifest.json`.
- **Affected tests**: `tests/test_filters.py`, `tests/test_stack_v2.py`, `tests/test_tool_sft.py`, `tests/test_data_pipeline.py`, `tests/test_build_decontam_blocklist.py`, `tests/test_dedup.py`, `tests/test_import_guard.py`.
- **Invariants preserved**: All touched modules remain strictly above the hardware seam (zero `mlx`/`torch`/`bitsandbytes` imports), all datasets are clean-license non-Claude, and all new loaders support offline fixture iteration (`rows=`) for hermetic CI.
