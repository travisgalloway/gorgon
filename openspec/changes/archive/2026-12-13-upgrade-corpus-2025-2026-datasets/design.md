# Design

## Context

See `proposal.md` for motivation and GitHub issue #494 scope. Currently:
- `src/data/corpus_registry.py` pins `bigcode/the-stack-v2-dedup` (restricted to 8 languages in `STACK_V2_LANGUAGES`), pins `HuggingFaceFW/fineweb` to `CC-MAIN-2025-26`, lists 6 upstream docs in `UPSTREAM_OFFICIAL_DOCS`, and maps only 8 hardcoded languages in `domain_id_for()`.
- `src/data/stack_v2.py` streams Stack v2 metadata + Software Heritage S3 blobs and defaults `iter_stack_v2_multilang` to `STACK_V2_LANGUAGES`.
- `src/data/tool_sources.py` already provides Phase 2 MCP helpers (`format_mcp_tool_name`, `validate_mcp_tool_name`, `is_mcp_tool_name`, `render_tool_system`, `format_tool_call`, `format_tool_response`), and supports `handauthored`, `coding_agent`, `xlam`, `toolace`, `when2call`.
- `src/data/rlvr_sources.py` supports coding (`deepcoder`, `verifiable_coding`), math (`dapo_math_17k`, `deepscaler`), and Docker-only SWE (`swe_smith_env`, `swe_rebench_env`).
- `src/data/dedup.py` implements `Decontaminator` (13-gram + 7-gram word matching) and `scripts/build_decontam_blocklist.py` builds `eval_sets/decontam/blocklist.txt` + `blocklist.manifest.json`.

All modified modules live strictly above the hardware seam (`tests/test_import_guard.py`) — pure Python stdlib + `numpy` where already used, with `datasets` imported lazily inside loaders.

## Architecture Overview

```mermaid
flowchart TD
    Reg["src/data/corpus_registry.py\n(HARD_EXCLUDED_DATASETS, BASE_PRETRAIN_BLEND,\nWSD_ANNEAL_BLEND, FINEWEB_DEFAULT_SNAPSHOT,\nUPSTREAM_OFFICIAL_DOCS, domain_id_for)"]
    Stack["src/data/stack_v2.py\n(iter_stack_v3_all_langs,\niter_skillmd_permissive,\nlegacy Stack v2 compat)"]
    Tool["src/data/tool_sources.py\n(toucan_1_5m, nemotron_agentic_v1,\nnemotron_swe_v1, open_swe_traces\n+ MCP naming + provenance guard)"]
    RLVR["src/data/rlvr_sources.py\n(asearcher, search_r1, webwalker_qa\n+ web_search/fetch_web_page tools)"]
    Decontam["src/data/dedup.py &\nscripts/build_decontam_blocklist.py\n(skills-bench-canary & MCP-Atlas)"]
    Pipe["src/data/datatrove_pipeline.py &\nsrc/data/shard.py"]

    Reg --> Stack
    Reg --> Tool
    Reg --> RLVR
    Reg --> Pipe
    Stack --> Pipe
    Decontam --> Pipe
```

## Goals / Non-Goals

**Goals:**
- Upgrade Stage A Base Pretraining and Stage B WSD Annealing blends to 2026 clean-license datasets while maintaining exact `sum(weight) == 1.0` invariants.
- Remove the 8-language coding restriction across `stack-v3-train`, `stack-edu`, and `stackv2_edu_filtered`, and generalize `domain_id_for(domain, *, is_code=False)` so any arbitrary language tag maps to `DOMAIN_IDS["code"]` when `is_code=True`.
- Add offline-testable (`rows=`) row mappers and lazy HF loaders for all new SFT (`Toucan-1.5M`, `Nemotron-Agentic-v1`, `Nemotron-SWE-v1`, `Open-SWE-Traces`) and RLVR (`ASearcher-train-data`, `Search-R1-Data`, `WebWalkerQA`) datasets.
- Enforce strict row-level open-weight provenance filtering on `nvidia/Open-SWE-Traces` and strict permissive-license filtering on `HuggingFaceCode/stack-v3-train` and `FayeZC/SkillMD-138K`.
- Expand hard-exclusion and decontamination coverage for 7 newly excluded datasets plus `skills-bench-canary` and `ScaleAI/MCP-Atlas`.

**Non-Goals:**
- Removing legacy Stack v2 functions (`iter_stack_v2_ts`, `iter_stack_v2_multilang`, `download_contents`, `STACK_V2_LANGUAGES`) that existing tests/scripts import.
- Adding new third-party dependencies or touching `mlx`/`torch` backend files.

## Decisions

1. **Stack v3 & All-Language Code Ingestion (`src/data/corpus_registry.py`, `src/data/stack_v2.py`, `src/data/datatrove_pipeline.py`)**
   - *Choice*: Replace `SourceSpec("stack-v2-dedup", "bigcode/the-stack-v2-dedup", ...)` in `BASE_PRETRAIN_BLEND` with `SourceSpec("stack-v3-train", "HuggingFaceCode/stack-v3-train", "odc-by", "code", "filtered_repo_code", 0.18, is_code=True)`. Add `iter_stack_v3_all_langs(...)` in `src/data/stack_v2.py` that streams `HuggingFaceCode/stack-v3-train` (full dataset, no language config filter), extracts text from `content`/`text`, normalizes the row's `lang`/`language` tag verbatim (defaulting to `"code"` if absent), and filters via `detected_licenses` using `filters.is_permissive` (requiring at least one detected license and all detected licenses—or primary license—permissive; specifically rejecting copyleft/unknown). Keep `STACK_V2_LANGUAGES` and `iter_stack_v2_ts` / `iter_stack_v2_multilang` for backward compatibility, and update `iter_source_records()` in `src/data/datatrove_pipeline.py` so `stack-v3-train`, `stack-edu`, and `common-pile/stackv2_edu_filtered` do not restrict languages and apply permissive license filtering when `detected_licenses` is present.
   - *Alternative*: Delete `stack_v2.py` and rename to `stack_v3.py`. Rejected because `tests/test_stack_v2.py`, `scripts/build_ts_clean_corpus.py`, and `tests/test_import_guard.py` reference `src.data.stack_v2`; adding `iter_stack_v3_all_langs` inside `src/data/stack_v2.py` preserves zero-breakage compatibility and stays automatically covered by `PORTABLE_MODULES`.

2. **Generalized `domain_id_for()` & Shard Sidecars (`src/data/corpus_registry.py`, `src/data/shard.py`)**
   - *Choice*: Extend `domain_id_for(domain: str | int | None, *, is_code: bool = False) -> int`. If `domain` is an explicit `DOMAIN_IDS` key or valid uint8 int, return it; if `is_code=True` and `domain` is any non-empty language/source string not matching another explicit domain, return `DOMAIN_IDS["code"]`. Also add `"stack-v3"` / `"stack-v3-train"` and `"skillmd"` / `"skillmd-138k"` aliases. In `src/data/shard.py`, `_resolve_domain_id` continues calling `domain_id_for(key)` cleanly.
   - *Alternative*: Maintain a static 770-language allowlist. Rejected because it is brittle and unnecessary when `Record.meta["is_code"]` already identifies code records.

3. **FineWeb 2026 Snapshot, Expanded Official Docs, and SkillMD-138K in Stage B (`src/data/corpus_registry.py`, `src/data/stack_v2.py`, `src/data/datatrove_pipeline.py`)**
   - *Choice*:
     - Define `FINEWEB_DEFAULT_SNAPSHOT: str = "CC-MAIN-2026-04"` in `src/data/corpus_registry.py` and use `subset=FINEWEB_DEFAULT_SNAPSHOT` on `fineweb-v1.4` (renamed or kept as `fineweb-2026` / `fineweb-v1.4` — keep `name="fineweb-2026"` or keep `"fineweb-v1.4"`? Keeping `name="fineweb-v1.4"` or checking tests: `tests/test_filters.py` only inspects `dolma3`, `official-docs`, `official-docs-anneal`, `smoltalk2-qwen`, so `name="fineweb-2026"` or `"fineweb-v1.4"` both pass; keeping `"fineweb-v1.4"` or `"fineweb"` with `subset=FINEWEB_DEFAULT_SNAPSHOT` avoids churn while updating the snapshot).
     - Expand `UPSTREAM_OFFICIAL_DOCS` with 2026 entries: `mcp-spec` (`https://github.com/modelcontextprotocol/modelcontextprotocol`, `"mit"`), `agent-skills-spec` (`https://github.com/agentskills/agentskills`, `"apache-2.0"`), `firecrawl-docs` (`https://github.com/mendableai/firecrawl-docs`, `"mit"`), `cargo-book` (`https://github.com/rust-lang/cargo`, `"mit-or-apache-2.0"`), alongside existing `typescript-website`, `mdn-content`, `rust-book`, `kubernetes-website`, `python-docs`, `rfcs`. `UPSTREAM_OFFICIAL_DOCS_LICENSES` automatically derives from `UPSTREAM_OFFICIAL_DOCS`.
     - Add `SourceSpec("skillmd-138k", "FayeZC/SkillMD-138K", "cc-by-4.0", "code_docs", "anneal_code", 0.03, is_code=False)` to `WSD_ANNEAL_BLEND`, rebalancing `anneal_code` weights (`stack-edu-anneal` `0.22` + `official-docs-anneal` `0.10` + `opc-annealing` `0.10` + `skillmd-138k` `0.03` = `0.45`, keeping `WSD_ANNEAL_SLICE_WEIGHTS` unchanged and total = `1.0`).
     - Add `iter_skillmd_permissive(*, limit=-1, streaming=True, dataset="FayeZC/SkillMD-138K", rows=None)` in `src/data/stack_v2.py` (and wire permissive repo-license filtering in `iter_source_records()` for `FayeZC/SkillMD-138K`) that checks `repo_license` / `license` / `detected_licenses` against `filters.is_permissive()` before yielding.

4. **Coding Agent, MCP & SWE SFT Loaders (`src/data/tool_sources.py`)**
   - *Choice*: Add 4 pure row mappers + lazy HF loaders with `rows=` offline injection support:
     - `toucan_row_to_messages(row)` / `load_toucan_1_5m(...)` (`Agent-Ark/Toucan-1.5M`, `apache-2.0`): normalizes server/tool declarations into `mcp__<server>__<tool>` via `format_mcp_tool_name()` (sanitizing uppercase/invalid chars into valid lowercase segments when needed and verifying with `validate_mcp_tool_name()`), rewrites matching tool calls to the namespaced name inside `<tool_call>`, and renders tool outputs inside `<tool_response>` user turns.
     - `nemotron_agentic_row_to_messages(row)` / `load_nemotron_agentic_v1(...)` (`nvidia/Nemotron-Agentic-v1`, `cc-by-4.0`): converts multi-turn tool/agent conversations to `<tools>` / `<tool_call>` / `<tool_response>` ChatML.
     - `nemotron_swe_row_to_messages(row)` / `load_nemotron_swe_v1(...)` (`nvidia/Nemotron-SWE-v1`, `cc-by-4.0`): converts SWE coding-agent conversations to `<tools>` / `<tool_call>` / `<tool_response>` ChatML.
     - `is_open_weight_provenance(model_name)` + `open_swe_traces_row_to_messages(row)` / `load_open_swe_traces(...)` (`nvidia/Open-SWE-Traces`, `cc-by-4.0`): enforces row-level provenance filtering requiring an explicit open-weight teacher prefix/token (`qwen`, `deepseek`, `minimax`, `glm`, `gpt-oss`, `kimi`, `llama`, `mistral`, `yi`, `gemma`) and strictly rejecting any row whose `model`/`teacher`/`generator`/`source_model` contains forbidden proprietary markers (`claude`, `anthropic`, `gpt-4`, `gpt-3`, `o1`, `o3`, `openai`, `gemini`, `sonnet`, `opus`, `haiku`) or is missing/unknown.
     - Register `"toucan_1_5m"`, `"nemotron_agentic_v1"`, `"nemotron_swe_v1"`, and `"open_swe_traces"` in `SOURCE_LICENSES` and `_LOADERS`.

5. **Web Search / Research RLVR Loaders (`src/data/rlvr_sources.py`)**
   - *Choice*: Add `load_asearcher(...)` (`inclusionAI/ASearcher-train-data`, `apache-2.0`), `load_search_r1(...)` (`RLinf/Search-R1-Data`, `apache-2.0`), and `load_webwalker_qa(...)` (`callanwu/WebWalkerQA`, `apache-2.0`), each enforcing `assert_dataset_allowed(dataset)`, supporting `rows=` for offline testing, and emitting `{id, prompt, answer, domain: "web_search", tools: ["web_search", "fetch_web_page", "scrape_url"], source, license}`. Register `"asearcher"`, `"search_r1"`, and `"webwalker_qa"` in `SOURCE_LICENSES` and `_LOADERS`.

6. **Expanded Hard-Exclusions & Decontamination Guards (`src/data/corpus_registry.py`, `src/data/dedup.py`, `scripts/build_decontam_blocklist.py`, `eval_sets/decontam/`)**
   - *Choice*:
     - Add to `HARD_EXCLUDED_DATASETS` and `_FORBIDDEN_SUBSTRINGS`:
       - `salesforce/apigen-mt-5k` / `apigen-mt-5k` (`license_restricted`, `CC-BY-NC-4.0 non-commercial license`)
       - `nvidia/nemotron-pretraining-code-v2` / `nemotron-pretraining-code-v2` (`license_restricted`, `gated/restricted pretraining code terms`)
       - `nvidia/nemotron-pretraining-code-v3` / `nemotron-pretraining-code-v3` (`license_restricted`, `gated/restricted pretraining code terms`)
       - `nvidia/nemotron-aiq-agentic-safety-dataset` / `nemotron-aiq-agentic-safety-dataset` (`license_restricted`, `safety eval/restricted dataset`)
       - `benchflow/skillsbench` / `skillsbench` (`eval_only`, `held-out SkillsBench evaluation benchmark`)
       - `benchflow/skillsbench-data` / `skillsbench-data` (`eval_only`, `held-out SkillsBench evaluation data`)
       - `scaleai/mcp-atlas` / `mcp-atlas` (`eval_only`, `held-out ScaleAI MCP-Atlas evaluation benchmark`)
     - Add `DEFAULT_CANARY_STRINGS` (including `"skills-bench-canary"` and `"ScaleAI/MCP-Atlas"` canary/identifier markers) to `Decontaminator` in `src/data/dedup.py` (with optional `canaries` parameter defaulting to `DEFAULT_CANARY_STRINGS` so substring canary matching runs alongside 13-gram/7-gram overlap).
     - Add checked-in synthetic offline fixtures `eval_sets/decontam/skillsbench_canary.jsonl` and `eval_sets/decontam/mcp_atlas_canary.jsonl`, register `"skills_bench_canary"` and `"mcp_atlas"` in `scripts/build_decontam_blocklist.py::_BUILTIN`, and regenerate `eval_sets/decontam/blocklist.txt` and `eval_sets/decontam/blocklist.manifest.json`.

## Risks / Trade-offs

- **[Risk] Upstream Hugging Face column names vary across 2026 datasets (`content` vs `text`, `messages` vs `conversations` vs `trajectory`, `model` vs `teacher_model`)** → **Mitigation**: Handle standard column aliases defensively in pure row mappers and reject/skip malformed rows cleanly without crashing streams.
- **[Risk] Existing tests assert exact `UPSTREAM_OFFICIAL_DOCS_LICENSES` or `STACK_V2_LANGUAGES` values** → **Mitigation**: Update `tests/test_filters.py` to assert the expanded 2026 `UPSTREAM_OFFICIAL_DOCS_LICENSES` and `WSD_ANNEAL_BLEND` / `BASE_PRETRAIN_BLEND` entries, while keeping `STACK_V2_LANGUAGES` importable for legacy `tests/test_stack_v2.py` compatibility.
- **[Risk] Canary substring check in `Decontaminator` could cause false positives if markers are too generic** → **Mitigation**: Use exact benchmark canary identifiers (`skills-bench-canary`, `scaleai/mcp-atlas`) rather than common English words.
