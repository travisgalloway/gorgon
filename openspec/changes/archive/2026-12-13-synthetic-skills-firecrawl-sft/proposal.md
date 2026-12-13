# Proposal

## Why

Gorgon currently has 0% SFT trajectory coverage for generic agent skills (`SKILL.md` progressive disclosure, procedural checklist execution, and skill abstention) and for Firecrawl / web-search research-to-code loops (`scrape_url`, `map_site`, `extract_structured`, noisy-HTML recovery, and URL-grounded code edits). Closing this gap with a clean-license, auditable, multi-lab OpenRouter synthetic trajectory pipeline (~30k verified trajectories target) gives Gorgon's post-training SFT stage direct supervision over the tool and prompt conventions shipped in `#496` while strictly enforcing ToS, OSI-permissive teacher provenance, and the `#498` eval-only isolation boundary.

## What Changes

- Introduce a portable, clean-license multi-lab OpenRouter synthetic trajectory generation pipeline (`src/data/synthetic_sft.py` + `scripts/generate_synthetic_sft.py`) targeting ~30k verified multi-turn trajectories across two tracks:
  - **Agent Skills SFT (~20k target)**: Seeded from permissive-license `SKILL.md` entries in `FayeZC/SkillMD-138K` (and deterministic offline fixtures), generating progressive disclosure (`<skills>` summary of 5–15 skills -> on-demand `view_file` load), procedural checklist tracking via `update_plan`, multi-skill chaining, mid-skill error recovery, and ~20% negative/abstention trajectories where no listed skill applies.
  - **Firecrawl / Web-Search & MCP-Chained Research-to-Code SFT (~10k target)**: Seeded from approved clean-license web corpora (`callanwu/WebWalkerQA`, `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`) and synthetic noisy-HTML fixtures (strictly excluding `firecrawl/scrape-content-dataset-v1`), exercising `web_search`, `fetch_web_page`, `scrape_url`, `map_site`, `extract_structured`, optional `mcp__<server>__<tool>` tools, URL citation grounding, noisy-HTML recovery, and research-to-code edits (`view_file`, `edit_file`, `write_file`, `execute_bash`).
- Enforce strict ToS & OSI-permissive teacher guardrails:
  - OpenRouter client unconditionally sends `provider.enforce_distillable_text: true`.
  - Allowlist-only OSI-permissive open-weight model registry covering Apache-2.0 / MIT checkpoints from Qwen3, DeepSeek, gpt-oss, and Apache-2.0 Mistral/Devstral; reject proprietary APIs (Claude, Gemini, closed OpenAI) and community/research-licensed traps (Meta Llama Community License, Google Gemma Terms of Use, Mistral MRL).
  - Persist auditable provenance metadata (`model_id`, `provider_name`, `license`, `seed_id`, `verifier_status`) on every generated record.
- Add automated rejection sampling and decontamination:
  - Enforce `assert_dataset_allowed()` on all seed sources and `default_canary_decontaminator()` (+ optional holdout n-gram blocklist) on both seeds and generated trajectories so `skills-bench-canary` and `firecrawl/scrape-content-dataset-v1` never enter SFT data.
  - Validate native Gorgon ChatML formatting (`<tools>`, `<skills>`, `<think>`, `<tool_call>`, `<tool_response>`, `<|im_end|>`), tool-call JSON schemas via `validate_call_against_tools`, skill-load/abstention invariants, `update_plan` checklist transitions, URL citation grounding, and optional pluggable Docker sandbox execution checks via `src/runtime/sandbox.py`.
- Add per-batch token/cost telemetry logging and a hard `--max-budget-usd` cap that halts generation cleanly before exceeding budget.
- Wire verified synthetic JSONL outputs into `src/data/tool_sources.py` and `src/data/tool_sft.py` so they tokenize and mask seamlessly through `chat_template.response_spans`, and register all new portable modules in `tests/test_import_guard.py::PORTABLE_MODULES`.

## Scope & Non-Goals

- **Affected GitHub Issues**: `#495` (builds on `#496` MCP/Firecrawl/SKILL.md conventions and respects `#498` eval-only dataset isolation).
- **In Scope**:
  - OpenRouter OSI-permissive model allowlist, `enforce_distillable_text: true` request enforcement, and multi-lab teacher rotation.
  - Seed loaders for `FayeZC/SkillMD-138K` and clean-license web corpora + synthetic noisy-HTML fixtures with hard-exclusion and canary decontamination.
  - Trajectory synthesis, automated rejection sampling, optional pluggable `SandboxProvider` execution verification, provenance persistence, and cost/budget telemetry.
  - Offline mock/fixture smoke generation (50+ verified trajectories) and `tool_sources.py` / `tool_sft.py` / `chat_template.py` parity verification.
- **Non-Goals**:
  - Running a live paid 30k-trajectory OpenRouter batch in CI or during implementation (CI and unit/integration tests use deterministic offline/mocked OpenRouter transports).
  - Loading or touching `firecrawl/scrape-content-dataset-v1`, `benchflow/skillsbench`, `ScaleAI/MCP-Atlas`, or `Salesforce/MCP-Universe` for training or seed generation (strictly `eval_only`).
  - Adding any live-LSP tool schemas or touching hardware backends (`mlx`, `torch`, `bitsandbytes`).

## Capabilities

### New Capabilities
- `data/synthetic-skills-firecrawl-sft`: Clean-license multi-lab OpenRouter synthetic trajectory generator, automated rejection-sampling verifier, budget/telemetry tracker, and SFT loader integration for Agent Skills (`SKILL.md`) and Firecrawl / web-search research-to-code trajectories.

### Modified Capabilities
<!-- None: existing specs (`data/mcp-firecrawl-skillmd-conventions`, `data/posttrain-corpus`, `eval/agentic-eval-suite`) remain intact and are consumed as invariants. -->

## Impact

- **New Portable Modules**: `src/data/synthetic_sft.py` (OpenRouter allowlist client, seed adapters, trajectory synthesizer, rejection-sampling verifier, budget/telemetry tracker, JSONL I/O) and `scripts/generate_synthetic_sft.py` (CLI driver).
- **Modified Existing Modules**: `src/data/tool_sources.py` (register local JSONL loader for verified synthetic skills/Firecrawl records), `src/data/tool_sft.py` (preserve provenance fields in cleaned JSONL when present), `tests/test_import_guard.py` (register new portable module in `PORTABLE_MODULES`).
- **Tests & Docs**: `tests/test_synthetic_sft.py`, `docs/feature-matrix.md` (new `DATA-16` row), `docs/test-plan.md` (matching `DATA-16` row).
- **Dependencies**: Pure Python stdlib (`urllib.request`, `json`, `dataclasses`, `hashlib`, `random`) for the OpenRouter HTTP client and pipeline above the hardware seam; optional `datasets` imported lazily only for live Hugging Face seed pulls; zero `mlx`/`torch`/`bitsandbytes`.
