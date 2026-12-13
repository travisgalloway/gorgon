# synthetic-skills-firecrawl-sft Specification

## Purpose

Provides a clean-license, auditable OpenRouter synthetic trajectory generator for Agent Skills (SKILL.md progressive disclosure & procedural execution) and Firecrawl/web-search/MCP research-to-code SFT with automated rejection sampling, canary decontamination, and hard budget caps.

## Requirements


### Requirement: OpenRouter OSI-Permissive Teacher Allowlist and Distillable Routing
The synthetic trajectory generator SHALL route all teacher completions exclusively through OpenRouter with `provider.enforce_distillable_text: true` enabled on every request, SHALL allow only allowlisted OSI-permissive open-weight model IDs (Apache-2.0 or MIT checkpoints from Qwen3, DeepSeek, gpt-oss, and Apache-2.0 Mistral/Devstral), and SHALL reject proprietary, community-licensed, research-licensed, or unlisted model IDs before any network call.

#### Scenario: Allowlisted OSI-permissive models pass validation and emit distillable OpenRouter requests
- **WHEN** a generation request is built for an allowlisted model such as `qwen/qwen3-32b`, `qwen/qwen3-235b-a22b`, `qwen/qwen3-coder-480b-a35b`, `deepseek/deepseek-chat-v3-0324`, `deepseek/deepseek-r1`, `openai/gpt-oss-120b`, or `mistralai/devstral-small`
- **THEN** validation succeeds, resolves the model's OSI license (`apache-2.0` or `mit`), and produces an OpenRouter request body containing `"provider": {"enforce_distillable_text": true}`

#### Scenario: Proprietary and community-licensed model IDs are rejected
- **WHEN** a caller supplies a closed/proprietary model ID (`anthropic/claude-3.7-sonnet`, `google/gemini-2.5-pro`, `openai/gpt-4o`, `openai/o3`), a community-licensed model ID (`meta-llama/llama-3.3-70b-instruct`, `google/gemma-3-27b-it`), a Mistral Research License model ID (`mistralai/mistral-large-2411`, `mistralai/codestral-2501`), or an unlisted model ID
- **THEN** the generator raises a validation error without sending any HTTP request

#### Scenario: Disabling distillable text enforcement is forbidden
- **WHEN** a caller attempts to build an OpenRouter payload with `enforce_distillable_text` set to `False` or omitted
- **THEN** the client refuses the request with a validation error

### Requirement: Auditable Provenance Metadata on Every Generated Trajectory
Every verified trajectory written by the synthetic generator SHALL persist auditable provenance metadata alongside its ChatML messages, recording `model_id`, `provider_name`, `license`, `seed_id`, `track`, and `verifier_status`.

#### Scenario: Verified trajectory record carries complete provenance
- **WHEN** a trajectory passes rejection sampling and is serialized to JSONL
- **THEN** the output JSON object contains `messages`, `source`, `license`, and a `provenance` object with non-empty `model_id`, `provider_name`, `license`, `seed_id`, and `verifier_status` fields

### Requirement: Eval-Only Dataset Isolation and Canary Decontamination
The synthetic pipeline SHALL enforce `assert_dataset_allowed()` on every seed dataset identifier so eval-only benchmarks (`firecrawl/scrape-content-dataset-v1`, `benchflow/skillsbench`, `ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`) and other hard-excluded datasets can never be loaded, and SHALL apply `default_canary_decontaminator()` (plus any supplied holdout n-gram `Decontaminator`) to both seed inputs and generated trajectories before retention.

#### Scenario: Forbidden eval-only seed datasets are rejected immediately
- **WHEN** a caller attempts to seed the Firecrawl or Agent Skills pipeline from `firecrawl/scrape-content-dataset-v1` or `benchflow/skillsbench`
- **THEN** the seed loader raises `ValueError` via `assert_dataset_allowed()` before iterating or downloading any rows

#### Scenario: Contaminated seeds and outputs containing canary or holdout overlap are dropped
- **WHEN** a `SKILL.md` seed, web seed, or generated trajectory contains `skills-bench-canary`, `firecrawl/scrape-content-dataset-v1`, or a 13-gram/7-gram overlap with a configured holdout blocklist
- **THEN** the decontamination check drops the item, increments the decontamination drop counter, and excludes it from the verified output JSONL

### Requirement: Agent Skills (`SKILL.md`) Synthetic Trajectory Track
The Agent Skills track SHALL seed from permissive-license `SKILL.md` entries in `FayeZC/SkillMD-138K` or offline fixtures, present 5–15 skill metadata summaries in `<skills>` without inlining bodies, and synthesize multi-turn trajectories covering `view_file` progressive disclosure, `update_plan` tracking, multi-skill chaining, error recovery, and ~20% abstention cases.

#### Scenario: Positive skill trajectory enforces progressive disclosure and procedural execution
- **WHEN** an Agent Skills trajectory is generated for a positive skill task
- **THEN** the system turn includes 5–15 skill summaries in `<skills>` plus `CODING_AGENT_TOOLS` and `UPDATE_PLAN_TOOL` in `<tools>`, the assistant loads the target `SKILL.md` path via `view_file`, tracks steps via `update_plan`, and completes the task in native Gorgon ChatML

#### Scenario: Negative/abstention skill trajectory avoids spurious skill loading
- **WHEN** an Agent Skills trajectory is generated for a negative/abstention case (~20% of the skills mix)
- **THEN** the system turn lists 5–15 unrelated skill summaries in `<skills>`, and the verified assistant trajectory does NOT call `view_file` on any listed `SKILL.md` path

### Requirement: Firecrawl, Web-Search, and MCP-Chained Research-to-Code Track
The Firecrawl / web-search track SHALL seed exclusively from approved clean-license web corpora (`WebWalkerQA`, `ASearcher`, `Search-R1`) and synthetic noisy-HTML fixtures, synthesizing multi-turn trajectories exercising `web_search`, `fetch_web_page`, `scrape_url`, `map_site`, `extract_structured`, optional `mcp__<server>__<tool>` tools, noisy-HTML recovery, URL citation grounding, and local code edits.

#### Scenario: Firecrawl research-to-code trajectory validates tool schemas and URL grounding
- **WHEN** a Firecrawl/web-search trajectory is generated and verified
- **THEN** every `<tool_call>` validates against `CODING_AGENT_TOOLS` (and any declared namespaced `mcp__<server>__<tool>` schemas), scraped/fetched URLs are public HTTP/HTTPS URLs, and URLs cited in the assistant's final response appear in the trajectory's tool calls or tool responses

#### Scenario: Noisy-HTML recovery uses clean synthetic fixtures without touching eval-only Firecrawl data
- **WHEN** noisy-HTML recovery trajectories are synthesized
- **THEN** they are seeded from generated synthetic HTML clutter fixtures or approved clean-license corpora rather than `firecrawl/scrape-content-dataset-v1`, and the trajectory extracts clean structured or markdown content before applying code edits

### Requirement: Automated Rejection Sampling and Pluggable Sandbox Verification
Before keeping any generated trajectory, the verifier SHALL validate native Gorgon ChatML structure (`<tools>`, `<think>`, `<tool_call>`, `<tool_response>`, `<|im_end|>`), JSON tool-call schemas against declared `<tools>`, MCP tool naming where applicable, skill-load vs abstention invariants, `update_plan` state transitions, URL citation grounding, decontamination, and an optional pluggable `SandboxProvider` execution check.

#### Scenario: Invalid tool call, broken plan transition, or failed sandbox check rejects trajectory
- **WHEN** a candidate trajectory contains an undeclared tool call, missing required arguments, an invalid `update_plan` step transition, an ungrounded URL citation, a wrong skill-load/abstention action, or a non-zero exit code from a configured sandbox check
- **THEN** rejection sampling drops the trajectory, records the specific rejection reason in batch telemetry, and excludes it from verified output

#### Scenario: Smoke generation produces verified records with full `tool_sft` and `chat_template` parity
- **WHEN** an end-to-end offline smoke run generates 50 verified trajectories across the Agent Skills and Firecrawl tracks and passes them to `build_tool_sft` with `--byte-fallback`
- **THEN** all 50 trajectories pass `_row_schema_valid`, tokenize cleanly through `chat_template.response_spans` with zero schema-invalid or decontamination drops, and produce valid masked SFT records

### Requirement: Per-Batch Cost Telemetry, Hard Budget Cap, and Portable Seam Compliance
The generator SHALL log per-batch token usage, estimated USD cost, model distribution, and acceptance/rejection telemetry, SHALL enforce a hard `--max-budget-usd` cap that stops generation before exceeding the configured spend limit, and SHALL remain strictly portable above the hardware seam (`mlx`, `torch`, `bitsandbytes` never imported) with registration in `tests/test_import_guard.py::PORTABLE_MODULES`.

#### Scenario: Hard budget cap halts generation cleanly before overspending
- **WHEN** cumulative estimated USD spend reaches or would exceed `--max-budget-usd` during a batch run
- **THEN** the generator stops issuing new OpenRouter requests, flushes all already-verified trajectories and batch telemetry, records `budget_exhausted: true` in the run summary, and exits cleanly without exceeding the configured cap

#### Scenario: New synthetic pipeline modules preserve the hardware seam
- **WHEN** `tests/test_import_guard.py` executes in a fresh Python interpreter
- **THEN** `src.data.synthetic_sft` imports without pulling `mlx`, `torch`, or `bitsandbytes` into `sys.modules`
