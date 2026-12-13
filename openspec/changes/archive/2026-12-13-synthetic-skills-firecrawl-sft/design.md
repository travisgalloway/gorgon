# Design

## Context

See `proposal.md` for motivation and scope (`#495`). Gorgon already ships:
- Native ChatML & tool-use formatting in `src/data/chat_template.py` (`render`, `response_spans`, `<think>`, `<skills>`, `<|im_end|>`).
- Shared tool schemas and validators in `src/data/tool_sources.py` (`CODING_AGENT_TOOLS`, `UPDATE_PLAN_TOOL`, `SCRAPE_URL_TOOL`, `MAP_SITE_TOOL`, `EXTRACT_STRUCTURED_TOOL`, `WEB_SEARCH_TOOL`, `FETCH_WEB_PAGE_TOOL`, `validate_call_against_tools`, `validate_mcp_tool_name`, `render_tool_system`, `render_skill_summary_block`).
- Tool SFT builder in `src/data/tool_sft.py` (`build_tool_sft`, `_row_schema_valid`, default-on canary decontamination).
- Central hard-exclusion registry in `src/data/corpus_registry.py` (`assert_dataset_allowed`, `FORBIDDEN_DATASETS`, `AGENTIC_EVAL_ONLY_DATASETS` including `firecrawl/scrape-content-dataset-v1` and `benchflow/skillsbench`).
- Decontamination utilities in `src/data/dedup.py` (`Decontaminator`, `default_canary_decontaminator`, `messages_contaminated`).
- Pluggable execution sandboxes in `src/runtime/sandbox.py` (`SandboxProvider`, `LocalSandboxProvider`, `ContainerSandbox`, `create_sandbox`).

All new code lives above the hardware seam (`src/data/`, `scripts/`) and must remain pure Python stdlib (+ lazy `datasets` for live Hugging Face pulls only), registered in `tests/test_import_guard.py::PORTABLE_MODULES`.

## Architecture

```mermaid
flowchart LR
    subgraph Seeds["Clean-License Seeds (assert_dataset_allowed)"]
        S1["FayeZC/SkillMD-138K<br/>(permissive SKILL.md)"]
        S2["WebWalkerQA / ASearcher / Search-R1<br/>+ Synthetic Noisy-HTML Fixtures"]
    end

    subgraph Guard["Seed & Model Guardrails"]
        D1["Canary + Holdout<br/>Decontaminator"]
        A1["OSI-Permissive Allowlist<br/>Qwen3 / DeepSeek / gpt-oss / Devstral"]
        B1["Budget Guard<br/>--max-budget-usd"]
    end

    subgraph Gen["OpenRouter Synthesizer (src/data/synthetic_sft.py)"]
        OR["OpenRouterClient<br/>provider.enforce_distillable_text=true"]
        TR["Multi-Turn Trajectory Builder<br/>Skills (~20k, ~20% abstention)<br/>Firecrawl/Web/MCP (~10k)"]
    end

    subgraph Verify["Automated Rejection Sampler"]
        V1["ChatML & Tool Schema Validator"]
        V2["Skill-Load / Abstention &<br/>update_plan Transition Check"]
        V3["URL Grounding & SSRF Check"]
        V4["Output Decontaminator"]
        V5["Optional SandboxProvider<br/>(Docker/Local)"]
    end

    subgraph Out["Verified SFT Outputs & Telemetry"]
        O1["verified_trajectories.jsonl<br/>(messages + provenance)"]
        O2["telemetry.jsonl + summary.json<br/>(tokens, USD, accept/reject)"]
        O3["src/data/tool_sources.py<br/>-> src/data/tool_sft.py"]
    end

    S1 --> D1
    S2 --> D1
    D1 --> TR
    A1 --> OR
    B1 --> OR
    OR <--> TR
    TR --> V1 --> V2 --> V3 --> V4 --> V5
    V5 -->|accept| O1 --> O3
    V5 -->|metrics| O2
```

## Goals / Non-Goals

**Goals:**
- Provide a single, cohesive portable module (`src/data/synthetic_sft.py`) and CLI (`scripts/generate_synthetic_sft.py`) that generate, verify, and log clean-license synthetic SFT trajectories for Agent Skills and Firecrawl/web-search research-to-code loops.
- Enforce zero-bypass ToS and license invariants: allowlist-only OSI-permissive model IDs, mandatory `provider.enforce_distillable_text: true`, `assert_dataset_allowed()` on every seed dataset, and `default_canary_decontaminator()` on both inputs and outputs.
- Support deterministic offline/mocked transport injection so CI and unit/integration tests execute a full 50+ trajectory smoke run with `tool_sft.build_tool_sft(..., byte_fallback=True)` in milliseconds with zero network calls or API keys.
- Integrate verified JSONL outputs directly into `src/data/tool_sources.py` and `src/data/tool_sft.py`.

**Non-Goals:**
- Replacing OpenRouter with direct vendor SDKs (`anthropic`, `openai`, `google-genai`) — routing exclusively through OpenRouter's HTTP Chat Completions endpoint (`https://openrouter.ai/api/v1/chat/completions`) keeps dependencies at pure stdlib (`urllib.request`) and guarantees a single enforcement point for `enforce_distillable_text: true`.
- Running live Docker containers or live OpenRouter calls in unit tests (sandbox verification uses an injected `SandboxProvider` mock/local provider in tests, and `ContainerSandbox` is opt-in via `--sandbox docker`).

## Decisions

### 1. Single Portable Module (`src/data/synthetic_sft.py`) + Thin CLI (`scripts/generate_synthetic_sft.py`)
- **Decision**: Place all core data structures, allowlist policy, OpenRouter client, seed loaders, trajectory synthesis, rejection-sampling verifier, telemetry/budget tracker, and JSONL loader in `src/data/synthetic_sft.py`, with `scripts/generate_synthetic_sft.py` as a thin argparse CLI wrapper.
- **Rationale**: Mirrors existing Gorgon data modules (`src/data/tool_sources.py`, `src/data/tool_sft.py`, `src/data/rlvr_sources.py`), keeps `PORTABLE_MODULES` registration minimal (1 new entry), and keeps every component unit-testable without spawning subprocesses.
- **Alternative Considered**: Splitting into 5+ files under `src/data/synthetic/`. Rejected because the components share tightly coupled dataclasses (`TeacherModelSpec`, `TrajectorySeed`, `ProvenanceRecord`, `VerificationResult`, `BatchTelemetry`) and a single cohesive ~700–900 line module is easier to audit for ToS/license invariants.

### 2. Strict Allowlist-Only Model Registry with Pricing Metadata
- **Decision**: Define `ALLOWED_OPENROUTER_MODELS: Mapping[str, TeacherModelSpec]` keyed by exact canonical OpenRouter model slug (lowercased), storing `(model_id, lab, license, prompt_usd_per_1m, completion_usd_per_1m)`:
  - Qwen3 (`apache-2.0`): `qwen/qwen3-32b`, `qwen/qwen3-235b-a22b`, `qwen/qwen3-coder-480b-a35b`
  - DeepSeek (`mit`): `deepseek/deepseek-chat-v3-0324`, `deepseek/deepseek-v3.2`, `deepseek/deepseek-r1`, `deepseek/deepseek-r1-0528`
  - gpt-oss (`apache-2.0`): `openai/gpt-oss-120b`
  - Mistral / Devstral (`apache-2.0` only): `mistralai/devstral-small`, `mistralai/devstral-small-2505`, `mistralai/mistral-small-3.1-24b-instruct`
- Any model not in `ALLOWED_OPENROUTER_MODELS` — including proprietary models (`claude*`, `gemini*`, `gpt-4*`, `o1*`, `o3*`), community-license traps (`meta-llama/*`, `google/gemma*`), and Mistral Research License checkpoints (`mistral-large*`, `codestral*`, `pixtral*`) — raises `ValueError` in `validate_teacher_model()`.
- **Rationale**: An explicit allowlist cannot be bypassed by newly released proprietary or community-licensed model slugs, whereas a denylist drifts over time. Pricing per 1M tokens also enables deterministic pre-call / post-call USD budget accounting even when OpenRouter responses omit a `cost` field.

### 3. OpenRouter Payload Contract (`provider.enforce_distillable_text: true`)
- **Decision**: `OpenRouterClient.build_request_payload(...)` always injects `"provider": {"enforce_distillable_text": True}` and raises `ValueError` if a caller passes an override attempting to set `enforce_distillable_text` to anything other than `True`. Transport is injectable (`transport: Callable[[dict, dict], dict] | None`) defaulting to stdlib `urllib.request.urlopen`, so offline tests and smoke runs verify the exact serialized JSON payload without network I/O.
- **Rationale**: Guarantees zero-bypass ToS compliance and zero third-party HTTP dependencies above the seam.

### 4. Corpus Mix, Prompt Construction & Synthetic Noisy-HTML Fixtures
- **Decision**:
  - Default mix ratio: `skills_ratio = 2/3` (~20k of 30k), `firecrawl_ratio = 1/3` (~10k of 30k); within skills, `abstention_ratio = 0.20` (~20% negative cases).
  - **Agent Skills seeds**: Loaded from `FayeZC/SkillMD-138K` (filtering to permissive SPDX licenses: `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `cc0-1.0`, `cc-by-4.0`, `unlicense`) or built-in deterministic offline `SKILL.md` fixtures. Each prompt samples 5–15 skill summaries (`name`, `description`, `path`) into `<skills>` via `render_tool_system(CODING_AGENT_TOOLS + [UPDATE_PLAN_TOOL], skills=...)`. Sub-modes cover single-skill progressive disclosure, multi-skill chaining, mid-skill error recovery, and negative abstention.
  - **Firecrawl / Web-Search seeds**: Loaded from `callanwu/WebWalkerQA`, `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data` (via `assert_dataset_allowed()`) plus a deterministic synthetic noisy-HTML fixture generator (`generate_noisy_html_fixture(...)`) producing realistic `<nav>`, `<script>`, cookie banner, and ad-clutter HTML wrapping clean technical API docs. Never references or loads `firecrawl/scrape-content-dataset-v1`. Optionally attaches namespaced `mcp__<server>__<tool>` tools for MCP-chained research-to-code tasks.

### 5. Multi-Stage Rejection Sampling & Pluggable Sandbox Verification
- **Decision**: `verify_trajectory(record, seed, *, decontaminator, sandbox=None)` runs ordered deterministic checks and returns `VerificationResult(ok: bool, status: str, reasons: list[str])`:
  1. **ChatML & Turn Structure**: Non-empty `system`, `user`, `assistant` turns ending in non-empty `assistant`; valid `<tools>` JSON block; optional `<think>...</think>` properly balanced; `chat_template.render(messages)` succeeds.
  2. **Tool Schema & MCP Validation**: Every `<tool_call>` parses as JSON `{name, arguments}` and passes `validate_call_against_tools(call, tools)`; any `mcp__*` tool name passes `validate_mcp_tool_name`; zero live-LSP tool names (`tsserver`, `tsc`, `lsp_*`, `diagnostics`).
  3. **Skill-Load / Abstention Invariant** (skills track): System turn has 5–15 `<skills>` entries; for positive seeds, at least one `view_file` call targets the expected `SKILL.md` path(s); for negative/abstention seeds, zero `view_file` calls target any listed `SKILL.md` path.
  4. **`update_plan` Transition Check**: Whenever `update_plan` is called, step indices are positive integers, plan initialization (`plan`/`steps`) precedes or accompanies completions, and marked steps stay within declared plan bounds.
  5. **URL Grounding & SSRF Check** (Firecrawl track): Every URL passed to `fetch_web_page`/`scrape_url`/`map_site`/`extract_structured` uses `http://` or `https://` with a non-private host (rejects `localhost`, `127.0.0.1`, `169.254.*`, `10.*`, `192.168.*`, `file://`); every HTTP(S) URL cited in the final assistant response appears in the trajectory's tool calls or `<tool_response>` payloads.
  6. **Decontamination Check**: `messages_contaminated(messages, active_decon)` must be `False` (enforcing `DEFAULT_CANARY_STRINGS` including `skills-bench-canary` and `firecrawl/scrape-content-dataset-v1`, plus optional holdout n-grams).
  7. **Optional Sandbox Execution Check**: When a `SandboxProvider` is supplied and the seed defines a verification command + workspace files, writes edited files into a temporary workspace and runs `sandbox.run_bash(verify_cmd)`; non-zero exit or timeout rejects the trajectory, otherwise upgrades `verifier_status` to `"passed_sandbox"`.

### 6. Cost Telemetry, Hard Budget Cap, and `tool_sources.py` / `tool_sft.py` Integration
- **Decision**:
  - `BudgetTracker(max_budget_usd: float)` tracks cumulative `prompt_tokens`, `completion_tokens`, `total_cost_usd`, per-model counts, and accept/reject counts by reason. Before each OpenRouter call, it checks `total_cost_usd >= max_budget_usd` (and optional estimated next-call floor) so generation halts cleanly before overspending, flushing verified JSONL + `telemetry.jsonl` + `summary.json`.
  - Add `load_synthetic_jsonl(path)` in `src/data/synthetic_sft.py` and register `synthetic_skills_sft` / `synthetic_firecrawl_sft` (configurable via env/path or direct loader helper) in `src/data/tool_sources.py`, plus preserve optional `provenance` metadata in `src/data/tool_sft.py::_valid_rows` so cleaned SFT JSONL retains full auditability without affecting tokenized `{input_ids, target_ids, loss_mask}` output.

### Exact File Paths & CLI Flags
- **New**:
  - `src/data/synthetic_sft.py`
  - `scripts/generate_synthetic_sft.py`
  - `tests/test_synthetic_sft.py`
- **Modified**:
  - `src/data/tool_sources.py` (add `synthetic_skills_sft` and `synthetic_firecrawl_sft` to `SOURCE_LICENSES` and `load_synthetic_sft` helper)
  - `src/data/tool_sft.py` (preserve `provenance` dict in `_valid_rows` if present on input rows)
  - `tests/test_import_guard.py` (add `"src.data.synthetic_sft"` to `PORTABLE_MODULES`)
  - `docs/feature-matrix.md` & `docs/test-plan.md` (add `DATA-16` row)
- **CLI Flags (`scripts/generate_synthetic_sft.py`)**:
  - `--out-dir PATH` (output directory for `verified.jsonl`, `telemetry.jsonl`, `summary.json`)
  - `--target-count INT` (default `50` for smoke; supports `30000` for full production runs)
  - `--skills-ratio FLOAT` (default `0.6667`, ~20k/30k)
  - `--abstention-ratio FLOAT` (default `0.20`)
  - `--models MODEL [MODEL ...]` (default rotates across all allowlisted labs)
  - `--max-budget-usd FLOAT` (required or default e.g. `10.0`; hard spend cap)
  - `--batch-size INT` (default `10`, telemetry flush cadence)
  - `--seed INT` (default `42`)
  - `--offline-smoke` (deterministic local mock OpenRouter transport + offline fixtures, zero network)
  - `--sandbox {none,local,docker,podman}` (default `none`)
  - `--holdout-file PATH` (optional JSONL/text file for extra 13-gram/7-gram decontamination)
  - `--build-tool-sft` / `--byte-fallback` (optional immediate pass-through into `build_tool_sft` for end-to-end smoke validation)

## Risks / Trade-offs

- **[OpenRouter response cost field absent or delayed]** → Fall back to deterministic token-count pricing from `ALLOWED_OPENROUTER_MODELS[model_id]` (`prompt_usd_per_1m`, `completion_usd_per_1m`) whenever the API response omits `usage.cost`, guaranteeing `--max-budget-usd` never goes blind.
- **[Teacher model drifts from Gorgon ChatML tags or emits malformed JSON]** → Automated rejection sampling strictly parses `<tool_call>` JSON and validates against `CODING_AGENT_TOOLS` / `UPDATE_PLAN_TOOL`, dropping malformed trajectories and logging rejection reasons per model so low-yield models can be pruned.
- **[Accidental contamination from `SKILL.md` or web corpora]** → Enforce `assert_dataset_allowed()` at seed-loader entry and run `Decontaminator` on both raw seeds and final generated messages before writing to disk.
- **[Hardware seam leak via transitive imports]** → Use stdlib `urllib.request` instead of heavy client libraries, lazy-import `datasets` only inside live HF loaders, and verify in `tests/test_import_guard.py`.
