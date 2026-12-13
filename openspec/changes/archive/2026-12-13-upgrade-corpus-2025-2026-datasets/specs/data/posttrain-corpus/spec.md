# Spec Delta

## ADDED Requirements

### Requirement: 2026 Coding Agent, MCP, and SWE SFT Loaders
The tool-use SFT loader registry SHALL support `Agent-Ark/Toucan-1.5M`, `nvidia/Nemotron-Agentic-v1`, `nvidia/Nemotron-SWE-v1`, and `nvidia/Open-SWE-Traces`, converting trajectories into Gorgon's `<tools>` / `<tool_call>` / `<tool_response>` ChatML format, enforcing `assert_dataset_allowed()`, namespacing MCP tools as `mcp__<server>__<tool>`, and rejecting any Claude or proprietary-model rows.

#### Scenario: Toucan-1.5M rows convert to MCP-namespaced ChatML format
- **WHEN** fixture rows from `Agent-Ark/Toucan-1.5M` with server and tool declarations are converted
- **THEN** tool schemas in `<tools>` and calls in `<tool_call>` MUST use valid `mcp__<server>__<tool>` identifiers verified by `validate_mcp_tool_name`, tool outputs MUST render inside `<tool_response>` user turns, and records MUST carry `apache-2.0` license provenance

#### Scenario: Nemotron-Agentic-v1 and Nemotron-SWE-v1 rows normalize to tool ChatML
- **WHEN** fixture rows from `nvidia/Nemotron-Agentic-v1` or `nvidia/Nemotron-SWE-v1` are loaded
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, emit valid `{messages, source, license}` ChatML records with `cc-by-4.0` provenance, and drop malformed or empty rows cleanly

#### Scenario: Open-SWE-Traces enforces row-level open-weight model provenance
- **WHEN** fixture rows from `nvidia/Open-SWE-Traces` contain mixed generator/model metadata including open-weight models (`Qwen`, `DeepSeek`, `MiniMax`, `GLM`) alongside Claude or proprietary models (`claude-*`, `anthropic`, `gpt-4*`, `openai`, `gemini-*`)
- **THEN** only rows verified as open-weight teacher provenance MUST be yielded, and all Claude, proprietary, or unverified-teacher rows MUST be rejected

### Requirement: Web Search and Research RLVR Loaders
The RLVR prompt loader registry SHALL support `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, and `callanwu/WebWalkerQA` for on-policy search and browsing rollouts using Gorgon's `web_search` and `fetch_web_page` / Firecrawl tools, enforcing `assert_dataset_allowed()` before loading.

#### Scenario: Web search RLVR loaders emit normalized verifiable search prompts
- **WHEN** fixture rows from `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, or `callanwu/WebWalkerQA` are loaded
- **THEN** each loader MUST enforce `assert_dataset_allowed()` and emit normalized RLVR prompt records containing unique `id`, `prompt`, `answer` (or verifiable target), `domain="web_search"`, declared allowed search/browse tool names, `source`, and clean-license provenance

#### Scenario: Web search RLVR sources are registered in aggregator
- **WHEN** a caller iterates `asearcher`, `search_r1`, or `webwalker_qa` through the RLVR source aggregator
- **THEN** the aggregator MUST dispatch to the corresponding loader after passing the central hard-exclusion check
