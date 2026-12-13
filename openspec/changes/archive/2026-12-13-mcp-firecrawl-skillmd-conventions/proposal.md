# Proposal

## Why

Gorgon's coding agent harness (`src/agent/`) and tool-use data/template layer (`src/data/tool_sources.py`, `src/data/chat_template.py`) currently define flat native tool names (`web_search`, `fetch_web_page`, file/bash tools) and hardcode `BraveSearchClient` as the sole web search backend. To align with modern agent conventions (GitHub issue #496) and support enterprise Google Cloud search backends, Gorgon needs standardized MCP namespaced tool conventions with deferred discovery, Firecrawl-style structured web extraction schemas, `SKILL.md` progressive disclosure formatting, and a pluggable `SearchProvider` seam backed by both Brave Search and Google Cloud Vertex AI Search / Gemini Agent Search (Discovery Engine v1).

## What Changes

- **MCP Tool Conventions (`src/data/tool_sources.py`, `src/data/chat_template.py`, `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`)**:
  - Standardize namespaced MCP tool naming (`mcp__<server>__<tool>`) inside Gorgon's `<tools>` JSON schema block with validation (`is_mcp_tool_name`, `validate_mcp_tool_name`) and parsing/formatting (`parse_mcp_tool_name`, `format_mcp_tool_name`) helpers.
  - Define deferred/dynamic tool discovery (`LIST_MCP_TOOLS_TOOL` / `list_mcp_tools` schema and thresholded schema loading when 20+ MCP servers are attached) and structured schema-error recovery response helpers (`format_schema_error_response`).
- **Firecrawl / Web Extraction Schemas (`src/data/tool_sources.py`, `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`)**:
  - Add Firecrawl-style extraction tool schemas (`SCRAPE_URL_TOOL` / `scrape_url`, `MAP_SITE_TOOL` / `map_site`, `EXTRACT_STRUCTURED_TOOL` / `extract_structured`) alongside `web_search` and `fetch_web_page` in `CODING_AGENT_TOOLS`, preserving SSRF validation and output-length cap conventions.
- **Agent Skills (`SKILL.md`) Progressive Disclosure (`src/data/tool_sources.py`, `src/data/chat_template.py`, `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`)**:
  - Add system-prompt skill summary block formatting (`render_skill_summary_block` / `<skills>` metadata listing `name`, `description`, and `path`) and on-demand loading convention (`view_file` on `SKILL.md`) integrated with `render_tool_system` and `update_plan` checklists.
  - Enforce zero live-LSP tool calls in `CODING_AGENT_TOOLS`, `chat_template.py`, and runtime harness docs (preserving the `AGENTS.md` hard boundary that `src/lsp/` runs strictly in Python/Linux RLVR).
- **Pluggable `SearchProvider` Interface & Gemini Agent Search / Vertex AI Search Provider (`src/agent/search.py`, `src/agent/runtime.py`, `src/agent/__init__.py`, `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`)**:
  - Define a runtime-checkable `SearchProvider` `Protocol` in `src/agent/search.py` (`search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult`) and extend `SearchResult` with an optional `summary: str | None = None` field while keeping full backward compatibility with `BraveSearchClient`.
  - Implement `GeminiAgentSearchClient` (with alias `VertexAISearchClient`) targeting Google Cloud Vertex AI Search / Discovery Engine v1 REST API over stdlib `urllib.request`, supporting `global` and regional endpoints, `data_store_id` or `engine_id` targets, injectable HTTP transport and token provider (`GOOGLE_CLOUD_ACCESS_TOKEN` / `VERTEX_AI_SEARCH_ACCESS_TOKEN`, `VERTEX_AI_SEARCH_API_KEY`, or optional lazy `google.auth` ADC), response distillation (`title`, `url`, `snippet`, optional `summary`), count caps, and structured error/timeout handling.
  - Add `create_search_provider(...)` factory (`GORGON_SEARCH_PROVIDER=brave|gemini_agent|vertex_ai`, default `brave`) and wire injectable `search_provider: SearchProvider | None` through `web_search()`, `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop()`.

## Scope & Non-Goals

- **Affected Issues**: GitHub issue #496 (MCP, Firecrawl, and `SKILL.md` conventions) plus user-requested pluggable `SearchProvider` & Gemini Agent Search / Vertex AI Search provider extension.
- **In Scope**: Portable Python helpers, schemas, and search provider implementations in `src/data/` and `src/agent/`; design doc updates in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md`; unit and integration tests in `tests/`.
- **Non-Goals**:
  - No live MCP transport client/server daemon or Rust `harness/` implementation in this change (docs specify the cross-platform contract for future Rust port).
  - No mandatory `google-cloud-discoveryengine` or third-party HTTP SDK dependency (pure stdlib `urllib.request` + optional lazy `google.auth` ADC).
  - No live-LSP tools or `src/lsp/` imports in inference or agent runtime.
  - No hardware backend (`mlx`, `torch`) imports in portable modules above `src/model/interface.py`.

## Capabilities

### New Capabilities
- `data/mcp-firecrawl-skillmd-conventions`: Standardizes MCP namespaced tool naming, deferred MCP tool discovery and schema-error recovery, Firecrawl-style web extraction schemas, and `SKILL.md` progressive disclosure formatting in tool/chat templates without live-LSP tools.
- `runtime/pluggable-search-providers`: Provides a runtime-checkable `SearchProvider` protocol, adapts `BraveSearchClient`, adds `GeminiAgentSearchClient` (`VertexAISearchClient`) for Vertex AI Search Discovery Engine v1, and wires provider selection and injection into `web_search` and `AgentRuntime`.

### Modified Capabilities
<!-- No existing OpenSpec capability requirements are modified. -->

## Impact

- **Code**: `src/data/tool_sources.py`, `src/data/chat_template.py`, `src/agent/search.py`, `src/agent/runtime.py`, `src/agent/__init__.py`.
- **Docs**: `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Tests**: `tests/test_tool_sft.py`, `tests/test_qwen_chat_template.py`, `tests/test_agent_search.py`, `tests/test_agent_web_tools.py`, `tests/test_import_guard.py`.
- **Dependencies**: Zero new mandatory runtime dependencies; strictly portable above `src/model/interface.py`.
