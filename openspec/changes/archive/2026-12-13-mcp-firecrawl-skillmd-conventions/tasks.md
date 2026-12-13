# Tasks

## 1. MCP Tool Conventions, Deferred Discovery & Schema-Error Recovery

- [x] 1.1 Add MCP tool naming helpers (`is_mcp_tool_name`, `validate_mcp_tool_name`, `parse_mcp_tool_name`, `format_mcp_tool_name`), deferred discovery schema (`LIST_MCP_TOOLS_TOOL`, `MCP_DEFERRED_SERVER_THRESHOLD = 20`, `select_mcp_tools`), and structured schema-error recovery helper (`format_schema_error_response`) in `src/data/tool_sources.py`, plus unit tests in `tests/test_tool_sft.py`; verify with `.venv/bin/python -m pytest tests/test_tool_sft.py -k "mcp or schema_error"`.
- [x] 1.2 Document MCP namespaced tool naming (`mcp__<server>__<tool>`), 20+ server deferred discovery (`list_mcp_tools`), and schema-error recovery contracts in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md`; verify both design docs render valid sections and reference exact helper/schema names.

## 2. Firecrawl-Style Web Extraction Schemas

- [x] 2.1 Add `SCRAPE_URL_TOOL` (`scrape_url`), `MAP_SITE_TOOL` (`map_site`), and `EXTRACT_STRUCTURED_TOOL` (`extract_structured`) to `src/data/tool_sources.py` and register them in `CODING_AGENT_TOOLS` with SSRF HTTP/HTTPS and output-cap conventions, plus schema validation tests in `tests/test_agent_web_tools.py` and `tests/test_tool_sft.py`; verify with `.venv/bin/python -m pytest tests/test_agent_web_tools.py tests/test_tool_sft.py -k "firecrawl or scrape_url or map_site or extract_structured or coding_agent_tools"`.
- [x] 2.2 Document Firecrawl-style extraction tool schemas (`scrape_url`, `map_site`, `extract_structured`), SSRF ingress rules, and context-window caps in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md`; verify doc alignment against `CODING_AGENT_TOOLS`.

## 3. SKILL.md Progressive Disclosure & No-Live-LSP Guard

- [x] 3.1 Add `SKILLS_OPEN`/`SKILLS_CLOSE`, `render_skill_summary_block(skills)`, and optional `skills` parameter support in `render_tool_system` (`src/data/tool_sources.py`) and ChatML system prompt formatting (`src/data/chat_template.py`) with `view_file` on-demand loading and `update_plan` integration, plus tests in `tests/test_qwen_chat_template.py` and `tests/test_tool_sft.py` asserting zero live-LSP tools in `CODING_AGENT_TOOLS`; verify with `.venv/bin/python -m pytest tests/test_qwen_chat_template.py tests/test_tool_sft.py -k "skill or lsp"`.
- [x] 3.2 Document `SKILL.md` progressive disclosure (`<skills>` metadata block, `view_file` loading, `update_plan` checklist alignment) and the no-live-LSP invariant in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md`; verify against `AGENTS.md` hard boundaries.

## 4. Pluggable SearchProvider & Gemini Agent Search / Vertex AI Search Provider

- [x] 4.1 Define runtime-checkable `SearchProvider` protocol, extend `SearchResult` with optional `summary: str | None = None` (preserving backward-compatible `to_json()`/`__str__()` when `summary` is `None`), verify `BraveSearchClient` conformance, and add `distill_vertex_search_response` + `GeminiAgentSearchClient` (alias `VertexAISearchClient`) + `create_search_provider` (`GORGON_SEARCH_PROVIDER=brave|gemini_agent|vertex_ai`) in `src/agent/search.py` and re-export in `src/agent/__init__.py`, with offline unit tests (global/regional URLs, `data_store_id`/`engine_id` validation, env/API-key/ADC/injectable token auth, snippet/summary distillation, count caps, timeout/HTTP errors) in `tests/test_agent_search.py`; verify with `.venv/bin/python -m pytest tests/test_agent_search.py`.
- [x] 4.2 Wire injectable `search_provider: SearchProvider | None = None` into `web_search()` (`src/agent/search.py`), `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop()` (`src/agent/runtime.py`), and add end-to-end runtime injection tests in `tests/test_agent_web_tools.py`; verify with `.venv/bin/python -m pytest tests/test_agent_web_tools.py`.
- [x] 4.3 Document `SearchProvider`, `GeminiAgentSearchClient`/`VertexAISearchClient`, Discovery Engine v1 REST configuration, and `GORGON_SEARCH_PROVIDER` selection in `docs/design/17-agent-harness.md`, `docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

## 5. Cross-Cutting Seam & Suite Verification

- [x] 5.1 Run portable seam guard and full targeted test suite across all modified modules and verify zero regressions: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_tool_sft.py tests/test_qwen_chat_template.py tests/test_agent_search.py tests/test_agent_web_tools.py tests/test_agent_runtime.py -q`.
