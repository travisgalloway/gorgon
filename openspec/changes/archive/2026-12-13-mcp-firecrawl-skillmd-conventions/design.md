# Design

## Context

See `proposal.md` for motivation and scope (GitHub issue #496 + pluggable `SearchProvider` / Gemini Agent Search extension).

Current codebase state (inspected statically):
- `src/data/tool_sources.py` defines `TOOLS_OPEN`/`TOOLS_CLOSE`, `render_tool_system`, `validate_call_against_tools`, `WEB_SEARCH_TOOL`, `FETCH_WEB_PAGE_TOOL`, `CODING_AGENT_TOOLS` (8 tools), and `UPDATE_PLAN_TOOL`.
- `src/data/chat_template.py` defines Qwen ChatML rendering (`IM_START`, `IM_END`, `CHAT_EOS`, `render`, `response_spans`, dual-mode helpers).
- `src/agent/search.py` defines `SearchResult` (dataclass wrapping `records: list[dict[str, str]]`, `error: str | None = None`, `cached: bool = False`, plus `is_success`, `to_json()`, `__str__()`, and sequence dunders), `BraveSearchClient`, `distill_search_response`, and `web_search(...)`.
- `src/agent/runtime.py` defines `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop`, where `WorkspaceToolExecutor.web_search()` currently calls `web_search(query=query, count=count)` directly without a `search_provider` hook.
- `src/agent/__init__.py` re-exports public symbols from `src/agent/search.py` and `src/agent/runtime.py`.
- All five Python modules are registered in `tests/test_import_guard.py::PORTABLE_MODULES` and MUST remain strictly above the hardware seam (no `mlx`, `torch`, or `bitsandbytes`).
- `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md` document the Python reference harness and the target cross-platform Rust harness (`harness/crates/`).

## Goals / Non-Goals

**Goals:**
- Standardize MCP tool naming, deferred discovery (20+ servers), and structured schema-error recovery in `src/data/tool_sources.py`.
- Extend `CODING_AGENT_TOOLS` with Firecrawl-style extraction schemas (`scrape_url`, `map_site`, `extract_structured`) while preserving SSRF and context-cap invariants.
- Add `<skills>` progressive disclosure metadata rendering in `src/data/tool_sources.py` / `src/data/chat_template.py` integrated with `view_file` and `update_plan`, with zero live-LSP tools.
- Introduce a runtime-checkable `SearchProvider` protocol, `GeminiAgentSearchClient` (`VertexAISearchClient` alias) using pure stdlib HTTP, and `create_search_provider` factory wired into `web_search()`, `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop()`.
- Document all contracts in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md` so the future Rust `gorgon-tools` / `gorgon-agent` port can mirror them across Linux, Windows, and macOS.

**Non-Goals:**
- Implementing a live MCP JSON-RPC client/server transport or Rust `harness/` code in this change.
- Adding third-party HTTP or cloud SDK dependencies (`requests`, `httpx`, `google-cloud-discoveryengine`).
- Changing `CHAT_EOS` (`<|im_end|>`) or breaking existing `BraveSearchClient` / `SearchResult` API contracts.

## Architecture Overview

```mermaid
flowchart LR
    subgraph DATA["Data & Prompt Layer (src/data/)"]
        TS["tool_sources.py<br/>MCP helpers, list_mcp_tools,<br/>Firecrawl schemas, render_skill_summary_block"]
        CT["chat_template.py<br/>ChatML render + skill/tool system prompt"]
        TS --> CT
    end

    subgraph AGENT["Agent Runtime Layer (src/agent/)"]
        RT["AgentRuntime / WorkspaceToolExecutor<br/>(search_provider: SearchProvider | None)"]
        SP["SearchProvider Protocol<br/>search(query, count) -> SearchResult"]
        FACTORY["create_search_provider()<br/>GORGON_SEARCH_PROVIDER"]
        BRAVE["BraveSearchClient<br/>(api.search.brave.com)"]
        VERTEX["GeminiAgentSearchClient / VertexAISearchClient<br/>(Discovery Engine v1 REST, urllib.request)"]
        RT --> SP
        FACTORY --> BRAVE
        FACTORY --> VERTEX
        BRAVE -.implements.-> SP
        VERTEX -.implements.-> SP
    end

    DATA --> RT
```

## Decisions

### 1. `SearchProvider.search` returns `SearchResult` (not `list[SearchResult]`)
- **Decision**: Define `SearchProvider` as a `@runtime_checkable class SearchProvider(Protocol)` with `def search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult: ...`.
- **Rationale**: In `src/agent/search.py`, `SearchResult` is already the structured response container holding `records: list[dict[str, str]]`, `error: str | None`, `cached: bool`, and sequence/JSON helpers (`__iter__`, `__len__`, `__getitem__`, `to_json()`, `__str__()`). Typing `SearchProvider.search(...) -> SearchResult` makes `BraveSearchClient` conform with zero breaking changes to existing callers or `tests/test_agent_search.py`. Adding an optional `summary: str | None = None` field to `SearchResult` (serialized in `to_json()` / `__str__()` only when non-empty) preserves exact JSON output for Brave while surfacing Vertex AI generative summaries when present.
- **Alternative considered**: Introducing a separate single-record dataclass and returning `list[SearchResult]` would break `BraveSearchClient.search` return type and all existing tests.

### 2. Stdlib HTTP + Injectable Transport & Token Provider for `GeminiAgentSearchClient`
- **Decision**: Implement `GeminiAgentSearchClient` (with alias `VertexAISearchClient = GeminiAgentSearchClient`) in `src/agent/search.py` using `urllib.request.Request` / `urllib.request.urlopen` with optional injectable `transport: Callable[[urllib.request.Request, float], bytes] | None = None` and `token_provider: Callable[[], str | None] | None = None`.
- **Endpoint & URL construction**:
  - `location == "global"` → `https://discoveryengine.googleapis.com`
  - Regional (`us`, `eu`, etc.) → `https://{location}-discoveryengine.googleapis.com`
  - Resource path: `/v1/projects/{project_id}/locations/{location}/collections/{collection}/{target_segment}/servingConfigs/{serving_config}:search`
  - `target_segment` is `engines/{engine_id}` when `engine_id` is set, else `dataStores/{data_store_id}` when `data_store_id` is set (default `collection="default_collection"`, `serving_config="default_search"`). At least one of `data_store_id` or `engine_id` plus `project_id` must be configured.
- **Credential resolution order**:
  1. Explicit `token_provider()` (if supplied) → `Authorization: Bearer <token>`
  2. Explicit `access_token` or env `GOOGLE_CLOUD_ACCESS_TOKEN` / `VERTEX_AI_SEARCH_ACCESS_TOKEN` → `Authorization: Bearer <token>`
  3. Explicit `api_key` or env `VERTEX_AI_SEARCH_API_KEY` → `?key=<api_key>` query parameter
  4. Optional lazy `google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])` if `google.auth` is installed (caught `ImportError` cleanly so zero hard dependency exists).
- **Environment variables / config flags**:
  - `GORGON_SEARCH_PROVIDER`: `brave` (default) | `gemini_agent` | `vertex_ai`
  - `VERTEX_AI_SEARCH_PROJECT_ID` / `GOOGLE_CLOUD_PROJECT`
  - `VERTEX_AI_SEARCH_LOCATION` (default `global`)
  - `VERTEX_AI_SEARCH_COLLECTION` (default `default_collection`)
  - `VERTEX_AI_SEARCH_DATA_STORE_ID`
  - `VERTEX_AI_SEARCH_ENGINE_ID`
  - `VERTEX_AI_SEARCH_SERVING_CONFIG` (default `default_search`)
  - `GOOGLE_CLOUD_ACCESS_TOKEN` / `VERTEX_AI_SEARCH_ACCESS_TOKEN` / `VERTEX_AI_SEARCH_API_KEY`
- **Response distillation (`distill_vertex_search_response`)**:
  - Extracts `title` from `derivedStructData.title` / `structData.title` / `document.name`.
  - Extracts `url` from `derivedStructData.link` / `structData.url` / `structData.link`.
  - Extracts `snippet` from `derivedStructData.snippets[0].snippet`, `derivedStructData.extractive_answers[0].content`, `derivedStructData.htmlSnippet`, or fallback `structData.snippet`/`description`, cleaned via `_clean_text` and truncated to `MAX_SNIPPET_CHARS` (300).
  - Extracts optional generative `summary` from `response["summary"]["summaryText"]` (cleaned via `_clean_text`).

### 3. MCP Naming, Deferred Discovery, and Schema-Error Recovery (`src/data/tool_sources.py`)
- **Decision**:
  - Regex `^mcp__([a-z0-9][a-z0-9_-]*)__([a-z0-9][a-z0-9_-]*)$` enforced by `is_mcp_tool_name(name)`, `validate_mcp_tool_name(name)`, `parse_mcp_tool_name(name) -> tuple[str, str]`, and `format_mcp_tool_name(server, tool) -> str`.
  - Constant `MCP_DEFERRED_SERVER_THRESHOLD = 20` and `LIST_MCP_TOOLS_TOOL` schema (`name: "list_mcp_tools"`, optional `server` and `query` filter params).
  - Helper `select_mcp_tools(server_tools: dict[str, list[dict]], *, loaded_servers: Iterable[str] = (), threshold: int = MCP_DEFERRED_SERVER_THRESHOLD) -> list[dict]`: when `len(server_tools) < threshold`, returns all namespaced MCP tool schemas inline; when `len(server_tools) >= threshold`, returns `[LIST_MCP_TOOLS_TOOL]` plus schemas only for `loaded_servers`.
  - Helper `format_schema_error_response(call: dict, tools: list[dict]) -> dict`: inspects unknown tool name, non-dict arguments, or missing required keys and returns `{"is_error": True, "error_code": ..., "error": ..., "missing_parameters": [...], "expected_parameters": [...], "hint": ...}`.

### 4. Firecrawl-Style Web Extraction Schemas (`src/data/tool_sources.py`)
- **Decision**: Define `SCRAPE_URL_TOOL` (`scrape_url`), `MAP_SITE_TOOL` (`map_site`), and `EXTRACT_STRUCTURED_TOOL` (`extract_structured`) and append them to `CODING_AGENT_TOOLS` alongside `WEB_SEARCH_TOOL` and `FETCH_WEB_PAGE_TOOL`.
- **Constraints**: Each schema explicitly documents HTTP/HTTPS SSRF-safe URLs and bounded output/result caps (`max_chars` default `12000` for `scrape_url`, `limit` default `50` / max `200` for `map_site`, `schema` JSON-Schema object + `max_chars` default `12000` for `extract_structured`).

### 5. `SKILL.md` Progressive Disclosure (`src/data/tool_sources.py` & `src/data/chat_template.py`)
- **Decision**:
  - Define `SKILLS_OPEN = "<skills>"`, `SKILLS_CLOSE = "</skills>"`, and `render_skill_summary_block(skills: Sequence[dict[str, str]]) -> str` in `src/data/tool_sources.py` (re-exported or integrated with `render_tool_system(..., skills=...)` and `chat_template.py` system prompt helpers).
  - Each skill entry renders only `name`, `description`, and `path` (e.g. `.agents/skills/<name>/SKILL.md`) with a concise instruction to load full instructions on demand via `view_file` and track multi-step workflows via `update_plan`.
  - Zero live-LSP tool definitions are added anywhere; `AGENTS.md` LSP-in-RLVR boundary is explicitly verified in tests and documented in `docs/design/17-agent-harness.md` and `docs/design/20-cross-platform-harness.md`.

## Risks / Trade-offs

- **[Risk] Existing tests assert exact `len(CODING_AGENT_TOOLS)`** → Mitigation: Check all tests referencing `CODING_AGENT_TOOLS` (such as `tests/test_agent_web_tools.py` and `tests/test_tool_sft.py`) during implementation; existing checks assert membership (`"web_search" in tool_names`) rather than rigid count, and any count assertions will be updated intentionally.
- **[Risk] Vertex AI Search response shapes vary across Web Search, Unstructured Data Stores, and Blended Engines** → Mitigation: `distill_vertex_search_response` checks `derivedStructData.snippets`, `extractive_answers`, `htmlSnippet`, and `structData` with defensive `.get()` guards so missing/nested fields never raise `KeyError` or `AttributeError`.
- **[Risk] `SearchResult.to_json()` / `__str__()` format drift for Brave** → Mitigation: Keep `summary: str | None = None` defaulted to `None`; when `summary is None`, `to_json()` and `__str__()` emit the exact existing JSON list of records, preserving 100% backward compatibility with Brave callers and tests.
- **[Risk] Portable seam violation via `google.auth`** → Mitigation: Import `google.auth` lazily inside `_resolve_adc_token()` only when no explicit token/API key is provided, and run `tests/test_import_guard.py` to confirm zero `mlx`/`torch` imports.
