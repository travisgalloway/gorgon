# pluggable-search-providers Specification

## Purpose

Defines the pluggable `SearchProvider` interface and provider implementations (`BraveSearchClient` and `GeminiAgentSearchClient` / `VertexAISearchClient` for Google Cloud Vertex AI Search / Discovery Engine v1) wired into Gorgon's `web_search` tool and `AgentRuntime`.

## Requirements

### Requirement: Pluggable SearchProvider Protocol and Brave Compatibility
`src/agent/search.py` SHALL define a runtime-checkable `SearchProvider` protocol exposing `search(self, query: str, count: int = DEFAULT_COUNT) -> SearchResult`, and `BraveSearchClient` SHALL satisfy `SearchProvider` with full backward compatibility.

#### Scenario: BraveSearchClient satisfies SearchProvider at runtime
- **WHEN** an instance of `BraveSearchClient` is checked with `isinstance(client, SearchProvider)`
- **THEN** the check returns `True` and existing `search`, `clear_cache`, `cache_size`, and `SearchResult` behaviors remain unchanged

#### Scenario: Custom SearchProvider implementation plugs into web_search
- **WHEN** a custom object implementing `search(query, count)` is passed to `web_search(..., search_provider=custom)`
- **THEN** `web_search` invokes `custom.search` and returns its formatted string result without instantiating `BraveSearchClient`

### Requirement: Gemini Agent Search / Vertex AI Search Provider
`src/agent/search.py` SHALL implement `GeminiAgentSearchClient` (aliased as `VertexAISearchClient`) targeting the Google Cloud Discovery Engine v1 `:search` REST API using stdlib HTTP (`urllib.request`) with injectable transport and token provider, supporting global and regional endpoints and `data_store_id` or `engine_id` targets.

#### Scenario: Global and regional endpoints build correct Discovery Engine URLs
- **WHEN** `GeminiAgentSearchClient` is configured with `location="global"` vs `location="us"` or `"eu"` and either `data_store_id` or `engine_id`
- **THEN** requests target `https://discoveryengine.googleapis.com/v1/...` for `global` and `https://{location}-discoveryengine.googleapis.com/v1/...` for regional locations using the matching `dataStores/{id}` or `engines/{id}` path segment

#### Scenario: Missing target identifier is rejected cleanly
- **WHEN** `GeminiAgentSearchClient` is constructed or invoked without either `data_store_id` or `engine_id` (or without `project_id`)
- **THEN** validation fails with a descriptive error rather than issuing a malformed HTTP request

#### Scenario: Authentication resolves env token, API key, or optional ADC without mandatory SDK
- **WHEN** credentials are supplied via injectable `token_provider`, `GOOGLE_CLOUD_ACCESS_TOKEN`, `VERTEX_AI_SEARCH_ACCESS_TOKEN`, `VERTEX_AI_SEARCH_API_KEY`, or optional `google.auth` ADC
- **THEN** the client attaches the appropriate `Authorization: Bearer ...` header or `key` query parameter and returns a structured `SearchResult` error when credentials are missing

#### Scenario: Discovery Engine response distills records and optional generative summary
- **WHEN** Discovery Engine returns search results with `derivedStructData.snippets`, `extractive_answers`, `htmlSnippet`, or `structData` and optional `summary.summaryText`
- **THEN** distilled records contain sanitized `title`, `url`, and capped `snippet` entries respecting `MAX_COUNT`, and `SearchResult.summary` captures the optional summary text

### Requirement: Provider Factory and AgentRuntime Injection
`src/agent/search.py` SHALL expose `create_search_provider` controlled by `GORGON_SEARCH_PROVIDER` (`brave`, `gemini_agent`, `vertex_ai`; default `brave`), and `WorkspaceToolExecutor`, `AgentRuntime`, and `run_agent_loop` SHALL accept an injectable `search_provider: SearchProvider | None`.

#### Scenario: Factory selects provider from explicit name or environment variable
- **WHEN** `create_search_provider` is called with `provider="gemini_agent"` or `"vertex_ai"` (or via `GORGON_SEARCH_PROVIDER`)
- **THEN** it returns a `GeminiAgentSearchClient` instance; default or `"brave"` returns `BraveSearchClient`; unknown provider names raise `ValueError`

#### Scenario: AgentRuntime forwards injected search_provider to web_search execution
- **WHEN** `AgentRuntime` or `WorkspaceToolExecutor` is constructed with a custom `search_provider` and executes a `web_search` tool call
- **THEN** the tool call dispatches through the injected `search_provider` and records standard `web_search` telemetry events
