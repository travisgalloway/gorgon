# mcp-firecrawl-skillmd-conventions Specification

## Purpose

Defines the shared tool schema and prompt conventions across Gorgon's ChatML templates, SFT converters, and cross-platform agent harness for namespaced MCP tools, deferred discovery, Firecrawl-style web extraction, and `SKILL.md` progressive disclosure while preserving the LSP-in-RLVR boundary.

## Requirements

### Requirement: Namespaced MCP Tool Naming and Validation
Tool definitions inside the `<tools>` JSON schema block SHALL support namespaced MCP tool identifiers formatted as `mcp__<server>__<tool>`, where `<server>` and `<tool>` are non-empty lowercase alphanumeric/underscore/hyphen segments, with helpers to format, validate, and parse server and tool names.

#### Scenario: Valid MCP tool names parse into server and tool segments
- **WHEN** a caller formats or parses an MCP tool name such as `mcp__github__create_issue`
- **THEN** validation succeeds and parsing returns `("github", "create_issue")`

#### Scenario: Malformed MCP tool names are rejected
- **WHEN** a caller validates a name missing the `mcp__` prefix, having empty segments, uppercase/whitespace characters, or extra `__` separators
- **THEN** validation returns false and parsing raises `ValueError`

### Requirement: Deferred MCP Tool Discovery and Schema-Error Recovery
When 20 or more MCP servers are attached, the system prompt SHALL support deferred tool discovery via a `list_mcp_tools` schema rather than inlining all server schemas, and SHALL provide structured schema-error recovery responses guiding the model to correct invalid arguments.

#### Scenario: Deferred MCP discovery activates at 20+ servers
- **WHEN** `render_tool_system` or deferred MCP rendering is invoked with 20 or more MCP servers
- **THEN** the rendered `<tools>` block includes `list_mcp_tools` and omits unrequested deferred server tool schemas until loaded on demand

#### Scenario: Schema-error recovery payload guides correction
- **WHEN** a tool call fails schema validation due to unknown tool name or missing required parameters
- **THEN** the structured error response returns `is_error: true`, machine-readable `error_code`, missing parameter list or expected schema summary, and an actionable recovery hint

### Requirement: Firecrawl-Style Web Extraction Tool Schemas
`CODING_AGENT_TOOLS` SHALL include Firecrawl-style extraction tool schemas (`scrape_url`, `map_site`, `extract_structured`) alongside `web_search` and `fetch_web_page`, declaring explicit URL inputs, output-length caps, and SSRF-safe HTTP/HTTPS conventions.

#### Scenario: Firecrawl extraction schemas validate against tool call validator
- **WHEN** calls to `scrape_url`, `map_site`, and `extract_structured` are checked with `validate_call_against_tools` against `CODING_AGENT_TOOLS`
- **THEN** calls supplying required `url` (and `schema` for `extract_structured`) pass validation while calls omitting required fields fail

#### Scenario: Firecrawl schemas preserve SSRF and output-cap conventions
- **WHEN** the schemas for `scrape_url`, `map_site`, and `extract_structured` are inspected
- **THEN** each declares bounded output/limit defaults consistent with the harness context budget and HTTP/HTTPS URL constraints

### Requirement: SKILL.md Progressive Disclosure and No Live-LSP Tools
System prompt rendering SHALL support a compact `<skills>` summary block listing available skill `name`, `description`, and `path` so agents load full `SKILL.md` instructions on demand via `view_file` and integrate steps with `update_plan`, while forbidding any live-LSP tool schemas in inference or runtime tools.

#### Scenario: Skill summary block renders metadata without inlining full SKILL.md
- **WHEN** skill metadata entries (`name`, `description`, `path`) are passed to system prompt rendering
- **THEN** the rendered system turn contains a `<skills>` block with concise summaries and instructs on-demand loading via `view_file`, without inlining full skill bodies

#### Scenario: Live-LSP tools remain absent from agent tool schemas
- **WHEN** `CODING_AGENT_TOOLS` and chat/tool template exports are inspected
- **THEN** zero live-LSP tool schemas (`tsserver`, `tsc`, `lsp_*`, `diagnostics`) are registered, preserving the `AGENTS.md` LSP-in-RLVR boundary
