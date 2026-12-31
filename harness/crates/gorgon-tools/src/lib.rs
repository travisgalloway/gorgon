//! Cross-platform native Rust workspace tools and container/WASI sandbox drivers for Gorgon.
//!
//! Hard architectural boundary: this crate intentionally exposes **zero** live LSP tools
//! (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker`). LSP runs
//! exclusively in Python/Linux RLVR reward verification (`src/lsp/`).

pub mod edit;
pub mod error;
pub mod firecrawl;
pub mod glob;
pub mod grep;
pub mod path;
pub mod read;
pub mod sandbox;
pub mod search;
pub mod web;
pub mod web_safety;
pub mod write;

use serde::{Deserialize, Serialize};
use serde_json::json;

pub use edit::{
    edit_file, preview_edit, EditMatchTier, EditRequest, EditResult, LineAnchor, LineEdit,
    LineEnding,
};
pub use error::ToolError;
pub use firecrawl::{
    execute_extract_structured, execute_map_site, execute_scrape_url,
    extract_structured_tool_descriptor, firecrawl_tool_descriptors, map_site_tool_descriptor,
    scrape_url_tool_descriptor, ExtractStructuredRequest, ExtractStructuredResponse,
    FirecrawlClient, MapSiteRequest, MapSiteResponse, ScrapeUrlRequest, ScrapeUrlResponse,
    DEFAULT_FIRECRAWL_BASE_URL, DEFAULT_FIRECRAWL_TIMEOUT, DEFAULT_MAP_LIMIT, DEFAULT_MAX_CHARS,
    HARD_MAP_LIMIT, HARD_MAX_CHARS,
};
pub use glob::{glob_files, GlobRequest, GlobResult};
pub use grep::{grep_files, GrepMatch, GrepRequest, GrepResult};
pub use path::{check_lexical_relative_containment, normalize_verbatim_prefix, WorkspaceRoot};
pub use read::{
    format_anchored_line, format_anchored_window, line_hash, normalize_line_for_hash, read_file,
    AnchoredWindow, ReadLine, ReadRequest, ReadResult, DEFAULT_WINDOW_RADIUS,
};
pub use sandbox::docker::{demux_docker_stream, DockerEndpoint, DockerSandboxClient};
pub use sandbox::wasi::{WasiExecResult, WasiExecSpec, WasiSandboxRunner};
pub use sandbox::{
    BoxFuture, CommandExecutor, CommandOutput, CommandRequest, DockerCommandExecutor, ExecResult,
    ExecSpec, LocalProcessCommandExecutor, MountMode, MountSpec, DEFAULT_COMMAND_TIMEOUT,
    DEFAULT_MAX_OUTPUT_BYTES,
};
pub use search::{
    configured_search_provider_from_env, create_search_provider, distill_brave_search_response,
    distill_vertex_search_response, execute_web_search, web_search_tool_descriptor,
    BraveSearchClient, GeminiAgentSearchClient, SearchProvider, SearchRecord, SearchResult,
    TokenProviderFn, VertexAISearchClient, VertexAISearchConfig, BRAVE_SEARCH_ENDPOINT,
    DEFAULT_SEARCH_COUNT, DEFAULT_SEARCH_PROVIDER, DEFAULT_SEARCH_TIMEOUT,
    DISCOVERY_ENGINE_GLOBAL_HOST, MAX_SEARCH_COUNT, MAX_SNIPPET_CHARS,
};
pub use web::{all_web_tool_descriptors, WebToolRegistry};
pub use web_safety::{clean_text, redact_secret, truncate_chars, validate_public_http_url};
pub use write::{write_file, WriteRequest, WriteResult};

/// JSON Schema descriptor for a native workspace tool exposed to the coding agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDescriptor {
    /// Tool name invoked by `<tool_call>`.
    pub name: String,
    /// Human-readable description for `<tools>` prompt injection.
    pub description: String,
    /// JSON Schema describing the tool's `arguments` object.
    pub parameters: serde_json::Value,
}

/// Returns the canonical set of native workspace tools registered by `gorgon-tools`.
///
/// Guarantees zero live LSP tools (`lsp_*`, `tsserver`, `tsc`, `diagnostics`).
pub fn native_tool_descriptors() -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            name: "read".to_string(),
            description: "Read a UTF-8 file inside the workspace with optional 1-based offset and limit, returning Hashline content-anchored lines formatted as `{line_number}:{hash}| {text}`.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file path" },
                    "offset": { "type": "integer", "minimum": 1, "description": "1-based starting line number" },
                    "limit": { "type": "integer", "minimum": 1, "description": "Maximum number of lines to return" }
                },
                "required": ["path"]
            }),
        },
        ToolDescriptor {
            name: "write".to_string(),
            description: "Atomically create or overwrite a UTF-8 file inside the workspace root.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file path" },
                    "content": { "type": "string", "description": "Full UTF-8 file content" },
                    "create_dirs": { "type": "boolean", "description": "Create missing parent directories inside workspace (default true)" }
                },
                "required": ["path", "content"]
            }),
        },
        ToolDescriptor {
            name: "edit".to_string(),
            description: "Atomically edit a UTF-8 workspace file using either Hashline anchored batch operations (`edits` with `replace_range`, `insert_after`, or `delete_range` keyed by `(line_number, hash)`) or `old_text`/`new_text` with 4-tier unique fallback, preserving line endings and returning a fresh anchored window.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file path" },
                    "edits": {
                        "type": "array",
                        "description": "Hashline anchored batch line edits (mutually exclusive with old_text/new_text)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {
                                    "type": "string",
                                    "enum": ["replace_range", "insert_after", "delete_range"]
                                },
                                "start": {
                                    "type": "object",
                                    "properties": {
                                        "line_number": { "type": "integer", "minimum": 1 },
                                        "hash": { "type": "string" }
                                    },
                                    "required": ["line_number", "hash"]
                                },
                                "end": {
                                    "type": "object",
                                    "properties": {
                                        "line_number": { "type": "integer", "minimum": 1 },
                                        "hash": { "type": "string" }
                                    },
                                    "required": ["line_number", "hash"]
                                },
                                "anchor": {
                                    "type": "object",
                                    "properties": {
                                        "line_number": { "type": "integer", "minimum": 1 },
                                        "hash": { "type": "string" }
                                    },
                                    "required": ["line_number", "hash"]
                                },
                                "new_lines": {
                                    "type": "array",
                                    "items": { "type": "string" }
                                }
                            },
                            "required": ["op"]
                        }
                    },
                    "old_text": { "type": "string", "description": "Target text to replace (exact, CRLF-normalized, or unique indentation-aware fallback; mutually exclusive with edits)" },
                    "new_text": { "type": "string", "description": "Replacement text paired with old_text" },
                    "replace_all": { "type": "boolean", "description": "Replace every occurrence on exact/CRLF-normalized tiers when true" }
                },
                "required": ["path"]
            }),
        },
        ToolDescriptor {
            name: "glob".to_string(),
            description: "Find workspace files matching a glob pattern, returning sorted POSIX relative paths.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Glob pattern (e.g. '**/*.rs')" },
                    "base_dir": { "type": "string", "description": "Optional workspace-relative directory" },
                    "max_results": { "type": "integer", "minimum": 1 }
                },
                "required": ["pattern"]
            }),
        },
        ToolDescriptor {
            name: "grep".to_string(),
            description: "Search UTF-8 workspace files with a regular expression and optional glob filter.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regular expression pattern" },
                    "glob": { "type": "string", "description": "Optional glob filter" },
                    "base_dir": { "type": "string", "description": "Optional workspace-relative directory" },
                    "max_matches": { "type": "integer", "minimum": 1 },
                    "case_insensitive": { "type": "boolean" }
                },
                "required": ["pattern"]
            }),
        },
    ]
}

/// Returns the tool descriptor for sandboxed command execution (`run_command`).
pub fn run_command_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "run_command".to_string(),
        description: "Execute a command argv array inside the configured workspace sandbox with strict wall-clock timeout and output bounds.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "description": "Executable and argument list (argv)"
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional wall-clock timeout in seconds"
                }
            },
            "required": ["cmd"]
        }),
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn registry_excludes_all_live_lsp_primitives() {
        let mut descriptors = native_tool_descriptors();
        assert_eq!(descriptors.len(), 5);
        descriptors.push(run_command_tool_descriptor());
        descriptors.extend(all_web_tool_descriptors());
        assert_eq!(descriptors.len(), 10);

        let forbidden_fragments = [
            "lsp",
            "tsserver",
            "tsc",
            "diagnostic",
            "vocabtrie",
            "completionmasker",
        ];
        for desc in &descriptors {
            let lower_name = desc.name.to_ascii_lowercase();
            let lower_desc = desc.description.to_ascii_lowercase();
            for forbidden in &forbidden_fragments {
                assert!(
                    !lower_name.contains(forbidden) && !lower_desc.contains(forbidden),
                    "tool `{}` violated zero-LSP boundary (matched `{forbidden}`)",
                    desc.name
                );
            }
        }
    }
}
