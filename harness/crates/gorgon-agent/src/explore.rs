//! Backend-agnostic code-graph `explore` read tool contract, bounded SpannerCG PoC
//! subprocess adapter, and optional Hashline anchor stamping (`#597`).
//!
//! Hard architectural invariants:
//! - The model-facing `explore` tool descriptor is strictly backend-neutral (zero Spanner-,
//!   MCP-, or LSP-specific identifiers) so prompts and future SFT/RLVR traces stay decoupled
//!   from the PoC backend.
//! - Subprocess execution is strictly contained to `workspace.root()`, bounded by wall-clock
//!   timeout and UTF-8-safe byte cap, and degrades gracefully (`fallback: true`, non-fatal)
//!   with an actionable `grep`/`glob`/`read` hint whenever the backend is unavailable.
//! - Hashline stamping reuses [`gorgon_tools::format_anchored_line`] for exact parity with
//!   `read` and `edit`.

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use gorgon_tools::{format_anchored_line, ToolDescriptor, WorkspaceRoot};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::backend::BoxFuture;

/// Default wall-clock timeout for a single `explore` backend invocation.
pub const DEFAULT_EXPLORE_TIMEOUT: Duration = Duration::from_secs(15);
/// Default UTF-8-safe maximum output size in bytes for `explore` responses.
pub const DEFAULT_EXPLORE_MAX_OUTPUT_BYTES: usize = 24_576;
/// Default number of files requested with verbatim source blocks.
pub const DEFAULT_EXPLORE_MAX_FILES: usize = 8;
/// Minimum allowed `max_files` argument.
pub const MIN_EXPLORE_MAX_FILES: usize = 1;
/// Maximum allowed `max_files` argument.
pub const MAX_EXPLORE_MAX_FILES: usize = 24;
/// Actionable fallback hint returned when the code-graph backend is unavailable.
pub const EXPLORE_FALLBACK_HINT: &str =
    "Code-graph explore is unavailable; fall back to `grep`, `glob`, and `read`.";

const MAX_STDERR_SNIPPET_BYTES: usize = 512;

/// Activation policy for the opt-in `explore` code-graph read tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExploreMode {
    /// Auto-enable `explore` iff the workspace root contains `spannercg.json` or `.spannercg/`.
    #[default]
    Auto,
    /// Explicitly enable `explore` regardless of workspace marker files.
    Enabled,
    /// Explicitly disable `explore` regardless of workspace marker files.
    Disabled,
}

impl ExploreMode {
    /// Returns `true` if `explore` should be registered for `workspace`.
    pub fn is_enabled_for_workspace(self, workspace: &WorkspaceRoot) -> bool {
        match self {
            Self::Auto => workspace_has_code_graph_markers(workspace),
            Self::Enabled => true,
            Self::Disabled => false,
        }
    }
}

/// Returns `true` when `workspace` contains code-graph onboarding metadata
/// (`spannercg.json` file or `.spannercg/` directory at the workspace root).
pub fn workspace_has_code_graph_markers(workspace: &WorkspaceRoot) -> bool {
    let root = workspace.root();
    root.join("spannercg.json").is_file() || root.join(".spannercg").is_dir()
}

/// Configuration for the opt-in `explore` code-graph read tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreConfig {
    /// Activation mode (`Auto` by default).
    pub mode: ExploreMode,
    /// Optional explicit path to the code-graph CLI binary (defaults to `"spannercg"` on `PATH`).
    pub binary_path: Option<PathBuf>,
    /// Per-call wall-clock timeout (further bounded by `AgentConfig.tool_timeout` when stricter).
    pub timeout: Duration,
    /// UTF-8-safe output byte cap (default `24_576`).
    pub max_output_bytes: usize,
    /// Default `max_files` value when the model omits `max_files` (clamped to `1..=24`).
    pub default_max_files: usize,
    /// Whether to stamp `{line_number}:{hash}| {text}` Hashline anchors onto returned source blocks.
    pub stamp_hashlines: bool,
}

impl Default for ExploreConfig {
    fn default() -> Self {
        Self {
            mode: ExploreMode::Auto,
            binary_path: None,
            timeout: DEFAULT_EXPLORE_TIMEOUT,
            max_output_bytes: DEFAULT_EXPLORE_MAX_OUTPUT_BYTES,
            default_max_files: DEFAULT_EXPLORE_MAX_FILES,
            stamp_hashlines: true,
        }
    }
}

impl ExploreConfig {
    /// Returns `true` if `explore` should be registered for `workspace`.
    pub fn is_enabled_for_workspace(&self, workspace: &WorkspaceRoot) -> bool {
        self.mode.is_enabled_for_workspace(workspace)
    }

    /// Resolves the effective `max_files` clamped to `MIN_EXPLORE_MAX_FILES..=MAX_EXPLORE_MAX_FILES`.
    pub fn effective_max_files(&self, requested: Option<usize>) -> usize {
        requested
            .unwrap_or(self.default_max_files)
            .clamp(MIN_EXPLORE_MAX_FILES, MAX_EXPLORE_MAX_FILES)
    }

    /// Resolves the effective wall-clock timeout, respecting a stricter `tool_timeout`.
    pub fn effective_timeout(&self, tool_timeout: Option<Duration>) -> Duration {
        match tool_timeout {
            Some(limit) => self.timeout.min(limit),
            None => self.timeout,
        }
    }
}

/// Request passed to an [`ExploreBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreRequest {
    /// Symbol names, file paths, or natural-language code question.
    pub query: String,
    /// Maximum number of files to include verbatim source blocks for (`1..=24`).
    pub max_files: usize,
    /// Effective wall-clock timeout for this invocation.
    pub timeout: Duration,
    /// Maximum UTF-8 byte length of returned `content`.
    pub max_output_bytes: usize,
}

/// Structured observation payload returned by `explore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreResponse {
    /// Whether the code-graph backend answered the query.
    pub available: bool,
    /// `true` when the backend was unavailable/timed out/errored and the agent should fall back.
    pub fallback: bool,
    /// Diagnostic reason when `fallback` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Actionable guidance when `fallback` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Bounded (and optionally Hashline-stamped) code-graph output when `available` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// `true` when `content` was truncated to fit `max_output_bytes`.
    pub truncated: bool,
    /// Workspace-contained file paths returned verbatim and registered in `FileReadRegistry`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_files: Vec<String>,
    /// `true` when Hashline content anchors were stamped onto verbatim source blocks.
    pub stamped_hashlines: bool,
}

impl ExploreResponse {
    /// Builds a successful `explore` response with bounded content.
    pub fn success(content: String, truncated: bool) -> Self {
        Self {
            available: true,
            fallback: false,
            reason: None,
            hint: None,
            content: Some(content),
            truncated,
            referenced_files: Vec::new(),
            stamped_hashlines: false,
        }
    }

    /// Builds a non-fatal graceful fallback response with an actionable `grep`/`glob`/`read` hint.
    pub fn fallback(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            fallback: true,
            reason: Some(reason.into()),
            hint: Some(EXPLORE_FALLBACK_HINT.to_string()),
            content: None,
            truncated: false,
            referenced_files: Vec::new(),
            stamped_hashlines: false,
        }
    }
}

/// Returns the strictly backend-neutral [`ToolDescriptor`] for the `explore` code-graph tool.
pub fn explore_tool_descriptor() -> ToolDescriptor {
    ToolDescriptor {
        name: "explore".to_string(),
        description: "Query the repository code graph to retrieve symbol definitions, call paths, dependents, and verbatim source blocks in one step. Prefer before grep/read when exploring unfamiliar areas.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Symbol names, file paths, or a natural-language code question."
                },
                "max_files": {
                    "type": "integer",
                    "minimum": MIN_EXPLORE_MAX_FILES,
                    "maximum": MAX_EXPLORE_MAX_FILES,
                    "description": "Optional maximum number of files to include verbatim source blocks for (1-24)."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
    }
}

/// Pluggable backend seam for the `explore` code-graph read tool.
///
/// Allows swapping the PoC SpannerCG CLI adapter for an embedded Rust indexer or
/// deterministic test double without changing `AgentRuntime` or model prompts.
pub trait ExploreBackend: Send + Sync {
    /// Executes a bounded code-graph query rooted at `workspace`.
    fn explore<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        request: &'a ExploreRequest,
    ) -> BoxFuture<'a, ExploreResponse>;
}

/// Bounded subprocess PoC adapter invoking `spannercg explore --max-files <N> -- <query>`.
#[derive(Debug, Clone, Default)]
pub struct SpannerCgExploreAdapter {
    binary_path: Option<PathBuf>,
}

impl SpannerCgExploreAdapter {
    /// Creates a new adapter using `binary_path` (or `"spannercg"` on `PATH` when `None`).
    pub fn new(binary_path: Option<PathBuf>) -> Self {
        Self { binary_path }
    }

    fn resolved_binary(&self) -> &Path {
        self.binary_path
            .as_deref()
            .unwrap_or_else(|| Path::new("spannercg"))
    }
}

fn build_explore_command(
    binary: &Path,
    workspace: &WorkspaceRoot,
    max_files_arg: &str,
    query: &str,
) -> Command {
    let mut cmd = Command::new(binary);
    cmd.args(["explore", "--max-files", max_files_arg, "--", query])
        .current_dir(workspace.root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    cmd
}

async fn read_pipe_bounded<R: tokio::io::AsyncRead + Unpin>(
    pipe: Option<R>,
    max_bytes: usize,
) -> io::Result<(Vec<u8>, bool)> {
    let Some(mut reader) = pipe else {
        return Ok((Vec::new(), false));
    };
    let cap = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    {
        let mut limited = (&mut reader).take(cap);
        limited.read_to_end(&mut buf).await?;
    }
    let exceeded = buf.len() > max_bytes;
    if exceeded {
        // Drain remaining bytes into a fixed scratch buffer so memory stays bounded
        // without triggering SIGPIPE/EPIPE in the child process.
        let mut sink = [0u8; 4096];
        while reader.read(&mut sink).await? > 0 {}
    }
    Ok((buf, exceeded))
}

impl ExploreBackend for SpannerCgExploreAdapter {
    fn explore<'a>(
        &'a self,
        workspace: &'a WorkspaceRoot,
        request: &'a ExploreRequest,
    ) -> BoxFuture<'a, ExploreResponse> {
        Box::pin(async move {
            let binary = self.resolved_binary();
            let max_files_arg = request.max_files.to_string();

            let mut child =
                match build_explore_command(binary, workspace, &max_files_arg, &request.query)
                    .spawn()
                {
                    Ok(child) => child,
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        #[cfg(windows)]
                        if self.binary_path.is_none() {
                            match build_explore_command(
                                Path::new("spannercg.cmd"),
                                workspace,
                                &max_files_arg,
                                &request.query,
                            )
                            .spawn()
                            {
                                Ok(child) => child,
                                Err(retry_err) if retry_err.kind() == io::ErrorKind::NotFound => {
                                    return ExploreResponse::fallback(format!(
                                        "explore binary `{}` was not found",
                                        binary.display()
                                    ));
                                }
                                Err(retry_err) => {
                                    return ExploreResponse::fallback(format!(
                                    "failed to spawn explore binary `spannercg.cmd`: {retry_err}"
                                ));
                                }
                            }
                        } else {
                            return ExploreResponse::fallback(format!(
                                "explore binary `{}` was not found",
                                binary.display()
                            ));
                        }
                        #[cfg(not(windows))]
                        {
                            return ExploreResponse::fallback(format!(
                                "explore binary `{}` was not found",
                                binary.display()
                            ));
                        }
                    }
                    Err(err) => {
                        return ExploreResponse::fallback(format!(
                            "failed to spawn explore binary `{}`: {err}",
                            binary.display()
                        ));
                    }
                };

            let stdout_pipe = child.stdout.take();
            let stderr_pipe = child.stderr.take();

            let wait_fut = async {
                let (status_res, stdout_res, stderr_res) = tokio::join!(
                    child.wait(),
                    read_pipe_bounded(stdout_pipe, request.max_output_bytes),
                    read_pipe_bounded(stderr_pipe, MAX_STDERR_SNIPPET_BYTES),
                );
                Ok::<_, io::Error>((status_res?, stdout_res?, stderr_res?))
            };

            let (status, (stdout_bytes, stdout_exceeded), (stderr_bytes, _stderr_exceeded)) =
                match tokio::time::timeout(request.timeout, wait_fut).await {
                    Ok(Ok(res)) => res,
                    Ok(Err(err)) => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        return ExploreResponse::fallback(format!(
                            "explore command I/O failure: {err}"
                        ));
                    }
                    Err(_) => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        return ExploreResponse::fallback(format!(
                            "explore command timed out after {:?}",
                            request.timeout
                        ));
                    }
                };

            if !status.success() {
                let stderr_raw = String::from_utf8_lossy(&stderr_bytes);
                let (stderr_snippet, _) =
                    truncate_utf8_bytes(stderr_raw.trim(), MAX_STDERR_SNIPPET_BYTES);
                let detail = if stderr_snippet.is_empty() {
                    format!("explore command exited with status {status}")
                } else {
                    format!("explore command exited with status {status}: {stderr_snippet}")
                };
                return ExploreResponse::fallback(detail);
            }

            let stdout_raw = String::from_utf8_lossy(&stdout_bytes);
            if stdout_raw.trim().is_empty() {
                return ExploreResponse::fallback("explore command returned empty output");
            }

            let (bounded, raw_truncated) =
                truncate_utf8_bytes(&stdout_raw, request.max_output_bytes);
            ExploreResponse::success(bounded, raw_truncated || stdout_exceeded)
        })
    }
}

/// Truncates `text` to at most `max_bytes` on a valid UTF-8 character boundary.
///
/// Returns `(bounded_string, was_truncated)`.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    if max_bytes == 0 {
        return (String::new(), true);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_string(), true)
}

/// Output of [`stamp_explore_source_blocks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StampedExploreOutput {
    /// Output text with verbatim line-numbered code blocks rewritten as `{line}:{hash}| {text}`.
    pub content: String,
    /// Candidate file paths extracted from section headers (unvalidated; callers must check containment).
    pub referenced_files: Vec<String>,
    /// Number of verbatim source lines stamped with Hashline anchors.
    pub stamped_lines: usize,
}

/// Stamps `{line_number}:{hash}| {text}` Hashline anchors onto verbatim line-numbered source
/// blocks returned by an `explore` backend and extracts referenced file paths.
///
/// Unrecognized prose, call-graph summaries, and unnumbered lines pass through verbatim.
/// Reuses [`gorgon_tools::format_anchored_line`] for exact hash parity with `read` and `edit`
/// (including UTF-8 BOM on line 1 and CRLF line endings).
pub fn stamp_explore_source_blocks(raw_output: &str) -> StampedExploreOutput {
    let mut out_lines: Vec<String> = Vec::new();
    let mut referenced_files: Vec<String> = Vec::new();
    let mut seen_files: BTreeSet<String> = BTreeSet::new();
    let mut stamped_lines = 0usize;
    let mut in_fence = false;
    let mut pending_file: Option<String> = None;

    for raw_line in raw_output.split('\n') {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                in_fence = false;
                pending_file = None;
            } else {
                in_fence = true;
            }
            out_lines.push(raw_line.strip_suffix('\r').unwrap_or(raw_line).to_string());
            continue;
        }

        if !in_fence {
            if let Some(path) = extract_file_header(trimmed) {
                pending_file = Some(path);
            } else if trimmed.starts_with('#') {
                pending_file = None;
            }
            out_lines.push(raw_line.strip_suffix('\r').unwrap_or(raw_line).to_string());
            continue;
        }

        if let Some((line_no, source_text)) = parse_numbered_source_line(raw_line) {
            let (_hash, formatted) = format_anchored_line(line_no, source_text);
            out_lines.push(formatted);
            stamped_lines += 1;
            if let Some(path) = pending_file.take() {
                if seen_files.insert(path.clone()) {
                    referenced_files.push(path);
                }
            }
        } else {
            if is_already_hashline_line(raw_line) {
                if let Some(path) = pending_file.take() {
                    if seen_files.insert(path.clone()) {
                        referenced_files.push(path);
                    }
                }
            }
            out_lines.push(raw_line.strip_suffix('\r').unwrap_or(raw_line).to_string());
        }
    }

    StampedExploreOutput {
        content: out_lines.join("\n"),
        referenced_files,
        stamped_lines,
    }
}

/// Extracts candidate file paths from `explore` output without rewriting source lines.
///
/// Only file headers followed by a fenced code block containing at least one verbatim
/// numbered source line are returned.
pub fn extract_explore_referenced_files(raw_output: &str) -> Vec<String> {
    let mut referenced_files = Vec::new();
    let mut seen = BTreeSet::new();
    let mut in_fence = false;
    let mut pending_file: Option<String> = None;

    for raw_line in raw_output.split('\n') {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                in_fence = false;
                pending_file = None;
            } else {
                in_fence = true;
            }
            continue;
        }
        if !in_fence {
            if let Some(path) = extract_file_header(trimmed) {
                pending_file = Some(path);
            } else if trimmed.starts_with('#') {
                pending_file = None;
            }
            continue;
        }
        if parse_numbered_source_line(raw_line).is_some() || is_already_hashline_line(raw_line) {
            if let Some(path) = pending_file.take() {
                if seen.insert(path.clone()) {
                    referenced_files.push(path);
                }
            }
        }
    }

    referenced_files
}

fn extract_file_header(trimmed: &str) -> Option<String> {
    if trimmed.is_empty() {
        return None;
    }

    // Format 1: **`path/to/file.rs`** (optional trailing metadata)
    if let Some(rest) = trimmed.strip_prefix("**`") {
        if let Some(end) = rest.find("`**") {
            return normalize_candidate_path(&rest[..end]);
        }
    }

    // Format 2: ### `path/to/file.rs` or ## path/to/file.rs
    if trimmed.starts_with('#') {
        let heading = trimmed.trim_start_matches('#').trim();
        if let Some(inner) = heading.strip_prefix('`').and_then(|s| s.split('`').next()) {
            return normalize_candidate_path(inner);
        }
        if let Some(first_token) = heading.split_whitespace().next() {
            let cleaned = first_token.trim_matches(['*', '`', ':']);
            return normalize_candidate_path(cleaned);
        }
    }

    // Format 3: File: `path/to/file.rs` or Path: path/to/file.rs
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower
        .strip_prefix("file:")
        .or_else(|| lower.strip_prefix("path:"))
        .map(|_| &trimmed[5..])
    {
        let rest = rest.trim();
        if let Some(inner) = rest.strip_prefix('`').and_then(|s| s.split('`').next()) {
            return normalize_candidate_path(inner);
        }
        if let Some(first_token) = rest.split_whitespace().next() {
            let cleaned = first_token.trim_matches(['*', '`']);
            return normalize_candidate_path(cleaned);
        }
    }

    None
}

fn normalize_candidate_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches("./");
    if trimmed.is_empty() {
        return None;
    }
    // Require a path separator or file extension so plain prose headings (e.g. "## Summary")
    // are not mistaken for file paths.
    if !trimmed.contains('/') && !trimmed.contains('\\') && !trimmed.contains('.') {
        return None;
    }
    Some(trimmed.to_string())
}

/// Parses a leading 1-based line number from a verbatim source line inside a fenced block.
///
/// Supported formats:
/// - `<num>\t<text>`
/// - `<num>: <text>` or `<num>:<text>` (excluding already-stamped `<num>:<4hex>| <text>`)
/// - `<num>| <text>` or `<num>|<text>` (with optional spaces around `|`)
fn parse_numbered_source_line(raw_line: &str) -> Option<(usize, &str)> {
    let trimmed_start = raw_line.trim_start_matches(' ');
    let digit_end = trimmed_start
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digit_end == 0 {
        return None;
    }
    let line_no: usize = trimmed_start[..digit_end].parse().ok()?;
    if line_no == 0 {
        return None;
    }
    let after_digits = &trimmed_start[digit_end..];

    // Format 1: `<num>\t<text>`
    if let Some(rest) = after_digits.strip_prefix('\t') {
        return Some((line_no, rest));
    }

    // Format 2: `<num>:<text>` or `<num>: <text>` (skip already-stamped `<num>:<4hex>|...`)
    if let Some(rest) = after_digits.strip_prefix(':') {
        if is_already_hashline_suffix(rest) {
            return None;
        }
        let text = rest.strip_prefix(' ').unwrap_or(rest);
        return Some((line_no, text));
    }

    // Format 3: `<num>|<text>`, `<num>| <text>`, or `<num> | <text>`
    let after_ws = after_digits.trim_start_matches(' ');
    if let Some(rest) = after_ws.strip_prefix('|') {
        let text = rest.strip_prefix(' ').unwrap_or(rest);
        return Some((line_no, text));
    }

    None
}

fn is_already_hashline_suffix(after_colon: &str) -> bool {
    let bytes = after_colon.as_bytes();
    bytes.len() >= 5 && bytes[..4].iter().all(|b| b.is_ascii_hexdigit()) && bytes[4] == b'|'
}

fn is_already_hashline_line(raw_line: &str) -> bool {
    let trimmed_start = raw_line.trim_start_matches(' ');
    let digit_end = trimmed_start
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digit_end == 0 {
        return false;
    }
    let Ok(line_no) = trimmed_start[..digit_end].parse::<usize>() else {
        return false;
    };
    if line_no == 0 {
        return false;
    }
    trimmed_start[digit_end..]
        .strip_prefix(':')
        .is_some_and(is_already_hashline_suffix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gorgon_tools::{read_file, ReadRequest};
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn explore_tool_descriptor_is_backend_neutral_and_zero_lsp() {
        let desc = explore_tool_descriptor();
        assert_eq!(desc.name, "explore");

        let serialized = serde_json::to_string(&desc).unwrap().to_ascii_lowercase();
        for forbidden in [
            "spanner",
            "mcp",
            "lsp",
            "tsserver",
            "tsc",
            "diagnostic",
            "vocabtrie",
            "completionmasker",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "explore descriptor leaked forbidden term `{forbidden}`: {serialized}"
            );
        }

        let props = desc.parameters.get("properties").unwrap();
        assert!(props.get("query").is_some());
        assert!(props.get("max_files").is_some());
        assert_eq!(desc.parameters["required"], json!(["query"]));
        assert_eq!(desc.parameters["additionalProperties"], json!(false));
    }

    #[test]
    fn explore_mode_auto_detects_markers_and_respects_overrides() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        assert!(!ExploreMode::Auto.is_enabled_for_workspace(&ws));
        assert!(ExploreMode::Enabled.is_enabled_for_workspace(&ws));
        assert!(!ExploreMode::Disabled.is_enabled_for_workspace(&ws));

        // Add spannercg.json marker
        fs::write(dir.path().join("spannercg.json"), "{}").unwrap();
        assert!(ExploreMode::Auto.is_enabled_for_workspace(&ws));
        assert!(!ExploreMode::Disabled.is_enabled_for_workspace(&ws));

        // Replace with .spannercg/ directory marker
        fs::remove_file(dir.path().join("spannercg.json")).unwrap();
        fs::create_dir(dir.path().join(".spannercg")).unwrap();
        assert!(ExploreMode::Auto.is_enabled_for_workspace(&ws));
    }

    #[test]
    fn stamp_explore_source_blocks_matches_read_file_hashes_with_bom_and_crlf() {
        let dir = TempDir::new().unwrap();
        let file_content = "\u{FEFF}pub fn add(a: i32, b: i32) -> i32 {\r\n    a + b\r\n}\r\n";
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/math.rs"), file_content).unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let read_res = read_file(
            &ws,
            &ReadRequest {
                path: "src/math.rs".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        let expected_lines: Vec<&str> = read_res.content.lines().collect();

        // Tab-numbered block with BOM on line 1 and CRLF line endings
        let raw_tab = "## Summary\n\n**`src/math.rs`**\n```rust\n1\t\u{FEFF}pub fn add(a: i32, b: i32) -> i32 {\r\n2\t    a + b\r\n3\t}\r\n```\n";
        let stamped_tab = stamp_explore_source_blocks(raw_tab);
        assert_eq!(stamped_tab.referenced_files, vec!["src/math.rs"]);
        assert_eq!(stamped_tab.stamped_lines, 3);
        for expected in &expected_lines {
            assert!(
                stamped_tab.content.contains(expected),
                "expected `{expected}` in:\n{}",
                stamped_tab.content
            );
        }

        // Colon-numbered block
        let raw_colon = "### `src/math.rs`\n```rust\n1: pub fn add(a: i32, b: i32) -> i32 {\n2:     a + b\n3: }\n```\n";
        let stamped_colon = stamp_explore_source_blocks(raw_colon);
        assert_eq!(stamped_colon.referenced_files, vec!["src/math.rs"]);
        assert_eq!(stamped_colon.stamped_lines, 3);
        for expected in &expected_lines {
            assert!(
                stamped_colon.content.contains(expected),
                "expected `{expected}` in:\n{}",
                stamped_colon.content
            );
        }
    }

    #[test]
    fn stamp_explore_source_blocks_preserves_unrecognized_and_already_stamped_lines() {
        let raw = "Call path: main -> helper\n```rust\n// unnumbered comment\n1:abcd| already stamped\n2| let x = 1;\n```\n";
        let stamped = stamp_explore_source_blocks(raw);
        assert_eq!(stamped.stamped_lines, 1);
        assert!(stamped.content.contains("Call path: main -> helper"));
        assert!(stamped.content.contains("// unnumbered comment"));
        assert!(stamped.content.contains("1:abcd| already stamped"));
        let (_, expected_l2) = format_anchored_line(2, "let x = 1;");
        assert!(stamped.content.contains(&expected_l2));
    }

    #[test]
    fn header_only_mentions_without_verbatim_source_blocks_are_not_referenced() {
        let raw = "\
**`src/mentioned_only.rs`**
Summary: defines helper utilities.

**`src/unnumbered_fence.rs`**
```rust
// no line numbers here
```

**`src/verbatim.rs`**
```rust
1\tpub fn real() {}
```
";
        let stamped = stamp_explore_source_blocks(raw);
        assert_eq!(stamped.referenced_files, vec!["src/verbatim.rs"]);
        assert_eq!(stamped.stamped_lines, 1);

        let extracted = extract_explore_referenced_files(raw);
        assert_eq!(extracted, vec!["src/verbatim.rs"]);
    }

    #[test]
    fn truncate_utf8_bytes_respects_multibyte_char_boundaries() {
        let text = "abc🦀def";
        // "abc" = 3 bytes, "🦀" = 4 bytes (bytes 3..7), "def" = 3 bytes
        let (bounded, truncated) = truncate_utf8_bytes(text, 5);
        assert!(truncated);
        assert_eq!(bounded, "abc");

        let (exact, truncated_exact) = truncate_utf8_bytes(text, 7);
        assert!(truncated_exact);
        assert_eq!(exact, "abc🦀");

        let (full, truncated_full) = truncate_utf8_bytes(text, 100);
        assert!(!truncated_full);
        assert_eq!(full, text);
    }

    #[tokio::test]
    async fn missing_binary_returns_graceful_non_fatal_fallback() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let adapter = SpannerCgExploreAdapter::new(Some(
            dir.path().join("definitely-missing-explore-binary-xyz"),
        ));
        let req = ExploreRequest {
            query: "AgentRuntime".to_string(),
            max_files: 4,
            timeout: Duration::from_secs(5),
            max_output_bytes: DEFAULT_EXPLORE_MAX_OUTPUT_BYTES,
        };
        let resp = adapter.explore(&ws, &req).await;
        assert!(!resp.available);
        assert!(resp.fallback);
        assert!(resp.reason.as_deref().unwrap_or("").contains("not found"));
        assert_eq!(resp.hint.as_deref(), Some(EXPLORE_FALLBACK_HINT));
    }
}
