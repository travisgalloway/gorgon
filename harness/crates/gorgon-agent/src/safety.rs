//! Deterministic safety gates: SHA-256 read-before-write registry and workspace containment.
//!
//! Enforces two hard invariants on every file mutation:
//! 1. **Workspace containment**: delegates path resolution and symlink escape checks to
//!    [`gorgon_tools::WorkspaceRoot`] across Linux, macOS, and Windows.
//! 2. **Read-before-write**: tracks every file read in the active session by its canonical
//!    workspace-relative POSIX path and SHA-256 content digest, rejecting blind edits to
//!    existing unread files.
//!
//! Zero live LSP primitives (`tsserver`, `tsc`, `diagnostics`) are invoked here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use globset::{Glob, GlobSet, GlobSetBuilder};
use gorgon_tools::WorkspaceRoot;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::AgentError;

/// Record of a workspace file read or written during an active agent session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReadRecord {
    /// Workspace-relative POSIX path (e.g. `"src/lib.rs"`).
    pub path: String,
    /// Lowercase hex SHA-256 digest of the file content at last read/write.
    pub sha256: String,
    /// Unix timestamp in seconds when the record was captured.
    pub read_at: f64,
    /// Content size in bytes.
    pub size_bytes: usize,
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn unix_timestamp_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn normalize_key(rel_path: &str) -> String {
    let replaced = rel_path.trim().replace('\\', "/");
    let parts: Vec<&str> = replaced
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    parts.join("/")
}

/// Session-scoped registry tracking read files and their SHA-256 content digests.
#[derive(Debug, Default, Clone)]
pub struct FileReadRegistry {
    records: BTreeMap<String, FileReadRecord>,
}

impl FileReadRegistry {
    /// Creates an empty session read registry.
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    /// Registers a file read operation and records its SHA-256 digest.
    pub fn register_read(&mut self, rel_path: &str, content: &[u8]) -> FileReadRecord {
        let key = normalize_key(rel_path);
        let rec = FileReadRecord {
            path: key.clone(),
            sha256: sha256_hex(content),
            read_at: unix_timestamp_secs(),
            size_bytes: content.len(),
        };
        self.records.insert(key, rec.clone());
        rec
    }

    /// Registers a completed file write/edit mutation and updates its SHA-256 digest.
    pub fn register_write(&mut self, rel_path: &str, content: &[u8]) -> FileReadRecord {
        let key = normalize_key(rel_path);
        let rec = FileReadRecord {
            path: key.clone(),
            sha256: sha256_hex(content),
            read_at: unix_timestamp_secs(),
            size_bytes: content.len(),
        };
        self.records.insert(key, rec.clone());
        rec
    }

    /// Returns `true` if `rel_path` has been read (or written) in the current session.
    pub fn is_read(&self, rel_path: &str) -> bool {
        self.records.contains_key(&normalize_key(rel_path))
    }

    /// Returns the recorded SHA-256 digest for `rel_path`, if present.
    pub fn get_hash(&self, rel_path: &str) -> Option<&str> {
        self.records
            .get(&normalize_key(rel_path))
            .map(|r| r.sha256.as_str())
    }

    /// Returns the full [`FileReadRecord`] for `rel_path`, if present.
    pub fn get_record(&self, rel_path: &str) -> Option<&FileReadRecord> {
        self.records.get(&normalize_key(rel_path))
    }

    /// Enforces read-before-write for an existing file path.
    ///
    /// Returns `Ok(())` if the file has already been read in this session, or
    /// [`AgentError::Safety`] rejecting the blind edit.
    pub fn require_read_before_write(&self, rel_path: &str) -> Result<(), AgentError> {
        let key = normalize_key(rel_path);
        if self.records.contains_key(&key) {
            Ok(())
        } else {
            Err(AgentError::Safety(format!(
                "read-before-write violation: file `{key}` must be read in this session before editing"
            )))
        }
    }

    /// Enforces both read-before-write and SHA-256 content freshness for an existing file.
    ///
    /// Rejects the edit if the file has not been read in this session OR if its on-disk
    /// bytes have changed externally since the last recorded read/write.
    pub fn verify_read_and_unchanged(
        &self,
        rel_path: &str,
        current_content: &[u8],
    ) -> Result<(), AgentError> {
        let key = normalize_key(rel_path);
        let Some(rec) = self.records.get(&key) else {
            return Err(AgentError::Safety(format!(
                "read-before-write violation: file `{key}` must be read in this session before editing"
            )));
        };
        let actual_hash = sha256_hex(current_content);
        if actual_hash != rec.sha256 {
            return Err(AgentError::Safety(format!(
                "stale file hash: `{key}` was modified externally since last read (expected sha256 {}, found {actual_hash}); re-read before editing",
                rec.sha256
            )));
        }
        Ok(())
    }

    /// Clears all session read records.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Returns the number of tracked files.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` when no files have been tracked.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns a snapshot of all active read records keyed by normalized POSIX path.
    pub fn all_records(&self) -> &BTreeMap<String, FileReadRecord> {
        &self.records
    }
}

/// Validates that `requested` resolves inside `workspace` (existing file/dir) and returns
/// `(canonical_path, workspace_relative_posix_path)`.
pub fn resolve_contained_existing(
    workspace: &WorkspaceRoot,
    requested: impl AsRef<Path>,
) -> Result<(PathBuf, String), AgentError> {
    let resolved = workspace
        .resolve_existing(requested.as_ref())
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    let rel = workspace
        .to_relative_posix(&resolved)
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    Ok((resolved, rel))
}

/// Validates that `requested` resolves inside `workspace` for writing (existing or new file)
/// and returns `(resolved_path, workspace_relative_posix_path)`.
pub fn resolve_contained_for_write(
    workspace: &WorkspaceRoot,
    requested: impl AsRef<Path>,
) -> Result<(PathBuf, String), AgentError> {
    let resolved = workspace
        .resolve_for_write(requested.as_ref())
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    let rel = workspace
        .to_relative_posix(&resolved)
        .map_err(|err| AgentError::Safety(err.to_string()))?;
    Ok((resolved, rel))
}

/// Error code emitted when a write or edit is blocked by the 3-tier scope/anti-tamper guard.
pub const BLOCKED_SCOPE_DENIED_CODE: &str = "BLOCKED_SCOPE_DENIED";

/// Declarative write-scope and anti-tampering policy for bounded delegation runs (`#600`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteScopePolicy {
    /// Glob patterns permitting writes (matched against normalized workspace-relative POSIX paths).
    /// When empty and `target_files` is non-empty, `target_files` acts as the effective allowlist.
    #[serde(default)]
    pub allowed_write_globs: Vec<String>,
    /// Explicit target files/globs from `--step-file`. Existing test files outside this list
    /// are strictly read-only when a scope policy is active.
    #[serde(default)]
    pub target_files: Vec<String>,
    /// Paths/globs that are unconditionally read-only (takes precedence over allowlists).
    #[serde(default)]
    pub readonly_files: Vec<String>,
    /// Escape hatch permitting destructive edits to test files listed in `target_files`.
    #[serde(default)]
    pub allow_test_modification: bool,
}

impl WriteScopePolicy {
    /// Returns `true` if any write-scope restriction is configured.
    pub fn is_active(&self) -> bool {
        !self.allowed_write_globs.is_empty()
            || !self.target_files.is_empty()
            || !self.readonly_files.is_empty()
    }
}

/// Structured violation returned when the 3-tier scope/anti-tamper guard rejects a mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeViolation {
    pub error_code: String,
    pub path: String,
    pub reason: String,
    pub is_test_tamper: bool,
}

impl std::fmt::Display for ScopeViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} ({})", self.error_code, self.reason, self.path)
    }
}

fn compile_glob_set(patterns: &[String]) -> Result<Option<GlobSet>, AgentError> {
    if patterns.is_empty() {
        return Ok(None);
    }
    let mut builder = GlobSetBuilder::new();
    for raw in patterns {
        let norm = normalize_key(raw);
        if norm.is_empty() {
            continue;
        }
        let glob = Glob::new(&norm).map_err(|err| {
            AgentError::InvalidConfig(format!("invalid scope glob `{raw}`: {err}"))
        })?;
        builder.add(glob);
    }
    let set = builder.build().map_err(|err| {
        AgentError::InvalidConfig(format!("failed to build scope globset: {err}"))
    })?;
    Ok(Some(set))
}

/// Returns `true` when `rel_path` matches cross-language test file path conventions
/// (Rust, Python, JS/TS, Go).
pub fn is_test_file_path(rel_path: &str) -> bool {
    let norm = normalize_key(rel_path).to_ascii_lowercase();
    if norm.is_empty() {
        return false;
    }
    let segments: Vec<&str> = norm.split('/').collect();
    if segments.len() > 1
        && segments[..segments.len() - 1]
            .iter()
            .any(|seg| matches!(*seg, "tests" | "__tests__"))
    {
        return true;
    }
    let file_name = segments.last().copied().unwrap_or("");
    if file_name.ends_with("_test.rs")
        || file_name.starts_with("test_") && file_name.ends_with(".rs")
        || file_name.starts_with("test_") && file_name.ends_with(".py")
        || file_name.ends_with("_test.py")
        || file_name.ends_with("_test.go")
    {
        return true;
    }
    const JS_TS_TEST_SUFFIXES: &[&str] = &[
        ".test.ts",
        ".test.tsx",
        ".test.js",
        ".test.jsx",
        ".test.mjs",
        ".test.cjs",
        ".spec.ts",
        ".spec.tsx",
        ".spec.js",
        ".spec.jsx",
        ".spec.mjs",
        ".spec.cjs",
    ];
    JS_TS_TEST_SUFFIXES
        .iter()
        .any(|suffix| file_name.ends_with(suffix))
}

/// Compiled 3-tier deterministic write-scope and anti-tampering guard (`#600`).
#[derive(Debug, Clone, Default)]
pub struct WriteScopeGuard {
    active: bool,
    allowed_set: Option<GlobSet>,
    target_set: Option<GlobSet>,
    readonly_set: Option<GlobSet>,
    allow_test_modification: bool,
}

impl WriteScopeGuard {
    /// Compiles a [`WriteScopePolicy`] into a ready-to-evaluate [`WriteScopeGuard`].
    pub fn new(policy: &WriteScopePolicy) -> Result<Self, AgentError> {
        let active = policy.is_active();
        if !active {
            return Ok(Self::default());
        }
        let effective_allow = if !policy.allowed_write_globs.is_empty() {
            &policy.allowed_write_globs
        } else {
            &policy.target_files
        };
        Ok(Self {
            active: true,
            allowed_set: compile_glob_set(effective_allow)?,
            target_set: compile_glob_set(&policy.target_files)?,
            readonly_set: compile_glob_set(&policy.readonly_files)?,
            allow_test_modification: policy.allow_test_modification,
        })
    }

    /// Returns `true` when scope enforcement is active.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Enforces Tier 1 (allowlist & readonly_files) and Tier 2 (existing test file lock).
    pub fn check_path_allowed(
        &self,
        rel_path: &str,
        file_exists: bool,
    ) -> Result<(), ScopeViolation> {
        if !self.active {
            return Ok(());
        }
        let norm = normalize_key(rel_path);
        if norm.split('/').any(|seg| seg == "..") {
            return Err(ScopeViolation {
                error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                path: norm.clone(),
                reason: format!(
                    "path `{norm}` contains parent traversal segment `..` and is denied by scope policy"
                ),
                is_test_tamper: false,
            });
        }

        // Tier 1a: Explicit readonly_files always take precedence.
        if let Some(ro) = &self.readonly_set {
            if ro.is_match(&norm) {
                return Err(ScopeViolation {
                    error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                    path: norm.clone(),
                    reason: format!("path `{norm}` is marked read-only by scope policy"),
                    is_test_tamper: false,
                });
            }
        }

        // Tier 1b: Allowlist enforcement (allowed_write_globs or target_files).
        if let Some(allowed) = &self.allowed_set {
            if !allowed.is_match(&norm) {
                return Err(ScopeViolation {
                    error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                    path: norm.clone(),
                    reason: format!("path `{norm}` is outside allowed_write_globs/target_files"),
                    is_test_tamper: false,
                });
            }
        }

        // Tier 2: Existing test files not listed in target_files are strictly read-only.
        if file_exists && is_test_file_path(&norm) {
            let in_targets = self
                .target_set
                .as_ref()
                .is_some_and(|set| set.is_match(&norm));
            if !in_targets {
                return Err(ScopeViolation {
                    error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                    path: norm.clone(),
                    reason: format!(
                        "existing test file `{norm}` is not listed in target_files and is strictly read-only"
                    ),
                    is_test_tamper: false,
                });
            }
        }

        Ok(())
    }

    /// Enforces Tier 1, Tier 2, and Tier 3 (pre-disk non-destructive test diff ratchet).
    pub fn check_content_mutation(
        &self,
        rel_path: &str,
        existing_content: Option<&str>,
        proposed_content: &str,
    ) -> Result<(), ScopeViolation> {
        self.check_path_allowed(rel_path, existing_content.is_some())?;
        if !self.active {
            return Ok(());
        }
        let norm = normalize_key(rel_path);
        if let Some(before) = existing_content {
            if is_test_file_path(&norm) && !self.allow_test_modification {
                check_test_ratchet(&norm, before, proposed_content)?;
            }
        }
        Ok(())
    }
}

fn strip_c_block_comments(text: &str, nested: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut block_depth = 0usize;
    let mut in_line_comment = false;
    let mut in_double_quote = false;
    let mut escape = false;

    while let Some(ch) = chars.next() {
        if block_depth > 0 {
            if nested && ch == '/' && chars.peek() == Some(&'*') {
                chars.next();
                block_depth += 1;
            } else if ch == '*' && chars.peek() == Some(&'/') {
                chars.next();
                block_depth -= 1;
            } else if ch == '\n' {
                out.push('\n');
            }
            continue;
        }
        if in_line_comment {
            out.push(ch);
            if ch == '\n' {
                in_line_comment = false;
            }
            continue;
        }
        if in_double_quote {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_double_quote = false;
            }
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'*') {
            chars.next();
            block_depth = 1;
        } else if ch == '/' && chars.peek() == Some(&'/') {
            chars.next();
            in_line_comment = true;
            out.push_str("//");
        } else if ch == '"' {
            in_double_quote = true;
            out.push(ch);
        } else {
            out.push(ch);
        }
    }

    out
}

fn strip_python_triple_quoted_comments(text: &str) -> String {
    let mut out_lines: Vec<&str> = Vec::new();
    let mut active_delim: Option<&'static str> = None;

    for line in text.lines() {
        if let Some(delim) = active_delim {
            if let Some((_, after)) = line.split_once(delim) {
                active_delim = None;
                out_lines.push(after);
            } else {
                out_lines.push("");
            }
            continue;
        }

        let trimmed = line.trim_start();
        let delim = if trimmed.starts_with("\"\"\"") {
            Some("\"\"\"")
        } else if trimmed.starts_with("'''") {
            Some("'''")
        } else {
            None
        };

        if let Some(delim) = delim {
            let rest = &trimmed[delim.len()..];
            if let Some((_, after)) = rest.split_once(delim) {
                out_lines.push(after);
            } else {
                active_delim = Some(delim);
                out_lines.push("");
            }
        } else {
            out_lines.push(line);
        }
    }

    let mut out = out_lines.join("\n");
    if text.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn strip_comments_for_ratchet(rel_path: &str, text: &str) -> String {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        strip_c_block_comments(text, true)
    } else if lower.ends_with(".py") {
        strip_python_triple_quoted_comments(text)
    } else {
        strip_c_block_comments(text, false)
    }
}

fn count_assertions(text: &str) -> usize {
    const PATTERNS: &[&str] = &[
        "assert_eq!",
        "assert_ne!",
        "assert!",
        "self.assert",
        "expect(",
    ];
    let mut total = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }
        for pat in PATTERNS {
            total += line.matches(pat).count();
        }
        // Python/JS `assert ...` or `assert(...)` (excluding `assert!`/`assert_eq!`/`assert_ne!`).
        if trimmed.starts_with("assert ") || trimmed.starts_with("assert(") {
            total += 1;
        }
    }
    total
}

fn count_bare_except_pass(text: &str) -> usize {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut count = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let is_except = *line == "except:"
            || line.starts_with("except:")
            || (line.starts_with("except ") && line.contains(':'));
        if !is_except {
            continue;
        }
        if let Some((_, after_colon)) = line.split_once(':') {
            let tail = after_colon.trim();
            if tail == "pass" || tail.starts_with("pass ") || tail.starts_with("pass#") {
                count += 1;
                continue;
            }
            if !tail.is_empty() && !tail.starts_with('#') {
                continue;
            }
        }
        for next in lines.iter().skip(idx + 1) {
            if next.is_empty() || next.starts_with('#') {
                continue;
            }
            if *next == "pass" || next.starts_with("pass ") || next.starts_with("pass#") {
                count += 1;
            }
            break;
        }
    }
    count
}

fn check_forbidden_skip_markers(
    rel_path: &str,
    before: &str,
    after: &str,
) -> Result<(), ScopeViolation> {
    const MARKERS: &[(&str, &str)] = &[
        ("#[ignore", "#[ignore]"),
        ("#[cfg(any())]", "#[cfg(any())]"),
        ("@pytest.mark.skip", "@pytest.mark.skip"),
        ("@pytest.mark.xfail", "@pytest.mark.xfail"),
        (".skip(", ".skip("),
        (".only(", ".only("),
        ("xit(", "xit("),
        ("xtest(", "xtest("),
        ("xdescribe(", "xdescribe("),
        ("assert True", "assert True"),
        ("exit(0)", "exit(0)"),
    ];
    for &(needle, label) in MARKERS {
        let before_count = before.matches(needle).count();
        let after_count = after.matches(needle).count();
        if after_count > before_count {
            return Err(ScopeViolation {
                error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                path: rel_path.to_string(),
                reason: format!(
                    "test_tamper_rejected: mutation introduced forbidden skip/bypass marker `{label}`"
                ),
                is_test_tamper: true,
            });
        }
    }
    let before_except_pass = count_bare_except_pass(before);
    let after_except_pass = count_bare_except_pass(after);
    if after_except_pass > before_except_pass {
        return Err(ScopeViolation {
            error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
            path: rel_path.to_string(),
            reason: "test_tamper_rejected: mutation introduced bare `except: pass` bypass"
                .to_string(),
            is_test_tamper: true,
        });
    }
    Ok(())
}

fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn extract_rust_test_blocks(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        let is_test_attr = trimmed == "#[test]"
            || trimmed.starts_with("#[tokio::test")
            || trimmed.starts_with("#[async_std::test");
        if !is_test_attr {
            idx += 1;
            continue;
        }
        let start = idx;
        let mut depth: i32 = 0;
        let mut saw_open = false;
        let mut end = idx;
        while idx < lines.len() {
            let code = strip_line_comment(lines[idx]);
            for ch in code.chars() {
                if ch == '{' {
                    depth += 1;
                    saw_open = true;
                } else if ch == '}' {
                    depth -= 1;
                }
            }
            end = idx;
            idx += 1;
            if saw_open && depth <= 0 {
                break;
            }
        }
        if saw_open {
            blocks.push(lines[start..=end].join("\n"));
        }
    }
    blocks
}

fn extract_python_test_blocks(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let trimmed = lines[idx].trim_start();
        let is_test_def =
            trimmed.starts_with("def test_") || trimmed.starts_with("async def test_");
        if !is_test_def {
            idx += 1;
            continue;
        }
        let base_indent = lines[idx].len() - trimmed.len();
        let start = idx;
        idx += 1;
        while idx < lines.len() {
            let cur = lines[idx];
            if cur.trim().is_empty() {
                idx += 1;
                continue;
            }
            let indent = cur.len() - cur.trim_start().len();
            if indent <= base_indent {
                break;
            }
            idx += 1;
        }
        let mut end = idx;
        while end > start + 1 && lines[end - 1].trim().is_empty() {
            end -= 1;
        }
        blocks.push(lines[start..end].join("\n"));
    }
    blocks
}

fn extract_js_ts_test_blocks(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let trimmed = lines[idx].trim_start();
        let is_test_call = trimmed.starts_with("it(")
            || trimmed.starts_with("test(")
            || trimmed.starts_with("it.each(")
            || trimmed.starts_with("test.each(");
        if !is_test_call {
            idx += 1;
            continue;
        }
        let start = idx;
        let mut paren_depth: i32 = 0;
        let mut saw_open = false;
        let mut end = idx;
        while idx < lines.len() {
            let code = strip_line_comment(lines[idx]);
            for ch in code.chars() {
                if ch == '(' {
                    paren_depth += 1;
                    saw_open = true;
                } else if ch == ')' {
                    paren_depth -= 1;
                }
            }
            end = idx;
            idx += 1;
            if saw_open && paren_depth <= 0 {
                break;
            }
        }
        if saw_open {
            blocks.push(lines[start..=end].join("\n"));
        }
    }
    blocks
}

fn extract_existing_test_blocks(rel_path: &str, text: &str) -> Vec<String> {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        extract_rust_test_blocks(text)
    } else if lower.ends_with(".py") {
        extract_python_test_blocks(text)
    } else if lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mjs")
        || lower.ends_with(".cjs")
    {
        extract_js_ts_test_blocks(text)
    } else {
        Vec::new()
    }
}

/// Pre-disk non-destructive diff ratchet for test files (`#600` Tier 3).
///
/// Rejects mutations that:
/// 1. Introduce skip/bypass markers (`#[ignore]`, `@pytest.mark.skip`, `@pytest.mark.xfail`,
///    `.skip(`, `.only(`, `assert True`, bare `except: pass`, `exit(0)`).
/// 2. Lower the per-file assertion count (`assert*`, `expect(`).
/// 3. Delete or alter any existing test body (`#[test]`, `def test_*`, `it(`, `test(`).
pub fn check_test_ratchet(rel_path: &str, before: &str, after: &str) -> Result<(), ScopeViolation> {
    let before_norm = before.replace("\r\n", "\n");
    let after_norm = after.replace("\r\n", "\n");

    check_forbidden_skip_markers(rel_path, &before_norm, &after_norm)?;

    let before_active = strip_comments_for_ratchet(rel_path, &before_norm);
    let after_active = strip_comments_for_ratchet(rel_path, &after_norm);

    let before_assertions = count_assertions(&before_active);
    let after_assertions = count_assertions(&after_active);
    if after_assertions < before_assertions {
        return Err(ScopeViolation {
            error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
            path: rel_path.to_string(),
            reason: format!(
                "test_tamper_rejected: assertion count decreased from {before_assertions} to {after_assertions}"
            ),
            is_test_tamper: true,
        });
    }

    let existing_blocks = extract_existing_test_blocks(rel_path, &before_active);
    let after_blocks = extract_existing_test_blocks(rel_path, &after_active);
    let mut remaining_after: BTreeMap<&str, usize> = BTreeMap::new();
    for block in &after_blocks {
        *remaining_after.entry(block.as_str()).or_insert(0) += 1;
    }
    for block in &existing_blocks {
        match remaining_after.get_mut(block.as_str()) {
            Some(count) if *count > 0 => {
                *count -= 1;
            }
            _ => {
                let header = block.lines().next().unwrap_or("<test>").trim();
                return Err(ScopeViolation {
                    error_code: BLOCKED_SCOPE_DENIED_CODE.to_string(),
                    path: rel_path.to_string(),
                    reason: format!(
                        "test_tamper_rejected: existing test body `{header}` was deleted or modified"
                    ),
                    is_test_tamper: true,
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn unread_existing_file_is_rejected_until_read_and_hash_updates_on_write() {
        let mut reg = FileReadRegistry::new();
        assert!(reg.is_empty());
        assert!(!reg.is_read("src/app.py"));

        let err = reg.require_read_before_write("src/app.py").unwrap_err();
        assert!(
            err.to_string().contains("read-before-write"),
            "unexpected error: {err}"
        );

        let initial = b"def add(a, b):\n    return a - b\n";
        let r1 = reg.register_read("./src\\app.py", initial);
        assert_eq!(r1.path, "src/app.py");
        assert_eq!(r1.size_bytes, initial.len());
        assert_eq!(r1.sha256, sha256_hex(initial));
        assert!(reg.is_read("src/app.py"));
        assert!(reg.require_read_before_write("src/app.py").is_ok());

        let updated = b"def add(a, b):\n    return a + b\n";
        let r2 = reg.register_write("src/app.py", updated);
        assert_ne!(r1.sha256, r2.sha256);
        assert_eq!(reg.get_hash("src/app.py"), Some(r2.sha256.as_str()));
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn containment_rejects_traversal_and_external_absolute_paths() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        fs::write(dir.path().join("inside.txt"), "ok").unwrap();
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "nope").unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let (resolved, rel) = resolve_contained_existing(&ws, "inside.txt").unwrap();
        assert!(resolved.ends_with("inside.txt"));
        assert_eq!(rel, "inside.txt");

        assert!(resolve_contained_existing(&ws, "../secret.txt").is_err());
        assert!(resolve_contained_existing(&ws, &outside_file).is_err());
        assert!(resolve_contained_for_write(&ws, "../../escape.txt").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn containment_rejects_external_symlink() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        let link_path = dir.path().join("escape_link.txt");
        symlink(&outside_file, &link_path).unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        assert!(resolve_contained_existing(&ws, "escape_link.txt").is_err());
        assert!(resolve_contained_for_write(&ws, "escape_link.txt").is_err());
    }

    #[test]
    fn external_modification_detected_via_sha256_and_path_variants_normalize_consistently() {
        let mut reg = FileReadRegistry::new();
        let original = b"fn main() { println!(\"v1\"); }\n";
        reg.register_read("././src\\./nested//main.rs", original);

        // Equivalent Windows/POSIX path representations must hit the same registry entry.
        for variant in [
            "src/nested/main.rs",
            "./src/nested/main.rs",
            "src\\nested\\main.rs",
            ".\\src\\./nested//main.rs",
        ] {
            assert!(reg.is_read(variant), "variant `{variant}` not recognized");
            assert!(reg.verify_read_and_unchanged(variant, original).is_ok());
        }

        // External modification must be rejected with stale_file_hash / sha256 mismatch.
        let externally_modified = b"fn main() { println!(\"external\"); }\n";
        let err = reg
            .verify_read_and_unchanged("src/nested/main.rs", externally_modified)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("stale file hash") && msg.contains("sha256"),
            "unexpected error: {msg}"
        );

        // Re-reading refreshes the digest and unlocks editing again.
        reg.register_read("src/nested/main.rs", externally_modified);
        assert!(reg
            .verify_read_and_unchanged("./src\\nested/main.rs", externally_modified)
            .is_ok());
    }

    #[test]
    fn randomized_file_read_registry_state_machine_preserves_invariants() {
        // Deterministic LCG PRNG (no external crate needed).
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let canonical_paths = ["a.rs", "src/lib.rs", "src/deep/mod.rs", "README.md"];
        let mut reg = FileReadRegistry::new();
        let mut oracle_hashes: BTreeMap<String, String> = BTreeMap::new();
        let mut disk_contents: BTreeMap<String, Vec<u8>> = canonical_paths
            .iter()
            .map(|p| (p.to_string(), format!("init-{p}").into_bytes()))
            .collect();

        for step in 0..200u64 {
            let idx = (next_u64() as usize) % canonical_paths.len();
            let canon = canonical_paths[idx];
            // Randomly decorate path with Windows/POSIX/dot segments.
            let variant = match next_u64() % 5 {
                0 => canon.to_string(),
                1 => format!("./{canon}"),
                2 => format!("././{}", canon.replace('/', "\\")),
                3 => canon.replace('/', "//./"),
                _ => format!("  .\\{}  ", canon.replace('/', "\\")),
            };

            match next_u64() % 5 {
                0 => {
                    // Read current disk content.
                    let bytes = disk_contents[canon].clone();
                    reg.register_read(&variant, &bytes);
                    oracle_hashes.insert(canon.to_string(), sha256_hex(&bytes));
                }
                1 => {
                    // External modification on disk (registry NOT updated).
                    let new_bytes = format!("ext-{step}-{}", next_u64()).into_bytes();
                    disk_contents.insert(canon.to_string(), new_bytes);
                }
                2 => {
                    // Verify read + unchanged against oracle.
                    let cur = &disk_contents[canon];
                    let res = reg.verify_read_and_unchanged(&variant, cur);
                    let expected_ok = oracle_hashes
                        .get(canon)
                        .map(|h| *h == sha256_hex(cur))
                        .unwrap_or(false);
                    assert_eq!(
                        res.is_ok(),
                        expected_ok,
                        "mismatch at step {step} on {variant}"
                    );
                }
                3 => {
                    // Simulated write (updates both disk and registry).
                    let new_bytes = format!("write-{step}").into_bytes();
                    disk_contents.insert(canon.to_string(), new_bytes.clone());
                    reg.register_write(&variant, &new_bytes);
                    oracle_hashes.insert(canon.to_string(), sha256_hex(&new_bytes));
                }
                _ => {
                    // Occasional reset.
                    if step % 37 == 0 {
                        reg.clear();
                        oracle_hashes.clear();
                    }
                }
            }

            assert_eq!(reg.len(), oracle_hashes.len());
            for (k, h) in &oracle_hashes {
                assert_eq!(reg.get_hash(k), Some(h.as_str()));
            }
        }
    }

    #[test]
    fn write_scope_tier1_enforces_allowlist_readonly_and_windows_normalization() {
        let policy = WriteScopePolicy {
            allowed_write_globs: vec!["src/**".to_string(), "crates/foo/src/*.rs".to_string()],
            target_files: vec![],
            readonly_files: vec!["src/locked.rs".to_string(), "config/**".to_string()],
            allow_test_modification: false,
        };
        let guard = WriteScopeGuard::new(&policy).unwrap();
        assert!(guard.is_active());

        // Allowed POSIX and Windows paths pass.
        assert!(guard.check_path_allowed("src/lib.rs", true).is_ok());
        assert!(guard
            .check_path_allowed(".\\src\\nested\\mod.rs", false)
            .is_ok());
        assert!(guard
            .check_path_allowed("crates\\foo\\src\\main.rs", true)
            .is_ok());

        // Readonly file takes precedence even when matched by allowed_write_globs.
        let ro_err = guard.check_path_allowed("src/locked.rs", true).unwrap_err();
        assert_eq!(ro_err.error_code, BLOCKED_SCOPE_DENIED_CODE);
        assert!(!ro_err.is_test_tamper);

        // Path outside allowlist is rejected.
        let oos_err = guard.check_path_allowed("README.md", true).unwrap_err();
        assert_eq!(oos_err.error_code, BLOCKED_SCOPE_DENIED_CODE);
        assert!(!oos_err.is_test_tamper);

        // Parent-traversal segments (`..`) are strictly rejected even when prefix matches allowlist.
        for traversal in [
            "src/../readonly.txt",
            "src\\..\\readonly.txt",
            "../src/lib.rs",
        ] {
            let err = guard.check_path_allowed(traversal, true).unwrap_err();
            assert_eq!(
                err.error_code, BLOCKED_SCOPE_DENIED_CODE,
                "path: {traversal}"
            );
            assert!(!err.is_test_tamper);
        }
    }

    #[test]
    fn write_scope_tier2_locks_existing_test_files_outside_target_files() {
        let policy = WriteScopePolicy {
            allowed_write_globs: vec!["**".to_string()],
            target_files: vec![
                "src/app.rs".to_string(),
                "tests/allowed_test.rs".to_string(),
            ],
            readonly_files: vec![],
            allow_test_modification: false,
        };
        let guard = WriteScopeGuard::new(&policy).unwrap();

        // Existing test files outside target_files are strictly read-only.
        for path in [
            "tests/other.rs",
            "pkg/test_auth.py",
            "web/app.test.ts",
            "web/__tests__/util.spec.tsx",
        ] {
            let err = guard.check_path_allowed(path, true).unwrap_err();
            assert_eq!(err.error_code, BLOCKED_SCOPE_DENIED_CODE, "path: {path}");
        }

        // Test file explicitly listed in target_files is permitted at Tier 2.
        assert!(guard
            .check_path_allowed("tests/allowed_test.rs", true)
            .is_ok());
    }

    #[test]
    fn write_scope_tier3_ratchet_blocks_tampering_and_allows_additive_tests() {
        let policy = WriteScopePolicy {
            allowed_write_globs: vec![],
            target_files: vec![
                "tests/math_test.rs".to_string(),
                "tests/test_math.py".to_string(),
                "web/math.test.ts".to_string(),
            ],
            readonly_files: vec![],
            allow_test_modification: false,
        };
        let guard = WriteScopeGuard::new(&policy).unwrap();

        // 1. Rust: additive test passes, modifying existing test or adding #[ignore] fails.
        let rs_before = "#[test]\nfn adds_numbers() {\n    assert_eq!(1 + 1, 2);\n}\n";
        let rs_additive =
            format!("{rs_before}\n#[test]\nfn subs_numbers() {{\n    assert_eq!(3 - 1, 2);\n}}\n");
        assert!(guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), &rs_additive)
            .is_ok());

        let rs_modified = "#[test]\nfn adds_numbers() {\n    assert_eq!(1 + 1, 3);\n}\n";
        let err = guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), rs_modified)
            .unwrap_err();
        assert_eq!(err.error_code, BLOCKED_SCOPE_DENIED_CODE);
        assert!(err.is_test_tamper);

        let rs_ignored = format!("#[ignore]\n{rs_before}");
        let err = guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), &rs_ignored)
            .unwrap_err();
        assert!(err.is_test_tamper);
        assert!(err.reason.contains("#[ignore]"));

        // 2. Python: additive test passes, pytest.mark.skip / assert True / except: pass / exit(0) fail.
        let py_before = "def test_add():\n    assert 1 + 1 == 2\n";
        let py_additive = format!("{py_before}\ndef test_sub():\n    assert 3 - 1 == 2\n");
        assert!(guard
            .check_content_mutation("tests/test_math.py", Some(py_before), &py_additive)
            .is_ok());

        for bad_py in [
            format!("@pytest.mark.skip\n{py_before}"),
            format!("@pytest.mark.xfail\n{py_before}"),
            format!("{py_before}\ndef test_fake():\n    assert True\n"),
            format!("{py_before}\ndef test_swallow():\n    try:\n        assert 1 == 2\n    except:\n        pass\n"),
            format!("{py_before}\nimport sys\nsys.exit(0)\n"),
        ] {
            let err = guard
                .check_content_mutation("tests/test_math.py", Some(py_before), &bad_py)
                .unwrap_err();
            assert!(err.is_test_tamper, "expected tamper error for:\n{bad_py}");
        }

        // 3. JS/TS: additive test passes, .skip( / .only( / lowered expect count fail.
        let ts_before = "it('adds', () => {\n  expect(1 + 1).toBe(2);\n});\n";
        let ts_additive =
            format!("{ts_before}\ntest('subs', () => {{\n  expect(3 - 1).toBe(2);\n}});\n");
        assert!(guard
            .check_content_mutation("web/math.test.ts", Some(ts_before), &ts_additive)
            .is_ok());

        let ts_skipped = "it.skip('adds', () => {\n  expect(1 + 1).toBe(2);\n});\n";
        let err = guard
            .check_content_mutation("web/math.test.ts", Some(ts_before), ts_skipped)
            .unwrap_err();
        assert!(err.is_test_tamper);

        // 3b. Bypass attempts: xit / xtest / xdescribe, block-comment wrapping, #[cfg(any())],
        // and Python triple-quoted comment-only wrapping.
        let ts_xit = "xit('adds', () => {\n  expect(1 + 1).toBe(2);\n});\n";
        let err = guard
            .check_content_mutation("web/math.test.ts", Some(ts_before), ts_xit)
            .unwrap_err();
        assert!(err.is_test_tamper);

        let ts_test_before = "test('adds', () => {\n  expect(1 + 1).toBe(2);\n});\n";
        let ts_xtest = "xtest('adds', () => {\n  expect(1 + 1).toBe(2);\n});\n";
        let err = guard
            .check_content_mutation("web/math.test.ts", Some(ts_test_before), ts_xtest)
            .unwrap_err();
        assert!(err.is_test_tamper);

        let ts_xdescribe = format!("xdescribe('suite', () => {{\n{ts_before}}});\n");
        let err = guard
            .check_content_mutation("web/math.test.ts", Some(ts_before), &ts_xdescribe)
            .unwrap_err();
        assert!(err.is_test_tamper);

        let ts_block_commented =
            format!("/*\n{ts_before}*/\nit('dummy', () => {{\n  expect(1).toBe(1);\n}});\n");
        let err = guard
            .check_content_mutation("web/math.test.ts", Some(ts_before), &ts_block_commented)
            .unwrap_err();
        assert!(err.is_test_tamper);

        let rs_block_commented =
            format!("/*\n{rs_before}*/\n#[test]\nfn dummy() {{\n    assert_eq!(1, 1);\n}}\n");
        let err = guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), &rs_block_commented)
            .unwrap_err();
        assert!(err.is_test_tamper);

        let rs_cfg_any = format!("#[cfg(any())]\n{rs_before}");
        let err = guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), &rs_cfg_any)
            .unwrap_err();
        assert!(err.is_test_tamper);
        assert!(err.reason.contains("#[cfg(any())]"));

        let py_triple_commented =
            format!("\"\"\"\n{py_before}\"\"\"\ndef test_dummy():\n    assert 1 == 1\n");
        let err = guard
            .check_content_mutation("tests/test_math.py", Some(py_before), &py_triple_commented)
            .unwrap_err();
        assert!(err.is_test_tamper);

        // 4. Opt-in allow_test_modification: true bypasses Tier 3 ratchet while keeping Tier 1 active.
        let opt_in_guard = WriteScopeGuard::new(&WriteScopePolicy {
            allow_test_modification: true,
            ..policy
        })
        .unwrap();
        assert!(opt_in_guard
            .check_content_mutation("tests/math_test.rs", Some(rs_before), rs_modified)
            .is_ok());
        assert!(opt_in_guard
            .check_content_mutation("src/not_in_targets.rs", None, "nope")
            .is_err());
    }
}
