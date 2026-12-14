//! Native cross-platform regex content search (`ripgrep`-style) without shell binaries.

use std::fs;

use globset::GlobBuilder;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

/// Input parameters for [`grep_files`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepRequest {
    /// Regular expression to search for.
    pub pattern: String,
    /// Optional glob filter applied to workspace-relative POSIX paths (e.g. `**/*.rs`).
    pub glob: Option<String>,
    /// Optional subdirectory inside the workspace to restrict the search.
    pub base_dir: Option<String>,
    /// Optional maximum number of matching lines to return.
    pub max_matches: Option<usize>,
    /// Case-insensitive regex matching.
    #[serde(default)]
    pub case_insensitive: bool,
}

/// A single matching line returned by [`grep_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepMatch {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// 1-based line number of the match.
    pub line_number: usize,
    /// Matched line text (without trailing `\r` or `\n`).
    pub line: String,
}

/// Output returned by [`grep_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepResult {
    /// Matching lines in deterministic path + line order.
    pub matches: Vec<GrepMatch>,
    /// `true` when additional matches were omitted due to `max_matches`.
    pub truncated: bool,
}

/// Searches UTF-8 files in `workspace` for lines matching `req.pattern`.
///
/// Skips binary/non-UTF-8 files and symlinks pointing outside the workspace root.
pub fn grep_files(workspace: &WorkspaceRoot, req: &GrepRequest) -> Result<GrepResult, ToolError> {
    if req.pattern.is_empty() {
        return Err(ToolError::InvalidPattern {
            pattern: req.pattern.clone(),
            reason: "regex pattern must not be empty".to_string(),
        });
    }

    let regex = RegexBuilder::new(&req.pattern)
        .case_insensitive(req.case_insensitive)
        .build()
        .map_err(|err| ToolError::InvalidPattern {
            pattern: req.pattern.clone(),
            reason: err.to_string(),
        })?;

    let glob_matcher = match &req.glob {
        Some(pattern) if !pattern.is_empty() => Some(
            GlobBuilder::new(pattern)
                .literal_separator(false)
                .build()
                .map_err(|err| ToolError::InvalidPattern {
                    pattern: pattern.clone(),
                    reason: err.to_string(),
                })?
                .compile_matcher(),
        ),
        _ => None,
    };

    let walk_root = match &req.base_dir {
        Some(dir) if !dir.is_empty() => workspace.resolve_existing(dir)?,
        _ => workspace.root().to_path_buf(),
    };

    // Collect candidate files first and sort deterministically by POSIX relative path.
    let mut files = Vec::new();
    for entry in WalkDir::new(&walk_root).follow_links(false) {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if entry.file_type().is_symlink() {
            match workspace.resolve_existing(path) {
                Ok(target) if target.is_file() => {}
                _ => continue,
            }
        } else if !entry.file_type().is_file() {
            continue;
        }

        let Ok(rel) = workspace.to_relative_posix(path) else {
            continue;
        };
        if let Some(matcher) = &glob_matcher {
            if !matcher.is_match(&rel) {
                continue;
            }
        }
        files.push((rel, path.to_path_buf()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let max_matches = req.max_matches.unwrap_or(usize::MAX);
    let mut matches = Vec::new();
    let mut truncated = false;

    'outer: for (rel, abs_path) in files {
        let Ok(bytes) = fs::read(&abs_path) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };

        for (idx, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                if matches.len() >= max_matches {
                    truncated = true;
                    break 'outer;
                }
                matches.push(GrepMatch {
                    path: rel.clone(),
                    line_number: idx + 1,
                    line: line.to_string(),
                });
            }
        }
    }

    Ok(GrepResult { matches, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn grep_finds_matches_with_glob_and_cap() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/a.rs"), "fn alpha() {}\nfn beta() {}\n").unwrap();
        fs::write(dir.path().join("src/b.rs"), "fn alpha_two() {}\n").unwrap();
        fs::write(dir.path().join("notes.txt"), "fn alpha_ignored() {}\n").unwrap();
        fs::write(dir.path().join("src/bin.rs"), [0x00, 0xff, b'a']).unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let res = grep_files(
            &ws,
            &GrepRequest {
                pattern: r"fn alpha\w*".to_string(),
                glob: Some("**/*.rs".to_string()),
                base_dir: None,
                max_matches: Some(1),
                case_insensitive: false,
            },
        )
        .unwrap();

        assert!(res.truncated);
        assert_eq!(res.matches.len(), 1);
        assert_eq!(res.matches[0].path, "src/a.rs");
        assert_eq!(res.matches[0].line_number, 1);
    }

    #[test]
    fn grep_rejects_invalid_regex() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let err = grep_files(
            &ws,
            &GrepRequest {
                pattern: "[unclosed".to_string(),
                glob: None,
                base_dir: None,
                max_matches: None,
                case_insensitive: false,
            },
        )
        .unwrap_err();
        assert!(matches!(err, ToolError::InvalidPattern { .. }));
    }

    #[test]
    fn grep_handles_non_nul_invalid_utf8_huge_line_and_zero_cap() {
        let dir = TempDir::new().unwrap();
        let huge = format!("{}needle{}", "a".repeat(64 * 1024), "b".repeat(64 * 1024));
        fs::write(dir.path().join("huge.txt"), huge).unwrap();
        fs::write(dir.path().join("bad_utf8.txt"), [0xe2, 0x28, 0xa1]).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = grep_files(
            &ws,
            &GrepRequest {
                pattern: "needle".to_string(),
                glob: None,
                base_dir: None,
                max_matches: None,
                case_insensitive: false,
            },
        )
        .unwrap();
        assert!(!res.truncated);
        assert_eq!(res.matches.len(), 1);
        assert_eq!(res.matches[0].path, "huge.txt");

        let zero = grep_files(
            &ws,
            &GrepRequest {
                pattern: "needle".to_string(),
                glob: None,
                base_dir: None,
                max_matches: Some(0),
                case_insensitive: false,
            },
        )
        .unwrap();
        assert!(zero.truncated);
        assert!(zero.matches.is_empty());
    }
}
