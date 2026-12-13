//! Native cross-platform glob matcher with deterministic POSIX relative paths.

use globset::GlobBuilder;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

/// Input parameters for [`glob_files`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobRequest {
    /// Glob pattern matched against workspace-relative POSIX paths (e.g. `**/*.rs`).
    pub pattern: String,
    /// Optional subdirectory inside the workspace to restrict the walk.
    pub base_dir: Option<String>,
    /// Optional cap on returned matches.
    pub max_results: Option<usize>,
}

/// Output returned by [`glob_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobResult {
    /// Deterministically sorted matching workspace-relative POSIX paths (`/` separators).
    pub matches: Vec<String>,
    /// `true` when results were truncated by `max_results`.
    pub truncated: bool,
}

/// Finds files matching `req.pattern` inside `workspace`.
///
/// Skips symlinks whose canonical target escapes the workspace root.
pub fn glob_files(workspace: &WorkspaceRoot, req: &GlobRequest) -> Result<GlobResult, ToolError> {
    if req.pattern.trim().is_empty() {
        return Err(ToolError::InvalidPattern {
            pattern: req.pattern.clone(),
            reason: "glob pattern must not be empty".to_string(),
        });
    }

    let matcher = GlobBuilder::new(&req.pattern)
        .literal_separator(false)
        .build()
        .map_err(|err| ToolError::InvalidPattern {
            pattern: req.pattern.clone(),
            reason: err.to_string(),
        })?
        .compile_matcher();

    let walk_root = match &req.base_dir {
        Some(dir) if !dir.is_empty() => workspace.resolve_existing(dir)?,
        _ => workspace.root().to_path_buf(),
    };

    let mut matches = Vec::new();
    for entry in WalkDir::new(&walk_root).follow_links(false) {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if path == workspace.root() {
            continue;
        }

        // Validate symlinks against workspace containment; skip any that escape or dangle.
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
        if matcher.is_match(&rel) {
            matches.push(rel);
        }
    }

    matches.sort();
    matches.dedup();

    let truncated = if let Some(limit) = req.max_results {
        if matches.len() > limit {
            matches.truncate(limit);
            true
        } else {
            false
        }
    } else {
        false
    };

    Ok(GlobResult { matches, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn glob_returns_sorted_posix_paths() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src/nested")).unwrap();
        fs::write(dir.path().join("src/b.rs"), "").unwrap();
        fs::write(dir.path().join("src/a.rs"), "").unwrap();
        fs::write(dir.path().join("src/nested/c.rs"), "").unwrap();
        fs::write(dir.path().join("README.md"), "").unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let res = glob_files(
            &ws,
            &GlobRequest {
                pattern: "**/*.rs".to_string(),
                base_dir: None,
                max_results: None,
            },
        )
        .unwrap();

        assert!(!res.truncated);
        assert_eq!(res.matches, vec!["src/a.rs", "src/b.rs", "src/nested/c.rs"]);
    }

    #[cfg(unix)]
    #[test]
    fn glob_skips_escaping_symlinks() {
        use std::os::unix::fs::symlink;

        let outer = TempDir::new().unwrap();
        let ws_dir = outer.path().join("ws");
        let outside = outer.path().join("outside");
        fs::create_dir_all(&ws_dir).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(ws_dir.join("inside.rs"), "").unwrap();
        fs::write(outside.join("secret.rs"), "").unwrap();
        symlink(outside.join("secret.rs"), ws_dir.join("escaped.rs")).unwrap();

        let ws = WorkspaceRoot::new(&ws_dir).unwrap();
        let res = glob_files(
            &ws,
            &GlobRequest {
                pattern: "**/*.rs".to_string(),
                base_dir: None,
                max_results: None,
            },
        )
        .unwrap();

        assert_eq!(res.matches, vec!["inside.rs"]);
    }

    #[cfg(unix)]
    #[test]
    fn glob_skips_dangling_symlinks_and_symlink_loops() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("good.rs"), "").unwrap();
        symlink(
            dir.path().join("missing.rs"),
            dir.path().join("dangling.rs"),
        )
        .unwrap();
        symlink("loop_b.rs", dir.path().join("loop_a.rs")).unwrap();
        symlink("loop_a.rs", dir.path().join("loop_b.rs")).unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let res = glob_files(
            &ws,
            &GlobRequest {
                pattern: "**/*.rs".to_string(),
                base_dir: None,
                max_results: None,
            },
        )
        .unwrap();
        assert_eq!(res.matches, vec!["good.rs"]);
    }
}
