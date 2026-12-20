//! Native cross-platform workspace-contained atomic file writer.

use std::fmt::Write as _;
use std::fs;
use std::io::Write;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

fn default_create_dirs() -> bool {
    true
}

/// Input parameters for [`write_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteRequest {
    /// Workspace-relative (or workspace-contained) path to create or overwrite.
    pub path: String,
    /// Full UTF-8 file content to write.
    pub content: String,
    /// Create missing intermediate parent directories inside the workspace root (default `true`).
    #[serde(default = "default_create_dirs")]
    pub create_dirs: bool,
}

/// Output returned by [`write_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteResult {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// Number of UTF-8 bytes written.
    pub bytes_written: usize,
    /// Lowercase hex SHA-256 digest of the written content.
    pub sha256: String,
    /// `true` if a new file was created; `false` if an existing file was overwritten.
    pub created: bool,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Atomically creates or overwrites a UTF-8 file inside `workspace`.
///
/// Validates nearest existing ancestor containment via [`WorkspaceRoot::resolve_for_write`],
/// rejects parent traversal (`..`) and escaped symlinks, optionally creates missing parent
/// directories inside the workspace root, writes via temp file + rename, and returns the
/// normalized POSIX relative path, byte count, and SHA-256 digest.
pub fn write_file(workspace: &WorkspaceRoot, req: &WriteRequest) -> Result<WriteResult, ToolError> {
    let resolved = workspace.resolve_for_write(&req.path)?;

    let existing_meta = match fs::symlink_metadata(&resolved) {
        Ok(meta) => {
            if meta.is_dir() {
                return Err(ToolError::InvalidPath {
                    path: req.path.clone(),
                    reason: "write target is a directory".to_string(),
                });
            }
            Some(meta)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(ToolError::Io(err)),
    };

    let parent = resolved.parent().ok_or_else(|| ToolError::InvalidPath {
        path: req.path.clone(),
        reason: "write target has no parent directory".to_string(),
    })?;

    if !parent.exists() {
        if req.create_dirs {
            fs::create_dir_all(parent)?;
        } else {
            return Err(ToolError::NotFound(parent.display().to_string()));
        }
    }

    // Re-verify parent containment after directory creation.
    let canonical_parent = workspace.resolve_existing(parent)?;
    if !canonical_parent.is_dir() {
        return Err(ToolError::InvalidPath {
            path: req.path.clone(),
            reason: "parent path is not a directory".to_string(),
        });
    }

    let bytes = req.content.as_bytes();
    let digest = sha256_hex(bytes);

    let mut temp = NamedTempFile::new_in(&canonical_parent)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;

    if let Some(meta) = &existing_meta {
        fs::set_permissions(temp.path(), meta.permissions())?;
    }

    temp.persist(&resolved)
        .map_err(|err| ToolError::Io(err.error))?;

    let rel_path = workspace.to_relative_posix(&resolved)?;
    Ok(WriteResult {
        path: rel_path,
        bytes_written: bytes.len(),
        sha256: digest,
        created: existing_meta.is_none(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn creates_nested_file_atomically_and_returns_sha256() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let content = "pub fn answer() -> i32 { 42 }\n";
        let res = write_file(
            &ws,
            &WriteRequest {
                path: "src/new_module/helper.rs".to_string(),
                content: content.to_string(),
                create_dirs: true,
            },
        )
        .unwrap();

        assert_eq!(res.path, "src/new_module/helper.rs");
        assert_eq!(res.bytes_written, content.len());
        assert_eq!(res.sha256, sha256_hex(content.as_bytes()));
        assert!(res.created);
        assert_eq!(
            fs::read_to_string(dir.path().join("src/new_module/helper.rs")).unwrap(),
            content
        );
    }

    #[test]
    fn overwrites_existing_file_and_reports_created_false() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let first = write_file(
            &ws,
            &WriteRequest {
                path: "notes.txt".to_string(),
                content: "v1".to_string(),
                create_dirs: true,
            },
        )
        .unwrap();
        assert!(first.created);

        let second = write_file(
            &ws,
            &WriteRequest {
                path: "notes.txt".to_string(),
                content: "version 2".to_string(),
                create_dirs: true,
            },
        )
        .unwrap();
        assert!(!second.created);
        assert_eq!(second.bytes_written, 9);
        assert_ne!(first.sha256, second.sha256);
        assert_eq!(
            fs::read_to_string(dir.path().join("notes.txt")).unwrap(),
            "version 2"
        );
    }

    #[test]
    fn rejects_parent_traversal_and_external_absolute_paths() {
        let outer = TempDir::new().unwrap();
        let ws_dir = outer.path().join("ws");
        fs::create_dir_all(&ws_dir).unwrap();
        let ws = WorkspaceRoot::new(&ws_dir).unwrap();

        let err_rel = write_file(
            &ws,
            &WriteRequest {
                path: "../escape.txt".to_string(),
                content: "bad".to_string(),
                create_dirs: true,
            },
        )
        .unwrap_err();
        assert!(matches!(err_rel, ToolError::PathContainment { .. }));
        assert!(!outer.path().join("escape.txt").exists());

        let external = outer.path().join("abs_escape.txt");
        let err_abs = write_file(
            &ws,
            &WriteRequest {
                path: external.display().to_string(),
                content: "bad".to_string(),
                create_dirs: true,
            },
        )
        .unwrap_err();
        assert!(matches!(err_abs, ToolError::PathContainment { .. }));
        assert!(!external.exists());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_write_through_escaped_symlink() {
        use std::os::unix::fs::symlink;

        let outer = TempDir::new().unwrap();
        let ws_dir = outer.path().join("ws");
        let outside_dir = outer.path().join("outside");
        fs::create_dir_all(&ws_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        symlink(&outside_dir, ws_dir.join("escape_link")).unwrap();

        let ws = WorkspaceRoot::new(&ws_dir).unwrap();
        let err = write_file(
            &ws,
            &WriteRequest {
                path: "escape_link/nested/pwn.txt".to_string(),
                content: "bad".to_string(),
                create_dirs: true,
            },
        )
        .unwrap_err();
        assert!(matches!(err, ToolError::PathContainment { .. }));
        assert!(!outside_dir.join("nested").exists());
    }

    #[test]
    fn rejects_directory_target_and_missing_parent_when_create_dirs_false() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("sub")).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let err_dir = write_file(
            &ws,
            &WriteRequest {
                path: "sub".to_string(),
                content: "x".to_string(),
                create_dirs: true,
            },
        )
        .unwrap_err();
        assert!(matches!(err_dir, ToolError::InvalidPath { .. }));

        let err_no_create = write_file(
            &ws,
            &WriteRequest {
                path: "missing/file.txt".to_string(),
                content: "x".to_string(),
                create_dirs: false,
            },
        )
        .unwrap_err();
        assert!(matches!(err_no_create, ToolError::NotFound(_)));
    }
}
