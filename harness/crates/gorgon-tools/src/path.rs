//! Cross-platform workspace-root path containment and symlink-escape protection.

use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::error::ToolError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerbatimPrefix<'a> {
    Unc(&'a [u8]),
    Verbatim(&'a [u8]),
    None(&'a [u8]),
}

fn has_byte_prefix(bytes: &[u8], prefix: &[u8]) -> bool {
    if bytes.len() < prefix.len() {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if bytes[i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn strip_verbatim_prefix_bytes(bytes: &[u8]) -> VerbatimPrefix<'_> {
    const UNC_PREFIX: &[u8] = br"\\?\UNC\";
    const VERBATIM_PREFIX: &[u8] = br"\\?\";
    if has_byte_prefix(bytes, UNC_PREFIX) {
        VerbatimPrefix::Unc(&bytes[UNC_PREFIX.len()..])
    } else if has_byte_prefix(bytes, VERBATIM_PREFIX) {
        VerbatimPrefix::Verbatim(&bytes[VERBATIM_PREFIX.len()..])
    } else {
        VerbatimPrefix::None(bytes)
    }
}

/// Strips Windows verbatim path prefixes (`\\?\` and `\\?\UNC\`) so canonicalized
/// paths compare consistently across platforms and user inputs.
pub fn normalize_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    match strip_verbatim_prefix_bytes(raw.as_bytes()) {
        VerbatimPrefix::Unc(unc_rest) => {
            let rest =
                std::str::from_utf8(unc_rest).expect("ASCII prefix splits on UTF-8 boundary");
            let mut out = String::with_capacity(2 + rest.len());
            out.push_str(r"\\");
            out.push_str(rest);
            PathBuf::from(out)
        }
        VerbatimPrefix::Verbatim(rest) => {
            let rest = std::str::from_utf8(rest).expect("ASCII prefix splits on UTF-8 boundary");
            PathBuf::from(rest)
        }
        VerbatimPrefix::None(_) => path.to_path_buf(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawPathRejection {
    NulByte,
    #[cfg(not(windows))]
    UncPrefix,
    #[cfg(not(windows))]
    WindowsDrivePrefix,
}

fn classify_raw_path_bytes(bytes: &[u8]) -> Option<RawPathRejection> {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0 {
            return Some(RawPathRejection::NulByte);
        }
        i += 1;
    }
    #[cfg(not(windows))]
    {
        if bytes.len() >= 2 && bytes[0] == b'\\' && bytes[1] == b'\\' {
            return Some(RawPathRejection::UncPrefix);
        }
        // Reject Windows drive-letter prefixes like `C:\...` or `C:/...` on POSIX hosts too.
        if bytes.len() >= 2
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes.len() == 2 || bytes[2] == b'\\' || bytes[2] == b'/')
        {
            return Some(RawPathRejection::WindowsDrivePrefix);
        }
    }
    None
}

/// Validates that a raw path string contains no NUL bytes and no Windows UNC/verbatim
/// escape prefix on non-Windows hosts.
fn validate_raw_path(raw: &Path) -> Result<(), ToolError> {
    let Some(rejection) = classify_raw_path_bytes(raw.as_os_str().as_encoded_bytes()) else {
        return Ok(());
    };
    let path = raw.to_string_lossy().into_owned();
    match rejection {
        RawPathRejection::NulByte => Err(ToolError::InvalidPath {
            path,
            reason: "path contains NUL byte".to_string(),
        }),
        #[cfg(not(windows))]
        RawPathRejection::UncPrefix => Err(ToolError::PathContainment {
            path,
            reason: "UNC or verbatim Windows path prefix is not allowed".to_string(),
        }),
        #[cfg(not(windows))]
        RawPathRejection::WindowsDrivePrefix => Err(ToolError::PathContainment {
            path,
            reason: "Windows drive-letter prefix is not allowed outside workspace".to_string(),
        }),
    }
}

fn check_lexical_relative_containment_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return false;
    }
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }

    let mut depth: usize = 0;
    let mut seg_start: usize = 0;
    let mut i: usize = 0;
    while i <= bytes.len() {
        if i == bytes.len() || bytes[i] == b'/' || bytes[i] == b'\\' {
            let seg_len = i - seg_start;
            if seg_len == 0 || (seg_len == 1 && bytes[seg_start] == b'.') {
                // Empty segment (redundant separator) or `.` (CurDir): no depth change.
            } else if seg_len == 2 && bytes[seg_start] == b'.' && bytes[seg_start + 1] == b'.' {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            } else {
                depth = depth.saturating_add(1);
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    true
}

/// Pure lexical containment check for workspace-relative paths.
///
/// Rejects leading root/UNC separators (`/` or `\`), Windows drive-letter prefixes
/// (`C:...`), and any `..` traversal that would dip below depth 0 (escaping the
/// workspace root), treating both `/` and `\` as path separators across platforms.
/// Used alongside filesystem canonicalization and verified symbolically with Kani.
pub fn check_lexical_relative_containment(path: &Path) -> bool {
    check_lexical_relative_containment_bytes(path.as_os_str().as_encoded_bytes())
}

/// Canonicalized workspace root enforcing strict path containment for all file operations.
#[derive(Debug, Clone)]
pub struct WorkspaceRoot {
    canonical_root: PathBuf,
}

impl WorkspaceRoot {
    /// Creates a new `WorkspaceRoot` from an existing directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, ToolError> {
        let root_ref = root.as_ref();
        validate_raw_path(root_ref)?;
        let canonical = fs::canonicalize(root_ref).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                ToolError::NotFound(root_ref.display().to_string())
            } else {
                ToolError::Io(err)
            }
        })?;
        let canonical_root = normalize_verbatim_prefix(&canonical);
        if !canonical_root.is_dir() {
            return Err(ToolError::InvalidPath {
                path: canonical_root.display().to_string(),
                reason: "workspace root is not a directory".to_string(),
            });
        }
        Ok(Self { canonical_root })
    }

    /// Returns the canonicalized workspace root path.
    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Resolves an existing path (file or directory) inside the workspace root.
    ///
    /// Rejects `..` escapes, external absolute paths, Windows drive/UNC escapes,
    /// and symlinks whose canonical target lies outside the workspace root.
    pub fn resolve_existing(&self, requested: impl AsRef<Path>) -> Result<PathBuf, ToolError> {
        let req = requested.as_ref();
        validate_raw_path(req)?;

        if !req.is_absolute() && !check_lexical_relative_containment(req) {
            return Err(ToolError::PathContainment {
                path: req.display().to_string(),
                reason: "relative path escapes workspace root via `..`".to_string(),
            });
        }

        let candidate = if req.as_os_str().is_empty() || req == Path::new(".") {
            self.canonical_root.clone()
        } else if req.is_absolute() {
            normalize_verbatim_prefix(req)
        } else {
            self.canonical_root.join(req)
        };

        validate_parent_dir_traversals(&candidate, req)?;

        let canonical = fs::canonicalize(&candidate).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                // Before reporting NotFound, check if the path lexically, via an existing
                // ancestor, or via a dangling symlink escapes the workspace so escapes always
                // produce PathContainment (and symlink loops produce InvalidPath).
                match self.check_containment_for_missing(&candidate, req, 0) {
                    Ok(_) => ToolError::NotFound(req.display().to_string()),
                    Err(containment_or_loop) => containment_or_loop,
                }
            } else if is_symlink_loop(&err) {
                ToolError::InvalidPath {
                    path: req.display().to_string(),
                    reason: "symbolic link loop detected".to_string(),
                }
            } else {
                ToolError::Io(err)
            }
        })?;

        let normalized = normalize_verbatim_prefix(&canonical);
        if !normalized.starts_with(&self.canonical_root) {
            return Err(ToolError::PathContainment {
                path: req.display().to_string(),
                reason: format!(
                    "resolved path `{}` is outside workspace `{}`",
                    normalized.display(),
                    self.canonical_root.display()
                ),
            });
        }
        Ok(normalized)
    }

    /// Resolves a target path for creating or writing a file.
    ///
    /// If the target already exists, validates it via [`Self::resolve_existing`].
    /// If it does not yet exist, canonicalizes the nearest existing ancestor, verifies
    /// that ancestor is inside the workspace root, and rejects any `..`, root, or prefix
    /// components in the non-existent tail.
    pub fn resolve_for_write(&self, requested: impl AsRef<Path>) -> Result<PathBuf, ToolError> {
        let req = requested.as_ref();
        validate_raw_path(req)?;

        if req.as_os_str().is_empty() || req == Path::new(".") {
            return Err(ToolError::InvalidPath {
                path: req.display().to_string(),
                reason: "write target must name a file inside the workspace".to_string(),
            });
        }

        if !req.is_absolute() && !check_lexical_relative_containment(req) {
            return Err(ToolError::PathContainment {
                path: req.display().to_string(),
                reason: "relative path escapes workspace root via `..`".to_string(),
            });
        }

        let candidate = if req.is_absolute() {
            normalize_verbatim_prefix(req)
        } else {
            self.canonical_root.join(req)
        };

        validate_parent_dir_traversals(&candidate, req)?;

        if candidate.exists() {
            return self.resolve_existing(req);
        }

        self.check_containment_for_missing(&candidate, req, 0)
    }

    /// Converts a canonical path inside the workspace into a workspace-relative POSIX path
    /// (always using `/` separators).
    pub fn to_relative_posix(&self, path: &Path) -> Result<String, ToolError> {
        let normalized = normalize_verbatim_prefix(path);
        let rel = normalized.strip_prefix(&self.canonical_root).map_err(|_| {
            ToolError::PathContainment {
                path: normalized.display().to_string(),
                reason: "path is outside workspace root".to_string(),
            }
        })?;
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(os) => Some(os.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect();
        Ok(parts.join("/"))
    }

    /// Walks up from a non-existent `candidate` to its nearest existing ancestor,
    /// verifies the ancestor is inside `self.canonical_root`, and verifies the tail
    /// consists strictly of `Component::Normal` segments.
    ///
    /// Also follows dangling symlinks (up to `MAX_SYMLINK_HOPS`) so that a dangling
    /// symlink pointing outside the workspace root is rejected with `PathContainment`
    /// and a symlink loop is rejected with `InvalidPath`.
    fn check_containment_for_missing(
        &self,
        candidate: &Path,
        original_req: &Path,
        symlink_depth: usize,
    ) -> Result<PathBuf, ToolError> {
        const MAX_SYMLINK_HOPS: usize = 40;
        if symlink_depth > MAX_SYMLINK_HOPS {
            return Err(ToolError::InvalidPath {
                path: original_req.display().to_string(),
                reason: "symbolic link loop detected".to_string(),
            });
        }

        validate_parent_dir_traversals(candidate, original_req)?;

        // Walking up `candidate` directly handles both relative and absolute paths.
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        let mut cursor = candidate.to_path_buf();

        loop {
            if let Ok(meta) = fs::symlink_metadata(&cursor) {
                let normalized_ancestor = match fs::canonicalize(&cursor) {
                    Ok(canonical_ancestor) => normalize_verbatim_prefix(&canonical_ancestor),
                    Err(err) if is_symlink_loop(&err) => {
                        return Err(ToolError::InvalidPath {
                            path: original_req.display().to_string(),
                            reason: "symbolic link loop detected".to_string(),
                        });
                    }
                    Err(err)
                        if err.kind() == std::io::ErrorKind::NotFound
                            && meta.file_type().is_symlink() =>
                    {
                        // Dangling symlink: resolve its target relative to the symlink's parent
                        // and validate containment recursively.
                        let link_target = fs::read_link(&cursor)?;
                        validate_raw_path(&link_target)?;
                        let resolved_target = if link_target.is_absolute() {
                            normalize_verbatim_prefix(&link_target)
                        } else {
                            let parent = cursor.parent().unwrap_or(&self.canonical_root);
                            parent.join(&link_target)
                        };
                        self.check_containment_for_missing(
                            &resolved_target,
                            original_req,
                            symlink_depth + 1,
                        )?
                    }
                    Err(err) => return Err(ToolError::Io(err)),
                };

                if !normalized_ancestor.starts_with(&self.canonical_root) {
                    return Err(ToolError::PathContainment {
                        path: original_req.display().to_string(),
                        reason: format!(
                            "nearest existing ancestor `{}` is outside workspace `{}`",
                            normalized_ancestor.display(),
                            self.canonical_root.display()
                        ),
                    });
                }

                // Validate every component in the remaining tail (from ancestor downwards).
                let mut resolved = normalized_ancestor;
                for segment in tail.into_iter().rev() {
                    let seg_path = Path::new(&segment);
                    let mut comps = seg_path.components();
                    match (comps.next(), comps.next()) {
                        (Some(Component::Normal(normal)), None) => {
                            resolved.push(normal);
                        }
                        _ => {
                            return Err(ToolError::PathContainment {
                                path: original_req.display().to_string(),
                                reason: format!(
                                    "disallowed path component `{}` in non-existent tail",
                                    segment.to_string_lossy()
                                ),
                            });
                        }
                    }
                }

                if !resolved.starts_with(&self.canonical_root) {
                    return Err(ToolError::PathContainment {
                        path: original_req.display().to_string(),
                        reason: "resolved write path escapes workspace root".to_string(),
                    });
                }
                return Ok(resolved);
            }

            if matches!(cursor.components().next_back(), Some(Component::ParentDir)) {
                return Err(ToolError::PathContainment {
                    path: original_req.display().to_string(),
                    reason: "parent traversal `..` in non-existent path is not allowed".to_string(),
                });
            }
            let Some(file_name) = cursor.file_name() else {
                return Err(ToolError::PathContainment {
                    path: original_req.display().to_string(),
                    reason: "path has no existing ancestor inside workspace".to_string(),
                });
            };
            tail.push(file_name.to_os_string());
            if !cursor.pop() {
                return Err(ToolError::PathContainment {
                    path: original_req.display().to_string(),
                    reason: "path escaped filesystem root".to_string(),
                });
            }
        }
    }
}

/// Verifies that every `..` (`Component::ParentDir`) in `candidate` is preceded by an
/// existing directory on disk.
///
/// On Windows, Win32 path APIs lexically collapse `nonexistent\..` before hitting the
/// filesystem, which would otherwise let `nonexistent/../escape.rs` bypass missing-tail
/// traversal rejection. Checking each `..` base explicitly enforces consistent POSIX-like
/// containment semantics across all platforms.
fn validate_parent_dir_traversals(candidate: &Path, original_req: &Path) -> Result<(), ToolError> {
    let mut prefix = PathBuf::new();
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            if prefix.as_os_str().is_empty() {
                return Err(ToolError::PathContainment {
                    path: original_req.display().to_string(),
                    reason: "parent traversal `..` has no existing base directory".to_string(),
                });
            }
            match fs::metadata(&prefix) {
                Ok(meta) if meta.is_dir() => {}
                Ok(_) => {
                    return Err(ToolError::PathContainment {
                        path: original_req.display().to_string(),
                        reason: "parent traversal `..` through non-directory path is not allowed"
                            .to_string(),
                    });
                }
                Err(err) if is_symlink_loop(&err) => {
                    return Err(ToolError::InvalidPath {
                        path: original_req.display().to_string(),
                        reason: "symbolic link loop detected".to_string(),
                    });
                }
                Err(_) => {
                    return Err(ToolError::PathContainment {
                        path: original_req.display().to_string(),
                        reason: "parent traversal `..` in non-existent path is not allowed"
                            .to_string(),
                    });
                }
            }
        }
        prefix.push(comp);
    }
    Ok(())
}

fn is_symlink_loop(err: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        // ELOOP is 40 on Linux, 62 on macOS/BSD.
        if let Some(code) = err.raw_os_error() {
            if code == 40 || code == 62 {
                return true;
            }
        }
    }
    #[cfg(windows)]
    {
        // ERROR_CANT_RESOLVE_FILENAME (1921) is returned for cyclic reparse points on Windows.
        if err.raw_os_error() == Some(1921) {
            return true;
        }
    }
    let _ = err;
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn normal_relative_path_resolves_inside_workspace() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("lib.rs"), "pub fn ok() {}\n").unwrap();

        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let resolved = ws.resolve_existing("src/lib.rs").unwrap();
        assert!(resolved.starts_with(ws.root()));
        assert_eq!(ws.to_relative_posix(&resolved).unwrap(), "src/lib.rs");
    }

    #[test]
    fn parent_traversal_and_external_absolute_paths_rejected() {
        let outer = TempDir::new().unwrap();
        let workspace_dir = outer.path().join("ws");
        fs::create_dir_all(&workspace_dir).unwrap();
        let secret = outer.path().join("secret.txt");
        fs::write(&secret, "top-secret").unwrap();

        let ws = WorkspaceRoot::new(&workspace_dir).unwrap();

        let err_rel = ws.resolve_existing("../secret.txt").unwrap_err();
        assert!(matches!(err_rel, ToolError::PathContainment { .. }));

        let err_abs = ws.resolve_existing(&secret).unwrap_err();
        assert!(matches!(err_abs, ToolError::PathContainment { .. }));

        let err_missing_traversal = ws.resolve_for_write("../new_escape.txt").unwrap_err();
        assert!(matches!(
            err_missing_traversal,
            ToolError::PathContainment { .. }
        ));
    }

    #[test]
    fn nested_new_file_creation_validates_nearest_ancestor() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let target = ws.resolve_for_write("a/b/c/new.rs").unwrap();
        assert!(target.starts_with(ws.root()));
        assert_eq!(ws.to_relative_posix(&target).unwrap(), "a/b/c/new.rs");

        // Parent traversal inside non-existent tail must be rejected even when the
        // collapsed target or sibling directory exists (guards Windows lexical `..` collapse).
        fs::create_dir_all(dir.path().join("existing_dir")).unwrap();
        fs::write(dir.path().join("existing.rs"), "pub fn ok() {}\n").unwrap();

        for bad in [
            "nonexistent/../escape.rs",
            "nonexistent/../existing.rs",
            "nonexistent/../existing_dir/new.rs",
            "existing.rs/../escape.rs",
        ] {
            let err = ws.resolve_for_write(bad).unwrap_err();
            assert!(
                matches!(err, ToolError::PathContainment { .. }),
                "expected PathContainment for write `{bad}`, got {err:?}"
            );
        }

        let err_existing = ws
            .resolve_existing("nonexistent/../existing.rs")
            .unwrap_err();
        assert!(matches!(err_existing, ToolError::PathContainment { .. }));
    }

    #[test]
    fn verbatim_prefix_normalization_handles_windows_formats() {
        assert_eq!(
            normalize_verbatim_prefix(Path::new(r"\\?\C:\Users\dev\repo")),
            PathBuf::from(r"C:\Users\dev\repo")
        );
        assert_eq!(
            normalize_verbatim_prefix(Path::new(r"\\?\UNC\server\share\file.rs")),
            PathBuf::from(r"\\server\share\file.rs")
        );
        assert_eq!(
            normalize_verbatim_prefix(Path::new("/tmp/workspace")),
            PathBuf::from("/tmp/workspace")
        );
    }

    #[test]
    fn null_byte_path_is_rejected() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let err = ws.resolve_existing("bad\0path.rs").unwrap_err();
        assert!(matches!(err, ToolError::InvalidPath { .. }));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_rejected_for_read_and_write() {
        use std::os::unix::fs::symlink;

        let outer = TempDir::new().unwrap();
        let workspace_dir = outer.path().join("ws");
        let outside_dir = outer.path().join("outside");
        fs::create_dir_all(&workspace_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        symlink(&outside_file, workspace_dir.join("link_file.txt")).unwrap();
        symlink(&outside_dir, workspace_dir.join("link_dir")).unwrap();

        let ws = WorkspaceRoot::new(&workspace_dir).unwrap();

        assert!(matches!(
            ws.resolve_existing("link_file.txt"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_existing("link_dir/secret.txt"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_for_write("link_dir/new_file.txt"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_for_write("link_dir/nested/deep/new_file.txt"),
            Err(ToolError::PathContainment { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlinks_and_symlink_loops_handled_safely() {
        use std::os::unix::fs::symlink;

        let outer = TempDir::new().unwrap();
        let workspace_dir = outer.path().join("ws");
        let outside_dir = outer.path().join("outside");
        fs::create_dir_all(&workspace_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        // Dangling symlink pointing outside workspace.
        symlink(
            outside_dir.join("does_not_exist.txt"),
            workspace_dir.join("dangling_out"),
        )
        .unwrap();
        // Relative dangling symlink escaping workspace.
        symlink(
            "../outside/missing_rel.txt",
            workspace_dir.join("dangling_rel_out"),
        )
        .unwrap();
        // Dangling directory symlink escaping workspace.
        symlink(
            outside_dir.join("missing_dir"),
            workspace_dir.join("dangling_dir_out"),
        )
        .unwrap();
        // Dangling symlink staying inside workspace.
        symlink(
            workspace_dir.join("inside_missing.txt"),
            workspace_dir.join("dangling_in"),
        )
        .unwrap();
        // Symlink loop.
        symlink("loop_b", workspace_dir.join("loop_a")).unwrap();
        symlink("loop_a", workspace_dir.join("loop_b")).unwrap();

        let ws = WorkspaceRoot::new(&workspace_dir).unwrap();

        assert!(matches!(
            ws.resolve_existing("dangling_out"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_for_write("dangling_out"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_existing("dangling_rel_out"),
            Err(ToolError::PathContainment { .. })
        ));
        assert!(matches!(
            ws.resolve_for_write("dangling_dir_out/a/b/new.txt"),
            Err(ToolError::PathContainment { .. })
        ));

        // Dangling symlink inside workspace yields NotFound for existing and Ok inside root for write.
        assert!(matches!(
            ws.resolve_existing("dangling_in"),
            Err(ToolError::NotFound(_))
        ));
        let write_in = ws.resolve_for_write("dangling_in").unwrap();
        assert!(write_in.starts_with(ws.root()));

        // Symlink loop yields InvalidPath without hanging.
        assert!(matches!(
            ws.resolve_existing("loop_a"),
            Err(ToolError::InvalidPath { .. })
        ));
        assert!(matches!(
            ws.resolve_for_write("loop_a"),
            Err(ToolError::InvalidPath { .. })
        ));
    }

    #[cfg(not(windows))]
    #[test]
    fn windows_drive_and_unc_prefixes_rejected_on_posix() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        for bad in [
            r"C:\Windows\System32\cmd.exe",
            "D:/secret.txt",
            "C:",
            r"\\server\share\file.rs",
            r"\\?\C:\secret.txt",
        ] {
            assert!(
                matches!(
                    ws.resolve_existing(bad),
                    Err(ToolError::PathContainment { .. })
                ),
                "expected PathContainment for `{bad}`"
            );
            assert!(
                matches!(
                    ws.resolve_for_write(bad),
                    Err(ToolError::PathContainment { .. })
                ),
                "expected PathContainment for write `{bad}`"
            );
        }
    }

    #[test]
    fn path_containment_invariant_holds_across_corpus() {
        let outer = TempDir::new().unwrap();
        let workspace_dir = outer.path().join("ws");
        fs::create_dir_all(workspace_dir.join("a/b")).unwrap();
        fs::write(workspace_dir.join("a/b/ok.txt"), "ok").unwrap();
        fs::write(outer.path().join("outside.txt"), "nope").unwrap();

        let ws = WorkspaceRoot::new(&workspace_dir).unwrap();
        let candidates = [
            ".",
            "a/b/ok.txt",
            "a/b/../b/ok.txt",
            "a/b/../../outside.txt",
            "../outside.txt",
            "a/../../outside.txt",
            "missing/nested/file.rs",
            "missing/../escape.rs",
            "a/b/c/../../d/file.rs",
            "/etc/passwd",
            "bad\0name",
        ];

        for path in candidates {
            if let Ok(resolved) = ws.resolve_existing(path) {
                assert!(
                    resolved.starts_with(ws.root()),
                    "resolve_existing({path}) escaped root: {}",
                    resolved.display()
                );
                let rel = ws.to_relative_posix(&resolved).unwrap();
                assert!(!rel.split('/').any(|seg| seg == ".."));
            }
            if let Ok(resolved) = ws.resolve_for_write(path) {
                assert!(
                    resolved.starts_with(ws.root()),
                    "resolve_for_write({path}) escaped root: {}",
                    resolved.display()
                );
                let rel = ws.to_relative_posix(&resolved).unwrap();
                assert!(!rel.split('/').any(|seg| seg == ".."));
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_drive_and_symlink_containment() {
        let outer = TempDir::new().unwrap();
        let workspace_dir = outer.path().join("ws");
        let outside_dir = outer.path().join("outside");
        fs::create_dir_all(&workspace_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        let ws = WorkspaceRoot::new(&workspace_dir).unwrap();
        assert!(matches!(
            ws.resolve_existing(&outside_file),
            Err(ToolError::PathContainment { .. })
        ));

        // Symlink creation on Windows may require developer mode or elevated privilege;
        // test it whenever permitted without failing on unprivileged runners.
        if std::os::windows::fs::symlink_file(&outside_file, workspace_dir.join("link.txt")).is_ok()
        {
            assert!(matches!(
                ws.resolve_existing("link.txt"),
                Err(ToolError::PathContainment { .. })
            ));
        }
    }

    #[test]
    fn lexical_relative_containment_rejects_escapes_and_roots() {
        assert!(check_lexical_relative_containment(Path::new("a/b/c.rs")));
        assert!(check_lexical_relative_containment(Path::new("a/b/../c.rs")));
        assert!(check_lexical_relative_containment(Path::new("./a/./b")));
        assert!(!check_lexical_relative_containment(Path::new("../escape")));
        assert!(!check_lexical_relative_containment(Path::new(
            "a/../../escape"
        )));
        assert!(!check_lexical_relative_containment(Path::new(
            "/etc/passwd"
        )));
        assert!(!check_lexical_relative_containment(Path::new(r"..\escape")));
        assert!(!check_lexical_relative_containment(Path::new(
            r"a\..\..\escape"
        )));
        assert!(!check_lexical_relative_containment(Path::new(
            r"\Windows\System32"
        )));
        assert!(!check_lexical_relative_containment(Path::new(
            r"C:\secret.txt"
        )));
        assert!(!check_lexical_relative_containment(Path::new("C:relative")));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(12)]
    fn proof_normalize_verbatim_prefix_strips_prefix_without_panic() {
        // Representative 8-byte ASCII alphabet covering `\\?\UNC\`, `\\?\`, drive/POSIX paths,
        // and partial prefix mismatches while keeping CBMC's symbolic state space compact.
        const ALPHABET: [u8; 8] = [b'\\', b'?', b'U', b'N', b'C', b'/', b':', b'a'];
        let idxs: [u8; 9] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= idxs.len());
        let mut buf = [0u8; 9];
        for i in 0..9 {
            buf[i] = ALPHABET[(idxs[i] & 0x07) as usize];
        }
        let slice = &buf[..len];
        let kind = strip_verbatim_prefix_bytes(slice);

        let is_unc = len >= 8
            && slice[0] == b'\\'
            && slice[1] == b'\\'
            && slice[2] == b'?'
            && slice[3] == b'\\'
            && slice[4] == b'U'
            && slice[5] == b'N'
            && slice[6] == b'C'
            && slice[7] == b'\\';
        let is_verbatim = len >= 4
            && slice[0] == b'\\'
            && slice[1] == b'\\'
            && slice[2] == b'?'
            && slice[3] == b'\\';

        if is_unc {
            assert_eq!(kind, VerbatimPrefix::Unc(&slice[8..]));
        } else if is_verbatim {
            assert_eq!(kind, VerbatimPrefix::Verbatim(&slice[4..]));
        } else {
            assert_eq!(kind, VerbatimPrefix::None(slice));
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_validate_raw_path_rejects_nul_unc_and_drive_prefixes() {
        // Representative 8-byte ASCII alphabet covering NUL, UNC (`\\`), drive prefixes
        // (`C:`, `C:\`, `C:/`), lowercase alpha, and non-alpha characters.
        const ALPHABET: [u8; 8] = [0, b'\\', b'/', b':', b'C', b'a', b'0', b'.'];
        let idxs: [u8; 4] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= idxs.len());
        let mut buf = [0u8; 4];
        let mut has_nul = false;
        for i in 0..4 {
            let b = ALPHABET[(idxs[i] & 0x07) as usize];
            buf[i] = b;
            if i < len && b == 0 {
                has_nul = true;
            }
        }
        let res = classify_raw_path_bytes(&buf[..len]);

        if has_nul {
            assert_eq!(res, Some(RawPathRejection::NulByte));
            return;
        }

        #[cfg(not(windows))]
        {
            let is_unc = len >= 2 && buf[0] == b'\\' && buf[1] == b'\\';
            let is_drive = len >= 2
                && buf[0].is_ascii_alphabetic()
                && buf[1] == b':'
                && (len == 2 || buf[2] == b'\\' || buf[2] == b'/');
            if is_unc {
                assert_eq!(res, Some(RawPathRejection::UncPrefix));
            } else if is_drive {
                assert_eq!(res, Some(RawPathRejection::WindowsDrivePrefix));
            } else {
                assert_eq!(res, None);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(11)]
    fn proof_lexical_containment_rejects_parent_escape() {
        // 3 symbolic segments drawn from {Normal("a"), CurDir("."), ParentDir(".."), Root("/")}
        // built in a fixed stack buffer (max length ".." + "/" + ".." + "/" + ".." = 8 bytes)
        // to avoid dynamic String reallocations during CBMC symbolic unwinding.
        let segs: [u8; 3] = kani::any();
        let n: usize = kani::any();
        kani::assume(n <= 3);

        let mut buf = [0u8; 8];
        let mut pos: usize = 0;
        let mut expected_depth: isize = 0;
        let mut expected_ok = true;

        for (i, &seg) in segs.iter().enumerate() {
            if i >= n {
                break;
            }
            let kind = seg % 4;
            if pos > 0 && buf[pos - 1] != b'/' {
                buf[pos] = b'/';
                pos += 1;
            }
            match kind {
                0 => {
                    buf[pos] = b'a';
                    pos += 1;
                    expected_depth += 1;
                }
                1 => {
                    buf[pos] = b'.';
                    pos += 1;
                }
                2 => {
                    buf[pos] = b'.';
                    buf[pos + 1] = b'.';
                    pos += 2;
                    expected_depth -= 1;
                    if expected_depth < 0 {
                        expected_ok = false;
                    }
                }
                _ => {
                    if i == 0 {
                        buf[pos] = b'/';
                        pos += 1;
                        expected_ok = false;
                    } else {
                        // Mid-path redundant slash is normalized by Path::components().
                        buf[pos] = b'/';
                        pos += 1;
                    }
                }
            }
        }

        let got = check_lexical_relative_containment_bytes(&buf[..pos]);
        assert_eq!(got, expected_ok);
    }
}
