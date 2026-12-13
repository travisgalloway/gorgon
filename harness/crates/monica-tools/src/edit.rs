//! Native cross-platform exact-match atomic file editor.

use std::fs;
use std::io::Write;

use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

/// Dominant line ending detected in a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LineEnding {
    /// Unix LF (`\n`).
    Lf,
    /// Windows CRLF (`\r\n`).
    CrLf,
}

/// Input parameters for [`edit_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditRequest {
    /// Workspace-relative (or workspace-contained) path to edit.
    pub path: String,
    /// Exact text to find and replace.
    pub old_text: String,
    /// Replacement text.
    pub new_text: String,
    /// When `true`, replace every occurrence of `old_text`; when `false`, require a unique match.
    #[serde(default)]
    pub replace_all: bool,
}

/// Output returned by [`edit_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditResult {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// Number of replacements performed.
    pub replacements: usize,
    /// Preserved line ending style of the file.
    pub line_ending: LineEnding,
}

fn detect_line_ending(content: &str) -> LineEnding {
    let crlf_count = content.matches("\r\n").count();
    let total_lf = content.matches('\n').count();
    if crlf_count > 0 && crlf_count * 2 >= total_lf {
        LineEnding::CrLf
    } else {
        LineEnding::Lf
    }
}

fn normalize_replacement_endings(text: &str, ending: LineEnding) -> String {
    match ending {
        LineEnding::Lf => text.replace("\r\n", "\n"),
        LineEnding::CrLf => text.replace("\r\n", "\n").replace('\n', "\r\n"),
    }
}

/// Atomically edits an existing UTF-8 file in `workspace`.
///
/// Enforces exact-match uniqueness unless `replace_all` is `true`, preserves the file's
/// original line ending style (LF vs CRLF), and leaves the file untouched on any error.
pub fn edit_file(workspace: &WorkspaceRoot, req: &EditRequest) -> Result<EditResult, ToolError> {
    if req.old_text.is_empty() {
        return Err(ToolError::InvalidArgument(
            "old_text must not be empty".to_string(),
        ));
    }

    let resolved = workspace.resolve_existing(&req.path)?;
    if !resolved.is_file() {
        return Err(ToolError::InvalidPath {
            path: req.path.clone(),
            reason: "target is not a regular file".to_string(),
        });
    }

    let raw_bytes = fs::read(&resolved)?;
    if raw_bytes.contains(&0) {
        return Err(ToolError::InvalidUtf8 {
            path: req.path.clone(),
        });
    }
    let content = std::str::from_utf8(&raw_bytes).map_err(|_| ToolError::InvalidUtf8 {
        path: req.path.clone(),
    })?;

    let line_ending = detect_line_ending(content);

    // Match directly first; if the file's dominant line ending differs from the caller's
    // `old_text` (e.g. LF needle on CRLF file or CRLF needle on LF file), fall back to
    // matching with line endings normalized to the file's dominant style. Always normalize
    // `new_text` to preserve the file's dominant line ending style.
    let (needle, replacement) = if content.contains(&req.old_text) {
        let repl = if (line_ending == LineEnding::CrLf && req.new_text.contains('\n'))
            || (line_ending == LineEnding::Lf && req.new_text.contains("\r\n"))
        {
            normalize_replacement_endings(&req.new_text, line_ending)
        } else {
            req.new_text.clone()
        };
        (req.old_text.clone(), repl)
    } else {
        let normalized_old = normalize_replacement_endings(&req.old_text, line_ending);
        if normalized_old != req.old_text && content.contains(&normalized_old) {
            let normalized_new = normalize_replacement_endings(&req.new_text, line_ending);
            (normalized_old, normalized_new)
        } else {
            return Err(ToolError::EditNotFound {
                path: req.path.clone(),
            });
        }
    };

    let count = content.matches(&needle).count();
    if count == 0 {
        return Err(ToolError::EditNotFound {
            path: req.path.clone(),
        });
    }
    if count > 1 && !req.replace_all {
        return Err(ToolError::EditAmbiguous {
            path: req.path.clone(),
            count,
        });
    }

    let updated = if req.replace_all {
        content.replace(&needle, &replacement)
    } else {
        content.replacen(&needle, &replacement, 1)
    };

    let perms = fs::metadata(&resolved)?.permissions();
    let parent = resolved.parent().ok_or_else(|| ToolError::InvalidPath {
        path: req.path.clone(),
        reason: "target file has no parent directory".to_string(),
    })?;
    let mut temp = NamedTempFile::new_in(parent)?;
    temp.write_all(updated.as_bytes())?;
    temp.as_file().sync_all()?;
    fs::set_permissions(temp.path(), perms)?;
    temp.persist(&resolved)
        .map_err(|err| ToolError::Io(err.error))?;

    let rel_path = workspace.to_relative_posix(&resolved)?;
    Ok(EditResult {
        path: rel_path,
        replacements: if req.replace_all { count } else { 1 },
        line_ending,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn unique_edit_replaces_and_preserves_lf() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("code.rs");
        fs::write(&file, "fn a() {}\nfn b() {}\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = edit_file(
            &ws,
            &EditRequest {
                path: "code.rs".to_string(),
                old_text: "fn b() {}".to_string(),
                new_text: "fn b() -> i32 { 42 }".to_string(),
                replace_all: false,
            },
        )
        .unwrap();

        assert_eq!(res.replacements, 1);
        assert_eq!(res.line_ending, LineEnding::Lf);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn a() {}\nfn b() -> i32 { 42 }\n"
        );
    }

    #[test]
    fn edit_preserves_crlf_line_endings() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("win.rs");
        fs::write(&file, "line1\r\nline2\r\nline3\r\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = edit_file(
            &ws,
            &EditRequest {
                path: "win.rs".to_string(),
                old_text: "line2\nline3".to_string(),
                new_text: "line2_new\nline3_new".to_string(),
                replace_all: false,
            },
        )
        .unwrap();

        assert_eq!(res.line_ending, LineEnding::CrLf);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "line1\r\nline2_new\r\nline3_new\r\n"
        );
    }

    #[test]
    fn ambiguous_and_missing_edits_leave_file_unchanged() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("dup.txt");
        let original = "foo\nbar\nfoo\n";
        fs::write(&file, original).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "dup.txt".to_string(),
                    old_text: "foo".to_string(),
                    new_text: "baz".to_string(),
                    replace_all: false,
                }
            ),
            Err(ToolError::EditAmbiguous { count: 2, .. })
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "dup.txt".to_string(),
                    old_text: "missing".to_string(),
                    new_text: "baz".to_string(),
                    replace_all: false,
                }
            ),
            Err(ToolError::EditNotFound { .. })
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Explicit replace_all succeeds.
        let res = edit_file(
            &ws,
            &EditRequest {
                path: "dup.txt".to_string(),
                old_text: "foo".to_string(),
                new_text: "baz".to_string(),
                replace_all: true,
            },
        )
        .unwrap();
        assert_eq!(res.replacements, 2);
        assert_eq!(fs::read_to_string(&file).unwrap(), "baz\nbar\nbaz\n");
    }

    #[test]
    fn preserves_line_endings_on_mixed_and_cross_style_replacements() {
        let dir = TempDir::new().unwrap();
        let lf_file = dir.path().join("lf.txt");
        let crlf_file = dir.path().join("crlf.txt");
        fs::write(&lf_file, "a\nb\nc\n").unwrap();
        fs::write(&crlf_file, "a\r\nb\r\nc\r\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // LF file with CRLF old_text and CRLF new_text must match and preserve LF.
        let r1 = edit_file(
            &ws,
            &EditRequest {
                path: "lf.txt".to_string(),
                old_text: "a\r\nb".to_string(),
                new_text: "x\r\ny".to_string(),
                replace_all: false,
            },
        )
        .unwrap();
        assert_eq!(r1.line_ending, LineEnding::Lf);
        assert_eq!(fs::read_to_string(&lf_file).unwrap(), "x\ny\nc\n");

        // CRLF file with mixed CRLF+LF new_text must normalize all endings to CRLF.
        let r2 = edit_file(
            &ws,
            &EditRequest {
                path: "crlf.txt".to_string(),
                old_text: "b".to_string(),
                new_text: "p\r\nq\nr".to_string(),
                replace_all: false,
            },
        )
        .unwrap();
        assert_eq!(r2.line_ending, LineEnding::CrLf);
        assert_eq!(
            fs::read_to_string(&crlf_file).unwrap(),
            "a\r\np\r\nq\r\nr\r\nc\r\n"
        );
    }

    #[test]
    fn overlapping_replacements_and_empty_inputs() {
        let dir = TempDir::new().unwrap();
        let f1 = dir.path().join("overlap.txt");
        let empty = dir.path().join("empty.txt");
        fs::write(&f1, "aaaa").unwrap();
        fs::write(&empty, "").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Non-overlapping matches of "aa" in "aaaa" == 2 -> ambiguous unless replace_all.
        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "overlap.txt".to_string(),
                    old_text: "aa".to_string(),
                    new_text: "b".to_string(),
                    replace_all: false,
                }
            ),
            Err(ToolError::EditAmbiguous { count: 2, .. })
        ));
        let res = edit_file(
            &ws,
            &EditRequest {
                path: "overlap.txt".to_string(),
                old_text: "aa".to_string(),
                new_text: "b".to_string(),
                replace_all: true,
            },
        )
        .unwrap();
        assert_eq!(res.replacements, 2);
        assert_eq!(fs::read_to_string(&f1).unwrap(), "bb");

        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "empty.txt".to_string(),
                    old_text: "".to_string(),
                    new_text: "x".to_string(),
                    replace_all: false,
                }
            ),
            Err(ToolError::InvalidArgument(_))
        ));
        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "empty.txt".to_string(),
                    old_text: "x".to_string(),
                    new_text: "y".to_string(),
                    replace_all: false,
                }
            ),
            Err(ToolError::EditNotFound { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn edit_preserves_unix_file_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("run.sh");
        fs::write(&file, "#!/bin/sh\necho old\n").unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        edit_file(
            &ws,
            &EditRequest {
                path: "run.sh".to_string(),
                old_text: "echo old".to_string(),
                new_text: "echo new".to_string(),
                replace_all: false,
            },
        )
        .unwrap();

        let mode = fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
        assert_eq!(fs::read_to_string(&file).unwrap(), "#!/bin/sh\necho new\n");
    }
}
