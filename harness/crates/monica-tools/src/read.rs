//! Native cross-platform line-windowed UTF-8 file reader.

use std::fs;

use serde::{Deserialize, Serialize};

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

/// Input parameters for [`read_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRequest {
    /// Workspace-relative (or workspace-contained) path to read.
    pub path: String,
    /// Optional 1-based starting line number (defaults to `1`).
    pub offset: Option<usize>,
    /// Optional maximum number of lines to return.
    pub limit: Option<usize>,
}

/// A single numbered line returned by [`read_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadLine {
    /// 1-based line number in the file.
    pub line_number: usize,
    /// Line text without trailing `\r` or `\n`.
    pub text: String,
}

/// Output returned by [`read_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadResult {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// Line-numbered text representation (`"{line_number}: {text}"` joined by `\n`).
    pub content: String,
    /// Structured lines in the requested window.
    pub lines: Vec<ReadLine>,
    /// 1-based first line returned (`0` when empty).
    pub start_line: usize,
    /// 1-based last line returned (`0` when empty).
    pub end_line: usize,
    /// Total number of lines in the file.
    pub total_lines: usize,
    /// `true` when additional lines exist beyond `end_line`.
    pub truncated: bool,
}

/// Reads a UTF-8 text file within `workspace`, applying optional 1-based `offset`/`limit`.
pub fn read_file(workspace: &WorkspaceRoot, req: &ReadRequest) -> Result<ReadResult, ToolError> {
    if req.offset == Some(0) {
        return Err(ToolError::InvalidArgument(
            "offset must be >= 1 (1-based line number)".to_string(),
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
    let text = std::str::from_utf8(&raw_bytes).map_err(|_| ToolError::InvalidUtf8 {
        path: req.path.clone(),
    })?;

    let all_lines: Vec<&str> = text.lines().collect();
    let total_lines = all_lines.len();
    let offset = req.offset.unwrap_or(1);

    let start_idx = offset.saturating_sub(1).min(total_lines);
    let end_idx = match req.limit {
        Some(limit) => start_idx.saturating_add(limit).min(total_lines),
        None => total_lines,
    };

    let mut lines = Vec::with_capacity(end_idx.saturating_sub(start_idx));
    let mut formatted = Vec::with_capacity(end_idx.saturating_sub(start_idx));
    for (idx, line) in all_lines[start_idx..end_idx].iter().enumerate() {
        let line_number = start_idx + idx + 1;
        formatted.push(format!("{line_number}: {line}"));
        lines.push(ReadLine {
            line_number,
            text: (*line).to_string(),
        });
    }

    let (start_line, end_line) = if lines.is_empty() {
        (0, 0)
    } else {
        (start_idx + 1, end_idx)
    };
    let truncated = end_idx < total_lines;
    let rel_path = workspace.to_relative_posix(&resolved)?;

    Ok(ReadResult {
        path: rel_path,
        content: formatted.join("\n"),
        lines,
        start_line,
        end_line,
        total_lines,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn reads_window_with_truncation_metadata() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("sample.txt"), "one\ntwo\nthree\nfour\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = read_file(
            &ws,
            &ReadRequest {
                path: "sample.txt".to_string(),
                offset: Some(2),
                limit: Some(2),
            },
        )
        .unwrap();

        assert_eq!(res.path, "sample.txt");
        assert_eq!(res.start_line, 2);
        assert_eq!(res.end_line, 3);
        assert_eq!(res.total_lines, 4);
        assert!(res.truncated);
        assert_eq!(res.content, "2: two\n3: three");
    }

    #[test]
    fn reads_crlf_cleanly_and_handles_full_file() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("win.txt"), "alpha\r\nbeta\r\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = read_file(
            &ws,
            &ReadRequest {
                path: "win.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();

        assert!(!res.truncated);
        assert_eq!(res.total_lines, 2);
        assert_eq!(res.lines[0].text, "alpha");
        assert_eq!(res.lines[1].text, "beta");
    }

    #[test]
    fn rejects_binary_non_utf8_and_zero_offset() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("bin.dat"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
        fs::write(dir.path().join("nul.txt"), b"hello\0world").unwrap();
        fs::write(dir.path().join("ok.txt"), "hi\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        assert!(matches!(
            read_file(
                &ws,
                &ReadRequest {
                    path: "bin.dat".to_string(),
                    offset: None,
                    limit: None,
                }
            ),
            Err(ToolError::InvalidUtf8 { .. })
        ));
        assert!(matches!(
            read_file(
                &ws,
                &ReadRequest {
                    path: "nul.txt".to_string(),
                    offset: None,
                    limit: None,
                }
            ),
            Err(ToolError::InvalidUtf8 { .. })
        ));
        assert!(matches!(
            read_file(
                &ws,
                &ReadRequest {
                    path: "ok.txt".to_string(),
                    offset: Some(0),
                    limit: None,
                }
            ),
            Err(ToolError::InvalidArgument(_))
        ));
    }

    #[test]
    fn handles_empty_file_offset_past_eof_huge_line_and_non_nul_invalid_utf8() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("empty.txt"), "").unwrap();
        let huge_line = "x".repeat(128 * 1024);
        fs::write(
            dir.path().join("huge.txt"),
            format!("{huge_line}\nsecond\n"),
        )
        .unwrap();
        // Invalid UTF-8 bytes without any NUL byte.
        fs::write(dir.path().join("bad_utf8.txt"), [0xe2, 0x28, 0xa1]).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let empty = read_file(
            &ws,
            &ReadRequest {
                path: "empty.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(empty.total_lines, 0);
        assert_eq!(empty.start_line, 0);
        assert_eq!(empty.end_line, 0);
        assert!(!empty.truncated);
        assert!(empty.lines.is_empty());

        let past_eof = read_file(
            &ws,
            &ReadRequest {
                path: "huge.txt".to_string(),
                offset: Some(100),
                limit: Some(10),
            },
        )
        .unwrap();
        assert_eq!(past_eof.total_lines, 2);
        assert_eq!(past_eof.start_line, 0);
        assert_eq!(past_eof.end_line, 0);
        assert!(!past_eof.truncated);

        let huge = read_file(
            &ws,
            &ReadRequest {
                path: "huge.txt".to_string(),
                offset: Some(1),
                limit: Some(1),
            },
        )
        .unwrap();
        assert_eq!(huge.lines[0].text.len(), 128 * 1024);
        assert!(huge.truncated);

        assert!(matches!(
            read_file(
                &ws,
                &ReadRequest {
                    path: "bad_utf8.txt".to_string(),
                    offset: None,
                    limit: None,
                }
            ),
            Err(ToolError::InvalidUtf8 { .. })
        ));
    }
}
