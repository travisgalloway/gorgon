//! Native cross-platform line-windowed UTF-8 file reader with Hashline content anchors.

use std::fs;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::ToolError;
use crate::path::WorkspaceRoot;

/// Default context radius (lines before and after) for compact anchored windows.
pub const DEFAULT_WINDOW_RADIUS: usize = 5;

/// Normalizes a single line prior to Hashline hashing:
/// - Strips a leading UTF-8 BOM (`\u{FEFF}`) on line 1 (`is_first_line == true`)
/// - Strips trailing `\r` (`CRLF -> LF`) and trailing horizontal whitespace (`' '`, `'\t'`)
pub fn normalize_line_for_hash(line: &str, is_first_line: bool) -> &str {
    let without_bom = if is_first_line {
        line.strip_prefix('\u{FEFF}').unwrap_or(line)
    } else {
        line
    };
    without_bom.trim_end_matches([' ', '\t', '\r'])
}

/// Computes the deterministic 4-lowercase-hex-character SHA-256 content anchor for a line.
///
/// Blank lines normalize to `""` and hash the empty byte slice (`e3b0`) so vertical
/// whitespace remains explicitly addressable.
pub fn line_hash(line: &str, is_first_line: bool) -> String {
    let normalized = normalize_line_for_hash(line, is_first_line);
    let digest = Sha256::digest(normalized.as_bytes());
    format!("{:02x}{:02x}", digest[0], digest[1])
}

/// Strips a leading UTF-8 BOM on line 1 and any trailing `\r` for display consistency.
pub(crate) fn display_line_text(line: &str, is_first_line: bool) -> &str {
    let without_bom = if is_first_line {
        line.strip_prefix('\u{FEFF}').unwrap_or(line)
    } else {
        line
    };
    without_bom.strip_suffix('\r').unwrap_or(without_bom)
}

/// Formats a single 1-based line whose leading file BOM (if any) has already been stripped.
fn format_anchored_line_prestripped(line_number: usize, line: &str) -> (String, String) {
    let display = display_line_text(line, false);
    let hash = line_hash(line, false);
    let formatted = format!("{line_number}:{hash}| {display}");
    (hash, formatted)
}

/// Formats a single 1-based line as `{line_number}:{hash}| {text}`, returning `(hash, formatted)`.
pub fn format_anchored_line(line_number: usize, line: &str) -> (String, String) {
    let is_first = line_number == 1;
    let display = display_line_text(line, is_first);
    let hash = line_hash(line, is_first);
    let formatted = format!("{line_number}:{hash}| {display}");
    (hash, formatted)
}

/// A compact Hashline-anchored slice of a file returned by edit results and error envelopes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchoredWindow {
    /// 1-based first line included in `content` (`0` when empty).
    pub start_line: usize,
    /// 1-based last line included in `content` (`0` when empty).
    pub end_line: usize,
    /// Total number of lines in the file.
    pub total_lines: usize,
    /// Formatted anchored lines (`"{line_number}:{hash}| {text}"` joined by `\n`).
    pub content: String,
}

/// Formats a compact Hashline-anchored window around 1-based `[center_start, center_end]`
/// with `radius` lines of surrounding context, clamped to `1..=lines.len()`.
pub fn format_anchored_window(
    lines: &[&str],
    center_start: usize,
    center_end: usize,
    radius: usize,
) -> AnchoredWindow {
    format_anchored_window_inner(lines, center_start, center_end, radius, true)
}

/// Like [`format_anchored_window`], for callers that have already stripped a single leading
/// UTF-8 BOM from the file prior to splitting lines.
pub(crate) fn format_anchored_window_prestripped(
    lines: &[&str],
    center_start: usize,
    center_end: usize,
    radius: usize,
) -> AnchoredWindow {
    format_anchored_window_inner(lines, center_start, center_end, radius, false)
}

fn format_anchored_window_inner(
    lines: &[&str],
    center_start: usize,
    center_end: usize,
    radius: usize,
    strip_first_line_bom: bool,
) -> AnchoredWindow {
    let total_lines = lines.len();
    if total_lines == 0 {
        return AnchoredWindow {
            start_line: 0,
            end_line: 0,
            total_lines: 0,
            content: String::new(),
        };
    }

    let clamped_start = center_start.clamp(1, total_lines);
    let clamped_end = center_end.clamp(clamped_start, total_lines);
    let start_line = clamped_start.saturating_sub(radius).max(1);
    let end_line = clamped_end.saturating_add(radius).min(total_lines);

    let mut formatted = Vec::with_capacity(end_line - start_line + 1);
    for line_number in start_line..=end_line {
        let (_, rendered) = if strip_first_line_bom {
            format_anchored_line(line_number, lines[line_number - 1])
        } else {
            format_anchored_line_prestripped(line_number, lines[line_number - 1])
        };
        formatted.push(rendered);
    }

    AnchoredWindow {
        start_line,
        end_line,
        total_lines,
        content: formatted.join("\n"),
    }
}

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

/// A single numbered, content-anchored line returned by [`read_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadLine {
    /// 1-based line number in the file.
    pub line_number: usize,
    /// 4-lowercase-hex-character SHA-256 content anchor of the normalized line.
    pub hash: String,
    /// Line text without trailing `\r` or `\n` (and without leading UTF-8 BOM on line 1).
    pub text: String,
}

/// Output returned by [`read_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadResult {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// Line-anchored text representation (`"{line_number}:{hash}| {text}"` joined by `\n`).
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

    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let all_lines: Vec<&str> = body.lines().collect();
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
        let display = display_line_text(line, false);
        let (hash, rendered) = format_anchored_line_prestripped(line_number, line);
        formatted.push(rendered);
        lines.push(ReadLine {
            line_number,
            hash,
            text: display.to_string(),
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
        let h2 = line_hash("two", false);
        let h3 = line_hash("three", false);
        assert_eq!(h2.len(), 4);
        assert_eq!(h3.len(), 4);
        assert_eq!(res.lines[0].hash, h2);
        assert_eq!(res.lines[1].hash, h3);
        assert_eq!(res.content, format!("2:{h2}| two\n3:{h3}| three"));
    }

    #[test]
    fn hashes_are_invariant_to_bom_crlf_and_trailing_whitespace() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("lf.txt"),
            "fn main() {\n    let x = 1;\n}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("bom_crlf.txt"),
            "\u{FEFF}fn main() {   \t\r\n    let x = 1;  \r\n}\t\r\n",
        )
        .unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let r_lf = read_file(
            &ws,
            &ReadRequest {
                path: "lf.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        let r_bom = read_file(
            &ws,
            &ReadRequest {
                path: "bom_crlf.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();

        assert_eq!(r_lf.lines.len(), r_bom.lines.len());
        for (a, b) in r_lf.lines.iter().zip(r_bom.lines.iter()) {
            assert_eq!(a.line_number, b.line_number);
            assert_eq!(a.hash, b.hash);
            assert_eq!(a.hash.len(), 4);
            assert!(a
                .hash
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        }
        // Leading BOM is stripped from displayed line 1 text as well.
        assert_eq!(r_bom.lines[0].text, "fn main() {   \t");
        assert!(!r_bom.lines[0].text.starts_with('\u{FEFF}'));
    }

    #[test]
    fn blank_lines_receive_first_class_content_anchors() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("blanks.txt"), "top\n\n   \t\nbottom\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = read_file(
            &ws,
            &ReadRequest {
                path: "blanks.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();

        assert_eq!(res.total_lines, 4);
        // SHA-256("") starts with e3b0c442... -> "e3b0"
        assert_eq!(res.lines[1].hash, "e3b0");
        assert_eq!(res.lines[2].hash, "e3b0");
        let rendered_lines: Vec<&str> = res.content.lines().collect();
        assert_eq!(rendered_lines[1], "2:e3b0| ");
        assert_eq!(rendered_lines[2], "3:e3b0|    \t");
    }

    #[test]
    fn format_anchored_window_clamps_bounds_and_handles_empty() {
        let empty = format_anchored_window(&[], 1, 1, 5);
        assert_eq!(empty.start_line, 0);
        assert_eq!(empty.end_line, 0);
        assert_eq!(empty.total_lines, 0);
        assert!(empty.content.is_empty());

        let lines = vec!["l1", "l2", "l3", "l4", "l5", "l6", "l7"];
        let win = format_anchored_window(&lines, 4, 4, 1);
        assert_eq!(win.start_line, 3);
        assert_eq!(win.end_line, 5);
        assert_eq!(win.total_lines, 7);
        assert_eq!(win.content.lines().count(), 3);
        assert!(win
            .content
            .contains(&format!("4:{}| l4", line_hash("l4", false))));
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
