//! Native cross-platform atomic file editor supporting Hashline anchored batch edits
//! and a pruned 4-tier unique `old_text`/`new_text` fallback.

use std::collections::HashSet;
use std::fs;
use std::io::Write;

use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::error::ToolError;
use crate::path::WorkspaceRoot;
use crate::read::{format_anchored_window_prestripped, line_hash, DEFAULT_WINDOW_RADIUS};

/// Dominant line ending detected in a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LineEnding {
    /// Unix LF (`\n`).
    Lf,
    /// Windows CRLF (`\r\n`).
    CrLf,
}

/// Content-addressed line anchor returned by `read` (`{line_number}:{hash}| {text}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineAnchor {
    /// 1-based line number in the file.
    pub line_number: usize,
    /// 4-hex-character SHA-256 content hash of the normalized line.
    pub hash: String,
}

/// Single Hashline-anchored edit operation within a batch edit request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LineEdit {
    /// Replace inclusive line range `[start, end]` with `new_lines`.
    /// When `end` is omitted, defaults to `start` (single-line replacement).
    ReplaceRange {
        start: LineAnchor,
        #[serde(default)]
        end: Option<LineAnchor>,
        new_lines: Vec<String>,
    },
    /// Insert `new_lines` immediately after `anchor`.
    InsertAfter {
        anchor: LineAnchor,
        new_lines: Vec<String>,
    },
    /// Delete inclusive line range `[start, end]`.
    /// When `end` is omitted, defaults to `start` (single-line deletion).
    DeleteRange {
        start: LineAnchor,
        #[serde(default)]
        end: Option<LineAnchor>,
    },
}

/// Matching strategy that applied an [`edit_file`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditMatchTier {
    /// Content-addressed Hashline anchored batch edit (`edits`).
    Hashline,
    /// Tier 1: Exact byte substring match.
    Exact,
    /// Tier 2: Line-ending normalized (`LF` <-> `CRLF`) match.
    LineEndingNormalized,
    /// Tier 3: Unique trimmed-line match preserving target indentation.
    LineTrimmed,
    /// Tier 4: Unique indentation-flexible match applying common leading indent delta.
    IndentationFlexible,
}

/// Input parameters for [`edit_file`].
///
/// Mutually exclusive modes:
/// - **Hashline batch mode**: set `edits: Some(...)` (and leave `old_text`/`new_text` `None`).
/// - **Text fallback mode**: set `old_text: Some(...)` and `new_text: Some(...)` (and leave `edits` `None`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EditRequest {
    /// Workspace-relative (or workspace-contained) path to edit.
    pub path: String,
    /// Text to find and replace (mutually exclusive with `edits`).
    #[serde(default)]
    pub old_text: Option<String>,
    /// Replacement text (paired with `old_text`, mutually exclusive with `edits`).
    #[serde(default)]
    pub new_text: Option<String>,
    /// When `true`, replace every occurrence on exact/CRLF tiers; fuzzy tiers remain strictly unique.
    #[serde(default)]
    pub replace_all: bool,
    /// Hashline anchored batch line edits (mutually exclusive with `old_text`/`new_text`).
    #[serde(default)]
    pub edits: Option<Vec<LineEdit>>,
}

/// Output returned by [`edit_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditResult {
    /// Normalized workspace-relative POSIX path (`/` separators).
    pub path: String,
    /// Number of edits or replacements performed.
    pub replacements: usize,
    /// Preserved line ending style of the file.
    pub line_ending: LineEnding,
    /// Total number of lines in the updated file.
    pub total_lines: usize,
    /// Match strategy that applied the edit.
    pub match_tier: EditMatchTier,
    /// Compact Hashline-anchored context window around the modified region.
    pub window: String,
    /// 1-based first line included in `window` (`0` when file is empty).
    pub window_start_line: usize,
    /// 1-based last line included in `window` (`0` when file is empty).
    pub window_end_line: usize,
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

/// Splits a text block into logical lines without `\r` or `\n`, dropping a single trailing
/// newline if present (matching `str::lines()` while preserving internal empty lines).
fn split_logical_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let trimmed_eol = text
        .strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text);
    trimmed_eol
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

/// Expands caller-provided `new_lines` so embedded newlines are normalized cleanly and
/// trailing `\r` characters are stripped.
fn normalize_new_lines(raw: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(raw.len());
    for entry in raw {
        let normalized = entry.replace("\r\n", "\n");
        for part in normalized.split('\n') {
            out.push(part.strip_suffix('\r').unwrap_or(part).to_string());
        }
    }
    out
}

fn join_lines_preserving_style(
    lines: &[String],
    line_ending: LineEnding,
    had_trailing_newline: bool,
    had_bom: bool,
) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let sep = match line_ending {
        LineEnding::Lf => "\n",
        LineEnding::CrLf => "\r\n",
    };
    let mut joined = lines.join(sep);
    if had_trailing_newline {
        joined.push_str(sep);
    }
    if had_bom {
        joined.insert(0, '\u{FEFF}');
    }
    joined
}

fn leading_whitespace(line: &str) -> &str {
    let trimmed_len = line.trim_start_matches([' ', '\t']).len();
    &line[..line.len() - trimmed_len]
}

fn min_common_indent<'a>(lines: &[&'a str]) -> &'a str {
    let mut best: Option<&'a str> = None;
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let ws = leading_whitespace(line);
        best = Some(match best {
            None => ws,
            Some(prev) => {
                if ws.len() < prev.len() {
                    ws
                } else {
                    prev
                }
            }
        });
    }
    best.unwrap_or("")
}

fn dedent_lines(lines: &[&str]) -> Vec<String> {
    let min_len = min_common_indent(lines).len();
    lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                line[min_len..]
                    .trim_end_matches([' ', '\t', '\r'])
                    .to_string()
            }
        })
        .collect()
}

fn reindent_replacement(
    ref_lines: &[&str],
    new_lines: &[&str],
    target_window: &[&str],
) -> Vec<String> {
    let target_indent = min_common_indent(target_window);
    let ref_min_len = min_common_indent(ref_lines).len();
    new_lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                let ws_len = leading_whitespace(line).len();
                if ws_len >= ref_min_len {
                    let body = line[ref_min_len..].trim_end_matches('\r');
                    format!("{target_indent}{body}")
                } else {
                    let outdent = ref_min_len - ws_len;
                    let keep = target_indent.len().saturating_sub(outdent);
                    let body = line[ws_len..].trim_end_matches('\r');
                    format!("{}{body}", &target_indent[..keep])
                }
            }
        })
        .collect()
}

fn line_tokens(line: &str) -> HashSet<String> {
    line.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

fn closest_anchored_window(file_lines: &[&str], old_text: &str) -> Option<String> {
    if file_lines.is_empty() {
        return None;
    }
    let old_lines = split_logical_lines(old_text);
    if old_lines.is_empty() {
        let win = format_anchored_window_prestripped(file_lines, 1, 1, DEFAULT_WINDOW_RADIUS);
        return Some(win.content);
    }

    let win_len = old_lines.len().clamp(1, file_lines.len());
    let old_trimmed: Vec<&str> = old_lines.iter().map(|l| l.trim()).collect();
    let old_tokens: Vec<HashSet<String>> = old_trimmed.iter().map(|l| line_tokens(l)).collect();
    let old_trimmed_set: HashSet<&str> = old_trimmed
        .iter()
        .copied()
        .filter(|l| !l.is_empty())
        .collect();
    let file_trimmed: Vec<&str> = file_lines.iter().map(|l| l.trim()).collect();
    let file_tokens: Vec<HashSet<String>> = file_trimmed.iter().map(|l| line_tokens(l)).collect();

    let mut best_start = 0usize;
    let mut best_score = 0usize;

    for start in 0..=(file_lines.len() - win_len) {
        let mut score = 0usize;
        for k in 0..win_len {
            let fl = file_trimmed[start + k];
            if k < old_trimmed.len() && !fl.is_empty() && fl == old_trimmed[k] {
                score += 100;
            } else if k < old_tokens.len() && !old_tokens[k].is_empty() {
                let ft = &file_tokens[start + k];
                if !ft.is_empty() {
                    let inter = ft.intersection(&old_tokens[k]).count();
                    let union = ft.union(&old_tokens[k]).count();
                    score += (inter * 80).checked_div(union).unwrap_or(0);
                }
            }
            if !fl.is_empty() && old_trimmed_set.contains(fl) {
                score += 20;
            }
        }
        if score > best_score {
            best_score = score;
            best_start = start;
        }
    }

    let win = format_anchored_window_prestripped(
        file_lines,
        best_start + 1,
        best_start + win_len,
        DEFAULT_WINDOW_RADIUS,
    );
    Some(win.content)
}

#[derive(Debug, Clone)]
enum NormalizedOpKind {
    ReplaceRange(Vec<String>),
    InsertAfter(Vec<String>),
    DeleteRange,
}

#[derive(Debug, Clone)]
struct NormalizedOp {
    start_line: usize,
    end_line: usize,
    is_insert_after: bool,
    kind: NormalizedOpKind,
}

fn validate_anchor(path: &str, lines: &[&str], anchor: &LineAnchor) -> Result<(), ToolError> {
    let expected = anchor.hash.trim().to_ascii_lowercase();
    if anchor.line_number == 0 || anchor.line_number > lines.len() {
        let win = format_anchored_window_prestripped(
            lines,
            anchor.line_number,
            anchor.line_number,
            DEFAULT_WINDOW_RADIUS,
        );
        return Err(ToolError::EditHashMismatch {
            path: path.to_string(),
            line_number: anchor.line_number,
            expected_hash: expected,
            actual_hash: "<out_of_bounds>".to_string(),
            window: win.content,
        });
    }
    let actual = line_hash(lines[anchor.line_number - 1], false);
    if expected != actual {
        let win = format_anchored_window_prestripped(
            lines,
            anchor.line_number,
            anchor.line_number,
            DEFAULT_WINDOW_RADIUS,
        );
        return Err(ToolError::EditHashMismatch {
            path: path.to_string(),
            line_number: anchor.line_number,
            expected_hash: expected,
            actual_hash: actual,
            window: win.content,
        });
    }
    Ok(())
}

fn apply_hashline_batch(
    path: &str,
    content: &str,
    edits: &[LineEdit],
    line_ending: LineEnding,
) -> Result<(String, usize, usize, usize), ToolError> {
    if edits.is_empty() {
        return Err(ToolError::InvalidArgument(
            "edits must not be empty".to_string(),
        ));
    }

    let had_bom = content.starts_with('\u{FEFF}');
    let body = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    let had_trailing_newline = body.ends_with('\n');
    let file_lines: Vec<&str> = body.lines().collect();

    let mut ops = Vec::with_capacity(edits.len());
    for edit in edits {
        match edit {
            LineEdit::ReplaceRange {
                start,
                end,
                new_lines,
            } => {
                validate_anchor(path, &file_lines, start)?;
                let end_anchor = end.as_ref().unwrap_or(start);
                if end.is_some() {
                    validate_anchor(path, &file_lines, end_anchor)?;
                }
                if start.line_number > end_anchor.line_number {
                    return Err(ToolError::InvalidArgument(format!(
                        "replace_range start line {} exceeds end line {}",
                        start.line_number, end_anchor.line_number
                    )));
                }
                ops.push(NormalizedOp {
                    start_line: start.line_number,
                    end_line: end_anchor.line_number,
                    is_insert_after: false,
                    kind: NormalizedOpKind::ReplaceRange(normalize_new_lines(new_lines)),
                });
            }
            LineEdit::InsertAfter { anchor, new_lines } => {
                validate_anchor(path, &file_lines, anchor)?;
                ops.push(NormalizedOp {
                    start_line: anchor.line_number,
                    end_line: anchor.line_number,
                    is_insert_after: true,
                    kind: NormalizedOpKind::InsertAfter(normalize_new_lines(new_lines)),
                });
            }
            LineEdit::DeleteRange { start, end } => {
                validate_anchor(path, &file_lines, start)?;
                let end_anchor = end.as_ref().unwrap_or(start);
                if end.is_some() {
                    validate_anchor(path, &file_lines, end_anchor)?;
                }
                if start.line_number > end_anchor.line_number {
                    return Err(ToolError::InvalidArgument(format!(
                        "delete_range start line {} exceeds end line {}",
                        start.line_number, end_anchor.line_number
                    )));
                }
                ops.push(NormalizedOp {
                    start_line: start.line_number,
                    end_line: end_anchor.line_number,
                    is_insert_after: false,
                    kind: NormalizedOpKind::DeleteRange,
                });
            }
        }
    }

    // Sort ascending by (start_line, is_insert_after, end_line) and reject any overlapping spans.
    ops.sort_by_key(|op| (op.start_line, op.is_insert_after, op.end_line));
    for pair in ops.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        if curr.start_line <= prev.end_line {
            return Err(ToolError::InvalidArgument(format!(
                "overlapping hashline edits: lines {}..={} overlap with {}..={}",
                prev.start_line, prev.end_line, curr.start_line, curr.end_line
            )));
        }
    }

    let min_start = ops[0].start_line;
    let max_orig_end = ops[ops.len() - 1].end_line;
    let mut delta_total: isize = 0;

    let mut updated_lines: Vec<String> = file_lines.iter().map(|s| (*s).to_string()).collect();

    // Apply strictly bottom-up (descending line order) so indices never shift for earlier ops.
    for op in ops.into_iter().rev() {
        match op.kind {
            NormalizedOpKind::ReplaceRange(new_lines) => {
                let removed = op.end_line - op.start_line + 1;
                delta_total += new_lines.len() as isize - removed as isize;
                updated_lines.splice((op.start_line - 1)..op.end_line, new_lines);
            }
            NormalizedOpKind::InsertAfter(new_lines) => {
                delta_total += new_lines.len() as isize;
                updated_lines.splice(op.start_line..op.start_line, new_lines);
            }
            NormalizedOpKind::DeleteRange => {
                let removed = op.end_line - op.start_line + 1;
                delta_total -= removed as isize;
                updated_lines.drain((op.start_line - 1)..op.end_line);
            }
        }
    }

    let updated_content =
        join_lines_preserving_style(&updated_lines, line_ending, had_trailing_newline, had_bom);
    let center_start = min_start;
    let center_end = (max_orig_end as isize + delta_total).max(center_start as isize) as usize;
    Ok((updated_content, edits.len(), center_start, center_end))
}

fn line_number_at_byte_offset(content: &str, byte_offset: usize) -> usize {
    content[..byte_offset].matches('\n').count() + 1
}

fn apply_text_fallback(
    path: &str,
    content: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    line_ending: LineEnding,
) -> Result<(String, usize, EditMatchTier, usize, usize), ToolError> {
    if old_text.is_empty() {
        return Err(ToolError::InvalidArgument(
            "old_text must not be empty".to_string(),
        ));
    }

    // Tier 1: Exact byte match.
    if content.contains(old_text) {
        let count = content.matches(old_text).count();
        if count > 1 && !replace_all {
            return Err(ToolError::EditAmbiguous {
                path: path.to_string(),
                count,
            });
        }
        let replacement = if (line_ending == LineEnding::CrLf && new_text.contains('\n'))
            || (line_ending == LineEnding::Lf && new_text.contains("\r\n"))
        {
            normalize_replacement_endings(new_text, line_ending)
        } else {
            new_text.to_string()
        };
        let first_byte = content.find(old_text).unwrap_or(0);
        let start_line = line_number_at_byte_offset(content, first_byte);
        let repl_line_span = replacement.matches('\n').count();
        let updated = if replace_all {
            content.replace(old_text, &replacement)
        } else {
            content.replacen(old_text, &replacement, 1)
        };
        let replacements = if replace_all { count } else { 1 };
        return Ok((
            updated,
            replacements,
            EditMatchTier::Exact,
            start_line,
            start_line + repl_line_span,
        ));
    }

    // Tier 2: Line-ending normalized match.
    let normalized_old = normalize_replacement_endings(old_text, line_ending);
    if normalized_old != old_text && content.contains(&normalized_old) {
        let count = content.matches(&normalized_old).count();
        if count > 1 && !replace_all {
            return Err(ToolError::EditAmbiguous {
                path: path.to_string(),
                count,
            });
        }
        let normalized_new = normalize_replacement_endings(new_text, line_ending);
        let first_byte = content.find(&normalized_old).unwrap_or(0);
        let start_line = line_number_at_byte_offset(content, first_byte);
        let repl_line_span = normalized_new.matches('\n').count();
        let updated = if replace_all {
            content.replace(&normalized_old, &normalized_new)
        } else {
            content.replacen(&normalized_old, &normalized_new, 1)
        };
        let replacements = if replace_all { count } else { 1 };
        return Ok((
            updated,
            replacements,
            EditMatchTier::LineEndingNormalized,
            start_line,
            start_line + repl_line_span,
        ));
    }

    let had_bom = content.starts_with('\u{FEFF}');
    let body = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    let had_trailing_newline = body.ends_with('\n');
    let file_lines: Vec<&str> = body.lines().collect();
    let old_lines = split_logical_lines(old_text);
    let new_lines = split_logical_lines(new_text);

    if !old_lines.is_empty() && old_lines.len() <= file_lines.len() {
        let win_len = old_lines.len();
        let old_dedented = dedent_lines(&old_lines);

        // Scan candidates for Tier 3 (LineTrimmed) and Tier 4 (IndentationFlexible).
        let mut trimmed_end_matches = Vec::new();
        let mut indent_flex_matches = Vec::new();
        let mut line_trimmed_matches = Vec::new();

        for i in 0..=(file_lines.len() - win_len) {
            let slice = &file_lines[i..i + win_len];
            if slice.iter().zip(old_lines.iter()).all(|(fl, ol)| {
                fl.trim_end_matches([' ', '\t', '\r']) == ol.trim_end_matches([' ', '\t', '\r'])
            }) {
                trimmed_end_matches.push(i);
            }
            if dedent_lines(slice) == old_dedented {
                indent_flex_matches.push(i);
            }
            if slice
                .iter()
                .zip(old_lines.iter())
                .all(|(fl, ol)| fl.trim() == ol.trim())
            {
                line_trimmed_matches.push(i);
            }
        }

        // Tier 3a: Trailing-whitespace-only LineTrimmed match (strictly unique count == 1).
        // Leading indentation already matches `target_window` (delta = 0), so preserve
        // `new_lines` indentation verbatim instead of re-indenting.
        if trimmed_end_matches.len() == 1 {
            let start_idx = trimmed_end_matches[0];
            let replacement: Vec<String> = new_lines
                .iter()
                .map(|l| l.trim_end_matches('\r').to_string())
                .collect();
            let mut updated_lines: Vec<String> =
                file_lines.iter().map(|s| (*s).to_string()).collect();
            let inserted = replacement.len();
            updated_lines.splice(start_idx..start_idx + win_len, replacement);
            let updated = join_lines_preserving_style(
                &updated_lines,
                line_ending,
                had_trailing_newline,
                had_bom,
            );
            let center_start = start_idx + 1;
            let center_end = start_idx + inserted.max(1);
            return Ok((
                updated,
                1,
                EditMatchTier::LineTrimmed,
                center_start,
                center_end,
            ));
        }
        if trimmed_end_matches.len() > 1 {
            return Err(ToolError::EditAmbiguous {
                path: path.to_string(),
                count: trimmed_end_matches.len(),
            });
        }

        // Tier 4: IndentationFlexible (common leading indent stripped, relative nesting preserved,
        // strictly unique count == 1). Evaluated before generic LineTrimmed when multi-line
        // relative indentation distinguishes the target block.
        if indent_flex_matches.len() == 1 && (win_len > 1 || line_trimmed_matches.len() > 1) {
            let start_idx = indent_flex_matches[0];
            let reindented = reindent_replacement(
                &old_lines,
                &new_lines,
                &file_lines[start_idx..start_idx + win_len],
            );
            let mut updated_lines: Vec<String> =
                file_lines.iter().map(|s| (*s).to_string()).collect();
            let inserted = reindented.len();
            updated_lines.splice(start_idx..start_idx + win_len, reindented);
            let updated = join_lines_preserving_style(
                &updated_lines,
                line_ending,
                had_trailing_newline,
                had_bom,
            );
            let center_start = start_idx + 1;
            let center_end = start_idx + inserted.max(1);
            return Ok((
                updated,
                1,
                EditMatchTier::IndentationFlexible,
                center_start,
                center_end,
            ));
        }

        // Tier 3b: Full LineTrimmed (fl.trim() == ol.trim(), strictly unique count == 1).
        if line_trimmed_matches.len() == 1 {
            let start_idx = line_trimmed_matches[0];
            let reindented = reindent_replacement(
                &new_lines,
                &new_lines,
                &file_lines[start_idx..start_idx + win_len],
            );
            let mut updated_lines: Vec<String> =
                file_lines.iter().map(|s| (*s).to_string()).collect();
            let inserted = reindented.len();
            updated_lines.splice(start_idx..start_idx + win_len, reindented);
            let updated = join_lines_preserving_style(
                &updated_lines,
                line_ending,
                had_trailing_newline,
                had_bom,
            );
            let center_start = start_idx + 1;
            let center_end = start_idx + inserted.max(1);
            return Ok((
                updated,
                1,
                EditMatchTier::LineTrimmed,
                center_start,
                center_end,
            ));
        }
        if line_trimmed_matches.len() > 1 {
            return Err(ToolError::EditAmbiguous {
                path: path.to_string(),
                count: line_trimmed_matches.len(),
            });
        }
    }

    let window = closest_anchored_window(&file_lines, old_text);
    Err(ToolError::EditNotFound {
        path: path.to_string(),
        window,
    })
}

fn validate_edit_request(req: &EditRequest) -> Result<(), ToolError> {
    let has_edits = req.edits.is_some();
    let has_text = req.old_text.is_some() || req.new_text.is_some();
    if has_edits && has_text {
        return Err(ToolError::InvalidArgument(
            "cannot specify both `edits` and `old_text`/`new_text`".to_string(),
        ));
    }
    if !has_edits && !has_text {
        return Err(ToolError::InvalidArgument(
            "must specify either `edits` or both `old_text` and `new_text`".to_string(),
        ));
    }
    Ok(())
}

fn compute_edit_outcome(
    req: &EditRequest,
    content: &str,
) -> Result<(String, usize, EditMatchTier, LineEnding, usize, usize), ToolError> {
    let line_ending = detect_line_ending(content);
    let (updated, replacements, match_tier, center_start, center_end) =
        if let Some(edits) = &req.edits {
            let (updated, count, c_start, c_end) =
                apply_hashline_batch(&req.path, content, edits, line_ending)?;
            (updated, count, EditMatchTier::Hashline, c_start, c_end)
        } else {
            let old_text = req.old_text.as_deref().ok_or_else(|| {
                ToolError::InvalidArgument(
                    "old_text is required when `edits` is not provided".to_string(),
                )
            })?;
            let new_text = req.new_text.as_deref().ok_or_else(|| {
                ToolError::InvalidArgument(
                    "new_text is required when `edits` is not provided".to_string(),
                )
            })?;
            apply_text_fallback(
                &req.path,
                content,
                old_text,
                new_text,
                req.replace_all,
                line_ending,
            )?
        };
    Ok((
        updated,
        replacements,
        match_tier,
        line_ending,
        center_start,
        center_end,
    ))
}

/// Computes the proposed post-edit UTF-8 file content in memory without modifying disk.
///
/// Uses the exact same Hashline batch and 4-tier text fallback matching logic as [`edit_file`],
/// enabling pre-disk safety validation (such as non-destructive test diff ratchets).
pub fn preview_edit(workspace: &WorkspaceRoot, req: &EditRequest) -> Result<String, ToolError> {
    validate_edit_request(req)?;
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
    let (updated, _, _, _, _, _) = compute_edit_outcome(req, content)?;
    Ok(updated)
}

/// Atomically edits an existing UTF-8 file in `workspace`.
///
/// Supports either:
/// - **Hashline batch edits** (`edits: Some(...)`): validates all `(line_number, hash)` anchors
///   and rejects overlapping ranges up front, then applies edits bottom-up in a single atomic write.
/// - **`old_text`/`new_text` fallback**: cascades through Exact, LineEndingNormalized,
///   LineTrimmed (unique), and IndentationFlexible (unique) tiers.
///
/// Preserves the file's line endings (LF vs CRLF) and Unix permissions, returns a compact
/// anchored window around the modified region, and leaves the file untouched on any error.
pub fn edit_file(workspace: &WorkspaceRoot, req: &EditRequest) -> Result<EditResult, ToolError> {
    validate_edit_request(req)?;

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

    let (updated, replacements, match_tier, line_ending, center_start, center_end) =
        compute_edit_outcome(req, content)?;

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

    let updated_body = updated.strip_prefix('\u{FEFF}').unwrap_or(&updated);
    let updated_lines: Vec<&str> = updated_body.lines().collect();
    let win = format_anchored_window_prestripped(
        &updated_lines,
        center_start,
        center_end,
        DEFAULT_WINDOW_RADIUS,
    );

    let rel_path = workspace.to_relative_posix(&resolved)?;
    Ok(EditResult {
        path: rel_path,
        replacements,
        line_ending,
        total_lines: win.total_lines,
        match_tier,
        window: win.content,
        window_start_line: win.start_line,
        window_end_line: win.end_line,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::{read_file, ReadRequest};
    use tempfile::TempDir;

    fn text_req(path: &str, old_text: &str, new_text: &str, replace_all: bool) -> EditRequest {
        EditRequest {
            path: path.to_string(),
            old_text: Some(old_text.to_string()),
            new_text: Some(new_text.to_string()),
            replace_all,
            edits: None,
        }
    }

    fn batch_req(path: &str, edits: Vec<LineEdit>) -> EditRequest {
        EditRequest {
            path: path.to_string(),
            old_text: None,
            new_text: None,
            replace_all: false,
            edits: Some(edits),
        }
    }

    #[test]
    fn unique_edit_replaces_and_preserves_lf() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("code.rs");
        fs::write(&file, "fn a() {}\nfn b() {}\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let res = edit_file(
            &ws,
            &text_req("code.rs", "fn b() {}", "fn b() -> i32 { 42 }", false),
        )
        .unwrap();

        assert_eq!(res.replacements, 1);
        assert_eq!(res.line_ending, LineEnding::Lf);
        assert_eq!(res.match_tier, EditMatchTier::Exact);
        assert_eq!(res.total_lines, 2);
        assert!(res.window.contains("fn b() -> i32 { 42 }"));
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
            &text_req("win.rs", "line2\nline3", "line2_new\nline3_new", false),
        )
        .unwrap();

        assert_eq!(res.line_ending, LineEnding::CrLf);
        assert_eq!(res.match_tier, EditMatchTier::LineEndingNormalized);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "line1\r\nline2_new\r\nline3_new\r\n"
        );
    }

    #[test]
    fn ambiguous_and_missing_edits_leave_file_unchanged_and_return_closest_window() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("dup.txt");
        let original = "foo\nbar\nfoo\n";
        fs::write(&file, original).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        assert!(matches!(
            edit_file(&ws, &text_req("dup.txt", "foo", "baz", false)),
            Err(ToolError::EditAmbiguous { count: 2, .. })
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        let err = edit_file(&ws, &text_req("dup.txt", "bar_typo", "baz", false)).unwrap_err();
        match err {
            ToolError::EditNotFound { path, window } => {
                assert_eq!(path, "dup.txt");
                let win = window.expect("non-empty file must return closest anchored window");
                assert!(win.contains(&format!("2:{}| bar", line_hash("bar", false))));
            }
            other => panic!("expected EditNotFound, got {other:?}"),
        }
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Explicit replace_all succeeds.
        let res = edit_file(&ws, &text_req("dup.txt", "foo", "baz", true)).unwrap();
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

        let r1 = edit_file(&ws, &text_req("lf.txt", "a\r\nb", "x\r\ny", false)).unwrap();
        assert_eq!(r1.line_ending, LineEnding::Lf);
        assert_eq!(fs::read_to_string(&lf_file).unwrap(), "x\ny\nc\n");

        let r2 = edit_file(&ws, &text_req("crlf.txt", "b", "p\r\nq\nr", false)).unwrap();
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

        assert!(matches!(
            edit_file(&ws, &text_req("overlap.txt", "aa", "b", false)),
            Err(ToolError::EditAmbiguous { count: 2, .. })
        ));
        let res = edit_file(&ws, &text_req("overlap.txt", "aa", "b", true)).unwrap();
        assert_eq!(res.replacements, 2);
        assert_eq!(fs::read_to_string(&f1).unwrap(), "bb");

        assert!(matches!(
            edit_file(&ws, &text_req("empty.txt", "", "x", false)),
            Err(ToolError::InvalidArgument(_))
        ));
        assert!(matches!(
            edit_file(&ws, &text_req("empty.txt", "x", "y", false)),
            Err(ToolError::EditNotFound { window: None, .. })
        ));
    }

    #[test]
    fn hashline_batch_applies_replace_insert_delete_bottom_up_atomically() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("mod.rs");
        fs::write(
            &file,
            "fn one() {}\n\nfn two() {\n    let a = 1;\n}\nfn three() {}\n",
        )
        .unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let read = read_file(
            &ws,
            &ReadRequest {
                path: "mod.rs".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        let anchor = |line_no: usize| LineAnchor {
            line_number: line_no,
            hash: read.lines[line_no - 1].hash.clone(),
        };

        // Submit edits out of order: insert after line 1, replace line 4, delete line 6,
        // and replace the blank line 2 to confirm blank lines are first-class anchors.
        let res = edit_file(
            &ws,
            &batch_req(
                "mod.rs",
                vec![
                    LineEdit::DeleteRange {
                        start: anchor(6),
                        end: None,
                    },
                    LineEdit::ReplaceRange {
                        start: anchor(2),
                        end: None,
                        new_lines: vec!["// spacer".to_string()],
                    },
                    LineEdit::InsertAfter {
                        anchor: anchor(1),
                        new_lines: vec!["// inserted after one".to_string()],
                    },
                    LineEdit::ReplaceRange {
                        start: anchor(3),
                        end: Some(anchor(5)),
                        new_lines: vec![
                            "fn two() -> i32 {".to_string(),
                            "    42".to_string(),
                            "}".to_string(),
                        ],
                    },
                ],
            ),
        )
        .unwrap();

        assert_eq!(res.match_tier, EditMatchTier::Hashline);
        assert_eq!(res.replacements, 4);
        assert_eq!(res.total_lines, 6);
        assert!(res.window.contains("fn two() -> i32 {"));
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn one() {}\n// inserted after one\n// spacer\nfn two() -> i32 {\n    42\n}\n"
        );
    }

    #[test]
    fn hashline_mismatch_and_overlap_abort_without_mutation() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("target.rs");
        let original = "alpha\nbeta\ngamma\ndelta\n";
        fs::write(&file, original).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let h1 = line_hash("alpha", true);
        let h2 = line_hash("beta", false);
        let h3 = line_hash("gamma", false);

        // Stale hash on second edit must abort entire batch and return fresh window.
        let err = edit_file(
            &ws,
            &batch_req(
                "target.rs",
                vec![
                    LineEdit::ReplaceRange {
                        start: LineAnchor {
                            line_number: 1,
                            hash: h1.clone(),
                        },
                        end: None,
                        new_lines: vec!["ALPHA".to_string()],
                    },
                    LineEdit::ReplaceRange {
                        start: LineAnchor {
                            line_number: 3,
                            hash: "dead".to_string(),
                        },
                        end: None,
                        new_lines: vec!["GAMMA".to_string()],
                    },
                ],
            ),
        )
        .unwrap_err();
        match err {
            ToolError::EditHashMismatch {
                line_number,
                expected_hash,
                actual_hash,
                window,
                ..
            } => {
                assert_eq!(line_number, 3);
                assert_eq!(expected_hash, "dead");
                assert_eq!(actual_hash, h3);
                assert!(window.contains(&format!("3:{h3}| gamma")));
            }
            other => panic!("expected EditHashMismatch, got {other:?}"),
        }
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Out-of-bounds anchor also aborts with fresh window.
        assert!(matches!(
            edit_file(
                &ws,
                &batch_req(
                    "target.rs",
                    vec![LineEdit::DeleteRange {
                        start: LineAnchor {
                            line_number: 99,
                            hash: "0000".to_string(),
                        },
                        end: None,
                    }]
                )
            ),
            Err(ToolError::EditHashMismatch {
                line_number: 99,
                ..
            })
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Overlapping ranges ([1..=3] and [2..=3]) rejected without mutation.
        assert!(matches!(
            edit_file(
                &ws,
                &batch_req(
                    "target.rs",
                    vec![
                        LineEdit::ReplaceRange {
                            start: LineAnchor {
                                line_number: 1,
                                hash: h1.clone(),
                            },
                            end: Some(LineAnchor {
                                line_number: 3,
                                hash: h3.clone(),
                            }),
                            new_lines: vec!["x".to_string()],
                        },
                        LineEdit::DeleteRange {
                            start: LineAnchor {
                                line_number: 2,
                                hash: h2.clone(),
                            },
                            end: Some(LineAnchor {
                                line_number: 3,
                                hash: h3,
                            }),
                        },
                    ]
                )
            ),
            Err(ToolError::InvalidArgument(_))
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Mutual exclusivity: specifying both edits and old_text fails cleanly.
        assert!(matches!(
            edit_file(
                &ws,
                &EditRequest {
                    path: "target.rs".to_string(),
                    old_text: Some("alpha".to_string()),
                    new_text: Some("ALPHA".to_string()),
                    replace_all: false,
                    edits: Some(vec![LineEdit::DeleteRange {
                        start: LineAnchor {
                            line_number: 1,
                            hash: h1,
                        },
                        end: None,
                    }]),
                }
            ),
            Err(ToolError::InvalidArgument(_))
        ));
    }

    #[test]
    fn hashline_preserves_crlf_and_no_trailing_newline() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("crlf_no_eol.txt");
        fs::write(&file, "first\r\nsecond").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let h2 = line_hash("second", false);
        let res = edit_file(
            &ws,
            &batch_req(
                "crlf_no_eol.txt",
                vec![LineEdit::InsertAfter {
                    anchor: LineAnchor {
                        line_number: 2,
                        hash: h2,
                    },
                    new_lines: vec!["third".to_string()],
                }],
            ),
        )
        .unwrap();

        assert_eq!(res.line_ending, LineEnding::CrLf);
        assert_eq!(res.total_lines, 3);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "first\r\nsecond\r\nthird"
        );
    }

    #[test]
    fn fallback_tier3_line_trimmed_and_tier4_indentation_flexible() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("indent.rs");
        fs::write(
            &file,
            "mod inner {\n    fn compute() -> i32 {\n        let x = 1;   \n        x + 1\n    }\n}\n",
        )
        .unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Tier 3 (LineTrimmed): trailing spaces + missing indent on multi-line target fail Exact
        // and IndentationFlexible, but LineTrimmed matches uniquely while preserving target indent.
        let r3 = edit_file(
            &ws,
            &text_req(
                "indent.rs",
                "    fn compute() -> i32 {\nlet x = 1;\n",
                "    fn compute() -> i32 {\n        let x = 2;\n",
                false,
            ),
        )
        .unwrap();
        assert_eq!(r3.match_tier, EditMatchTier::LineTrimmed);
        assert!(fs::read_to_string(&file)
            .unwrap()
            .contains("        let x = 2;\n"));

        // Tier 4 (IndentationFlexible): multi-line block with shifted common indent preserves nesting.
        let r4 = edit_file(
            &ws,
            &text_req(
                "indent.rs",
                "fn compute() -> i32 {\n    let x = 2;\n    x + 1\n}",
                "fn compute() -> i32 {\n    let x = 10;\n    x * 2\n}",
                false,
            ),
        )
        .unwrap();
        assert_eq!(r4.match_tier, EditMatchTier::IndentationFlexible);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "mod inner {\n    fn compute() -> i32 {\n        let x = 10;\n        x * 2\n    }\n}\n"
        );
    }

    #[test]
    fn fallback_tier3a_and_tier4_preserve_intentional_indent_and_outdent() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // (a) Tier 3a: trailing whitespace on matched line, with intentional indent change in new_text.
        let file_a = dir.path().join("tier3a.rs");
        fs::write(&file_a, "fn demo() {\n    let x = 1;   \n}\n").unwrap();
        let res_a = edit_file(
            &ws,
            &text_req(
                "tier3a.rs",
                "    let x = 1;\n",
                "        let x = 1;\n",
                false,
            ),
        )
        .unwrap();
        assert_eq!(res_a.match_tier, EditMatchTier::LineTrimmed);
        assert_eq!(
            fs::read_to_string(&file_a).unwrap(),
            "fn demo() {\n        let x = 1;\n}\n"
        );

        // (b) Tier 4: replacing an indented block with an intentionally outdented `} else {`
        // header and intentionally further-indented nested line.
        let file_b = dir.path().join("tier4_outdent.rs");
        fs::write(
            &file_b,
            "fn check(flag: bool) {\n    if flag {\n        let x = 1;\n        run(x);\n    }\n}\n",
        )
        .unwrap();
        let res_b = edit_file(
            &ws,
            &text_req(
                "tier4_outdent.rs",
                "    let x = 1;\n    run(x);",
                "} else {\n    let x = 2;\n        nested();",
                false,
            ),
        )
        .unwrap();
        assert_eq!(res_b.match_tier, EditMatchTier::IndentationFlexible);
        assert_eq!(
            fs::read_to_string(&file_b).unwrap(),
            "fn check(flag: bool) {\n    if flag {\n    } else {\n        let x = 2;\n            nested();\n    }\n}\n"
        );
    }

    #[test]
    fn hashline_bom_only_and_double_bom_agree_with_read_file() {
        let dir = TempDir::new().unwrap();
        let bom_only = dir.path().join("bom_only.txt");
        let double_bom = dir.path().join("double_bom.txt");
        fs::write(&bom_only, "\u{FEFF}").unwrap();
        fs::write(&double_bom, "\u{FEFF}\u{FEFF}hello\nsecond\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // BOM-only file: read_file and apply_hashline_batch both see 0 logical lines.
        let r_only = read_file(
            &ws,
            &ReadRequest {
                path: "bom_only.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(r_only.total_lines, 0);
        assert!(r_only.lines.is_empty());
        assert!(matches!(
            edit_file(
                &ws,
                &batch_req(
                    "bom_only.txt",
                    vec![LineEdit::ReplaceRange {
                        start: LineAnchor {
                            line_number: 1,
                            hash: line_hash("", false),
                        },
                        end: None,
                        new_lines: vec!["x".to_string()],
                    }],
                ),
            ),
            Err(ToolError::EditHashMismatch {
                line_number: 1,
                actual_hash,
                ..
            }) if actual_hash == "<out_of_bounds>"
        ));

        // Double-BOM file: single leading BOM is stripped consistently in read_file and edit_file.
        let r_double = read_file(
            &ws,
            &ReadRequest {
                path: "double_bom.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(r_double.total_lines, 2);
        assert_eq!(r_double.lines[0].text, "\u{FEFF}hello");
        assert_eq!(r_double.lines[0].hash, line_hash("\u{FEFF}hello", false));

        let edited = edit_file(
            &ws,
            &batch_req(
                "double_bom.txt",
                vec![LineEdit::ReplaceRange {
                    start: LineAnchor {
                        line_number: 1,
                        hash: r_double.lines[0].hash.clone(),
                    },
                    end: None,
                    new_lines: vec!["\u{FEFF}updated".to_string()],
                }],
            ),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(&double_bom).unwrap(),
            "\u{FEFF}\u{FEFF}updated\nsecond\n"
        );
        let r_after = read_file(
            &ws,
            &ReadRequest {
                path: "double_bom.txt".to_string(),
                offset: None,
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(edited.window, r_after.content);
    }

    #[test]
    fn fallback_fuzzy_tiers_reject_ambiguous_matches_even_with_replace_all() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("ambig.rs");
        let original = "    let v = 1;  \n        let v = 1;  \n";
        fs::write(&file, original).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Trailing newline prevents Exact substring match (file has trailing spaces before \n),
        // forcing fuzzy tiers which must reject count > 1 even when replace_all=true.
        assert!(matches!(
            edit_file(
                &ws,
                &text_req("ambig.rs", "let v = 1;\n", "let v = 2;\n", true)
            ),
            Err(ToolError::EditAmbiguous { count: 2, .. })
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
    }

    #[cfg(unix)]
    #[test]
    fn edit_preserves_unix_file_permissions_for_text_and_hashline() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("run.sh");
        fs::write(&file, "#!/bin/sh\necho old\n").unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        edit_file(&ws, &text_req("run.sh", "echo old", "echo mid", false)).unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o755
        );

        let h2 = line_hash("echo mid", false);
        edit_file(
            &ws,
            &batch_req(
                "run.sh",
                vec![LineEdit::ReplaceRange {
                    start: LineAnchor {
                        line_number: 2,
                        hash: h2,
                    },
                    end: None,
                    new_lines: vec!["echo new".to_string()],
                }],
            ),
        )
        .unwrap();

        let mode = fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
        assert_eq!(fs::read_to_string(&file).unwrap(), "#!/bin/sh\necho new\n");
    }

    #[test]
    fn preview_edit_computes_exact_fuzzy_and_hashline_without_mutating_disk() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("sample.rs");
        let original = "fn alpha() {\n    let x = 1;\n}\n";
        fs::write(&file, original).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Exact preview
        let exact = preview_edit(
            &ws,
            &text_req("sample.rs", "let x = 1;", "let x = 2;", false),
        )
        .unwrap();
        assert_eq!(exact, "fn alpha() {\n    let x = 2;\n}\n");
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Fuzzy (trimmed) preview
        let fuzzy = preview_edit(
            &ws,
            &text_req("sample.rs", "let x = 1;", "let x = 3;", false),
        )
        .unwrap();
        assert_eq!(fuzzy, "fn alpha() {\n    let x = 3;\n}\n");
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        // Hashline preview
        let h2 = line_hash("    let x = 1;", false);
        let hashed = preview_edit(
            &ws,
            &batch_req(
                "sample.rs",
                vec![LineEdit::ReplaceRange {
                    start: LineAnchor {
                        line_number: 2,
                        hash: h2,
                    },
                    end: None,
                    new_lines: vec!["    let x = 4;".to_string()],
                }],
            ),
        )
        .unwrap();
        assert_eq!(hashed, "fn alpha() {\n    let x = 4;\n}\n");
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
    }
}
