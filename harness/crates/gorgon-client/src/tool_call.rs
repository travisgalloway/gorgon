//! Incremental `<tool_call>{json}</tool_call>` parser, MCP naming validator, and
//! schema-error recovery envelope builder matching `src/data/tool_sources.py`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ClientError;

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";
const MCP_PREFIX: &str = "mcp__";

/// Default maximum buffered byte size for a single `<tool_call>...</tool_call>` payload (2 MiB).
pub const MAX_TOOL_CALL_BYTES: usize = 2 * 1024 * 1024;

fn mcp_segment_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^[a-z0-9](?:[a-z0-9-]|_[a-z0-9-])*$").expect("valid MCP segment regex")
    })
}

/// A parsed tool invocation extracted from `<tool_call>{json}</tool_call>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Declared tool name (or namespaced `mcp__<server>__<tool>`).
    pub name: String,
    /// Raw JSON value for `"arguments"` (expected to be an object at validation time).
    pub arguments: Value,
}

/// Tool schema descriptor used to validate parsed tool calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSchema {
    /// Tool name.
    pub name: String,
    /// Optional human-readable description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for tool parameters (`{"type":"object","properties":{...},"required":[...]}`).
    #[serde(default)]
    pub parameters: Value,
}

/// Structured schema-error recovery envelope matching `src/data/tool_sources.py::format_schema_error_response`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaValidationResult {
    pub is_error: bool,
    pub error_code: Option<String>,
    pub error: Option<String>,
    pub missing_parameters: Vec<String>,
    pub expected_parameters: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available_tools: Option<Vec<String>>,
    pub hint: Option<String>,
}

/// Event emitted by [`IncrementalToolCallParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum ToolStreamEvent {
    /// Assistant prose or `<think>...</think>` text outside `<tool_call>` blocks.
    TextDelta(String),
    /// A complete, parsed `<tool_call>` invocation.
    ToolCall(ToolCall),
}

/// Streaming parser extracting `<tool_call>{json}</tool_call>` blocks across arbitrary chunk splits.
#[derive(Debug)]
pub struct IncrementalToolCallParser {
    in_tool_call: bool,
    buffer: String,
    max_tool_call_bytes: usize,
}

impl Default for IncrementalToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalToolCallParser {
    /// Creates a new incremental parser with the default [`MAX_TOOL_CALL_BYTES`] cap.
    pub fn new() -> Self {
        Self::with_max_tool_call_bytes(MAX_TOOL_CALL_BYTES)
    }

    /// Creates a new incremental parser with a custom maximum `<tool_call>` payload size in bytes.
    pub fn with_max_tool_call_bytes(max_bytes: usize) -> Self {
        Self {
            in_tool_call: false,
            buffer: String::new(),
            max_tool_call_bytes: max_bytes,
        }
    }

    /// Feeds the next streamed text delta and returns all complete events ready for emission.
    pub fn push(&mut self, delta: &str) -> Result<Vec<ToolStreamEvent>, ClientError> {
        self.buffer.push_str(delta);
        let mut events = Vec::new();

        loop {
            if !self.in_tool_call {
                if let Some(idx) = self.buffer.find(OPEN_TAG) {
                    if idx > 0 {
                        events.push(ToolStreamEvent::TextDelta(self.buffer[..idx].to_string()));
                    }
                    self.buffer.drain(..idx + OPEN_TAG.len());
                    self.in_tool_call = true;
                } else {
                    // Hold back only the longest suffix that could be a prefix of OPEN_TAG.
                    let keep = partial_tag_suffix_len(&self.buffer, OPEN_TAG);
                    let emit_len = self.buffer.len() - keep;
                    if emit_len > 0 {
                        events.push(ToolStreamEvent::TextDelta(
                            self.buffer[..emit_len].to_string(),
                        ));
                        self.buffer.drain(..emit_len);
                    }
                    break;
                }
            } else {
                match step_in_tool_call_bytes(self.buffer.as_bytes(), self.max_tool_call_bytes) {
                    ToolCallBufferStep::Complete { close_idx } => {
                        let raw_json = self.buffer[..close_idx].trim().to_string();
                        self.buffer.drain(..close_idx + CLOSE_TAG.len());
                        self.in_tool_call = false;
                        let call = parse_tool_call_json(&raw_json)?;
                        events.push(ToolStreamEvent::ToolCall(call));
                    }
                    ToolCallBufferStep::ExceededCap { close_end } => {
                        if let Some(end) = close_end {
                            self.buffer.drain(..end);
                        } else {
                            self.buffer.clear();
                        }
                        self.in_tool_call = false;
                        return Err(ClientError::ToolCallParse(format!(
                            "<tool_call> payload exceeded maximum size of {} bytes",
                            self.max_tool_call_bytes
                        )));
                    }
                    ToolCallBufferStep::NeedMore => break,
                }
            }
        }

        Ok(events)
    }

    /// Finalizes the stream, flushing any remaining prose or failing on an unclosed `<tool_call>`.
    pub fn finish(&mut self) -> Result<Vec<ToolStreamEvent>, ClientError> {
        if self.in_tool_call {
            return Err(ClientError::ToolCallParse(
                "unclosed <tool_call> block at end of stream".to_string(),
            ));
        }
        let mut events = Vec::new();
        if !self.buffer.is_empty() {
            events.push(ToolStreamEvent::TextDelta(std::mem::take(&mut self.buffer)));
        }
        Ok(events)
    }
}

/// Parses a complete assistant response into `(plain_text, tool_calls)`.
pub fn parse_tool_calls(text: &str) -> Result<(String, Vec<ToolCall>), ClientError> {
    let mut parser = IncrementalToolCallParser::new();
    let mut events = parser.push(text)?;
    events.extend(parser.finish()?);

    let mut plain = String::new();
    let mut calls = Vec::new();
    for ev in events {
        match ev {
            ToolStreamEvent::TextDelta(s) => plain.push_str(&s),
            ToolStreamEvent::ToolCall(c) => calls.push(c),
        }
    }
    Ok((plain, calls))
}

fn partial_tag_suffix_len(buf: &str, tag: &str) -> usize {
    partial_tag_suffix_len_bytes(buf.as_bytes(), tag.as_bytes())
}

fn partial_tag_suffix_len_bytes(bytes: &[u8], tag: &[u8]) -> usize {
    let max_check = bytes.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if bytes[start..] == tag[..len] {
            return len;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolCallBufferStep {
    Complete { close_idx: usize },
    ExceededCap { close_end: Option<usize> },
    NeedMore,
}

fn step_in_tool_call_bytes(bytes: &[u8], max_bytes: usize) -> ToolCallBufferStep {
    if let Some(idx) = find_close_tag_outside_json_string_bytes(bytes) {
        if idx > max_bytes {
            ToolCallBufferStep::ExceededCap {
                close_end: Some(idx + CLOSE_TAG.len()),
            }
        } else {
            ToolCallBufferStep::Complete { close_idx: idx }
        }
    } else if bytes.len() > max_bytes {
        ToolCallBufferStep::ExceededCap { close_end: None }
    } else {
        ToolCallBufferStep::NeedMore
    }
}

/// Finds the byte index of `</tool_call>` that appears outside any JSON string literal,
/// respecting backslash escapes (`\"`, `\\`) so tool arguments containing `</tool_call>`
/// do not prematurely terminate the block.
fn find_close_tag_outside_json_string_bytes(bytes: &[u8]) -> Option<usize> {
    // `"`, `\`, and `<` are single-byte ASCII (`< 0x80`), which never appear inside
    // multi-byte UTF-8 sequences, so scanning bytes is equivalent to `char_indices()`
    // and guarantees every returned index is a UTF-8 char boundary.
    let close_bytes = CLOSE_TAG.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut idx = 0;

    while idx < bytes.len() {
        let b = bytes[idx];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if b == b'<'
            && idx + close_bytes.len() <= bytes.len()
            && &bytes[idx..idx + close_bytes.len()] == close_bytes
        {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn parse_tool_call_json(raw: &str) -> Result<ToolCall, ClientError> {
    let value: Value = serde_json::from_str(raw)
        .map_err(|err| ClientError::ToolCallParse(format!("malformed tool_call JSON: {err}")))?;
    let Some(obj) = value.as_object() else {
        return Err(ClientError::ToolCallParse(
            "tool_call JSON payload must be an object".to_string(),
        ));
    };
    let Some(name) = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Err(ClientError::ToolCallParse(
            "tool_call JSON missing non-empty string field `name`".to_string(),
        ));
    };
    let Some(arguments) = obj.get("arguments") else {
        return Err(ClientError::ToolCallParse(
            "tool_call JSON missing required field `arguments`".to_string(),
        ));
    };
    Ok(ToolCall {
        name: name.to_string(),
        arguments: arguments.clone(),
    })
}

/// Returns `true` iff `name` conforms to the namespaced MCP format `mcp__<server>__<tool>`
/// with lowercase alphanumeric/hyphen/single-underscore segments and no double underscores
/// inside segments.
pub fn is_mcp_tool_name(name: &str) -> bool {
    parse_mcp_tool_name(name).is_ok()
}

/// Parses `mcp__<server>__<tool>` into `(server, tool)`.
pub fn parse_mcp_tool_name(name: &str) -> Result<(&str, &str), ClientError> {
    let Some(rest) = name.strip_prefix(MCP_PREFIX) else {
        return Err(ClientError::ToolCallParse(format!(
            "invalid MCP tool name `{name}`: must start with `mcp__`"
        )));
    };
    let mut parts = rest.split("__");
    let (Some(server), Some(tool), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(ClientError::ToolCallParse(format!(
            "invalid MCP tool name `{name}`: expected exactly `mcp__<server>__<tool>`"
        )));
    };
    let re = mcp_segment_regex();
    if !re.is_match(server) || !re.is_match(tool) {
        return Err(ClientError::ToolCallParse(format!(
            "invalid MCP tool name `{name}`: segments must match ^[a-z0-9](?:[a-z0-9-]|_[a-z0-9-])*$"
        )));
    }
    Ok((server, tool))
}

/// Validates a parsed [`ToolCall`] against declared [`ToolSchema`]s, returning a structured
/// recovery envelope matching `src/data/tool_sources.py::format_schema_error_response`.
pub fn validate_call_against_tools(
    call: &ToolCall,
    tools: &[ToolSchema],
) -> SchemaValidationResult {
    let by_name: BTreeMap<&str, &ToolSchema> = tools
        .iter()
        .filter(|t| !t.name.is_empty())
        .map(|t| (t.name.as_str(), t))
        .collect();

    let Some(tool) = by_name.get(call.name.as_str()) else {
        let available: Vec<String> = by_name.keys().map(|k| (*k).to_string()).collect();
        let hint = if by_name.contains_key("list_mcp_tools") {
            "Call `list_mcp_tools` to discover deferred MCP tools, or choose a declared tool name."
                .to_string()
        } else {
            let preview: Vec<&str> = available.iter().take(10).map(String::as_str).collect();
            format!("Choose one of the declared tools: {}.", preview.join(", "))
        };
        return SchemaValidationResult {
            is_error: true,
            error_code: Some("unknown_tool".to_string()),
            error: Some(format!("Unknown tool '{}'.", call.name)),
            missing_parameters: Vec::new(),
            expected_parameters: Vec::new(),
            available_tools: Some(available),
            hint: Some(hint),
        };
    };

    let mut expected_params: Vec<String> = tool
        .parameters
        .get("properties")
        .and_then(Value::as_object)
        .map(|props| props.keys().cloned().collect())
        .unwrap_or_default();
    expected_params.sort();

    let required: Vec<String> = tool
        .parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let Some(arg_map) = call.arguments.as_object() else {
        return SchemaValidationResult {
            is_error: true,
            error_code: Some("invalid_arguments".to_string()),
            error: Some(format!(
                "Tool '{}' requires 'arguments' to be a JSON object.",
                call.name
            )),
            missing_parameters: required.clone(),
            expected_parameters: expected_params,
            available_tools: None,
            hint: Some(format!(
                "Retry '{}' with a JSON object for 'arguments' including required fields: {:?}.",
                call.name, required
            )),
        };
    };

    let missing: Vec<String> = required
        .iter()
        .filter(|req| !arg_map.contains_key(req.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        return SchemaValidationResult {
            is_error: true,
            error_code: Some("missing_required_parameters".to_string()),
            error: Some(format!(
                "Tool '{}' is missing required parameter(s): {}.",
                call.name,
                missing.join(", ")
            )),
            missing_parameters: missing.clone(),
            expected_parameters: expected_params.clone(),
            available_tools: None,
            hint: Some(format!(
                "Retry '{}' supplying all required parameters ({}). Expected schema properties: {}.",
                call.name,
                missing.join(", "),
                expected_params.join(", ")
            )),
        };
    }

    SchemaValidationResult {
        is_error: false,
        error_code: None,
        error: None,
        missing_parameters: Vec::new(),
        expected_parameters: expected_params,
        available_tools: None,
        hint: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn incremental_parser_handles_arbitrary_splits_and_multiple_calls() {
        let full = concat!(
            "<think>check file</think>Reading now: ",
            "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"src/lib.rs\"}}</tool_call>",
            " and next ",
            "<tool_call>{\"name\":\"glob\",\"arguments\":{\"pattern\":\"**/*.rs\"}}</tool_call>",
            " done."
        );

        let mut parser = IncrementalToolCallParser::new();
        let mut text = String::new();
        let mut calls = Vec::new();

        // Feed 3-char chunks to split tags and JSON across boundaries.
        let chars: Vec<char> = full.chars().collect();
        for chunk in chars.chunks(3) {
            let s: String = chunk.iter().collect();
            for ev in parser.push(&s).unwrap() {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
        }
        for ev in parser.finish().unwrap() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ToolCall(c) => calls.push(c),
            }
        }

        assert_eq!(
            text,
            "<think>check file</think>Reading now:  and next  done."
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments["path"], "src/lib.rs");
        assert_eq!(calls[1].name, "glob");
    }

    #[test]
    fn parser_rejects_malformed_json_missing_fields_and_unclosed_blocks() {
        assert!(matches!(
            parse_tool_calls("<tool_call>{bad json}</tool_call>"),
            Err(ClientError::ToolCallParse(_))
        ));
        assert!(matches!(
            parse_tool_calls(r#"<tool_call>{"name":"read"}</tool_call>"#),
            Err(ClientError::ToolCallParse(_))
        ));
        assert!(matches!(
            parse_tool_calls(r#"<tool_call>{"name":"read","arguments":{}}"#),
            Err(ClientError::ToolCallParse(_))
        ));
    }

    #[test]
    fn mcp_naming_validation_matches_python_contract() {
        assert!(is_mcp_tool_name("mcp__github__list_issues"));
        assert!(is_mcp_tool_name("mcp__my-srv_1__get_pull_request"));
        assert_eq!(
            parse_mcp_tool_name("mcp__github__list_issues").unwrap(),
            ("github", "list_issues")
        );

        assert!(!is_mcp_tool_name("github__list_issues"));
        assert!(!is_mcp_tool_name("mcp__GitHub__list_issues"));
        assert!(!is_mcp_tool_name("mcp__bad__seg__extra"));
        assert!(!is_mcp_tool_name("mcp__bad___tool"));
        assert!(!is_mcp_tool_name("mcp___lead__tool"));
        assert!(!is_mcp_tool_name("mcp__srv__trail_"));
    }

    #[test]
    fn schema_validation_produces_structured_recovery_envelopes() {
        let tools = vec![
            ToolSchema {
                name: "read".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": { "path": {"type": "string"}, "offset": {"type": "integer"} },
                    "required": ["path"]
                }),
            },
            ToolSchema {
                name: "list_mcp_tools".to_string(),
                description: None,
                parameters: json!({ "type": "object", "properties": {}, "required": [] }),
            },
        ];

        // Unknown tool with list_mcp_tools present.
        let unknown = validate_call_against_tools(
            &ToolCall {
                name: "mcp__jira__get_issue".to_string(),
                arguments: json!({}),
            },
            &tools,
        );
        assert!(unknown.is_error);
        assert_eq!(unknown.error_code.as_deref(), Some("unknown_tool"));
        assert!(unknown.hint.as_deref().unwrap().contains("list_mcp_tools"));

        // Non-object arguments.
        let bad_args = validate_call_against_tools(
            &ToolCall {
                name: "read".to_string(),
                arguments: json!(["not-an-object"]),
            },
            &tools,
        );
        assert!(bad_args.is_error);
        assert_eq!(bad_args.error_code.as_deref(), Some("invalid_arguments"));
        assert_eq!(bad_args.missing_parameters, vec!["path"]);

        // Missing required param.
        let missing = validate_call_against_tools(
            &ToolCall {
                name: "read".to_string(),
                arguments: json!({"offset": 1}),
            },
            &tools,
        );
        assert!(missing.is_error);
        assert_eq!(
            missing.error_code.as_deref(),
            Some("missing_required_parameters")
        );
        assert_eq!(missing.missing_parameters, vec!["path"]);
        assert_eq!(missing.expected_parameters, vec!["offset", "path"]);

        // Valid call.
        let ok = validate_call_against_tools(
            &ToolCall {
                name: "read".to_string(),
                arguments: json!({"path": "src/lib.rs"}),
            },
            &tools,
        );
        assert!(!ok.is_error);
        assert!(ok.error_code.is_none());
    }

    #[test]
    fn nested_and_escaped_close_tag_inside_json_strings_and_chunking_invariant() {
        let full = concat!(
            "Prose before 🦀 ",
            r#"<tool_call>{"name":"edit","arguments":{"path":"prompt.rs","old_text":"x","new_text":"<tool_call>{\"a\":\"\\\"</tool_call>\\\"\"}</tool_call>\\"}}</tool_call>"#,
            " middle ",
            r#"<tool_call>{"name":"read","arguments":{"path":"src/lib.rs"}}</tool_call>"#,
            " tail"
        );

        let (expected_text, expected_calls) = parse_tool_calls(full).unwrap();
        assert_eq!(expected_text, "Prose before 🦀  middle  tail");
        assert_eq!(expected_calls.len(), 2);
        assert_eq!(expected_calls[0].name, "edit");
        assert_eq!(
            expected_calls[0].arguments["new_text"],
            r#"<tool_call>{"a":"\"</tool_call>\""}</tool_call>\"#
        );
        assert_eq!(expected_calls[1].name, "read");

        // Verify 1-char, 2-char, 3-char, 5-char, and 50 randomized char-boundary splits
        // produce identical output.
        let chars: Vec<char> = full.chars().collect();
        for step in [1usize, 2, 3, 5] {
            let mut parser = IncrementalToolCallParser::new();
            let mut text = String::new();
            let mut calls = Vec::new();
            for chunk in chars.chunks(step) {
                let s: String = chunk.iter().collect();
                for ev in parser.push(&s).unwrap() {
                    match ev {
                        ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                        ToolStreamEvent::ToolCall(c) => calls.push(c),
                    }
                }
            }
            for ev in parser.finish().unwrap() {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
            assert_eq!(text, expected_text, "text mismatch at step {step}");
            assert_eq!(calls, expected_calls, "calls mismatch at step {step}");
        }

        let mut seed: u64 = 0xDEAD_BEEF_9876_5432;
        for trial in 0..50 {
            let mut parser = IncrementalToolCallParser::new();
            let mut text = String::new();
            let mut calls = Vec::new();
            let mut idx = 0;
            while idx < chars.len() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let len = ((seed >> 33) as usize % 7) + 1;
                let end = (idx + len).min(chars.len());
                let s: String = chars[idx..end].iter().collect();
                for ev in parser.push(&s).unwrap() {
                    match ev {
                        ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                        ToolStreamEvent::ToolCall(c) => calls.push(c),
                    }
                }
                idx = end;
            }
            for ev in parser.finish().unwrap() {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
            assert_eq!(text, expected_text, "text mismatch on trial {trial}");
            assert_eq!(calls, expected_calls, "calls mismatch on trial {trial}");
        }
    }

    #[test]
    fn incremental_parser_recovers_after_malformed_json_block() {
        let mut parser = IncrementalToolCallParser::new();
        let bad_then_good = concat!(
            "<tool_call>{bad json}</tool_call>",
            "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"ok.rs\"}}</tool_call>"
        );
        // First push errors on the malformed block while draining it cleanly.
        assert!(matches!(
            parser.push(bad_then_good),
            Err(ClientError::ToolCallParse(_))
        ));
        // Subsequent push("") processes the remaining buffered valid tool call.
        let recovered = parser.push("").unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(
            recovered[0],
            ToolStreamEvent::ToolCall(ToolCall {
                name: "read".to_string(),
                arguments: json!({"path": "ok.rs"}),
            })
        );
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn enforces_max_tool_call_bytes_cap() {
        // Unclosed oversized tool call fails immediately once buffer exceeds cap.
        let mut parser = IncrementalToolCallParser::with_max_tool_call_bytes(32);
        parser.push("<tool_call>{\"name\":\"read\",").unwrap();
        let err = parser
            .push("\"arguments\":{\"path\":\"very_long_path.rs\"}}")
            .unwrap_err();
        assert!(matches!(err, ClientError::ToolCallParse(msg) if msg.contains("maximum size")));

        // Single-chunk complete tool call exceeding cap also fails cleanly.
        let mut parser2 = IncrementalToolCallParser::with_max_tool_call_bytes(32);
        let big = r#"<tool_call>{"name":"read","arguments":{"path":"exceeds_cap.rs"}}</tool_call>"#;
        let err2 = parser2.push(big).unwrap_err();
        assert!(matches!(err2, ClientError::ToolCallParse(msg) if msg.contains("maximum size")));

        // Valid tool call within cap succeeds even with long surrounding prose.
        let mut parser3 = IncrementalToolCallParser::with_max_tool_call_bytes(64);
        let ok = concat!(
            "A long prefix of prose that is much longer than sixty-four bytes in total. ",
            r#"<tool_call>{"name":"read","arguments":{"path":"a.rs"}}</tool_call>"#
        );
        let events = parser3.push(ok).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, ToolStreamEvent::ToolCall(c) if c.name == "read")));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(11)]
    fn proof_partial_tag_suffix_len_in_bounds() {
        // Representative 8-byte ASCII alphabet covering all OPEN_TAG prefix bytes plus mismatch.
        const ALPHABET: [u8; 8] = [b'<', b't', b'o', b'l', b'_', b'c', b'a', b'x'];
        let idxs: [u8; 8] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= idxs.len());
        let mut buf = [0u8; 8];
        for i in 0..8 {
            buf[i] = ALPHABET[(idxs[i] & 0x07) as usize];
        }
        let slice = &buf[..len];
        let tag = OPEN_TAG.as_bytes();
        let keep = partial_tag_suffix_len_bytes(slice, tag);

        assert!(keep < tag.len());
        assert!(keep <= slice.len());
        assert!(tag.starts_with(&slice[slice.len() - keep..]));
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn proof_find_close_tag_outside_json_string_in_bounds() {
        // 4-byte state-machine alphabet covering JSON quotes, backslash escapes, tag start,
        // and ordinary payload bytes, followed by an optional full/truncated `</tool_call>`.
        const ALPHABET: [u8; 4] = [b'"', b'\\', b'<', b'a'];
        let prefix_idxs: [u8; 4] = kani::any();
        let prefix_len: usize = kani::any();
        kani::assume(prefix_len <= prefix_idxs.len());

        let close = CLOSE_TAG.as_bytes();
        let suffix_len: usize = kani::any();
        kani::assume(suffix_len <= close.len());

        let mut buf = [0u8; 16];
        let mut i = 0;
        while i < prefix_len {
            buf[i] = ALPHABET[(prefix_idxs[i] & 0x03) as usize];
            i += 1;
        }
        let mut j = 0;
        while j < suffix_len {
            buf[prefix_len + j] = close[j];
            j += 1;
        }

        let slice = &buf[..prefix_len + suffix_len];
        if let Some(idx) = find_close_tag_outside_json_string_bytes(slice) {
            assert!(idx + close.len() <= slice.len());
            assert!(slice[idx..].starts_with(close));
        }
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn proof_incremental_parser_enforces_max_bytes_without_panic() {
        let max_bytes: usize = kani::any();
        kani::assume((1..=3).contains(&max_bytes));

        // Unclosed payload exceeding `max_bytes` fails with `ExceededCap { close_end: None }`.
        let unclosed: [u8; 4] = kani::any();
        for (i, &b) in unclosed.iter().enumerate() {
            if i <= max_bytes {
                kani::assume(b != b'<' && b != b'"');
            }
        }
        assert_eq!(
            step_in_tool_call_bytes(&unclosed[..=max_bytes], max_bytes),
            ToolCallBufferStep::ExceededCap { close_end: None }
        );

        // Closed payload exceeding `max_bytes` fails with `ExceededCap { close_end: Some(...) }`.
        let close = CLOSE_TAG.as_bytes();
        let mut closed = [0u8; 16];
        let payload_len = max_bytes + 1;
        let mut i = 0;
        while i < payload_len {
            closed[i] = unclosed[i];
            i += 1;
        }
        let mut j = 0;
        while j < close.len() {
            closed[payload_len + j] = close[j];
            j += 1;
        }
        let total = payload_len + close.len();
        assert_eq!(
            step_in_tool_call_bytes(&closed[..total], max_bytes),
            ToolCallBufferStep::ExceededCap {
                close_end: Some(total)
            }
        );
    }
}
