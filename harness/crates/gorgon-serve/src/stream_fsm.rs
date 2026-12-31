//! Incremental streaming tag FSM separating `<think>...</think>` reasoning deltas,
//! plain assistant text deltas, and `<tool_call>{json}</tool_call>` invocations across
//! arbitrary single-byte or multi-token chunk boundaries.

use gorgon_client::ToolCall;
use serde_json::{json, Value};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Semantic event emitted by [`StreamTagFsm`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamFsmEvent {
    ThoughtDelta(String),
    TextDelta(String),
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsmMode {
    Text,
    Think,
    ToolCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextControlTag {
    ThinkOpen,
    ThinkClose,
    ToolOpen,
    ToolClose,
}

impl TextControlTag {
    const fn as_str(self) -> &'static str {
        match self {
            Self::ThinkOpen => THINK_OPEN,
            Self::ThinkClose => THINK_CLOSE,
            Self::ToolOpen => TOOL_OPEN,
            Self::ToolClose => TOOL_CLOSE,
        }
    }
}

/// Incremental streaming FSM for `<think>` and `<tool_call>` tags.
#[derive(Debug)]
pub struct StreamTagFsm {
    mode: FsmMode,
    buf: String,
    tool_scan_idx: usize,
    tool_in_string: bool,
    tool_escaped: bool,
}

impl Default for StreamTagFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTagFsm {
    pub fn new() -> Self {
        Self {
            mode: FsmMode::Text,
            buf: String::new(),
            tool_scan_idx: 0,
            tool_in_string: false,
            tool_escaped: false,
        }
    }

    fn reset_tool_scan(&mut self) {
        self.tool_scan_idx = 0;
        self.tool_in_string = false;
        self.tool_escaped = false;
    }

    /// Incrementally scans `self.buf` from `self.tool_scan_idx` for a `</tool_call>` tag
    /// outside any JSON string literal, pausing at a partial trailing prefix of `</tool_call>`
    /// so chunk-split closing tags are detected without O(N²) rescanning.
    fn scan_tool_call_close(&mut self) -> Option<usize> {
        let bytes = self.buf.as_bytes();
        let close_bytes = TOOL_CLOSE.as_bytes();

        while self.tool_scan_idx < bytes.len() {
            let b = bytes[self.tool_scan_idx];
            if self.tool_in_string {
                if self.tool_escaped {
                    self.tool_escaped = false;
                } else if b == b'\\' {
                    self.tool_escaped = true;
                } else if b == b'"' {
                    self.tool_in_string = false;
                }
                self.tool_scan_idx += 1;
            } else if b == b'"' {
                self.tool_in_string = true;
                self.tool_scan_idx += 1;
            } else if b == b'<' {
                let rem = &bytes[self.tool_scan_idx..];
                if rem.len() >= close_bytes.len() {
                    if &rem[..close_bytes.len()] == close_bytes {
                        return Some(self.tool_scan_idx);
                    }
                    self.tool_scan_idx += 1;
                } else if close_bytes.starts_with(rem) {
                    // Potential partial `</tool_call>` at end of buffer; resume here on next push.
                    break;
                } else {
                    self.tool_scan_idx += 1;
                }
            } else {
                self.tool_scan_idx += 1;
            }
        }

        None
    }

    /// Push the next decoded text chunk and return all ready events.
    pub fn push(&mut self, delta: &str) -> Vec<StreamFsmEvent> {
        self.buf.push_str(delta);
        let mut events = Vec::new();

        loop {
            match self.mode {
                FsmMode::Text => {
                    if let Some((pos, tag)) = find_earliest_text_tag(&self.buf) {
                        if pos > 0 {
                            events.push(StreamFsmEvent::TextDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + tag.as_str().len());
                        match tag {
                            TextControlTag::ThinkOpen => self.mode = FsmMode::Think,
                            TextControlTag::ToolOpen => {
                                self.mode = FsmMode::ToolCall;
                                self.reset_tool_scan();
                            }
                            // Suppress stray/unmatched closing tags from leaking into assistant text.
                            TextControlTag::ThinkClose | TextControlTag::ToolClose => {}
                        }
                    } else {
                        let hold = partial_suffix_len(&self.buf, THINK_OPEN)
                            .max(partial_suffix_len(&self.buf, THINK_CLOSE))
                            .max(partial_suffix_len(&self.buf, TOOL_OPEN))
                            .max(partial_suffix_len(&self.buf, TOOL_CLOSE));
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            events
                                .push(StreamFsmEvent::TextDelta(self.buf[..emit_len].to_string()));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                FsmMode::Think => {
                    if let Some(end) = self.buf.find(THINK_CLOSE) {
                        if end > 0 {
                            events.push(StreamFsmEvent::ThoughtDelta(self.buf[..end].to_string()));
                        }
                        self.buf.drain(..end + THINK_CLOSE.len());
                        self.mode = FsmMode::Text;
                    } else {
                        let hold = partial_suffix_len(&self.buf, THINK_CLOSE);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            events.push(StreamFsmEvent::ThoughtDelta(
                                self.buf[..emit_len].to_string(),
                            ));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                FsmMode::ToolCall => {
                    if let Some(end) = self.scan_tool_call_close() {
                        let raw_inner = self.buf[..end].trim().to_string();
                        self.buf.drain(..end + TOOL_CLOSE.len());
                        self.mode = FsmMode::Text;
                        self.reset_tool_scan();
                        match parse_normalized_tool_call(&raw_inner) {
                            Some(call) => events.push(StreamFsmEvent::ToolCall(call)),
                            None => {
                                // Malformed tool_call JSON degrades safely to text instead of crashing SSE.
                                if !raw_inner.is_empty() {
                                    events.push(StreamFsmEvent::TextDelta(raw_inner));
                                }
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        events
    }

    /// Flush any remaining buffered characters at end of stream.
    pub fn finish(&mut self) -> Vec<StreamFsmEvent> {
        let mut events = Vec::new();
        if self.buf.is_empty() {
            return events;
        }
        let rem = std::mem::take(&mut self.buf);
        match self.mode {
            FsmMode::Text => events.push(StreamFsmEvent::TextDelta(rem)),
            FsmMode::Think => events.push(StreamFsmEvent::ThoughtDelta(rem)),
            FsmMode::ToolCall => events.push(StreamFsmEvent::TextDelta(rem)),
        }
        self.mode = FsmMode::Text;
        self.reset_tool_scan();
        events
    }
}

fn find_earliest_text_tag(buf: &str) -> Option<(usize, TextControlTag)> {
    const TAGS: [TextControlTag; 4] = [
        TextControlTag::ThinkOpen,
        TextControlTag::ThinkClose,
        TextControlTag::ToolOpen,
        TextControlTag::ToolClose,
    ];
    let mut best: Option<(usize, TextControlTag)> = None;
    for tag in TAGS {
        if let Some(pos) = buf.find(tag.as_str()) {
            match best {
                Some((best_pos, _)) if pos >= best_pos => {}
                _ => best = Some((pos, tag)),
            }
        }
    }
    best
}

/// Parse `<tool_call>` inner JSON, normalizing omitted/null/empty-string `arguments` to `{}`
/// and double-encoded JSON-object string `arguments` to `Value::Object`. Non-object `arguments`
/// values return `None` so malformed calls degrade safely to `TextDelta`.
fn parse_normalized_tool_call(raw_inner: &str) -> Option<ToolCall> {
    let Value::Object(mut obj) = serde_json::from_str::<Value>(raw_inner).ok()? else {
        return None;
    };
    let name = match obj.remove("name") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => return None,
    };
    let arguments = match obj.remove("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(val @ Value::Object(_)) => val,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                parsed
            } else {
                return None;
            }
        }
        Some(_) => return None,
    };
    Some(ToolCall { name, arguments })
}

fn partial_suffix_len(buf: &str, tag: &str) -> usize {
    let b = buf.as_bytes();
    let t = tag.as_bytes();
    let max_check = b.len().min(t.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if b[b.len() - len..] == t[..len] {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_handles_single_byte_splits_across_think_and_tool_call() {
        let full = "<think>Plan step 1.</think>Done!<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>";
        let mut fsm = StreamTagFsm::new();
        let mut thought = String::new();
        let mut text = String::new();
        let mut calls = Vec::new();

        for ch in full.chars() {
            let mut s = [0u8; 4];
            let chunk = ch.encode_utf8(&mut s);
            for ev in fsm.push(chunk) {
                match ev {
                    StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                    StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                    StreamFsmEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in fsm.finish() {
            match ev {
                StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                StreamFsmEvent::ToolCall(tc) => calls.push(tc),
            }
        }

        assert_eq!(thought, "Plan step 1.");
        assert_eq!(text, "Done!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert!(!text.contains("<think>") && !text.contains("<tool_call>"));
    }

    #[test]
    fn fsm_handles_malformed_nested_tags_and_invalid_tool_json() {
        // Invalid JSON inside <tool_call> degrades safely to TextDelta without panicking
        let mut fsm = StreamTagFsm::new();
        let input =
            "<think>outer <think>inner</think>pre<tool_call>{not valid json</tool_call>post";
        let mut thought = String::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        for &b in input.as_bytes() {
            let chunk = [b];
            let s = std::str::from_utf8(&chunk).unwrap();
            for ev in fsm.push(s) {
                match ev {
                    StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                    StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                    StreamFsmEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in fsm.finish() {
            match ev {
                StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                StreamFsmEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(thought, "outer <think>inner");
        assert!(calls.is_empty());
        assert_eq!(text, "pre{not valid jsonpost");

        // Unclosed <think> and <tool_call> flush cleanly on finish()
        let mut fsm2 = StreamTagFsm::new();
        let mut evs = fsm2.push("<think>unfinished");
        evs.extend(fsm2.finish());
        let acc: String = evs
            .into_iter()
            .filter_map(|e| match e {
                StreamFsmEvent::ThoughtDelta(d) => Some(d),
                _ => None,
            })
            .collect();
        assert_eq!(acc, "unfinished");

        let mut fsm3 = StreamTagFsm::new();
        let mut evs3 = fsm3.push("<tool_call>{\"name\":\"x\"");
        evs3.extend(fsm3.finish());
        assert!(evs3
            .iter()
            .any(|e| matches!(e, StreamFsmEvent::TextDelta(t) if t.contains("\"name\":\"x\""))));
    }

    #[test]
    fn fsm_ignores_literal_close_tag_inside_json_string_arguments() {
        let full = concat!(
            "Editing parser.",
            "<tool_call>",
            r#"{"name":"edit_file","arguments":{"path":"src/stream_fsm.rs","content":"const CLOSE: &str = \"</tool_call>\";\n// escaped \\\"</tool_call>\\\" end"}}"#,
            "</tool_call>",
            "Done."
        );
        let mut fsm = StreamTagFsm::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        for ch in full.chars() {
            let mut s = [0u8; 4];
            for ev in fsm.push(ch.encode_utf8(&mut s)) {
                match ev {
                    StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                    StreamFsmEvent::ToolCall(tc) => calls.push(tc),
                    StreamFsmEvent::ThoughtDelta(_) => {}
                }
            }
        }
        for ev in fsm.finish() {
            match ev {
                StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                StreamFsmEvent::ToolCall(tc) => calls.push(tc),
                StreamFsmEvent::ThoughtDelta(_) => {}
            }
        }

        assert_eq!(text, "Editing parser.Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "edit_file");
        assert_eq!(calls[0].arguments["path"], "src/stream_fsm.rs");
        assert!(calls[0].arguments["content"]
            .as_str()
            .unwrap()
            .contains("</tool_call>"));
    }

    #[test]
    fn fsm_strips_stray_closing_tags_split_byte_by_byte() {
        let full = "Hello </think>world</tool_call>!";
        let mut fsm = StreamTagFsm::new();
        let mut text = String::new();
        for &b in full.as_bytes() {
            let chunk = [b];
            let s = std::str::from_utf8(&chunk).unwrap();
            for ev in fsm.push(s) {
                if let StreamFsmEvent::TextDelta(d) = ev {
                    text.push_str(&d);
                }
            }
        }
        for ev in fsm.finish() {
            if let StreamFsmEvent::TextDelta(d) = ev {
                text.push_str(&d);
            }
        }
        assert_eq!(text, "Hello world!");
    }

    #[test]
    fn fsm_normalizes_zero_arg_and_double_encoded_string_arguments() {
        let full = concat!(
            "<tool_call>{\"name\":\"pwd\"}</tool_call>",
            "<tool_call>{\"name\":\"status\",\"arguments\":null}</tool_call>",
            "<tool_call>{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}</tool_call>"
        );
        let mut fsm = StreamTagFsm::new();
        let mut calls = Vec::new();
        for ev in fsm.push(full) {
            if let StreamFsmEvent::ToolCall(tc) = ev {
                calls.push(tc);
            }
        }
        for ev in fsm.finish() {
            if let StreamFsmEvent::ToolCall(tc) = ev {
                calls.push(tc);
            }
        }
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "pwd");
        assert_eq!(calls[0].arguments, json!({}));
        assert_eq!(calls[1].name, "status");
        assert_eq!(calls[1].arguments, json!({}));
        assert_eq!(calls[2].name, "read_file");
        assert_eq!(calls[2].arguments, json!({"path": "Cargo.toml"}));
    }

    #[test]
    fn fsm_rejects_non_object_tool_arguments_to_text_delta() {
        let cases = [
            r#"{"name":"bad_arr","arguments":[1,2]}"#,
            r#"{"name":"bad_num","arguments":42}"#,
            r#"{"name":"bad_bool","arguments":true}"#,
            r#"{"name":"bad_str","arguments":"not json"}"#,
            r#"{"name":"bad_str_arr","arguments":"[1,2]"}"#,
        ];
        for inner in cases {
            let mut fsm = StreamTagFsm::new();
            let full = format!("<tool_call>{inner}</tool_call>");
            let mut events = fsm.push(&full);
            events.extend(fsm.finish());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, StreamFsmEvent::ToolCall(_))),
                "expected non-object arguments to degrade to TextDelta for {inner}"
            );
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, StreamFsmEvent::TextDelta(t) if t == inner)),
                "expected TextDelta fallback for {inner}"
            );
        }

        // Empty-string arguments still normalize to `{}`.
        let mut fsm = StreamTagFsm::new();
        let mut events = fsm.push(r#"<tool_call>{"name":"pwd","arguments":"  "}</tool_call>"#);
        events.extend(fsm.finish());
        assert_eq!(
            events,
            vec![StreamFsmEvent::ToolCall(ToolCall {
                name: "pwd".to_string(),
                arguments: json!({}),
            })]
        );
    }

    #[test]
    fn fsm_handles_escaped_backslashes_and_multibyte_utf8_with_embedded_close_tag() {
        let full = concat!(
            "<think>日本語の推論🚀</think>",
            "Prefix🦀",
            "<tool_call>",
            r#"{"name":"edit_file","arguments":{"dir":"C:\\","content":"const S = \"</tool_call>\"; // 日本語🚀 \\\"</tool_call>\\\"","tail":"\\"}}"#,
            "</tool_call>",
            "Suffix✨"
        );
        let mut fsm = StreamTagFsm::new();
        let mut thought = String::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        for ch in full.chars() {
            let mut s = [0u8; 4];
            for ev in fsm.push(ch.encode_utf8(&mut s)) {
                match ev {
                    StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                    StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                    StreamFsmEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in fsm.finish() {
            match ev {
                StreamFsmEvent::ThoughtDelta(d) => thought.push_str(&d),
                StreamFsmEvent::TextDelta(d) => text.push_str(&d),
                StreamFsmEvent::ToolCall(tc) => calls.push(tc),
            }
        }

        assert_eq!(thought, "日本語の推論🚀");
        assert_eq!(text, "Prefix🦀Suffix✨");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "edit_file");
        assert_eq!(calls[0].arguments["dir"], r"C:\");
        assert_eq!(calls[0].arguments["tail"], r"\");
        assert!(calls[0].arguments["content"]
            .as_str()
            .unwrap()
            .contains("日本語🚀"));
        assert!(calls[0].arguments["content"]
            .as_str()
            .unwrap()
            .contains("</tool_call>"));
    }
}
