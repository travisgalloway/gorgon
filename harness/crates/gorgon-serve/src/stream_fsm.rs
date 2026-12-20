//! Incremental streaming tag FSM separating `<think>...</think>` reasoning deltas,
//! plain assistant text deltas, and `<tool_call>{json}</tool_call>` invocations across
//! arbitrary single-byte or multi-token chunk boundaries.

use gorgon_client::{parse_tool_calls, ToolCall};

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

/// Incremental streaming FSM for `<think>` and `<tool_call>` tags.
#[derive(Debug)]
pub struct StreamTagFsm {
    mode: FsmMode,
    buf: String,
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
        }
    }

    /// Push the next decoded text chunk and return all ready events.
    pub fn push(&mut self, delta: &str) -> Vec<StreamFsmEvent> {
        self.buf.push_str(delta);
        let mut events = Vec::new();

        loop {
            match self.mode {
                FsmMode::Text => {
                    let think_pos = self.buf.find(THINK_OPEN);
                    let tool_pos = self.buf.find(TOOL_OPEN);
                    match (think_pos, tool_pos) {
                        (Some(t), Some(c)) if t <= c => {
                            if t > 0 {
                                events.push(StreamFsmEvent::TextDelta(self.buf[..t].to_string()));
                            }
                            self.buf.drain(..t + THINK_OPEN.len());
                            self.mode = FsmMode::Think;
                        }
                        (Some(_), Some(c)) | (None, Some(c)) => {
                            if c > 0 {
                                events.push(StreamFsmEvent::TextDelta(self.buf[..c].to_string()));
                            }
                            self.buf.drain(..c + TOOL_OPEN.len());
                            self.mode = FsmMode::ToolCall;
                        }
                        (Some(t), None) => {
                            if t > 0 {
                                events.push(StreamFsmEvent::TextDelta(self.buf[..t].to_string()));
                            }
                            self.buf.drain(..t + THINK_OPEN.len());
                            self.mode = FsmMode::Think;
                        }
                        (None, None) => {
                            let hold = partial_suffix_len(&self.buf, THINK_OPEN)
                                .max(partial_suffix_len(&self.buf, TOOL_OPEN));
                            let emit_len = self.buf.len() - hold;
                            if emit_len > 0 {
                                events.push(StreamFsmEvent::TextDelta(
                                    self.buf[..emit_len].to_string(),
                                ));
                                self.buf.drain(..emit_len);
                            }
                            break;
                        }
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
                    if let Some(end) = self.buf.find(TOOL_CLOSE) {
                        let raw_inner = self.buf[..end].trim().to_string();
                        self.buf.drain(..end + TOOL_CLOSE.len());
                        self.mode = FsmMode::Text;
                        let wrapped = format!("{TOOL_OPEN}{raw_inner}{TOOL_CLOSE}");
                        match parse_tool_calls(&wrapped) {
                            Ok((_, calls)) if !calls.is_empty() => {
                                for call in calls {
                                    events.push(StreamFsmEvent::ToolCall(call));
                                }
                            }
                            _ => {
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
        events
    }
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
}
