//! Incremental JSON syntax and schema-aware logit masker for
//! `generationConfig.responseMimeType = "application/json"` and `responseSchema`.

use std::sync::Arc;

use serde_json::Value;

use crate::tokenizer::ServeTokenizer;

/// Top-level JSON Schema type constraint enforced at the root value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootType {
    Any,
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
}

impl RootType {
    fn from_schema(schema: Option<&Value>) -> Self {
        match schema
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str)
            .map(|t| t.to_ascii_lowercase())
            .as_deref()
        {
            Some("object") => Self::Object,
            Some("array") => Self::Array,
            Some("string") => Self::String,
            Some("number") => Self::Number,
            Some("integer") => Self::Integer,
            Some("boolean") => Self::Boolean,
            _ => Self::Any,
        }
    }

    fn allows_start_byte(self, b: u8) -> bool {
        match self {
            Self::Any => matches!(
                b,
                b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
            ),
            Self::Object => b == b'{',
            Self::Array => b == b'[',
            Self::String => b == b'"',
            Self::Number | Self::Integer => matches!(b, b'-' | b'0'..=b'9'),
            Self::Boolean => matches!(b, b't' | b'f'),
        }
    }
}

/// Incremental JSON logit masker that constrains next-token sampling so the emitted
/// string stays a valid JSON prefix and terminates as valid JSON.
#[derive(Debug, Clone)]
pub struct JsonLogitMask {
    pieces: Arc<Vec<String>>,
    prefix: String,
    state: JsonPrefixState,
    schema: Option<Value>,
    eos_token_id: u32,
}

impl JsonLogitMask {
    pub fn new(tokenizer: &ServeTokenizer, _vocab_size: usize, schema: Option<Value>) -> Self {
        let root_type = RootType::from_schema(schema.as_ref());
        Self {
            pieces: tokenizer.vocab_pieces(),
            prefix: String::new(),
            state: JsonPrefixState::new(root_type),
            schema,
            eos_token_id: tokenizer.eos_token_id(),
        }
    }

    pub fn advance(&mut self, piece: &str) {
        self.prefix.push_str(piece);
        self.state.feed_bytes(piece.as_bytes());
    }

    pub fn is_root_done(&self) -> bool {
        self.state.is_root_done()
    }

    /// True once the generated prefix parses as a complete, valid JSON value
    /// matching the optional top-level schema type and required-key constraints.
    pub fn is_complete(&self) -> bool {
        let trimmed = self.prefix.trim();
        if trimmed.is_empty() {
            return false;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            return false;
        };
        if let Some(ref schema) = self.schema {
            if let Some(expected_type) = schema.get("type").and_then(Value::as_str) {
                let type_ok = match expected_type.to_ascii_lowercase().as_str() {
                    "object" => val.is_object(),
                    "array" => val.is_array(),
                    "string" => val.is_string(),
                    "number" => val.is_number(),
                    "integer" => val.is_i64() || val.is_u64(),
                    "boolean" => val.is_boolean(),
                    _ => true,
                };
                if !type_ok {
                    return false;
                }
            }
            if let Some(req) = schema.get("required").and_then(Value::as_array) {
                if let Some(obj) = val.as_object() {
                    for r in req {
                        if let Some(key) = r.as_str() {
                            if !obj.contains_key(key) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Mask disallowed token logits to `-inf` in place.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        // Once the root JSON value is closed, no non-whitespace token can extend it further.
        // Force EOS so generation terminates cleanly instead of looping on whitespace even
        // if a schema `required` key was not satisfied.
        if self.state.is_root_done() {
            let eos = self.eos_token_id as usize;
            if eos < logits.len() {
                for (i, logit) in logits.iter_mut().enumerate() {
                    if i != eos {
                        *logit = f32::NEG_INFINITY;
                    }
                }
            }
            return;
        }

        let complete = self.is_complete();
        let mut any_allowed = false;
        let mut allowed = vec![false; logits.len()];

        for (id, allow) in allowed.iter_mut().enumerate() {
            if id as u32 == self.eos_token_id {
                if complete {
                    *allow = true;
                    any_allowed = true;
                }
                continue;
            }
            let Some(piece) = self.pieces.get(id) else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            let mut probe = self.state.clone();
            if probe.feed_bytes(piece.as_bytes()) {
                *allow = true;
                any_allowed = true;
            }
        }

        if any_allowed {
            for (i, logit) in logits.iter_mut().enumerate() {
                if !allowed[i] {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ctx {
    ObjExpectKeyOrEnd,
    ObjExpectKey,
    ObjExpectColon,
    ObjExpectValue,
    ObjExpectCommaOrEnd,
    ArrExpectValueOrEnd,
    ArrExpectValue,
    ArrExpectCommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrDest {
    ObjKey,
    Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    DotStart,
    FracDigits,
    ExpStart,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenState {
    Idle,
    InString {
        dest: StrDest,
        escaped: bool,
        hex_rem: u8,
    },
    InLiteral {
        lit: &'static [u8],
        pos: usize,
    },
    InNumber {
        phase: NumPhase,
        integer_only: bool,
    },
}

/// Lightweight, cloneable incremental JSON prefix parser state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonPrefixState {
    stack: Vec<Ctx>,
    expecting_root: bool,
    root_done: bool,
    root_type: RootType,
    tok: TokenState,
    invalid: bool,
}

impl JsonPrefixState {
    pub fn new(root_type: RootType) -> Self {
        Self {
            stack: Vec::new(),
            expecting_root: true,
            root_done: false,
            root_type,
            tok: TokenState::Idle,
            invalid: false,
        }
    }

    /// True once the root JSON value is syntactically closed and cannot be extended
    /// with any further non-whitespace tokens.
    pub fn is_root_done(&self) -> bool {
        self.root_done && !self.invalid
    }

    /// Incrementally feed a slice of UTF-8 bytes; returns `true` iff the resulting
    /// prefix remains a valid JSON prefix.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.invalid {
            return false;
        }
        for &b in bytes {
            if !self.feed_byte(b) {
                self.invalid = true;
                return false;
            }
        }
        true
    }

    fn feed_byte(&mut self, b: u8) -> bool {
        match self.tok {
            TokenState::InString {
                dest,
                mut escaped,
                mut hex_rem,
            } => {
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    hex_rem -= 1;
                    self.tok = TokenState::InString {
                        dest,
                        escaped,
                        hex_rem,
                    };
                    return true;
                }
                if escaped {
                    escaped = false;
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => hex_rem = 4,
                        _ => return false,
                    }
                    self.tok = TokenState::InString {
                        dest,
                        escaped,
                        hex_rem,
                    };
                    return true;
                }
                if b == b'\\' {
                    self.tok = TokenState::InString {
                        dest,
                        escaped: true,
                        hex_rem: 0,
                    };
                    true
                } else if b == b'"' {
                    self.tok = TokenState::Idle;
                    match dest {
                        StrDest::ObjKey => {
                            if let Some(top) = self.stack.last_mut() {
                                *top = Ctx::ObjExpectColon;
                            } else {
                                return false;
                            }
                        }
                        StrDest::Value => {
                            if self.stack.is_empty() {
                                self.root_done = true;
                            }
                        }
                    }
                    true
                } else {
                    b >= 0x20
                }
            }
            TokenState::InLiteral { lit, mut pos } => {
                if b != lit[pos] {
                    return false;
                }
                pos += 1;
                if pos == lit.len() {
                    self.tok = TokenState::Idle;
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                } else {
                    self.tok = TokenState::InLiteral { lit, pos };
                }
                true
            }
            TokenState::InNumber {
                phase,
                integer_only,
            } => {
                let next_phase = match phase {
                    NumPhase::AfterMinus => match b {
                        b'0' => Some(NumPhase::Zero),
                        b'1'..=b'9' => Some(NumPhase::IntDigits),
                        _ => return false,
                    },
                    NumPhase::Zero => match b {
                        b'.' if !integer_only => Some(NumPhase::DotStart),
                        b'e' | b'E' if !integer_only => Some(NumPhase::ExpStart),
                        _ => None,
                    },
                    NumPhase::IntDigits => match b {
                        b'0'..=b'9' => Some(NumPhase::IntDigits),
                        b'.' if !integer_only => Some(NumPhase::DotStart),
                        b'e' | b'E' if !integer_only => Some(NumPhase::ExpStart),
                        _ => None,
                    },
                    NumPhase::DotStart => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::FracDigits)
                        } else {
                            return false;
                        }
                    }
                    NumPhase::FracDigits => match b {
                        b'0'..=b'9' => Some(NumPhase::FracDigits),
                        b'e' | b'E' => Some(NumPhase::ExpStart),
                        _ => None,
                    },
                    NumPhase::ExpStart => match b {
                        b'+' | b'-' => Some(NumPhase::ExpSign),
                        b'0'..=b'9' => Some(NumPhase::ExpDigits),
                        _ => return false,
                    },
                    NumPhase::ExpSign => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::ExpDigits)
                        } else {
                            return false;
                        }
                    }
                    NumPhase::ExpDigits => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::ExpDigits)
                        } else {
                            None
                        }
                    }
                };
                if let Some(np) = next_phase {
                    self.tok = TokenState::InNumber {
                        phase: np,
                        integer_only,
                    };
                    true
                } else {
                    // Number terminated on delimiter byte `b`; finish scalar and process `b` in Idle.
                    self.tok = TokenState::Idle;
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                    self.feed_idle_byte(b)
                }
            }
            TokenState::Idle => self.feed_idle_byte(b),
        }
    }

    fn feed_idle_byte(&mut self, b: u8) -> bool {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            return true;
        }
        if self.root_done {
            return false;
        }
        if self.expecting_root {
            if !self.root_type.allows_start_byte(b) {
                return false;
            }
            self.expecting_root = false;
            let integer_only = self.root_type == RootType::Integer;
            return self.start_value(b, integer_only);
        }

        let Some(&top) = self.stack.last() else {
            return false;
        };
        match top {
            Ctx::ObjExpectKeyOrEnd => {
                if b == b'}' {
                    self.stack.pop();
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                    true
                } else if b == b'"' {
                    self.tok = TokenState::InString {
                        dest: StrDest::ObjKey,
                        escaped: false,
                        hex_rem: 0,
                    };
                    true
                } else {
                    false
                }
            }
            Ctx::ObjExpectKey => {
                if b == b'"' {
                    self.tok = TokenState::InString {
                        dest: StrDest::ObjKey,
                        escaped: false,
                        hex_rem: 0,
                    };
                    true
                } else {
                    false
                }
            }
            Ctx::ObjExpectColon => {
                if b == b':' {
                    *self.stack.last_mut().unwrap() = Ctx::ObjExpectValue;
                    true
                } else {
                    false
                }
            }
            Ctx::ObjExpectValue => {
                *self.stack.last_mut().unwrap() = Ctx::ObjExpectCommaOrEnd;
                self.start_value(b, false)
            }
            Ctx::ObjExpectCommaOrEnd => {
                if b == b',' {
                    *self.stack.last_mut().unwrap() = Ctx::ObjExpectKey;
                    true
                } else if b == b'}' {
                    self.stack.pop();
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                    true
                } else {
                    false
                }
            }
            Ctx::ArrExpectValueOrEnd => {
                if b == b']' {
                    self.stack.pop();
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                    true
                } else {
                    *self.stack.last_mut().unwrap() = Ctx::ArrExpectCommaOrEnd;
                    self.start_value(b, false)
                }
            }
            Ctx::ArrExpectValue => {
                *self.stack.last_mut().unwrap() = Ctx::ArrExpectCommaOrEnd;
                self.start_value(b, false)
            }
            Ctx::ArrExpectCommaOrEnd => {
                if b == b',' {
                    *self.stack.last_mut().unwrap() = Ctx::ArrExpectValue;
                    true
                } else if b == b']' {
                    self.stack.pop();
                    if self.stack.is_empty() {
                        self.root_done = true;
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    fn start_value(&mut self, b: u8, integer_only: bool) -> bool {
        match b {
            b'{' => {
                self.stack.push(Ctx::ObjExpectKeyOrEnd);
                true
            }
            b'[' => {
                self.stack.push(Ctx::ArrExpectValueOrEnd);
                true
            }
            b'"' => {
                self.tok = TokenState::InString {
                    dest: StrDest::Value,
                    escaped: false,
                    hex_rem: 0,
                };
                true
            }
            b't' => {
                self.tok = TokenState::InLiteral {
                    lit: b"true",
                    pos: 1,
                };
                true
            }
            b'f' => {
                self.tok = TokenState::InLiteral {
                    lit: b"false",
                    pos: 1,
                };
                true
            }
            b'n' => {
                self.tok = TokenState::InLiteral {
                    lit: b"null",
                    pos: 1,
                };
                true
            }
            b'-' => {
                self.tok = TokenState::InNumber {
                    phase: NumPhase::AfterMinus,
                    integer_only,
                };
                true
            }
            b'0' => {
                self.tok = TokenState::InNumber {
                    phase: NumPhase::Zero,
                    integer_only,
                };
                true
            }
            b'1'..=b'9' => {
                self.tok = TokenState::InNumber {
                    phase: NumPhase::IntDigits,
                    integer_only,
                };
                true
            }
            _ => false,
        }
    }
}

/// Deterministic incremental JSON prefix validator.
///
/// Returns `true` iff `s` can be extended to a valid JSON value (or object if `require_object` is true).
pub fn is_valid_json_prefix(s: &str, require_object: bool) -> bool {
    let mut state = JsonPrefixState::new(if require_object {
        RootType::Object
    } else {
        RootType::Any
    });
    state.feed_bytes(s.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_prefix_validator_accepts_valid_and_rejects_invalid() {
        assert!(is_valid_json_prefix("{\"a\": 1", true));
        assert!(is_valid_json_prefix("{\"a\": \"hel", true));
        assert!(is_valid_json_prefix("{\"a\": true, \"b\": [1, 2]}", true));
        assert!(!is_valid_json_prefix("hello world", true));
        assert!(!is_valid_json_prefix("[1, 2]", true));
        assert!(!is_valid_json_prefix("{123}", true));
        assert!(!is_valid_json_prefix("{\"a\": 1,}", true));
        assert!(!is_valid_json_prefix("[1,]", false));
        assert!(is_valid_json_prefix("{}", true));
        assert!(is_valid_json_prefix("[]", false));
    }

    #[test]
    fn json_logit_mask_forces_valid_json_generation() {
        let tok = ServeTokenizer::byte_fallback(256);
        let schema = serde_json::json!({"type": "object"});
        let mut mask = JsonLogitMask::new(&tok, 256, Some(schema));

        // Bias logits toward invalid non-JSON text ('A' = 65); mask must force '{' (123).
        let mut logits = vec![0.0f32; 256];
        logits[65] = 100.0;
        mask.apply_to_logits(&mut logits);
        assert!(logits[65].is_infinite() && logits[65].is_sign_negative());
        assert!(logits[b'{' as usize].is_finite());

        mask.advance("{\"ok\":true}");
        assert!(mask.is_complete());
    }

    #[test]
    fn json_logit_mask_enforces_non_object_root_types_and_avoids_required_key_deadlock() {
        let tok = ServeTokenizer::byte_fallback(256);

        // Array schema must reject '{' and allow '['.
        let arr_mask = JsonLogitMask::new(&tok, 256, Some(serde_json::json!({"type": "array"})));
        let mut logits = vec![0.0f32; 256];
        arr_mask.apply_to_logits(&mut logits);
        assert!(logits[b'[' as usize].is_finite());
        assert!(logits[b'{' as usize].is_infinite());

        // Boolean schema must allow 't'/'f' and reject '{' and '['.
        let bool_mask = JsonLogitMask::new(&tok, 256, Some(serde_json::json!({"type": "boolean"})));
        let mut logits = vec![0.0f32; 256];
        bool_mask.apply_to_logits(&mut logits);
        assert!(logits[b't' as usize].is_finite());
        assert!(logits[b'f' as usize].is_finite());
        assert!(logits[b'{' as usize].is_infinite());

        // Integer schema must allow digits and reject '.' after leading digit,
        // without reporting `is_root_done()` after the first digit.
        let mut int_mask =
            JsonLogitMask::new(&tok, 256, Some(serde_json::json!({"type": "integer"})));
        int_mask.advance("4");
        assert!(int_mask.is_complete());
        assert!(!int_mask.is_root_done());
        let mut logits = vec![0.0f32; 256];
        int_mask.apply_to_logits(&mut logits);
        assert!(logits[b'2' as usize].is_finite());
        assert!(logits[b'.' as usize].is_infinite());

        // Required-key missing on closed root `{}` must allow EOS rather than looping on whitespace.
        let mut req_mask = JsonLogitMask::new(
            &tok,
            256,
            Some(serde_json::json!({"type": "object", "required": ["answer"]})),
        );
        req_mask.advance("{}");
        assert!(req_mask.is_root_done());
        assert!(!req_mask.is_complete());
        let mut logits = vec![0.0f32; 256];
        req_mask.apply_to_logits(&mut logits);
        assert!(logits[tok.eos_token_id() as usize].is_finite());
        assert!(logits[b' ' as usize].is_infinite());

        // Vocab pieces table is cached once on ServeTokenizer and shared across masks.
        assert!(Arc::ptr_eq(&arr_mask.pieces, &bool_mask.pieces));
    }
}
