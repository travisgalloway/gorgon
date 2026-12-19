//! Standard HuggingFace `tokenizer.json` (version `"1.0"`) and companion
//! `tokenizer_config.json` artifact format, canonical serialization, and validation.

use crate::pretokenizer::option_a_pattern;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Raised when a loaded `tokenizer.json` is structurally invalid or cannot be read/written.
#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("invalid tokenizer format: {0}")]
    InvalidFormat(String),
    #[error("tokenizer engine error: {0}")]
    Engine(String),
    #[error("tokenizer I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("tokenizer JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Default 16 reserved special tokens (IDs `0..16`) for Gorgon v2.
pub const DEFAULT_SPECIAL_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<mask|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

/// Pretrain EOS / document separator token, fixed at ID 0.
pub const EOS_TOKEN: &str = "<|endoftext|>";
/// ChatML turn-end token (chat EOS in `tokenizer_config.json`), fixed at ID 9.
pub const CHAT_EOS_TOKEN: &str = "<|im_end|>";
/// Maximum supported vocabulary size for the uint16 shard packing path.
pub const MAX_VOCAB_SIZE: usize = 65536;

/// Canonical GPT-2 `bytes_to_unicode()` table mapping each raw byte `0..=255`
/// to a distinct printable Unicode scalar value (never ASCII space `0x20`).
pub fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut used = [false; 256];
    for b in 33u8..=126 {
        map[b as usize] = b as char;
        used[b as usize] = true;
    }
    for b in 161u8..=172 {
        map[b as usize] = b as char;
        used[b as usize] = true;
    }
    for b in 174u8..=255 {
        map[b as usize] = b as char;
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0usize..256 {
        if !used[b] {
            map[b] = char::from_u32(256 + n).expect("valid unicode scalar");
            n += 1;
        }
    }
    map
}

/// Encode raw bytes into their GPT-2 ByteLevel Unicode representation.
pub fn bytes_to_bytelevel_string(bytes: &[u8]) -> String {
    let table = bytes_to_unicode();
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(table[b as usize]);
    }
    out
}

/// Standard HF `AddedToken` entry (fields in alphabetical order for canonical JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfAddedToken {
    pub content: String,
    pub id: u32,
    pub lstrip: bool,
    pub normalized: bool,
    pub rstrip: bool,
    pub single_word: bool,
    pub special: bool,
}

/// Standard HF `ByteLevel` decoder (fields in alphabetical order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfByteLevelDecoder {
    pub add_prefix_space: bool,
    pub trim_offsets: bool,
    #[serde(rename = "type")]
    pub decoder_type: String,
    pub use_regex: bool,
}

impl Default for HfByteLevelDecoder {
    fn default() -> Self {
        Self {
            add_prefix_space: true,
            trim_offsets: true,
            decoder_type: "ByteLevel".to_string(),
            use_regex: true,
        }
    }
}

/// Standard HF `Split` pattern wrapper (`{"Regex": "..."}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfRegexPattern {
    #[serde(rename = "Regex")]
    pub regex: String,
}

/// Pre-tokenizer item inside `Sequence` (either `Split` or `ByteLevel`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum HfPreTokenizerItem {
    Split {
        behavior: String,
        invert: bool,
        pattern: HfRegexPattern,
    },
    ByteLevel {
        add_prefix_space: bool,
        trim_offsets: bool,
        use_regex: bool,
    },
}

/// Standard HF `Sequence` pre-tokenizer (fields in alphabetical order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfPreTokenizerSequence {
    pub pretokenizers: Vec<HfPreTokenizerItem>,
    #[serde(rename = "type")]
    pub pretokenizer_type: String,
}

/// Standard HF `BPE` model section (fields in alphabetical order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfBpeModel {
    pub byte_fallback: bool,
    pub dropout: Option<u32>,
    pub end_of_word_suffix: Option<String>,
    pub fuse_unk: bool,
    pub ignore_merges: bool,
    pub merges: Vec<String>,
    #[serde(rename = "type")]
    pub model_type: String,
    pub unk_token: Option<String>,
    pub vocab: BTreeMap<String, u32>,
}

/// Standard HuggingFace `tokenizer.json` schema (version `"1.0"`).
///
/// Field declaration order is strictly alphabetical so `serde_json::to_string_pretty`
/// emits canonical sorted-key JSON with LF (`\n`) line endings bit-identically on
/// macOS, Linux, and Windows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerFormat {
    pub added_tokens: Vec<HfAddedToken>,
    pub decoder: HfByteLevelDecoder,
    pub model: HfBpeModel,
    pub normalizer: Option<serde_json::Value>,
    pub padding: Option<serde_json::Value>,
    pub post_processor: Option<serde_json::Value>,
    pub pre_tokenizer: HfPreTokenizerSequence,
    pub truncation: Option<serde_json::Value>,
    pub version: String,
}

/// Added-token entry in companion `tokenizer_config.json` (fields in alphabetical order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfigAddedToken {
    pub content: String,
    pub lstrip: bool,
    pub normalized: bool,
    pub rstrip: bool,
    pub single_word: bool,
    pub special: bool,
}

/// Companion HuggingFace `tokenizer_config.json` (fields in alphabetical order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfig {
    pub added_tokens_decoder: BTreeMap<String, TokenizerConfigAddedToken>,
    pub bos_token: Option<String>,
    pub clean_up_tokenization_spaces: bool,
    pub eos_token: String,
    pub model_max_length: usize,
    pub pad_token: String,
    pub tokenizer_class: String,
    pub unk_token: Option<String>,
}

impl TokenizerConfig {
    /// Serialize to canonical sorted-key LF JSON string.
    pub fn to_canonical_json(&self) -> Result<String, TokenizerError> {
        let s = serde_json::to_string_pretty(self)?;
        Ok(s.replace("\r\n", "\n"))
    }

    /// Write canonical sorted-key LF `tokenizer_config.json` to `path`.
    pub fn save(&self, path: &Path) -> Result<(), TokenizerError> {
        let json = self.to_canonical_json()?;
        std::fs::write(path, json.as_bytes())?;
        Ok(())
    }
}

impl TokenizerFormat {
    /// Supported HF `tokenizer.json` schema version.
    pub const SUPPORTED_VERSION: &'static str = "1.0";
    /// Reserved EOS / document-separator token, fixed at ID 0.
    pub const EOS_TOKEN: &'static str = EOS_TOKEN;

    /// Build a standard HF `tokenizer.json` from special tokens, `digit_group`,
    /// and ordered ByteLevel `(left, right)` merge pairs.
    pub fn from_token_merges(
        special_tokens: Vec<String>,
        digit_group: usize,
        merges: Vec<(String, String)>,
    ) -> Result<Self, TokenizerError> {
        if digit_group == 0 {
            return Err(TokenizerError::InvalidFormat(
                "digit_group must be positive, got 0".to_string(),
            ));
        }

        let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
        let mut added_tokens: Vec<HfAddedToken> = Vec::with_capacity(special_tokens.len());

        for (idx, tok) in special_tokens.iter().enumerate() {
            let id = idx as u32;
            if vocab.insert(tok.clone(), id).is_some() {
                return Err(TokenizerError::InvalidFormat(format!(
                    "duplicate special token \"{tok}\""
                )));
            }
            added_tokens.push(HfAddedToken {
                content: tok.clone(),
                id,
                lstrip: false,
                normalized: false,
                rstrip: false,
                single_word: false,
                special: true,
            });
        }

        let byte_table = bytes_to_unicode();
        let mut next_id = special_tokens.len() as u32;
        for ch in byte_table {
            let s = ch.to_string();
            if vocab.insert(s, next_id).is_some() {
                return Err(TokenizerError::InvalidFormat(format!(
                    "base byte character '{ch}' collides with special token"
                )));
            }
            next_id += 1;
        }

        let mut merge_strings: Vec<String> = Vec::with_capacity(merges.len());
        for (left, right) in merges {
            if !vocab.contains_key(&left) || !vocab.contains_key(&right) {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge ({left:?}, {right:?}) references unknown token"
                )));
            }
            let merged = format!("{left}{right}");
            if let std::collections::btree_map::Entry::Vacant(e) = vocab.entry(merged) {
                e.insert(next_id);
                next_id += 1;
            }
            merge_strings.push(format!("{left} {right}"));
        }

        let pattern = option_a_pattern(digit_group);
        let fmt = Self {
            added_tokens,
            decoder: HfByteLevelDecoder::default(),
            model: HfBpeModel {
                byte_fallback: false,
                dropout: None,
                end_of_word_suffix: None,
                fuse_unk: false,
                ignore_merges: false,
                merges: merge_strings,
                model_type: "BPE".to_string(),
                unk_token: None,
                vocab,
            },
            normalizer: None,
            padding: None,
            post_processor: None,
            pre_tokenizer: HfPreTokenizerSequence {
                pretokenizers: vec![
                    HfPreTokenizerItem::Split {
                        behavior: "Isolated".to_string(),
                        invert: false,
                        pattern: HfRegexPattern { regex: pattern },
                    },
                    HfPreTokenizerItem::ByteLevel {
                        add_prefix_space: false,
                        trim_offsets: true,
                        use_regex: false,
                    },
                ],
                pretokenizer_type: "Sequence".to_string(),
            },
            truncation: None,
            version: Self::SUPPORTED_VERSION.to_string(),
        };
        fmt.validate()?;
        Ok(fmt)
    }

    /// Build a standard HF `tokenizer.json` from special tokens, `digit_group`,
    /// and ordered integer `[left_id, right_id]` merges (positional ID layout:
    /// `0..special_count` specials, `special_count..special_count+256` base bytes,
    /// `special_count+256..` merges).
    pub fn from_id_merges(
        special_tokens: Vec<String>,
        digit_group: usize,
        id_merges: &[[usize; 2]],
    ) -> Result<Self, TokenizerError> {
        let sc = special_tokens.len();
        let base_offset = sc + 256;
        let byte_table = bytes_to_unicode();

        let mut id_to_str: Vec<String> = Vec::with_capacity(base_offset + id_merges.len());
        for s in &special_tokens {
            id_to_str.push(s.clone());
        }
        for ch in byte_table {
            id_to_str.push(ch.to_string());
        }

        let mut token_merges: Vec<(String, String)> = Vec::with_capacity(id_merges.len());
        for (m, &[a, b]) in id_merges.iter().enumerate() {
            let ceiling = base_offset + m;
            if a >= ceiling || b >= ceiling {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {m} references out-of-range id ({a}, {b}) (valid range 0..<{ceiling})"
                )));
            }
            let left = id_to_str[a].clone();
            let right = id_to_str[b].clone();
            let merged = format!("{left}{right}");
            id_to_str.push(merged);
            token_merges.push((left, right));
        }

        Self::from_token_merges(special_tokens, digit_group, token_merges)
    }

    /// Return the total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.model.vocab.len()
    }

    /// Return the companion `tokenizer_config.json` path next to `tokenizer_json_path`.
    pub fn companion_config_path(tokenizer_json_path: &Path) -> PathBuf {
        match tokenizer_json_path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join("tokenizer_config.json"),
            _ => PathBuf::from("tokenizer_config.json"),
        }
    }

    /// Build the companion `tokenizer_config.json` for this tokenizer.
    pub fn to_tokenizer_config(&self) -> TokenizerConfig {
        let mut added_tokens_decoder = BTreeMap::new();
        let mut has_chat_eos = false;
        for tok in &self.added_tokens {
            if tok.content == CHAT_EOS_TOKEN {
                has_chat_eos = true;
            }
            added_tokens_decoder.insert(
                tok.id.to_string(),
                TokenizerConfigAddedToken {
                    content: tok.content.clone(),
                    lstrip: tok.lstrip,
                    normalized: tok.normalized,
                    rstrip: tok.rstrip,
                    single_word: tok.single_word,
                    special: tok.special,
                },
            );
        }

        TokenizerConfig {
            added_tokens_decoder,
            bos_token: None,
            clean_up_tokenization_spaces: false,
            eos_token: if has_chat_eos {
                CHAT_EOS_TOKEN.to_string()
            } else {
                EOS_TOKEN.to_string()
            },
            model_max_length: 131072,
            pad_token: EOS_TOKEN.to_string(),
            tokenizer_class: "PreTrainedTokenizerFast".to_string(),
            unk_token: None,
        }
    }

    /// Infer `digit_group` from the `Split` regex pattern (defaults to `1`).
    pub fn digit_group(&self) -> usize {
        for item in &self.pre_tokenizer.pretokenizers {
            if let HfPreTokenizerItem::Split { pattern, .. } = item {
                if let Some(idx) = pattern.regex.find(r"\p{N}{1,") {
                    let rest = &pattern.regex[idx + r"\p{N}{1,".len()..];
                    if let Some(end) = rest.find('}') {
                        if let Ok(dg) = rest[..end].parse::<usize>() {
                            return dg;
                        }
                    }
                }
            }
        }
        1
    }

    /// Serialize to canonical sorted-key LF JSON string.
    pub fn to_canonical_json(&self) -> Result<String, TokenizerError> {
        let s = serde_json::to_string_pretty(self)?;
        Ok(s.replace("\r\n", "\n"))
    }

    /// Write canonical sorted-key LF `tokenizer.json` to `path`.
    pub fn save(&self, path: &Path) -> Result<(), TokenizerError> {
        let json = self.to_canonical_json()?;
        std::fs::write(path, json.as_bytes())?;
        Ok(())
    }

    /// Write both `tokenizer.json` (at `path`) and companion `tokenizer_config.json`
    /// in the same directory.
    pub fn save_with_config(&self, path: &Path) -> Result<PathBuf, TokenizerError> {
        self.save(path)?;
        let cfg_path = Self::companion_config_path(path);
        self.to_tokenizer_config().save(&cfg_path)?;
        Ok(cfg_path)
    }

    /// Load `tokenizer.json` from `path` (does not automatically call `validate()`).
    pub fn load(path: &Path) -> Result<Self, TokenizerError> {
        let data = std::fs::read(path)?;
        let fmt: Self = serde_json::from_slice(&data)?;
        Ok(fmt)
    }

    /// Enforce structural invariants so corrupt artifacts fail deterministically.
    pub fn validate(&self) -> Result<(), TokenizerError> {
        if self.version != Self::SUPPORTED_VERSION {
            return Err(TokenizerError::InvalidFormat(format!(
                "unsupported version {:?} (this build supports version {:?})",
                self.version,
                Self::SUPPORTED_VERSION
            )));
        }
        if self.model.model_type != "BPE" {
            return Err(TokenizerError::InvalidFormat(format!(
                "unsupported model.type {:?} (expected \"BPE\")",
                self.model.model_type
            )));
        }
        if self.pre_tokenizer.pretokenizer_type != "Sequence" {
            return Err(TokenizerError::InvalidFormat(format!(
                "unsupported pre_tokenizer.type {:?} (expected \"Sequence\")",
                self.pre_tokenizer.pretokenizer_type
            )));
        }
        if self.decoder.decoder_type != "ByteLevel" {
            return Err(TokenizerError::InvalidFormat(format!(
                "unsupported decoder.type {:?} (expected \"ByteLevel\")",
                self.decoder.decoder_type
            )));
        }

        let vocab_size = self.model.vocab.len();
        if vocab_size == 0 {
            return Err(TokenizerError::InvalidFormat(
                "model.vocab must not be empty".to_string(),
            ));
        }
        if vocab_size > MAX_VOCAB_SIZE {
            return Err(TokenizerError::InvalidFormat(format!(
                "vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE} for uint16 packing"
            )));
        }

        // Verify <|endoftext|> is fixed at ID 0 in both added_tokens and model.vocab.
        match self.added_tokens.iter().find(|t| t.id == 0) {
            Some(tok) if tok.content == Self::EOS_TOKEN => {}
            Some(tok) => {
                return Err(TokenizerError::InvalidFormat(format!(
                    "added_tokens id 0 must be \"{}\" (the reserved EOS/id 0), got \"{}\"",
                    Self::EOS_TOKEN,
                    tok.content
                )));
            }
            None => {
                return Err(TokenizerError::InvalidFormat(format!(
                    "added_tokens missing reserved EOS token \"{}\" at id 0",
                    Self::EOS_TOKEN
                )));
            }
        }
        if self.model.vocab.get(Self::EOS_TOKEN).copied() != Some(0) {
            return Err(TokenizerError::InvalidFormat(format!(
                "model.vocab[\"{}\"] must be 0",
                Self::EOS_TOKEN
            )));
        }

        // Verify all added_tokens have unique valid IDs matching model.vocab.
        let mut seen_added_ids = HashSet::with_capacity(self.added_tokens.len());
        for tok in &self.added_tokens {
            if !seen_added_ids.insert(tok.id) {
                return Err(TokenizerError::InvalidFormat(format!(
                    "duplicate added_tokens id {}",
                    tok.id
                )));
            }
            if (tok.id as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(format!(
                    "added_token {:?} id {} out of range 0..<{vocab_size}",
                    tok.content, tok.id
                )));
            }
            if self.model.vocab.get(&tok.content).copied() != Some(tok.id) {
                return Err(TokenizerError::InvalidFormat(format!(
                    "added_token {:?} id {} disagrees with model.vocab",
                    tok.content, tok.id
                )));
            }
        }

        // Verify model.vocab IDs are unique and in 0..vocab_size.
        let mut seen_vocab_ids = HashSet::with_capacity(vocab_size);
        for (tok, &id) in &self.model.vocab {
            if (id as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(format!(
                    "vocab token {tok:?} has out-of-range id {id} (vocab_size={vocab_size})"
                )));
            }
            if !seen_vocab_ids.insert(id) {
                return Err(TokenizerError::InvalidFormat(format!(
                    "duplicate vocab id {id}"
                )));
            }
        }

        // Verify Split pretokenizer regex exists and compiles.
        let mut has_split = false;
        let mut has_bytelevel = false;
        for item in &self.pre_tokenizer.pretokenizers {
            match item {
                HfPreTokenizerItem::Split { pattern, .. } => {
                    has_split = true;
                    if pattern.regex.is_empty() {
                        return Err(TokenizerError::InvalidFormat(
                            "pre_tokenizer Split regex must not be empty".to_string(),
                        ));
                    }
                    if let Err(e) = regex::Regex::new(&pattern.regex) {
                        return Err(TokenizerError::InvalidFormat(format!(
                            "invalid pre_tokenizer Split regex: {e}"
                        )));
                    }
                }
                HfPreTokenizerItem::ByteLevel { .. } => {
                    has_bytelevel = true;
                }
            }
        }
        if !has_split || !has_bytelevel {
            return Err(TokenizerError::InvalidFormat(
                "pre_tokenizer Sequence must contain both Split and ByteLevel".to_string(),
            ));
        }

        // Verify every merge is unique, references valid tokens in model.vocab,
        // and produces a valid token.
        let mut seen_merges: HashSet<&str> = HashSet::with_capacity(self.model.merges.len());
        for (idx, merge) in self.model.merges.iter().enumerate() {
            if !seen_merges.insert(merge.as_str()) {
                return Err(TokenizerError::InvalidFormat(format!(
                    "duplicate merge {idx} ({merge:?})"
                )));
            }
            let mut parts = merge.split(' ');
            let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} ({merge:?}) must be exactly two space-separated tokens"
                )));
            };
            if left.is_empty() || right.is_empty() {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} ({merge:?}) contains empty token"
                )));
            }
            let Some(&left_id) = self.model.vocab.get(left) else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} left token {left:?} missing from model.vocab"
                )));
            };
            let Some(&right_id) = self.model.vocab.get(right) else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} right token {right:?} missing from model.vocab"
                )));
            };
            let merged = format!("{left}{right}");
            let Some(&merged_id) = self.model.vocab.get(&merged) else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} result {merged:?} missing from model.vocab"
                )));
            };
            if merged_id <= left_id || merged_id <= right_id {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {idx} result {merged:?} (id {merged_id}) must have id > parents ({left_id}, {right_id})"
                )));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn default_specials() -> Vec<String> {
        DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    #[test]
    fn bytes_to_unicode_is_bijection_without_ascii_space() {
        let table = bytes_to_unicode();
        let unique: HashSet<char> = table.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert!(!unique.contains(&' '));
    }

    #[test]
    fn canonical_hf_format_and_companion_config() {
        let sc = DEFAULT_SPECIAL_TOKENS.len();
        let space_id = sc + 32;
        let base = sc + 256;
        let seeded = [
            [space_id, space_id],
            [base, base],
            [base + 1, base + 1],
            [base + 2, base + 1],
            [base + 2, base + 2],
        ];

        let fmt = TokenizerFormat::from_id_merges(default_specials(), 1, &seeded).unwrap();
        assert_eq!(fmt.version, "1.0");
        assert_eq!(fmt.vocab_size(), sc + 256 + 5);
        assert_eq!(
            fmt.model.merges,
            vec![
                "Ġ Ġ",
                "ĠĠ ĠĠ",
                "ĠĠĠĠ ĠĠĠĠ",
                "ĠĠĠĠĠĠĠĠ ĠĠĠĠ",
                "ĠĠĠĠĠĠĠĠ ĠĠĠĠĠĠĠĠ"
            ]
        );
        assert_eq!(fmt.added_tokens.len(), 16);
        assert_eq!(fmt.added_tokens[0].content, "<|endoftext|>");
        assert_eq!(fmt.added_tokens[9].content, "<|im_end|>");

        let json = fmt.to_canonical_json().unwrap();
        assert!(!json.contains('\r'));

        let tmp = TempDir::new().unwrap();
        let tok_path = tmp.path().join("tokenizer.json");
        let cfg_path = fmt.save_with_config(&tok_path).unwrap();
        assert!(cfg_path.ends_with("tokenizer_config.json"));

        let loaded = TokenizerFormat::load(&tok_path).unwrap();
        loaded.validate().unwrap();
        assert_eq!(loaded, fmt);

        let cfg_raw = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(!cfg_raw.contains('\r'));
        let cfg: TokenizerConfig = serde_json::from_str(&cfg_raw).unwrap();
        assert_eq!(cfg.eos_token, "<|im_end|>");
        assert_eq!(cfg.pad_token, "<|endoftext|>");
        assert_eq!(cfg.tokenizer_class, "PreTrainedTokenizerFast");
        assert_eq!(cfg.added_tokens_decoder.len(), 16);
    }

    #[test]
    fn validation_rejects_corrupt_hf_artifacts() {
        // Zero digit_group
        assert!(TokenizerFormat::from_id_merges(default_specials(), 0, &[]).is_err());

        // Missing <|endoftext|> at ID 0
        assert!(TokenizerFormat::from_id_merges(
            vec!["<mask|>".to_string(), "<|endoftext|>".to_string()],
            1,
            &[]
        )
        .is_err());

        // Out-of-range merge ID
        assert!(TokenizerFormat::from_id_merges(default_specials(), 1, &[[99999, 0]]).is_err());

        // Bad version
        let mut bad = TokenizerFormat::from_id_merges(default_specials(), 1, &[]).unwrap();
        bad.version = "2.0".to_string();
        assert!(bad.validate().is_err());

        // Bad merge syntax
        let mut bad_merge = TokenizerFormat::from_id_merges(default_specials(), 1, &[]).unwrap();
        bad_merge.model.merges.push("not_a_pair".to_string());
        assert!(bad_merge.validate().is_err());

        // Duplicate merge
        let sc = DEFAULT_SPECIAL_TOKENS.len();
        let space_id = sc + 32;
        let mut dup_merge =
            TokenizerFormat::from_id_merges(default_specials(), 1, &[[space_id, space_id]])
                .unwrap();
        dup_merge.model.merges.push("Ġ Ġ".to_string());
        assert!(dup_merge.validate().is_err());

        // Vocab > 65536
        let mut oversized = TokenizerFormat::from_id_merges(default_specials(), 1, &[]).unwrap();
        let start = oversized.model.vocab.len() as u32;
        for i in start..=(MAX_VOCAB_SIZE as u32) {
            oversized.model.vocab.insert(format!("tok_{i}"), i);
        }
        assert!(oversized.validate().is_err());
    }
}
