//! Native `v1` tokenizer artifact format (`tokenizer.json`) and structural validation.

use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

/// Raised when a loaded `tokenizer.json` is structurally invalid or cannot be read/written.
#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("invalid tokenizer format: {0}")]
    InvalidFormat(String),
    #[error("tokenizer I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("tokenizer JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// On-disk `v1` tokenizer JSON schema.
///
/// Field declaration order is alphabetical (`digit_group`, `merges`, `special_tokens`, `version`)
/// so `serde_json::to_string_pretty` emits canonical sorted-key JSON with LF (`\n`) line endings
/// bit-identically on macOS, Linux, and Windows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerFormat {
    /// Digit pre-token cap (default 1 = StarCoder2/Llama 3 style).
    pub digit_group: i64,
    /// Ordered BPE merges as `[left_id, right_id]` parent pairs;
    /// merge `m` produces token id `special_tokens.len() + 256 + m`.
    pub merges: Vec<Vec<i64>>,
    /// Reserved special tokens, ids `0..len`. Index 0 is EOS/document separator.
    pub special_tokens: Vec<String>,
    /// On-disk schema version (must be `1`).
    pub version: i64,
}

impl TokenizerFormat {
    /// The only on-disk schema version this build understands.
    pub const SUPPORTED_VERSION: i64 = 1;
    /// The reserved EOS / document-separator token, fixed at id 0.
    pub const EOS_TOKEN: &'static str = "<|endoftext|>";

    pub fn new(special_tokens: Vec<String>, digit_group: i64, merges: Vec<Vec<i64>>) -> Self {
        Self {
            digit_group,
            merges,
            special_tokens,
            version: Self::SUPPORTED_VERSION,
        }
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
                "unsupported version {} (this build supports version {})",
                self.version,
                Self::SUPPORTED_VERSION
            )));
        }
        if self.digit_group <= 0 {
            return Err(TokenizerError::InvalidFormat(format!(
                "digit_group must be positive, got {}",
                self.digit_group
            )));
        }
        match self.special_tokens.first().map(String::as_str) {
            Some(Self::EOS_TOKEN) => {}
            other => {
                let got = match other {
                    Some(s) => format!("\"{s}\""),
                    None => "none".to_string(),
                };
                return Err(TokenizerError::InvalidFormat(format!(
                    "special_tokens[0] must be \"{}\" (the reserved EOS/id 0), got {}",
                    Self::EOS_TOKEN,
                    got
                )));
            }
        }
        let base_offset = (self.special_tokens.len() + 256) as i64;
        for (m, pair) in self.merges.iter().enumerate() {
            if pair.len() != 2 {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {m} must have exactly 2 ids, got {}",
                    pair.len()
                )));
            }
            let ceiling = base_offset + m as i64;
            for &id in pair {
                if id < 0 || id >= ceiling {
                    return Err(TokenizerError::InvalidFormat(format!(
                        "merge {m} references out-of-range id {id} (valid range 0..<{ceiling})"
                    )));
                }
            }
        }
        Ok(())
    }
}
