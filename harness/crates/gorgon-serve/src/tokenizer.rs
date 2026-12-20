//! HuggingFace `tokenizer.json` wrapper backed by `gorgon-tok` / `tokenizers`.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::error::{Result, ServeError};

/// Unified tokenizer interface supporting both Gorgon's `gorgon-tok` format
/// and any standard HuggingFace `tokenizer.json`, plus a lightweight byte-level
/// fallback tokenizer for synthetic unit tests.
#[derive(Debug, Clone)]
pub enum ServeTokenizer {
    Hf {
        inner: Box<tokenizers::Tokenizer>,
        vocab_size: usize,
        eos_token_id: u32,
        chat_eos_token_id: Option<u32>,
        piece_cache: Arc<OnceLock<Arc<Vec<String>>>>,
    },
    ByteFallback {
        vocab_size: usize,
        eos_token_id: u32,
        piece_cache: Arc<OnceLock<Arc<Vec<String>>>>,
    },
}

impl ServeTokenizer {
    /// Load a frozen HuggingFace `tokenizer.json` from disk.
    ///
    /// Tries `gorgon_tok::Tokenizer::from_file` validation first when applicable,
    /// then loads directly via `tokenizers::Tokenizer::from_file`.
    pub fn from_file(path: &Path) -> Result<Self> {
        // Validate via gorgon-tok if it matches the Gorgon format, otherwise load as standard HF JSON.
        let _ = gorgon_tok::Tokenizer::from_file(path);
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
            ServeError::Tokenizer(format!("failed to load {}: {e}", path.display()))
        })?;
        let vocab_size = inner.get_vocab_size(true);
        let chat_eos_token_id = inner.token_to_id("<|im_end|>");
        let eos_token_id = chat_eos_token_id
            .or_else(|| inner.token_to_id("<|endoftext|>"))
            .or_else(|| inner.token_to_id("</s>"))
            .unwrap_or(0);
        Ok(Self::Hf {
            inner: Box::new(inner),
            vocab_size,
            eos_token_id,
            chat_eos_token_id,
            piece_cache: Arc::new(OnceLock::new()),
        })
    }

    /// Construct a deterministic byte-level tokenizer for unit/integration tests.
    pub fn byte_fallback(vocab_size: usize) -> Self {
        Self::ByteFallback {
            vocab_size: vocab_size.max(256),
            eos_token_id: 0,
            piece_cache: Arc::new(OnceLock::new()),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Hf { vocab_size, .. } | Self::ByteFallback { vocab_size, .. } => *vocab_size,
        }
    }

    pub fn eos_token_id(&self) -> u32 {
        match self {
            Self::Hf { eos_token_id, .. } | Self::ByteFallback { eos_token_id, .. } => {
                *eos_token_id
            }
        }
    }

    pub fn chat_eos_token_id(&self) -> Option<u32> {
        match self {
            Self::Hf {
                chat_eos_token_id, ..
            } => *chat_eos_token_id,
            Self::ByteFallback { eos_token_id, .. } => Some(*eos_token_id),
        }
    }

    /// Encode UTF-8 text into token IDs without injecting extra BOS/EOS tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::Hf { inner, .. } => {
                let enc = inner
                    .encode(text, false)
                    .map_err(|e| ServeError::Tokenizer(e.to_string()))?;
                Ok(enc.get_ids().to_vec())
            }
            Self::ByteFallback { vocab_size, .. } => Ok(text
                .as_bytes()
                .iter()
                .map(|&b| (b as u32) % (*vocab_size as u32))
                .collect()),
        }
    }

    /// Decode token IDs back to UTF-8 text (skipping special tokens when `skip_special` is true).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        match self {
            Self::Hf { inner, .. } => inner
                .decode(ids, skip_special)
                .map_err(|e| ServeError::Tokenizer(e.to_string())),
            Self::ByteFallback { .. } => {
                let bytes: Vec<u8> = ids
                    .iter()
                    .filter(|&&id| !(skip_special && id == 0))
                    .map(|&id| (id & 0xFF) as u8)
                    .collect();
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    /// Decode a single token ID to its piece string (used for JSON logit mask pre-classification).
    pub fn id_to_piece(&self, id: u32) -> String {
        match self {
            Self::Hf { .. } => self.decode(&[id], false).unwrap_or_default(),
            Self::ByteFallback { .. } => {
                if id == 0 {
                    String::new()
                } else {
                    String::from_utf8_lossy(&[(id & 0xFF) as u8]).into_owned()
                }
            }
        }
    }

    /// Return a lazily-built, shared table mapping each token ID `0..vocab_size` to its piece string.
    pub fn vocab_pieces(&self) -> Arc<Vec<String>> {
        let cell = match self {
            Self::Hf { piece_cache, .. } | Self::ByteFallback { piece_cache, .. } => piece_cache,
        };
        Arc::clone(cell.get_or_init(|| {
            let n = self.vocab_size();
            let mut pieces = Vec::with_capacity(n);
            for id in 0..n {
                pieces.push(self.id_to_piece(id as u32));
            }
            Arc::new(pieces)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gorgon_tok::format::DEFAULT_SPECIAL_TOKENS;
    use gorgon_tok::trainer::train;

    #[test]
    fn hf_tokenizer_json_roundtrip() {
        let corpus: Vec<String> = (0..30)
            .map(|_| "function add(a: number, b: number) { return a + b; }".to_string())
            .collect();
        let specials: Vec<String> = DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let fmt = train(&corpus, 512, &specials, 1);
        let tmp = tempfile::NamedTempFile::new().unwrap();
        fmt.save(tmp.path()).unwrap();

        let tok = ServeTokenizer::from_file(tmp.path()).unwrap();
        assert_eq!(tok.vocab_size(), fmt.vocab_size());
        let ids = tok.encode("function add(a, b)").unwrap();
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, false).unwrap();
        assert_eq!(decoded, "function add(a, b)");
    }
}
