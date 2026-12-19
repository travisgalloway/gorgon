//! BPE pair-key helper.
//!
//! Runtime BPE encoding and decoding are executed natively by the HuggingFace
//! `tokenizers` crate in [`crate::tokenizer::Tokenizer`].

/// Helper namespace for packed BPE pair keys used by the trainer.
#[derive(Debug, Clone, Copy)]
pub struct Bpe;

impl Bpe {
    /// Pack an ordered `(left, right)` id pair into a 64-bit key.
    #[inline]
    pub fn key(a: usize, b: usize) -> u64 {
        ((a as u64) << 32) | (b as u32 as u64)
    }
}
