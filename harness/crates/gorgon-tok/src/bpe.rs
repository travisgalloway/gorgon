//! Byte-level BPE merge engine and lossless UTF-8 decoder.
//!
//! Positional ID layout:
//! - `[0 .. special_count)`              special tokens (EOS/FIM/mask/repo)
//! - `[special_count .. special_count+256)` raw base bytes (`byte v -> special_count + v`)
//! - `[special_count+256 ..)`            one id per merge, in merge order

use crate::format::TokenizerFormat;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Bpe {
    special_count: usize,
    base_offset: usize,
    merge_rank: HashMap<u64, usize>,
    id_to_bytes: Vec<Vec<u8>>,
    pub vocab_size: usize,
}

impl Bpe {
    /// Pack an ordered `(left, right)` id pair into a 64-bit key.
    #[inline]
    pub fn key(a: usize, b: usize) -> u64 {
        ((a as u64) << 32) | (b as u32 as u64)
    }

    /// Construct a `Bpe` table from a validated `TokenizerFormat`.
    pub fn new(format: &TokenizerFormat) -> Self {
        let sc = format.special_tokens.len();
        let base = sc + 256;

        let mut id_bytes: Vec<Vec<u8>> = Vec::with_capacity(base + format.merges.len());
        for s in &format.special_tokens {
            id_bytes.push(s.as_bytes().to_vec());
        }
        for v in 0u8..=255 {
            id_bytes.push(vec![v]);
        }

        let mut rank: HashMap<u64, usize> = HashMap::with_capacity(format.merges.len());
        for (m, pair) in format.merges.iter().enumerate() {
            let a = pair[0] as usize;
            let b = pair[1] as usize;
            let mut merged = Vec::with_capacity(id_bytes[a].len() + id_bytes[b].len());
            merged.extend_from_slice(&id_bytes[a]);
            merged.extend_from_slice(&id_bytes[b]);
            id_bytes.push(merged);
            rank.insert(Self::key(a, b), m);
        }

        let vocab_size = id_bytes.len();
        Self {
            special_count: sc,
            base_offset: base,
            merge_rank: rank,
            id_to_bytes: id_bytes,
            vocab_size,
        }
    }

    /// Encode one pre-token's raw bytes, appending its ids to `out`.
    pub fn encode_pretoken(&self, bytes: &[u8], out: &mut Vec<usize>) {
        let mut syms = Vec::with_capacity(bytes.len());
        self.encode_pretoken_with_scratch(bytes, &mut syms, out);
    }

    /// Encode one pre-token's raw bytes using a caller-provided scratch buffer.
    pub fn encode_pretoken_with_scratch(
        &self,
        bytes: &[u8],
        syms: &mut Vec<usize>,
        out: &mut Vec<usize>,
    ) {
        if bytes.is_empty() {
            return;
        }
        syms.clear();
        let byte_offset = self.special_count;
        for &b in bytes {
            syms.push(byte_offset + usize::from(b));
        }

        while syms.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pos: Option<usize> = None;
            for p in 0..(syms.len() - 1) {
                if let Some(&r) = self.merge_rank.get(&Self::key(syms[p], syms[p + 1])) {
                    if r < best_rank {
                        best_rank = r;
                        best_pos = Some(p);
                    }
                }
            }
            let Some(pos) = best_pos else { break };
            syms[pos] = self.base_offset + best_rank;
            syms.remove(pos + 1);
        }
        out.extend_from_slice(syms);
    }

    /// Concatenate raw bytes of each in-range id and decode as UTF-8 (lossless).
    /// Out-of-range ids are skipped.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok_bytes) = self.id_to_bytes.get(id) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
