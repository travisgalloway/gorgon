//! Deterministic byte-level BPE trainer.
//!
//! Seeds dedicated indentation merges for 2, 4, 8, 12, and 16 spaces, then
//! greedily merges the most frequent adjacent pair with ties broken by the
//! smallest packed 64-bit `(left << 32) | right` key.

use crate::bpe::Bpe;
use crate::format::TokenizerFormat;
use crate::pretokenizer::pretokenize;
use std::collections::{HashMap, HashSet};

/// Train a `vocab_size`-token BPE model over `corpus`.
///
/// # Panics
///
/// Panics if `vocab_size < special_tokens.len() + 256` or `digit_group == 0`.
pub fn train(
    corpus: &[String],
    vocab_size: usize,
    special_tokens: &[String],
    digit_group: usize,
) -> TokenizerFormat {
    let special_count = special_tokens.len();
    let base_offset = special_count + 256;
    assert!(
        vocab_size >= base_offset,
        "vocab_size {vocab_size} must be >= special_tokens.len() + 256 ({base_offset})"
    );

    // 1. Count unique pre-tokens (by raw bytes) across the corpus.
    let mut word_counts: HashMap<Vec<u8>, usize> = HashMap::new();
    for doc in corpus {
        for pt in pretokenize(doc, digit_group) {
            *word_counts.entry(pt).or_insert(0) += 1;
        }
    }

    // 2. Each unique pre-token -> its base-byte id sequence + count.
    let mut words: Vec<(Vec<usize>, usize)> = word_counts
        .into_iter()
        .map(|(bytes, count)| {
            let syms: Vec<usize> = bytes
                .into_iter()
                .map(|b| special_count + usize::from(b))
                .collect();
            (syms, count)
        })
        .collect();

    let target_merges = vocab_size - base_offset;

    // Seed initial BPE vocabulary with dedicated space tokens for 2, 4, 8, 12,
    // and 16 horizontal spaces (single tabs are byte 0x09, already in base 256).
    let space_id = special_count + 32;
    let initial_candidate_merges = [
        [space_id, space_id],               // 2 spaces  (id: base_offset + 0)
        [base_offset, base_offset],         // 4 spaces  (id: base_offset + 1)
        [base_offset + 1, base_offset + 1], // 8 spaces  (id: base_offset + 2)
        [base_offset + 2, base_offset + 1], // 12 spaces (id: base_offset + 3)
        [base_offset + 2, base_offset + 2], // 16 spaces (id: base_offset + 4)
    ];

    let mut merges: Vec<Vec<i64>> = Vec::with_capacity(target_merges);
    for pair in initial_candidate_merges.iter().take(target_merges) {
        let a = pair[0];
        let b = pair[1];
        let new_id = base_offset + merges.len();
        merges.push(vec![a as i64, b as i64]);
        for (syms, _) in &mut words {
            if syms.len() >= 2 {
                *syms = apply_merge(syms, a, b, new_id);
            }
        }
    }

    // 3. Precompute pair counts and inverted word index.
    let mut pair_counts: HashMap<u64, usize> = HashMap::new();
    let mut pair_to_words: HashMap<u64, Vec<usize>> = HashMap::new();
    for (wi, (syms, count)) in words.iter().enumerate() {
        if syms.len() >= 2 {
            for p in 0..(syms.len() - 1) {
                let k = Bpe::key(syms[p], syms[p + 1]);
                *pair_counts.entry(k).or_insert(0) += *count;
                pair_to_words.entry(k).or_default().push(wi);
            }
        }
    }

    // 4. Greedily merge the most frequent adjacent pair until vocab is full.
    while merges.len() < target_merges {
        let mut best_key = u64::MAX;
        let mut best_count = 0usize;
        for (&k, &c) in &pair_counts {
            if c > best_count || (c == best_count && k < best_key) {
                best_count = c;
                best_key = k;
            }
        }
        if best_count == 0 {
            break;
        }

        let a = (best_key >> 32) as usize;
        let b = (best_key & 0xffff_ffff) as usize;
        let new_id = base_offset + merges.len();
        merges.push(vec![a as i64, b as i64]);
        pair_counts.remove(&best_key);

        let Some(affected) = pair_to_words.remove(&best_key) else {
            continue;
        };
        let mut seen_words = HashSet::new();
        for wi in affected {
            if !seen_words.insert(wi) {
                continue;
            }
            let (ref old_syms, count) = words[wi];
            if old_syms.len() < 2 {
                continue;
            }

            // Subtract old pairs
            for p in 0..(old_syms.len() - 1) {
                let k = Bpe::key(old_syms[p], old_syms[p + 1]);
                if let Some(cur) = pair_counts.get_mut(&k) {
                    if *cur <= count {
                        pair_counts.remove(&k);
                    } else {
                        *cur -= count;
                    }
                }
            }

            // Apply merge
            let new_syms = apply_merge(old_syms, a, b, new_id);
            if new_syms.len() >= 2 {
                for p in 0..(new_syms.len() - 1) {
                    let k = Bpe::key(new_syms[p], new_syms[p + 1]);
                    *pair_counts.entry(k).or_insert(0) += count;
                    pair_to_words.entry(k).or_default().push(wi);
                }
            }
            words[wi].0 = new_syms;
        }
    }

    TokenizerFormat::new(special_tokens.to_vec(), digit_group as i64, merges)
}

/// Replace every non-overlapping adjacent `(a, b)` in `syms` with `new_id`, left to right.
fn apply_merge(syms: &[usize], a: usize, b: usize, new_id: usize) -> Vec<usize> {
    if syms.len() < 2 {
        return syms.to_vec();
    }
    let mut out = Vec::with_capacity(syms.len());
    let mut i = 0;
    while i < syms.len() {
        if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(syms[i]);
            i += 1;
        }
    }
    out
}
