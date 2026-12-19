//! Parallel `BinaryHeap`-backed byte-level BPE trainer with optional Picky BPE
//! (`--picky-ios`, arXiv:2409.04599).
//!
//! 1. Pretokenizes documents in parallel with `rayon` using the Option A regex and
//!    sorts unique pre-tokens lexicographically by raw bytes for 3-OS determinism.
//! 2. Seeds dedicated indentation merges for 2, 4, 8, 12, and 16 spaces (`Ġ` merges)
//!    at the top of `model.merges`.
//! 3. Greedily pops the most frequent adjacent pair from a max-heap (`BinaryHeap`)
//!    with lazy invalidation and exact tie-breaking by smallest `(left << 32) | right`.
//! 4. When `picky_ios` is `Some(threshold)`, computes `IoS(a)` and `IoS(b)` on each
//!    merge and prunes unprotected intermediate tokens with `IoS >= threshold`,
//!    re-splitting their remaining occurrences back into their constituent parents.

use crate::bpe::Bpe;
use crate::format::{bytes_to_unicode, TokenizerError, TokenizerFormat, MAX_VOCAB_SIZE};
use crate::pretokenizer::pretokenize;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Copy, Clone, Eq, PartialEq)]
struct HeapEntry {
    count: u64,
    key: u64,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max count first; ties broken by smallest packed (left << 32) | right key.
        self.count
            .cmp(&other.count)
            .then_with(|| other.key.cmp(&self.key))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Train a standard `vocab_size`-token HF BPE model over `corpus` (without Picky BPE).
///
/// # Panics
///
/// Panics if `vocab_size < special_tokens.len() + 256`, `vocab_size > 65536`,
/// or `digit_group == 0`.
pub fn train(
    corpus: &[String],
    vocab_size: usize,
    special_tokens: &[String],
    digit_group: usize,
) -> TokenizerFormat {
    train_with_options(corpus, vocab_size, special_tokens, digit_group, None)
        .expect("train arguments must be valid")
}

/// Train a `vocab_size`-token HF BPE model over `corpus` with optional Picky BPE
/// (`picky_ios: Option<f64>` in `(0.0, 1.0]`).
pub fn train_with_options(
    corpus: &[String],
    vocab_size: usize,
    special_tokens: &[String],
    digit_group: usize,
    picky_ios: Option<f64>,
) -> Result<TokenizerFormat, TokenizerError> {
    if digit_group == 0 {
        return Err(TokenizerError::InvalidFormat(
            "digit_group must be positive, got 0".to_string(),
        ));
    }
    let special_count = special_tokens.len();
    let base_offset = special_count + 256;
    if vocab_size < base_offset {
        return Err(TokenizerError::InvalidFormat(format!(
            "vocab_size {vocab_size} must be >= special_tokens.len() + 256 ({base_offset})"
        )));
    }
    if vocab_size > MAX_VOCAB_SIZE {
        return Err(TokenizerError::InvalidFormat(format!(
            "vocab_size {vocab_size} must be <= {MAX_VOCAB_SIZE} for uint16 packing"
        )));
    }
    if let Some(ios) = picky_ios {
        if !ios.is_finite() || ios <= 0.0 || ios > 1.0 {
            return Err(TokenizerError::InvalidFormat(format!(
                "picky_ios must be a finite number in (0.0, 1.0], got {ios}"
            )));
        }
    }

    // 1. Parallel pretokenization & word counting, then deterministic byte-order sort.
    let word_counts: HashMap<Vec<u8>, u64> = corpus
        .par_iter()
        .fold(HashMap::new, |mut acc: HashMap<Vec<u8>, u64>, doc| {
            for pt in pretokenize(doc, digit_group) {
                *acc.entry(pt).or_insert(0) += 1;
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });

    let mut sorted_words: Vec<(Vec<u8>, u64)> = word_counts.into_iter().collect();
    sorted_words.sort_by(|a, b| a.0.cmp(&b.0));

    let mut words: Vec<(Vec<usize>, u64)> = sorted_words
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

    // Track ByteLevel token strings, parent pairs, token frequencies, and pruning status.
    let byte_table = bytes_to_unicode();
    let mut id_to_str: Vec<String> = Vec::with_capacity(base_offset + target_merges);
    let mut parents: Vec<Option<(usize, usize)>> = Vec::with_capacity(base_offset + target_merges);
    for s in special_tokens {
        id_to_str.push(s.clone());
        parents.push(None);
    }
    for ch in byte_table {
        id_to_str.push(ch.to_string());
        parents.push(None);
    }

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

    let mut learned_merges: Vec<(usize, usize, usize)> = Vec::with_capacity(target_merges);
    for pair in initial_candidate_merges.iter().take(target_merges) {
        let a = pair[0];
        let b = pair[1];
        let new_id = id_to_str.len();
        let merged_str = format!("{}{}", id_to_str[a], id_to_str[b]);
        id_to_str.push(merged_str);
        parents.push(Some((a, b)));
        learned_merges.push((a, b, new_id));
        for (syms, _) in &mut words {
            if syms.len() >= 2 {
                let (next_syms, _) = apply_merge(syms, a, b, new_id);
                *syms = next_syms;
            }
        }
    }
    let seeded_count = learned_merges.len();
    let protected_end = base_offset + seeded_count;
    let mut pruned: Vec<bool> = vec![false; id_to_str.len()];
    let mut active_merges = seeded_count;

    // 2. Build initial pair counts, token frequencies, inverted word indices, and max-heap.
    let mut pair_counts: HashMap<u64, u64> = HashMap::new();
    let mut pair_to_words: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut token_freq: Vec<u64> = vec![0; id_to_str.len()];
    let mut token_to_words: HashMap<usize, Vec<usize>> = HashMap::new();
    let track_picky = picky_ios.is_some();

    for (wi, (syms, count)) in words.iter().enumerate() {
        for &sym in syms {
            token_freq[sym] += *count;
            if track_picky && sym >= protected_end {
                token_to_words.entry(sym).or_default().push(wi);
            }
        }
        if syms.len() >= 2 {
            for p in 0..(syms.len() - 1) {
                let k = Bpe::key(syms[p], syms[p + 1]);
                *pair_counts.entry(k).or_insert(0) += *count;
                pair_to_words.entry(k).or_default().push(wi);
            }
        }
    }

    let mut heap: BinaryHeap<HeapEntry> = pair_counts
        .iter()
        .filter(|(_, &c)| c > 0)
        .map(|(&key, &count)| HeapEntry { count, key })
        .collect();

    let mut seen_words: HashSet<usize> = HashSet::new();
    let mut dirty_pairs: HashSet<u64> = HashSet::new();

    // 3. Main heap-backed BPE merge loop.
    // Cap total iterations for Picky BPE to prevent runaway churn on pathological inputs.
    let max_iterations = target_merges.saturating_mul(4).max(target_merges);
    let mut iterations = 0usize;

    while active_merges < target_merges && iterations < max_iterations {
        let Some(top) = heap.pop() else {
            break;
        };
        let current = pair_counts.get(&top.key).copied().unwrap_or(0);
        if current == 0 || current != top.count {
            continue;
        }
        iterations += 1;

        let a = (top.key >> 32) as usize;
        let b = (top.key & 0xffff_ffff) as usize;
        let new_id = id_to_str.len();
        let merged_str = format!("{}{}", id_to_str[a], id_to_str[b]);
        id_to_str.push(merged_str);
        parents.push(Some((a, b)));
        pruned.push(false);
        token_freq.push(0);
        learned_merges.push((a, b, new_id));
        active_merges += 1;

        // Snapshot frequencies before updating for Picky BPE IoS check.
        let freq_a_before = token_freq[a];
        let freq_b_before = token_freq[b];

        pair_counts.remove(&top.key);
        dirty_pairs.clear();

        let mut merged_occurrences = 0u64;
        if let Some(affected) = pair_to_words.remove(&top.key) {
            seen_words.clear();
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
                        dirty_pairs.insert(k);
                    }
                }

                // Apply merge
                let (new_syms, merges_in_word) = apply_merge(old_syms, a, b, new_id);
                if merges_in_word > 0 {
                    let delta = (merges_in_word as u64) * count;
                    merged_occurrences += delta;
                    token_freq[a] = token_freq[a].saturating_sub(delta);
                    token_freq[b] = token_freq[b].saturating_sub(delta);
                    token_freq[new_id] += delta;
                    if track_picky {
                        token_to_words.entry(new_id).or_default().push(wi);
                    }
                }

                if new_syms.len() >= 2 {
                    for p in 0..(new_syms.len() - 1) {
                        let k = Bpe::key(new_syms[p], new_syms[p + 1]);
                        *pair_counts.entry(k).or_insert(0) += count;
                        pair_to_words.entry(k).or_default().push(wi);
                        dirty_pairs.insert(k);
                    }
                }
                words[wi].0 = new_syms;
            }
        }

        // Optional Picky BPE pruning (arXiv:2409.04599):
        // Prune unprotected parent tokens whose IoS = freq(pair) / freq(token) >= threshold.
        if let Some(threshold) = picky_ios {
            let mut to_prune = Vec::new();
            if a >= protected_end && !pruned[a] && freq_a_before > 0 {
                let consumed_a = if a == b {
                    merged_occurrences.saturating_mul(2)
                } else {
                    merged_occurrences
                };
                let ios_a = (consumed_a as f64) / (freq_a_before as f64);
                if ios_a >= threshold {
                    to_prune.push(a);
                }
            }
            if b != a && b >= protected_end && !pruned[b] && freq_b_before > 0 {
                let ios_b = (merged_occurrences as f64) / (freq_b_before as f64);
                if ios_b >= threshold {
                    to_prune.push(b);
                }
            }

            for t in to_prune {
                let Some((p1, p2)) = parents[t] else {
                    continue;
                };
                pruned[t] = true;
                active_merges = active_merges.saturating_sub(1);

                if let Some(affected) = token_to_words.remove(&t) {
                    seen_words.clear();
                    for wi in affected {
                        if !seen_words.insert(wi) {
                            continue;
                        }
                        let (ref old_syms, count) = words[wi];
                        if !old_syms.contains(&t) {
                            continue;
                        }

                        if old_syms.len() >= 2 {
                            for p in 0..(old_syms.len() - 1) {
                                let k = Bpe::key(old_syms[p], old_syms[p + 1]);
                                if let Some(cur) = pair_counts.get_mut(&k) {
                                    if *cur <= count {
                                        pair_counts.remove(&k);
                                    } else {
                                        *cur -= count;
                                    }
                                    dirty_pairs.insert(k);
                                }
                            }
                        }

                        let (new_syms, splits) = split_token(old_syms, t, p1, p2);
                        if splits > 0 {
                            let delta = (splits as u64) * count;
                            token_freq[t] = token_freq[t].saturating_sub(delta);
                            token_freq[p1] += delta;
                            token_freq[p2] += delta;
                            if p1 >= protected_end {
                                token_to_words.entry(p1).or_default().push(wi);
                            }
                            if p2 >= protected_end {
                                token_to_words.entry(p2).or_default().push(wi);
                            }
                        }

                        if new_syms.len() >= 2 {
                            for p in 0..(new_syms.len() - 1) {
                                let k = Bpe::key(new_syms[p], new_syms[p + 1]);
                                *pair_counts.entry(k).or_insert(0) += count;
                                pair_to_words.entry(k).or_default().push(wi);
                                dirty_pairs.insert(k);
                            }
                        }
                        words[wi].0 = new_syms;
                    }
                }
            }
        }

        // Push updated pair counts onto heap (once per dirty pair).
        for k in &dirty_pairs {
            if let Some(&c) = pair_counts.get(k) {
                if c > 0 {
                    heap.push(HeapEntry { count: c, key: *k });
                }
            }
        }
    }

    // 4. Emit a topologically valid list of ByteLevel merges capped at `target_merges`.
    let final_merges: Vec<(String, String)> = if picky_ios.is_none() {
        learned_merges
            .into_iter()
            .take(target_merges)
            .map(|(a, b, _)| (id_to_str[a].clone(), id_to_str[b].clone()))
            .collect()
    } else {
        export_topological_merges(
            &learned_merges,
            &parents,
            &pruned,
            &id_to_str,
            base_offset,
            seeded_count,
            target_merges,
        )
    };

    TokenizerFormat::from_token_merges(special_tokens.to_vec(), digit_group, final_merges)
}

/// Export a topologically valid HF BPE merge sequence of length `<= target_merges`,
/// keeping all seeded merges and non-pruned merges (plus their required ancestors),
/// without emitting duplicate merge pairs or duplicate merged token strings.
fn export_topological_merges(
    learned_merges: &[(usize, usize, usize)],
    parents: &[Option<(usize, usize)>],
    pruned: &[bool],
    id_to_str: &[String],
    base_offset: usize,
    seeded_count: usize,
    target_merges: usize,
) -> Vec<(String, String)> {
    let mut emitted_strings: HashSet<String> = HashSet::with_capacity(base_offset + target_merges);
    for s in id_to_str.iter().take(base_offset) {
        emitted_strings.insert(s.clone());
    }

    let mut out: Vec<(String, String)> = Vec::with_capacity(target_merges);

    // Always emit seeded space merges first.
    for &(a, b, id) in learned_merges.iter().take(seeded_count) {
        emitted_strings.insert(id_to_str[id].clone());
        out.push((id_to_str[a].clone(), id_to_str[b].clone()));
    }

    // Collect unemitted ancestors in post-order for a candidate token id,
    // deduplicating by ByteLevel token string so pruned-then-remerged tokens
    // never emit duplicate merges.
    fn collect_needed(
        id: usize,
        parents: &[Option<(usize, usize)>],
        id_to_str: &[String],
        emitted_strings: &HashSet<String>,
        seen_strings: &mut HashSet<String>,
        order: &mut Vec<(usize, usize, usize)>,
    ) {
        let tok_str = &id_to_str[id];
        if emitted_strings.contains(tok_str) || !seen_strings.insert(tok_str.clone()) {
            return;
        }
        if let Some((a, b)) = parents[id] {
            collect_needed(a, parents, id_to_str, emitted_strings, seen_strings, order);
            collect_needed(b, parents, id_to_str, emitted_strings, seen_strings, order);
            order.push((a, b, id));
        }
    }

    for &(_, _, id) in learned_merges.iter().skip(seeded_count) {
        if out.len() >= target_merges {
            break;
        }
        if pruned[id] || emitted_strings.contains(&id_to_str[id]) {
            continue;
        }
        let mut seen_strings = HashSet::new();
        let mut needed = Vec::new();
        collect_needed(
            id,
            parents,
            id_to_str,
            &emitted_strings,
            &mut seen_strings,
            &mut needed,
        );
        if out.len() + needed.len() > target_merges {
            continue;
        }
        for (a, b, nid) in needed {
            if emitted_strings.insert(id_to_str[nid].clone()) {
                out.push((id_to_str[a].clone(), id_to_str[b].clone()));
            }
        }
    }

    out
}

/// Replace every non-overlapping adjacent `(a, b)` in `syms` with `new_id`, left to right.
/// Returns `(new_syms, merge_count)`.
fn apply_merge(syms: &[usize], a: usize, b: usize, new_id: usize) -> (Vec<usize>, usize) {
    if syms.len() < 2 {
        return (syms.to_vec(), 0);
    }
    let mut out = Vec::with_capacity(syms.len());
    let mut i = 0;
    let mut count = 0;
    while i < syms.len() {
        if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
            out.push(new_id);
            i += 2;
            count += 1;
        } else {
            out.push(syms[i]);
            i += 1;
        }
    }
    (out, count)
}

/// Replace every occurrence of `token` in `syms` with `p1, p2`.
/// Returns `(new_syms, split_count)`.
fn split_token(syms: &[usize], token: usize, p1: usize, p2: usize) -> (Vec<usize>, usize) {
    let mut out = Vec::with_capacity(syms.len() + 4);
    let mut count = 0;
    for &s in syms {
        if s == token {
            out.push(p1);
            out.push(p2);
            count += 1;
        } else {
            out.push(s);
        }
    }
    (out, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::DEFAULT_SPECIAL_TOKENS;
    use crate::tokenizer::Tokenizer;

    fn specials() -> Vec<String> {
        DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    fn sample_corpus() -> Vec<String> {
        let base = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "interface Point { x: number; y: number; }",
            "export class Vec { constructor(public x: number, public y: number) {} }",
            "for (let i = 0; i < 1000; i++) { total += values[i]; }",
            "const authentication_token = 'string'; const authorization_header = 'true';",
        ];
        (0..40)
            .flat_map(|_| base.iter().map(|s| (*s).to_string()))
            .collect()
    }

    #[test]
    fn training_determinism_and_strict_prefix_invariant() {
        let corpus = sample_corpus();
        let a = train(&corpus, 600, &specials(), 1);
        let b = train(&corpus, 600, &specials(), 1);
        assert_eq!(a.model.merges, b.model.merges);
        assert_eq!(
            a.to_canonical_json().unwrap(),
            b.to_canonical_json().unwrap()
        );

        let half = a.model.merges.len() / 2;
        assert!(half > 5);
        let small = train(&corpus, specials().len() + 256 + half, &specials(), 1);
        assert_eq!(small.model.merges.len(), half);
        assert_eq!(small.model.merges, a.model.merges[..half]);
    }

    #[test]
    fn picky_bpe_determinism_and_protected_tokens() {
        let corpus = sample_corpus();
        let p1 = train_with_options(&corpus, 600, &specials(), 1, Some(0.9)).unwrap();
        let p2 = train_with_options(&corpus, 600, &specials(), 1, Some(0.9)).unwrap();
        assert_eq!(p1, p2, "Picky BPE training must be deterministic");
        assert!(p1.vocab_size() <= 600);
        p1.validate().unwrap();

        // Seeded 2/4/8/12/16-space merges and all 16 specials must stay protected.
        assert_eq!(
            &p1.model.merges[..5],
            &[
                "Ġ Ġ",
                "ĠĠ ĠĠ",
                "ĠĠĠĠ ĠĠĠĠ",
                "ĠĠĠĠĠĠĠĠ ĠĠĠĠ",
                "ĠĠĠĠĠĠĠĠ ĠĠĠĠĠĠĠĠ"
            ]
        );
        let tok = Tokenizer::from_format(&p1).unwrap();
        for (id, &sp) in DEFAULT_SPECIAL_TOKENS.iter().enumerate() {
            assert_eq!(tok.encode(sp), vec![id]);
        }
        assert_eq!(tok.encode("    ").len(), 1);
        assert_eq!(tok.encode("                ").len(), 1);

        // Round-trip holds under Picky BPE.
        for doc in sample_corpus().iter().take(6) {
            assert_eq!(tok.decode(&tok.encode(doc)), *doc);
        }
    }

    #[test]
    fn picky_bpe_never_emits_duplicate_merges_after_prune_and_remerge() {
        let words: Vec<String> = (0..300)
            .map(|i| {
                let c1 = (b'a' + (i % 26) as u8) as char;
                let c2 = (b'a' + ((i * 7) % 26) as u8) as char;
                format!("identifier_{i}_{c1}{c2}")
            })
            .collect();
        let corpus: Vec<String> = (0..300)
            .map(|i| {
                format!(
                    "export function {}(arg_{i}: number): string {{\n    const val = '{}';\n    return val + ' ' + {i};\n}}\n",
                    words[i],
                    words[(i + 1) % 300]
                )
            })
            .collect();

        let fmt = train_with_options(&corpus, 600, &specials(), 1, Some(0.5)).unwrap();
        fmt.validate().unwrap();
        assert_eq!(
            fmt.vocab_size(),
            specials().len() + 256 + fmt.model.merges.len(),
            "every emitted merge must produce a unique vocab entry"
        );
        let unique_merges: HashSet<&str> = fmt.model.merges.iter().map(String::as_str).collect();
        assert_eq!(
            unique_merges.len(),
            fmt.model.merges.len(),
            "Picky BPE must not emit duplicate merges"
        );
        let tok = Tokenizer::from_format(&fmt).unwrap();
        for doc in corpus.iter().take(10) {
            assert_eq!(tok.decode(&tok.encode(doc)), *doc);
        }
    }

    #[test]
    fn rejects_invalid_picky_ios_values() {
        let corpus = sample_corpus();
        for bad in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = train_with_options(&corpus, 400, &specials(), 1, Some(bad));
            assert!(err.is_err(), "expected error for picky_ios={bad}");
        }
    }
}
