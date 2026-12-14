//! Deterministic integer-only SplitMix64 Fill-in-the-Middle (FIM) document transform.
//!
//! Supports `psm`, `spm`, `joint` (50/50 PSM/SPM), and `off` modes with Beta(8, 2)
//! 8th-order-statistic prefix cuts, 10% empty-suffix mode, and table-free UTF-8 scalar
//! boundary snapping.

use crate::tokenizer::Tokenizer;
use std::str::FromStr;

/// SplitMix64 (Steele/Lea/Flood) — fixed, fully specified 64-bit integer PRNG.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Unbiased draw in `[0, bound)` by rejection sampling.
    #[inline]
    pub fn next_bounded(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let threshold = 0u64.wrapping_sub(bound) % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return r % bound;
            }
        }
    }
}

/// Formatting mode for FIM document streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FimMode {
    Psm,
    Spm,
    Joint,
    Off,
}

impl FimMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Psm => "psm",
            Self::Spm => "spm",
            Self::Joint => "joint",
            Self::Off => "off",
        }
    }
}

impl FromStr for FimMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "psm" => Ok(Self::Psm),
            "spm" => Ok(Self::Spm),
            "joint" => Ok(Self::Joint),
            "off" => Ok(Self::Off),
            other => Err(format!(
                "--fim-mode must be one of 'psm', 'spm', 'joint', 'off', got '{other}'"
            )),
        }
    }
}

/// Configuration for [`transform`]. `rate_basis_points` is integer parts-per-10000 (4500 = 0.45).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FimOptions {
    pub rate_basis_points: u32,
    pub seed: u64,
    pub mode: FimMode,
    pub prefix_id: usize,
    pub suffix_id: usize,
    pub middle_id: usize,
}

impl Default for FimOptions {
    fn default() -> Self {
        Self {
            rate_basis_points: 0,
            seed: 0,
            mode: FimMode::Psm,
            prefix_id: 1,
            suffix_id: 3,
            middle_id: 2,
        }
    }
}

impl FimOptions {
    pub fn is_enabled(&self) -> bool {
        self.rate_basis_points > 0 && self.mode != FimMode::Off
    }

    /// The three reserved sentinel ids in stream order.
    pub fn sentinels(&self) -> [usize; 3] {
        match self.mode {
            FimMode::Spm => [self.suffix_id, self.prefix_id, self.middle_id],
            FimMode::Psm | FimMode::Joint | FimMode::Off => {
                [self.prefix_id, self.suffix_id, self.middle_id]
            }
        }
    }
}

/// Counts for the one-line report `pack` prints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FimStats {
    pub eligible: usize,
    pub transformed: usize,
    pub skipped_short: usize,
    pub skipped_sentinel: usize,
}

impl FimStats {
    pub fn add(&mut self, other: &Self) {
        self.eligible += other.eligible;
        self.transformed += other.transformed;
        self.skipped_short += other.skipped_short;
        self.skipped_sentinel += other.skipped_sentinel;
    }
}

/// Derive a document's RNG seed from the global seed and the document's index.
#[inline]
pub fn document_seed(global_seed: u64, index: usize) -> u64 {
    let idx = index as u64;
    let mut g = SplitMix64::new(global_seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    g.next_u64()
}

/// Token ids for one document, FIM-transformed with probability `options.rate_basis_points / 10000`.
pub fn transform(
    document: &str,
    index: usize,
    tokenizer: &Tokenizer,
    options: &FimOptions,
    stats: &mut FimStats,
) -> Vec<usize> {
    if !options.is_enabled() {
        return tokenizer.encode(document);
    }

    let bytes = document.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }

    if bytes.len() < 3 {
        stats.skipped_short += 1;
        return tokenizer.encode(document);
    }

    if !tokenizer.all_specials_start_with_lt() || bytes.contains(&b'<') {
        for (sp_text, _) in tokenizer.specials() {
            if contains_subsequence(bytes, sp_text.as_bytes()) {
                stats.skipped_sentinel += 1;
                return tokenizer.encode(document);
            }
        }
    }

    stats.eligible += 1;
    let mut rng = SplitMix64::new(document_seed(options.seed, index));
    if rng.next_bounded(10000) >= u64::from(options.rate_basis_points) {
        return tokenizer.encode(document);
    }
    stats.transformed += 1;

    // Prefix cut point: Beta(8, 2) via 8th order statistic of 9 uniform draws in [0, n).
    let n = (bytes.len() + 1) as u64;
    let mut draws = [
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
        rng.next_bounded(n),
    ];
    draws.sort_unstable();
    let a = snap_to_scalar_boundary(bytes, draws[7] as usize);

    // 10% empty-suffix mode
    let empty_suffix = rng.next_bounded(100) < 10;
    let b = if empty_suffix {
        bytes.len()
    } else {
        let rem = (bytes.len() - a) as u64;
        let raw_b = a + rng.next_bounded(rem + 1) as usize;
        snap_to_scalar_boundary(bytes, raw_b)
    };

    let prefix = &document[..a];
    let middle = &document[a..b];
    let suffix = &document[b..];

    let is_spm = match options.mode {
        FimMode::Spm => true,
        FimMode::Psm => false,
        FimMode::Joint => rng.next_bounded(2) == 1,
        FimMode::Off => unreachable!(),
    };

    let mut ids = Vec::with_capacity(bytes.len() / 2 + 3);
    if is_spm {
        ids.push(options.suffix_id);
        tokenizer.encode_into(suffix, &mut ids);
        ids.push(options.prefix_id);
        tokenizer.encode_into(prefix, &mut ids);
        ids.push(options.middle_id);
        tokenizer.encode_into(middle, &mut ids);
    } else {
        ids.push(options.prefix_id);
        tokenizer.encode_into(prefix, &mut ids);
        ids.push(options.suffix_id);
        tokenizer.encode_into(suffix, &mut ids);
        ids.push(options.middle_id);
        tokenizer.encode_into(middle, &mut ids);
    }
    ids
}

/// Smallest index `>= i` that starts a UTF-8 scalar (table-free bit arithmetic).
#[inline]
fn snap_to_scalar_boundary(bytes: &[u8], i: usize) -> usize {
    let mut j = i;
    while j < bytes.len() && (bytes[j] & 0xC0) == 0x80 {
        j += 1;
    }
    j
}

#[inline]
fn contains_subsequence(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::train;
    use std::collections::HashSet;

    fn test_tokenizer() -> Tokenizer {
        let base = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "interface Point { x: number; y: number; }",
            "export class Vec { constructor(public x: number, public y: number) {} }",
            "for (let i = 0; i < 1000; i++) { total += values[i]; }",
        ];
        let corpus: Vec<String> = (0..40)
            .flat_map(|_| base.iter().map(|s| (*s).to_string()))
            .collect();
        let specials: Vec<String> = [
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<mask>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let fmt = train(&corpus, 2000, &specials, 1);
        Tokenizer::from_format(&fmt).unwrap()
    }

    fn psm_spans(ids: &[usize], o: &FimOptions) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let pi = ids.iter().position(|&x| x == o.prefix_id)?;
        let si = ids.iter().position(|&x| x == o.suffix_id)?;
        let mi = ids.iter().position(|&x| x == o.middle_id)?;
        if pi == 0 && pi < si && si < mi {
            Some((
                ids[1..si].to_vec(),
                ids[si + 1..mi].to_vec(),
                ids[mi + 1..].to_vec(),
            ))
        } else {
            None
        }
    }

    fn spm_spans(ids: &[usize], o: &FimOptions) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let si = ids.iter().position(|&x| x == o.suffix_id)?;
        let pi = ids.iter().position(|&x| x == o.prefix_id)?;
        let mi = ids.iter().position(|&x| x == o.middle_id)?;
        if si == 0 && si < pi && pi < mi {
            Some((
                ids[pi + 1..mi].to_vec(),
                ids[1..pi].to_vec(),
                ids[mi + 1..].to_vec(),
            ))
        } else {
            None
        }
    }

    #[test]
    fn splitmix64_matches_published_reference_vectors() {
        let mut r1 = SplitMix64::new(42);
        let mut r2 = SplitMix64::new(42);
        let a: Vec<u64> = (0..16).map(|_| r1.next_u64()).collect();
        let b: Vec<u64> = (0..16).map(|_| r2.next_u64()).collect();
        assert_eq!(a, b);
        assert!(a.iter().copied().collect::<HashSet<_>>().len() > 8);

        let mut ref_rng = SplitMix64::new(0);
        assert_eq!(ref_rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(ref_rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(ref_rng.next_u64(), 0x06C4_5D18_8009_454F);

        let mut bounded = SplitMix64::new(7);
        let mut max_draw = 0u64;
        for _ in 0..20000 {
            max_draw = max_draw.max(bounded.next_bounded(10000));
        }
        assert!(max_draw < 10000);
        assert!(max_draw > 9000);
        assert_eq!(bounded.next_bounded(1), 0);
        assert_eq!(bounded.next_bounded(0), 0);
    }

    #[test]
    fn psm_spm_and_joint_reassemble_losslessly() {
        let tok = test_tokenizer();
        let fim_docs = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "export class Vec {\n  constructor(public x: number, public y: number) {}\n}\n",
            "const s = 'π≈3.14'; // 数字 🚀 mixed-width unicode",
            "\t\tif (x) {\n\t\t\treturn 0;\n\t\t}",
            "abc",
        ];

        // PSM
        let psm_opt = FimOptions {
            rate_basis_points: 10000,
            seed: 1234,
            mode: FimMode::Psm,
            ..Default::default()
        };
        let mut stats = FimStats::default();
        for (i, doc) in fim_docs.iter().enumerate() {
            let ids = transform(doc, i, &tok, &psm_opt, &mut stats);
            assert_eq!(ids.first().copied(), Some(psm_opt.prefix_id));
            let (p, s, m) = psm_spans(&ids, &psm_opt).expect("valid PSM frame");
            assert_eq!(
                format!("{}{}{}", tok.decode(&p), tok.decode(&m), tok.decode(&s)),
                *doc
            );
        }
        assert_eq!(stats.transformed, fim_docs.len());

        // SPM
        let spm_opt = FimOptions {
            rate_basis_points: 10000,
            seed: 1234,
            mode: FimMode::Spm,
            ..Default::default()
        };
        for (i, doc) in fim_docs.iter().enumerate() {
            let ids = transform(doc, i, &tok, &spm_opt, &mut FimStats::default());
            assert_eq!(ids.first().copied(), Some(spm_opt.suffix_id));
            let (p, s, m) = spm_spans(&ids, &spm_opt).expect("valid SPM frame");
            assert_eq!(
                format!("{}{}{}", tok.decode(&p), tok.decode(&m), tok.decode(&s)),
                *doc
            );
        }

        // Joint 50/50
        let joint_opt = FimOptions {
            rate_basis_points: 10000,
            seed: 42,
            mode: FimMode::Joint,
            ..Default::default()
        };
        let mut psm_count = 0usize;
        let mut spm_count = 0usize;
        for i in 0..200 {
            let doc = format!("function computeItem{i}(x: number): number {{ return x + {i}; }}");
            let ids = transform(&doc, i, &tok, &joint_opt, &mut FimStats::default());
            if ids[0] == joint_opt.prefix_id {
                psm_count += 1;
                let (p, s, m) = psm_spans(&ids, &joint_opt).unwrap();
                assert_eq!(
                    format!("{}{}{}", tok.decode(&p), tok.decode(&m), tok.decode(&s)),
                    doc
                );
            } else {
                spm_count += 1;
                let (p, s, m) = spm_spans(&ids, &joint_opt).unwrap();
                assert_eq!(
                    format!("{}{}{}", tok.decode(&p), tok.decode(&m), tok.decode(&s)),
                    doc
                );
            }
        }
        assert!((70..=130).contains(&psm_count), "psm_count={psm_count}");
        assert!((70..=130).contains(&spm_count), "spm_count={spm_count}");
    }

    #[test]
    fn rate_zero_and_mode_off_are_noops_and_guards_work() {
        let tok = test_tokenizer();
        let doc = "const x = 42; // hello";

        let off_rate = FimOptions {
            rate_basis_points: 0,
            seed: 1234,
            mode: FimMode::Psm,
            ..Default::default()
        };
        let mut s = FimStats::default();
        assert_eq!(transform(doc, 0, &tok, &off_rate, &mut s), tok.encode(doc));
        assert_eq!(s.transformed, 0);

        let off_mode = FimOptions {
            rate_basis_points: 10000,
            seed: 1234,
            mode: FimMode::Off,
            ..Default::default()
        };
        assert_eq!(transform(doc, 0, &tok, &off_mode, &mut s), tok.encode(doc));
        assert_eq!(s.transformed, 0);

        // Short and sentinel skips
        let all = FimOptions {
            rate_basis_points: 10000,
            seed: 1,
            mode: FimMode::Psm,
            ..Default::default()
        };
        let mut gs = FimStats::default();
        assert_eq!(transform("", 0, &tok, &all, &mut gs), Vec::<usize>::new());
        assert_eq!(transform("ab", 1, &tok, &all, &mut gs), tok.encode("ab"));
        assert_eq!(gs.skipped_short, 1);
        let hostile = "before <|fim_prefix|> after";
        assert_eq!(
            transform(hostile, 2, &tok, &all, &mut gs),
            tok.encode(hostile)
        );
        assert_eq!(gs.skipped_sentinel, 1);
    }

    #[test]
    fn beta_prefix_distribution_and_empty_suffix() {
        let tok = test_tokenizer();
        let opt = FimOptions {
            rate_basis_points: 10000,
            seed: 9999,
            mode: FimMode::Psm,
            ..Default::default()
        };
        let doc = "0123456789abcdefghij".repeat(10);
        let n_docs = 300;
        let mut total_ratio = 0.0f64;
        let mut empty_suffix = 0usize;
        for i in 0..n_docs {
            let ids = transform(&doc, i, &tok, &opt, &mut FimStats::default());
            let (p, s, _m) = psm_spans(&ids, &opt).unwrap();
            total_ratio += tok.decode(&p).len() as f64 / doc.len() as f64;
            if tok.decode(&s).is_empty() {
                empty_suffix += 1;
            }
        }
        let mean = total_ratio / n_docs as f64;
        assert!((0.70..=0.90).contains(&mean), "mean={mean}");
        assert!(
            (10..=60).contains(&empty_suffix),
            "empty_suffix={empty_suffix}"
        );
    }

    #[test]
    fn fim_unicode_boundary_edge_cases_and_custom_non_lt_sentinel() {
        let tok = test_tokenizer();
        let edge_docs = ["éa", "🚀", "中文", "a🚀b", "π≈3.14", "👨‍👩‍👧‍👦"];
        for mode in [FimMode::Psm, FimMode::Spm, FimMode::Joint] {
            let opt = FimOptions {
                rate_basis_points: 10000,
                seed: 777,
                mode,
                ..Default::default()
            };
            for (i, doc) in edge_docs.iter().enumerate() {
                for trial in 0..10 {
                    let ids = transform(doc, i * 10 + trial, &tok, &opt, &mut FimStats::default());
                    let (p, s, m) = if ids.first().copied() == Some(opt.prefix_id) {
                        psm_spans(&ids, &opt).expect("valid PSM frame")
                    } else {
                        spm_spans(&ids, &opt).expect("valid SPM frame")
                    };
                    assert_eq!(
                        format!("{}{}{}", tok.decode(&p), tok.decode(&m), tok.decode(&s)),
                        *doc
                    );
                }
            }
        }

        // Tokenizer with a custom special token that does NOT start with '<'.
        let custom_specials: Vec<String> = [
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "[CUSTOM_SEP]",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let fmt = train(&["hello world".to_string()], 300, &custom_specials, 1);
        let custom_tok = Tokenizer::from_format(&fmt).unwrap();
        let opt = FimOptions {
            rate_basis_points: 10000,
            seed: 1,
            mode: FimMode::Psm,
            ..Default::default()
        };
        let mut stats = FimStats::default();
        let doc = "alpha [CUSTOM_SEP] beta";
        let out = transform(doc, 0, &custom_tok, &opt, &mut stats);
        assert_eq!(out, custom_tok.encode(doc));
        assert_eq!(stats.skipped_sentinel, 1);
        assert_eq!(stats.transformed, 0);
    }
}
