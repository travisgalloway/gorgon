//! Public `Tokenizer` API: load a validated `v1` artifact, encode text -> ids,
//! decode ids -> text, and batch-encode documents in parallel via `rayon`.

use crate::bpe::Bpe;
use crate::format::{TokenizerError, TokenizerFormat};
use crate::pretokenizer::pretokenize;
use rayon::prelude::*;
use std::path::Path;

/// Repository metadata special tokens (#359).
pub const REPO_NAME_TOKEN: &str = "<|repo_name|>";
pub const FILE_SEP_TOKEN: &str = "<|file_sep|>";

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub bpe: Bpe,
    pub digit_group: usize,
    pub eos_token_id: usize,
    /// `(special_text, id)`, sorted longest-first for greedy longest-match splitting.
    specials: Vec<(String, usize)>,
    all_specials_start_with_lt: bool,
}

impl Tokenizer {
    pub fn from_format(format: &TokenizerFormat) -> Result<Self, TokenizerError> {
        format.validate()?;
        let bpe = Bpe::new(format);
        let digit_group = format.digit_group as usize;
        let mut specials: Vec<(String, usize)> = format
            .special_tokens
            .iter()
            .enumerate()
            .map(|(id, s)| (s.clone(), id))
            .collect();
        specials.sort_by(|a, b| {
            b.0.chars()
                .count()
                .cmp(&a.0.chars().count())
                .then_with(|| a.1.cmp(&b.1))
        });
        let all_specials_start_with_lt = specials.iter().all(|(s, _)| s.starts_with('<'));
        Ok(Self {
            bpe,
            digit_group,
            eos_token_id: 0,
            specials,
            all_specials_start_with_lt,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let format = TokenizerFormat::load(path)?;
        Self::from_format(&format)
    }

    pub fn vocab_size(&self) -> usize {
        self.bpe.vocab_size
    }

    pub fn specials(&self) -> &[(String, usize)] {
        &self.specials
    }

    pub fn all_specials_start_with_lt(&self) -> bool {
        self.all_specials_start_with_lt
    }

    pub fn repo_name_token_id(&self) -> Option<usize> {
        self.specials
            .iter()
            .find(|(text, _)| text == REPO_NAME_TOKEN)
            .map(|(_, id)| *id)
    }

    pub fn file_sep_token_id(&self) -> Option<usize> {
        self.specials
            .iter()
            .find(|(text, _)| text == FILE_SEP_TOKEN)
            .map(|(_, id)| *id)
    }

    /// Encode repository header with `<|repo_name|>` delimiter.
    pub fn encode_repo_header(&self, repo: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(id) = self.repo_name_token_id() {
            ids.push(id);
        } else {
            self.encode_into(REPO_NAME_TOKEN, &mut ids);
        }
        self.encode_into(&format!(" {repo}\n"), &mut ids);
        ids
    }

    /// Encode file separator with `<|file_sep|>` delimiter.
    pub fn encode_file_separator(&self, path: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(id) = self.file_sep_token_id() {
            ids.push(id);
        } else {
            self.encode_into(FILE_SEP_TOKEN, &mut ids);
        }
        self.encode_into(&format!(" {path}\n"), &mut ids);
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        self.encode_into(text, &mut ids);
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        self.bpe.decode(ids)
    }

    /// Append `text`'s token ids to `ids`.
    pub fn encode_into(&self, text: &str, ids: &mut Vec<usize>) {
        let mut scratch = Vec::with_capacity(64);
        self.encode_with_scratch(text, &mut scratch, ids);
    }

    /// Append `text`'s token ids to `ids`, reusing `scratch` for BPE symbols.
    pub fn encode_with_scratch(&self, text: &str, scratch: &mut Vec<usize>, ids: &mut Vec<usize>) {
        if self.specials.is_empty() {
            self.encode_segment(text, scratch, ids);
            return;
        }
        if self.all_specials_start_with_lt && !text.as_bytes().contains(&b'<') {
            self.encode_segment(text, scratch, ids);
            return;
        }

        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut idx = 0usize;
        let mut seg_start = 0usize;

        while idx < len {
            let check_here = !self.all_specials_start_with_lt || bytes[idx] == b'<';
            if check_here {
                let tail = &text[idx..];
                if let Some((sp_text, sp_id)) = self
                    .specials
                    .iter()
                    .find(|(sp, _)| !sp.is_empty() && tail.starts_with(sp.as_str()))
                {
                    if seg_start < idx {
                        self.encode_segment(&text[seg_start..idx], scratch, ids);
                    }
                    ids.push(*sp_id);
                    idx += sp_text.len();
                    seg_start = idx;
                    continue;
                }
            }
            let ch_len = text[idx..].chars().next().map_or(1, char::len_utf8);
            idx += ch_len;
        }

        if seg_start < len {
            self.encode_segment(&text[seg_start..len], scratch, ids);
        }
    }

    /// Encode many documents in parallel, preserving input order deterministically.
    pub fn batch_encode(&self, texts: &[String]) -> Vec<Vec<usize>> {
        texts
            .par_iter()
            .map(|text| {
                let mut scratch = Vec::with_capacity(64);
                let mut ids = Vec::with_capacity(text.len() / 3 + 4);
                self.encode_with_scratch(text, &mut scratch, &mut ids);
                ids
            })
            .collect()
    }

    fn encode_segment(&self, segment: &str, scratch: &mut Vec<usize>, ids: &mut Vec<usize>) {
        for pretoken in pretokenize(segment, self.digit_group) {
            self.bpe
                .encode_pretoken_with_scratch(&pretoken, scratch, ids);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::train;

    fn sample_corpus() -> Vec<String> {
        let base = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "interface Point { x: number; y: number; }",
            "export class Vec { constructor(public x: number, public y: number) {} }",
            "for (let i = 0; i < 1000; i++) { total += values[i]; }",
        ];
        (0..40)
            .flat_map(|_| base.iter().map(|s| (*s).to_string()))
            .collect()
    }

    fn specials() -> Vec<String> {
        [
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<mask>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    }

    fn trained(vocab: usize) -> TokenizerFormat {
        train(&sample_corpus(), vocab, &specials(), 1)
    }

    #[test]
    fn training_determinism_and_prefix_invariant() {
        let a = trained(2000);
        let b = trained(2000);
        assert_eq!(a.merges, b.merges);

        let vocab = specials().len() + 256 + a.merges.len();
        assert!(vocab <= 2000);
        assert!(vocab <= 65536);

        let half = a.merges.len() / 2;
        assert!(half > 0);
        let small = trained(specials().len() + 256 + half);
        assert_eq!(small.merges.len(), half);
        assert_eq!(small.merges, a.merges[..half]);

        let truncated = TokenizerFormat::new(
            a.special_tokens.clone(),
            a.digit_group,
            a.merges[..half].to_vec(),
        );
        truncated
            .validate()
            .expect("truncated format must validate");

        let fim_probe = "<|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>";
        let small_ids = Tokenizer::from_format(&small).unwrap().encode(fim_probe);
        let big_ids = Tokenizer::from_format(&a).unwrap().encode(fim_probe);
        let s_spec: Vec<usize> = small_ids
            .into_iter()
            .filter(|&id| id < specials().len())
            .collect();
        let b_spec: Vec<usize> = big_ids
            .into_iter()
            .filter(|&id| id < specials().len())
            .collect();
        assert_eq!(s_spec, vec![1, 3, 2]);
        assert_eq!(s_spec, b_spec);
    }

    #[test]
    fn format_validation_rejects_corrupt_artifacts() {
        trained(2000).validate().unwrap();
        assert!(TokenizerFormat::new(specials(), 3, vec![vec![99999, 0]])
            .validate()
            .is_err());
        assert!(TokenizerFormat::new(specials(), 3, vec![vec![0, 1, 2]])
            .validate()
            .is_err());
        assert!(TokenizerFormat::new(specials(), 0, vec![])
            .validate()
            .is_err());
        let mut bad_ver = TokenizerFormat::new(specials(), 3, vec![]);
        bad_ver.version = 2;
        assert!(bad_ver.validate().is_err());
        assert!(TokenizerFormat::new(
            vec!["<mask>".to_string(), "<|endoftext|>".to_string()],
            3,
            vec![]
        )
        .validate()
        .is_err());
    }

    #[test]
    fn specials_round_trip_and_batch_encode() {
        let tok = Tokenizer::from_format(&trained(2000)).unwrap();
        assert_eq!(tok.eos_token_id, 0);
        assert_eq!(tok.encode("<|endoftext|>"), vec![0]);
        assert_eq!(tok.encode("<mask>"), vec![5]);
        assert_eq!(tok.encode(""), Vec::<usize>::new());
        assert_eq!(tok.decode(&[]), "");

        for s in [
            "const x = 'π≈3.14'; // 数字",
            "function add(a: number, b: number) { return a + b; }",
            "\t\tif (x) {\n\t\t\treturn 0;\n\t\t}",
            "emoji 🚀 and tabs\t\tand  spaces",
            "prefix <|fim_prefix|> body <mask> end",
        ] {
            assert_eq!(tok.decode(&tok.encode(s)), s);
        }

        let corpus = sample_corpus();
        let batched = tok.batch_encode(&corpus);
        let serial: Vec<Vec<usize>> = corpus.iter().map(|s| tok.encode(s)).collect();
        assert_eq!(batched, serial);
    }

    #[test]
    fn indentation_seeding_and_no_composite_newlines() {
        let tok = Tokenizer::from_format(&trained(2000)).unwrap();
        assert_eq!(tok.encode("  ").len(), 1);
        assert_eq!(tok.encode("    ").len(), 1);
        assert_eq!(tok.encode("        ").len(), 1);
        assert_eq!(tok.encode("            ").len(), 1);
        assert_eq!(tok.encode("                ").len(), 1);
        assert_eq!(tok.encode("\t").len(), 1);

        for id in 0..tok.vocab_size() {
            let dec = tok.decode(&[id]);
            if dec.contains('\n') {
                assert_eq!(dec, "\n", "composite \\n token id {id}: {dec:?}");
            }
            if dec.contains('\r') {
                assert_eq!(dec, "\r", "composite \\r token id {id}: {dec:?}");
            }
        }
    }

    #[test]
    fn randomized_bpe_roundtrip_invalid_utf8_and_format_bounds() {
        use crate::fim::SplitMix64;

        let tok = Tokenizer::from_format(&trained(2000)).unwrap();
        let alphabet: &[&str] = &[
            "fn ",
            "let ",
            "const ",
            "return ",
            "it's",
            "WE'RE",
            "123456",
            "    ",
            "\t",
            "\n",
            "\r\n",
            "π",
            "≈",
            "数字",
            "🚀",
            "👨‍👩‍👧",
            "e\u{0301}",
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<mask>",
            "<|partial",
            "<>",
            " ",
        ];
        let mut rng = SplitMix64::new(0xC0DE_CAFE);
        for _ in 0..200 {
            let pieces = (rng.next_bounded(24) + 1) as usize;
            let mut doc = String::new();
            for _ in 0..pieces {
                let idx = rng.next_bounded(alphabet.len() as u64) as usize;
                doc.push_str(alphabet[idx]);
            }
            let ids = tok.encode(&doc);
            assert_eq!(tok.decode(&ids), doc, "round-trip failed for {doc:?}");
        }

        // Invalid UTF-8 byte sequences decode via U+FFFD without panicking; out-of-range IDs skipped.
        let sc = specials().len();
        let decoded_invalid = tok.decode(&[sc + 0xF0, sc + 0x9F, sc + 0xFF, 999_999]);
        assert!(
            decoded_invalid.contains('\u{FFFD}'),
            "expected replacement char, got {decoded_invalid:?}"
        );

        // Additional TokenizerFormat::validate edge cases: empty specials, negative digit_group,
        // negative merge parent, and self-referencing merge (id == ceiling).
        assert!(TokenizerFormat::new(vec![], 1, vec![]).validate().is_err());
        assert!(TokenizerFormat::new(specials(), -5, vec![])
            .validate()
            .is_err());
        assert!(TokenizerFormat::new(specials(), 1, vec![vec![-1, 0]])
            .validate()
            .is_err());
        let ceiling = (specials().len() + 256) as i64;
        assert!(TokenizerFormat::new(specials(), 1, vec![vec![ceiling, 0]])
            .validate()
            .is_err());
    }
}
