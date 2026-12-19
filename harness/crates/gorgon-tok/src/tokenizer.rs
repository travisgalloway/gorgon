//! Public `Tokenizer` API backed natively by the HuggingFace `tokenizers` crate
//! (`fancy-regex` pure-Rust backend) for guaranteed Rust ↔ Python bit-identity.

use crate::format::{TokenizerError, TokenizerFormat};
use rayon::prelude::*;
use std::path::Path;

/// Repository metadata special tokens (#359).
pub const REPO_NAME_TOKEN: &str = "<|repo_name|>";
pub const FILE_SEP_TOKEN: &str = "<|file_sep|>";

#[derive(Debug, Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    vocab_size: usize,
    pub digit_group: usize,
    pub eos_token_id: usize,
    /// `(special_text, id)`, sorted longest-first for deterministic inspection.
    specials: Vec<(String, usize)>,
    all_specials_start_with_lt: bool,
}

impl Tokenizer {
    /// Construct a validated `Tokenizer` from an in-memory HF `TokenizerFormat`.
    pub fn from_format(format: &TokenizerFormat) -> Result<Self, TokenizerError> {
        format.validate()?;
        let bytes = serde_json::to_vec(format)?;
        let inner = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| TokenizerError::Engine(e.to_string()))?;

        let digit_group = format.digit_group();
        let vocab_size = format.vocab_size();
        let mut specials: Vec<(String, usize)> = format
            .added_tokens
            .iter()
            .map(|t| (t.content.clone(), t.id as usize))
            .collect();
        specials.sort_by(|a, b| {
            b.0.chars()
                .count()
                .cmp(&a.0.chars().count())
                .then_with(|| a.1.cmp(&b.1))
        });
        let all_specials_start_with_lt = specials.iter().all(|(s, _)| s.starts_with('<'));

        Ok(Self {
            inner,
            vocab_size,
            digit_group,
            eos_token_id: 0,
            specials,
            all_specials_start_with_lt,
        })
    }

    /// Load and validate a standard HuggingFace `tokenizer.json` from `path`.
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let format = TokenizerFormat::load(path)?;
        Self::from_format(&format)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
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

    /// Encode UTF-8 text into token IDs (recognizing all added special tokens,
    /// without injecting post-processor BOS/EOS).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return Vec::new();
        }
        let encoding = self
            .inner
            .encode(text, false)
            .expect("HF BPE encoding of valid UTF-8 must not fail");
        encoding.get_ids().iter().map(|&id| id as usize).collect()
    }

    /// Decode token IDs back to UTF-8 text (preserving special tokens verbatim
    /// and skipping out-of-range IDs).
    pub fn decode(&self, ids: &[usize]) -> String {
        if ids.is_empty() {
            return String::new();
        }
        let u32_ids: Vec<u32> = ids
            .iter()
            .filter_map(|&id| {
                if id < self.vocab_size {
                    u32::try_from(id).ok()
                } else {
                    None
                }
            })
            .collect();
        if u32_ids.is_empty() {
            return String::new();
        }
        self.inner
            .decode(&u32_ids, false)
            .expect("HF ByteLevel decoding must not fail")
    }

    /// Append `text`'s token ids to `ids`.
    pub fn encode_into(&self, text: &str, ids: &mut Vec<usize>) {
        ids.extend(self.encode(text));
    }

    /// Append `text`'s token ids to `ids` (scratch buffer retained for API compatibility).
    pub fn encode_with_scratch(&self, text: &str, _scratch: &mut Vec<usize>, ids: &mut Vec<usize>) {
        self.encode_into(text, ids);
    }

    /// Encode many documents in parallel, preserving input order deterministically.
    pub fn batch_encode(&self, texts: &[String]) -> Vec<Vec<usize>> {
        texts.par_iter().map(|text| self.encode(text)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{DEFAULT_SPECIAL_TOKENS, MAX_VOCAB_SIZE};
    use crate::trainer::train;

    fn sample_corpus() -> Vec<String> {
        let base = [
            "function add(a: number, b: number): number { return a + b; }",
            "const greet = (name: string): string => `hello ${name}`;",
            "interface Point { x: number; y: number; }",
            "export class Vec { constructor(public x: number, public y: number) {} }",
            "for (let i = 0; i < 1000; i++) { total += values[i]; }",
            "const s = 'string'; const t = 'true'; const r = 'return';",
        ];
        (0..40)
            .flat_map(|_| base.iter().map(|s| (*s).to_string()))
            .collect()
    }

    fn specials() -> Vec<String> {
        DEFAULT_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    fn trained(vocab: usize) -> TokenizerFormat {
        train(&sample_corpus(), vocab, &specials(), 1)
    }

    #[test]
    fn all_16_special_tokens_single_id_round_trip() {
        let tok = Tokenizer::from_format(&trained(2000)).unwrap();
        assert_eq!(tok.eos_token_id, 0);
        assert_eq!(tok.repo_name_token_id(), Some(6));
        assert_eq!(tok.file_sep_token_id(), Some(7));

        for (expected_id, &sp) in DEFAULT_SPECIAL_TOKENS.iter().enumerate() {
            assert_eq!(
                tok.encode(sp),
                vec![expected_id],
                "special token {sp} must map to single ID {expected_id}"
            );
            assert_eq!(tok.decode(&[expected_id]), sp);

            let embedded = format!("alpha {sp} beta");
            let ids = tok.encode(&embedded);
            assert!(
                ids.contains(&expected_id),
                "embedded {sp} must contain ID {expected_id}"
            );
            assert_eq!(tok.decode(&ids), embedded);
        }
    }

    #[test]
    fn pretokenizer_matches_hf_split_isolated_exact_parity() {
        use crate::pretokenizer::{option_a_pattern, pretokenize};
        use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
        use tokenizers::{PreTokenizedString, PreTokenizer, SplitDelimiterBehavior};

        let hf_split = Split::new(
            SplitPattern::Regex(option_a_pattern(1)),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .expect("HF Split regex must compile");

        let cases = [
            "'string'",
            "'true'",
            "'return'",
            "'s'",
            "don't",
            " 123",
            "123",
            " 0",
            "0x1f",
            "1234567",
            "cafe\u{0301}",
            "a\u{0301}\u{0302}",
            "    const",
            "        x",
            "\t\tx",
            "  \n  ",
            "  \n    const x = 1;",
            "\r\n",
            "\n\n",
            "const x = 'π≈3.14'; // 数字",
            "emoji 🚀👨‍👩‍👧 and\u{00a0}nbsp\u{3000}full",
        ];

        for text in cases {
            let rust_pieces: Vec<String> = pretokenize(text, 1)
                .into_iter()
                .map(|b| String::from_utf8(b).expect("valid utf8"))
                .collect();

            let mut pts = PreTokenizedString::from(text);
            hf_split
                .pre_tokenize(&mut pts)
                .expect("HF Split pre_tokenize must succeed");
            let hf_pieces: Vec<String> = pts
                .get_splits(
                    tokenizers::OffsetReferential::Original,
                    tokenizers::OffsetType::Byte,
                )
                .into_iter()
                .map(|(s, _, _)| s.to_string())
                .collect();

            assert_eq!(
                rust_pieces, hf_pieces,
                "pretokenizer vs HF Split(Regex, Isolated) diverged on {text:?}"
            );
        }
    }

    #[test]
    fn option_a_code_strings_digits_and_combining_marks() {
        let tok = Tokenizer::from_format(&trained(2000)).unwrap();

        for s in [
            "'string'",
            "'true'",
            "'return'",
            " 123",
            "1234567",
            "cafe\u{0301}",
            "  \n    const x = 1;",
            "const x = 'π≈3.14'; // 数字",
            "function add(a: number, b: number) { return a + b; }",
            "\t\tif (x) {\n\t\t\treturn 0;\n\t\t}",
            "emoji 🚀 and tabs\t\tand  spaces",
            "<|im_start|>user\n<think>plan</think><tool_call>{}</tool_call><|im_end|>",
        ] {
            let ids = tok.encode(s);
            assert_eq!(tok.decode(&ids), s, "round-trip failed for {s:?}");
        }

        // Single-quoted code strings must not split `'s`, `'t`, `'re` as contractions.
        for kw in ["string", "true", "return"] {
            let quoted = format!("'{kw}'");
            let ids = tok.encode(&quoted);
            let pieces: Vec<String> = ids.iter().map(|&id| tok.decode(&[id])).collect();
            assert_eq!(
                pieces.first().map(String::as_str),
                Some("'"),
                "opening quote must stay separate for {quoted}: {pieces:?}"
            );
            assert_eq!(
                pieces.last().map(String::as_str),
                Some("'"),
                "closing quote must stay separate for {quoted}: {pieces:?}"
            );
        }

        // Unspaced single digits: " 123" -> [" ", "1", "2", "3"]
        let digit_ids = tok.encode(" 123");
        let digit_pieces: Vec<String> = digit_ids.iter().map(|&id| tok.decode(&[id])).collect();
        assert_eq!(digit_pieces, vec![" ", "1", "2", "3"]);

        // Batch encode matches serial encode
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
    fn randomized_bpe_roundtrip_and_invalid_utf8() {
        use crate::fim::SplitMix64;

        let tok = Tokenizer::from_format(&trained(2000)).unwrap();
        let alphabet: &[&str] = &[
            "fn ",
            "let ",
            "const ",
            "return ",
            "'string'",
            "'true'",
            "'return'",
            " 123456",
            "    ",
            "\t",
            "\n",
            "\r\n",
            "π",
            "≈",
            "数字",
            "🚀",
            "👨‍👩‍👧",
            "cafe\u{0301}",
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<mask|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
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
        assert!(tok.vocab_size() <= MAX_VOCAB_SIZE);
    }
}
