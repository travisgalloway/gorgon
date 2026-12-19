//! Option A non-lookahead code pretokenizer.
//!
//! Splits UTF-8 text into raw-byte pre-tokens before BPE using the exact same
//! non-lookahead regex embedded in HuggingFace `Split(Regex, behavior="Isolated")`:
//!
//! - ` ?[\p{L}\p{M}]+` — optional leading ASCII space + letter/combining-mark run
//! - `\p{N}` (or `\p{N}{1,<digit_group>}`) — unspaced digit run capped at `digit_group`
//! - ` ?[^\s\p{L}\p{M}\p{N}]+` — optional leading ASCII space + symbol/punctuation run
//! - `[\r\n]` — isolated single newline (`\n` or `\r`)
//! - `[^\S\r\n]+` — contiguous horizontal whitespace run (isolates indentation without lookahead)
//!
//! Unconditional English contraction splitting (`'(s|t|re|ve|m|ll|d)`) is intentionally
//! omitted so single-quoted code strings (`'string'`, `'true'`, `'return'`) are never mangled.

use regex::Regex;
use std::sync::OnceLock;

/// Canonical Option A non-lookahead pretokenizer regex for `digit_group == 1`.
pub const OPTION_A_PATTERN: &str =
    r" ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|[\r\n]|[^\S\r\n]+";

/// Build the Option A non-lookahead pretokenizer regex pattern for `digit_group`.
///
/// # Panics
///
/// Panics if `digit_group == 0`.
pub fn option_a_pattern(digit_group: usize) -> String {
    assert!(
        digit_group > 0,
        "digit_group must be positive, got {digit_group}"
    );
    if digit_group == 1 {
        OPTION_A_PATTERN.to_string()
    } else {
        format!(
            r" ?[\p{{L}}\p{{M}}]+|\p{{N}}{{1,{digit_group}}}| ?[^\s\p{{L}}\p{{M}}\p{{N}}]+|[\r\n]|[^\S\r\n]+"
        )
    }
}

fn default_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(OPTION_A_PATTERN).expect("OPTION_A_PATTERN must be valid regex"))
}

/// Split `text` into pre-tokens, each returned as its raw UTF-8 bytes.
///
/// # Panics
///
/// Panics if `digit_group == 0`.
pub fn pretokenize(text: &str, digit_group: usize) -> Vec<Vec<u8>> {
    assert!(
        digit_group > 0,
        "digit_group must be positive, got {digit_group}"
    );
    if digit_group == 1 {
        default_regex()
            .find_iter(text)
            .map(|m| m.as_str().as_bytes().to_vec())
            .collect()
    } else {
        let re = Regex::new(&option_a_pattern(digit_group))
            .expect("option_a_pattern must be valid regex");
        re.find_iter(text)
            .map(|m| m.as_str().as_bytes().to_vec())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pretok(s: &str) -> Vec<String> {
        pretokenize(s, 1)
            .into_iter()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .collect()
    }

    #[test]
    fn indentation_and_newline_separation() {
        assert_eq!(
            pretok("  \n    const x = 1;"),
            vec!["  ", "\n", "    ", "const", " x", " =", " ", "1", ";"]
        );
    }

    #[test]
    fn single_quoted_code_strings_not_mangled() {
        assert_eq!(pretok("'string'"), vec!["'", "string", "'"]);
        assert_eq!(pretok("'true'"), vec!["'", "true", "'"]);
        assert_eq!(pretok("'return'"), vec!["'", "return", "'"]);
    }

    #[test]
    fn digits_unspaced_and_capped_by_digit_group() {
        assert_eq!(pretok(" 123"), vec![" ", "1", "2", "3"]);
        assert_eq!(pretok("1234567"), vec!["1", "2", "3", "4", "5", "6", "7"]);
        let g3: Vec<String> = pretokenize("1234567", 3)
            .into_iter()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .collect();
        assert_eq!(g3, vec!["123", "456", "7"]);
    }

    #[test]
    fn indentation_run_isolated_from_word() {
        assert_eq!(pretok("    const"), vec!["    ", "const"]);
        assert_eq!(pretok("    end"), vec!["    ", "end"]);
    }

    #[test]
    fn leading_space_attaches_to_word() {
        assert_eq!(pretok("hello world"), vec!["hello", " world"]);
    }

    #[test]
    fn unicode_combining_marks_stay_with_base_letter() {
        assert_eq!(pretok("cafe\u{0301}"), vec!["cafe\u{0301}"]);
        assert_eq!(pretok(" cafe\u{0301}"), vec![" cafe\u{0301}"]);
    }

    #[test]
    fn unicode_letters_digits_and_symbols() {
        assert_eq!(
            pretok("const x = 'π≈3.14'; // 数字"),
            vec![
                "const", " x", " =", " '", "π", "≈", "3", ".", "1", "4", "';", " //", " 数字"
            ]
        );
    }

    #[test]
    #[should_panic(expected = "digit_group must be positive")]
    fn rejects_zero_digit_group() {
        let _ = pretokenize("123", 0);
    }
}
