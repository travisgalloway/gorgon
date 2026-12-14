//! Code-oriented o200k-style pretokenizer.
//!
//! Splits UTF-8 text into raw-byte pre-tokens before BPE using exact Unicode
//! General Category classification (`\p{L}`, `\p{N}`, Unicode `White_Space`)
//! with an ASCII fast path. First match wins at each position:
//!
//! 1. Contraction: `'` + `(s|t|re|ve|m|ll|d)` (case-insensitive)
//! 2. Optional leading ASCII space + letter run: ` ?\p{L}+`
//! 3. Optional leading ASCII space + digit run capped at `digit_group`: ` ?\p{N}{1,digit_group}`
//! 4. Optional leading ASCII space + other run: ` ?[^\s\p{L}\p{N}]+`
//! 5. Isolated single newline (`\n` or `\r`) or contiguous horizontal whitespace run.

use unicode_general_category::{get_general_category, GeneralCategory};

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
    let sc: Vec<char> = text.chars().collect();
    let n = sc.len();
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut i = 0;

    while i < n {
        let start = i;

        // 1. Contraction
        if sc[i] == '\'' {
            if let Some(len) = contraction_length(&sc, i) {
                i += len;
                out.push(bytes_of(&sc, start, i));
                continue;
            }
        }

        // Optional single leading ASCII space (0x20) for rules 2-4
        let has_space = usize::from(sc[i] == ' ');
        let j = i + has_space;

        if j < n && is_letter(sc[j]) {
            // 2. Letters
            i = j;
            while i < n && is_letter(sc[i]) {
                i += 1;
            }
            out.push(bytes_of(&sc, start, i));
            continue;
        }
        if j < n && is_digit(sc[j]) {
            // 3. Digits (<= digit_group)
            i = j;
            let mut c = 0;
            while i < n && is_digit(sc[i]) && c < digit_group {
                i += 1;
                c += 1;
            }
            out.push(bytes_of(&sc, start, i));
            continue;
        }
        if j < n && is_other(sc[j]) {
            // 4. Other (punctuation/symbols)
            i = j;
            while i < n && is_other(sc[i]) {
                i += 1;
            }
            out.push(bytes_of(&sc, start, i));
            continue;
        }

        // 5. Newline or horizontal whitespace run
        if is_newline(sc[i]) {
            i += 1;
            out.push(bytes_of(&sc, start, i));
            continue;
        }
        while i < n && is_horizontal_whitespace(sc[i]) {
            i += 1;
        }
        out.push(bytes_of(&sc, start, i));
    }

    out
}

#[inline]
fn is_letter(c: char) -> bool {
    let v = c as u32;
    if v < 128 {
        let lower = v | 0x20;
        return (97..=122).contains(&lower);
    }
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

#[inline]
fn is_digit(c: char) -> bool {
    let v = c as u32;
    if v < 128 {
        return (48..=57).contains(&v);
    }
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline]
fn is_newline(c: char) -> bool {
    c == '\n' || c == '\r'
}

#[inline]
fn is_whitespace(c: char) -> bool {
    let v = c as u32;
    if v < 128 {
        return matches!(v, 0x20 | 0x09 | 0x0A | 0x0D | 0x0B | 0x0C);
    }
    c.is_whitespace()
}

#[inline]
fn is_horizontal_whitespace(c: char) -> bool {
    is_whitespace(c) && !is_newline(c)
}

#[inline]
fn is_other(c: char) -> bool {
    !is_whitespace(c) && !is_letter(c) && !is_digit(c)
}

fn contraction_length(sc: &[char], i: usize) -> Option<usize> {
    let low = |k: usize| -> Option<u32> {
        let p = i + k;
        let v = (*sc.get(p)?) as u32;
        Some(if v < 128 { v | 0x20 } else { v })
    };
    let a = low(1)?;
    if let Some(b) = low(2) {
        // re / ve / ll
        if matches!((a, b), (114, 101) | (118, 101) | (108, 108)) {
            return Some(3);
        }
    }
    if matches!(a, 115 | 116 | 109 | 100) {
        // s / t / m / d
        return Some(2);
    }
    None
}

#[inline]
fn bytes_of(sc: &[char], start: usize, end: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(end - start);
    let mut buf = [0u8; 4];
    for &c in &sc[start..end] {
        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
    }
    out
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
            vec!["  ", "\n", "    ", "const", " x", " =", " 1", ";"]
        );
    }

    #[test]
    fn digit_runs_split_at_digit_group() {
        assert_eq!(pretok("1234567"), vec!["1", "2", "3", "4", "5", "6", "7"]);
        let g3: Vec<String> = pretokenize("1234567", 3)
            .into_iter()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .collect();
        assert_eq!(g3, vec!["123", "456", "7"]);
    }

    #[test]
    fn indentation_run_isolated_from_word() {
        assert_eq!(pretok("    end"), vec!["    ", "end"]);
    }

    #[test]
    fn leading_space_attaches_to_word() {
        assert_eq!(pretok("hello world"), vec!["hello", " world"]);
    }

    #[test]
    fn contractions_split_case_insensitively() {
        assert_eq!(pretok("it's"), vec!["it", "'s"]);
        assert_eq!(pretok("WE'RE"), vec!["WE", "'RE"]);
        assert_eq!(pretok("I'll"), vec!["I", "'ll"]);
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
