//! Effort-scaled `<think>` budgets and lightweight streaming thinking-loop circuit breaker.

use std::collections::{HashMap, VecDeque};

use crate::speculative::SpeculativeStats;

/// Default thinking token budgets per [`ReasoningEffort`] tier.
pub const THINK_BUDGET_NONE: usize = 0;
pub const THINK_BUDGET_LOW: usize = 2048;
pub const THINK_BUDGET_MEDIUM: usize = 4096;
pub const THINK_BUDGET_HIGH: usize = 12288;

/// Normalized reasoning effort tier accepted across GenAI, Anthropic, and OpenAI shims.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    /// Parse a case-insensitive effort level (`none | low | medium | high | xhigh`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// Default thinking token budget for this effort tier (`None` = unbounded).
    pub fn default_thinking_budget(self) -> Option<usize> {
        match self {
            Self::None => Some(THINK_BUDGET_NONE),
            Self::Low => Some(THINK_BUDGET_LOW),
            Self::Medium => Some(THINK_BUDGET_MEDIUM),
            Self::High => Some(THINK_BUDGET_HIGH),
            Self::XHigh => None,
        }
    }
}

/// Reason why the streaming thinking-loop circuit breaker terminated `<think>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkLoopReason {
    RepeatedNgram,
    RepeatedLine,
    OscillatingReconsideration,
}

impl ThinkLoopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RepeatedNgram => "repeated_ngram",
            Self::RepeatedLine => "repeated_line",
            Self::OscillatingReconsideration => "oscillating_reconsideration",
        }
    }
}

/// Structured telemetry event emitted by the scheduler during generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeTelemetryEvent {
    ThinkingBudgetWrapUp {
        budget: usize,
        think_tokens: usize,
    },
    ThinkingLoopBreak {
        reason: ThinkLoopReason,
        think_tokens: usize,
    },
    SpeculativeSummary(SpeculativeStats),
}

const MULTI_WORD_RECONSIDERATION_MARKERS: &[&str] = &[
    "wait a second",
    "wait no",
    "no wait",
    "hold on",
    "let me reconsider",
    "on second thought",
];

const LINE_HISTORY_CAP: usize = 512;

fn is_pause_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.' | '!' | '?' | ';' | ':' | '\u{2014}' | '\u{2013}' | '-' | '\u{2026}'
    )
}

/// Lightweight streaming repetition detector for `<think>...</think>` blocks.
///
/// Tracks three bounded-memory signals:
/// 1. Repeated 6-word n-gram (`>= 3` occurrences in the recent 128-word window)
///    or consecutive 3-word repeat (`>= 4` times).
/// 2. Repeated normalized non-empty line (`>= 12` chars, `>= 3` occurrences).
/// 3. Oscillating reconsideration clauses (`>= 4` markers within the last 80 words).
#[derive(Debug, Clone)]
pub struct ThinkLoopGuard {
    ngram_size: usize,
    ngram_repeat_threshold: usize,
    line_repeat_threshold: usize,
    reconsider_window_words: usize,
    reconsider_threshold: usize,
    recent_words: VecDeque<String>,
    word_tail_buf: String,
    line_buf: String,
    line_history: VecDeque<String>,
    line_counts: HashMap<String, usize>,
    reconsider_word_indices: VecDeque<usize>,
    total_words: usize,
    triggered: Option<ThinkLoopReason>,
}

impl Default for ThinkLoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkLoopGuard {
    pub fn new() -> Self {
        Self {
            ngram_size: 6,
            ngram_repeat_threshold: 3,
            line_repeat_threshold: 3,
            reconsider_window_words: 80,
            reconsider_threshold: 4,
            recent_words: VecDeque::with_capacity(136),
            word_tail_buf: String::new(),
            line_buf: String::new(),
            line_history: VecDeque::with_capacity(LINE_HISTORY_CAP),
            line_counts: HashMap::new(),
            reconsider_word_indices: VecDeque::new(),
            total_words: 0,
            triggered: None,
        }
    }

    pub fn triggered(&self) -> Option<ThinkLoopReason> {
        self.triggered
    }

    /// Feed a newly decoded text delta from inside `<think>`.
    /// Returns `Some(reason)` on the first transition that trips the circuit breaker.
    pub fn push(&mut self, delta: &str) -> Option<ThinkLoopReason> {
        if self.triggered.is_some() || delta.is_empty() {
            return None;
        }

        // 1. Line repetition tracking.
        for ch in delta.chars() {
            if ch == '\n' {
                let norm = normalize_line(&self.line_buf);
                self.line_buf.clear();
                if norm.len() >= 12 {
                    if self.line_history.len() >= LINE_HISTORY_CAP {
                        if let Some(old) = self.line_history.pop_front() {
                            if let Some(c) = self.line_counts.get_mut(&old) {
                                *c = c.saturating_sub(1);
                                if *c == 0 {
                                    self.line_counts.remove(&old);
                                }
                            }
                        }
                    }
                    self.line_history.push_back(norm.clone());
                    let count = self.line_counts.entry(norm).or_insert(0);
                    *count += 1;
                    if *count >= self.line_repeat_threshold {
                        self.triggered = Some(ThinkLoopReason::RepeatedLine);
                        return self.triggered;
                    }
                }
            } else {
                self.line_buf.push(ch);
            }
        }

        // 2. Word / n-gram / reconsideration tracking.
        self.word_tail_buf.push_str(delta);
        let mut completed_words = Vec::new();
        let mut last_ws_end = 0usize;
        for (idx, ch) in self.word_tail_buf.char_indices() {
            if ch.is_whitespace() {
                if idx > last_ws_end {
                    completed_words.push(self.word_tail_buf[last_ws_end..idx].to_ascii_lowercase());
                }
                last_ws_end = idx + ch.len_utf8();
            }
        }
        if last_ws_end > 0 {
            self.word_tail_buf.drain(..last_ws_end);
        }

        for word in completed_words {
            self.total_words += 1;
            if self.recent_words.len() >= 128 {
                self.recent_words.pop_front();
            }
            self.recent_words.push_back(word);

            if self.check_reconsideration_clause() {
                self.triggered = Some(ThinkLoopReason::OscillatingReconsideration);
                return self.triggered;
            }
            if self.check_repeated_ngram() {
                self.triggered = Some(ThinkLoopReason::RepeatedNgram);
                return self.triggered;
            }
        }

        None
    }

    fn check_reconsideration_clause(&mut self) -> bool {
        let len = self.recent_words.len();
        if len == 0 {
            return false;
        }
        let last_raw = self.recent_words.back().map(String::as_str).unwrap_or("");
        let last_stripped = last_raw.trim_matches(is_pause_punct);
        let had_trailing_punct = last_raw.ends_with(is_pause_punct);

        // Single-word markers: require pause punctuation for "wait"/"actually" to avoid
        // false positives on normal prose ("wait for lock", "actually returns int").
        let single_matched = last_stripped == "hmm"
            || (had_trailing_punct && matches!(last_stripped, "wait" | "actually"));

        // Multi-word markers over the last 3 punctuation-normalized words.
        let start = len.saturating_sub(3);
        let tail_words: Vec<&str> = self
            .recent_words
            .iter()
            .skip(start)
            .map(|w| w.trim_matches(is_pause_punct))
            .filter(|w| !w.is_empty())
            .collect();
        let tail_phrase = tail_words.join(" ");
        let multi_matched = MULTI_WORD_RECONSIDERATION_MARKERS.iter().any(|m| {
            tail_phrase == *m
                || (tail_phrase.len() > m.len()
                    && tail_phrase.ends_with(m)
                    && tail_phrase.as_bytes()[tail_phrase.len() - m.len() - 1] == b' ')
        });

        if single_matched || multi_matched {
            self.reconsider_word_indices.push_back(self.total_words);
        }
        while let Some(&front) = self.reconsider_word_indices.front() {
            if self.total_words.saturating_sub(front) > self.reconsider_window_words {
                self.reconsider_word_indices.pop_front();
            } else {
                break;
            }
        }
        self.reconsider_word_indices.len() >= self.reconsider_threshold
    }

    fn check_repeated_ngram(&self) -> bool {
        let len = self.recent_words.len();
        // Check 6-word n-gram appearing >= 3 times in recent window.
        if len >= self.ngram_size * self.ngram_repeat_threshold {
            let needle_start = len - self.ngram_size;
            let mut hits = 0usize;
            for i in 0..=needle_start {
                let mut eq = true;
                for j in 0..self.ngram_size {
                    if self.recent_words[i + j] != self.recent_words[needle_start + j] {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    hits += 1;
                    if hits >= self.ngram_repeat_threshold {
                        return true;
                    }
                }
            }
        }

        // Check consecutive 3-word repeat >= 4 times.
        let short_n = 3usize;
        let short_reps = 4usize;
        if len >= short_n * short_reps {
            let base = len - short_n;
            let mut all_match = true;
            for r in 1..short_reps {
                let cmp = len - short_n * (r + 1);
                for j in 0..short_n {
                    if self.recent_words[cmp + j] != self.recent_words[base + j] {
                        all_match = false;
                        break;
                    }
                }
                if !all_match {
                    break;
                }
            }
            if all_match {
                return true;
            }
        }
        false
    }
}

fn normalize_line(raw: &str) -> String {
    raw.split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_effort_parses_and_maps_default_budgets() {
        assert_eq!(
            ReasoningEffort::parse("none").and_then(|e| e.default_thinking_budget()),
            Some(0)
        );
        assert_eq!(
            ReasoningEffort::parse("LOW").and_then(|e| e.default_thinking_budget()),
            Some(2048)
        );
        assert_eq!(
            ReasoningEffort::parse("medium").and_then(|e| e.default_thinking_budget()),
            Some(4096)
        );
        assert_eq!(
            ReasoningEffort::parse("high").and_then(|e| e.default_thinking_budget()),
            Some(12288)
        );
        assert_eq!(
            ReasoningEffort::parse("xhigh").map(|e| e.default_thinking_budget()),
            Some(None)
        );
        assert_eq!(ReasoningEffort::parse("turbo"), None);
    }

    #[test]
    fn guard_detects_repeated_ngram_loop() {
        let mut guard = ThinkLoopGuard::new();
        let phrase = "check the variable type in main ";
        let mut hit = None;
        for _ in 0..4 {
            for ch in phrase.chars() {
                let mut buf = [0u8; 4];
                if let Some(reason) = guard.push(ch.encode_utf8(&mut buf)) {
                    hit = Some(reason);
                    break;
                }
            }
            if hit.is_some() {
                break;
            }
        }
        assert_eq!(hit, Some(ThinkLoopReason::RepeatedNgram));
    }

    #[test]
    fn guard_detects_repeated_line_loop() {
        let mut guard = ThinkLoopGuard::new();
        let lines = "Step 1: inspect src/main.rs\nStep 1: inspect src/main.rs\nStep 1: inspect src/main.rs\n";
        let reason = guard.push(lines);
        assert_eq!(reason, Some(ThinkLoopReason::RepeatedLine));
    }

    #[test]
    fn guard_detects_oscillating_reconsideration_clauses() {
        let mut guard = ThinkLoopGuard::new();
        let text = "Option A looks right. Wait, maybe Option B is better. \
                    Actually, Option A is simpler. Hold on let me check B again. \
                    On second thought Option A wins. ";
        let reason = guard.push(text);
        assert_eq!(reason, Some(ThinkLoopReason::OscillatingReconsideration));
    }

    #[test]
    fn guard_allows_normal_non_repeating_reasoning() {
        let mut guard = ThinkLoopGuard::new();
        let normal = "First inspect Cargo.toml to check workspace members.\n\
                      Next read src/scheduler.rs to understand token quantum scheduling.\n\
                      We wait for the mutex and actually return an integer here.\n\
                      Finally wire the effort budget into all three HTTP protocol adapters.\n\
                      Everything looks consistent and ready to emit the patch. ";
        assert_eq!(guard.push(normal), None);
        assert_eq!(guard.triggered(), None);
    }

    #[test]
    fn guard_handles_multibyte_utf8_punctuation_variations_and_bounded_lines() {
        // Punctuation variations on reconsideration clauses + multi-byte UTF-8 emojis/CJK.
        let mut guard = ThinkLoopGuard::new();
        let text = "检查方案 A 🦀. Wait... maybe B is better. \
                    Hold on, let me re-verify A. \
                    On second thought, B might be faster. \
                    No, wait! Let me reconsider. ";
        let reason = guard.push(text);
        assert_eq!(reason, Some(ThinkLoopReason::OscillatingReconsideration));

        // Bounded line history cap under long unique xhigh reasoning.
        let mut long_guard = ThinkLoopGuard::new();
        for i in 0..700 {
            let line = format!("step_{i} check_{i} module_{i} verify_{i}\n");
            assert_eq!(long_guard.push(&line), None);
        }
        assert!(long_guard.line_counts.len() <= LINE_HISTORY_CAP);
    }
}
