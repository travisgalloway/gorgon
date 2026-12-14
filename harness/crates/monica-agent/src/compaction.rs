//! Staged two-tier context compaction with a protected window invariant.
//!
//! Mirrors Gorgon's empirical T4 compaction design:
//! - **Tier 1 (soft threshold, default `0.60`)**: rule-based elision replacing bulky
//!   middle-region tool observation bodies (`<tool_response>...</tool_response>` or raw
//!   tool/user observation messages) with `[Output elided: N chars]`.
//! - **Tier 2 (hard threshold, default `0.85`)**: progressive summarization of the oldest
//!   middle-region turns into a concise narrative message (`[Context Summary: ...]`).
//! - **Protected window**: the initial preamble (leading system messages + first user
//!   task prompt) and the most recent `>= 2` turns are strictly preserved verbatim.
//! - **Zero lossless recall**: intentionally omits any `recall_event` tool or external
//!   recovery cache.

use std::sync::OnceLock;

use monica_client::{parse_tool_calls, ChatMessage};
use regex::Regex;
use serde::{Deserialize, Serialize};

/// Default usable context window in tokens.
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 8192;
/// Default soft threshold fraction triggering Tier 1 rule-based elision.
pub const DEFAULT_SOFT_THRESHOLD: f64 = 0.60;
/// Default hard threshold fraction triggering Tier 2 progressive summarization.
pub const DEFAULT_HARD_THRESHOLD: f64 = 0.85;
/// Minimum and default number of recent turns strictly protected verbatim.
pub const DEFAULT_PROTECT_RECENT_TURNS: usize = 2;
/// Minimum character count for an observation body to be elided.
pub const DEFAULT_ELISION_CHAR_THRESHOLD: usize = 200;
/// Opening delimiter for tool responses in prompt history.
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
/// Closing delimiter for tool responses in prompt history.
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";

fn tool_response_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)(<tool_response>)(.*?)(</tool_response>)")
            .expect("valid tool_response regex")
    })
}

fn elided_count_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\[Output elided: (\d+) chars\]").expect("valid elided_count regex")
    })
}

/// Configuration for [`ContextCompactor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionConfig {
    pub max_context_tokens: usize,
    pub soft_threshold: f64,
    pub hard_threshold: f64,
    pub protect_recent_turns: usize,
    pub elision_char_threshold: usize,
    pub summary_role: String,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            soft_threshold: DEFAULT_SOFT_THRESHOLD,
            hard_threshold: DEFAULT_HARD_THRESHOLD,
            protect_recent_turns: DEFAULT_PROTECT_RECENT_TURNS,
            elision_char_threshold: DEFAULT_ELISION_CHAR_THRESHOLD,
            summary_role: "user".to_string(),
        }
    }
}

/// Detailed telemetry emitted by a compaction pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionReport {
    pub compacted: bool,
    pub elision_applied: bool,
    pub summarization_applied: bool,
    pub initial_tokens: usize,
    pub final_tokens: usize,
    pub elided_observations: usize,
    pub elided_chars_total: usize,
    pub summarized_turns: usize,
    pub summary_text: Option<String>,
}

/// Heuristic token estimator for a single string: `max(words, (chars + 3) / 4)`.
pub fn estimate_text_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let chars = text.chars().count();
    words.max(chars.div_ceil(4))
}

/// Heuristic token estimator for a conversation history (with 4-token per-message overhead).
pub fn estimate_tokens(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|msg| 4 + estimate_text_tokens(&msg.content))
        .sum()
}

/// Partitions `messages` into `(preamble, middle_turns, recent_turns)`.
///
/// - **Preamble**: all leading system messages up to and including the first `user` message.
/// - **Recent turns**: at least `max(2, protect_recent_turns)` trailing turns.
/// - **Middle turns**: turns strictly between preamble and recent turns.
pub fn partition_conversation(
    messages: &[ChatMessage],
    protect_recent_turns: usize,
) -> (
    Vec<ChatMessage>,
    Vec<Vec<ChatMessage>>,
    Vec<Vec<ChatMessage>>,
) {
    let recent_k = protect_recent_turns.max(2);
    if messages.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let Some(first_user_idx) = messages.iter().position(|m| m.role == "user") else {
        return (messages.to_vec(), Vec::new(), Vec::new());
    };

    let preamble = messages[..=first_user_idx].to_vec();
    let remainder = &messages[first_user_idx + 1..];
    if remainder.is_empty() {
        return (preamble, Vec::new(), Vec::new());
    }

    let mut turns: Vec<Vec<ChatMessage>> = Vec::new();
    let mut current_turn: Vec<ChatMessage> = Vec::new();

    for msg in remainder {
        if msg.role == "assistant" {
            if !current_turn.is_empty() {
                turns.push(std::mem::take(&mut current_turn));
            }
            current_turn.push(msg.clone());
        } else if current_turn.is_empty() {
            // Leading non-assistant message in remainder (e.g. prior summary turn).
            turns.push(vec![msg.clone()]);
        } else {
            current_turn.push(msg.clone());
        }
    }
    if !current_turn.is_empty() {
        turns.push(current_turn);
    }

    if turns.len() <= recent_k {
        return (preamble, Vec::new(), turns);
    }

    let split_idx = turns.len() - recent_k;
    let recent_turns = turns.split_off(split_idx);
    (preamble, turns, recent_turns)
}

/// Replaces bulky tool observations in `content` with `[Output elided: N chars]`.
///
/// Never elides `[Context Summary:` messages or already-elided blocks.
/// Returns `(elided_content, elided_blocks_count, elided_chars_count)`.
pub fn elide_observation_content(
    content: &str,
    elision_char_threshold: usize,
) -> (String, usize, usize) {
    if content.trim_start().starts_with("[Context Summary:") {
        return (content.to_string(), 0, 0);
    }

    if content.contains(TOOL_RESPONSE_OPEN) {
        let mut elided_blocks = 0usize;
        let mut elided_chars = 0usize;
        let new_content =
            tool_response_regex().replace_all(content, |caps: &regex::Captures<'_>| {
                let prefix = &caps[1];
                let body = &caps[2];
                let suffix = &caps[3];
                let trimmed = body.trim();
                if trimmed.starts_with("[Output elided:") {
                    return caps[0].to_string();
                }
                let n_chars = trimmed.chars().count();
                if n_chars > elision_char_threshold {
                    elided_blocks += 1;
                    elided_chars += n_chars;
                    format!("{prefix}\n[Output elided: {n_chars} chars]\n{suffix}")
                } else {
                    caps[0].to_string()
                }
            });
        return (new_content.into_owned(), elided_blocks, elided_chars);
    }

    if content.trim_start().starts_with("[Output elided:") {
        return (content.to_string(), 0, 0);
    }

    let trimmed = content.trim();
    let n_chars = trimmed.chars().count();
    if n_chars > elision_char_threshold {
        (format!("[Output elided: {n_chars} chars]"), 1, n_chars)
    } else {
        (content.to_string(), 0, 0)
    }
}

/// Deterministic extractive narrative summary used when no custom summarizer is provided.
pub fn deterministic_narrative_summary(turns: &[Vec<ChatMessage>]) -> String {
    let mut actions: Vec<String> = Vec::new();
    let mut observations: Vec<String> = Vec::new();

    for turn in turns {
        for msg in turn {
            if msg.role == "assistant" {
                if let Ok((_, calls)) = parse_tool_calls(&msg.content) {
                    for call in calls {
                        let path = call
                            .arguments
                            .get("path")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        match call.name.as_str() {
                            "read" if !path.is_empty() => actions.push(format!("read {path}")),
                            "edit" if !path.is_empty() => actions.push(format!("edited {path}")),
                            "glob" => actions.push("listed files via glob".to_string()),
                            "grep" => actions.push("searched codebase via grep".to_string()),
                            "update_plan" => actions.push("updated execution plan".to_string()),
                            other => actions.push(format!("called {other}")),
                        }
                    }
                }
            } else if msg.role == "user" || msg.role == "tool" {
                if let Some(caps) = elided_count_regex().captures(&msg.content) {
                    observations.push(format!("observed {} chars elided output", &caps[1]));
                } else if msg.content.to_ascii_lowercase().contains("error") {
                    observations.push("encountered error".to_string());
                }
            }
        }
    }

    let act_summary = if actions.is_empty() {
        "executed multi-step operations".to_string()
    } else {
        actions.join(", ")
    };
    let obs_summary = if observations.is_empty() {
        "completed successfully".to_string()
    } else {
        observations.join("; ")
    };

    format!(
        "Prior turns compressed into narrative. Executed: {act_summary}. Observations: {obs_summary}."
    )
}

/// Staged two-tier context compactor (Tier 1 soft elision + Tier 2 hard summarization).
#[derive(Debug, Clone)]
pub struct ContextCompactor {
    config: CompactionConfig,
}

impl Default for ContextCompactor {
    fn default() -> Self {
        Self::new(CompactionConfig::default())
    }
}

impl ContextCompactor {
    /// Creates a new compactor enforcing `protect_recent_turns >= 2`.
    pub fn new(mut config: CompactionConfig) -> Self {
        config.protect_recent_turns = config.protect_recent_turns.max(2);
        Self { config }
    }

    /// Returns the active [`CompactionConfig`].
    pub fn config(&self) -> &CompactionConfig {
        &self.config
    }

    /// Runs staged compaction using the deterministic extractive summarizer.
    pub fn compact_with_report(
        &self,
        messages: &[ChatMessage],
    ) -> (Vec<ChatMessage>, CompactionReport) {
        self.compact_with_summarizer(messages, deterministic_narrative_summary)
    }

    /// Runs staged compaction using a caller-supplied summarizer closure for Tier 2.
    pub fn compact_with_summarizer<F>(
        &self,
        messages: &[ChatMessage],
        mut summarizer: F,
    ) -> (Vec<ChatMessage>, CompactionReport)
    where
        F: FnMut(&[Vec<ChatMessage>]) -> String,
    {
        let initial_tokens = estimate_tokens(messages);
        let soft_budget =
            (self.config.soft_threshold * self.config.max_context_tokens as f64) as usize;
        let hard_budget =
            (self.config.hard_threshold * self.config.max_context_tokens as f64) as usize;

        if initial_tokens <= soft_budget {
            return (
                messages.to_vec(),
                CompactionReport {
                    initial_tokens,
                    final_tokens: initial_tokens,
                    ..Default::default()
                },
            );
        }

        let (preamble, middle_turns, recent_turns) =
            partition_conversation(messages, self.config.protect_recent_turns);

        if middle_turns.is_empty() {
            return (
                messages.to_vec(),
                CompactionReport {
                    initial_tokens,
                    final_tokens: initial_tokens,
                    ..Default::default()
                },
            );
        }

        // Tier 1: Soft-threshold rule-based elision on middle turns only.
        let mut elision_applied = false;
        let mut total_elided_obs = 0usize;
        let mut total_elided_chars = 0usize;
        let mut elided_middle: Vec<Vec<ChatMessage>> = Vec::with_capacity(middle_turns.len());

        for turn in &middle_turns {
            let mut new_turn = Vec::with_capacity(turn.len());
            for msg in turn {
                if msg.role == "user" || msg.role == "tool" {
                    let (new_content, n_obs, n_chars) =
                        elide_observation_content(&msg.content, self.config.elision_char_threshold);
                    if n_obs > 0 {
                        elision_applied = true;
                        total_elided_obs += n_obs;
                        total_elided_chars += n_chars;
                        new_turn.push(ChatMessage {
                            role: msg.role.clone(),
                            content: new_content,
                        });
                        continue;
                    }
                }
                new_turn.push(msg.clone());
            }
            elided_middle.push(new_turn);
        }

        let mut candidate = Vec::new();
        candidate.extend(preamble.iter().cloned());
        for t in &elided_middle {
            candidate.extend(t.iter().cloned());
        }
        for t in &recent_turns {
            candidate.extend(t.iter().cloned());
        }

        let tokens_after_elision = estimate_tokens(&candidate);
        if tokens_after_elision <= hard_budget {
            return (
                candidate,
                CompactionReport {
                    compacted: elision_applied,
                    elision_applied,
                    summarization_applied: false,
                    initial_tokens,
                    final_tokens: tokens_after_elision,
                    elided_observations: total_elided_obs,
                    elided_chars_total: total_elided_chars,
                    summarized_turns: 0,
                    summary_text: None,
                },
            );
        }

        // Tier 2: Hard-threshold progressive summarization of oldest middle turns.
        // Idempotency guard: if the middle region is already a single `[Context Summary:` message,
        // there are no unsummarized turns left to compress.
        let is_single_existing_summary = elided_middle.len() == 1
            && elided_middle[0].len() == 1
            && elided_middle[0][0]
                .content
                .trim_start()
                .starts_with("[Context Summary:");
        if is_single_existing_summary {
            return (
                candidate,
                CompactionReport {
                    compacted: elision_applied,
                    elision_applied,
                    summarization_applied: false,
                    initial_tokens,
                    final_tokens: tokens_after_elision,
                    elided_observations: total_elided_obs,
                    elided_chars_total: total_elided_chars,
                    summarized_turns: 0,
                    summary_text: None,
                },
            );
        }

        let mut best_messages = candidate;
        let mut best_tokens = tokens_after_elision;
        let mut best_summary = None;
        let mut summarized_turns = 0usize;

        for k in 1..=elided_middle.len() {
            let to_summarize = &elided_middle[..k];
            let remaining = &elided_middle[k..];
            let summary_text = {
                let s = summarizer(to_summarize);
                if s.trim().is_empty() {
                    deterministic_narrative_summary(to_summarize)
                } else {
                    s.trim().to_string()
                }
            };

            let summary_msg = ChatMessage {
                role: self.config.summary_role.clone(),
                content: format!("[Context Summary: {summary_text}]"),
            };

            let mut trial = Vec::new();
            trial.extend(preamble.iter().cloned());
            trial.push(summary_msg);
            for t in remaining {
                trial.extend(t.iter().cloned());
            }
            for t in &recent_turns {
                trial.extend(t.iter().cloned());
            }

            let trial_tokens = estimate_tokens(&trial);
            best_messages = trial;
            best_tokens = trial_tokens;
            best_summary = Some(summary_text);
            summarized_turns = k;

            if trial_tokens <= hard_budget {
                break;
            }
        }

        (
            best_messages,
            CompactionReport {
                compacted: true,
                elision_applied,
                summarization_applied: true,
                initial_tokens,
                final_tokens: best_tokens,
                elided_observations: total_elided_obs,
                elided_chars_total: total_elided_chars,
                summarized_turns,
                summary_text: best_summary,
            },
        )
    }

    /// Convenience wrapper returning only the compacted messages.
    pub fn compact(&self, messages: &[ChatMessage]) -> Vec<ChatMessage> {
        self.compact_with_report(messages).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: impl Into<String>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.into(),
        }
    }

    #[test]
    fn soft_elision_elides_middle_observations_and_protects_preamble_and_recent_turns() {
        let large_payload = "x".repeat(600);
        let recent_payload = "y".repeat(600);
        let messages = vec![
            msg("system", "You are Monica."),
            msg("user", "Fix the bug in src/lib.rs"),
            // Middle turn 1
            msg(
                "assistant",
                r#"<tool_call>{"name":"read","arguments":{"path":"src/lib.rs"}}</tool_call>"#,
            ),
            msg(
                "user",
                format!("<tool_response>\n{large_payload}\n</tool_response>"),
            ),
            // Recent turn 1 (protected)
            msg(
                "assistant",
                r#"<tool_call>{"name":"read","arguments":{"path":"src/main.rs"}}</tool_call>"#,
            ),
            msg(
                "user",
                format!("<tool_response>\n{recent_payload}\n</tool_response>"),
            ),
            // Recent turn 2 (protected)
            msg("assistant", "Analyzing findings..."),
            msg("user", "Continue"),
        ];

        let compactor = ContextCompactor::new(CompactionConfig {
            max_context_tokens: 450,
            soft_threshold: 0.60,
            hard_threshold: 0.85,
            protect_recent_turns: 2,
            elision_char_threshold: 200,
            summary_role: "user".to_string(),
        });

        let (out, report) = compactor.compact_with_report(&messages);
        assert!(report.compacted);
        assert!(report.elision_applied);
        assert!(!report.summarization_applied);
        assert_eq!(report.elided_observations, 1);
        assert_eq!(report.elided_chars_total, 600);
        assert!(report.final_tokens < report.initial_tokens);

        // Preamble untouched
        assert_eq!(out[0], messages[0]);
        assert_eq!(out[1], messages[1]);
        // Middle observation elided
        assert!(out[3].content.contains("[Output elided: 600 chars]"));
        // Recent 2 turns verbatim
        assert_eq!(out[4], messages[4]);
        assert_eq!(out[5], messages[5]);
        assert_eq!(out[6], messages[6]);
        assert_eq!(out[7], messages[7]);
    }

    #[test]
    fn hard_threshold_summarizes_oldest_middle_turns_verbatim_preserving_recent() {
        let mut messages = vec![
            msg("system", "System preamble"),
            msg("user", "Initial task"),
        ];
        for i in 0..5 {
            messages.push(msg(
                "assistant",
                format!(
                    r#"Thinking step {i}: {} <tool_call>{{"name":"read","arguments":{{"path":"f{i}.rs"}}}}</tool_call>"#,
                    "detail ".repeat(40)
                ),
            ));
            messages.push(msg(
                "user",
                format!("<tool_response>\n{}\n</tool_response>", "data".repeat(120)),
            ));
        }

        let compactor = ContextCompactor::new(CompactionConfig {
            max_context_tokens: 400,
            soft_threshold: 0.50,
            hard_threshold: 0.70,
            protect_recent_turns: 2,
            elision_char_threshold: 100,
            summary_role: "user".to_string(),
        });

        let (out, report) = compactor.compact_with_report(&messages);
        assert!(report.compacted);
        assert!(report.summarization_applied);
        assert!(report.summarized_turns >= 1);
        assert!(report.summary_text.is_some());

        // Preamble verbatim
        assert_eq!(out[0], messages[0]);
        assert_eq!(out[1], messages[1]);
        // Summary message injected right after preamble
        assert!(out[2].content.starts_with("[Context Summary:"));
        // Last 2 turns (4 messages) verbatim
        let tail_len = 4;
        assert_eq!(
            &out[out.len() - tail_len..],
            &messages[messages.len() - tail_len..]
        );
    }

    #[test]
    fn protect_recent_turns_enforces_minimum_of_two() {
        let compactor = ContextCompactor::new(CompactionConfig {
            protect_recent_turns: 0,
            ..Default::default()
        });
        assert_eq!(compactor.config().protect_recent_turns, 2);
    }

    #[test]
    fn tiny_budget_compaction_is_idempotent_and_never_elides_context_summary() {
        let mut messages = vec![
            msg("system", "System prompt must survive."),
            msg("user", "Initial user task must survive."),
        ];
        for i in 0..4 {
            messages.push(msg(
                "assistant",
                format!(
                    r#"<tool_call>{{"name":"read","arguments":{{"path":"file_{i}.rs"}}}}</tool_call>"#
                ),
            ));
            messages.push(msg(
                "user",
                format!("<tool_response>\n{}\n</tool_response>", "a".repeat(300)),
            ));
        }

        // Tiny budget far smaller than even the protected preamble + recent turns.
        let compactor = ContextCompactor::new(CompactionConfig {
            max_context_tokens: 20,
            soft_threshold: 0.60,
            hard_threshold: 0.85,
            protect_recent_turns: 2,
            elision_char_threshold: 20,
            summary_role: "user".to_string(),
        });

        let (first_out, first_report) = compactor.compact_with_report(&messages);
        assert!(first_report.compacted);
        assert!(first_report.summarization_applied);
        // System + initial user preserved verbatim.
        assert_eq!(first_out[0], messages[0]);
        assert_eq!(first_out[1], messages[1]);
        // Summary preserved intact (not elided).
        assert!(first_out[2].content.starts_with("[Context Summary:"));
        // Last 2 turns (4 messages) preserved verbatim.
        assert_eq!(
            &first_out[first_out.len() - 4..],
            &messages[messages.len() - 4..]
        );

        // Second compaction pass on the already-compacted history MUST be a strict no-op.
        let (second_out, second_report) = compactor.compact_with_report(&first_out);
        assert!(
            !second_report.compacted,
            "second compaction should be idempotent, got {second_report:?}"
        );
        assert!(!second_report.elision_applied);
        assert!(!second_report.summarization_applied);
        assert_eq!(second_out, first_out);
    }

    #[test]
    fn multi_block_tool_response_elides_only_bulky_unelided_blocks() {
        let content = format!(
            "<tool_response>\n[Output elided: 500 chars]\n</tool_response>\n\
             <tool_response>\n{}\n</tool_response>\n\
             <tool_response>\nsmall\n</tool_response>",
            "q".repeat(250)
        );
        let (elided, blocks, chars) = elide_observation_content(&content, 100);
        assert_eq!(blocks, 1);
        assert_eq!(chars, 250);
        assert!(elided.contains("[Output elided: 500 chars]"));
        assert!(elided.contains("[Output elided: 250 chars]"));
        assert!(elided.contains("small"));
    }

    #[test]
    fn randomized_compaction_invariants_hold_across_diverse_histories_and_budgets() {
        let mut seed: u64 = 0xC049_AC71_0000_0042;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for case_idx in 0..60usize {
            let n_turns = (next_u64() as usize) % 9; // 0..=8 turns
            let mut messages = vec![
                msg("system", format!("System prompt case {case_idx}")),
                msg("user", format!("Solve task {case_idx}")),
            ];
            for t in 0..n_turns {
                let thought_len = ((next_u64() as usize) % 60) + 5;
                messages.push(msg(
                    "assistant",
                    format!(
                        "{} <tool_call>{{\"name\":\"read\",\"arguments\":{{\"path\":\"f{t}.rs\"}}}}</tool_call>",
                        "w ".repeat(thought_len)
                    ),
                ));
                let payload_len = ((next_u64() as usize) % 600) + 10;
                messages.push(msg(
                    "user",
                    format!(
                        "<tool_response>\n{}\n</tool_response>",
                        "x".repeat(payload_len)
                    ),
                ));
            }

            let budget = match next_u64() % 4 {
                0 => 15,   // ultra-tiny
                1 => 150,  // tight
                2 => 500,  // medium
                _ => 4096, // generous
            };
            let protect_k = ((next_u64() as usize) % 4).max(0); // exercises clamping to >= 2
            let compactor = ContextCompactor::new(CompactionConfig {
                max_context_tokens: budget,
                soft_threshold: 0.60,
                hard_threshold: 0.85,
                protect_recent_turns: protect_k,
                elision_char_threshold: 80,
                summary_role: "user".to_string(),
            });

            let (out1, _rep1) = compactor.compact_with_report(&messages);

            // Invariant 1: Preamble strictly preserved verbatim.
            assert_eq!(
                out1[0], messages[0],
                "case {case_idx}: system prompt mutated"
            );
            assert_eq!(
                out1[1], messages[1],
                "case {case_idx}: initial user mutated"
            );

            // Invariant 2: Last >= 2 turns strictly preserved verbatim.
            let protected_turns = protect_k.max(2).min(n_turns);
            let tail_msgs = protected_turns * 2;
            if tail_msgs > 0 {
                assert_eq!(
                    &out1[out1.len() - tail_msgs..],
                    &messages[messages.len() - tail_msgs..],
                    "case {case_idx}: recent {protected_turns} turns mutated"
                );
            }

            // Invariant 3: No [Context Summary: message is ever elided.
            for m in &out1 {
                if m.content.contains("[Context Summary:") {
                    assert!(
                        !m.content.starts_with("[Output elided:"),
                        "case {case_idx}: summary was elided"
                    );
                }
            }

            // Invariant 4: Strict idempotency — second compaction pass is always a no-op.
            let (out2, rep2) = compactor.compact_with_report(&out1);
            assert!(
                !rep2.compacted,
                "case {case_idx} (budget={budget}, n_turns={n_turns}): non-idempotent second pass: {rep2:?}"
            );
            assert_eq!(out2, out1, "case {case_idx}: output changed on second pass");
        }
    }
}
