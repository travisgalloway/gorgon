//! Structured harness failure-mode taxonomy, per-run counters, and benchmark aggregation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Typed classification of every harness failure and recovery event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureMode {
    /// Per-turn or per-run wall-clock timeout fired before completion.
    StallTimeout,
    /// Upstream HTTP/SSE stream timed out while idle or connecting.
    StreamTimeout,
    /// A workspace tool or sandbox command exceeded its execution timeout.
    ToolTimeout,
    /// Tool call violated the declared JSON Schema (unknown tool, bad args, missing required params).
    ToolSchemaDivergence,
    /// Malformed or unclosed `<tool_call>` payload failed to parse.
    ToolCallParseFailure,
    /// `edit` failed due to zero matches or ambiguous multi-match.
    EditMatchFailure,
    /// `edit` attempted to modify an unread or externally mutated file.
    ReadBeforeWriteViolation,
    /// Tool attempted to access or write outside the workspace root.
    PathContainmentViolation,
    /// Consecutive anti-spin circuit breaker emitted a redirection warning.
    SpinLoopRedirect,
    /// Anti-spin or oscillation circuit breaker terminated the run early.
    SpinLoopTerminated,
    /// Periodic multi-step oscillation loop (2-cycle or 3-cycle) was detected.
    OscillationLoopDetected,
    /// Model backend returned an HTTP/transport/server error.
    BackendHttpError,
}

/// Structured record of a single harness failure or recovery event during an agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureEvent {
    pub mode: FailureMode,
    pub turn_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    pub detail: String,
}

/// Deterministic failure-mode counter map serialized cleanly in JSON/JSONL summaries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureCounters {
    #[serde(default)]
    pub counts: BTreeMap<FailureMode, usize>,
}

impl FailureCounters {
    /// Creates an empty failure counter set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Increments the counter for `mode`.
    pub fn record(&mut self, mode: FailureMode) {
        *self.counts.entry(mode).or_insert(0) += 1;
    }

    /// Returns the recorded count for `mode`.
    pub fn count(&self, mode: FailureMode) -> usize {
        self.counts.get(&mode).copied().unwrap_or(0)
    }

    /// Returns the sum of all recorded failure events across every mode.
    pub fn total_failures(&self) -> usize {
        self.counts.values().sum()
    }

    /// Returns `true` when zero failures have been recorded.
    pub fn is_empty(&self) -> bool {
        self.total_failures() == 0
    }

    /// Merges all counts from `other` into `self`.
    pub fn merge(&mut self, other: &FailureCounters) {
        for (&mode, &count) in &other.counts {
            if count > 0 {
                *self.counts.entry(mode).or_insert(0) += count;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_counters_record_merge_and_serialize_jsonl() {
        let mut c1 = FailureCounters::new();
        assert!(c1.is_empty());
        c1.record(FailureMode::ToolSchemaDivergence);
        c1.record(FailureMode::EditMatchFailure);
        c1.record(FailureMode::EditMatchFailure);

        let mut c2 = FailureCounters::new();
        c2.record(FailureMode::StreamTimeout);
        c2.record(FailureMode::EditMatchFailure);
        c2.record(FailureMode::OscillationLoopDetected);

        c1.merge(&c2);
        assert_eq!(c1.count(FailureMode::EditMatchFailure), 3);
        assert_eq!(c1.count(FailureMode::ToolSchemaDivergence), 1);
        assert_eq!(c1.count(FailureMode::StreamTimeout), 1);
        assert_eq!(c1.count(FailureMode::OscillationLoopDetected), 1);
        assert_eq!(c1.total_failures(), 6);

        let json_line = serde_json::to_string(&c1).unwrap();
        assert!(json_line.contains("\"edit_match_failure\":3"));
        assert!(json_line.contains("\"oscillation_loop_detected\":1"));

        let decoded: FailureCounters = serde_json::from_str(&json_line).unwrap();
        assert_eq!(decoded, c1);

        let ev = FailureEvent {
            mode: FailureMode::ReadBeforeWriteViolation,
            turn_index: 2,
            tool_name: Some("edit".to_string()),
            detail: "must read before edit".to_string(),
        };
        let ev_line = serde_json::to_string(&ev).unwrap();
        let ev_decoded: FailureEvent = serde_json::from_str(&ev_line).unwrap();
        assert_eq!(ev_decoded, ev);
    }
}
