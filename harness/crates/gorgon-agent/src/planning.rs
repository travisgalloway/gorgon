//! Capability-adaptive planning scaffolding with out-of-history `{PLAN}` injection.
//!
//! Mirrors Gorgon's planning policy design:
//! - [`PlanningPolicy::SubFrontier`]: mandatory Turn 1 plan scaffold and premature abort prevention
//!   for sub-100B models.
//! - [`PlanningPolicy::Frontier`]: completion exit-gate that terminates cleanly once all
//!   checklist items are marked completed (`[x]`).
//! - [`PlanningPolicy::ExternalLocked`]: pre-seeded external checklist whose structure is locked
//!   (rejecting `plan`/`steps` replacements while allowing check-offs on existing indices) with
//!   completion exit-gating enabled.
//! - [`PlanningPolicy::Adaptive`]: resolves to `SubFrontier` or `Frontier` based on model size
//!   (`< 100.0B` vs `>= 100.0B`) or model name heuristics.
//! - [`PlanningPolicy::None`]: disables planning scaffolding.

use std::sync::OnceLock;

use gorgon_client::ChatMessage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::AgentError;

/// Capability-adaptive planning policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningPolicy {
    SubFrontier,
    Frontier,
    ExternalLocked,
    Adaptive,
    None,
}

impl PlanningPolicy {
    /// Parses a case-insensitive policy name (`sub_frontier`, `frontier`, `external_locked`, `adaptive`, `none`).
    pub fn parse(raw: &str) -> Result<Self, AgentError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sub_frontier" | "sub-frontier" | "subfrontier" => Ok(Self::SubFrontier),
            "frontier" => Ok(Self::Frontier),
            "external_locked" | "external-locked" | "externallocked" => Ok(Self::ExternalLocked),
            "adaptive" => Ok(Self::Adaptive),
            "none" | "off" | "disabled" => Ok(Self::None),
            other => Err(AgentError::InvalidConfig(format!(
                "unknown planning policy `{other}` (expected adaptive|sub_frontier|frontier|external_locked|none)"
            ))),
        }
    }

    /// Canonical snake_case string name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SubFrontier => "sub_frontier",
            Self::Frontier => "frontier",
            Self::ExternalLocked => "external_locked",
            Self::Adaptive => "adaptive",
            Self::None => "none",
        }
    }
}

fn frontier_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(frontier|gpt[-_]?4|gpt[-_]?5|claude[-_]?3|claude[-_]?sonnet|claude[-_]?opus|o1|o3|gemini[-_]?1\.5[-_]?pro|gemini[-_]?pro|gemini[-_]?2\.5|405b)",
        )
        .expect("valid frontier regex")
    })
}

fn sub_frontier_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(7b|8b|14b|32b|70b|small|mini|flash|haiku|sub[-_]?frontier)\b")
            .expect("valid sub_frontier regex")
    })
}

fn checkbox_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^[-*•]?\s*(?:(\d+)[.)]\s*)?\[([ xX])\]\s*(?:(\d+)[.)]\s*)?(.*)$")
            .expect("valid checkbox regex")
    })
}

fn list_item_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[-*•]?\s*(?:(\d+)[.)]\s*)?(.*)$").expect("valid list regex"))
}

fn leading_number_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\d+[.)]\s*").expect("valid leading number regex"))
}

/// Resolves an adaptive policy into a concrete [`PlanningPolicy`].
pub fn resolve_planning_policy(
    policy: PlanningPolicy,
    model_name: Option<&str>,
    model_size_b: Option<f64>,
) -> PlanningPolicy {
    if policy != PlanningPolicy::Adaptive {
        return policy;
    }
    if let Some(size_b) = model_size_b {
        return if size_b < 100.0 {
            PlanningPolicy::SubFrontier
        } else {
            PlanningPolicy::Frontier
        };
    }
    if let Some(name) = model_name {
        if frontier_name_regex().is_match(name) {
            return PlanningPolicy::Frontier;
        }
        if sub_frontier_name_regex().is_match(name) {
            return PlanningPolicy::SubFrontier;
        }
    }
    PlanningPolicy::SubFrontier
}

/// Single checklist step in an execution plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanItem {
    pub index: usize,
    pub description: String,
    pub completed: bool,
}

impl PlanItem {
    /// Renders this step in canonical markdown checklist syntax (`- [x] 1. ...`).
    pub fn render(&self) -> String {
        let mark = if self.completed { "[x]" } else { "[ ]" };
        format!("- {mark} {}. {}", self.index, self.description)
    }
}

/// Parses a markdown checklist or numbered/bulleted list into structured [`PlanItem`]s.
pub fn parse_plan_markdown(text: &str) -> Vec<PlanItem> {
    let mut items = Vec::new();
    let mut item_idx = 1usize;

    for line in text.trim().lines() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('#') || (stripped.starts_with("**") && stripped.ends_with("**")) {
            continue;
        }

        if let Some(caps) = checkbox_regex().captures(stripped) {
            let is_checked = caps[2].eq_ignore_ascii_case("x");
            let raw_desc = caps[4].trim();
            let cleaned = leading_number_regex().replace(raw_desc, "");
            let desc = cleaned.trim();
            if !desc.is_empty() {
                items.push(PlanItem {
                    index: item_idx,
                    description: desc.to_string(),
                    completed: is_checked,
                });
                item_idx += 1;
            }
            continue;
        }

        if let Some(caps) = list_item_regex().captures(stripped) {
            let desc = caps[2].trim();
            if !desc.is_empty() && !desc.starts_with('[') {
                items.push(PlanItem {
                    index: item_idx,
                    description: desc.to_string(),
                    completed: false,
                });
                item_idx += 1;
            }
        }
    }

    items
}

/// Out-of-history plan state manager and `{PLAN}` prompt injector.
#[derive(Debug, Clone)]
pub struct PlanManager {
    pub policy: PlanningPolicy,
    pub model_name: Option<String>,
    pub model_size_b: Option<f64>,
    pub exit_gate_enabled: bool,
    pub prevent_premature_abort: bool,
    pub enforce_turn1_plan: bool,
    pub max_abort_retries: usize,
    items: Vec<PlanItem>,
    abort_retry_count: usize,
}

impl Default for PlanManager {
    fn default() -> Self {
        Self::new(PlanningPolicy::Adaptive)
    }
}

impl PlanManager {
    /// Creates a new [`PlanManager`] with default adaptive behavior.
    pub fn new(policy: PlanningPolicy) -> Self {
        Self {
            policy,
            model_name: None,
            model_size_b: None,
            exit_gate_enabled: true,
            prevent_premature_abort: true,
            enforce_turn1_plan: policy != PlanningPolicy::ExternalLocked,
            max_abort_retries: 3,
            items: Vec::new(),
            abort_retry_count: 0,
        }
    }

    /// Creates a [`PlanManager`] under [`PlanningPolicy::ExternalLocked`] pre-seeded from
    /// an external list of step descriptions.
    pub fn with_external_steps(steps: &[String]) -> Self {
        let mut mgr = Self::new(PlanningPolicy::ExternalLocked);
        mgr.set_plan_steps(steps);
        mgr
    }

    /// Creates a [`PlanManager`] under [`PlanningPolicy::ExternalLocked`] pre-seeded from
    /// an external markdown checklist.
    pub fn with_external_markdown(markdown: &str) -> Self {
        let mut mgr = Self::new(PlanningPolicy::ExternalLocked);
        mgr.set_plan_markdown(markdown);
        mgr
    }

    /// Resolves the active concrete policy.
    pub fn effective_policy(&self) -> PlanningPolicy {
        resolve_planning_policy(self.policy, self.model_name.as_deref(), self.model_size_b)
    }

    /// Returns `true` if at least one checklist item exists.
    pub fn has_plan(&self) -> bool {
        !self.items.is_empty()
    }

    /// Returns `true` if a plan exists and every item is completed.
    pub fn is_complete(&self) -> bool {
        self.has_plan() && self.items.iter().all(|i| i.completed)
    }

    /// Returns the number of completed items.
    pub fn completed_count(&self) -> usize {
        self.items.iter().filter(|i| i.completed).count()
    }

    /// Returns the total number of items.
    pub fn total_count(&self) -> usize {
        self.items.len()
    }

    /// Returns the number of incomplete items.
    pub fn remaining_count(&self) -> usize {
        self.items.iter().filter(|i| !i.completed).count()
    }

    /// Returns all current checklist items.
    pub fn items(&self) -> &[PlanItem] {
        &self.items
    }

    /// Replaces the current plan by parsing markdown text.
    pub fn set_plan_markdown(&mut self, markdown: &str) -> &[PlanItem] {
        self.items = parse_plan_markdown(markdown);
        &self.items
    }

    /// Replaces the current plan from a list of step descriptions.
    pub fn set_plan_steps(&mut self, steps: &[String]) -> &[PlanItem] {
        let mut new_items = Vec::new();
        for step in steps {
            if step.contains("- [") || step.trim_start().starts_with('[') {
                new_items.extend(parse_plan_markdown(step));
            } else if !step.trim().is_empty() {
                new_items.push(PlanItem {
                    index: 0,
                    description: step.trim().to_string(),
                    completed: false,
                });
            }
        }
        for (idx, item) in new_items.iter_mut().enumerate() {
            item.index = idx + 1;
        }
        self.items = new_items;
        &self.items
    }

    /// Updates a single 1-based step's completion flag.
    pub fn update_step(&mut self, step: usize, completed: bool) -> Result<&PlanItem, AgentError> {
        let total = self.items.len();
        for item in &mut self.items {
            if item.index == step {
                item.completed = completed;
                return Ok(item);
            }
        }
        Err(AgentError::Planning(format!(
            "step {step} not found in plan (plan has {total} items, 1..={total})"
        )))
    }

    /// Handles a model `update_plan` tool invocation and returns a JSON tool response payload.
    pub fn execute_update_plan(&mut self, arguments: &Value) -> Value {
        let Some(obj) = arguments.as_object() else {
            return json!({
                "status": "error",
                "is_error": true,
                "error": "update_plan arguments must be a JSON object"
            });
        };

        if self.effective_policy() == PlanningPolicy::ExternalLocked
            && (obj.contains_key("plan") || obj.contains_key("steps"))
        {
            return json!({
                "status": "error",
                "is_error": true,
                "error_code": "plan_locked",
                "error": "external plan is locked; only step check-offs on existing indices are permitted"
            });
        }

        if let Some(plan_val) = obj.get("plan") {
            if let Some(md) = plan_val.as_str() {
                self.set_plan_markdown(md);
            } else if let Some(arr) = plan_val.as_array() {
                let steps: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                self.set_plan_steps(&steps);
            }
        } else if let Some(steps_val) = obj.get("steps").and_then(|v| v.as_array()) {
            let steps: Vec<String> = steps_val
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            if !steps.is_empty() {
                self.set_plan_steps(&steps);
            }
        }

        if let Some(updates) = obj.get("updates").and_then(|v| v.as_array()) {
            for upd in updates {
                if let Some(step_num) = upd.get("step").and_then(|v| v.as_u64()) {
                    let completed = upd
                        .get("completed")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    if let Err(err) = self.update_step(step_num as usize, completed) {
                        return json!({
                            "status": "error",
                            "is_error": true,
                            "error": err.to_string()
                        });
                    }
                }
            }
        }

        let step_opt = obj
            .get("step")
            .or_else(|| obj.get("step_index"))
            .and_then(|v| v.as_u64());
        if let Some(step_num) = step_opt {
            let completed = if let Some(b) = obj.get("completed").and_then(|v| v.as_bool()) {
                b
            } else if let Some(status) = obj.get("status").and_then(|v| v.as_str()) {
                matches!(
                    status.to_ascii_lowercase().as_str(),
                    "completed" | "done" | "finished" | "pass" | "ok"
                )
            } else {
                true
            };
            if let Err(err) = self.update_step(step_num as usize, completed) {
                return json!({
                    "status": "error",
                    "is_error": true,
                    "error": err.to_string()
                });
            }
        }

        json!({
            "status": "ok",
            "message": format!("Plan updated: {}/{} steps completed.", self.completed_count(), self.total_count()),
            "plan": self.render_plan(),
            "completed_items": self.completed_count(),
            "total_items": self.total_count(),
            "all_completed": self.is_complete(),
            "exit_gate_ready": self.should_exit_gate_terminate(),
        })
    }

    /// Renders active checklist items as markdown.
    pub fn render_plan(&self) -> String {
        if self.items.is_empty() {
            return "[No active plan]".to_string();
        }
        self.items
            .iter()
            .map(PlanItem::render)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Renders the out-of-history `{PLAN}` conditioning block.
    pub fn render_plan_block(&self) -> String {
        let mut lines = vec!["{PLAN}".to_string()];
        let policy = self.effective_policy();

        if self.items.is_empty() {
            lines.push("[No active plan]".to_string());
            match policy {
                PlanningPolicy::SubFrontier => lines.push(
                    "[MANDATORY PLAN GENERATION: Establish your initial checklist on turn 1 using update_plan.]"
                        .to_string(),
                ),
                PlanningPolicy::Frontier => lines.push(
                    "[EXIT GATE ACTIVE: Establish verification checklist; terminate immediately upon completion.]"
                        .to_string(),
                ),
                PlanningPolicy::ExternalLocked => lines.push(
                    "[EXTERNAL PLAN LOCKED: No checklist items pre-seeded.]".to_string(),
                ),
                _ => {}
            }
        } else {
            for item in &self.items {
                lines.push(item.render());
            }
            match policy {
                PlanningPolicy::Frontier => {
                    if self.is_complete() {
                        lines.push(
                            "\n[EXIT GATE: All verification items checked off. Terminate immediately with your final answer.]"
                                .to_string(),
                        );
                    } else {
                        lines.push(
                            "\n[EXIT GATE ACTIVE: Terminate immediately once all verification items are checked off.]"
                                .to_string(),
                        );
                    }
                }
                PlanningPolicy::ExternalLocked => {
                    if self.is_complete() {
                        lines.push(
                            "\n[EXIT GATE: All external plan items checked off. Terminate immediately with your final answer.]"
                                .to_string(),
                        );
                    } else {
                        lines.push(
                            "\n[EXTERNAL PLAN LOCKED / EXIT GATE ACTIVE: Plan structure is immutable; check off existing step indices via update_plan and terminate once all items are completed.]"
                                .to_string(),
                        );
                    }
                }
                PlanningPolicy::SubFrontier => {
                    if self.is_complete() {
                        lines.push(
                            "\n[ALL PLAN ITEMS COMPLETED: Proceed to final answer.]".to_string(),
                        );
                    } else {
                        lines.push(format!(
                            "\n[SCAFFOLDING ACTIVE: {} item(s) pending. Complete all items before finishing.]",
                            self.remaining_count()
                        ));
                    }
                }
                _ => {}
            }
        }

        lines.join("\n")
    }

    /// Injects the `{PLAN}` block into a cloned copy of `messages` without mutating history.
    pub fn inject_plan(&self, messages: &[ChatMessage]) -> Vec<ChatMessage> {
        if self.effective_policy() == PlanningPolicy::None {
            return messages.to_vec();
        }

        let plan_block = self.render_plan_block();
        let mut conditioned = messages.to_vec();
        let mut replaced = false;

        for msg in &mut conditioned {
            if msg.role == "system" && msg.content.contains("{PLAN}") {
                msg.content = msg.content.replace("{PLAN}", &plan_block);
                replaced = true;
            }
        }

        if !replaced && !conditioned.is_empty() {
            if conditioned[0].role == "system" {
                conditioned[0].content = format!("{}\n\n{plan_block}", conditioned[0].content);
            } else {
                conditioned.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: plan_block,
                    },
                );
            }
        }

        conditioned
    }

    /// Returns `true` when `Frontier` or `ExternalLocked` exit-gate policy triggers clean termination.
    pub fn should_exit_gate_terminate(&self) -> bool {
        matches!(
            self.effective_policy(),
            PlanningPolicy::Frontier | PlanningPolicy::ExternalLocked
        ) && self.exit_gate_enabled
            && self.is_complete()
    }

    /// Checks whether the agent attempted to finish prematurely before completing its plan.
    ///
    /// - Under [`PlanningPolicy::SubFrontier`] (when `prevent_premature_abort` is enabled):
    ///   enforces Turn 1 plan creation (if `enforce_turn1_plan`) and blocks finishing while
    ///   any checklist item remains incomplete.
    /// - Under [`PlanningPolicy::Frontier`] (when `exit_gate_enabled` is enabled):
    ///   blocks finishing while an active plan still has incomplete checklist items.
    /// - Bounded by `max_abort_retries` to prevent infinite loops.
    pub fn check_premature_abort(&mut self, turn_idx: usize) -> Option<String> {
        let policy = self.effective_policy();
        if self.abort_retry_count >= self.max_abort_retries {
            return None;
        }

        match policy {
            PlanningPolicy::SubFrontier if self.prevent_premature_abort => {
                if turn_idx == 1 && !self.has_plan() && self.enforce_turn1_plan {
                    self.abort_retry_count += 1;
                    return Some(
                        "[PLAN ENFORCEMENT] Premature task abort prevented. Mandatory plan generation \
                         is required on turn 1 before completing tasks. Establish a plan checklist using \
                         the update_plan tool."
                            .to_string(),
                    );
                }

                if self.has_plan() && !self.is_complete() {
                    self.abort_retry_count += 1;
                    let remaining = self
                        .items
                        .iter()
                        .filter(|i| !i.completed)
                        .map(PlanItem::render)
                        .collect::<Vec<_>>()
                        .join("\n");
                    return Some(format!(
                        "[PLAN ENFORCEMENT] Premature task abort prevented. {} checklist item(s) are still pending:\n{remaining}\nComplete all checklist items before finishing.",
                        self.remaining_count()
                    ));
                }
                None
            }
            PlanningPolicy::Frontier | PlanningPolicy::ExternalLocked if self.exit_gate_enabled => {
                if self.has_plan() && !self.is_complete() {
                    self.abort_retry_count += 1;
                    let remaining = self
                        .items
                        .iter()
                        .filter(|i| !i.completed)
                        .map(PlanItem::render)
                        .collect::<Vec<_>>()
                        .join("\n");
                    return Some(format!(
                        "[EXIT GATE] Premature exit blocked. {} checklist item(s) remain incomplete:\n{remaining}\nComplete all checklist items and call update_plan before finishing.",
                        self.remaining_count()
                    ));
                }
                None
            }
            _ => None,
        }
    }

    /// Resets plan state and abort retry counters.
    pub fn reset(&mut self) {
        self.items.clear();
        self.abort_retry_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_policy_resolves_by_size_and_model_name() {
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::Adaptive, None, Some(14.0)),
            PlanningPolicy::SubFrontier
        );
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::Adaptive, None, Some(100.0)),
            PlanningPolicy::Frontier
        );
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::Adaptive, Some("gorgon-7b"), None),
            PlanningPolicy::SubFrontier
        );
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::Adaptive, Some("claude-opus-4"), None),
            PlanningPolicy::Frontier
        );
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::None, Some("claude-opus-4"), Some(405.0)),
            PlanningPolicy::None
        );
    }

    #[test]
    fn parse_markdown_checklist_and_update_plan_exit_gate() {
        let mut mgr = PlanManager::new(PlanningPolicy::Frontier);
        let res1 = mgr.execute_update_plan(&json!({
            "plan": "## Plan\n- [ ] 1. Read file\n- [ ] 2. Apply fix\n"
        }));
        assert_eq!(res1["status"], "ok");
        assert_eq!(mgr.total_count(), 2);
        assert_eq!(mgr.completed_count(), 0);
        assert!(!mgr.should_exit_gate_terminate());

        let res2 = mgr.execute_update_plan(&json!({
            "updates": [
                {"step": 1, "completed": true},
                {"step": 2, "completed": true}
            ]
        }));
        assert_eq!(res2["all_completed"], true);
        assert_eq!(res2["exit_gate_ready"], true);
        assert!(mgr.should_exit_gate_terminate());
    }

    #[test]
    fn inject_plan_replaces_placeholder_without_mutating_original_history() {
        let mut mgr = PlanManager::new(PlanningPolicy::Frontier);
        mgr.set_plan_markdown("- [x] 1. Inspect\n- [ ] 2. Patch");
        let original = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are Gorgon.\n{PLAN}".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Fix bug".to_string(),
            },
        ];

        let conditioned = mgr.inject_plan(&original);
        assert!(conditioned[0].content.contains("- [x] 1. Inspect"));
        assert!(conditioned[0].content.contains("- [ ] 2. Patch"));
        assert_eq!(original[0].content, "You are Gorgon.\n{PLAN}");
        assert_eq!(conditioned.len(), original.len());
    }

    #[test]
    fn inject_plan_leaves_literal_placeholder_in_non_system_messages_untouched() {
        let mut mgr = PlanManager::new(PlanningPolicy::Frontier);
        mgr.set_plan_markdown("- [ ] 1. Inspect planning.rs");

        // Case 1: system message has {PLAN}, user & tool-response messages also contain literal {PLAN}
        let with_sys_placeholder = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "System header\n{PLAN}".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Do not replace literal {PLAN} here.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "<tool_response>\n{\"content\":\"if s.contains(\\\"{PLAN}\\\")\"}\n</tool_response>"
                    .to_string(),
            },
        ];
        let conditioned = mgr.inject_plan(&with_sys_placeholder);
        assert!(conditioned[0]
            .content
            .contains("- [ ] 1. Inspect planning.rs"));
        assert_eq!(conditioned[1].content, with_sys_placeholder[1].content);
        assert_eq!(conditioned[2].content, with_sys_placeholder[2].content);

        // Case 2: system message has NO {PLAN}, user message contains literal {PLAN}
        let without_sys_placeholder = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "System header without placeholder".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "User mentions {PLAN} verbatim.".to_string(),
            },
        ];
        let conditioned2 = mgr.inject_plan(&without_sys_placeholder);
        assert!(conditioned2[0]
            .content
            .contains("- [ ] 1. Inspect planning.rs"));
        assert_eq!(conditioned2[1].content, "User mentions {PLAN} verbatim.");
    }

    #[test]
    fn sub_frontier_prevents_premature_abort_up_to_retry_cap() {
        let mut mgr = PlanManager::new(PlanningPolicy::SubFrontier);
        mgr.max_abort_retries = 2;

        assert!(mgr.check_premature_abort(1).is_some());
        mgr.set_plan_markdown("- [ ] 1. Step one");
        assert!(mgr.check_premature_abort(2).is_some());
        // Retry cap reached
        assert!(mgr.check_premature_abort(3).is_none());
    }

    #[test]
    fn external_locked_policy_locks_structure_and_enforces_exit_gate() {
        assert_eq!(
            PlanningPolicy::parse("external_locked").unwrap(),
            PlanningPolicy::ExternalLocked
        );
        assert_eq!(
            PlanningPolicy::parse("external-locked").unwrap(),
            PlanningPolicy::ExternalLocked
        );
        assert_eq!(PlanningPolicy::ExternalLocked.as_str(), "external_locked");
        assert_eq!(
            resolve_planning_policy(PlanningPolicy::ExternalLocked, Some("gorgon-7b"), Some(7.0)),
            PlanningPolicy::ExternalLocked
        );

        let mut mgr = PlanManager::with_external_steps(&[
            "Implement helper".to_string(),
            "Run unit tests".to_string(),
        ]);
        assert!(!mgr.enforce_turn1_plan);
        assert!(mgr.exit_gate_enabled);
        assert_eq!(mgr.total_count(), 2);
        assert_eq!(mgr.completed_count(), 0);
        assert!(!mgr.should_exit_gate_terminate());

        // Attempting to replace plan or steps must be rejected with plan_locked.
        let rej_plan = mgr.execute_update_plan(&json!({
            "plan": "- [ ] 1. Hijacked step"
        }));
        assert_eq!(rej_plan["is_error"], true);
        assert_eq!(rej_plan["error_code"], "plan_locked");
        assert_eq!(mgr.total_count(), 2);
        assert_eq!(mgr.items()[0].description, "Implement helper");

        let rej_steps = mgr.execute_update_plan(&json!({
            "steps": ["Replace everything"]
        }));
        assert_eq!(rej_steps["is_error"], true);
        assert_eq!(rej_steps["error_code"], "plan_locked");
        assert_eq!(mgr.total_count(), 2);

        // Premature abort is blocked while steps remain incomplete.
        let abort_msg = mgr.check_premature_abort(1);
        assert!(abort_msg.is_some());
        assert!(abort_msg.unwrap().contains("EXIT GATE"));

        // Checking off existing step indices succeeds.
        let ok1 = mgr.execute_update_plan(&json!({"step": 1, "completed": true}));
        assert_eq!(ok1["status"], "ok");
        assert_eq!(mgr.completed_count(), 1);
        assert!(!mgr.should_exit_gate_terminate());

        // Out-of-bounds step index still errors.
        let oob = mgr.execute_update_plan(&json!({"step": 99, "completed": true}));
        assert_eq!(oob["is_error"], true);

        // Checking off final step triggers exit gate.
        let ok2 = mgr.execute_update_plan(&json!({
            "updates": [{"step": 2, "completed": true}]
        }));
        assert_eq!(ok2["status"], "ok");
        assert_eq!(ok2["all_completed"], true);
        assert_eq!(ok2["exit_gate_ready"], true);
        assert!(mgr.should_exit_gate_terminate());
        assert!(mgr.check_premature_abort(2).is_none());

        // Markdown constructor also works identically.
        let md_mgr =
            PlanManager::with_external_markdown("- [x] 1. Already done\n- [ ] 2. Pending step\n");
        assert_eq!(md_mgr.effective_policy(), PlanningPolicy::ExternalLocked);
        assert_eq!(md_mgr.total_count(), 2);
        assert_eq!(md_mgr.completed_count(), 1);
    }
}
