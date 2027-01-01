//! Autonomous multi-turn ReAct coding-agent loop, anti-spin circuit breaker,
//! native workspace tool dispatcher, turn-boundary rewind-on-failure, and JSONL trajectory logging.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gorgon_client::{
    validate_call_against_tools, ChatMessage, ClientError, ReasoningEffort, RewindTree, ToolCall,
    ToolSchema,
};
use gorgon_tools::{
    edit_file, glob_files, grep_files, native_tool_descriptors, preview_edit, read_file,
    run_command_tool_descriptor, write_file, CommandExecutor, CommandRequest, EditRequest,
    GlobRequest, GrepRequest, LineEdit, ReadRequest, ToolDescriptor, ToolError, WebToolRegistry,
    WorkspaceRoot, WriteRequest, DEFAULT_COMMAND_TIMEOUT,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backend::{AgentModelBackend, GenerationOptions};
use crate::compaction::{
    CompactionConfig, CompactionReport, ContextCompactor, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
use crate::error::AgentError;
use crate::explore::{
    explore_tool_descriptor, extract_explore_referenced_files, stamp_explore_source_blocks,
    truncate_utf8_bytes, ExploreBackend, ExploreConfig, ExploreRequest, SpannerCgExploreAdapter,
    MAX_EXPLORE_MAX_FILES, MIN_EXPLORE_MAX_FILES,
};
use crate::planning::{PlanItem, PlanManager, PlanningPolicy};
use crate::safety::{
    is_test_file_path, resolve_contained_existing, resolve_contained_for_write, FileReadRegistry,
    WriteScopeGuard, WriteScopePolicy, BLOCKED_SCOPE_DENIED_CODE,
};
use crate::telemetry::{FailureCounters, FailureEvent, FailureMode};

/// Default system prompt for the autonomous coding agent.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are Gorgon, an autonomous coding agent. Solve the user's task by exploring the codebase and editing files using your tools. Think step-by-step before taking actions. When your task is complete or no further actions are needed, output your final response.";

/// Default maximum ReAct turns per run.
pub const DEFAULT_MAX_TURNS: usize = 20;
/// Default maximum generation tokens per turn.
pub const DEFAULT_MAX_GEN_TOKENS: usize = 512;
/// Default consecutive identical calls/failures before injecting a redirection warning.
pub const DEFAULT_REDIRECTION_THRESHOLD: usize = 5;
/// Default consecutive identical calls/failures before terminating early.
pub const DEFAULT_TERMINATION_THRESHOLD: usize = 8;
/// Default consecutive identical `(tool, args, result)` tuples before injecting a warning.
pub const DEFAULT_IDENTICAL_RESULT_WARN_THRESHOLD: usize = 3;
/// Default consecutive identical `(tool, args, result)` tuples before forcing a final-answer wrap-up turn.
pub const DEFAULT_IDENTICAL_RESULT_WRAPUP_THRESHOLD: usize = 5;
/// Default number of repeated oscillation cycles (e.g. `A -> B -> A -> B`) before debounce redirection.
pub const DEFAULT_OSCILLATION_REDIRECT_CYCLES: usize = 2;
/// Default number of repeated oscillation cycles before early termination.
pub const DEFAULT_OSCILLATION_TERMINATE_CYCLES: usize = 3;

const OSCILLATION_WINDOW_CAP: usize = 12;

/// Returns the default list of tool descriptors registered by `gorgon-agent`.
///
/// Includes `gorgon-tools` native workspace tools (`read`, `write`, `edit`, `glob`, `grep`)
/// plus `update_plan`, and strictly excludes all live LSP tools.
pub fn agent_tool_descriptors() -> Vec<ToolDescriptor> {
    agent_tool_descriptors_with_command(false)
}

/// Returns the tool descriptors registered by `gorgon-agent`, optionally including
/// sandboxed `run_command` when a [`CommandExecutor`] is configured.
pub fn agent_tool_descriptors_with_command(include_run_command: bool) -> Vec<ToolDescriptor> {
    agent_tool_descriptors_with_options(include_run_command, false)
}

/// Returns the tool descriptors registered by `gorgon-agent`, optionally including
/// sandboxed `run_command` and/or the opt-in backend-agnostic `explore` code-graph tool.
pub fn agent_tool_descriptors_with_options(
    include_run_command: bool,
    include_explore: bool,
) -> Vec<ToolDescriptor> {
    let mut tools = native_tool_descriptors();
    tools.push(ToolDescriptor {
        name: "update_plan".to_string(),
        description: "Initialize or update the out-of-history execution checklist.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "plan": { "type": "string", "description": "Markdown checklist defining plan steps" },
                "steps": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "List of step descriptions"
                },
                "step": { "type": "integer", "minimum": 1, "description": "1-based step index to update" },
                "completed": { "type": "boolean", "description": "Completion flag for step" },
                "updates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": { "type": "integer", "minimum": 1 },
                            "completed": { "type": "boolean" }
                        },
                        "required": ["step"]
                    }
                }
            }
        }),
    });
    if include_run_command {
        tools.push(run_command_tool_descriptor());
    }
    if include_explore {
        tools.push(explore_tool_descriptor());
    }
    tools
}

fn descriptors_to_schemas(descriptors: &[ToolDescriptor]) -> Vec<ToolSchema> {
    descriptors
        .iter()
        .map(|d| ToolSchema {
            name: d.name.clone(),
            description: Some(d.description.clone()),
            parameters: d.parameters.clone(),
        })
        .collect()
}

/// Recursively sorts all JSON object keys so semantically identical JSON values serialize identically.
fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Generates a canonical byte representation for `(name, arguments)` independent of JSON key order.
pub fn canonical_call_bytes(name: &str, arguments: &Value) -> Vec<u8> {
    let clean_name = name.trim();
    let canonical = canonicalize_json(arguments);
    let args_bytes = serde_json::to_vec(&canonical).unwrap_or_else(|_| b"{}".to_vec());
    let mut out = Vec::with_capacity(clean_name.len() + 1 + args_bytes.len());
    out.extend_from_slice(clean_name.as_bytes());
    out.push(b':');
    out.extend_from_slice(&args_bytes);
    out
}

/// Action returned by [`AntiSpinCircuitBreaker::record_call`] or
/// [`AntiSpinCircuitBreaker::record_call_with_result`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitBreakerAction {
    /// Normal execution continues.
    Continue,
    /// Inject a corrective redirection warning into the observation.
    Redirect(String),
    /// Stop executing further tool calls and force a single final-answer wrap-up turn.
    ForceWrapUp(String),
    /// Terminate the loop immediately with a dedicated failure reason.
    Terminate(String),
}

/// Monitors consecutive identical tool calls, identical `(tool, args, result)` tuples,
/// and periodic multi-step oscillations (2-cycle `A -> B -> A -> B` and 3-cycle
/// `A -> B -> C -> A -> B -> C`) to prevent infinite spin loops.
#[derive(Debug, Clone)]
pub struct AntiSpinCircuitBreaker {
    pub redirection_threshold: usize,
    pub termination_threshold: usize,
    pub identical_result_warn_threshold: usize,
    pub identical_result_wrapup_threshold: usize,
    pub oscillation_redirect_cycles: usize,
    pub oscillation_terminate_cycles: usize,
    last_call: Option<Vec<u8>>,
    consecutive_identical: usize,
    consecutive_identical_failures: usize,
    last_call_and_result: Option<Vec<u8>>,
    consecutive_identical_results: usize,
    recent_calls: VecDeque<Vec<u8>>,
    last_was_oscillation: bool,
}

impl Default for AntiSpinCircuitBreaker {
    fn default() -> Self {
        Self::new(DEFAULT_REDIRECTION_THRESHOLD, DEFAULT_TERMINATION_THRESHOLD)
    }
}

impl AntiSpinCircuitBreaker {
    /// Creates a circuit breaker with the given consecutive redirection/termination thresholds,
    /// identical `(tool, args, result)` thresholds (`3` warn / `5` forced wrap-up),
    /// and default oscillation cycle thresholds (redirect at 2 cycles, terminate at 3 cycles).
    pub fn new(redirection_threshold: usize, termination_threshold: usize) -> Self {
        let redir = redirection_threshold.max(1);
        let term = termination_threshold.max(redir + 1);
        Self {
            redirection_threshold: redir,
            termination_threshold: term,
            identical_result_warn_threshold: DEFAULT_IDENTICAL_RESULT_WARN_THRESHOLD,
            identical_result_wrapup_threshold: DEFAULT_IDENTICAL_RESULT_WRAPUP_THRESHOLD,
            oscillation_redirect_cycles: DEFAULT_OSCILLATION_REDIRECT_CYCLES,
            oscillation_terminate_cycles: DEFAULT_OSCILLATION_TERMINATE_CYCLES,
            last_call: None,
            consecutive_identical: 0,
            consecutive_identical_failures: 0,
            last_call_and_result: None,
            consecutive_identical_results: 0,
            recent_calls: VecDeque::with_capacity(OSCILLATION_WINDOW_CAP),
            last_was_oscillation: false,
        }
    }

    /// Configures consecutive identical `(tool, args, result)` warn and forced wrap-up thresholds.
    pub fn with_identical_result_thresholds(
        mut self,
        warn_threshold: usize,
        wrapup_threshold: usize,
    ) -> Self {
        let warn = warn_threshold.max(1);
        self.identical_result_warn_threshold = warn;
        self.identical_result_wrapup_threshold = wrapup_threshold.max(warn + 1);
        self
    }

    /// Configures periodic oscillation cycle thresholds (set `redirect_cycles = 0` to disable).
    pub fn with_oscillation_thresholds(
        mut self,
        redirect_cycles: usize,
        terminate_cycles: usize,
    ) -> Self {
        self.oscillation_redirect_cycles = redirect_cycles;
        self.oscillation_terminate_cycles = if redirect_cycles == 0 {
            0
        } else {
            terminate_cycles.max(redirect_cycles + 1)
        };
        self
    }

    /// Returns `true` if the most recent [`Self::record_call`] action was triggered by
    /// periodic oscillation detection.
    pub fn last_action_was_oscillation(&self) -> bool {
        self.last_was_oscillation
    }

    /// Detects the highest number of trailing exact repetitions for period `2` or `3`
    /// where the cycle elements are not all identical.
    fn detect_oscillation(&self) -> Option<(usize, usize)> {
        if self.oscillation_redirect_cycles == 0 {
            return None;
        }
        let len = self.recent_calls.len();
        let mut best: Option<(usize, usize)> = None;
        for period in [2usize, 3usize] {
            if len < period * 2 {
                continue;
            }
            let pattern_start = len - period;
            // Ignore 1-cycles (all elements identical), which consecutive counters handle.
            let first = &self.recent_calls[pattern_start];
            if (1..period).all(|i| &self.recent_calls[pattern_start + i] == first) {
                continue;
            }
            let mut cycles = 1usize;
            while len >= period * (cycles + 1) {
                let cmp_start = len - period * (cycles + 1);
                let matches = (0..period).all(|i| {
                    self.recent_calls[cmp_start + i] == self.recent_calls[pattern_start + i]
                });
                if matches {
                    cycles += 1;
                } else {
                    break;
                }
            }
            if cycles >= 2 {
                match best {
                    None => best = Some((period, cycles)),
                    Some((_, best_cycles)) if cycles > best_cycles => {
                        best = Some((period, cycles));
                    }
                    _ => {}
                }
            }
        }
        best
    }

    /// Records a tool call and its failure status, returning the required breaker action.
    pub fn record_call(
        &mut self,
        name: &str,
        arguments: &Value,
        is_error: bool,
    ) -> CircuitBreakerAction {
        self.last_was_oscillation = false;
        let sig = canonical_call_bytes(name, arguments);
        let same_as_last = self.last_call.as_deref() == Some(sig.as_slice());

        if same_as_last {
            self.consecutive_identical += 1;
            if is_error {
                self.consecutive_identical_failures += 1;
            } else {
                self.consecutive_identical_failures = 0;
            }
        } else {
            self.last_call = Some(sig.clone());
            self.consecutive_identical = 1;
            self.consecutive_identical_failures = usize::from(is_error);
        }

        if self.recent_calls.len() >= OSCILLATION_WINDOW_CAP {
            self.recent_calls.pop_front();
        }
        self.recent_calls.push_back(sig.clone());

        if self.consecutive_identical_failures >= self.termination_threshold {
            return CircuitBreakerAction::Terminate(format!(
                "anti-spin circuit breaker terminated execution after {} consecutive identical failing calls to `{name}`",
                self.consecutive_identical_failures
            ));
        }
        if self.consecutive_identical >= self.termination_threshold {
            return CircuitBreakerAction::Terminate(format!(
                "anti-spin circuit breaker terminated execution after {} consecutive identical calls to `{name}`",
                self.consecutive_identical
            ));
        }

        if let Some((period, cycles)) = self.detect_oscillation() {
            if self.oscillation_terminate_cycles > 0 && cycles >= self.oscillation_terminate_cycles
            {
                self.last_was_oscillation = true;
                return CircuitBreakerAction::Terminate(format!(
                    "oscillation_loop_detected: circuit breaker terminated execution after {cycles} repeated {period}-step cycles ending with `{name}`"
                ));
            }
            if cycles >= self.oscillation_redirect_cycles {
                self.last_was_oscillation = true;
                return CircuitBreakerAction::Redirect(format!(
                    "[ANTI-SPIN DEBOUNCE: oscillation_loop_detected] Detected a repeating {period}-step tool oscillation ({cycles} cycles ending with `{name}`). Pause, re-examine the root error, and choose a different strategy before retrying."
                ));
            }
        } else if !is_error && !same_as_last {
            // Distinct succeeding call that does not continue a 2/3-cycle resets prior oscillation history.
            if self.recent_calls.len() > 3 {
                let keep_from = self.recent_calls.len() - 2;
                self.recent_calls.drain(..keep_from);
            }
        }

        if self.consecutive_identical >= self.redirection_threshold
            || self.consecutive_identical_failures >= self.redirection_threshold
        {
            return CircuitBreakerAction::Redirect(format!(
                "[ANTI-SPIN WARNING] You have invoked `{name}` with identical arguments {} consecutive times. Change your approach, inspect the error, or try a different tool/path.",
                self.consecutive_identical
            ));
        }

        CircuitBreakerAction::Continue
    }

    /// Records a tool call together with its canonicalized result payload, enforcing tightened
    /// identical `(tool, args, result)` thresholds (`3` warn / `5` forced final-answer wrap-up)
    /// alongside consecutive-call and oscillation checks.
    pub fn record_call_with_result(
        &mut self,
        name: &str,
        arguments: &Value,
        result: &Value,
        is_error: bool,
    ) -> CircuitBreakerAction {
        let mut tuple_sig = canonical_call_bytes(name, arguments);
        tuple_sig.push(b'|');
        let canonical_res = canonicalize_json(result);
        let res_bytes = serde_json::to_vec(&canonical_res).unwrap_or_else(|_| b"{}".to_vec());
        tuple_sig.extend_from_slice(&res_bytes);

        if self.last_call_and_result.as_deref() == Some(tuple_sig.as_slice()) {
            self.consecutive_identical_results += 1;
        } else {
            self.last_call_and_result = Some(tuple_sig);
            self.consecutive_identical_results = 1;
        }

        let base_action = self.record_call(name, arguments, is_error);
        if matches!(base_action, CircuitBreakerAction::Terminate(_)) {
            return base_action;
        }
        if self.consecutive_identical_results >= self.identical_result_wrapup_threshold {
            return CircuitBreakerAction::ForceWrapUp(format!(
                "anti-spin circuit breaker forced final-answer wrap-up after {} consecutive identical (tool, args, result) invocations of `{name}`",
                self.consecutive_identical_results
            ));
        }
        if matches!(base_action, CircuitBreakerAction::Redirect(_)) {
            return base_action;
        }
        if self.consecutive_identical_results >= self.identical_result_warn_threshold {
            return CircuitBreakerAction::Redirect(format!(
                "[ANTI-SPIN WARNING] `{name}` returned the identical result {} consecutive times with identical arguments. Change strategy or synthesize your final answer.",
                self.consecutive_identical_results
            ));
        }
        CircuitBreakerAction::Continue
    }

    /// Returns the current consecutive identical call count.
    pub fn consecutive_identical(&self) -> usize {
        self.consecutive_identical
    }

    /// Resets circuit breaker counters and sliding oscillation window.
    pub fn reset(&mut self) {
        self.last_call = None;
        self.consecutive_identical = 0;
        self.consecutive_identical_failures = 0;
        self.last_call_and_result = None;
        self.consecutive_identical_results = 0;
        self.recent_calls.clear();
        self.last_was_oscillation = false;
    }
}

/// Configuration for [`AgentRuntime`].
#[derive(Clone)]
pub struct AgentConfig {
    pub max_turns: usize,
    pub max_gen_tokens: usize,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub redirection_threshold: usize,
    pub termination_threshold: usize,
    pub identical_result_warn_threshold: usize,
    pub identical_result_wrapup_threshold: usize,
    pub rewind_on_failure: bool,
    pub max_rewinds: usize,
    pub system_prompt: String,
    pub planning_policy: PlanningPolicy,
    /// Optional pre-seeded checklist steps (used with [`PlanningPolicy::ExternalLocked`]).
    pub initial_plan_steps: Vec<String>,
    /// Optional 3-tier deterministic write-scope and anti-tampering policy (`#600`).
    pub write_scope: WriteScopePolicy,
    pub model_name: Option<String>,
    pub model_size_b: Option<f64>,
    pub compaction: CompactionConfig,
    pub transcript_path: Option<PathBuf>,
    /// Optional per-turn generation wall-clock timeout.
    pub turn_timeout: Option<Duration>,
    /// Optional per-tool execution wall-clock timeout.
    pub tool_timeout: Option<Duration>,
    /// Optional overall per-run wall-clock timeout.
    pub run_timeout: Option<Duration>,
    /// Whether to close the backend session automatically on timeout (default `true`;
    /// set to `false` when a caller owns a shared stateful backend session across runs).
    pub close_backend_on_timeout: bool,
    /// Optional sandboxed command executor enabling the `run_command` tool.
    pub command_executor: Option<Arc<dyn CommandExecutor>>,
    /// Optional opt-in web search and Firecrawl extraction tool registry.
    pub web_tools: Option<WebToolRegistry>,
    /// Opt-in backend-agnostic code-graph `explore` tool configuration (`#597`).
    pub explore: ExploreConfig,
    /// Optional custom `explore` backend (defaults to [`SpannerCgExploreAdapter`] when `None`).
    pub explore_backend: Option<Arc<dyn ExploreBackend>>,
}

impl fmt::Debug for AgentConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentConfig")
            .field("max_turns", &self.max_turns)
            .field("max_gen_tokens", &self.max_gen_tokens)
            .field("temperature", &self.temperature)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("redirection_threshold", &self.redirection_threshold)
            .field("termination_threshold", &self.termination_threshold)
            .field(
                "identical_result_warn_threshold",
                &self.identical_result_warn_threshold,
            )
            .field(
                "identical_result_wrapup_threshold",
                &self.identical_result_wrapup_threshold,
            )
            .field("rewind_on_failure", &self.rewind_on_failure)
            .field("max_rewinds", &self.max_rewinds)
            .field("planning_policy", &self.planning_policy)
            .field("initial_plan_steps_len", &self.initial_plan_steps.len())
            .field("write_scope_active", &self.write_scope.is_active())
            .field("turn_timeout", &self.turn_timeout)
            .field("tool_timeout", &self.tool_timeout)
            .field("run_timeout", &self.run_timeout)
            .field("close_backend_on_timeout", &self.close_backend_on_timeout)
            .field("has_command_executor", &self.command_executor.is_some())
            .field(
                "has_web_tools",
                &self
                    .web_tools
                    .as_ref()
                    .is_some_and(WebToolRegistry::has_any_tools),
            )
            .field("explore", &self.explore)
            .field("has_explore_backend", &self.explore_backend.is_some())
            .finish()
    }
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_turns: DEFAULT_MAX_TURNS,
            max_gen_tokens: DEFAULT_MAX_GEN_TOKENS,
            temperature: Some(0.0),
            reasoning_effort: None,
            redirection_threshold: DEFAULT_REDIRECTION_THRESHOLD,
            termination_threshold: DEFAULT_TERMINATION_THRESHOLD,
            identical_result_warn_threshold: DEFAULT_IDENTICAL_RESULT_WARN_THRESHOLD,
            identical_result_wrapup_threshold: DEFAULT_IDENTICAL_RESULT_WRAPUP_THRESHOLD,
            rewind_on_failure: true,
            max_rewinds: 2,
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            planning_policy: PlanningPolicy::Adaptive,
            initial_plan_steps: Vec::new(),
            write_scope: WriteScopePolicy::default(),
            model_name: None,
            model_size_b: None,
            compaction: CompactionConfig::default(),
            transcript_path: None,
            turn_timeout: None,
            tool_timeout: None,
            run_timeout: None,
            close_backend_on_timeout: true,
            command_executor: None,
            web_tools: None,
            explore: ExploreConfig::default(),
            explore_backend: None,
        }
    }
}

/// Observation returned from executing a single tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolObservation {
    pub name: String,
    pub output: Value,
    pub is_error: bool,
    pub wall_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub redirection_warning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_mode: Option<FailureMode>,
}

/// Telemetry and content for a single turn of the ReAct loop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTurn {
    pub turn_index: usize,
    pub thought: String,
    pub raw_output: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_observations: Vec<ToolObservation>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub generation_wall_s: f64,
    pub tool_wall_s: f64,
    pub turn_wall_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<u64>,
    pub rewound: bool,
}

/// Aggregate telemetry for an agent run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryTelemetry {
    pub total_turns: usize,
    pub total_wall_s: f64,
    pub total_generation_wall_s: f64,
    pub total_tool_wall_s: f64,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub total_tokens: usize,
    pub compaction_events: usize,
    pub rewind_count: usize,
    pub redirection_warnings: usize,
    #[serde(default)]
    pub scope_violations: usize,
    #[serde(default)]
    pub test_tamper_violations: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touched_files: Vec<String>,
    #[serde(default)]
    pub failure_counts: FailureCounters,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_events: Vec<FailureEvent>,
}

/// Terminal status of an [`AgentRuntime::run`] execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Completed,
    ExitGateCompleted,
    CircuitBreakerTerminated,
    MaxTurnsExceeded,
    TimedOut,
}

/// Complete result returned by [`AgentRuntime::run`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunResult {
    pub status: RunStatus,
    pub final_response: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    pub turns: Vec<AgentTurn>,
    pub telemetry: TrajectoryTelemetry,
    pub compaction_reports: Vec<CompactionReport>,
    pub plan_completed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plan_items: Vec<PlanItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touched_files: Vec<String>,
    pub rewind_snapshot_ids: Vec<u64>,
}

/// Append-only JSONL trajectory writer.
#[derive(Debug, Clone)]
pub struct JsonlTrajectoryLogger {
    path: PathBuf,
}

impl JsonlTrajectoryLogger {
    /// Creates a new JSONL logger targeting `path` (creating parent directories if needed).
    pub fn new(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        Ok(Self { path })
    }

    /// Appends one serialized JSON record as a single newline-terminated line.
    pub fn log_record(&self, record: &impl Serialize) -> Result<(), AgentError> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(record)
            .map_err(|e| AgentError::InvalidConfig(format!("failed to serialize record: {e}")))?;
        writeln!(file, "{line}")?;
        Ok(())
    }
}

/// Native workspace tool dispatcher enforcing `WorkspaceRoot` containment, JSON Schema
/// validation, SHA-256 read-before-write, and optional sandboxed `run_command`.
pub struct WorkspaceToolDispatcher {
    workspace: WorkspaceRoot,
    read_registry: FileReadRegistry,
    plan_manager: PlanManager,
    scope_guard: WriteScopeGuard,
    scope_violations: usize,
    test_tamper_violations: usize,
    touched_files: BTreeSet<String>,
    command_executor: Option<Arc<dyn CommandExecutor>>,
    web_tools: Option<WebToolRegistry>,
    explore_config: ExploreConfig,
    explore_backend: Option<Arc<dyn ExploreBackend>>,
    tool_timeout: Option<Duration>,
    active_schemas: Vec<ToolSchema>,
}

impl fmt::Debug for WorkspaceToolDispatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceToolDispatcher")
            .field("workspace", &self.workspace)
            .field("read_registry", &self.read_registry)
            .field("plan_manager", &self.plan_manager)
            .field("scope_guard_active", &self.scope_guard.is_active())
            .field("scope_violations", &self.scope_violations)
            .field("test_tamper_violations", &self.test_tamper_violations)
            .field("touched_files", &self.touched_files)
            .field("has_command_executor", &self.command_executor.is_some())
            .field("web_tools", &self.web_tools)
            .field("explore_config", &self.explore_config)
            .field("has_explore_backend", &self.explore_backend.is_some())
            .field("tool_timeout", &self.tool_timeout)
            .finish()
    }
}

impl WorkspaceToolDispatcher {
    /// Creates a new dispatcher rooted at `workspace`.
    pub fn new(workspace: WorkspaceRoot, plan_manager: PlanManager) -> Self {
        let explore_config = ExploreConfig::default();
        let include_explore = explore_config.is_enabled_for_workspace(&workspace);
        let active_schemas =
            descriptors_to_schemas(&agent_tool_descriptors_with_options(false, include_explore));
        Self {
            workspace,
            read_registry: FileReadRegistry::new(),
            plan_manager,
            scope_guard: WriteScopeGuard::default(),
            scope_violations: 0,
            test_tamper_violations: 0,
            touched_files: BTreeSet::new(),
            command_executor: None,
            web_tools: None,
            explore_config,
            explore_backend: None,
            tool_timeout: None,
            active_schemas,
        }
    }

    /// Attaches a compiled [`WriteScopeGuard`] enforcing 3-tier scope and anti-tamper rules.
    pub fn with_write_scope(mut self, guard: WriteScopeGuard) -> Self {
        self.scope_guard = guard;
        self
    }

    /// Returns the number of scope/anti-tamper denials recorded by this dispatcher.
    pub fn scope_violations(&self) -> usize {
        self.scope_violations
    }

    /// Returns the number of Tier-3 test-tamper denials recorded by this dispatcher.
    pub fn test_tamper_violations(&self) -> usize {
        self.test_tamper_violations
    }

    /// Returns the sorted list of workspace-relative POSIX paths mutated during this session.
    pub fn touched_files(&self) -> Vec<String> {
        self.touched_files.iter().cloned().collect()
    }

    fn rebuild_active_schemas(&mut self) {
        let include_explore = self
            .explore_config
            .is_enabled_for_workspace(&self.workspace);
        let mut descriptors =
            agent_tool_descriptors_with_options(self.command_executor.is_some(), include_explore);
        if let Some(web) = &self.web_tools {
            descriptors.extend(web.descriptors());
        }
        self.active_schemas = descriptors_to_schemas(&descriptors);
    }

    /// Attaches a sandboxed [`CommandExecutor`] enabling the `run_command` tool.
    pub fn with_command_executor(mut self, executor: Option<Arc<dyn CommandExecutor>>) -> Self {
        self.command_executor = executor;
        self.rebuild_active_schemas();
        self
    }

    /// Attaches an opt-in [`WebToolRegistry`] enabling `web_search` and/or Firecrawl tools.
    pub fn with_web_tools(mut self, web_tools: Option<WebToolRegistry>) -> Self {
        self.web_tools = web_tools;
        self.rebuild_active_schemas();
        self
    }

    /// Configures the opt-in `explore` code-graph read tool and optional custom backend.
    pub fn with_explore(
        mut self,
        config: ExploreConfig,
        backend: Option<Arc<dyn ExploreBackend>>,
    ) -> Self {
        self.explore_config = config;
        self.explore_backend = backend;
        self.rebuild_active_schemas();
        self
    }

    /// Returns the currently active tool schemas registered on this dispatcher.
    pub fn active_schemas(&self) -> &[ToolSchema] {
        &self.active_schemas
    }

    /// Configures an optional per-tool wall-clock timeout for `run_command`.
    pub fn with_tool_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.tool_timeout = timeout;
        self
    }

    /// Returns a reference to the session [`FileReadRegistry`].
    pub fn read_registry(&self) -> &FileReadRegistry {
        &self.read_registry
    }

    /// Returns a mutable reference to the [`PlanManager`].
    pub fn plan_manager_mut(&mut self) -> &mut PlanManager {
        &mut self.plan_manager
    }

    /// Returns a reference to the [`PlanManager`].
    pub fn plan_manager(&self) -> &PlanManager {
        &self.plan_manager
    }

    /// Dispatches one synchronous workspace [`ToolCall`] and returns a [`ToolObservation`].
    pub fn dispatch(&mut self, call: &ToolCall) -> ToolObservation {
        let start = Instant::now();
        if let Some(schema_obs) = self.validate_schema(call, start) {
            return schema_obs;
        }
        let (output, is_error, failure_mode) = match call.name.as_str() {
            "read" => self.exec_read(&call.arguments),
            "write" => self.exec_write(&call.arguments),
            "edit" => self.exec_edit(&call.arguments),
            "glob" => self.exec_glob(&call.arguments),
            "grep" => self.exec_grep(&call.arguments),
            "update_plan" => {
                let val = self.plan_manager.execute_update_plan(&call.arguments);
                let err = val
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                (val, err, None)
            }
            "run_command" | "explore" | "web_search" | "scrape_url" | "map_site"
            | "extract_structured" => (
                json!({
                    "is_error": true,
                    "error_code": "async_dispatch_required",
                    "error": format!("`{}` requires async dispatch via `dispatch_async`", call.name)
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            ),
            unknown => (
                json!({
                    "is_error": true,
                    "error_code": "unknown_tool",
                    "error": format!("unknown tool `{unknown}` (live LSP tools are intentionally excluded)")
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            ),
        };

        ToolObservation {
            name: call.name.clone(),
            output,
            is_error,
            wall_s: start.elapsed().as_secs_f64(),
            redirection_warning: None,
            failure_mode,
        }
    }

    /// Dispatches one [`ToolCall`] asynchronously (supporting sandboxed `run_command` in
    /// addition to all native workspace tools).
    pub async fn dispatch_async(&mut self, call: &ToolCall) -> ToolObservation {
        let start = Instant::now();
        if let Some(schema_obs) = self.validate_schema(call, start) {
            return schema_obs;
        }
        if call.name == "run_command" {
            let (output, is_error, failure_mode) = self.exec_run_command(&call.arguments).await;
            return ToolObservation {
                name: call.name.clone(),
                output,
                is_error,
                wall_s: start.elapsed().as_secs_f64(),
                redirection_warning: None,
                failure_mode,
            };
        }
        if call.name == "explore" {
            let (output, is_error, failure_mode) = self.exec_explore(&call.arguments).await;
            return ToolObservation {
                name: call.name.clone(),
                output,
                is_error,
                wall_s: start.elapsed().as_secs_f64(),
                redirection_warning: None,
                failure_mode,
            };
        }
        if WebToolRegistry::is_web_tool(&call.name) {
            let (output, is_error) = match &self.web_tools {
                Some(web) => web.dispatch(&call.name, &call.arguments).await,
                None => {
                    WebToolRegistry::new()
                        .dispatch(&call.name, &call.arguments)
                        .await
                }
            };
            return ToolObservation {
                name: call.name.clone(),
                output,
                is_error,
                wall_s: start.elapsed().as_secs_f64(),
                redirection_warning: None,
                failure_mode: None,
            };
        }
        self.dispatch(call)
    }

    fn validate_schema(&self, call: &ToolCall, start: Instant) -> Option<ToolObservation> {
        let validation = validate_call_against_tools(call, &self.active_schemas);
        if validation.is_error {
            let output = serde_json::to_value(&validation).unwrap_or_else(|_| {
                json!({
                    "is_error": true,
                    "error_code": "schema_validation_error",
                    "error": "tool call failed schema validation"
                })
            });
            return Some(ToolObservation {
                name: call.name.clone(),
                output,
                is_error: true,
                wall_s: start.elapsed().as_secs_f64(),
                redirection_warning: None,
                failure_mode: Some(FailureMode::ToolSchemaDivergence),
            });
        }
        None
    }

    fn exec_read(&mut self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `path` must be a string",
                    "hint": "Pass `path` as a workspace-relative string."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let (resolved, rel) = match resolve_contained_existing(&self.workspace, path) {
            Ok(pair) => pair,
            Err(err) => {
                let mode = classify_path_error(&err.to_string());
                return (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                );
            }
        };

        let offset = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let req = ReadRequest {
            path: rel.clone(),
            offset,
            limit,
        };
        match read_file(&self.workspace, &req) {
            Ok(res) => {
                if let Ok(full_bytes) = fs::read(&resolved) {
                    self.read_registry.register_read(&rel, &full_bytes);
                }
                (
                    serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                    false,
                    None,
                )
            }
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                )
            }
        }
    }

    fn exec_write(&mut self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `path` must be a string",
                    "hint": "Pass `path` as a workspace-relative string."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `content` must be a string",
                    "hint": "Pass `content` as a UTF-8 string."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let create_dirs = args
            .get("create_dirs")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        if self.scope_guard.is_active() {
            let (resolved, rel) = match resolve_contained_for_write(&self.workspace, path) {
                Ok(pair) => pair,
                Err(err) => {
                    let mode = classify_path_error(&err.to_string());
                    return (
                        json!({
                            "is_error": true,
                            "error_code": "path_containment_violation",
                            "error": err.to_string()
                        }),
                        true,
                        mode,
                    );
                }
            };
            let file_exists = resolved.is_file();
            if let Err(violation) = self.scope_guard.check_path_allowed(&rel, file_exists) {
                self.scope_violations += 1;
                if violation.is_test_tamper {
                    self.test_tamper_violations += 1;
                }
                return (
                    json!({
                        "is_error": true,
                        "error_code": violation.error_code,
                        "violation_kind": if violation.is_test_tamper { "test_tamper_rejected" } else { "scope_denied" },
                        "path": violation.path,
                        "error": violation.reason
                    }),
                    true,
                    Some(FailureMode::PathContainmentViolation),
                );
            }
            if file_exists {
                let existing = match fs::read_to_string(&resolved) {
                    Ok(text) => Some(text),
                    Err(err) if is_test_file_path(&rel) => {
                        self.scope_violations += 1;
                        return (
                            json!({
                                "is_error": true,
                                "error_code": BLOCKED_SCOPE_DENIED_CODE,
                                "violation_kind": "scope_denied",
                                "path": rel,
                                "error": format!(
                                    "failed to read existing test file `{rel}` for ratchet verification: {err}"
                                )
                            }),
                            true,
                            Some(FailureMode::PathContainmentViolation),
                        );
                    }
                    Err(_) => None,
                };
                if let Err(violation) =
                    self.scope_guard
                        .check_content_mutation(&rel, existing.as_deref(), content)
                {
                    self.scope_violations += 1;
                    if violation.is_test_tamper {
                        self.test_tamper_violations += 1;
                    }
                    return (
                        json!({
                            "is_error": true,
                            "error_code": violation.error_code,
                            "violation_kind": if violation.is_test_tamper { "test_tamper_rejected" } else { "scope_denied" },
                            "path": violation.path,
                            "error": violation.reason
                        }),
                        true,
                        Some(FailureMode::PathContainmentViolation),
                    );
                }
            }
        }

        let req = WriteRequest {
            path: path.to_string(),
            content: content.to_string(),
            create_dirs,
        };
        match write_file(&self.workspace, &req) {
            Ok(res) => {
                self.read_registry
                    .register_write(&res.path, content.as_bytes());
                self.touched_files.insert(res.path.clone());
                (
                    serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                    false,
                    None,
                )
            }
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({
                        "is_error": true,
                        "error_code": if matches!(err, ToolError::PathContainment { .. }) {
                            "path_containment_violation"
                        } else {
                            "write_error"
                        },
                        "error": err.to_string()
                    }),
                    true,
                    mode,
                )
            }
        }
    }

    fn exec_edit(&mut self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `path` must be a string",
                    "hint": "Pass `path` as a workspace-relative string."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };

        let has_edits = args.get("edits").is_some_and(|v| !v.is_null());
        let has_text = args.get("old_text").is_some_and(|v| !v.is_null())
            || args.get("new_text").is_some_and(|v| !v.is_null());
        if has_edits && has_text {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "cannot specify both `edits` and `old_text`/`new_text`",
                    "hint": "Provide either Hashline `edits` or `old_text`/`new_text`, not both."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        }

        let (edits, old_text, new_text) = if has_edits {
            let edits_val = args.get("edits").expect("checked above");
            match serde_json::from_value::<Vec<LineEdit>>(edits_val.clone()) {
                Ok(parsed) if !parsed.is_empty() => (Some(parsed), None, None),
                Ok(_) => {
                    return (
                        json!({
                            "is_error": true,
                            "error_code": "invalid_arguments",
                            "error": "argument `edits` must be a non-empty array of hashline edit operations",
                            "hint": "Provide at least one `replace_range`, `insert_after`, or `delete_range` entry."
                        }),
                        true,
                        Some(FailureMode::ToolSchemaDivergence),
                    );
                }
                Err(err) => {
                    return (
                        json!({
                            "is_error": true,
                            "error_code": "invalid_arguments",
                            "error": format!("invalid `edits` payload: {err}"),
                            "hint": "Each entry in `edits` must match `replace_range`, `insert_after`, or `delete_range` with `{line_number, hash}` anchors."
                        }),
                        true,
                        Some(FailureMode::ToolSchemaDivergence),
                    );
                }
            }
        } else {
            let Some(old_text) = args.get("old_text").and_then(|v| v.as_str()) else {
                return (
                    json!({
                        "is_error": true,
                        "error_code": "invalid_arguments",
                        "error": "argument `old_text` must be a string (or provide `edits`)",
                        "hint": "Pass exact text to replace in `old_text`, or provide Hashline `edits`."
                    }),
                    true,
                    Some(FailureMode::ToolSchemaDivergence),
                );
            };
            let Some(new_text) = args.get("new_text").and_then(|v| v.as_str()) else {
                return (
                    json!({
                        "is_error": true,
                        "error_code": "missing_required_parameters",
                        "missing_parameters": ["new_text"],
                        "error": "argument `new_text` must be a string when `old_text` is provided",
                        "hint": "Pass replacement text in `new_text`."
                    }),
                    true,
                    Some(FailureMode::ToolSchemaDivergence),
                );
            };
            (None, Some(old_text.to_string()), Some(new_text.to_string()))
        };

        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let (resolved, rel) = match resolve_contained_existing(&self.workspace, path) {
            Ok(pair) => pair,
            Err(err) => {
                let mode = classify_path_error(&err.to_string());
                return (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                );
            }
        };

        if self.scope_guard.is_active() {
            if let Err(violation) = self.scope_guard.check_path_allowed(&rel, true) {
                self.scope_violations += 1;
                if violation.is_test_tamper {
                    self.test_tamper_violations += 1;
                }
                return (
                    json!({
                        "is_error": true,
                        "error_code": violation.error_code,
                        "violation_kind": if violation.is_test_tamper { "test_tamper_rejected" } else { "scope_denied" },
                        "path": violation.path,
                        "error": violation.reason
                    }),
                    true,
                    Some(FailureMode::PathContainmentViolation),
                );
            }
        }

        if let Err(err) = self.read_registry.require_read_before_write(&rel) {
            return (
                json!({
                    "is_error": true,
                    "error_code": "read_before_write_required",
                    "error": err.to_string(),
                    "hint": format!("Call `read` on `{rel}` before calling `edit`.")
                }),
                true,
                Some(FailureMode::ReadBeforeWriteViolation),
            );
        }

        let current_bytes = match fs::read(&resolved) {
            Ok(bytes) => bytes,
            Err(err) => {
                return (
                    json!({ "is_error": true, "error": format!("failed to read `{rel}` before edit: {err}") }),
                    true,
                    None,
                );
            }
        };
        if let Err(err) = self
            .read_registry
            .verify_read_and_unchanged(&rel, &current_bytes)
        {
            return (
                json!({
                    "is_error": true,
                    "error_code": "stale_file_hash",
                    "error": err.to_string(),
                    "hint": format!("Re-read `{rel}` to refresh its SHA-256 digest before retrying `edit`.")
                }),
                true,
                Some(FailureMode::ReadBeforeWriteViolation),
            );
        }

        let req = EditRequest {
            path: rel.clone(),
            old_text,
            new_text,
            replace_all,
            edits,
        };

        if self.scope_guard.is_active() && is_test_file_path(&rel) {
            if let (Ok(before_str), Ok(proposed)) = (
                std::str::from_utf8(&current_bytes),
                preview_edit(&self.workspace, &req),
            ) {
                if let Err(violation) =
                    self.scope_guard
                        .check_content_mutation(&rel, Some(before_str), &proposed)
                {
                    self.scope_violations += 1;
                    if violation.is_test_tamper {
                        self.test_tamper_violations += 1;
                    }
                    return (
                        json!({
                            "is_error": true,
                            "error_code": violation.error_code,
                            "violation_kind": if violation.is_test_tamper { "test_tamper_rejected" } else { "scope_denied" },
                            "path": violation.path,
                            "error": violation.reason
                        }),
                        true,
                        Some(FailureMode::PathContainmentViolation),
                    );
                }
            }
        }

        match edit_file(&self.workspace, &req) {
            Ok(res) => {
                let new_hash = if let Ok(updated_bytes) = fs::read(&resolved) {
                    self.read_registry
                        .register_write(&rel, &updated_bytes)
                        .sha256
                } else {
                    String::new()
                };
                self.touched_files.insert(rel.clone());
                let mut val = serde_json::to_value(res).unwrap_or_else(|_| json!({}));
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("sha256".to_string(), json!(new_hash));
                }
                (val, false, None)
            }
            Err(ToolError::EditHashMismatch {
                path: err_path,
                line_number,
                expected_hash,
                actual_hash,
                window,
            }) => (
                json!({
                    "is_error": true,
                    "error_code": "edit_hash_mismatch",
                    "line_number": line_number,
                    "expected_hash": expected_hash,
                    "actual_hash": actual_hash,
                    "window": window,
                    "error": format!(
                        "hashline anchor mismatch in {err_path} at line {line_number}: expected `{expected_hash}`, actual `{actual_hash}`"
                    ),
                    "hint": format!(
                        "Use the fresh anchored `window` returned above to retry `edit` on `{err_path}` with updated line numbers and hashes."
                    )
                }),
                true,
                Some(FailureMode::EditMatchFailure),
            ),
            Err(ToolError::EditNotFound {
                path: err_path,
                window,
            }) => (
                json!({
                    "is_error": true,
                    "error_code": "edit_zero_matches",
                    "window": window,
                    "error": format!("edit target text not found in {err_path}"),
                    "hint": format!("Use the closest anchored `window` or Re-read `{err_path}` before retrying `edit`.")
                }),
                true,
                Some(FailureMode::EditMatchFailure),
            ),
            Err(ToolError::EditAmbiguous {
                path: err_path,
                count,
            }) => (
                json!({
                    "is_error": true,
                    "error_code": "edit_multiple_matches",
                    "match_count": count,
                    "error": format!("edit target text matched {count} times in {err_path}"),
                    "hint": format!("Include more surrounding context in `old_text` to match uniquely in `{err_path}`, or set `replace_all: true`.")
                }),
                true,
                Some(FailureMode::EditMatchFailure),
            ),
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                )
            }
        }
    }

    fn exec_glob(&self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `pattern` must be a string"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let req = GlobRequest {
            pattern: pattern.to_string(),
            base_dir: args
                .get("base_dir")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            max_results: args
                .get("max_results")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize),
        };
        match glob_files(&self.workspace, &req) {
            Ok(res) => (
                serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                false,
                None,
            ),
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                )
            }
        }
    }

    fn exec_grep(&self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `pattern` must be a string"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let req = GrepRequest {
            pattern: pattern.to_string(),
            glob: args
                .get("glob")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            base_dir: args
                .get("base_dir")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            max_matches: args
                .get("max_matches")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize),
            case_insensitive: args
                .get("case_insensitive")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };
        match grep_files(&self.workspace, &req) {
            Ok(res) => (
                serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                false,
                None,
            ),
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({ "is_error": true, "error": err.to_string() }),
                    true,
                    mode,
                )
            }
        }
    }

    async fn exec_run_command(&self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        let Some(executor) = &self.command_executor else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "command_executor_disabled",
                    "error": "sandboxed command execution is not enabled for this session"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let Some(cmd_arr) = args.get("cmd").and_then(|v| v.as_array()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `cmd` must be a non-empty array of strings"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        let mut cmd = Vec::with_capacity(cmd_arr.len());
        for item in cmd_arr {
            let Some(s) = item.as_str() else {
                return (
                    json!({
                        "is_error": true,
                        "error_code": "invalid_arguments",
                        "error": "all elements of `cmd` must be strings"
                    }),
                    true,
                    Some(FailureMode::ToolSchemaDivergence),
                );
            };
            cmd.push(s.to_string());
        }
        if cmd.is_empty() {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `cmd` must not be empty"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        }

        let requested_timeout = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .filter(|&s| s > 0)
            .map(Duration::from_secs);
        let timeout = match (requested_timeout, self.tool_timeout) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => DEFAULT_COMMAND_TIMEOUT,
        };

        let req = CommandRequest::new(cmd).with_timeout(timeout);
        match executor.exec(&self.workspace, &req).await {
            Ok(out) => {
                let is_err = out.exit_code != 0;
                (
                    serde_json::to_value(out).unwrap_or_else(|_| json!({})),
                    is_err,
                    None,
                )
            }
            Err(ToolError::SandboxTimeout(msg)) => (
                json!({
                    "is_error": true,
                    "error_code": "tool_timeout",
                    "error": msg,
                    "hint": "Command exceeded its wall-clock timeout and was terminated. Simplify or scope the command."
                }),
                true,
                Some(FailureMode::ToolTimeout),
            ),
            Err(err) => {
                let mode = classify_tool_error(&err);
                (
                    json!({
                        "is_error": true,
                        "error_code": "command_execution_error",
                        "error": err.to_string()
                    }),
                    true,
                    mode,
                )
            }
        }
    }

    async fn exec_explore(&mut self, args: &Value) -> (Value, bool, Option<FailureMode>) {
        if !self
            .explore_config
            .is_enabled_for_workspace(&self.workspace)
        {
            return (
                json!({
                    "is_error": true,
                    "error_code": "explore_disabled",
                    "error": "code-graph `explore` is not enabled for this workspace"
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        }

        if let Some(obj) = args.as_object() {
            let unknown_keys: Vec<&str> = obj
                .keys()
                .map(String::as_str)
                .filter(|k| !matches!(*k, "query" | "max_files"))
                .collect();
            if !unknown_keys.is_empty() {
                return (
                    json!({
                        "is_error": true,
                        "error_code": "invalid_arguments",
                        "error": format!(
                            "unexpected argument(s) for `explore`: {}",
                            unknown_keys.join(", ")
                        ),
                        "hint": "Only `query` (required) and `max_files` (optional, 1..=24) are accepted."
                    }),
                    true,
                    Some(FailureMode::ToolSchemaDivergence),
                );
            }
        }

        let Some(query) = args.get("query").and_then(|v| v.as_str()) else {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `query` must be a non-empty string",
                    "hint": "Pass symbol names, file paths, or a concise code question in `query`."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        };
        if query.trim().is_empty() {
            return (
                json!({
                    "is_error": true,
                    "error_code": "invalid_arguments",
                    "error": "argument `query` must not be blank",
                    "hint": "Pass symbol names, file paths, or a concise code question in `query`."
                }),
                true,
                Some(FailureMode::ToolSchemaDivergence),
            );
        }

        let requested_max_files = match args.get("max_files") {
            None | Some(Value::Null) => None,
            Some(val) => match val.as_u64() {
                Some(n)
                    if (MIN_EXPLORE_MAX_FILES as u64..=MAX_EXPLORE_MAX_FILES as u64)
                        .contains(&n) =>
                {
                    Some(n as usize)
                }
                _ => {
                    return (
                        json!({
                            "is_error": true,
                            "error_code": "invalid_arguments",
                            "error": format!(
                                "argument `max_files` must be an integer between {MIN_EXPLORE_MAX_FILES} and {MAX_EXPLORE_MAX_FILES}"
                            )
                        }),
                        true,
                        Some(FailureMode::ToolSchemaDivergence),
                    );
                }
            },
        };

        let req = ExploreRequest {
            query: query.trim().to_string(),
            max_files: self.explore_config.effective_max_files(requested_max_files),
            timeout: self.explore_config.effective_timeout(self.tool_timeout),
            max_output_bytes: self.explore_config.max_output_bytes,
        };

        let mut resp = if let Some(backend) = &self.explore_backend {
            backend.explore(&self.workspace, &req).await
        } else {
            let adapter = SpannerCgExploreAdapter::new(self.explore_config.binary_path.clone());
            adapter.explore(&self.workspace, &req).await
        };

        const MAX_EXPLORE_REGISTER_FILE_BYTES: u64 = 16 * 1024 * 1024;

        if resp.available && !resp.fallback {
            if let Some(raw_content) = resp.content.take() {
                let (processed_content, candidate_files, stamped) =
                    if self.explore_config.stamp_hashlines {
                        let stamped_out = stamp_explore_source_blocks(&raw_content);
                        (
                            stamped_out.content,
                            stamped_out.referenced_files,
                            stamped_out.stamped_lines > 0,
                        )
                    } else {
                        let files = extract_explore_referenced_files(&raw_content);
                        (raw_content, files, false)
                    };

                let (final_content, post_truncated) =
                    truncate_utf8_bytes(&processed_content, req.max_output_bytes);
                resp.truncated |= post_truncated;

                let effective_candidates = if post_truncated {
                    extract_explore_referenced_files(&final_content)
                } else {
                    candidate_files
                };

                let mut registered_files = Vec::new();
                let mut seen_rel = HashSet::new();
                for candidate in &effective_candidates {
                    if let Ok((resolved, rel)) =
                        resolve_contained_existing(&self.workspace, candidate)
                    {
                        if !seen_rel.insert(rel.clone()) {
                            continue;
                        }
                        let Ok(meta) = resolved.metadata() else {
                            continue;
                        };
                        if meta.is_file() && meta.len() <= MAX_EXPLORE_REGISTER_FILE_BYTES {
                            if let Ok(full_bytes) = fs::read(&resolved) {
                                self.read_registry.register_read(&rel, &full_bytes);
                                registered_files.push(rel);
                            }
                        }
                    }
                }

                resp.content = Some(final_content);
                resp.referenced_files = registered_files;
                resp.stamped_hashlines = stamped;
            }
        }

        (
            serde_json::to_value(resp).unwrap_or_else(|_| json!({})),
            false,
            None,
        )
    }
}

fn classify_tool_error(err: &ToolError) -> Option<FailureMode> {
    match err {
        ToolError::PathContainment { .. } => Some(FailureMode::PathContainmentViolation),
        ToolError::EditNotFound { .. }
        | ToolError::EditAmbiguous { .. }
        | ToolError::EditHashMismatch { .. } => Some(FailureMode::EditMatchFailure),
        ToolError::SandboxTimeout(_) => Some(FailureMode::ToolTimeout),
        _ => None,
    }
}

fn classify_path_error(msg: &str) -> Option<FailureMode> {
    if msg.contains("escapes workspace root") || msg.contains("outside workspace") {
        Some(FailureMode::PathContainmentViolation)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct TurnCheckpoint {
    backend_snapshot_id: Option<u64>,
    message_len: usize,
}

/// Autonomous multi-turn coding-agent runtime.
pub struct AgentRuntime {
    config: AgentConfig,
    compactor: ContextCompactor,
}

impl AgentRuntime {
    /// Creates a new [`AgentRuntime`] with the given configuration.
    pub fn new(config: AgentConfig) -> Self {
        let compactor = ContextCompactor::new(config.compaction.clone());
        Self { config, compactor }
    }

    /// Returns the runtime configuration.
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Updates the active reasoning effort forwarded to the model backend.
    pub fn set_reasoning_effort(&mut self, effort: Option<ReasoningEffort>) {
        self.config.reasoning_effort = effort;
    }

    /// Executes a full autonomous ReAct coding session against `backend` inside `workspace`.
    pub async fn run(
        &self,
        task_prompt: &str,
        workspace: WorkspaceRoot,
        backend: &mut dyn AgentModelBackend,
    ) -> Result<AgentRunResult, AgentError> {
        if self.config.max_turns == 0 {
            return Err(AgentError::InvalidConfig(
                "max_turns must be >= 1".to_string(),
            ));
        }

        let run_start = Instant::now();
        let scope_guard = WriteScopeGuard::new(&self.config.write_scope)?;
        let mut plan_manager = if self.config.planning_policy == PlanningPolicy::ExternalLocked {
            PlanManager::with_external_steps(&self.config.initial_plan_steps)
        } else {
            let mut mgr = PlanManager::new(self.config.planning_policy);
            if !self.config.initial_plan_steps.is_empty() {
                mgr.set_plan_steps(&self.config.initial_plan_steps);
            }
            mgr
        };
        plan_manager.model_name = self.config.model_name.clone();
        plan_manager.model_size_b = self.config.model_size_b;
        let include_plan_slot = plan_manager.effective_policy() != PlanningPolicy::None;

        let include_explore = self.config.explore.is_enabled_for_workspace(&workspace);
        let mut dispatcher = WorkspaceToolDispatcher::new(workspace, plan_manager)
            .with_write_scope(scope_guard)
            .with_command_executor(self.config.command_executor.clone())
            .with_web_tools(self.config.web_tools.clone())
            .with_explore(
                self.config.explore.clone(),
                self.config.explore_backend.clone(),
            )
            .with_tool_timeout(self.config.tool_timeout);
        let mut breaker = AntiSpinCircuitBreaker::new(
            self.config.redirection_threshold,
            self.config.termination_threshold,
        )
        .with_identical_result_thresholds(
            self.config.identical_result_warn_threshold,
            self.config.identical_result_wrapup_threshold,
        );
        let mut rewind_tree: RewindTree<TurnCheckpoint> =
            RewindTree::new(self.config.max_turns.max(4))?;

        let logger = match &self.config.transcript_path {
            Some(path) => Some(JsonlTrajectoryLogger::new(path)?),
            None => None,
        };

        let mut active_descriptors = agent_tool_descriptors_with_options(
            self.config.command_executor.is_some(),
            include_explore,
        );
        if let Some(web) = &self.config.web_tools {
            active_descriptors.extend(web.descriptors());
        }
        let tools_json = serde_json::to_string(&active_descriptors).unwrap_or_default();
        let system_content = if include_plan_slot {
            format!(
                "{}\n\n<tools>\n{}\n</tools>\n\n{{PLAN}}",
                self.config.system_prompt, tools_json
            )
        } else {
            format!(
                "{}\n\n<tools>\n{}\n</tools>",
                self.config.system_prompt, tools_json
            )
        };

        let mut messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: system_content,
            },
            ChatMessage {
                role: "user".to_string(),
                content: task_prompt.to_string(),
            },
        ];

        let mut turns = Vec::new();
        let mut telemetry = TrajectoryTelemetry::default();
        let mut compaction_reports = Vec::new();
        let mut rewind_snapshot_ids = Vec::new();
        let mut pending_delta = task_prompt.to_string();
        let mut final_response = String::new();
        let mut status = RunStatus::MaxTurnsExceeded;
        let mut failure_reason = Some(format!(
            "reached max_turns limit ({}) without final response",
            self.config.max_turns
        ));

        for turn_idx in 1..=self.config.max_turns {
            // 0. Check overall run_timeout before starting a new turn
            let remaining_run_budget = match self.config.run_timeout {
                Some(limit) => match limit.checked_sub(run_start.elapsed()) {
                    Some(rem) if !rem.is_zero() => Some(rem),
                    _ => {
                        let msg = format!(
                            "run exceeded wall-clock run_timeout of {limit:?} before turn {turn_idx}"
                        );
                        record_failure(
                            &mut telemetry,
                            FailureMode::StallTimeout,
                            turn_idx,
                            None,
                            &msg,
                        );
                        status = RunStatus::TimedOut;
                        failure_reason = Some(msg);
                        if self.config.close_backend_on_timeout {
                            let _ = backend.close().await;
                        }
                        break;
                    }
                },
                None => None,
            };

            let turn_start = Instant::now();

            // 1. Staged context compaction before model invocation
            let (compacted, comp_report) = self.compactor.compact_with_report(&messages);
            if comp_report.compacted {
                messages = compacted;
                telemetry.compaction_events += 1;
                compaction_reports.push(comp_report);
            }

            // 2. Capture turn-boundary snapshot in backend + local RewindTree when rewind is enabled
            let backend_snap = if self.config.rewind_on_failure && backend.supports_rewind() {
                match backend.snapshot().await {
                    Ok(sid) => Some(sid),
                    Err(_) if !backend.supports_rewind() => None,
                    Err(err) => {
                        let _ = backend.close().await;
                        return Err(err);
                    }
                }
            } else {
                None
            };
            let tree_node_id = rewind_tree.commit(TurnCheckpoint {
                backend_snapshot_id: backend_snap,
                message_len: messages.len(),
            });

            // 3. Inject out-of-history {PLAN} block without mutating raw history
            let conditioned = dispatcher.plan_manager().inject_plan(&messages);

            // 4. Generate model turn (with bounded timeout & graceful recovery on malformed `<tool_call>` syntax)
            let gen_start = Instant::now();
            let effective_turn_timeout = match (self.config.turn_timeout, remaining_run_budget) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let gen_fut = backend.generate_turn(
                &conditioned,
                &pending_delta,
                GenerationOptions {
                    max_new_tokens: self.config.max_gen_tokens,
                    temperature: self.config.temperature,
                    reasoning_effort: self.config.reasoning_effort,
                },
            );
            let gen_outcome = match effective_turn_timeout {
                Some(limit) => match tokio::time::timeout(limit, gen_fut).await {
                    Ok(res) => res,
                    Err(_) => {
                        let gen_wall_s = gen_start.elapsed().as_secs_f64();
                        telemetry.total_generation_wall_s += gen_wall_s;
                        let msg =
                            format!("turn {turn_idx} generation exceeded timeout of {limit:?}");
                        record_failure(
                            &mut telemetry,
                            FailureMode::StallTimeout,
                            turn_idx,
                            None,
                            &msg,
                        );
                        status = RunStatus::TimedOut;
                        failure_reason = Some(msg);
                        if self.config.close_backend_on_timeout {
                            let _ = backend.close().await;
                        }
                        break;
                    }
                },
                None => gen_fut.await,
            };

            let model_out = match gen_outcome {
                Ok(out) => out,
                Err(AgentError::Client(
                    ClientError::StreamTimeout(msg)
                    | ClientError::ConnectTimeout(msg)
                    | ClientError::RequestTimeout(msg),
                )) => {
                    let gen_wall_s = gen_start.elapsed().as_secs_f64();
                    telemetry.total_generation_wall_s += gen_wall_s;
                    record_failure(
                        &mut telemetry,
                        FailureMode::StreamTimeout,
                        turn_idx,
                        None,
                        &msg,
                    );
                    status = RunStatus::TimedOut;
                    failure_reason = Some(msg);
                    if self.config.close_backend_on_timeout {
                        let _ = backend.close().await;
                    }
                    break;
                }
                Err(AgentError::Client(ClientError::ToolCallParse(parse_err))) => {
                    let gen_wall_s = gen_start.elapsed().as_secs_f64();
                    telemetry.total_generation_wall_s += gen_wall_s;
                    record_failure(
                        &mut telemetry,
                        FailureMode::ToolCallParseFailure,
                        turn_idx,
                        Some("<tool_call_parse>"),
                        &parse_err,
                    );

                    let err_payload = json!({
                        "is_error": true,
                        "error_code": "malformed_tool_call",
                        "error": parse_err,
                        "hint": "Emit valid JSON inside <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>."
                    });
                    let mut obs = ToolObservation {
                        name: "<tool_call_parse>".to_string(),
                        output: err_payload.clone(),
                        is_error: true,
                        wall_s: 0.0,
                        redirection_warning: None,
                        failure_mode: Some(FailureMode::ToolCallParseFailure),
                    };
                    let mut terminated_reason = None;
                    match breaker.record_call(
                        "<tool_call_parse>",
                        &json!({"error": parse_err}),
                        true,
                    ) {
                        CircuitBreakerAction::Continue => {}
                        CircuitBreakerAction::Redirect(warning) => {
                            telemetry.redirection_warnings += 1;
                            let mode = if breaker.last_action_was_oscillation() {
                                FailureMode::OscillationLoopDetected
                            } else {
                                FailureMode::SpinLoopRedirect
                            };
                            record_failure(
                                &mut telemetry,
                                mode,
                                turn_idx,
                                Some("<tool_call_parse>"),
                                &warning,
                            );
                            obs.redirection_warning = Some(warning);
                        }
                        CircuitBreakerAction::ForceWrapUp(reason)
                        | CircuitBreakerAction::Terminate(reason) => {
                            if breaker.last_action_was_oscillation() {
                                record_failure(
                                    &mut telemetry,
                                    FailureMode::OscillationLoopDetected,
                                    turn_idx,
                                    Some("<tool_call_parse>"),
                                    &reason,
                                );
                            }
                            record_failure(
                                &mut telemetry,
                                FailureMode::SpinLoopTerminated,
                                turn_idx,
                                Some("<tool_call_parse>"),
                                &reason,
                            );
                            terminated_reason = Some(reason);
                        }
                    }

                    let mut formatted_obs = format!(
                        "{TOOL_RESPONSE_OPEN}\n{}\n{TOOL_RESPONSE_CLOSE}\n",
                        serde_json::to_string(&obs.output).unwrap_or_else(|_| "{}".to_string())
                    );
                    if let Some(warn) = &obs.redirection_warning {
                        formatted_obs.push_str(warn);
                        formatted_obs.push('\n');
                    }

                    let mut rewound = false;
                    if terminated_reason.is_none()
                        && self.config.rewind_on_failure
                        && telemetry.rewind_count < self.config.max_rewinds
                        && backend.supports_rewind()
                    {
                        if let Ok(cp) = rewind_tree.rewind(tree_node_id) {
                            let saved_snap = cp.backend_snapshot_id;
                            let saved_len = cp.message_len;
                            if let Some(sid) = saved_snap {
                                if let Err(err) = backend.rewind(sid).await {
                                    let _ = backend.close().await;
                                    return Err(err);
                                }
                                messages.truncate(saved_len);
                                rewind_snapshot_ids.push(sid);
                                telemetry.rewind_count += 1;
                                rewound = true;
                            }
                        }
                    }

                    let obs_text = formatted_obs.trim().to_string();
                    messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: obs_text.clone(),
                    });
                    pending_delta = if rewound && !pending_delta.trim().is_empty() {
                        format!("{}\n\n{obs_text}", pending_delta.trim())
                    } else {
                        obs_text
                    };

                    let turn = AgentTurn {
                        turn_index: turn_idx,
                        thought: String::new(),
                        raw_output: String::new(),
                        tool_calls: Vec::new(),
                        tool_observations: vec![obs],
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        generation_wall_s: gen_wall_s,
                        tool_wall_s: 0.0,
                        turn_wall_s: turn_start.elapsed().as_secs_f64(),
                        snapshot_id: backend_snap,
                        rewound,
                    };
                    if let Some(log) = &logger {
                        log.log_record(&turn)?;
                    }
                    turns.push(turn);

                    if let Some(reason) = terminated_reason {
                        status = RunStatus::CircuitBreakerTerminated;
                        failure_reason = Some(reason);
                        break;
                    }
                    continue;
                }
                Err(err) => {
                    let _ = backend.close().await;
                    return Err(err);
                }
            };
            let gen_wall_s = gen_start.elapsed().as_secs_f64();

            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: model_out.raw_text.clone(),
            });

            telemetry.total_prompt_tokens += model_out.prompt_tokens;
            telemetry.total_completion_tokens += model_out.completion_tokens;
            telemetry.total_tokens += model_out.prompt_tokens + model_out.completion_tokens;
            telemetry.total_generation_wall_s += gen_wall_s;

            // 5. No tool calls -> check premature abort under SubFrontier, otherwise complete
            if model_out.tool_calls.is_empty() {
                if let Some(redirect_msg) = dispatcher
                    .plan_manager_mut()
                    .check_premature_abort(turn_idx)
                {
                    messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: redirect_msg.clone(),
                    });
                    pending_delta = redirect_msg;
                    let turn = AgentTurn {
                        turn_index: turn_idx,
                        thought: model_out.plain_text,
                        raw_output: model_out.raw_text,
                        tool_calls: Vec::new(),
                        tool_observations: Vec::new(),
                        prompt_tokens: model_out.prompt_tokens,
                        completion_tokens: model_out.completion_tokens,
                        generation_wall_s: gen_wall_s,
                        tool_wall_s: 0.0,
                        turn_wall_s: turn_start.elapsed().as_secs_f64(),
                        snapshot_id: backend_snap,
                        rewound: false,
                    };
                    if let Some(log) = &logger {
                        log.log_record(&turn)?;
                    }
                    turns.push(turn);
                    continue;
                }

                final_response = if model_out.plain_text.trim().is_empty() {
                    model_out.raw_text.clone()
                } else {
                    model_out.plain_text.trim().to_string()
                };
                status = RunStatus::Completed;
                failure_reason = None;

                let turn = AgentTurn {
                    turn_index: turn_idx,
                    thought: model_out.plain_text,
                    raw_output: model_out.raw_text,
                    tool_calls: Vec::new(),
                    tool_observations: Vec::new(),
                    prompt_tokens: model_out.prompt_tokens,
                    completion_tokens: model_out.completion_tokens,
                    generation_wall_s: gen_wall_s,
                    tool_wall_s: 0.0,
                    turn_wall_s: turn_start.elapsed().as_secs_f64(),
                    snapshot_id: backend_snap,
                    rewound: false,
                };
                if let Some(log) = &logger {
                    log.log_record(&turn)?;
                }
                turns.push(turn);
                break;
            }

            // 6. Execute tool calls & apply anti-spin circuit breaker
            let tool_start = Instant::now();
            let mut observations = Vec::with_capacity(model_out.tool_calls.len());
            let mut terminated_reason: Option<String> = None;
            let mut force_wrapup_reason: Option<String> = None;
            let mut timed_out_in_tool = false;
            let mut had_tool_error = false;

            for call in &model_out.tool_calls {
                let mut obs = if let Some(limit) = self.config.run_timeout {
                    let Some(rem) = limit.checked_sub(run_start.elapsed()) else {
                        let msg = format!(
                            "run exceeded wall-clock run_timeout of {limit:?} before tool `{}`",
                            call.name
                        );
                        record_failure(
                            &mut telemetry,
                            FailureMode::StallTimeout,
                            turn_idx,
                            Some(&call.name),
                            &msg,
                        );
                        status = RunStatus::TimedOut;
                        failure_reason = Some(msg);
                        timed_out_in_tool = true;
                        break;
                    };
                    match tokio::time::timeout(rem, dispatcher.dispatch_async(call)).await {
                        Ok(obs) => obs,
                        Err(_) => {
                            let msg = format!(
                                "run exceeded wall-clock run_timeout of {limit:?} during tool `{}`",
                                call.name
                            );
                            record_failure(
                                &mut telemetry,
                                FailureMode::StallTimeout,
                                turn_idx,
                                Some(&call.name),
                                &msg,
                            );
                            status = RunStatus::TimedOut;
                            failure_reason = Some(msg);
                            timed_out_in_tool = true;
                            break;
                        }
                    }
                } else {
                    dispatcher.dispatch_async(call).await
                };
                if obs.is_error {
                    had_tool_error = true;
                }
                if let Some(mode) = obs.failure_mode {
                    let detail = obs
                        .output
                        .get("error")
                        .and_then(|v| v.as_str())
                        .unwrap_or("tool error")
                        .to_string();
                    record_failure(&mut telemetry, mode, turn_idx, Some(&call.name), &detail);
                }
                match breaker.record_call_with_result(
                    &call.name,
                    &call.arguments,
                    &obs.output,
                    obs.is_error,
                ) {
                    CircuitBreakerAction::Continue => {}
                    CircuitBreakerAction::Redirect(warning) => {
                        telemetry.redirection_warnings += 1;
                        let mode = if breaker.last_action_was_oscillation() {
                            FailureMode::OscillationLoopDetected
                        } else {
                            FailureMode::SpinLoopRedirect
                        };
                        record_failure(&mut telemetry, mode, turn_idx, Some(&call.name), &warning);
                        obs.redirection_warning = Some(warning);
                    }
                    CircuitBreakerAction::ForceWrapUp(reason) => {
                        record_failure(
                            &mut telemetry,
                            FailureMode::SpinLoopTerminated,
                            turn_idx,
                            Some(&call.name),
                            &reason,
                        );
                        force_wrapup_reason = Some(reason);
                    }
                    CircuitBreakerAction::Terminate(reason) => {
                        if breaker.last_action_was_oscillation() {
                            record_failure(
                                &mut telemetry,
                                FailureMode::OscillationLoopDetected,
                                turn_idx,
                                Some(&call.name),
                                &reason,
                            );
                        }
                        record_failure(
                            &mut telemetry,
                            FailureMode::SpinLoopTerminated,
                            turn_idx,
                            Some(&call.name),
                            &reason,
                        );
                        terminated_reason = Some(reason);
                    }
                }
                observations.push(obs);
                if terminated_reason.is_some() || force_wrapup_reason.is_some() {
                    break;
                }
            }
            let tool_wall_s = tool_start.elapsed().as_secs_f64();
            telemetry.total_tool_wall_s += tool_wall_s;

            if timed_out_in_tool {
                if self.config.close_backend_on_timeout {
                    let _ = backend.close().await;
                }
                break;
            }

            // Format tool responses into `<tool_response>...</tool_response>`
            let mut formatted_obs = String::new();
            for obs in &observations {
                let payload =
                    serde_json::to_string(&obs.output).unwrap_or_else(|_| "{}".to_string());
                formatted_obs.push_str(&format!(
                    "{TOOL_RESPONSE_OPEN}\n{payload}\n{TOOL_RESPONSE_CLOSE}\n"
                ));
                if let Some(warn) = &obs.redirection_warning {
                    formatted_obs.push_str(warn);
                    formatted_obs.push('\n');
                }
            }

            // 7. Turn-boundary rewind-on-failure when enabled and within rewind budget
            let mut rewound = false;
            if terminated_reason.is_none()
                && force_wrapup_reason.is_none()
                && had_tool_error
                && self.config.rewind_on_failure
                && telemetry.rewind_count < self.config.max_rewinds
                && backend.supports_rewind()
            {
                if let Ok(cp) = rewind_tree.rewind(tree_node_id) {
                    let saved_snap = cp.backend_snapshot_id;
                    let saved_len = cp.message_len;
                    if let Some(sid) = saved_snap {
                        if let Err(err) = backend.rewind(sid).await {
                            let _ = backend.close().await;
                            return Err(err);
                        }
                        messages.truncate(saved_len);
                        rewind_snapshot_ids.push(sid);
                        telemetry.rewind_count += 1;
                        rewound = true;
                    }
                }
            }

            let obs_text = formatted_obs.trim().to_string();
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: obs_text.clone(),
            });
            pending_delta = if rewound && !pending_delta.trim().is_empty() {
                format!("{}\n\n{obs_text}", pending_delta.trim())
            } else {
                obs_text
            };

            let turn = AgentTurn {
                turn_index: turn_idx,
                thought: model_out.plain_text,
                raw_output: model_out.raw_text,
                tool_calls: model_out.tool_calls,
                tool_observations: observations,
                prompt_tokens: model_out.prompt_tokens,
                completion_tokens: model_out.completion_tokens,
                generation_wall_s: gen_wall_s,
                tool_wall_s,
                turn_wall_s: turn_start.elapsed().as_secs_f64(),
                snapshot_id: backend_snap,
                rewound,
            };
            if let Some(log) = &logger {
                log.log_record(&turn)?;
            }
            turns.push(turn);

            if let Some(reason) = force_wrapup_reason {
                let remaining_wrapup_budget = match self.config.run_timeout {
                    Some(limit) => match limit.checked_sub(run_start.elapsed()) {
                        Some(rem) if !rem.is_zero() => Some(rem),
                        _ => {
                            let msg = format!(
                                "run exceeded wall-clock run_timeout of {limit:?} before forced wrap-up turn"
                            );
                            record_failure(
                                &mut telemetry,
                                FailureMode::StallTimeout,
                                turn_idx + 1,
                                None,
                                &msg,
                            );
                            status = RunStatus::TimedOut;
                            failure_reason = Some(msg);
                            if self.config.close_backend_on_timeout {
                                let _ = backend.close().await;
                            }
                            break;
                        }
                    },
                    None => None,
                };
                let wrapup_timeout = match (self.config.turn_timeout, remaining_wrapup_budget) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };

                let wrapup_directive = format!(
                    "[ANTI-SPIN WRAP-UP] {reason}. Do NOT call any further tools. Provide your best final answer now based on the observations already gathered."
                );
                if let Some(last_msg) = messages.last_mut().filter(|m| m.role == "user") {
                    if last_msg.content.trim().is_empty() {
                        last_msg.content = wrapup_directive.clone();
                    } else {
                        last_msg.content.push_str("\n\n");
                        last_msg.content.push_str(&wrapup_directive);
                    }
                } else {
                    messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: wrapup_directive.clone(),
                    });
                }
                let wrapup_delta = if pending_delta.trim().is_empty() {
                    wrapup_directive.clone()
                } else {
                    format!("{}\n\n{wrapup_directive}", pending_delta.trim())
                };
                let conditioned_wrapup = dispatcher.plan_manager().inject_plan(&messages);
                let wrapup_start = Instant::now();
                let wrapup_fut = backend.generate_turn(
                    &conditioned_wrapup,
                    &wrapup_delta,
                    GenerationOptions {
                        max_new_tokens: self.config.max_gen_tokens,
                        temperature: self.config.temperature,
                        reasoning_effort: self.config.reasoning_effort,
                    },
                );
                let wrapup_outcome = match wrapup_timeout {
                    Some(limit) => match tokio::time::timeout(limit, wrapup_fut).await {
                        Ok(res) => res,
                        Err(_) => {
                            telemetry.total_generation_wall_s +=
                                wrapup_start.elapsed().as_secs_f64();
                            let msg = format!("forced wrap-up turn exceeded timeout of {limit:?}");
                            record_failure(
                                &mut telemetry,
                                FailureMode::StallTimeout,
                                turn_idx + 1,
                                None,
                                &msg,
                            );
                            status = RunStatus::TimedOut;
                            failure_reason = Some(msg);
                            if self.config.close_backend_on_timeout {
                                let _ = backend.close().await;
                            }
                            break;
                        }
                    },
                    None => wrapup_fut.await,
                };
                match wrapup_outcome {
                    Ok(wrap_out) => {
                        let wrap_wall_s = wrapup_start.elapsed().as_secs_f64();
                        telemetry.total_prompt_tokens += wrap_out.prompt_tokens;
                        telemetry.total_completion_tokens += wrap_out.completion_tokens;
                        telemetry.total_tokens +=
                            wrap_out.prompt_tokens + wrap_out.completion_tokens;
                        telemetry.total_generation_wall_s += wrap_wall_s;

                        let plain = wrap_out.plain_text.trim().to_string();
                        let wrap_turn = AgentTurn {
                            turn_index: turn_idx + 1,
                            thought: wrap_out.plain_text,
                            raw_output: wrap_out.raw_text,
                            tool_calls: Vec::new(),
                            tool_observations: Vec::new(),
                            prompt_tokens: wrap_out.prompt_tokens,
                            completion_tokens: wrap_out.completion_tokens,
                            generation_wall_s: wrap_wall_s,
                            tool_wall_s: 0.0,
                            turn_wall_s: wrap_wall_s,
                            snapshot_id: None,
                            rewound: false,
                        };
                        if let Some(log) = &logger {
                            log.log_record(&wrap_turn)?;
                        }
                        turns.push(wrap_turn);

                        if !plain.is_empty() {
                            final_response = plain;
                            status = RunStatus::Completed;
                            failure_reason = None;
                        } else {
                            status = RunStatus::CircuitBreakerTerminated;
                            failure_reason = Some(reason);
                        }
                    }
                    Err(AgentError::Client(
                        ClientError::StreamTimeout(msg)
                        | ClientError::ConnectTimeout(msg)
                        | ClientError::RequestTimeout(msg),
                    )) => {
                        telemetry.total_generation_wall_s += wrapup_start.elapsed().as_secs_f64();
                        record_failure(
                            &mut telemetry,
                            FailureMode::StreamTimeout,
                            turn_idx + 1,
                            None,
                            &msg,
                        );
                        status = RunStatus::TimedOut;
                        failure_reason = Some(msg);
                        if self.config.close_backend_on_timeout {
                            let _ = backend.close().await;
                        }
                    }
                    Err(_) => {
                        status = RunStatus::CircuitBreakerTerminated;
                        failure_reason = Some(reason);
                    }
                }
                break;
            }

            if let Some(reason) = terminated_reason {
                status = RunStatus::CircuitBreakerTerminated;
                failure_reason = Some(reason);
                break;
            }

            // 8. Frontier exit-gate termination once all checklist items are completed
            if dispatcher.plan_manager().should_exit_gate_terminate() {
                status = RunStatus::ExitGateCompleted;
                failure_reason = None;
                final_response = format!(
                    "All plan checklist items completed ({}/{}).",
                    dispatcher.plan_manager().completed_count(),
                    dispatcher.plan_manager().total_count()
                );
                break;
            }
        }

        telemetry.total_turns = turns.len();
        telemetry.total_wall_s = run_start.elapsed().as_secs_f64();
        telemetry.scope_violations = dispatcher.scope_violations();
        telemetry.test_tamper_violations = dispatcher.test_tamper_violations();
        telemetry.touched_files = dispatcher.touched_files();

        let plan_items = dispatcher.plan_manager().items().to_vec();
        let touched_files = dispatcher.touched_files();

        if let Some(log) = &logger {
            let summary = json!({
                "record_type": "run_summary",
                "status": status,
                "failure_reason": &failure_reason,
                "telemetry": &telemetry,
                "plan_completed": dispatcher.plan_manager().is_complete(),
            });
            log.log_record(&summary)?;
        }

        Ok(AgentRunResult {
            status,
            final_response,
            failure_reason,
            turns,
            telemetry,
            compaction_reports,
            plan_completed: dispatcher.plan_manager().is_complete(),
            plan_items,
            touched_files,
            rewind_snapshot_ids,
        })
    }
}

fn record_failure(
    telemetry: &mut TrajectoryTelemetry,
    mode: FailureMode,
    turn_index: usize,
    tool_name: Option<&str>,
    detail: &str,
) {
    telemetry.failure_counts.record(mode);
    telemetry.failure_events.push(FailureEvent {
        mode,
        turn_index,
        tool_name: tool_name.map(ToString::to_string),
        detail: detail.to_string(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ScriptedBackend;
    use tempfile::TempDir;

    #[test]
    fn canonical_call_bytes_is_key_order_independent() {
        let a = canonical_call_bytes(
            "edit",
            &json!({"path": "a.rs", "old_text": "1", "new_text": "2"}),
        );
        let b = canonical_call_bytes(
            "edit",
            &json!({"new_text": "2", "path": "a.rs", "old_text": "1"}),
        );
        assert_eq!(a, b);
    }

    #[test]
    fn anti_spin_redirects_at_5_and_terminates_at_8_despite_key_reordering() {
        let mut breaker = AntiSpinCircuitBreaker::default();
        for i in 1..=8 {
            let args = if i % 2 == 0 {
                json!({"path": "a.rs", "old_text": "x", "new_text": "y"})
            } else {
                json!({"new_text": "y", "old_text": "x", "path": "a.rs"})
            };
            let action = breaker.record_call("edit", &args, true);
            match i {
                1..=4 => assert_eq!(action, CircuitBreakerAction::Continue),
                5..=7 => assert!(matches!(action, CircuitBreakerAction::Redirect(_))),
                8 => assert!(matches!(action, CircuitBreakerAction::Terminate(_))),
                _ => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn react_loop_reads_edits_and_completes_cleanly() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("math.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let mut backend = ScriptedBackend::new(vec![
            r#"Let me inspect math.py. <tool_call>{"name":"read","arguments":{"path":"math.py"}}</tool_call>"#.to_string(),
            r#"Now fixing the bug. <tool_call>{"name":"edit","arguments":{"path":"math.py","old_text":"return a - b","new_text":"return a + b"}}</tool_call>"#.to_string(),
            "Fixed `add` in math.py to return `a + b`.".to_string(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let res = runtime
            .run("Fix add in math.py", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert_eq!(res.turns.len(), 3);
        assert!(res.final_response.contains("Fixed `add`"));

        let updated = fs::read_to_string(dir.path().join("math.py")).unwrap();
        assert!(updated.contains("return a + b"));
    }

    #[tokio::test]
    async fn eight_identical_failing_calls_terminate_early_before_max_turns() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("math.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Repeatedly attempting to edit an unread file -> triggers read-before-write failure every time
        let repeated = (0..12)
            .map(|i| {
                if i % 2 == 0 {
                    r#"<tool_call>{"name":"edit","arguments":{"path":"math.py","old_text":"a","new_text":"b"}}</tool_call>"#.to_string()
                } else {
                    r#"<tool_call>{"name":"edit","arguments":{"new_text":"b","old_text":"a","path":"math.py"}}</tool_call>"#.to_string()
                }
            })
            .collect();
        let mut backend = ScriptedBackend::new(repeated);

        let runtime = AgentRuntime::new(AgentConfig {
            max_turns: 20,
            rewind_on_failure: false,
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let res = runtime.run("Edit math.py", ws, &mut backend).await.unwrap();
        assert_eq!(res.status, RunStatus::CircuitBreakerTerminated);
        assert_eq!(res.turns.len(), 6); // 5 identical-result turns + 1 forced wrap-up turn
        assert_eq!(res.telemetry.redirection_warnings, 2); // turns 3, 4
        assert!(res.failure_reason.unwrap().contains("anti-spin"));
    }

    #[tokio::test]
    async fn identical_tool_result_loop_warns_at_3_and_forces_final_answer_wrapup_at_5() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("notes.txt"), "hello world\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let mut scripted: Vec<String> = (0..5)
            .map(|_| {
                r#"<tool_call>{"name":"read","arguments":{"path":"notes.txt"}}</tool_call>"#
                    .to_string()
            })
            .collect();
        // Turn 6 is the forced final-answer wrap-up turn (even if a tool_call were appended, it must not execute).
        scripted.push("Final synthesized answer after anti-spin wrap-up.".to_string());
        let mut backend = ScriptedBackend::new(scripted);

        let runtime = AgentRuntime::new(AgentConfig {
            max_turns: 20,
            rewind_on_failure: false,
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let res = runtime
            .run("Read notes.txt", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert_eq!(
            res.final_response,
            "Final synthesized answer after anti-spin wrap-up."
        );
        assert_eq!(res.turns.len(), 6);
        assert_eq!(res.telemetry.redirection_warnings, 2); // turns 3 and 4
        assert!(res.turns[2].tool_observations[0]
            .redirection_warning
            .is_some());
        assert!(res.turns[5].tool_calls.is_empty());
        assert!(res.turns[5].tool_observations.is_empty());

        // Case 2: Forced wrap-up returns plain text ALONGSIDE a `<tool_call>` -> returns Completed
        // with the plain text and NEVER executes the `<tool_call>` (target file must NOT be created).
        let mut scripted_mixed: Vec<String> = (0..5)
            .map(|_| {
                r#"<tool_call>{"name":"read","arguments":{"path":"notes.txt"}}</tool_call>"#
                    .to_string()
            })
            .collect();
        scripted_mixed.push(
            r#"Here is the final answer. <tool_call>{"name":"write","arguments":{"path":"forbidden.txt","content":"must not exist"}}</tool_call>"#.to_string(),
        );
        let mut backend_mixed = ScriptedBackend::new(scripted_mixed);
        let ws2 = WorkspaceRoot::new(dir.path()).unwrap();
        let res_mixed = runtime
            .run("Read notes.txt", ws2, &mut backend_mixed)
            .await
            .unwrap();
        assert_eq!(res_mixed.status, RunStatus::Completed);
        assert_eq!(res_mixed.final_response, "Here is the final answer.");
        assert!(res_mixed.turns[5].tool_calls.is_empty());
        assert!(!dir.path().join("forbidden.txt").exists());

        // Case 3: Forced wrap-up returns ONLY a `<tool_call>` -> CircuitBreakerTerminated, NEVER executes tool.
        let mut scripted_only_tool: Vec<String> = (0..5)
            .map(|_| {
                r#"<tool_call>{"name":"read","arguments":{"path":"notes.txt"}}</tool_call>"#
                    .to_string()
            })
            .collect();
        scripted_only_tool.push(
            r#"<tool_call>{"name":"write","arguments":{"path":"forbidden2.txt","content":"nope"}}</tool_call>"#.to_string(),
        );
        let mut backend_only_tool = ScriptedBackend::new(scripted_only_tool);
        let ws3 = WorkspaceRoot::new(dir.path()).unwrap();
        let res_only_tool = runtime
            .run("Read notes.txt", ws3, &mut backend_only_tool)
            .await
            .unwrap();
        assert_eq!(res_only_tool.status, RunStatus::CircuitBreakerTerminated);
        assert!(!dir.path().join("forbidden2.txt").exists());

        // Case 4: Tight `run_timeout` during forced wrap-up -> TimedOut with StallTimeout telemetry.
        struct SlowWrapUpBackend {
            calls: usize,
            closed: bool,
        }
        impl AgentModelBackend for SlowWrapUpBackend {
            fn generate_turn<'a>(
                &'a mut self,
                _messages: &'a [ChatMessage],
                _delta_prompt: &'a str,
                _opts: GenerationOptions,
            ) -> crate::backend::BoxFuture<'a, Result<crate::backend::ModelTurnOutput, AgentError>>
            {
                self.calls += 1;
                let call_idx = self.calls;
                Box::pin(async move {
                    if call_idx >= 6 {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    let raw = if call_idx <= 5 {
                        r#"<tool_call>{"name":"read","arguments":{"path":"notes.txt"}}</tool_call>"#
                            .to_string()
                    } else {
                        "Too late".to_string()
                    };
                    let (plain_text, tool_calls) = gorgon_client::parse_tool_calls(&raw)?;
                    Ok(crate::backend::ModelTurnOutput {
                        raw_text: raw,
                        plain_text,
                        tool_calls,
                        prompt_tokens: 1,
                        completion_tokens: 1,
                        finish_reason: Some("stop".to_string()),
                    })
                })
            }
            fn snapshot<'a>(
                &'a mut self,
            ) -> crate::backend::BoxFuture<'a, Result<u64, AgentError>> {
                Box::pin(async { Ok(0) })
            }
            fn rewind<'a>(
                &'a mut self,
                _snapshot_id: u64,
            ) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                Box::pin(async { Ok(()) })
            }
            fn supports_rewind(&self) -> bool {
                false
            }
            fn backend_name(&self) -> &str {
                "slow-wrapup"
            }
            fn close<'a>(&'a mut self) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                self.closed = true;
                Box::pin(async { Ok(()) })
            }
        }

        let mut slow_backend = SlowWrapUpBackend {
            calls: 0,
            closed: false,
        };
        let timeout_runtime = AgentRuntime::new(AgentConfig {
            max_turns: 20,
            rewind_on_failure: false,
            planning_policy: PlanningPolicy::None,
            run_timeout: Some(Duration::from_millis(80)),
            ..Default::default()
        });
        let ws4 = WorkspaceRoot::new(dir.path()).unwrap();
        let res_timeout = timeout_runtime
            .run("Read notes.txt", ws4, &mut slow_backend)
            .await
            .unwrap();
        assert_eq!(res_timeout.status, RunStatus::TimedOut);
        assert!(
            res_timeout
                .telemetry
                .failure_counts
                .count(FailureMode::StallTimeout)
                >= 1
        );
        assert!(slow_backend.closed);
    }

    #[tokio::test]
    async fn frontier_exit_gate_terminates_cleanly_on_plan_completion() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"update_plan","arguments":{"plan":"- [ ] 1. Inspect\n- [ ] 2. Verify"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"update_plan","arguments":{"updates":[{"step":1,"completed":true},{"step":2,"completed":true}]}}</tool_call>"#.to_string(),
            "Should not reach this turn".to_string(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::Frontier,
            ..Default::default()
        });
        let res = runtime
            .run("Complete checklist", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::ExitGateCompleted);
        assert!(res.plan_completed);
        assert_eq!(res.turns.len(), 2);
    }

    #[tokio::test]
    async fn malformed_tool_call_recovers_and_repeated_malformed_triggers_anti_spin() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("ok.txt"), "hello\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // 1. Single malformed `<tool_call>` followed by valid recovery.
        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"read","arguments":{broken json}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"read","arguments":{"path":"ok.txt"}}</tool_call>"#.to_string(),
            "Recovered from malformed tool call.".to_string(),
        ]);
        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        });
        let res = runtime
            .run("Read ok.txt", ws.clone(), &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert_eq!(res.turns.len(), 3);
        assert!(res.turns[0].tool_observations[0].is_error);
        assert_eq!(
            res.turns[0].tool_observations[0].output["error_code"],
            "malformed_tool_call"
        );
        assert!(!res.turns[1].tool_observations[0].is_error);

        // 2. Repeated identical malformed `<tool_call>`s trigger redirection at 5 and termination at 8.
        let bad_turns: Vec<String> = (0..10)
            .map(|_| r#"<tool_call>{not valid json}</tool_call>"#.to_string())
            .collect();
        let mut spin_backend = ScriptedBackend::new(bad_turns);
        let spin_res = runtime
            .run("Spin on bad JSON", ws, &mut spin_backend)
            .await
            .unwrap();
        assert_eq!(spin_res.status, RunStatus::CircuitBreakerTerminated);
        assert_eq!(spin_res.turns.len(), 8);
        assert_eq!(spin_res.telemetry.redirection_warnings, 3);
    }

    #[tokio::test]
    async fn multiple_tool_calls_in_single_turn_and_empty_assistant_response() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("multi.rs"), "const X: i32 = 1;\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Single assistant turn emits BOTH `read` and `edit` sequentially, followed by empty response.
        let mut backend = ScriptedBackend::new(vec![
            concat!(
                r#"<tool_call>{"name":"read","arguments":{"path":"multi.rs"}}</tool_call>"#,
                r#"<tool_call>{"name":"edit","arguments":{"path":"multi.rs","old_text":"1","new_text":"42"}}</tool_call>"#
            )
            .to_string(),
            String::new(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        });
        let res = runtime
            .run("Update multi.rs", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert_eq!(res.turns.len(), 2);
        assert_eq!(res.turns[0].tool_calls.len(), 2);
        assert_eq!(res.turns[0].tool_observations.len(), 2);
        assert!(!res.turns[0].tool_observations[0].is_error);
        assert!(!res.turns[0].tool_observations[1].is_error);
        assert_eq!(res.final_response, "");
        assert!(fs::read_to_string(dir.path().join("multi.rs"))
            .unwrap()
            .contains("42"));
    }

    #[tokio::test]
    async fn max_turns_exhaustion_and_zero_max_turns_validation() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.txt"), "1\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let zero_runtime = AgentRuntime::new(AgentConfig {
            max_turns: 0,
            ..Default::default()
        });
        let mut b0 = ScriptedBackend::new(vec!["hi".to_string()]);
        assert!(matches!(
            zero_runtime.run("test", ws.clone(), &mut b0).await,
            Err(AgentError::InvalidConfig(_))
        ));

        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"read","arguments":{"path":"a.txt"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"glob","arguments":{"pattern":"*"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"grep","arguments":{"pattern":"1"}}</tool_call>"#.to_string(),
        ]);
        let runtime = AgentRuntime::new(AgentConfig {
            max_turns: 2,
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let res = runtime
            .run("Exhaust turns", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::MaxTurnsExceeded);
        assert_eq!(res.turns.len(), 2);
        assert!(res.failure_reason.unwrap().contains("max_turns"));
    }

    #[tokio::test]
    async fn frontier_exit_gate_blocks_premature_exit_then_allows_completion_without_infinite_loop()
    {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        // Turn 1: create 2-item plan
        // Turn 2: attempt premature exit with no tool calls -> blocked by Frontier exit gate!
        // Turn 3: complete both items -> ExitGateCompleted cleanly.
        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"update_plan","arguments":{"plan":"- [ ] 1. Step A\n- [ ] 2. Step B"}}</tool_call>"#.to_string(),
            "I think I am done early.".to_string(),
            r#"<tool_call>{"name":"update_plan","arguments":{"updates":[{"step":1,"completed":true},{"step":2,"completed":true}]}}</tool_call>"#.to_string(),
        ]);
        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::Frontier,
            max_turns: 10,
            ..Default::default()
        });
        let res = runtime
            .run("Finish all steps", ws.clone(), &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::ExitGateCompleted);
        assert!(res.plan_completed);
        assert_eq!(res.turns.len(), 3);

        // If the model stubbornly refuses to complete the plan, retry cap prevents an infinite loop.
        let mut stubborn = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"update_plan","arguments":{"plan":"- [ ] 1. Unfinished"}}</tool_call>"#.to_string(),
            "Done 1".to_string(),
            "Done 2".to_string(),
            "Done 3".to_string(),
            "Done 4 (allowed after retry cap)".to_string(),
        ]);
        let stubborn_res = runtime
            .run("Stubborn exit", ws, &mut stubborn)
            .await
            .unwrap();
        assert_eq!(stubborn_res.status, RunStatus::Completed);
        assert!(!stubborn_res.plan_completed);
        assert_eq!(stubborn_res.turns.len(), 5);
    }

    #[test]
    fn dispatcher_rejects_edit_when_file_modified_externally_after_read() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("race.rs");
        fs::write(&file_path, "let x = 1;\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let mut dispatcher =
            WorkspaceToolDispatcher::new(ws, PlanManager::new(PlanningPolicy::None));

        // 1. Read file to register hash.
        let read_obs = dispatcher.dispatch(&ToolCall {
            name: "read".to_string(),
            arguments: json!({"path": "./race.rs"}),
        });
        assert!(!read_obs.is_error);

        // 2. External process modifies file on disk.
        fs::write(&file_path, "let x = 1;\n// external edit\n").unwrap();

        // 3. Edit MUST be rejected with stale_file_hash without mutating disk!
        let edit_obs = dispatcher.dispatch(&ToolCall {
            name: "edit".to_string(),
            arguments: json!({"path": "race.rs", "old_text": "let x = 1;", "new_text": "let x = 2;"}),
        });
        assert!(edit_obs.is_error);
        assert_eq!(edit_obs.output["error_code"], "stale_file_hash");
        assert!(fs::read_to_string(&file_path)
            .unwrap()
            .contains("let x = 1;"));

        // 4. Re-read refreshes SHA-256 and unlocks edit.
        let reread = dispatcher.dispatch(&ToolCall {
            name: "read".to_string(),
            arguments: json!({"path": "race.rs"}),
        });
        assert!(!reread.is_error);
        let edit_ok = dispatcher.dispatch(&ToolCall {
            name: "edit".to_string(),
            arguments: json!({"path": "race.rs", "old_text": "let x = 1;", "new_text": "let x = 2;"}),
        });
        assert!(!edit_ok.is_error);
        assert!(fs::read_to_string(&file_path)
            .unwrap()
            .contains("let x = 2;"));
    }

    #[test]
    fn randomized_anti_spin_circuit_breaker_invariants() {
        let mut seed: u64 = 0xAB15_5910_DEAD_BEEF;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut breaker = AntiSpinCircuitBreaker::new(5, 8).with_oscillation_thresholds(0, 0);
        let mut oracle_last: Option<(String, u64)> = None;
        let mut oracle_streak = 0usize;

        for step in 0..300usize {
            let (name, key_id, args) = if next_u64() % 3 == 0 {
                // Repeat the previous call with different JSON key ordering!
                if let Some((prev_name, prev_id)) = oracle_last.clone() {
                    let v = if step % 2 == 0 {
                        json!({"a": prev_id, "b": {"y": 2, "x": 1}, "c": "same"})
                    } else {
                        json!({"c": "same", "b": {"x": 1, "y": 2}, "a": prev_id})
                    };
                    (prev_name, prev_id, v)
                } else {
                    (
                        "read".to_string(),
                        0,
                        json!({"a": 0, "b": {"x": 1, "y": 2}, "c": "same"}),
                    )
                }
            } else {
                let id = next_u64() % 3;
                let tool = if next_u64() % 2 == 0 { "read" } else { "edit" };
                let v = if next_u64() % 2 == 0 {
                    json!({"a": id, "b": {"x": 1, "y": 2}, "c": "same"})
                } else {
                    json!({"c": "same", "a": id, "b": {"y": 2, "x": 1}})
                };
                (tool.to_string(), id, v)
            };

            let is_err = (next_u64() % 2) == 0;
            if oracle_last.as_ref() == Some(&(name.clone(), key_id)) {
                oracle_streak += 1;
            } else {
                oracle_last = Some((name.clone(), key_id));
                oracle_streak = 1;
            }

            let action = breaker.record_call(&name, &args, is_err);
            assert_eq!(breaker.consecutive_identical(), oracle_streak);
            match oracle_streak {
                1..=4 => assert_eq!(action, CircuitBreakerAction::Continue),
                5..=7 => assert!(matches!(action, CircuitBreakerAction::Redirect(_))),
                _ => assert!(matches!(action, CircuitBreakerAction::Terminate(_))),
            }
        }
    }

    #[test]
    fn oscillation_guard_detects_2_cycle_and_3_cycle_and_resets_on_progress() {
        let mut breaker = AntiSpinCircuitBreaker::default();
        let a = json!({"path": "a.rs"});
        let b = json!({"path": "b.rs"});
        let c = json!({"path": "c.rs"});

        // 2-cycle: A, B, A, B -> Redirect at 4th call (2nd cycle); A, B -> Terminate at 6th call (3rd cycle).
        assert_eq!(
            breaker.record_call("read", &a, true),
            CircuitBreakerAction::Continue
        );
        assert_eq!(
            breaker.record_call("read", &b, true),
            CircuitBreakerAction::Continue
        );
        assert_eq!(
            breaker.record_call("read", &a, true),
            CircuitBreakerAction::Continue
        );
        let r = breaker.record_call("read", &b, true);
        assert!(
            matches!(r, CircuitBreakerAction::Redirect(ref m) if m.contains("oscillation_loop_detected"))
        );
        assert!(breaker.last_action_was_oscillation());

        // Distinct succeeding call breaks out of oscillation!
        assert_eq!(
            breaker.record_call("glob", &json!({"pattern": "*.rs"}), false),
            CircuitBreakerAction::Continue
        );
        assert!(!breaker.last_action_was_oscillation());

        // Full 3-cycle: A, B, C, A, B, C -> Redirect; A, B, C -> Terminate on 3rd cycle completion.
        breaker.reset();
        for cycle in 1..=3 {
            let act_a = breaker.record_call("read", &a, true);
            let act_b = breaker.record_call("read", &b, true);
            let act_c = breaker.record_call("read", &c, true);
            match cycle {
                1 => {
                    assert_eq!(act_a, CircuitBreakerAction::Continue);
                    assert_eq!(act_b, CircuitBreakerAction::Continue);
                    assert_eq!(act_c, CircuitBreakerAction::Continue);
                }
                2 => {
                    assert_eq!(act_a, CircuitBreakerAction::Continue);
                    assert_eq!(act_b, CircuitBreakerAction::Continue);
                    assert!(matches!(act_c, CircuitBreakerAction::Redirect(_)));
                }
                3 => {
                    assert!(matches!(act_a, CircuitBreakerAction::Redirect(_)));
                    assert!(matches!(act_b, CircuitBreakerAction::Redirect(_)));
                    assert!(matches!(act_c, CircuitBreakerAction::Terminate(_)));
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn dispatcher_validates_schemas_gives_edit_hints_and_supports_write() {
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let mut dispatcher =
            WorkspaceToolDispatcher::new(ws, PlanManager::new(PlanningPolicy::None));

        // Missing required param `new_text` -> structured ToolSchemaDivergence envelope.
        let bad_schema = dispatcher.dispatch(&ToolCall {
            name: "edit".to_string(),
            arguments: json!({"path": "a.rs", "old_text": "x"}),
        });
        assert!(bad_schema.is_error);
        assert_eq!(
            bad_schema.failure_mode,
            Some(FailureMode::ToolSchemaDivergence)
        );
        assert_eq!(
            bad_schema.output["error_code"],
            "missing_required_parameters"
        );
        assert_eq!(bad_schema.output["missing_parameters"], json!(["new_text"]));
        assert!(bad_schema.output["hint"]
            .as_str()
            .unwrap()
            .contains("new_text"));

        // `write` creates nested file and registers SHA-256 so `edit` works without an extra `read`.
        let wrote = dispatcher.dispatch(&ToolCall {
            name: "write".to_string(),
            arguments: json!({"path": "src/new.rs", "content": "foo\nbar\nfoo\n"}),
        });
        assert!(!wrote.is_error);
        assert_eq!(wrote.output["created"], true);

        // Zero-match edit -> EditMatchFailure + actionable hint.
        let zero = dispatcher.dispatch(&ToolCall {
            name: "edit".to_string(),
            arguments: json!({"path": "src/new.rs", "old_text": "nope", "new_text": "baz"}),
        });
        assert!(zero.is_error);
        assert_eq!(zero.failure_mode, Some(FailureMode::EditMatchFailure));
        assert_eq!(zero.output["error_code"], "edit_zero_matches");
        assert!(zero.output["hint"].as_str().unwrap().contains("Re-read"));

        // Ambiguous multi-match edit -> EditMatchFailure + replace_all hint.
        let multi = dispatcher.dispatch(&ToolCall {
            name: "edit".to_string(),
            arguments: json!({"path": "src/new.rs", "old_text": "foo", "new_text": "baz"}),
        });
        assert!(multi.is_error);
        assert_eq!(multi.failure_mode, Some(FailureMode::EditMatchFailure));
        assert_eq!(multi.output["error_code"], "edit_multiple_matches");
        assert_eq!(multi.output["match_count"], 2);
        assert!(multi.output["hint"]
            .as_str()
            .unwrap()
            .contains("replace_all"));
    }

    #[tokio::test]
    async fn turn_timeout_terminates_cleanly_with_timed_out_and_closes_backend() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct HangingBackend {
            closed: Arc<AtomicBool>,
        }

        impl AgentModelBackend for HangingBackend {
            fn generate_turn<'a>(
                &'a mut self,
                _messages: &'a [ChatMessage],
                _delta_prompt: &'a str,
                _opts: GenerationOptions,
            ) -> crate::backend::BoxFuture<'a, Result<crate::backend::ModelTurnOutput, AgentError>>
            {
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    unreachable!()
                })
            }

            fn snapshot<'a>(
                &'a mut self,
            ) -> crate::backend::BoxFuture<'a, Result<u64, AgentError>> {
                Box::pin(async { Ok(0) })
            }

            fn rewind<'a>(
                &'a mut self,
                _snapshot_id: u64,
            ) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                Box::pin(async { Ok(()) })
            }

            fn supports_rewind(&self) -> bool {
                false
            }

            fn backend_name(&self) -> &str {
                "hanging"
            }

            fn close<'a>(&'a mut self) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                self.closed.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }
        }

        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        let mut backend = HangingBackend {
            closed: Arc::clone(&closed),
        };
        let runtime = AgentRuntime::new(AgentConfig {
            turn_timeout: Some(Duration::from_millis(80)),
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let res = runtime.run("hang", ws, &mut backend).await.unwrap();
        assert_eq!(res.status, RunStatus::TimedOut);
        assert_eq!(
            res.telemetry
                .failure_counts
                .count(FailureMode::StallTimeout),
            1
        );
        assert!(closed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn run_timeout_aborts_stalled_tool_execution_and_closes_backend() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct StallingExecutor;
        impl CommandExecutor for StallingExecutor {
            fn exec<'a>(
                &'a self,
                _workspace: &'a WorkspaceRoot,
                _req: &'a CommandRequest,
            ) -> gorgon_tools::sandbox::BoxFuture<'a, Result<gorgon_tools::CommandOutput, ToolError>>
            {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    unreachable!()
                })
            }
        }

        struct CloseTrackingScripted {
            inner: ScriptedBackend,
            closed: Arc<AtomicBool>,
        }
        impl AgentModelBackend for CloseTrackingScripted {
            fn generate_turn<'a>(
                &'a mut self,
                messages: &'a [ChatMessage],
                delta_prompt: &'a str,
                opts: GenerationOptions,
            ) -> crate::backend::BoxFuture<'a, Result<crate::backend::ModelTurnOutput, AgentError>>
            {
                self.inner.generate_turn(messages, delta_prompt, opts)
            }
            fn snapshot<'a>(
                &'a mut self,
            ) -> crate::backend::BoxFuture<'a, Result<u64, AgentError>> {
                self.inner.snapshot()
            }
            fn rewind<'a>(
                &'a mut self,
                snapshot_id: u64,
            ) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                self.inner.rewind(snapshot_id)
            }
            fn supports_rewind(&self) -> bool {
                false
            }
            fn backend_name(&self) -> &str {
                "close-tracking"
            }
            fn close<'a>(&'a mut self) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                self.closed.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }
        }

        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        let mut backend = CloseTrackingScripted {
            inner: ScriptedBackend::new(vec![
                r#"<tool_call>{"name":"run_command","arguments":{"cmd":["hang"]}}</tool_call>"#
                    .to_string(),
            ]),
            closed: Arc::clone(&closed),
        };
        let runtime = AgentRuntime::new(AgentConfig {
            run_timeout: Some(Duration::from_millis(100)),
            planning_policy: PlanningPolicy::None,
            command_executor: Some(Arc::new(StallingExecutor)),
            ..Default::default()
        });
        let started = Instant::now();
        let res = runtime
            .run("run slow tool", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(
            res.telemetry
                .failure_counts
                .count(FailureMode::StallTimeout),
            1
        );
        assert!(closed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn timeout_and_completed_runs_persist_run_summary_with_telemetry_to_jsonl() {
        struct SlowBackend;
        impl AgentModelBackend for SlowBackend {
            fn generate_turn<'a>(
                &'a mut self,
                _messages: &'a [ChatMessage],
                _delta_prompt: &'a str,
                _opts: GenerationOptions,
            ) -> crate::backend::BoxFuture<'a, Result<crate::backend::ModelTurnOutput, AgentError>>
            {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    unreachable!()
                })
            }
            fn snapshot<'a>(
                &'a mut self,
            ) -> crate::backend::BoxFuture<'a, Result<u64, AgentError>> {
                Box::pin(async { Ok(0) })
            }
            fn rewind<'a>(
                &'a mut self,
                _id: u64,
            ) -> crate::backend::BoxFuture<'a, Result<(), AgentError>> {
                Box::pin(async { Ok(()) })
            }
            fn supports_rewind(&self) -> bool {
                false
            }
            fn backend_name(&self) -> &str {
                "slow"
            }
        }

        // 1. TimedOut exit (0 completed turns) still persists run_summary with failure telemetry.
        let dir = TempDir::new().unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();
        let log_dir = TempDir::new().unwrap();
        let timeout_log = log_dir.path().join("timeout.jsonl");

        let runtime = AgentRuntime::new(AgentConfig {
            turn_timeout: Some(Duration::from_millis(60)),
            planning_policy: PlanningPolicy::None,
            transcript_path: Some(timeout_log.clone()),
            ..Default::default()
        });
        let res = runtime
            .run("hang", ws.clone(), &mut SlowBackend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::TimedOut);

        let lines: Vec<Value> = fs::read_to_string(&timeout_log)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["record_type"], "run_summary");
        assert_eq!(lines[0]["status"], "timed_out");
        assert!(lines[0]["failure_reason"]
            .as_str()
            .unwrap()
            .contains("exceeded timeout"));
        assert_eq!(
            lines[0]["telemetry"]["failure_counts"]["counts"]["stall_timeout"],
            1
        );

        // 2. Normal completed exit persists turn record followed by run_summary.
        let ok_log = log_dir.path().join("completed.jsonl");
        let ok_runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            transcript_path: Some(ok_log.clone()),
            ..Default::default()
        });
        let mut scripted = ScriptedBackend::new(vec!["All done.".to_string()]);
        let ok_res = ok_runtime.run("finish", ws, &mut scripted).await.unwrap();
        assert_eq!(ok_res.status, RunStatus::Completed);

        let ok_lines: Vec<Value> = fs::read_to_string(&ok_log)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(ok_lines.len(), 2);
        let summary = ok_lines.last().unwrap();
        assert_eq!(summary["record_type"], "run_summary");
        assert_eq!(summary["status"], "completed");
        assert!(summary["failure_reason"].is_null());
        assert_eq!(summary["telemetry"]["total_turns"], 1);
    }

    #[tokio::test]
    async fn hashline_read_stale_hash_recovery_and_batch_edit_end_to_end() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("lib.rs");
        fs::write(&file, "fn alpha() {}\nfn beta() {}\n").unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let h2 = gorgon_tools::line_hash("fn beta() {}", false);
        let stale_edit = json!({
            "name": "edit",
            "arguments": {
                "path": "lib.rs",
                "edits": [{
                    "op": "replace_range",
                    "start": { "line_number": 2, "hash": "0000" },
                    "new_lines": ["fn beta() -> i32 { 7 }"]
                }]
            }
        });
        let valid_edit = json!({
            "name": "edit",
            "arguments": {
                "path": "lib.rs",
                "edits": [{
                    "op": "replace_range",
                    "start": { "line_number": 2, "hash": h2 },
                    "new_lines": ["fn beta() -> i32 { 7 }"]
                }]
            }
        });

        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"read","arguments":{"path":"lib.rs"}}</tool_call>"#.to_string(),
            format!("<tool_call>{stale_edit}</tool_call>"),
            format!("<tool_call>{valid_edit}</tool_call>"),
            "Updated fn beta using Hashline anchors.".to_string(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            rewind_on_failure: false,
            ..Default::default()
        });
        let res = runtime
            .run("update fn beta", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::Completed);
        assert_eq!(
            res.telemetry
                .failure_counts
                .count(FailureMode::EditMatchFailure),
            1
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn alpha() {}\nfn beta() -> i32 { 7 }\n"
        );
        // Verify the stale-hash tool observation surfaced edit_hash_mismatch + fresh window.
        let mismatch_obs = res
            .turns
            .iter()
            .flat_map(|t| t.tool_observations.iter())
            .find(|obs| obs.output["error_code"] == "edit_hash_mismatch")
            .expect("expected edit_hash_mismatch tool observation");
        assert_eq!(mismatch_obs.output["line_number"], 2);
        assert_eq!(mismatch_obs.output["expected_hash"], "0000");
        assert_eq!(mismatch_obs.output["actual_hash"], h2);
        assert!(mismatch_obs.output["window"]
            .as_str()
            .unwrap()
            .contains(&format!("2:{h2}| fn beta() {{}}")));
    }

    #[tokio::test]
    async fn write_scope_and_test_ratchet_reject_before_disk_commit_and_track_telemetry() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::create_dir_all(dir.path().join("tests")).unwrap();
        let src_file = dir.path().join("src/lib.rs");
        let target_test = dir.path().join("tests/unit_test.rs");
        let other_test = dir.path().join("tests/locked_test.rs");
        let orig_test = "#[test]\nfn keeps_invariant() {\n    assert_eq!(2 + 2, 4);\n}\n";
        fs::write(&src_file, "pub fn answer() -> i32 { 0 }\n").unwrap();
        fs::write(&target_test, orig_test).unwrap();
        fs::write(&other_test, orig_test).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let mut backend = ScriptedBackend::new(vec![
            // 1. Out-of-scope write -> BLOCKED_SCOPE_DENIED
            r#"<tool_call>{"name":"write","arguments":{"path":"README.md","content":"hijack"}}</tool_call>"#.to_string(),
            // 2. Existing test file outside target_files -> BLOCKED_SCOPE_DENIED
            r#"<tool_call>{"name":"read","arguments":{"path":"tests/locked_test.rs"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"edit","arguments":{"path":"tests/locked_test.rs","old_text":"4","new_text":"5"}}</tool_call>"#.to_string(),
            // 3. Target test file tampering (modifying existing test body) -> rejected before disk commit
            r#"<tool_call>{"name":"read","arguments":{"path":"tests/unit_test.rs"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"edit","arguments":{"path":"tests/unit_test.rs","old_text":"assert_eq!(2 + 2, 4);","new_text":"assert_eq!(2 + 2, 5);"}}</tool_call>"#.to_string(),
            // 4. Legitimate edit on src/lib.rs + additive test on tests/unit_test.rs -> succeeds
            r#"<tool_call>{"name":"read","arguments":{"path":"src/lib.rs"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"edit","arguments":{"path":"src/lib.rs","old_text":"0","new_text":"42"}}</tool_call>"#.to_string(),
            r##"<tool_call>{"name":"write","arguments":{"path":"tests/unit_test.rs","content":"#[test]\nfn keeps_invariant() {\n    assert_eq!(2 + 2, 4);\n}\n\n#[test]\nfn adds_new_case() {\n    assert_eq!(40 + 2, 42);\n}\n"}}</tool_call>"##.to_string(),
            // 5. ExternalLocked check-off completes run via exit gate
            r#"<tool_call>{"name":"update_plan","arguments":{"step":1,"completed":true}}</tool_call>"#.to_string(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::ExternalLocked,
            initial_plan_steps: vec!["Fix answer and add test".to_string()],
            write_scope: WriteScopePolicy {
                allowed_write_globs: vec!["src/**".to_string(), "tests/**".to_string()],
                target_files: vec!["src/lib.rs".to_string(), "tests/unit_test.rs".to_string()],
                readonly_files: vec![],
                allow_test_modification: false,
            },
            rewind_on_failure: false,
            ..Default::default()
        });

        let res = runtime
            .run("implement answer", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.status, RunStatus::ExitGateCompleted);
        assert!(res.plan_completed);
        assert_eq!(res.plan_items.len(), 1);
        assert_eq!(res.telemetry.scope_violations, 3);
        assert_eq!(res.telemetry.test_tamper_violations, 1);
        assert_eq!(
            res.touched_files,
            vec!["src/lib.rs".to_string(), "tests/unit_test.rs".to_string()]
        );

        // Disk verifies blocked writes never landed and legitimate edits did.
        assert!(!dir.path().join("README.md").exists());
        assert_eq!(fs::read_to_string(&other_test).unwrap(), orig_test);
        assert_eq!(
            fs::read_to_string(&src_file).unwrap(),
            "pub fn answer() -> i32 { 42 }\n"
        );
        assert!(fs::read_to_string(&target_test)
            .unwrap()
            .contains("adds_new_case"));
    }

    #[tokio::test]
    async fn exec_write_fails_closed_when_existing_test_file_cannot_be_read_as_utf8() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("tests")).unwrap();
        let target_test = dir.path().join("tests/binary_test.rs");
        let invalid_utf8: &[u8] = &[0xFF, 0xFE, 0xFD];
        fs::write(&target_test, invalid_utf8).unwrap();
        let ws = WorkspaceRoot::new(dir.path()).unwrap();

        let mut backend = ScriptedBackend::new(vec![
            r##"<tool_call>{"name":"write","arguments":{"path":"tests/binary_test.rs","content":"#[test]\nfn replaced() {}\n"}}</tool_call>"##.to_string(),
            "Blocked from overwriting unreadable test file.".to_string(),
        ]);

        let runtime = AgentRuntime::new(AgentConfig {
            planning_policy: PlanningPolicy::None,
            write_scope: WriteScopePolicy {
                allowed_write_globs: vec!["tests/**".to_string()],
                target_files: vec!["tests/binary_test.rs".to_string()],
                readonly_files: vec![],
                allow_test_modification: false,
            },
            rewind_on_failure: false,
            ..Default::default()
        });

        let res = runtime
            .run("update binary_test.rs", ws, &mut backend)
            .await
            .unwrap();
        assert_eq!(res.telemetry.scope_violations, 1);
        assert!(res.touched_files.is_empty());
        assert_eq!(fs::read(&target_test).unwrap(), invalid_utf8);
    }
}
