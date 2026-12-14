//! Autonomous multi-turn ReAct coding-agent loop, anti-spin circuit breaker,
//! native workspace tool dispatcher, turn-boundary rewind-on-failure, and JSONL trajectory logging.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gorgon_client::{ChatMessage, RewindTree, ToolCall};
use gorgon_tools::{
    edit_file, glob_files, grep_files, native_tool_descriptors, read_file, EditRequest,
    GlobRequest, GrepRequest, ReadRequest, ToolDescriptor, WorkspaceRoot,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backend::{AgentModelBackend, GenerationOptions};
use crate::compaction::{
    CompactionConfig, CompactionReport, ContextCompactor, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
use crate::error::AgentError;
use crate::planning::{PlanManager, PlanningPolicy};
use crate::safety::{resolve_contained_existing, FileReadRegistry};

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

/// Returns the complete list of tool descriptors registered by `gorgon-agent`.
///
/// Includes `gorgon-tools` native workspace tools (`read`, `edit`, `glob`, `grep`) plus
/// `update_plan`, and strictly excludes all live LSP tools.
pub fn agent_tool_descriptors() -> Vec<ToolDescriptor> {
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
    tools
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

/// Action returned by [`AntiSpinCircuitBreaker::record_call`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitBreakerAction {
    /// Normal execution continues.
    Continue,
    /// Inject a corrective redirection warning into the observation.
    Redirect(String),
    /// Terminate the loop immediately with a dedicated failure reason.
    Terminate(String),
}

/// Monitors consecutive identical tool calls and failures to prevent infinite spin loops.
#[derive(Debug, Clone)]
pub struct AntiSpinCircuitBreaker {
    pub redirection_threshold: usize,
    pub termination_threshold: usize,
    last_call: Option<Vec<u8>>,
    consecutive_identical: usize,
    consecutive_identical_failures: usize,
}

impl Default for AntiSpinCircuitBreaker {
    fn default() -> Self {
        Self::new(DEFAULT_REDIRECTION_THRESHOLD, DEFAULT_TERMINATION_THRESHOLD)
    }
}

impl AntiSpinCircuitBreaker {
    /// Creates a circuit breaker with the given redirection and termination thresholds.
    pub fn new(redirection_threshold: usize, termination_threshold: usize) -> Self {
        let redir = redirection_threshold.max(1);
        let term = termination_threshold.max(redir + 1);
        Self {
            redirection_threshold: redir,
            termination_threshold: term,
            last_call: None,
            consecutive_identical: 0,
            consecutive_identical_failures: 0,
        }
    }

    /// Records a tool call and its failure status, returning the required breaker action.
    pub fn record_call(
        &mut self,
        name: &str,
        arguments: &Value,
        is_error: bool,
    ) -> CircuitBreakerAction {
        let sig = canonical_call_bytes(name, arguments);
        if self.last_call.as_deref() == Some(sig.as_slice()) {
            self.consecutive_identical += 1;
            if is_error {
                self.consecutive_identical_failures += 1;
            } else {
                self.consecutive_identical_failures = 0;
            }
        } else {
            self.last_call = Some(sig);
            self.consecutive_identical = 1;
            self.consecutive_identical_failures = usize::from(is_error);
        }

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

    /// Returns the current consecutive identical call count.
    pub fn consecutive_identical(&self) -> usize {
        self.consecutive_identical
    }

    /// Resets circuit breaker counters.
    pub fn reset(&mut self) {
        self.last_call = None;
        self.consecutive_identical = 0;
        self.consecutive_identical_failures = 0;
    }
}

/// Configuration for [`AgentRuntime`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub max_turns: usize,
    pub max_gen_tokens: usize,
    pub temperature: Option<f64>,
    pub redirection_threshold: usize,
    pub termination_threshold: usize,
    pub rewind_on_failure: bool,
    pub max_rewinds: usize,
    pub system_prompt: String,
    pub planning_policy: PlanningPolicy,
    pub model_name: Option<String>,
    pub model_size_b: Option<f64>,
    pub compaction: CompactionConfig,
    pub transcript_path: Option<PathBuf>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_turns: DEFAULT_MAX_TURNS,
            max_gen_tokens: DEFAULT_MAX_GEN_TOKENS,
            temperature: Some(0.0),
            redirection_threshold: DEFAULT_REDIRECTION_THRESHOLD,
            termination_threshold: DEFAULT_TERMINATION_THRESHOLD,
            rewind_on_failure: true,
            max_rewinds: 2,
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            planning_policy: PlanningPolicy::Adaptive,
            model_name: None,
            model_size_b: None,
            compaction: CompactionConfig::default(),
            transcript_path: None,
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
}

/// Terminal status of an [`AgentRuntime::run`] execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Completed,
    ExitGateCompleted,
    CircuitBreakerTerminated,
    MaxTurnsExceeded,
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

/// Native workspace tool dispatcher enforcing `WorkspaceRoot` containment and SHA-256 read-before-write.
#[derive(Debug)]
pub struct WorkspaceToolDispatcher {
    workspace: WorkspaceRoot,
    read_registry: FileReadRegistry,
    plan_manager: PlanManager,
}

impl WorkspaceToolDispatcher {
    /// Creates a new dispatcher rooted at `workspace`.
    pub fn new(workspace: WorkspaceRoot, plan_manager: PlanManager) -> Self {
        Self {
            workspace,
            read_registry: FileReadRegistry::new(),
            plan_manager,
        }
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

    /// Dispatches one parsed [`ToolCall`] and returns a [`ToolObservation`].
    pub fn dispatch(&mut self, call: &ToolCall) -> ToolObservation {
        let start = Instant::now();
        let (output, is_error) = match call.name.as_str() {
            "read" => self.exec_read(&call.arguments),
            "edit" => self.exec_edit(&call.arguments),
            "glob" => self.exec_glob(&call.arguments),
            "grep" => self.exec_grep(&call.arguments),
            "update_plan" => {
                let val = self.plan_manager.execute_update_plan(&call.arguments);
                let err = val
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                (val, err)
            }
            unknown => (
                json!({
                    "is_error": true,
                    "error": format!("unknown tool `{unknown}` (live LSP tools are intentionally excluded)")
                }),
                true,
            ),
        };

        ToolObservation {
            name: call.name.clone(),
            output,
            is_error,
            wall_s: start.elapsed().as_secs_f64(),
            redirection_warning: None,
        }
    }

    fn exec_read(&mut self, args: &Value) -> (Value, bool) {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `path`" }),
                true,
            );
        };
        let (resolved, rel) = match resolve_contained_existing(&self.workspace, path) {
            Ok(pair) => pair,
            Err(err) => {
                return (json!({ "is_error": true, "error": err.to_string() }), true);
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
                )
            }
            Err(err) => (json!({ "is_error": true, "error": err.to_string() }), true),
        }
    }

    fn exec_edit(&mut self, args: &Value) -> (Value, bool) {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `path`" }),
                true,
            );
        };
        let Some(old_text) = args.get("old_text").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `old_text`" }),
                true,
            );
        };
        let Some(new_text) = args.get("new_text").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `new_text`" }),
                true,
            );
        };
        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let (resolved, rel) = match resolve_contained_existing(&self.workspace, path) {
            Ok(pair) => pair,
            Err(err) => {
                return (json!({ "is_error": true, "error": err.to_string() }), true);
            }
        };

        if let Err(err) = self.read_registry.require_read_before_write(&rel) {
            return (
                json!({
                    "is_error": true,
                    "error_code": "read_before_write_required",
                    "error": err.to_string()
                }),
                true,
            );
        }

        let current_bytes = match fs::read(&resolved) {
            Ok(bytes) => bytes,
            Err(err) => {
                return (
                    json!({ "is_error": true, "error": format!("failed to read `{rel}` before edit: {err}") }),
                    true,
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
                    "error": err.to_string()
                }),
                true,
            );
        }

        let req = EditRequest {
            path: rel.clone(),
            old_text: old_text.to_string(),
            new_text: new_text.to_string(),
            replace_all,
        };
        match edit_file(&self.workspace, &req) {
            Ok(res) => {
                let new_hash = if let Ok(updated_bytes) = fs::read(&resolved) {
                    self.read_registry
                        .register_write(&rel, &updated_bytes)
                        .sha256
                } else {
                    String::new()
                };
                let mut val = serde_json::to_value(res).unwrap_or_else(|_| json!({}));
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("sha256".to_string(), json!(new_hash));
                }
                (val, false)
            }
            Err(err) => (json!({ "is_error": true, "error": err.to_string() }), true),
        }
    }

    fn exec_glob(&self, args: &Value) -> (Value, bool) {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `pattern`" }),
                true,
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
            ),
            Err(err) => (json!({ "is_error": true, "error": err.to_string() }), true),
        }
    }

    fn exec_grep(&self, args: &Value) -> (Value, bool) {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return (
                json!({ "is_error": true, "error": "missing required string argument `pattern`" }),
                true,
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
            ),
            Err(err) => (json!({ "is_error": true, "error": err.to_string() }), true),
        }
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
        let mut plan_manager = PlanManager::new(self.config.planning_policy);
        plan_manager.model_name = self.config.model_name.clone();
        plan_manager.model_size_b = self.config.model_size_b;
        let include_plan_slot = plan_manager.effective_policy() != PlanningPolicy::None;

        let mut dispatcher = WorkspaceToolDispatcher::new(workspace, plan_manager);
        let mut breaker = AntiSpinCircuitBreaker::new(
            self.config.redirection_threshold,
            self.config.termination_threshold,
        );
        let mut rewind_tree: RewindTree<TurnCheckpoint> =
            RewindTree::new(self.config.max_turns.max(4))?;

        let logger = match &self.config.transcript_path {
            Some(path) => Some(JsonlTrajectoryLogger::new(path)?),
            None => None,
        };

        let tools_json = serde_json::to_string(&agent_tool_descriptors()).unwrap_or_default();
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
                    Err(err) => return Err(err),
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

            // 4. Generate model turn (with graceful recovery on malformed `<tool_call>` syntax)
            let gen_start = Instant::now();
            let model_out = match backend
                .generate_turn(
                    &conditioned,
                    &pending_delta,
                    GenerationOptions {
                        max_new_tokens: self.config.max_gen_tokens,
                        temperature: self.config.temperature,
                    },
                )
                .await
            {
                Ok(out) => out,
                Err(AgentError::Client(gorgon_client::ClientError::ToolCallParse(parse_err))) => {
                    let gen_wall_s = gen_start.elapsed().as_secs_f64();
                    telemetry.total_generation_wall_s += gen_wall_s;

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
                            obs.redirection_warning = Some(warning);
                        }
                        CircuitBreakerAction::Terminate(reason) => {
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
                                backend.rewind(sid).await?;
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
                Err(err) => return Err(err),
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
            let mut had_tool_error = false;

            for call in &model_out.tool_calls {
                let mut obs = dispatcher.dispatch(call);
                if obs.is_error {
                    had_tool_error = true;
                }
                match breaker.record_call(&call.name, &call.arguments, obs.is_error) {
                    CircuitBreakerAction::Continue => {}
                    CircuitBreakerAction::Redirect(warning) => {
                        telemetry.redirection_warnings += 1;
                        obs.redirection_warning = Some(warning);
                    }
                    CircuitBreakerAction::Terminate(reason) => {
                        terminated_reason = Some(reason);
                    }
                }
                observations.push(obs);
                if terminated_reason.is_some() {
                    break;
                }
            }
            let tool_wall_s = tool_start.elapsed().as_secs_f64();
            telemetry.total_tool_wall_s += tool_wall_s;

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
                && had_tool_error
                && self.config.rewind_on_failure
                && telemetry.rewind_count < self.config.max_rewinds
                && backend.supports_rewind()
            {
                if let Ok(cp) = rewind_tree.rewind(tree_node_id) {
                    let saved_snap = cp.backend_snapshot_id;
                    let saved_len = cp.message_len;
                    if let Some(sid) = saved_snap {
                        backend.rewind(sid).await?;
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

        Ok(AgentRunResult {
            status,
            final_response,
            failure_reason,
            turns,
            telemetry,
            compaction_reports,
            plan_completed: dispatcher.plan_manager().is_complete(),
            rewind_snapshot_ids,
        })
    }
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
        assert_eq!(res.turns.len(), 8);
        assert_eq!(res.telemetry.redirection_warnings, 3); // turns 5, 6, 7
        assert!(res.failure_reason.unwrap().contains("anti-spin"));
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

        let mut breaker = AntiSpinCircuitBreaker::new(5, 8);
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
}
