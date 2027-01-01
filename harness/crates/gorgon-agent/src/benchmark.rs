//! Headless benchmark runner for POC stress validation and MVP coding suites
//! (`swe-bench-lite`, `humaneval`, `refactoring`) with pass@k, token/trajectory/latency
//! aggregation, and JSON/JSONL artifact writers.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gorgon_client::{ChatMessage, ClientError};
use gorgon_tools::{CommandExecutor, WorkspaceRoot};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use crate::backend::{AgentModelBackend, ScriptedBackend};
use crate::compaction::{CompactionConfig, ContextCompactor};
use crate::error::AgentError;
use crate::planning::{PlanManager, PlanningPolicy};
use crate::runtime::{
    agent_tool_descriptors, AgentConfig, AgentRuntime, JsonlTrajectoryLogger, RunStatus,
};
use crate::telemetry::{FailureCounters, FailureMode};
use crate::tts::{CriticScorer, TtsConfig, TtsOrchestrator, TtsTelemetry};

/// Benchmark stage selector (`poc`, `mvp`, or `all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkStage {
    Poc,
    Mvp,
    All,
}

impl BenchmarkStage {
    /// Parses a case-insensitive stage name (`poc`, `mvp`, `all`).
    pub fn parse(raw: &str) -> Result<Self, AgentError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "poc" => Ok(Self::Poc),
            "mvp" => Ok(Self::Mvp),
            "all" => Ok(Self::All),
            other => Err(AgentError::InvalidConfig(format!(
                "unknown benchmark stage `{other}` (expected poc|mvp|all)"
            ))),
        }
    }

    /// Canonical string identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Poc => "poc",
            Self::Mvp => "mvp",
            Self::All => "all",
        }
    }
}

/// Single coding benchmark task executed inside an isolated temporary workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkTask {
    pub task_id: String,
    pub suite: String,
    pub name: String,
    pub instruction: String,
    pub files: BTreeMap<String, String>,
    /// Map of `rel_path -> required substring` verified after agent execution.
    pub expected_contains: BTreeMap<String, String>,
    /// Deterministic scripted turns used when running in `--dry-run` mode.
    #[serde(default)]
    pub scripted_turns: Vec<String>,
}

impl BenchmarkTask {
    /// Populates `workspace_dir` with the task's initial files.
    pub fn setup_workspace(&self, workspace_dir: &Path) -> Result<(), AgentError> {
        fs::create_dir_all(workspace_dir)?;
        for (rel, content) in &self.files {
            let target = workspace_dir.join(rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(target, content)?;
        }
        Ok(())
    }

    /// Verifies that every expected substring is present in its target workspace file.
    pub fn verify_workspace(&self, workspace_dir: &Path) -> (bool, Option<String>) {
        for (rel, needle) in &self.expected_contains {
            let target = workspace_dir.join(rel);
            match fs::read_to_string(&target) {
                Ok(content) => {
                    if !content.contains(needle) {
                        return (
                            false,
                            Some(format!("file `{rel}` did not contain expected `{needle}`")),
                        );
                    }
                }
                Err(err) => {
                    return (
                        false,
                        Some(format!("failed to read `{rel}` for verification: {err}")),
                    );
                }
            }
        }
        (true, None)
    }
}

/// Result of a single POC stress validation check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PocCheckResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
    pub wall_s: f64,
}

/// Execution telemetry and outcome for one MVP benchmark task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskExecutionResult {
    pub task_id: String,
    pub suite: String,
    pub name: String,
    pub success: bool,
    pub status: RunStatus,
    pub reward: f64,
    pub turns: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub generation_wall_s: f64,
    pub tool_wall_s: f64,
    pub total_wall_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    #[serde(default)]
    pub failure_counts: FailureCounters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts: Option<TtsTelemetry>,
}

/// Aggregate summary emitted by [`run_benchmark`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRunSummary {
    pub stage: BenchmarkStage,
    pub backend: String,
    pub poc_checks: Vec<PocCheckResult>,
    pub poc_passed: bool,
    pub tasks: Vec<TaskExecutionResult>,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_at_1: f64,
    pub pass_at_k: f64,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub total_tokens: usize,
    pub mean_turns: f64,
    pub total_wall_s: f64,
    #[serde(default)]
    pub failure_counts: FailureCounters,
}

impl BenchmarkRunSummary {
    /// Returns `true` when all requested POC checks and MVP tasks passed.
    pub fn all_passed(&self) -> bool {
        let poc_ok = self.poc_checks.is_empty() || self.poc_passed;
        let mvp_ok = self.tasks.is_empty() || self.passed_tasks == self.total_tasks;
        poc_ok && mvp_ok
    }

    /// Writes the summary as pretty-printed JSON to `path`.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<(), AgentError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| AgentError::Benchmark(format!("failed to serialize summary: {e}")))?;
        fs::write(path, format!("{body}\n"))?;
        Ok(())
    }
}

/// Unbiased pass@k estimator (`1 - C(n - c, k) / C(n, k)`).
pub fn compute_pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    if n.saturating_sub(c) < k {
        return 1.0;
    }
    let mut prod = 1.0f64;
    for i in 0..k {
        prod *= (n - c - i) as f64 / (n - i) as f64;
    }
    1.0 - prod
}

/// Built-in synthetic MVP coding benchmark tasks spanning `swe-bench-lite`, `humaneval`,
/// and `refactoring`.
pub fn default_mvp_tasks() -> Vec<BenchmarkTask> {
    vec![
        BenchmarkTask {
            task_id: "swe-lite-001".to_string(),
            suite: "swe-bench-lite".to_string(),
            name: "fix_off_by_one_pagination".to_string(),
            instruction: "Fix the off-by-one bug in `paginate.py` so `total_pages` rounds up cleanly.".to_string(),
            files: BTreeMap::from([(
                "paginate.py".to_string(),
                "def total_pages(items: int, page_size: int) -> int:\n    return items // page_size\n".to_string(),
            )]),
            expected_contains: BTreeMap::from([(
                "paginate.py".to_string(),
                "(items + page_size - 1) // page_size".to_string(),
            )]),
            scripted_turns: vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"paginate.py"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"paginate.py","old_text":"return items // page_size","new_text":"return (items + page_size - 1) // page_size"}}</tool_call>"#.to_string(),
                "Fixed off-by-one pagination calculation in paginate.py.".to_string(),
            ],
        },
        BenchmarkTask {
            task_id: "humaneval-001".to_string(),
            suite: "humaneval".to_string(),
            name: "implement_is_palindrome".to_string(),
            instruction: "Implement `is_palindrome(s)` in `strings.py` to return True when `s == s[::-1]`.".to_string(),
            files: BTreeMap::from([(
                "strings.py".to_string(),
                "def is_palindrome(s: str) -> bool:\n    return False\n".to_string(),
            )]),
            expected_contains: BTreeMap::from([(
                "strings.py".to_string(),
                "return s == s[::-1]".to_string(),
            )]),
            scripted_turns: vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"strings.py"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"strings.py","old_text":"return False","new_text":"return s == s[::-1]"}}</tool_call>"#.to_string(),
                "Implemented is_palindrome in strings.py.".to_string(),
            ],
        },
        BenchmarkTask {
            task_id: "refactor-001".to_string(),
            suite: "refactoring".to_string(),
            name: "rename_legacy_helper".to_string(),
            instruction: "Refactor `compute_sum` to `sum_values` in `calc.py`.".to_string(),
            files: BTreeMap::from([(
                "calc.py".to_string(),
                "def compute_sum(xs):\n    return sum(xs)\n\nRESULT = compute_sum([1, 2, 3])\n".to_string(),
            )]),
            expected_contains: BTreeMap::from([(
                "calc.py".to_string(),
                "def sum_values(xs):".to_string(),
            )]),
            scripted_turns: vec![
                r#"<tool_call>{"name":"read","arguments":{"path":"calc.py"}}</tool_call>"#.to_string(),
                r#"<tool_call>{"name":"edit","arguments":{"path":"calc.py","old_text":"compute_sum","new_text":"sum_values","replace_all":true}}</tool_call>"#.to_string(),
                "Refactored compute_sum to sum_values across calc.py.".to_string(),
            ],
        },
    ]
}

/// Runs the 5 deterministic POC stress validation checks (anti-spin, compaction, read-before-write
/// safety gate, capability-adaptive planning, and zero-live-LSP boundary).
pub async fn run_poc_stress_checks() -> Result<Vec<PocCheckResult>, AgentError> {
    let mut results = Vec::new();

    // 1. Anti-spin circuit breaker (5-repeat redirection, 8-repeat early termination)
    {
        let start = Instant::now();
        let dir = TempDir::new()?;
        fs::write(dir.path().join("spin.py"), "x = 1\n")?;
        let ws = WorkspaceRoot::new(dir.path())?;
        let repeated: Vec<String> = (0..10)
            .map(|_| {
                r#"<tool_call>{"name":"edit","arguments":{"path":"spin.py","old_text":"x","new_text":"y"}}</tool_call>"#.to_string()
            })
            .collect();
        let mut backend = ScriptedBackend::new(repeated);
        let runtime = AgentRuntime::new(AgentConfig {
            max_turns: 20,
            rewind_on_failure: false,
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let run = runtime.run("Trigger anti-spin", ws, &mut backend).await?;
        let passed = run.status == RunStatus::CircuitBreakerTerminated
            && run.turns.len() == 6
            && run.telemetry.redirection_warnings >= 2;
        results.push(PocCheckResult {
            name: "anti_spin_circuit_breaker".to_string(),
            passed,
            detail: format!(
                "status={:?}, turns={}, redirections={}",
                run.status,
                run.turns.len(),
                run.telemetry.redirection_warnings
            ),
            wall_s: start.elapsed().as_secs_f64(),
        });
    }

    // 2. Staged context compaction (soft elision + hard summarization + protected window)
    {
        let start = Instant::now();
        let mut msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "System prompt".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Task prompt".to_string(),
            },
        ];
        for i in 0..4 {
            msgs.push(ChatMessage {
                role: "assistant".to_string(),
                content: format!(
                    r#"<tool_call>{{"name":"read","arguments":{{"path":"f{i}.rs"}}}}</tool_call>"#
                ),
            });
            msgs.push(ChatMessage {
                role: "user".to_string(),
                content: format!("<tool_response>\n{}\n</tool_response>", "z".repeat(400)),
            });
        }
        let compactor = ContextCompactor::new(CompactionConfig {
            max_context_tokens: 300,
            soft_threshold: 0.60,
            hard_threshold: 0.85,
            protect_recent_turns: 2,
            elision_char_threshold: 100,
            summary_role: "user".to_string(),
        });
        let (out, report) = compactor.compact_with_report(&msgs);
        let passed = report.compacted
            && report.elision_applied
            && report.elided_observations >= 1
            && out[0] == msgs[0]
            && out[1] == msgs[1]
            && out[out.len() - 4..] == msgs[msgs.len() - 4..];
        results.push(PocCheckResult {
            name: "staged_context_compaction".to_string(),
            passed,
            detail: format!(
                "initial_tokens={}, final_tokens={}, elided_obs={}, summarized_turns={}",
                report.initial_tokens,
                report.final_tokens,
                report.elided_observations,
                report.summarized_turns
            ),
            wall_s: start.elapsed().as_secs_f64(),
        });
    }

    // 3. Read-before-write safety gate
    {
        let start = Instant::now();
        let dir = TempDir::new()?;
        fs::write(dir.path().join("safe.py"), "v = 1\n")?;
        let ws = WorkspaceRoot::new(dir.path())?;
        let mut backend = ScriptedBackend::new(vec![
            r#"<tool_call>{"name":"edit","arguments":{"path":"safe.py","old_text":"v = 1","new_text":"v = 2"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"read","arguments":{"path":"safe.py"}}</tool_call>"#.to_string(),
            r#"<tool_call>{"name":"edit","arguments":{"path":"safe.py","old_text":"v = 1","new_text":"v = 2"}}</tool_call>"#.to_string(),
            "Updated safe.py safely.".to_string(),
        ]);
        let runtime = AgentRuntime::new(AgentConfig {
            rewind_on_failure: false,
            planning_policy: PlanningPolicy::None,
            ..Default::default()
        });
        let run = runtime.run("Safely edit safe.py", ws, &mut backend).await?;
        let first_failed = run
            .turns
            .first()
            .and_then(|t| t.tool_observations.first())
            .map(|o| o.is_error)
            .unwrap_or(false);
        let final_content = fs::read_to_string(dir.path().join("safe.py"))?;
        let passed =
            first_failed && run.status == RunStatus::Completed && final_content.contains("v = 2");
        results.push(PocCheckResult {
            name: "read_before_write_safety_gate".to_string(),
            passed,
            detail: format!(
                "first_blind_edit_rejected={first_failed}, final_status={:?}",
                run.status
            ),
            wall_s: start.elapsed().as_secs_f64(),
        });
    }

    // 4. Capability-adaptive planning & frontier exit gate
    {
        let start = Instant::now();
        let mut mgr = PlanManager::new(PlanningPolicy::Frontier);
        mgr.set_plan_markdown("- [ ] 1. Inspect\n- [ ] 2. Patch");
        let _ = mgr.update_step(1, true)?;
        let _ = mgr.update_step(2, true)?;
        let passed = mgr.is_complete() && mgr.should_exit_gate_terminate();
        results.push(PocCheckResult {
            name: "capability_adaptive_planning".to_string(),
            passed,
            detail: format!(
                "completed={}/{}, exit_gate_ready={}",
                mgr.completed_count(),
                mgr.total_count(),
                mgr.should_exit_gate_terminate()
            ),
            wall_s: start.elapsed().as_secs_f64(),
        });
    }

    // 5. Zero live LSP boundary
    {
        let start = Instant::now();
        let forbidden = [
            "lsp",
            "tsserver",
            "tsc",
            "diagnostic",
            "vocabtrie",
            "completionmasker",
        ];
        let tools = agent_tool_descriptors();
        let passed = tools.iter().all(|t| {
            let n = t.name.to_ascii_lowercase();
            let d = t.description.to_ascii_lowercase();
            forbidden.iter().all(|f| !n.contains(f) && !d.contains(f))
        });
        results.push(PocCheckResult {
            name: "zero_live_lsp_boundary".to_string(),
            passed,
            detail: format!("registered_tools={}", tools.len()),
            wall_s: start.elapsed().as_secs_f64(),
        });
    }

    Ok(results)
}

/// Options controlling [`run_benchmark`].
#[derive(Clone)]
pub struct BenchmarkOptions {
    pub stage: BenchmarkStage,
    pub suites: Vec<String>,
    pub limit: Option<usize>,
    pub output_path: Option<PathBuf>,
    pub transcript_path: Option<PathBuf>,
    pub max_turns: usize,
    pub planning_policy: PlanningPolicy,
    pub turn_timeout: Option<Duration>,
    pub tool_timeout: Option<Duration>,
    pub run_timeout: Option<Duration>,
    pub command_executor: Option<Arc<dyn CommandExecutor>>,
    /// Optional custom task list replacing [`default_mvp_tasks`] when executing MVP trials.
    pub custom_tasks: Option<Vec<BenchmarkTask>>,
    /// Optional `S*` test-time scaling configuration (`candidates > 1` enables parallel `S*`).
    pub tts_config: Option<TtsConfig>,
    /// Optional `MODEL-11` auxiliary critic scorer for `S*` tie-breaking.
    pub tts_critic: Option<Arc<dyn CriticScorer>>,
}

impl fmt::Debug for BenchmarkOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BenchmarkOptions")
            .field("stage", &self.stage)
            .field("suites", &self.suites)
            .field("limit", &self.limit)
            .field("output_path", &self.output_path)
            .field("transcript_path", &self.transcript_path)
            .field("max_turns", &self.max_turns)
            .field("planning_policy", &self.planning_policy)
            .field("turn_timeout", &self.turn_timeout)
            .field("tool_timeout", &self.tool_timeout)
            .field("run_timeout", &self.run_timeout)
            .field("has_command_executor", &self.command_executor.is_some())
            .field(
                "custom_tasks_len",
                &self.custom_tasks.as_ref().map(Vec::len),
            )
            .field("tts_config", &self.tts_config)
            .field("has_tts_critic", &self.tts_critic.is_some())
            .finish()
    }
}

impl Default for BenchmarkOptions {
    fn default() -> Self {
        Self {
            stage: BenchmarkStage::All,
            suites: Vec::new(),
            limit: None,
            output_path: None,
            transcript_path: None,
            max_turns: 20,
            planning_policy: PlanningPolicy::None,
            turn_timeout: None,
            tool_timeout: None,
            run_timeout: None,
            command_executor: None,
            custom_tasks: None,
            tts_config: None,
            tts_critic: None,
        }
    }
}

/// Executes the requested benchmark stage (`poc`, `mvp`, or `all`) using `backend_factory`
/// to instantiate a fresh [`AgentModelBackend`] per MVP task.
pub async fn run_benchmark<F>(
    options: &BenchmarkOptions,
    mut backend_factory: F,
) -> Result<BenchmarkRunSummary, AgentError>
where
    F: FnMut(&BenchmarkTask) -> Result<Box<dyn AgentModelBackend>, AgentError>,
{
    let start = Instant::now();
    let mut poc_checks = Vec::new();
    let mut tasks_out = Vec::new();
    let mut backend_label = "scripted".to_string();

    if matches!(options.stage, BenchmarkStage::Poc | BenchmarkStage::All) {
        poc_checks = run_poc_stress_checks().await?;
    }

    let logger = match &options.transcript_path {
        Some(path) => Some(JsonlTrajectoryLogger::new(path)?),
        None => None,
    };

    if options.max_turns == 0 {
        return Err(AgentError::InvalidConfig(
            "benchmark max_turns must be >= 1".to_string(),
        ));
    }

    if let Some(tts_cfg) = &options.tts_config {
        tts_cfg.validate()?;
    }

    if matches!(options.stage, BenchmarkStage::Mvp | BenchmarkStage::All) {
        let all_tasks = options
            .custom_tasks
            .clone()
            .unwrap_or_else(default_mvp_tasks);
        if !options.suites.is_empty() {
            for requested in &options.suites {
                let exists = all_tasks
                    .iter()
                    .any(|t| t.suite.eq_ignore_ascii_case(requested.trim()));
                if !exists {
                    return Err(AgentError::InvalidConfig(format!(
                        "unknown benchmark suite `{requested}` (expected one of: swe-bench-lite, humaneval, refactoring)"
                    )));
                }
            }
        }
        let mut selected: Vec<BenchmarkTask> = all_tasks
            .into_iter()
            .filter(|t| {
                options.suites.is_empty()
                    || options
                        .suites
                        .iter()
                        .any(|s| s.trim().eq_ignore_ascii_case(&t.suite))
            })
            .collect();
        if let Some(lim) = options.limit {
            selected.truncate(lim);
        }

        let agent_cfg = AgentConfig {
            max_turns: options.max_turns,
            planning_policy: options.planning_policy,
            rewind_on_failure: false,
            turn_timeout: options.turn_timeout,
            tool_timeout: options.tool_timeout,
            run_timeout: options.run_timeout,
            command_executor: options.command_executor.clone(),
            ..Default::default()
        };
        let runtime = AgentRuntime::new(agent_cfg.clone());

        let active_tts_cfg = options.tts_config.as_ref().filter(|cfg| cfg.candidates > 1);

        for task in &selected {
            let task_start = Instant::now();
            let dir = TempDir::new()?;
            task.setup_workspace(dir.path())?;
            let ws = WorkspaceRoot::new(dir.path())?;

            let res = if let Some(tts_cfg) = active_tts_cfg {
                let total_pool = tts_cfg.candidates + tts_cfg.max_distinguishing_tests;
                let mut pool: VecDeque<Box<dyn AgentModelBackend>> =
                    VecDeque::with_capacity(total_pool);
                let mut factory_err: Option<AgentError> = None;
                for _ in 0..total_pool {
                    match backend_factory(task) {
                        Ok(b) => {
                            if pool.is_empty() {
                                backend_label = b.backend_name().to_string();
                            }
                            pool.push_back(b);
                        }
                        Err(err) => {
                            factory_err = Some(err);
                            break;
                        }
                    }
                }
                if let Some(err) = factory_err {
                    for mut b in pool {
                        let _ = b.close().await;
                    }
                    let mut failure_counts = FailureCounters::new();
                    failure_counts.record(FailureMode::BackendHttpError);
                    TaskExecutionResult {
                        task_id: task.task_id.clone(),
                        suite: task.suite.clone(),
                        name: task.name.clone(),
                        success: false,
                        status: RunStatus::MaxTurnsExceeded,
                        reward: 0.0,
                        turns: 0,
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        total_tokens: 0,
                        generation_wall_s: 0.0,
                        tool_wall_s: 0.0,
                        total_wall_s: task_start.elapsed().as_secs_f64(),
                        failure_reason: Some(err.to_string()),
                        failure_counts,
                        tts: None,
                    }
                } else {
                    let mut task_tts_cfg = tts_cfg.clone();
                    // Keep benchmark JSONL transcript strictly in TaskExecutionResult schema.
                    task_tts_cfg.transcript_path = None;
                    let orchestrator = TtsOrchestrator::new(
                        agent_cfg.clone(),
                        task_tts_cfg,
                        options.command_executor.clone(),
                        options.tts_critic.clone(),
                    )?;
                    let pool = Mutex::new(pool);
                    let tts_res = orchestrator
                        .run_parallel(&task.instruction, ws, |_idx| {
                            let mut guard = pool.lock().map_err(|_| {
                                AgentError::Benchmark("TTS backend pool lock poisoned".to_string())
                            })?;
                            guard.pop_front().ok_or_else(|| {
                                AgentError::Benchmark("TTS backend pool exhausted".to_string())
                            })
                        })
                        .await;
                    let remaining: Vec<Box<dyn AgentModelBackend>> = pool
                        .into_inner()
                        .map(|q| q.into_iter().collect())
                        .unwrap_or_default();
                    for mut unused in remaining {
                        let _ = unused.close().await;
                    }
                    match tts_res {
                        Ok(res) => {
                            let run = res.selected_run;
                            let telemetry = res.telemetry;
                            let (verified, verify_err) = task.verify_workspace(dir.path());
                            let success = verified
                                && matches!(
                                    run.status,
                                    RunStatus::Completed | RunStatus::ExitGateCompleted
                                );
                            TaskExecutionResult {
                                task_id: task.task_id.clone(),
                                suite: task.suite.clone(),
                                name: task.name.clone(),
                                success,
                                status: run.status,
                                reward: if success { 1.0 } else { 0.0 },
                                turns: run.telemetry.total_turns,
                                prompt_tokens: telemetry.total_prompt_tokens,
                                completion_tokens: telemetry.total_completion_tokens,
                                total_tokens: telemetry.total_tokens,
                                generation_wall_s: run.telemetry.total_generation_wall_s,
                                tool_wall_s: run.telemetry.total_tool_wall_s,
                                total_wall_s: task_start.elapsed().as_secs_f64(),
                                failure_reason: verify_err.or(run.failure_reason),
                                failure_counts: run.telemetry.failure_counts,
                                tts: Some(telemetry),
                            }
                        }
                        Err(err) => {
                            let mut failure_counts = FailureCounters::new();
                            let (status, mode) = match &err {
                                AgentError::Client(
                                    ClientError::StreamTimeout(_)
                                    | ClientError::ConnectTimeout(_)
                                    | ClientError::RequestTimeout(_),
                                ) => (RunStatus::TimedOut, FailureMode::StreamTimeout),
                                _ => (RunStatus::MaxTurnsExceeded, FailureMode::BackendHttpError),
                            };
                            failure_counts.record(mode);
                            TaskExecutionResult {
                                task_id: task.task_id.clone(),
                                suite: task.suite.clone(),
                                name: task.name.clone(),
                                success: false,
                                status,
                                reward: 0.0,
                                turns: 0,
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                total_tokens: 0,
                                generation_wall_s: 0.0,
                                tool_wall_s: 0.0,
                                total_wall_s: task_start.elapsed().as_secs_f64(),
                                failure_reason: Some(err.to_string()),
                                failure_counts,
                                tts: None,
                            }
                        }
                    }
                }
            } else {
                match backend_factory(task) {
                    Ok(mut backend) => {
                        backend_label = backend.backend_name().to_string();
                        let run_res = runtime.run(&task.instruction, ws, backend.as_mut()).await;
                        let _ = backend.close().await;
                        match run_res {
                            Ok(run) => {
                                let (verified, verify_err) = task.verify_workspace(dir.path());
                                let success = verified
                                    && matches!(
                                        run.status,
                                        RunStatus::Completed | RunStatus::ExitGateCompleted
                                    );
                                TaskExecutionResult {
                                    task_id: task.task_id.clone(),
                                    suite: task.suite.clone(),
                                    name: task.name.clone(),
                                    success,
                                    status: run.status,
                                    reward: if success { 1.0 } else { 0.0 },
                                    turns: run.telemetry.total_turns,
                                    prompt_tokens: run.telemetry.total_prompt_tokens,
                                    completion_tokens: run.telemetry.total_completion_tokens,
                                    total_tokens: run.telemetry.total_tokens,
                                    generation_wall_s: run.telemetry.total_generation_wall_s,
                                    tool_wall_s: run.telemetry.total_tool_wall_s,
                                    total_wall_s: task_start.elapsed().as_secs_f64(),
                                    failure_reason: verify_err.or(run.failure_reason),
                                    failure_counts: run.telemetry.failure_counts,
                                    tts: None,
                                }
                            }
                            Err(err) => {
                                let mut failure_counts = FailureCounters::new();
                                let (status, mode) = match &err {
                                    AgentError::Client(
                                        ClientError::StreamTimeout(_)
                                        | ClientError::ConnectTimeout(_)
                                        | ClientError::RequestTimeout(_),
                                    ) => (RunStatus::TimedOut, FailureMode::StreamTimeout),
                                    _ => {
                                        (RunStatus::MaxTurnsExceeded, FailureMode::BackendHttpError)
                                    }
                                };
                                failure_counts.record(mode);
                                TaskExecutionResult {
                                    task_id: task.task_id.clone(),
                                    suite: task.suite.clone(),
                                    name: task.name.clone(),
                                    success: false,
                                    status,
                                    reward: 0.0,
                                    turns: 0,
                                    prompt_tokens: 0,
                                    completion_tokens: 0,
                                    total_tokens: 0,
                                    generation_wall_s: 0.0,
                                    tool_wall_s: 0.0,
                                    total_wall_s: task_start.elapsed().as_secs_f64(),
                                    failure_reason: Some(err.to_string()),
                                    failure_counts,
                                    tts: None,
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let mut failure_counts = FailureCounters::new();
                        failure_counts.record(FailureMode::BackendHttpError);
                        TaskExecutionResult {
                            task_id: task.task_id.clone(),
                            suite: task.suite.clone(),
                            name: task.name.clone(),
                            success: false,
                            status: RunStatus::MaxTurnsExceeded,
                            reward: 0.0,
                            turns: 0,
                            prompt_tokens: 0,
                            completion_tokens: 0,
                            total_tokens: 0,
                            generation_wall_s: 0.0,
                            tool_wall_s: 0.0,
                            total_wall_s: task_start.elapsed().as_secs_f64(),
                            failure_reason: Some(err.to_string()),
                            failure_counts,
                            tts: None,
                        }
                    }
                }
            };
            if let Some(log) = &logger {
                log.log_record(&res)?;
            }
            tasks_out.push(res);
        }
    }

    let poc_passed = poc_checks.iter().all(|c| c.passed);
    let total_tasks = tasks_out.len();
    let passed_tasks = tasks_out.iter().filter(|t| t.success).count();
    let total_prompt_tokens: usize = tasks_out.iter().map(|t| t.prompt_tokens).sum();
    let total_completion_tokens: usize = tasks_out.iter().map(|t| t.completion_tokens).sum();
    let total_tokens: usize = tasks_out.iter().map(|t| t.total_tokens).sum();
    let total_turns: usize = tasks_out.iter().map(|t| t.turns).sum();
    let mut aggregate_failures = FailureCounters::new();
    for task_res in &tasks_out {
        aggregate_failures.merge(&task_res.failure_counts);
    }
    let mean_turns = if total_tasks > 0 {
        total_turns as f64 / total_tasks as f64
    } else {
        0.0
    };

    let pass_at_1 = compute_pass_at_k(total_tasks, passed_tasks, 1);
    let summary = BenchmarkRunSummary {
        stage: options.stage,
        backend: backend_label,
        poc_checks,
        poc_passed,
        tasks: tasks_out,
        total_tasks,
        passed_tasks,
        pass_at_1,
        // Single-sample-per-task runs (samples_per_task = 1) have pass@k == pass@1.
        pass_at_k: pass_at_1,
        total_prompt_tokens,
        total_completion_tokens,
        total_tokens,
        mean_turns,
        total_wall_s: start.elapsed().as_secs_f64(),
        failure_counts: aggregate_failures,
    };

    if let Some(path) = &options.output_path {
        summary.write_json(path)?;
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_at_k_estimator_matches_edge_cases() {
        assert_eq!(compute_pass_at_k(0, 0, 1), 0.0);
        assert_eq!(compute_pass_at_k(5, 5, 1), 1.0);
        assert_eq!(compute_pass_at_k(5, 0, 1), 0.0);
        assert!((compute_pass_at_k(4, 2, 1) - 0.5).abs() < 1e-9);
    }

    #[tokio::test]
    async fn dry_run_benchmark_all_passes_and_writes_json_and_jsonl() {
        let out_dir = TempDir::new().unwrap();
        let json_path = out_dir.path().join("summary.json");
        let jsonl_path = out_dir.path().join("transcript.jsonl");

        let opts = BenchmarkOptions {
            stage: BenchmarkStage::All,
            output_path: Some(json_path.clone()),
            transcript_path: Some(jsonl_path.clone()),
            ..Default::default()
        };

        let summary = run_benchmark(&opts, |task| {
            Ok(Box::new(ScriptedBackend::new(task.scripted_turns.clone())))
        })
        .await
        .unwrap();

        assert!(summary.all_passed());
        assert!(summary.poc_passed);
        assert_eq!(summary.poc_checks.len(), 5);
        assert_eq!(summary.total_tasks, 3);
        assert_eq!(summary.passed_tasks, 3);
        assert_eq!(summary.pass_at_1, 1.0);

        let json_raw = fs::read_to_string(&json_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(parsed["passed_tasks"], 3);

        let jsonl_raw = fs::read_to_string(&jsonl_path).unwrap();
        assert_eq!(jsonl_raw.lines().count(), 3);
    }

    #[tokio::test]
    async fn single_sample_benchmark_sets_pass_at_k_equal_to_pass_at_1() {
        let opts = BenchmarkOptions {
            stage: BenchmarkStage::Mvp,
            limit: Some(2),
            ..Default::default()
        };

        let mut task_idx = 0usize;
        let summary = run_benchmark(&opts, |task| {
            let idx = task_idx;
            task_idx += 1;
            if idx == 0 {
                Ok(Box::new(ScriptedBackend::new(task.scripted_turns.clone())))
            } else {
                // Intentionally leave workspace unmodified so task 2 fails verification.
                Ok(Box::new(ScriptedBackend::new(vec![
                    "Skipping edits.".to_string()
                ])))
            }
        })
        .await
        .unwrap();

        assert_eq!(summary.total_tasks, 2);
        assert_eq!(summary.passed_tasks, 1);
        assert!((summary.pass_at_1 - 0.5).abs() < 1e-9);
        assert_eq!(summary.pass_at_k, summary.pass_at_1);
        assert!(summary.tasks.iter().all(|t| t.tts.is_none()));
    }

    #[tokio::test]
    async fn benchmark_with_tts_candidates_runs_parallel_and_records_telemetry() {
        let opts = BenchmarkOptions {
            stage: BenchmarkStage::Mvp,
            limit: Some(1),
            tts_config: Some(TtsConfig {
                candidates: 4,
                max_debug_rounds: 0,
                ..Default::default()
            }),
            ..Default::default()
        };

        let summary = run_benchmark(&opts, |task| {
            Ok(Box::new(ScriptedBackend::new(task.scripted_turns.clone())))
        })
        .await
        .unwrap();

        assert_eq!(summary.total_tasks, 1);
        assert_eq!(summary.passed_tasks, 1);
        let tts = summary.tasks[0]
            .tts
            .as_ref()
            .expect("expected TtsTelemetry on N=4 benchmark task");
        assert_eq!(tts.candidate_count, 4);
        assert_eq!(tts.candidates_executed, 4);
        assert_eq!(summary.tasks[0].total_tokens, tts.total_tokens);
    }

    #[tokio::test]
    async fn benchmark_rejects_invalid_tts_config_before_running_tasks() {
        let opts = BenchmarkOptions {
            stage: BenchmarkStage::Mvp,
            limit: Some(1),
            tts_config: Some(TtsConfig {
                candidates: 0,
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut factory_calls = 0usize;
        let err = run_benchmark(&opts, |task| {
            factory_calls += 1;
            Ok(Box::new(ScriptedBackend::new(task.scripted_turns.clone())))
        })
        .await
        .unwrap_err();
        assert!(matches!(err, AgentError::InvalidConfig(_)));
        assert_eq!(factory_calls, 0);
    }
}
