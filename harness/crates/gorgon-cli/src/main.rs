//! Cross-platform `gorgon` CLI binary (`run`, `repl`, `benchmark`).

use std::collections::BTreeSet;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode};
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use gorgon_agent::{
    parse_plan_markdown, run_benchmark, AgentConfig, AgentError, AgentModelBackend, AgentRunResult,
    AgentRuntime, BenchmarkOptions, BenchmarkStage, CriticScorer, ExploreConfig, ExploreMode,
    HttpCriticScorer, OpenAiBackend, PlanItem, PlanningPolicy, ReasoningEffort, RunStatus,
    ScriptedBackend, StatefulBackend, TtsConfig, TtsOrchestrator, TtsTelemetry, WriteScopePolicy,
};
use gorgon_client::ClientTimeouts;
use gorgon_tools::{
    CommandExecutor, CommandRequest, LocalProcessCommandExecutor, WorkspaceRoot,
    DEFAULT_COMMAND_TIMEOUT,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Parser)]
#[command(
    name = "gorgon",
    version,
    about = "Gorgon cross-platform Rust coding-agent harness CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Args, Clone)]
struct BackendArgs {
    /// Stateful Gorgon model server base URL (e.g. http://127.0.0.1:8080).
    #[arg(long, conflicts_with_all = ["openai_url", "serve_url"])]
    server: Option<String>,

    /// Stateless OpenAI-compatible base URL (fallback mode).
    #[arg(long, conflicts_with_all = ["server", "serve_url"])]
    openai_url: Option<String>,

    /// Local `gorgon-serve` base URL (OpenAI `/v1/chat/completions` + prefix cache).
    #[arg(long, conflicts_with_all = ["server", "openai_url"])]
    serve_url: Option<String>,

    /// Model name used with --openai-url / --serve-url (or for adaptive planning policy resolution).
    #[arg(long, default_value = "gorgon-local")]
    model: String,

    /// Optional API key for --openai-url / --serve-url (falls back to OPENAI_API_KEY env var).
    #[arg(long)]
    api_key: Option<String>,

    /// Maximum rewind snapshot depth.
    #[arg(long, default_value_t = 16)]
    rewind_depth: usize,

    /// Optional per-turn generation wall-clock timeout in seconds.
    #[arg(long)]
    turn_timeout_secs: Option<u64>,

    /// Optional overall per-run wall-clock timeout in seconds.
    #[arg(long)]
    run_timeout_secs: Option<u64>,

    /// Optional SSE stream-idle timeout in seconds.
    #[arg(long)]
    stream_idle_timeout_secs: Option<u64>,
}

impl BackendArgs {
    fn client_timeouts(&self) -> Result<ClientTimeouts, AgentError> {
        let mut t = ClientTimeouts::default();
        if let Some(secs) = self.stream_idle_timeout_secs {
            if secs == 0 {
                return Err(AgentError::InvalidConfig(
                    "--stream-idle-timeout-secs must be >= 1".to_string(),
                ));
            }
            t.stream_idle = Duration::from_secs(secs);
        }
        Ok(t)
    }

    fn turn_timeout(&self) -> Result<Option<Duration>, AgentError> {
        match self.turn_timeout_secs {
            Some(0) => Err(AgentError::InvalidConfig(
                "--turn-timeout-secs must be >= 1".to_string(),
            )),
            Some(s) => Ok(Some(Duration::from_secs(s))),
            None => Ok(None),
        }
    }

    fn run_timeout(&self) -> Result<Option<Duration>, AgentError> {
        match self.run_timeout_secs {
            Some(0) => Err(AgentError::InvalidConfig(
                "--run-timeout-secs must be >= 1".to_string(),
            )),
            Some(s) => Ok(Some(Duration::from_secs(s))),
            None => Ok(None),
        }
    }

    fn is_openai_mode(&self) -> bool {
        self.openai_url.is_some() || self.serve_url.is_some()
    }
}

#[derive(Debug, Args, Clone)]
struct TtsArgs {
    /// Number of `S*` parallel candidates (1 = disabled / single-shot default; 4..=8 recommended).
    #[arg(long, default_value_t = 1)]
    tts_candidates: usize,

    /// Maximum bounded compiler/test-guided iterative debugging rounds per `S*` candidate (0..=3).
    #[arg(long, default_value_t = 2)]
    tts_debug_rounds: usize,

    /// Hard per-task wall-clock timeout in seconds for `S*` test-time scaling.
    #[arg(long, default_value_t = 300)]
    tts_timeout_secs: u64,

    /// Optional public verification command executed inside each `S*` candidate sandbox (whitespace-separated argv).
    #[arg(long)]
    tts_test_cmd: Option<String>,

    /// Optional `MODEL-11` auxiliary critic endpoint URL (`SERVE-6`, falls back gracefully if unavailable).
    #[arg(long)]
    tts_critic_url: Option<String>,

    /// Enable adaptive `N=1 -> N=N` escalation (run Candidate 0 first, escalate only on failure).
    #[arg(long, default_value_t = false)]
    tts_adaptive: bool,
}

const MAX_VERIFY_STDERR_TAIL_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
enum VerifyCmd {
    Argv(Vec<String>),
    ShellString(String),
}

fn split_shell_tokens(input: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum QuoteState {
        None,
        Single,
        Double,
    }

    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote = QuoteState::None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            QuoteState::Single => {
                if ch == '\'' {
                    quote = QuoteState::None;
                } else {
                    current.push(ch);
                }
            }
            QuoteState::Double => {
                if ch == '"' {
                    quote = QuoteState::None;
                } else if ch == '\\' {
                    if let Some(&next) = chars.peek() {
                        if matches!(next, '"' | '\\' | '$' | '`') {
                            chars.next();
                            current.push(next);
                        } else {
                            current.push('\\');
                        }
                    } else {
                        current.push('\\');
                    }
                } else {
                    current.push(ch);
                }
            }
            QuoteState::None => {
                if ch.is_whitespace() {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                } else if ch == '\'' {
                    quote = QuoteState::Single;
                    in_token = true;
                } else if ch == '"' {
                    quote = QuoteState::Double;
                    in_token = true;
                } else if ch == '\\' {
                    if let Some(next) = chars.next() {
                        current.push(next);
                    } else {
                        current.push('\\');
                    }
                    in_token = true;
                } else {
                    current.push(ch);
                    in_token = true;
                }
            }
        }
    }

    if in_token {
        tokens.push(current);
    }

    tokens
}

impl VerifyCmd {
    fn to_argv(&self) -> Vec<String> {
        match self {
            Self::Argv(v) => v.clone(),
            Self::ShellString(s) => split_shell_tokens(s),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct StepSpec {
    #[serde(default)]
    goal: String,
    #[serde(default)]
    steps: Vec<String>,
    #[serde(default)]
    target_files: Vec<String>,
    #[serde(default)]
    readonly_files: Vec<String>,
    #[serde(default)]
    invariants: Vec<String>,
    #[serde(default)]
    verify_cmd: Option<VerifyCmd>,
    #[serde(default)]
    max_turns: Option<usize>,
    #[serde(default)]
    allow_test_modification: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum StepTerminalStatus {
    Done,
    BlockedTestFail,
    BlockedScopeDenied,
    BlockedSpecMismatch,
    MaxTurns,
    Timeout,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PlanProgress {
    completed: usize,
    total: usize,
    items: Vec<PlanItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StepResultEnvelope {
    status: StepTerminalStatus,
    plan_progress: PlanProgress,
    touched_files: Vec<String>,
    git_diff: String,
    verify_exit_code: Option<i32>,
    verify_stderr_tail: String,
    final_response: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tts: Option<TtsTelemetry>,
}

fn load_step_file(path: &Path) -> Result<StepSpec, AgentError> {
    let raw = fs::read_to_string(path).map_err(|err| {
        AgentError::InvalidConfig(format!(
            "failed to read --step-file `{}`: {err}",
            path.display()
        ))
    })?;
    serde_json::from_str::<StepSpec>(&raw).map_err(|err| {
        AgentError::InvalidConfig(format!(
            "failed to parse --step-file `{}` as JSON: {err}",
            path.display()
        ))
    })
}

fn load_plan_file(path: &Path) -> Result<Vec<String>, AgentError> {
    let raw = fs::read_to_string(path).map_err(|err| {
        AgentError::InvalidConfig(format!(
            "failed to read --plan-file `{}`: {err}",
            path.display()
        ))
    })?;
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        if let Ok(steps) = serde_json::from_str::<Vec<String>>(&raw) {
            return Ok(steps);
        }
        let spec: StepSpec = serde_json::from_str(&raw).map_err(|err| {
            AgentError::InvalidConfig(format!(
                "failed to parse JSON --plan-file `{}`: {err}",
                path.display()
            ))
        })?;
        return Ok(spec.steps);
    }
    let items = parse_plan_markdown(&raw);
    Ok(items.into_iter().map(|i| i.description).collect())
}

fn render_step_prompt(prompt_arg: Option<&str>, spec: &StepSpec) -> Result<String, AgentError> {
    let goal = if !spec.goal.trim().is_empty() {
        spec.goal.trim()
    } else if let Some(p) = prompt_arg.filter(|s| !s.trim().is_empty()) {
        p.trim()
    } else {
        return Err(AgentError::InvalidConfig(
            "a task goal must be supplied via --prompt or --step-file `goal`".to_string(),
        ));
    };

    let mut sections = vec![goal.to_string()];
    if !spec.invariants.is_empty() {
        let mut block = String::from("Invariants (MUST preserve):");
        for inv in &spec.invariants {
            block.push_str(&format!("\n- {inv}"));
        }
        sections.push(block);
    }
    if !spec.target_files.is_empty() {
        sections.push(format!(
            "Target writable files: {}",
            spec.target_files.join(", ")
        ));
    }
    if !spec.readonly_files.is_empty() {
        sections.push(format!(
            "Read-only files (do NOT modify): {}",
            spec.readonly_files.join(", ")
        ));
    }
    Ok(sections.join("\n\n"))
}

fn tail_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_string()
}

fn capture_git_diff(workspace_root: &Path, touched_files: &[String]) -> String {
    let mut diff = match ProcessCommand::new("git")
        .args(["diff"])
        .current_dir(workspace_root)
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        _ => return String::new(),
    };

    if touched_files.is_empty() {
        return diff;
    }

    let untracked: BTreeSet<String> = match ProcessCommand::new("git")
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(workspace_root)
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
        _ => return diff,
    };

    let null_device = if cfg!(windows) { "NUL" } else { "/dev/null" };
    for rel in touched_files {
        let norm = rel.replace('\\', "/");
        if !untracked.contains(&norm) || !workspace_root.join(&norm).is_file() {
            continue;
        }
        if let Ok(out) = ProcessCommand::new("git")
            .args(["diff", "--no-index", "--", null_device, &norm])
            .current_dir(workspace_root)
            .output()
        {
            if matches!(out.status.code(), Some(0 | 1)) && !out.stdout.is_empty() {
                if !diff.is_empty() && !diff.ends_with('\n') {
                    diff.push('\n');
                }
                diff.push_str(&String::from_utf8_lossy(&out.stdout));
            }
        }
    }

    diff
}

fn classify_step_status(
    run: &AgentRunResult,
    verify_exit_code: Option<i32>,
    has_external_plan: bool,
) -> StepTerminalStatus {
    if run.status == RunStatus::TimedOut {
        return StepTerminalStatus::Timeout;
    }
    if run.status == RunStatus::MaxTurnsExceeded {
        return StepTerminalStatus::MaxTurns;
    }
    if run.telemetry.scope_violations > 0
        && (run.status == RunStatus::CircuitBreakerTerminated || !run.plan_completed)
    {
        return StepTerminalStatus::BlockedScopeDenied;
    }
    if verify_exit_code.is_some_and(|code| code != 0) {
        return StepTerminalStatus::BlockedTestFail;
    }
    if run.status == RunStatus::CircuitBreakerTerminated
        || (has_external_plan && !run.plan_items.is_empty() && !run.plan_completed)
    {
        return StepTerminalStatus::BlockedSpecMismatch;
    }
    StepTerminalStatus::Done
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Execute a single autonomous coding task against a workspace.
    Run {
        /// Task prompt to solve (optional when --step-file supplies `goal`).
        #[arg(long, required_unless_present = "step_file")]
        prompt: Option<String>,

        /// Optional JSON step specification file (`goal`, `steps`, `target_files`, `readonly_files`,
        /// `invariants`, `verify_cmd`, `max_turns`, `allow_test_modification`).
        #[arg(long, conflicts_with = "plan_file")]
        step_file: Option<PathBuf>,

        /// Optional markdown or JSON plan file to pre-seed an `external_locked` checklist.
        #[arg(long, conflicts_with = "step_file")]
        plan_file: Option<PathBuf>,

        /// Emit a machine-readable JSON terminal envelope (`status`, `plan_progress`,
        /// `touched_files`, `git_diff`, `verify_exit_code`, `verify_stderr_tail`).
        #[arg(long, default_value_t = false)]
        json_result: bool,

        /// Workspace directory path.
        #[arg(long, default_value = ".")]
        workspace: PathBuf,

        #[command(flatten)]
        backend: BackendArgs,

        /// Maximum ReAct turns.
        #[arg(long, default_value_t = 20)]
        max_turns: usize,

        /// Planning policy: adaptive | sub_frontier | frontier | external_locked | none.
        #[arg(long, default_value = "adaptive")]
        planning: String,

        /// Reasoning effort forwarded to `gorgon-serve`: none | low | medium | high | xhigh.
        #[arg(long)]
        effort: Option<String>,

        /// Optional JSONL trajectory transcript output path.
        #[arg(long)]
        transcript: Option<PathBuf>,

        /// Disable automatic turn-boundary rewind on tool failure.
        #[arg(long, default_value_t = false)]
        no_rewind: bool,

        /// Explicitly enable the opt-in code-graph `explore` read tool.
        #[arg(long, default_value_t = false, conflicts_with = "no_explore")]
        explore: bool,

        /// Explicitly disable the opt-in code-graph `explore` read tool.
        #[arg(long, default_value_t = false, conflicts_with = "explore")]
        no_explore: bool,

        #[command(flatten)]
        tts: TtsArgs,
    },

    /// Start an interactive REPL session against a workspace.
    Repl {
        /// Workspace directory path.
        #[arg(long, default_value = ".")]
        workspace: PathBuf,

        #[command(flatten)]
        backend: BackendArgs,

        /// Maximum ReAct turns per prompt.
        #[arg(long, default_value_t = 20)]
        max_turns: usize,

        /// Planning policy: adaptive | sub_frontier | frontier | none.
        #[arg(long, default_value = "adaptive")]
        planning: String,

        /// Reasoning effort forwarded to `gorgon-serve`: none | low | medium | high | xhigh.
        #[arg(long)]
        effort: Option<String>,

        /// Explicitly enable the opt-in code-graph `explore` read tool.
        #[arg(long, default_value_t = false, conflicts_with = "no_explore")]
        explore: bool,

        /// Explicitly disable the opt-in code-graph `explore` read tool.
        #[arg(long, default_value_t = false, conflicts_with = "explore")]
        no_explore: bool,
    },

    /// Run headless POC stress validation and/or MVP coding benchmark suites.
    Benchmark {
        /// Stage to run: poc | mvp | all.
        #[arg(long, default_value = "all")]
        stage: String,

        /// Comma-separated MVP suites (swe-bench-lite,humaneval,refactoring).
        #[arg(long, value_delimiter = ',')]
        suite: Vec<String>,

        /// Optional cap on number of MVP tasks executed.
        #[arg(long)]
        limit: Option<usize>,

        #[command(flatten)]
        backend: BackendArgs,

        /// Write JSON benchmark summary to this path.
        #[arg(long)]
        output: Option<PathBuf>,

        /// Write JSONL per-task transcript records to this path.
        #[arg(long)]
        transcript: Option<PathBuf>,

        /// Run deterministically offline with built-in scripted task turns.
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Maximum ReAct turns per benchmark task.
        #[arg(long, default_value_t = 20)]
        max_turns: usize,

        #[command(flatten)]
        tts: TtsArgs,
    },
}

fn resolve_explore_mode(explore: bool, no_explore: bool) -> ExploreMode {
    if explore {
        ExploreMode::Enabled
    } else if no_explore {
        ExploreMode::Disabled
    } else {
        ExploreMode::Auto
    }
}

fn parse_effort_arg(raw: Option<&str>) -> Result<Option<ReasoningEffort>, AgentError> {
    match raw {
        None => Ok(None),
        Some(s) => ReasoningEffort::parse(s).map(Some).ok_or_else(|| {
            AgentError::InvalidConfig(format!(
                "invalid --effort '{s}': expected one of none, low, medium, high, xhigh"
            ))
        }),
    }
}

fn build_backend(args: &BackendArgs) -> Result<Box<dyn AgentModelBackend>, AgentError> {
    let timeouts = args.client_timeouts()?;
    if let Some(url) = &args.server {
        return Ok(Box::new(StatefulBackend::with_timeouts(
            url,
            args.rewind_depth,
            timeouts,
        )?));
    }
    if let Some(url) = args.serve_url.as_ref().or(args.openai_url.as_ref()) {
        let key = args
            .api_key
            .clone()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok());
        return Ok(Box::new(OpenAiBackend::with_timeouts(
            url,
            &args.model,
            key,
            args.rewind_depth,
            timeouts,
        )?));
    }
    Ok(Box::new(StatefulBackend::with_timeouts(
        "http://127.0.0.1:8080",
        args.rewind_depth,
        timeouts,
    )?))
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli).await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

async fn run_cli(cli: Cli) -> Result<ExitCode, AgentError> {
    match cli.command {
        Commands::Run {
            prompt,
            step_file,
            plan_file,
            json_result,
            workspace,
            backend,
            max_turns,
            planning,
            effort,
            transcript,
            no_rewind,
            explore,
            no_explore,
            tts,
        } => {
            let step_spec = match &step_file {
                Some(path) => Some(load_step_file(path)?),
                None => None,
            };
            let external_plan_steps = if let Some(spec) = &step_spec {
                spec.steps.clone()
            } else if let Some(path) = &plan_file {
                load_plan_file(path)?
            } else {
                Vec::new()
            };
            let has_external_plan = step_spec.is_some() || plan_file.is_some();

            let effective_max_turns = step_spec
                .as_ref()
                .and_then(|s| s.max_turns)
                .unwrap_or(max_turns);
            if effective_max_turns == 0 {
                return Err(AgentError::InvalidConfig(
                    "--max-turns must be >= 1".to_string(),
                ));
            }

            let effective_prompt = if let Some(spec) = &step_spec {
                render_step_prompt(prompt.as_deref(), spec)?
            } else {
                prompt.ok_or_else(|| {
                    AgentError::InvalidConfig(
                        "--prompt is required unless --step-file is provided".to_string(),
                    )
                })?
            };

            let ws = WorkspaceRoot::new(&workspace)?;
            let policy = if has_external_plan {
                PlanningPolicy::ExternalLocked
            } else {
                PlanningPolicy::parse(&planning)?
            };
            let reasoning_effort = parse_effort_arg(effort.as_deref())?;
            let turn_timeout = backend.turn_timeout()?;
            let run_timeout = backend.run_timeout()?;

            let write_scope = match &step_spec {
                Some(spec) => WriteScopePolicy {
                    allowed_write_globs: Vec::new(),
                    target_files: spec.target_files.clone(),
                    readonly_files: spec.readonly_files.clone(),
                    allow_test_modification: spec.allow_test_modification,
                },
                None => WriteScopePolicy::default(),
            };

            let verify_cmd: Vec<String> = step_spec
                .as_ref()
                .and_then(|s| s.verify_cmd.as_ref())
                .map(VerifyCmd::to_argv)
                .unwrap_or_default();

            let mut public_test_cmd: Vec<String> = tts
                .tts_test_cmd
                .as_deref()
                .map(split_shell_tokens)
                .unwrap_or_default();
            if public_test_cmd.is_empty() && !verify_cmd.is_empty() {
                public_test_cmd = verify_cmd.clone();
            }

            let tts_config = TtsConfig {
                candidates: tts.tts_candidates,
                max_debug_rounds: tts.tts_debug_rounds,
                per_task_timeout: Duration::from_secs(tts.tts_timeout_secs),
                public_test_cmd,
                transcript_path: if tts.tts_candidates > 1 {
                    transcript.clone()
                } else {
                    None
                },
                adaptive_escalate: tts.tts_adaptive,
                ..Default::default()
            };
            tts_config.validate()?;

            let critic: Option<Arc<dyn CriticScorer>> = match &tts.tts_critic_url {
                Some(url) => Some(Arc::new(HttpCriticScorer::new(
                    url,
                    tts_config.critic_timeout,
                )?)),
                None => None,
            };

            let agent_cfg = AgentConfig {
                max_turns: effective_max_turns,
                planning_policy: policy,
                initial_plan_steps: external_plan_steps,
                write_scope,
                reasoning_effort,
                model_name: Some(backend.model.clone()),
                transcript_path: if tts.tts_candidates == 1 {
                    transcript
                } else {
                    None
                },
                rewind_on_failure: !no_rewind,
                turn_timeout,
                run_timeout,
                explore: ExploreConfig {
                    mode: resolve_explore_mode(explore, no_explore),
                    ..Default::default()
                },
                ..Default::default()
            };

            let (result, tts_telemetry, applied_files) = if tts_config.candidates > 1 {
                let orchestrator = TtsOrchestrator::new(
                    agent_cfg,
                    tts_config,
                    Some(Arc::new(LocalProcessCommandExecutor::new())),
                    critic,
                )?;
                let tts_res = if backend.is_openai_mode() {
                    let backend_cfg = backend.clone();
                    orchestrator
                        .run_parallel(&effective_prompt, ws.clone(), move |_idx| {
                            build_backend(&backend_cfg)
                        })
                        .await?
                } else {
                    let mut model_backend = build_backend(&backend)?;
                    let r = orchestrator
                        .run_stateful(&effective_prompt, ws.clone(), model_backend.as_mut())
                        .await;
                    let _ = model_backend.close().await;
                    r?
                };
                (
                    tts_res.selected_run,
                    Some(tts_res.telemetry),
                    tts_res.applied_files,
                )
            } else {
                let mut model_backend = build_backend(&backend)?;
                let runtime = AgentRuntime::new(agent_cfg);
                let run_res = runtime
                    .run(&effective_prompt, ws.clone(), model_backend.as_mut())
                    .await;
                let _ = model_backend.close().await;
                (run_res?, None, Vec::new())
            };

            let (verify_exit_code, verify_stderr_tail) = if !verify_cmd.is_empty() {
                let exec = LocalProcessCommandExecutor::new();
                let req = CommandRequest::new(verify_cmd).with_timeout(DEFAULT_COMMAND_TIMEOUT);
                match exec.exec(&ws, &req).await {
                    Ok(out) => (
                        Some(i32::try_from(out.exit_code).unwrap_or(1)),
                        tail_utf8(&out.stderr, MAX_VERIFY_STDERR_TAIL_BYTES),
                    ),
                    Err(err) => (
                        Some(1i32),
                        tail_utf8(&err.to_string(), MAX_VERIFY_STDERR_TAIL_BYTES),
                    ),
                }
            } else {
                (None, String::new())
            };

            if json_result {
                let mut touched: BTreeSet<String> = result.touched_files.iter().cloned().collect();
                touched.extend(applied_files);
                let completed = result.plan_items.iter().filter(|i| i.completed).count();
                let total = result.plan_items.len();
                let step_status =
                    classify_step_status(&result, verify_exit_code, has_external_plan);
                let touched_files: Vec<String> = touched.into_iter().collect();
                let git_diff = capture_git_diff(ws.root(), &touched_files);
                let envelope = StepResultEnvelope {
                    status: step_status,
                    plan_progress: PlanProgress {
                        completed,
                        total,
                        items: result.plan_items.clone(),
                    },
                    touched_files,
                    git_diff,
                    verify_exit_code,
                    verify_stderr_tail,
                    final_response: result.final_response.clone(),
                    tts: tts_telemetry,
                };
                let rendered = serde_json::to_string_pretty(&envelope).map_err(|err| {
                    AgentError::InvalidConfig(format!("failed to serialize JSON result: {err}"))
                })?;
                println!("{rendered}");
                return Ok(if step_status == StepTerminalStatus::Done {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(2)
                });
            }

            println!("{}", result.final_response);

            if verify_exit_code.is_some_and(|code| code != 0) {
                eprintln!(
                    "verification command failed (exit_code={}): {}",
                    verify_exit_code.unwrap_or(1),
                    verify_stderr_tail
                );
                return Ok(ExitCode::from(2));
            }

            match result.status {
                RunStatus::Completed | RunStatus::ExitGateCompleted => Ok(ExitCode::SUCCESS),
                RunStatus::CircuitBreakerTerminated
                | RunStatus::MaxTurnsExceeded
                | RunStatus::TimedOut => {
                    if let Some(reason) = result.failure_reason {
                        eprintln!("run did not complete: {reason}");
                    }
                    Ok(ExitCode::from(2))
                }
            }
        }

        Commands::Repl {
            workspace,
            backend,
            max_turns,
            planning,
            effort,
            explore,
            no_explore,
        } => {
            if max_turns == 0 {
                return Err(AgentError::InvalidConfig(
                    "--max-turns must be >= 1".to_string(),
                ));
            }
            let ws = WorkspaceRoot::new(&workspace)?;
            let policy = PlanningPolicy::parse(&planning)?;
            let reasoning_effort = parse_effort_arg(effort.as_deref())?;
            let turn_timeout = backend.turn_timeout()?;
            let run_timeout = backend.run_timeout()?;
            let mut model_backend = build_backend(&backend)?;
            let mut runtime = AgentRuntime::new(AgentConfig {
                max_turns,
                planning_policy: policy,
                reasoning_effort,
                model_name: Some(backend.model.clone()),
                turn_timeout,
                run_timeout,
                explore: ExploreConfig {
                    mode: resolve_explore_mode(explore, no_explore),
                    ..Default::default()
                },
                ..Default::default()
            });

            let stdin = io::stdin();
            let mut stdout = io::stdout();
            writeln!(
                stdout,
                "Gorgon interactive REPL (backend={}, effort={}, type '/effort <level>' or 'exit')",
                model_backend.backend_name(),
                runtime
                    .config()
                    .reasoning_effort
                    .map_or("default", ReasoningEffort::as_str)
            )?;
            let mut repl_err: Option<AgentError> = None;
            for line in stdin.lock().lines() {
                let prompt = match line {
                    Ok(p) => p,
                    Err(err) => {
                        repl_err = Some(err.into());
                        break;
                    }
                };
                let trimmed = prompt.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if matches!(trimmed, "exit" | "quit" | ":q") {
                    break;
                }
                if let Some(rest) = trimmed.strip_prefix("/effort") {
                    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                        let arg = rest.trim();
                        let msg = if arg.is_empty() {
                            format!(
                                "reasoning_effort = {}",
                                runtime
                                    .config()
                                    .reasoning_effort
                                    .map_or("default", ReasoningEffort::as_str)
                            )
                        } else if arg.eq_ignore_ascii_case("default") {
                            runtime.set_reasoning_effort(None);
                            "reasoning_effort set to default".to_string()
                        } else if let Some(level) = ReasoningEffort::parse(arg) {
                            runtime.set_reasoning_effort(Some(level));
                            format!("reasoning_effort set to {}", level.as_str())
                        } else {
                            format!(
                                "invalid effort '{arg}': expected one of none, low, medium, high, xhigh, default"
                            )
                        };
                        if let Err(err) = writeln!(stdout, "{msg}").and_then(|_| stdout.flush()) {
                            repl_err = Some(err.into());
                            break;
                        }
                        continue;
                    }
                }
                match runtime
                    .run(trimmed, ws.clone(), model_backend.as_mut())
                    .await
                {
                    Ok(result) => {
                        if let Err(err) = writeln!(stdout, "{}", result.final_response)
                            .and_then(|_| stdout.flush())
                        {
                            repl_err = Some(err.into());
                            break;
                        }
                    }
                    Err(err) => {
                        repl_err = Some(err);
                        break;
                    }
                }
            }
            let _ = model_backend.close().await;
            if let Some(err) = repl_err {
                return Err(err);
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Benchmark {
            stage,
            suite,
            limit,
            backend,
            output,
            transcript,
            dry_run,
            max_turns,
            tts,
        } => {
            let parsed_stage = BenchmarkStage::parse(&stage)?;
            let turn_timeout = backend.turn_timeout()?;
            let run_timeout = backend.run_timeout()?;
            let public_test_cmd: Vec<String> = tts
                .tts_test_cmd
                .as_deref()
                .map(split_shell_tokens)
                .unwrap_or_default();
            let tts_config = TtsConfig {
                candidates: tts.tts_candidates,
                max_debug_rounds: tts.tts_debug_rounds,
                per_task_timeout: Duration::from_secs(tts.tts_timeout_secs),
                public_test_cmd,
                adaptive_escalate: tts.tts_adaptive,
                ..Default::default()
            };
            tts_config.validate()?;
            let tts_critic: Option<Arc<dyn CriticScorer>> = match &tts.tts_critic_url {
                Some(url) => Some(Arc::new(HttpCriticScorer::new(
                    url,
                    tts_config.critic_timeout,
                )?)),
                None => None,
            };
            let opts = BenchmarkOptions {
                stage: parsed_stage,
                suites: suite,
                limit,
                output_path: output,
                transcript_path: transcript,
                max_turns,
                planning_policy: PlanningPolicy::None,
                turn_timeout,
                run_timeout,
                tts_config: Some(tts_config),
                tts_critic,
                ..Default::default()
            };

            let summary = run_benchmark(&opts, |task| {
                if dry_run {
                    Ok(Box::new(ScriptedBackend::new(task.scripted_turns.clone())))
                } else {
                    build_backend(&backend)
                }
            })
            .await?;

            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|e| AgentError::Benchmark(format!("serialize summary: {e}")))?;
            println!("{rendered}");

            if summary.all_passed() {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gorgon_agent::TrajectoryTelemetry;
    use tempfile::TempDir;

    fn sample_run(status: RunStatus) -> AgentRunResult {
        AgentRunResult {
            status,
            final_response: "done".to_string(),
            failure_reason: None,
            turns: Vec::new(),
            telemetry: TrajectoryTelemetry::default(),
            compaction_reports: Vec::new(),
            plan_completed: true,
            plan_items: vec![PlanItem {
                index: 1,
                description: "step one".to_string(),
                completed: true,
            }],
            touched_files: vec!["src/lib.rs".to_string()],
            rewind_snapshot_ids: Vec::new(),
        }
    }

    #[test]
    fn cli_parses_step_file_json_result_and_tts_adaptive_flags() {
        let cli = Cli::try_parse_from([
            "gorgon",
            "run",
            "--step-file",
            "step.json",
            "--json-result",
            "--tts-candidates",
            "4",
            "--tts-adaptive",
        ])
        .unwrap();
        match cli.command {
            Commands::Run {
                prompt,
                step_file,
                plan_file,
                json_result,
                tts,
                ..
            } => {
                assert!(prompt.is_none());
                assert_eq!(step_file, Some(PathBuf::from("step.json")));
                assert!(plan_file.is_none());
                assert!(json_result);
                assert_eq!(tts.tts_candidates, 4);
                assert!(tts.tts_adaptive);
            }
            _ => panic!("expected Run command"),
        }
    }

    #[test]
    fn load_step_file_and_plan_file_and_render_prompt() {
        let dir = TempDir::new().unwrap();
        let step_path = dir.path().join("step.json");
        fs::write(
            &step_path,
            serde_json::json!({
                "goal": "Implement parser helper",
                "steps": ["Add helper", "Add tests"],
                "target_files": ["src/parser.rs", "tests/parser_test.rs"],
                "readonly_files": ["src/config.rs"],
                "invariants": ["Zero unsafe code"],
                "verify_cmd": ["cargo", "test", "-p", "parser"],
                "max_turns": 12,
                "allow_test_modification": false
            })
            .to_string(),
        )
        .unwrap();

        let spec = load_step_file(&step_path).unwrap();
        assert_eq!(spec.goal, "Implement parser helper");
        assert_eq!(spec.steps, vec!["Add helper", "Add tests"]);
        assert_eq!(
            spec.verify_cmd.as_ref().unwrap().to_argv(),
            vec!["cargo", "test", "-p", "parser"]
        );
        assert_eq!(spec.max_turns, Some(12));

        let rendered = render_step_prompt(None, &spec).unwrap();
        assert!(rendered.contains("Implement parser helper"));
        assert!(rendered.contains("Zero unsafe code"));
        assert!(rendered.contains("src/parser.rs"));
        assert!(rendered.contains("src/config.rs"));

        let md_plan = dir.path().join("plan.md");
        fs::write(&md_plan, "- [ ] 1. First\n- [ ] 2. Second\n").unwrap();
        assert_eq!(load_plan_file(&md_plan).unwrap(), vec!["First", "Second"]);
    }

    #[test]
    fn classify_step_status_and_envelope_serialization_cover_all_terminal_states() {
        let ok_run = sample_run(RunStatus::ExitGateCompleted);
        assert_eq!(
            classify_step_status(&ok_run, Some(0), true),
            StepTerminalStatus::Done
        );
        assert_eq!(
            classify_step_status(&ok_run, Some(1), true),
            StepTerminalStatus::BlockedTestFail
        );

        let timeout_run = sample_run(RunStatus::TimedOut);
        assert_eq!(
            classify_step_status(&timeout_run, None, true),
            StepTerminalStatus::Timeout
        );

        let max_turns_run = sample_run(RunStatus::MaxTurnsExceeded);
        assert_eq!(
            classify_step_status(&max_turns_run, None, true),
            StepTerminalStatus::MaxTurns
        );

        let mut scope_run = sample_run(RunStatus::CircuitBreakerTerminated);
        scope_run.telemetry.scope_violations = 2;
        assert_eq!(
            classify_step_status(&scope_run, None, true),
            StepTerminalStatus::BlockedScopeDenied
        );

        let mut scope_incomplete_with_edits = sample_run(RunStatus::Completed);
        scope_incomplete_with_edits.plan_completed = false;
        scope_incomplete_with_edits.telemetry.scope_violations = 1;
        assert!(!scope_incomplete_with_edits.touched_files.is_empty());
        assert_eq!(
            classify_step_status(&scope_incomplete_with_edits, Some(0), true),
            StepTerminalStatus::BlockedScopeDenied
        );

        let mut incomplete_run = sample_run(RunStatus::Completed);
        incomplete_run.plan_completed = false;
        assert_eq!(
            classify_step_status(&incomplete_run, Some(0), true),
            StepTerminalStatus::BlockedSpecMismatch
        );

        let env = StepResultEnvelope {
            status: StepTerminalStatus::BlockedTestFail,
            plan_progress: PlanProgress {
                completed: 1,
                total: 1,
                items: ok_run.plan_items.clone(),
            },
            touched_files: vec!["src/lib.rs".to_string()],
            git_diff: "diff --git a/src/lib.rs b/src/lib.rs".to_string(),
            verify_exit_code: Some(1),
            verify_stderr_tail: "test failed".to_string(),
            final_response: "done".to_string(),
            tts: None,
        };
        let json_val: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&env).unwrap()).unwrap();
        assert_eq!(json_val["status"], "BLOCKED_TEST_FAIL");
        assert_eq!(json_val["plan_progress"]["completed"], 1);
        assert_eq!(json_val["plan_progress"]["total"], 1);
        assert_eq!(json_val["verify_exit_code"], 1);
        assert_eq!(json_val["verify_stderr_tail"], "test failed");
    }

    #[test]
    fn verify_cmd_shell_string_parses_single_and_double_quoted_tokens() {
        let cmd = VerifyCmd::ShellString(
            r#"pytest -k "test one" 'tests/my file.py' --msg="a \"quoted\" b""#.to_string(),
        );
        assert_eq!(
            cmd.to_argv(),
            vec![
                "pytest",
                "-k",
                "test one",
                "tests/my file.py",
                "--msg=a \"quoted\" b"
            ]
        );
    }

    #[test]
    fn capture_git_diff_includes_untracked_touched_files() {
        let dir = TempDir::new().unwrap();
        let init = ProcessCommand::new("git")
            .args(["init", "-q"])
            .current_dir(dir.path())
            .status()
            .unwrap();
        assert!(init.success());

        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(
            dir.path().join("src/new_file.rs"),
            "pub fn answer() -> i32 { 42 }\n",
        )
        .unwrap();

        let diff = capture_git_diff(dir.path(), &["src/new_file.rs".to_string()]);
        assert!(
            diff.contains("src/new_file.rs") && diff.contains("+pub fn answer() -> i32 { 42 }"),
            "expected untracked file diff, got:\n{diff}"
        );
    }

    #[test]
    fn cli_parses_explore_and_no_explore_flags_and_rejects_conflict() {
        // Default on run -> Auto
        let run_default = Cli::try_parse_from(["gorgon", "run", "--prompt", "hi"]).unwrap();
        match run_default.command {
            Commands::Run {
                explore,
                no_explore,
                ..
            } => {
                assert_eq!(resolve_explore_mode(explore, no_explore), ExploreMode::Auto);
            }
            _ => panic!("expected Run command"),
        }

        // --explore on run -> Enabled
        let run_enabled =
            Cli::try_parse_from(["gorgon", "run", "--prompt", "hi", "--explore"]).unwrap();
        match run_enabled.command {
            Commands::Run {
                explore,
                no_explore,
                ..
            } => {
                assert_eq!(
                    resolve_explore_mode(explore, no_explore),
                    ExploreMode::Enabled
                );
            }
            _ => panic!("expected Run command"),
        }

        // --no-explore on repl -> Disabled
        let repl_disabled = Cli::try_parse_from(["gorgon", "repl", "--no-explore"]).unwrap();
        match repl_disabled.command {
            Commands::Repl {
                explore,
                no_explore,
                ..
            } => {
                assert_eq!(
                    resolve_explore_mode(explore, no_explore),
                    ExploreMode::Disabled
                );
            }
            _ => panic!("expected Repl command"),
        }

        // --explore and --no-explore conflict on both run and repl
        assert!(Cli::try_parse_from([
            "gorgon",
            "run",
            "--prompt",
            "hi",
            "--explore",
            "--no-explore"
        ])
        .is_err());
        assert!(Cli::try_parse_from(["gorgon", "repl", "--explore", "--no-explore"]).is_err());
    }

    #[test]
    fn cli_benchmark_parses_tts_flags_and_quoted_test_cmd() {
        let parsed = Cli::try_parse_from([
            "gorgon",
            "benchmark",
            "--stage",
            "mvp",
            "--tts-candidates",
            "4",
            "--tts-debug-rounds",
            "1",
            "--tts-timeout-secs",
            "240",
            "--tts-adaptive",
            "--tts-test-cmd",
            r#"python -c "assert 1 == 1""#,
        ])
        .unwrap();
        match parsed.command {
            Commands::Benchmark { tts, .. } => {
                assert_eq!(tts.tts_candidates, 4);
                assert_eq!(tts.tts_debug_rounds, 1);
                assert_eq!(tts.tts_timeout_secs, 240);
                assert!(tts.tts_adaptive);
                assert_eq!(
                    split_shell_tokens(tts.tts_test_cmd.as_deref().unwrap()),
                    vec!["python", "-c", "assert 1 == 1"]
                );
            }
            _ => panic!("expected Benchmark command"),
        }
    }
}
