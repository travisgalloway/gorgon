//! Cross-platform `gorgon` CLI binary (`run`, `repl`, `benchmark`).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use gorgon_agent::{
    run_benchmark, AgentConfig, AgentError, AgentModelBackend, AgentRuntime, BenchmarkOptions,
    BenchmarkStage, CriticScorer, HttpCriticScorer, OpenAiBackend, PlanningPolicy, ReasoningEffort,
    RunStatus, ScriptedBackend, StatefulBackend, TtsConfig, TtsOrchestrator,
};
use gorgon_client::ClientTimeouts;
use gorgon_tools::{LocalProcessCommandExecutor, WorkspaceRoot};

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
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Execute a single autonomous coding task against a workspace.
    Run {
        /// Task prompt to solve.
        #[arg(long)]
        prompt: String,

        /// Workspace directory path.
        #[arg(long, default_value = ".")]
        workspace: PathBuf,

        #[command(flatten)]
        backend: BackendArgs,

        /// Maximum ReAct turns.
        #[arg(long, default_value_t = 20)]
        max_turns: usize,

        /// Planning policy: adaptive | sub_frontier | frontier | none.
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
    },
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
            workspace,
            backend,
            max_turns,
            planning,
            effort,
            transcript,
            no_rewind,
            tts,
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

            let public_test_cmd: Vec<String> = tts
                .tts_test_cmd
                .as_deref()
                .map(|s| s.split_whitespace().map(ToString::to_string).collect())
                .unwrap_or_default();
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
                max_turns,
                planning_policy: policy,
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
                ..Default::default()
            };

            let result = if tts_config.candidates > 1 {
                let orchestrator = TtsOrchestrator::new(
                    agent_cfg,
                    tts_config,
                    Some(Arc::new(LocalProcessCommandExecutor::new())),
                    critic,
                )?;
                let tts_res = if backend.is_openai_mode() {
                    let backend_cfg = backend.clone();
                    orchestrator
                        .run_parallel(&prompt, ws, move |_idx| build_backend(&backend_cfg))
                        .await?
                } else {
                    let mut model_backend = build_backend(&backend)?;
                    let r = orchestrator
                        .run_stateful(&prompt, ws, model_backend.as_mut())
                        .await;
                    let _ = model_backend.close().await;
                    r?
                };
                tts_res.selected_run
            } else {
                let mut model_backend = build_backend(&backend)?;
                let runtime = AgentRuntime::new(agent_cfg);
                let run_res = runtime.run(&prompt, ws, model_backend.as_mut()).await;
                let _ = model_backend.close().await;
                run_res?
            };

            println!("{}", result.final_response);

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
        } => {
            let parsed_stage = BenchmarkStage::parse(&stage)?;
            let turn_timeout = backend.turn_timeout()?;
            let run_timeout = backend.run_timeout()?;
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
