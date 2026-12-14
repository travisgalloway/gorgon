//! Cross-platform `gorgon` CLI binary (`run`, `repl`, `benchmark`).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use gorgon_agent::{
    run_benchmark, AgentConfig, AgentError, AgentModelBackend, AgentRuntime, BenchmarkOptions,
    BenchmarkStage, OpenAiBackend, PlanningPolicy, RunStatus, ScriptedBackend, StatefulBackend,
};
use gorgon_tools::WorkspaceRoot;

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
    #[arg(long, conflicts_with = "openai_url")]
    server: Option<String>,

    /// Stateless OpenAI-compatible base URL (fallback mode).
    #[arg(long, conflicts_with = "server")]
    openai_url: Option<String>,

    /// Model name used with --openai-url (or for adaptive planning policy resolution).
    #[arg(long, default_value = "gorgon-local")]
    model: String,

    /// Optional API key for --openai-url (falls back to OPENAI_API_KEY env var).
    #[arg(long)]
    api_key: Option<String>,

    /// Maximum rewind snapshot depth.
    #[arg(long, default_value_t = 16)]
    rewind_depth: usize,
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

        /// Optional JSONL trajectory transcript output path.
        #[arg(long)]
        transcript: Option<PathBuf>,

        /// Disable automatic turn-boundary rewind on tool failure.
        #[arg(long, default_value_t = false)]
        no_rewind: bool,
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

fn build_backend(args: &BackendArgs) -> Result<Box<dyn AgentModelBackend>, AgentError> {
    if let Some(url) = &args.server {
        return Ok(Box::new(StatefulBackend::new(url, args.rewind_depth)?));
    }
    if let Some(url) = &args.openai_url {
        let key = args
            .api_key
            .clone()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok());
        return Ok(Box::new(OpenAiBackend::new(
            url,
            &args.model,
            key,
            args.rewind_depth,
        )?));
    }
    Ok(Box::new(StatefulBackend::new(
        "http://127.0.0.1:8080",
        args.rewind_depth,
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
            transcript,
            no_rewind,
        } => {
            if max_turns == 0 {
                return Err(AgentError::InvalidConfig(
                    "--max-turns must be >= 1".to_string(),
                ));
            }
            let ws = WorkspaceRoot::new(&workspace)?;
            let policy = PlanningPolicy::parse(&planning)?;
            let mut model_backend = build_backend(&backend)?;
            let runtime = AgentRuntime::new(AgentConfig {
                max_turns,
                planning_policy: policy,
                model_name: Some(backend.model.clone()),
                transcript_path: transcript,
                rewind_on_failure: !no_rewind,
                ..Default::default()
            });

            let run_res = runtime.run(&prompt, ws, model_backend.as_mut()).await;
            let _ = model_backend.close().await;
            let result = run_res?;
            println!("{}", result.final_response);

            match result.status {
                RunStatus::Completed | RunStatus::ExitGateCompleted => Ok(ExitCode::SUCCESS),
                RunStatus::CircuitBreakerTerminated | RunStatus::MaxTurnsExceeded => {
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
        } => {
            if max_turns == 0 {
                return Err(AgentError::InvalidConfig(
                    "--max-turns must be >= 1".to_string(),
                ));
            }
            let ws = WorkspaceRoot::new(&workspace)?;
            let policy = PlanningPolicy::parse(&planning)?;
            let mut model_backend = build_backend(&backend)?;
            let runtime = AgentRuntime::new(AgentConfig {
                max_turns,
                planning_policy: policy,
                model_name: Some(backend.model.clone()),
                ..Default::default()
            });

            let stdin = io::stdin();
            let mut stdout = io::stdout();
            writeln!(
                stdout,
                "Gorgon interactive REPL (backend={}, type 'exit' or 'quit' to leave)",
                model_backend.backend_name()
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
            let opts = BenchmarkOptions {
                stage: parsed_stage,
                suites: suite,
                limit,
                output_path: output,
                transcript_path: transcript,
                max_turns,
                planning_policy: PlanningPolicy::None,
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
