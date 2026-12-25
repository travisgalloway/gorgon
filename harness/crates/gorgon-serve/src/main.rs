//! `gorgon-serve` CLI binary — pure-Rust Candle local inference server for Gorgon v2.

use std::net::SocketAddr;
use std::path::PathBuf;

use candle_core::Device;
use clap::{Parser, ValueEnum};
use gorgon_serve::engine::parity::run_parity_fixture;
use gorgon_serve::{
    build_router, CandleGorgonEngine, SchedulerConfig, SchedulerHandle, ServeTokenizer,
    SpeculativeConfig,
};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceArg {
    Cpu,
    Metal,
    Cuda,
}

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-serve",
    version,
    about = "Pure-Rust Candle local inference server for Gorgon v2"
)]
struct Cli {
    /// Path to portable `.safetensors` weights file.
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Optional explicit path to `<weights>.config.json` sidecar (auto-resolved if omitted).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Path to frozen HuggingFace `tokenizer.json`.
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Compute device (`cpu`, `metal`, or `cuda`).
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    device: DeviceArg,

    /// Public model identifier returned by `/v1/models` and `/v1beta/models`.
    #[arg(long, default_value = "gorgon-v2")]
    model_id: String,

    /// Maximum turn-boundary snapshots kept in the LRU prefix state cache.
    #[arg(long, default_value_t = 64)]
    cache_entries: usize,

    /// Token quantum size for Tier 1 multi-session interleaving.
    #[arg(long, default_value_t = 6)]
    quantum_tokens: usize,

    /// Maximum speculative draft length K (0 disables speculative decoding).
    #[arg(long, default_value_t = 3)]
    spec_max_k: usize,

    /// MoE-Spec unique routed-expert union budget B applied when K >= 3.
    #[arg(long, default_value_t = 8)]
    moe_spec_budget: usize,

    /// Maximum prompt+context length (in tokens) where Soft-MTP drafting remains active
    /// (zero-weight SuffixDecoding remains active above this threshold).
    #[arg(long, default_value_t = 32768)]
    mtp_max_ctx: usize,

    /// Run cross-language Python -> Rust fp32 parity verification against a fixture directory and exit.
    #[arg(long)]
    parity_fixture: Option<PathBuf>,
}

fn resolve_device(arg: DeviceArg) -> Result<Device, Box<dyn std::error::Error>> {
    match arg {
        DeviceArg::Cpu => Ok(Device::Cpu),
        DeviceArg::Metal => {
            #[cfg(feature = "metal")]
            {
                Ok(Device::new_metal(0)?)
            }
            #[cfg(not(feature = "metal"))]
            {
                Err(
                    "binary built without `--features metal`; rebuild with `--features metal`"
                        .into(),
                )
            }
        }
        DeviceArg::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(0)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("binary built without `--features cuda`; rebuild with `--features cuda`".into())
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();

    if let Some(dir) = cli.parity_fixture {
        let report = run_parity_fixture(&dir)?;
        println!(
            "PARITY OK: prefill={:.3e} step={:.3e} suffix={:.3e} rollback={:.3e}",
            report.prefill_rel_err,
            report.step_rel_err,
            report.suffix_prefill_rel_err,
            report.rollback_rel_err
        );
        return Ok(());
    }

    let weights_path = cli
        .weights
        .ok_or("--weights <path.safetensors> is required unless --parity-fixture is set")?;
    let tokenizer_path = cli
        .tokenizer
        .ok_or("--tokenizer <tokenizer.json> is required unless --parity-fixture is set")?;

    let device = resolve_device(cli.device)?;
    let engine = CandleGorgonEngine::load_from_files(&weights_path, cli.config.as_deref(), device)?;
    let tokenizer = ServeTokenizer::from_file(&tokenizer_path)?;

    let sched_cfg = SchedulerConfig {
        model_id: cli.model_id.clone(),
        cache_entries: cli.cache_entries,
        quantum_tokens: cli.quantum_tokens,
        speculative: SpeculativeConfig {
            max_k: cli.spec_max_k,
            moe_spec_budget: Some(cli.moe_spec_budget),
            mtp_max_ctx: cli.mtp_max_ctx,
            ..Default::default()
        },
    };
    let handle = SchedulerHandle::spawn(Box::new(engine), tokenizer, sched_cfg);
    let app = build_router(handle)
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http());

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port).parse()?;
    tracing::info!("gorgon-serve listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
