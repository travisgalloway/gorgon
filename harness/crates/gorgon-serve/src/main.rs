//! `gorgon-serve` CLI binary — pure-Rust Candle local inference server for Gorgon 0.1.0.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use candle_core::Device;
use clap::{Parser, ValueEnum};
use gorgon_serve::engine::parity::run_parity_fixture;
use gorgon_serve::{
    build_rlvr_router, build_router_with_rlvr, CandleGorgonEngine, RlvrState, SchedulerConfig,
    SchedulerHandle, ServeTokenizer, SpeculativeConfig,
};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    Cpu,
    Metal,
    Cuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LogLevelArg {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevelArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-serve",
    version,
    about = "Pure-Rust Candle local inference server for Gorgon 0.1.0"
)]
struct Cli {
    /// Path to a release bundle directory containing `weights.q4.safetensors` (or
    /// `weights.safetensors`) and `tokenizer.json`. Overridden by explicit `--weights` / `--tokenizer`.
    #[arg(long)]
    bundle: Option<PathBuf>,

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

    /// Bind TCP port (`0` selects an available OS-assigned ephemeral port).
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Optional Unix domain socket path (preferred for local RLVR trainer offload on Linux/macOS).
    #[arg(long)]
    unix_socket: Option<PathBuf>,

    /// Serve only the RLVR rollout + admin endpoints (`/v1/rlvr/rollout_group`, `/v1/admin/*`)
    /// without requiring `--tokenizer`.
    #[arg(long, default_value_t = false)]
    rlvr_only: bool,

    /// Compute device (`cpu`, `metal`, or `cuda`).
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    device: DeviceArg,

    /// Public model identifier returned by `/v1/models` and `/v1beta/models`.
    #[arg(long, default_value = "gorgon-0.1.0")]
    model_id: String,

    /// Log verbosity (`trace`, `debug`, `info`, `warn`, `error`). Defaults to `info` when `RUST_LOG` is unset.
    #[arg(long, value_enum)]
    log_level: Option<LogLevelArg>,

    /// Suppress non-error log output (shorthand for `--log-level error`).
    #[arg(short = 'q', long, default_value_t = false)]
    quiet: bool,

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

fn build_env_filter(log_level: Option<LogLevelArg>, quiet: bool) -> EnvFilter {
    if quiet {
        return EnvFilter::new("error");
    }
    if let Some(level) = log_level {
        let lvl = level.as_str();
        return EnvFilter::new(format!("gorgon_serve={lvl},tower_http={lvl}"));
    }
    EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("gorgon_serve=info,tower_http=info"))
}

fn resolve_bundle_paths(
    bundle: Option<&Path>,
    weights: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(dir) = bundle else {
        return (weights, tokenizer);
    };
    let resolved_weights = weights.or_else(|| {
        let q4 = dir.join("weights.q4.safetensors");
        if q4.is_file() {
            return Some(q4);
        }
        let plain = dir.join("weights.safetensors");
        if plain.is_file() {
            return Some(plain);
        }
        Some(q4)
    });
    let resolved_tok = tokenizer.or_else(|| Some(dir.join("tokenizer.json")));
    (resolved_weights, resolved_tok)
}

enum BoundListener {
    Tcp {
        listener: tokio::net::TcpListener,
        addr: SocketAddr,
    },
    #[cfg(unix)]
    Unix {
        listener: tokio::net::UnixListener,
        path: PathBuf,
    },
}

async fn bind_listener_early(
    host: &str,
    port: u16,
    unix_socket: Option<&Path>,
) -> Result<BoundListener, Box<dyn std::error::Error>> {
    if let Some(sock_path) = unix_socket {
        #[cfg(unix)]
        {
            if sock_path.exists() {
                let _ = std::fs::remove_file(sock_path);
            }
            if let Some(parent) = sock_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let listener = tokio::net::UnixListener::bind(sock_path)
                .map_err(|e| format!("failed to bind unix://{}: {e}", sock_path.display()))?;
            return Ok(BoundListener::Unix {
                listener,
                path: sock_path.to_path_buf(),
            });
        }
        #[cfg(not(unix))]
        {
            let _ = sock_path;
            return Err("--unix-socket is only supported on Unix platforms".into());
        }
    }

    let req_addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(req_addr).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::AddrInUse {
            format!(
                "failed to bind http://{req_addr}: address already in use — pass `--port <port>` (or `--port 0` for an available ephemeral port)"
            )
        } else {
            format!("failed to bind http://{req_addr}: {e}")
        }
    })?;
    let actual_addr = listener.local_addr()?;
    Ok(BoundListener::Tcp {
        listener,
        addr: actual_addr,
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    tracing_subscriber::fmt()
        .with_env_filter(build_env_filter(cli.log_level, cli.quiet))
        .init();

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

    let (weights_opt, tokenizer_opt) =
        resolve_bundle_paths(cli.bundle.as_deref(), cli.weights, cli.tokenizer);

    // Fail fast on port/socket bind errors BEFORE spending 15-30s loading weights.
    let bound = bind_listener_early(&cli.host, cli.port, cli.unix_socket.as_deref()).await?;
    let device = resolve_device(cli.device)?;
    let t_load = Instant::now();

    let app = if cli.rlvr_only {
        let engine = match weights_opt.as_ref() {
            Some(wp) => {
                tracing::info!(
                    "loading RLVR weights from {} on {:?}...",
                    wp.display(),
                    cli.device
                );
                let eng =
                    CandleGorgonEngine::load_from_files(wp, cli.config.as_deref(), device.clone())?;
                tracing::info!("loaded weights in {:.2}s", t_load.elapsed().as_secs_f64());
                Some(Arc::new(eng))
            }
            None => None,
        };
        let rlvr_state = Arc::new(RlvrState::new(
            engine,
            cli.cache_entries,
            device,
            weights_opt,
            cli.config.clone(),
        ));
        build_rlvr_router(rlvr_state)
            .layer(CorsLayer::permissive())
            .layer(TraceLayer::new_for_http())
    } else {
        let weights_path = weights_opt.ok_or(
            "--weights <path.safetensors> (or --bundle <dir>) is required unless --parity-fixture or --rlvr-only is set",
        )?;
        let tokenizer_path = tokenizer_opt.ok_or(
            "--tokenizer <tokenizer.json> (or --bundle <dir>) is required unless --parity-fixture or --rlvr-only is set",
        )?;

        tracing::info!(
            "starting gorgon-serve (model={}, device={:?}, weights={})",
            cli.model_id,
            cli.device,
            weights_path.display()
        );
        let engine = CandleGorgonEngine::load_from_files(
            &weights_path,
            cli.config.as_deref(),
            device.clone(),
        )?;
        let tokenizer = ServeTokenizer::from_file(&tokenizer_path)?;
        tracing::info!(
            "loaded weights and tokenizer in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );
        let rlvr_state = Arc::new(
            RlvrState::new(
                Some(Arc::new(engine.clone())),
                cli.cache_entries,
                device,
                Some(weights_path),
                cli.config.clone(),
            )
            .with_admin_lifecycle(false),
        );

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
        build_router_with_rlvr(handle, Some(rlvr_state))
            .layer(CorsLayer::permissive())
            .layer(TraceLayer::new_for_http())
    };

    match bound {
        #[cfg(unix)]
        BoundListener::Unix { listener, path } => {
            tracing::info!("gorgon-serve listening on unix://{}", path.display());
            axum::serve(listener, app).await?;
        }
        BoundListener::Tcp { listener, addr } => {
            tracing::info!("gorgon-serve listening on http://{addr}");
            axum::serve(listener, app).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_resolves_q4_or_plain_weights_and_respects_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let q4 = dir.path().join("weights.q4.safetensors");
        let plain = dir.path().join("weights.safetensors");
        let tok = dir.path().join("tokenizer.json");
        std::fs::write(&plain, b"").unwrap();
        std::fs::write(&tok, b"").unwrap();

        let (w, t) = resolve_bundle_paths(Some(dir.path()), None, None);
        assert_eq!(w.as_deref(), Some(plain.as_path()));
        assert_eq!(t.as_deref(), Some(tok.as_path()));

        std::fs::write(&q4, b"").unwrap();
        let (w2, _) = resolve_bundle_paths(Some(dir.path()), None, None);
        assert_eq!(w2.as_deref(), Some(q4.as_path()));

        let custom_w = PathBuf::from("/tmp/custom.safetensors");
        let (w3, _) = resolve_bundle_paths(Some(dir.path()), Some(custom_w.clone()), None);
        assert_eq!(w3, Some(custom_w));
    }

    #[test]
    fn log_filter_respects_quiet_and_explicit_level() {
        assert_eq!(build_env_filter(None, true).to_string(), "error");
        assert_eq!(
            build_env_filter(Some(LogLevelArg::Debug), false).to_string(),
            "gorgon_serve=debug,tower_http=debug"
        );
    }

    #[tokio::test]
    async fn bind_listener_early_fails_fast_on_addr_in_use_and_supports_ephemeral_port() {
        let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = occupied.local_addr().unwrap().port();
        let err = bind_listener_early("127.0.0.1", port, None)
            .await
            .err()
            .expect("expected AddrInUse error");
        assert!(err.to_string().contains("address already in use"));
        assert!(err.to_string().contains("--port"));

        let ephemeral = bind_listener_early("127.0.0.1", 0, None).await.unwrap();
        match ephemeral {
            BoundListener::Tcp { addr, .. } => assert_ne!(addr.port(), 0),
            #[cfg(unix)]
            BoundListener::Unix { .. } => panic!("expected TCP listener"),
        }
    }
}
