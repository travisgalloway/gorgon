//! `gorgon-serve` CLI binary — pure-Rust Burn + CubeCL local inference server for Gorgon 0.1.0.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use gorgon_serve::engine::parity::run_parity_fixture_with_engine;
use gorgon_serve::{
    build_rlvr_router, build_router_with_rlvr, BurnDevice, BurnGorgonEngine, RlvrState,
    SchedulerConfig, SchedulerHandle, ServeTokenizer, SpeculativeConfig, SpeculativeMode,
    WeightPrecision, DEFAULT_MTP_MAX_CTX, DEFAULT_PROMPT_LOOKUP_MAX, DEFAULT_PROMPT_LOOKUP_MIN,
    MAX_SPECULATIVE_TOKENS,
};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum EngineArg {
    Burn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    Cpu,
    Metal,
    Cuda,
}

impl From<DeviceArg> for BurnDevice {
    fn from(value: DeviceArg) -> Self {
        match value {
            DeviceArg::Cpu => BurnDevice::Cpu,
            DeviceArg::Metal => BurnDevice::Metal,
            DeviceArg::Cuda => BurnDevice::Cuda,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DtypeArg {
    F32,
    F16,
    Bf16,
}

impl From<DtypeArg> for WeightPrecision {
    fn from(value: DtypeArg) -> Self {
        match value {
            DtypeArg::F32 => WeightPrecision::F32,
            DtypeArg::F16 => WeightPrecision::F16,
            DtypeArg::Bf16 => WeightPrecision::BF16,
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpecModeArg {
    Off,
    Pld,
    #[value(
        name = "pld-then-mtp",
        alias = "pld_then_mtp",
        alias = "mtp-fallback",
        alias = "mtp_fallback"
    )]
    PldThenMtp,
    #[value(name = "mtp-only", alias = "mtp_only")]
    MtpOnly,
}

impl From<SpecModeArg> for SpeculativeMode {
    fn from(value: SpecModeArg) -> Self {
        match value {
            SpecModeArg::Off => SpeculativeMode::Off,
            SpecModeArg::Pld => SpeculativeMode::Pld,
            SpecModeArg::PldThenMtp => SpeculativeMode::PldThenMtp,
            SpecModeArg::MtpOnly => SpeculativeMode::MtpOnly,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-serve",
    version,
    about = "Pure-Rust Burn + CubeCL local inference server for Gorgon 0.1.0"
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

    /// Allowlisted root directory for RLVR `/v1/admin/reload_weights` and `/v1/admin/wake`
    /// weight/config paths. Defaults to the canonical parent directory of `--weights` (or `--bundle`).
    #[arg(long)]
    rlvr_weights_root: Option<PathBuf>,

    /// Inference engine backend (`burn`).
    #[arg(long, value_enum, ignore_case = true, default_value_t = EngineArg::Burn)]
    engine: EngineArg,

    /// Compute device (`cpu`, `metal`, or `cuda`).
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    device: DeviceArg,

    /// Precision for GPU recurrent/KV caches (`f32`, `f16`, `bf16`). Defaults to `f16` on Metal/CUDA
    /// and `f32` on CPU.
    #[arg(long, value_enum)]
    dtype: Option<DtypeArg>,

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

    /// Speculative decoding proposer mode (`off`, `pld`, `pld-then-mtp`, `mtp-only`).
    #[arg(long, value_enum, ignore_case = true, default_value_t = SpecModeArg::PldThenMtp)]
    spec_mode: SpecModeArg,

    /// Minimum n-gram suffix length for Prompt Lookup Decoding.
    #[arg(long, default_value_t = DEFAULT_PROMPT_LOOKUP_MIN)]
    prompt_lookup_min: usize,

    /// Maximum n-gram suffix length for Prompt Lookup Decoding.
    #[arg(long, default_value_t = DEFAULT_PROMPT_LOOKUP_MAX)]
    prompt_lookup_max: usize,

    /// Maximum speculative draft length K (0 disables speculative decoding; up to 16 supported).
    #[arg(long, alias = "num-speculative-tokens", default_value_t = 3)]
    spec_max_k: usize,

    /// MoE-Spec unique routed-expert union budget B applied when K >= 3 (0 disables budgeting).
    #[arg(long, default_value_t = 8)]
    moe_spec_budget: usize,

    /// Maximum prompt+context length (in tokens) where Soft-MTP drafting remains active
    /// (zero-weight SuffixDecoding remains active above this threshold).
    #[arg(long, default_value_t = DEFAULT_MTP_MAX_CTX)]
    mtp_max_ctx: usize,

    /// Run cross-language Python -> Rust fp32 parity verification against a fixture directory and exit.
    #[arg(long)]
    parity_fixture: Option<PathBuf>,
}

fn build_speculative_config(cli: &Cli) -> Result<SpeculativeConfig, String> {
    if cli.prompt_lookup_min == 0 {
        return Err(
            "invalid --prompt-lookup-min 0: must be >= 1 (recommended range 2..=5)".to_string(),
        );
    }
    if cli.prompt_lookup_min > cli.prompt_lookup_max {
        return Err(format!(
            "invalid prompt lookup bounds: --prompt-lookup-min ({}) must be <= --prompt-lookup-max ({})",
            cli.prompt_lookup_min, cli.prompt_lookup_max
        ));
    }
    if cli.spec_max_k > MAX_SPECULATIVE_TOKENS {
        return Err(format!(
            "invalid --spec-max-k / --num-speculative-tokens {}: must be <= {MAX_SPECULATIVE_TOKENS}",
            cli.spec_max_k
        ));
    }
    Ok(SpeculativeConfig {
        mode: SpeculativeMode::from(cli.spec_mode),
        prompt_lookup_min: cli.prompt_lookup_min,
        prompt_lookup_max: cli.prompt_lookup_max,
        max_k: cli.spec_max_k,
        moe_spec_budget: (cli.moe_spec_budget > 0).then_some(cli.moe_spec_budget),
        mtp_max_ctx: cli.mtp_max_ctx,
        ..Default::default()
    })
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

fn resolve_rlvr_weights_root(
    explicit: Option<PathBuf>,
    weights: Option<&Path>,
    bundle: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(root) = explicit {
        return Some(std::fs::canonicalize(&root).unwrap_or(root));
    }
    if let Some(wp) = weights {
        let resolved_wp = std::fs::canonicalize(wp).unwrap_or_else(|_| wp.to_path_buf());
        let parent = resolved_wp
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return Some(std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf()));
    }
    if let Some(b) = bundle {
        return Some(std::fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf()));
    }
    None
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
    let EngineArg::Burn = cli.engine;

    tracing_subscriber::fmt()
        .with_env_filter(build_env_filter(cli.log_level, cli.quiet))
        .init();

    // Validate speculative decoding flags BEFORE binding ports or loading weights.
    let spec_cfg = build_speculative_config(&cli)?;

    let burn_dev = BurnDevice::from(cli.device);

    if let Some(dir) = cli.parity_fixture {
        burn_dev.validate_compiled()?;
        let weights_path = dir.join("model.safetensors");
        let precision = cli
            .dtype
            .map(WeightPrecision::from)
            .unwrap_or(WeightPrecision::F32);
        let mut engine = BurnGorgonEngine::load_from_files_with_precision(
            &weights_path,
            None,
            burn_dev,
            precision,
        )?;
        let report = run_parity_fixture_with_engine(&dir, &mut engine)?;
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

    // Validate backend/device feature flags BEFORE binding ports or touching Unix sockets.
    burn_dev.validate_compiled()?;

    // Fail fast on port/socket bind errors BEFORE spending 15-30s loading weights.
    let bound = bind_listener_early(&cli.host, cli.port, cli.unix_socket.as_deref()).await?;
    let t_load = Instant::now();

    let precision = cli
        .dtype
        .map(WeightPrecision::from)
        .unwrap_or_else(|| WeightPrecision::default_for_device(burn_dev));

    let rlvr_weights_root = resolve_rlvr_weights_root(
        cli.rlvr_weights_root.clone(),
        weights_opt.as_deref(),
        cli.bundle.as_deref(),
    );

    let app = if cli.rlvr_only {
        let engine = match weights_opt.as_ref() {
            Some(wp) => {
                tracing::info!(
                    "loading Burn RLVR weights from {} on {:?} (dtype={:?})...",
                    wp.display(),
                    burn_dev,
                    precision,
                );
                let eng = BurnGorgonEngine::load_from_files_with_precision(
                    wp,
                    cli.config.as_deref(),
                    burn_dev,
                    precision,
                )?;
                tracing::info!(
                    "loaded and warmed Burn weights in {:.2}s",
                    t_load.elapsed().as_secs_f64()
                );
                Some(Arc::new(eng))
            }
            None => None,
        };
        let mut rlvr_state_val = RlvrState::new(
            engine,
            cli.cache_entries,
            burn_dev,
            weights_opt,
            cli.config.clone(),
        )
        .with_precision(precision)
        .with_model_id(cli.model_id.clone());
        if let Some(root) = rlvr_weights_root {
            rlvr_state_val = rlvr_state_val.with_weights_root(root);
        }
        let rlvr_state = Arc::new(rlvr_state_val);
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
            "starting gorgon-serve (engine=burn, model={}, device={:?}, dtype={:?}, weights={})",
            cli.model_id,
            burn_dev,
            precision,
            weights_path.display()
        );
        let engine = Arc::new(BurnGorgonEngine::load_from_files_with_precision(
            &weights_path,
            cli.config.as_deref(),
            burn_dev,
            precision,
        )?);
        let tokenizer = ServeTokenizer::from_file(&tokenizer_path)?;
        tracing::info!(
            "loaded and warmed Burn weights + tokenizer in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );
        let mut rlvr_state_val = RlvrState::new(
            Some(Arc::clone(&engine)),
            cli.cache_entries,
            burn_dev,
            Some(weights_path),
            cli.config.clone(),
        )
        .with_precision(precision)
        .with_model_id(cli.model_id.clone())
        .with_admin_lifecycle(false);
        if let Some(root) = rlvr_weights_root {
            rlvr_state_val = rlvr_state_val.with_weights_root(root);
        }
        let rlvr_state = Arc::new(rlvr_state_val);
        let sched_cfg = SchedulerConfig {
            model_id: cli.model_id.clone(),
            cache_entries: cli.cache_entries,
            quantum_tokens: cli.quantum_tokens,
            speculative: spec_cfg,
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
    fn cli_engine_flag_defaults_to_burn_and_rejects_candle() {
        let def = Cli::try_parse_from(["gorgon-serve"]).unwrap();
        assert_eq!(def.engine, EngineArg::Burn);

        let burn_lo = Cli::try_parse_from(["gorgon-serve", "--engine", "burn"]).unwrap();
        assert_eq!(burn_lo.engine, EngineArg::Burn);

        let burn_hi = Cli::try_parse_from(["gorgon-serve", "--engine", "BURN"]).unwrap();
        assert_eq!(burn_hi.engine, EngineArg::Burn);

        assert!(Cli::try_parse_from(["gorgon-serve", "--engine", "candle"]).is_err());
        assert!(Cli::try_parse_from(["gorgon-serve", "--engine", "Candle"]).is_err());
        assert!(Cli::try_parse_from(["gorgon-serve", "--engine", "invalid"]).is_err());
    }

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
    fn rlvr_weights_root_defaults_to_weights_parent_or_explicit_flag() {
        let dir = tempfile::tempdir().unwrap();
        let explicit_dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("model.safetensors");
        std::fs::write(&weights, b"").unwrap();

        let from_weights = resolve_rlvr_weights_root(None, Some(&weights), None).unwrap();
        assert_eq!(from_weights, std::fs::canonicalize(dir.path()).unwrap());

        #[cfg(unix)]
        {
            let link_dir = tempfile::tempdir().unwrap();
            let symlink_weights = link_dir.path().join("linked.safetensors");
            std::os::unix::fs::symlink(&weights, &symlink_weights).unwrap();
            let from_symlink =
                resolve_rlvr_weights_root(None, Some(&symlink_weights), None).unwrap();
            assert_eq!(from_symlink, std::fs::canonicalize(dir.path()).unwrap());
        }

        let from_explicit = resolve_rlvr_weights_root(
            Some(explicit_dir.path().to_path_buf()),
            Some(&weights),
            None,
        )
        .unwrap();
        assert_eq!(
            from_explicit,
            std::fs::canonicalize(explicit_dir.path()).unwrap()
        );

        let from_bare_filename =
            resolve_rlvr_weights_root(None, Some(Path::new("model.safetensors")), None).unwrap();
        assert_eq!(from_bare_filename, std::fs::canonicalize(".").unwrap());

        assert!(resolve_rlvr_weights_root(None, None, None).is_none());

        let parsed = Cli::try_parse_from([
            "gorgon-serve",
            "--rlvr-only",
            "--rlvr-weights-root",
            explicit_dir.path().to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(
            parsed.rlvr_weights_root.as_deref(),
            Some(explicit_dir.path())
        );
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

    #[test]
    fn burn_device_feature_flag_validation_returns_actionable_error() {
        assert!(BurnDevice::Cpu.validate_compiled().is_ok());

        #[cfg(not(feature = "burn-cuda"))]
        {
            let err = BurnDevice::Cuda
                .validate_compiled()
                .expect_err("expected error when burn-cuda feature is disabled");
            let msg = err.to_string();
            assert!(
                msg.contains("--features cuda"),
                "unexpected error message: {msg}"
            );
        }

        #[cfg(not(feature = "burn-metal"))]
        {
            let err = BurnDevice::Metal
                .validate_compiled()
                .expect_err("expected error when burn-metal feature is disabled");
            let msg = err.to_string();
            assert!(
                msg.contains("--features metal"),
                "unexpected error message: {msg}"
            );
        }
    }

    #[test]
    fn cli_speculative_flags_parse_aliases_and_validate_bounds() {
        let def = Cli::try_parse_from(["gorgon-serve"]).unwrap();
        let def_cfg = build_speculative_config(&def).unwrap();
        assert_eq!(def_cfg.mode, SpeculativeMode::PldThenMtp);
        assert_eq!(def_cfg.prompt_lookup_min, DEFAULT_PROMPT_LOOKUP_MIN);
        assert_eq!(def_cfg.prompt_lookup_max, DEFAULT_PROMPT_LOOKUP_MAX);
        assert_eq!(def_cfg.max_k, 3);
        assert_eq!(def_cfg.moe_spec_budget, Some(8));
        assert_eq!(def_cfg.mtp_max_ctx, DEFAULT_MTP_MAX_CTX);

        let budget_zero = Cli::try_parse_from(["gorgon-serve", "--moe-spec-budget", "0"]).unwrap();
        assert_eq!(
            build_speculative_config(&budget_zero)
                .unwrap()
                .moe_spec_budget,
            None
        );

        let budget_custom =
            Cli::try_parse_from(["gorgon-serve", "--moe-spec-budget", "12"]).unwrap();
        assert_eq!(
            build_speculative_config(&budget_custom)
                .unwrap()
                .moe_spec_budget,
            Some(12)
        );

        for (raw, expected) in [
            ("off", SpeculativeMode::Off),
            ("pld", SpeculativeMode::Pld),
            ("pld-then-mtp", SpeculativeMode::PldThenMtp),
            ("pld_then_mtp", SpeculativeMode::PldThenMtp),
            ("mtp-fallback", SpeculativeMode::PldThenMtp),
            ("mtp_fallback", SpeculativeMode::PldThenMtp),
            ("mtp-only", SpeculativeMode::MtpOnly),
            ("mtp_only", SpeculativeMode::MtpOnly),
        ] {
            let parsed = Cli::try_parse_from(["gorgon-serve", "--spec-mode", raw]).unwrap();
            let cfg = build_speculative_config(&parsed).unwrap();
            assert_eq!(cfg.mode, expected, "spec-mode alias `{raw}`");
        }

        let pld_custom = Cli::try_parse_from([
            "gorgon-serve",
            "--spec-mode",
            "pld",
            "--prompt-lookup-min",
            "3",
            "--prompt-lookup-max",
            "6",
            "--num-speculative-tokens",
            "16",
            "--mtp-max-ctx",
            "4096",
        ])
        .unwrap();
        let cfg = build_speculative_config(&pld_custom).unwrap();
        assert_eq!(cfg.mode, SpeculativeMode::Pld);
        assert_eq!(cfg.prompt_lookup_min, 3);
        assert_eq!(cfg.prompt_lookup_max, 6);
        assert_eq!(cfg.max_k, 16);
        assert_eq!(cfg.mtp_max_ctx, 4096);

        // Invalid: prompt_lookup_min == 0
        let bad_min = Cli::try_parse_from(["gorgon-serve", "--prompt-lookup-min", "0"]).unwrap();
        assert!(build_speculative_config(&bad_min)
            .unwrap_err()
            .contains("--prompt-lookup-min"));

        // Invalid: prompt_lookup_min > prompt_lookup_max
        let bad_order = Cli::try_parse_from([
            "gorgon-serve",
            "--prompt-lookup-min",
            "9",
            "--prompt-lookup-max",
            "4",
        ])
        .unwrap();
        assert!(build_speculative_config(&bad_order)
            .unwrap_err()
            .contains("--prompt-lookup-min"));

        // Invalid: spec_max_k / num-speculative-tokens > 16
        let bad_k =
            Cli::try_parse_from(["gorgon-serve", "--num-speculative-tokens", "17"]).unwrap();
        assert!(build_speculative_config(&bad_k).unwrap_err().contains("16"));
    }
}
