//! CLI entry point for `gorgon-train`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use burn::tensor::backend::AutodiffBackend;
use clap::{Args, Parser, Subcommand, ValueEnum};
use gorgon_train::bench::{run_ddp_benchmark, DdpBenchConfig};
use gorgon_train::checkpoint::{
    soup_safetensors, AsyncR2Uploader, CheckpointStore, PreemptionSignal,
};
use gorgon_train::data::{
    DataSource, LengthCurriculum, PackedLoader, R2StreamingLoader, ReplayMixer, StreamState,
};
use gorgon_train::dist::{
    BucketPlan, CollectiveBackend, LocalHostBackend, LocalProcessGroup, RankHandle,
};
use gorgon_train::hybrid::ActiveModel;
use gorgon_train::kernels::GorgonKernelBackend;
use gorgon_train::metrics::{mean_moe_load_cv, HeartbeatWriter, MetricRecord, MetricsWriter};
use gorgon_train::muon::{
    BalanceMode, DecayShape, MoEBalancer, MuonConfig, MuonGroup, WsdSchedule,
};
use gorgon_train::optim::{
    build_fp32_master_adamw, cross_entropy_loss, train_step_active_unified, CosineSchedule,
    MtpStepOptions,
};
use gorgon_train::posttrain::{
    contrastive_sft_loss, dpo_loss, grpo_loss, load_jsonl_records, masked_sft_loss, sdpo_loss,
    step_posttrain_loss, ContrastiveSftBatch, DpoBatch, GrpoConfig, GrpoRolloutGroup,
    MaskedSeqBatch, SdpoConfig, SdpoKlMode,
};
use gorgon_train::smoke::run_m4_smoke_gate;
#[allow(unused_imports)]
use gorgon_train::{ModelConfig, Result, TrainError};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OptimizerChoice {
    Auto,
    Adamw,
    Muon,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendChoice {
    Cpu,
    Metal,
    Cuda,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PrecisionChoice {
    Fp32,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CommBackendChoice {
    Auto,
    Nccl,
    Host,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ScheduleChoice {
    Cosine,
    Wsd,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DecayShapeChoice {
    Linear,
    Sqrt,
    Cosine,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PosttrainMode {
    Sft,
    ContrastiveSft,
    Dpo,
    Grpo,
    Sdpo,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SdpoKlChoice {
    ReverseKl,
    ForwardKl,
    Jsd,
}

#[derive(Debug, Args)]
struct PosttrainArgs {
    #[arg(long, value_enum)]
    mode: PosttrainMode,
    #[arg(long)]
    config: PathBuf,
    /// JSONL dataset of SFT/Contrastive-SFT/DPO/GRPO rollout batches (RLVR scored in Python).
    #[arg(long)]
    data: PathBuf,
    #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
    backend: BackendChoice,
    #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
    precision: PrecisionChoice,
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    #[arg(long, default_value_t = 10)]
    steps: usize,
    #[arg(long, default_value_t = 1e-4)]
    lr: f64,
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f32,
    #[arg(long, default_value_t = 0.999)]
    beta2: f32,
    /// DPO / GRPO KL beta coefficient.
    #[arg(long, default_value_t = 0.1)]
    beta: f64,
    /// Contrastive SFT margin.
    #[arg(long, default_value_t = 1.0)]
    margin: f64,
    /// Contrastive SFT auxiliary weight.
    #[arg(long, default_value_t = 0.5)]
    aux_weight: f64,
    /// Enable GSPO clipped sequence importance ratio in `--mode grpo`.
    #[arg(long, default_value_t = false)]
    use_gspo: bool,
    /// SDPO KL divergence mode.
    #[arg(long, value_enum, default_value_t = SdpoKlChoice::ReverseKl)]
    sdpo_kl_mode: SdpoKlChoice,
    /// SDPO distillation temperature.
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,
    /// SDPO CE auxiliary weight.
    #[arg(long, default_value_t = 0.0)]
    ce_weight: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Initial policy `weights.safetensors`.
    #[arg(long)]
    init_weights: Option<PathBuf>,
    /// Frozen reference / teacher `weights.safetensors` for DPO / SDPO.
    #[arg(long)]
    ref_weights: Option<PathBuf>,
    /// Output `CheckpointStore` directory (enables resume, metrics.jsonl, heartbeat.json).
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 25)]
    ckpt_every: usize,
    /// Optional final portable `weights.safetensors` export path.
    #[arg(long)]
    out_weights: Option<PathBuf>,
}

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-train",
    about = "Local-first Rust training harness for Gorgon"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct TrainArgs {
    #[arg(long)]
    config: PathBuf,
    /// Local packed `.bin` training shard (mutually exclusive with `--stream-r2-shards`).
    #[arg(long, conflicts_with = "stream_r2_shards")]
    shard: Option<PathBuf>,
    /// Optional `s3://bucket/prefix` R2 URI or local multi-shard directory for streaming prefetch.
    #[arg(long)]
    stream_r2_shards: Option<String>,
    /// Local ring-buffer cache directory for `--stream-r2-shards` (default: `<out-dir>/r2_cache`).
    #[arg(long)]
    r2_cache_dir: Option<PathBuf>,
    /// Number of shards to prefetch ahead in the local ring buffer.
    #[arg(long, default_value_t = 2)]
    r2_prefetch: usize,
    /// Optional replay data directory or `.bin` shard mixed during WSD decay phase.
    #[arg(long)]
    replay_data_dir: Option<PathBuf>,
    /// Fraction of decay-phase microbatches drawn from `--replay-data-dir` (in `[0.0, 1.0]`).
    #[arg(long, default_value_t = 0.0)]
    decay_replay_ratio: f64,
    /// Optional length curriculum spec `'until_frac:seq_len[:batch_size],...'`.
    #[arg(long)]
    curriculum: Option<String>,
    /// Optional validation `.bin` shard evaluated at fixed `cfg.seq_len`.
    #[arg(long)]
    val_shard: Option<PathBuf>,
    /// Evaluate `--val-shard` every N steps (0 = only when `--val-shard` is unset).
    #[arg(long, default_value_t = 0)]
    eval_every: usize,
    #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
    backend: BackendChoice,
    /// Training precision (`fp32` on all backends; `bf16` supported on `--backend cuda`).
    #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
    precision: PrecisionChoice,
    /// CUDA GPU index when `--backend cuda` is selected (base device index when `--world-size > 1`).
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    /// Number of local data-parallel (DDP) ranks (`> 1` spawns multi-GPU/multi-rank threads with gradient all-reduce).
    #[arg(long, default_value_t = 1)]
    world_size: usize,
    /// Collective transport backend when `--world-size > 1` (`auto` -> `nccl` on CUDA, `host` on CPU/Metal).
    #[arg(long, value_enum, default_value_t = CommBackendChoice::Auto)]
    comm_backend: CommBackendChoice,
    /// Target contiguous gradient bucket size in MB for DDP all-reduce.
    #[arg(long, default_value_t = 64)]
    bucket_mb: usize,
    #[arg(long, default_value_t = 50)]
    steps: usize,
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    #[arg(long, default_value_t = 1)]
    grad_accum: usize,
    #[arg(long, value_enum, default_value_t = ScheduleChoice::Cosine)]
    lr_schedule: ScheduleChoice,
    #[arg(long, default_value_t = 0.10)]
    decay_frac: f64,
    #[arg(long, value_enum, default_value_t = DecayShapeChoice::Linear)]
    decay_shape: DecayShapeChoice,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f32,
    #[arg(long, default_value_t = 0.999)]
    beta2: f32,
    /// Optimizer selection: `auto` (honors config), `adamw`, or `muon` (2D Muon + AdamW).
    #[arg(long, value_enum, default_value_t = OptimizerChoice::Auto)]
    optimizer: OptimizerChoice,
    /// Optional chunk size for memory-efficient `chunked_linear_cross_entropy` (0 = full logits).
    #[arg(long, default_value_t = 0)]
    chunk_ce_tokens: usize,
    /// Optional override for Multi-Token Prediction auxiliary loss weight.
    #[arg(long)]
    mtp_loss_weight: Option<f64>,
    /// Optional override for Soft-MTP straight-through KL gradient recovery weight.
    #[arg(long)]
    mtp_soft_kl_weight: Option<f64>,
    /// Freeze trunk gradients and train only MTP heads (Stage 6 self-distillation).
    #[arg(long, default_value_t = false)]
    detach_trunk: bool,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Optional initial `weights.safetensors` to load before step 0 (for Python parity).
    #[arg(long)]
    init_weights: Option<PathBuf>,
    /// Optional path to write final portable `weights.safetensors`.
    #[arg(long)]
    out_weights: Option<PathBuf>,
    /// Optional double-buffered `CheckpointStore` directory (enables resume, metrics.jsonl, heartbeat.json, SIGTERM drain).
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Save a checkpoint every N steps when `--out-dir` is set.
    #[arg(long, default_value_t = 25)]
    ckpt_every: usize,
    /// Optional `s3://bucket/prefix` R2 destination for non-blocking background uploads.
    #[arg(long)]
    r2_ckpt_uri: Option<String>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate a Gorgon model config and print resolved dimensions.
    Inspect {
        #[arg(long)]
        config: PathBuf,
    },
    /// Run a local training loop with double-buffered checkpointing,
    /// `SIGTERM` graceful drain, R2 streaming/upload, replay, curriculum, and JSONL telemetry.
    Train(Box<TrainArgs>),
    /// Run the M4 smoke gate (50-step resume exactness, SIGTERM drain, val perplexity).
    Smoke {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        train_shard: PathBuf,
        #[arg(long)]
        val_shard: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
        backend: BackendChoice,
        /// Training precision (`fp32` on all backends; `bf16` supported on `--backend cuda`).
        #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
        precision: PrecisionChoice,
        /// CUDA GPU index when `--backend cuda` is selected.
        #[arg(long, default_value_t = 0)]
        cuda_device: usize,
        #[arg(long, default_value_t = 50)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 1e-4)]
        atol: f64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Benchmark cold-start latency, steady-state `tokens/sec`, and multi-GPU DDP scaling.
    Bench {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        shard: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
        backend: BackendChoice,
        /// Training precision (`fp32` on all backends; `bf16` supported on `--backend cuda`).
        #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
        precision: PrecisionChoice,
        /// Base CUDA GPU ordinal when `--backend cuda` is selected (ranks use `cuda_device + r`).
        #[arg(long, default_value_t = 0)]
        cuda_device: usize,
        /// Number of DDP ranks (`1` = single device, `>1` = multi-rank / multi-GPU DDP).
        #[arg(long, default_value_t = 1)]
        world_size: usize,
        /// Gradient accumulation microbatches per rank.
        #[arg(long, default_value_t = 1)]
        grad_accum: usize,
        /// Collective transport backend (`auto` -> `nccl` on CUDA, `host` on CPU/Metal).
        #[arg(long, value_enum, default_value_t = CommBackendChoice::Auto)]
        comm_backend: CommBackendChoice,
        /// Target contiguous gradient bucket size in MB for DDP all-reduce.
        #[arg(long, default_value_t = 64)]
        bucket_mb: usize,
        #[arg(long, default_value_t = 2)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 10)]
        bench_steps: usize,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Run a 1-GPU `grad_accum * world_size` reference and verify loss parity.
        #[arg(long, default_value_t = false)]
        verify_parity: bool,
        /// Optional path to write the `DdpBenchReport` JSON.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Run post-training (SFT, Contrastive SFT, DPO, GRPO/GSPO from Python RLVR JSONL, or SDPO).
    Posttrain(Box<PosttrainArgs>),
    /// Average two or more portable `weights.safetensors` checkpoints into a single model soup.
    Soup {
        /// Input `weights.safetensors` checkpoint paths.
        #[arg(long, num_args = 1.., required = true)]
        inputs: Vec<PathBuf>,
        /// Optional per-checkpoint non-negative weights (normalized to sum to 1.0; default: uniform).
        #[arg(long, num_args = 1..)]
        weights: Option<Vec<f64>>,
        /// Output `weights.safetensors` path (copies `<inputs[0]>.config.json` sidecar if present).
        #[arg(long)]
        output: PathBuf,
    },
}

fn eval_fixed_val_loss<B: AutodiffBackend + GorgonKernelBackend>(
    model: &ActiveModel<B>,
    val_loader: &mut PackedLoader,
    route_biases: &[Vec<f32>],
    n_batches: usize,
    device: &B::Device,
) -> Result<(f64, f64)> {
    let mut sum = 0.0f64;
    let iters = n_batches.max(1);
    for _ in 0..iters {
        let b = val_loader.next_batch()?;
        let (logits, _) = model.forward_logits_device(
            &b.inputs,
            b.batch_size,
            b.seq_len,
            b.seg_ids.as_deref(),
            route_biases,
            device,
        );
        let loss = cross_entropy_loss(logits, &b.targets, device)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("scalar val loss")[0] as f64;
        sum += loss;
    }
    let val_loss = sum / iters as f64;
    Ok((val_loss, val_loss.min(20.0).exp()))
}

fn reject_non_cuda_bf16(backend: BackendChoice, precision: PrecisionChoice) -> Result<()> {
    if matches!(precision, PrecisionChoice::Bf16) && !matches!(backend, BackendChoice::Cuda) {
        return Err(TrainError::Invalid(format!(
            "--precision bf16 is only supported with --backend cuda (got {backend:?})"
        )));
    }
    Ok(())
}

fn spawn_ddp_train<B, FDev, FComm>(
    cfg: &ModelConfig,
    args: &TrainArgs,
    make_device: FDev,
    make_comm: FComm,
) -> Result<()>
where
    B: AutodiffBackend + GorgonKernelBackend,
    FDev: Fn(usize) -> B::Device + Sync,
    FComm: Fn(RankHandle) -> Arc<dyn CollectiveBackend<B::InnerBackend>> + Sync,
{
    ActiveModel::<B>::validate_training_config(cfg)?;
    let signal = PreemptionSignal::new();
    signal.install_os_handlers();

    let world_size = args.world_size.max(1);
    if world_size == 1 {
        let device = make_device(0);
        return run_train_rank::<B>(cfg, args, &device, None, &signal);
    }
    let handles = LocalProcessGroup::spawn(world_size)?;
    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let mut threads = Vec::with_capacity(world_size);
        for h in handles {
            let make_dev = &make_device;
            let make_c = &make_comm;
            let sig = &signal;
            let abort_h = h.clone();
            threads.push(s.spawn(move || {
                let device = make_dev(h.rank());
                let comm = make_c(h);
                let res = run_train_rank::<B>(cfg, args, &device, Some(comm.as_ref()), sig);
                if res.is_err() {
                    abort_h.abort();
                }
                res
            }));
        }
        threads
            .into_iter()
            .map(|t| {
                t.join().unwrap_or_else(|_| {
                    Err(TrainError::Invalid(
                        "DDP worker thread panicked".to_string(),
                    ))
                })
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

fn run_train_rank<B: AutodiffBackend + GorgonKernelBackend>(
    cfg: &ModelConfig,
    args: &TrainArgs,
    device: &B::Device,
    comm: Option<&dyn CollectiveBackend<B::InnerBackend>>,
    signal: &PreemptionSignal,
) -> Result<()> {
    let rank = comm.map(CollectiveBackend::rank).unwrap_or(0);
    let world_size = comm.map(CollectiveBackend::world_size).unwrap_or(1);
    let is_master = rank == 0;

    let mut model = ActiveModel::<B>::try_init(cfg, args.seed, device)?;
    let mut optim = build_fp32_master_adamw(args.weight_decay, args.beta2).init();
    let use_muon = match args.optimizer {
        OptimizerChoice::Muon => true,
        OptimizerChoice::Adamw => false,
        OptimizerChoice::Auto => model.is_hybrid(),
    };
    let mut muon_group = if use_muon {
        Some(MuonGroup::<B::InnerBackend>::new(MuonConfig::default()))
    } else {
        None
    };
    let mut balancers: Option<Vec<MoEBalancer>> = if model.is_hybrid() && cfg.n_experts > 1 {
        Some(
            (0..cfg.n_layers)
                .map(|_| MoEBalancer::new(cfg.n_experts, 1e-3, 0.1, BalanceMode::Id))
                .collect(),
        )
    } else {
        None
    };
    let chunk_ce = (args.chunk_ce_tokens > 0).then_some(args.chunk_ce_tokens);

    let curriculum = match args.curriculum {
        Some(ref spec) => Some(LengthCurriculum::parse(
            spec,
            cfg.seq_len,
            args.batch_size,
            args.steps,
        )?),
        None => None,
    };
    let total_steps = curriculum
        .as_ref()
        .map(LengthCurriculum::total_steps)
        .unwrap_or(args.steps);
    let (init_seq, init_bs) = curriculum
        .as_ref()
        .map(|c| (c.stages[0].seq_len, c.stages[0].batch_size))
        .unwrap_or((cfg.seq_len, args.batch_size));

    let primary = if let Some(ref uri) = args.stream_r2_shards {
        let base_cache_dir = args.r2_cache_dir.clone().unwrap_or_else(|| {
            args.out_dir
                .as_ref()
                .map(|d| d.join("r2_cache"))
                .unwrap_or_else(|| std::env::temp_dir().join("gorgon_r2_cache"))
        });
        // Isolate per-rank cache directories under DDP so ranks never race on copy/evict.
        let cache_dir = if world_size > 1 {
            base_cache_dir.join(format!("rank_{rank}"))
        } else {
            base_cache_dir
        };
        let mut sl = R2StreamingLoader::open(
            uri,
            &cache_dir,
            args.r2_prefetch,
            cfg.vocab_size,
            init_seq,
            init_bs,
        )?;
        if world_size > 1 {
            sl = sl.with_dp_sharding(rank, world_size)?;
        }
        DataSource::Streaming(Box::new(sl))
    } else if let Some(ref shard) = args.shard {
        let mut pl = PackedLoader::open(shard, cfg.vocab_size, init_seq, init_bs)?;
        if world_size > 1 {
            pl = pl.with_dp_sharding(rank, world_size)?;
        }
        DataSource::Local(pl)
    } else {
        return Err(TrainError::Invalid(
            "either --shard or --stream-r2-shards must be provided".to_string(),
        ));
    };

    let replay_loader = match args.replay_data_dir {
        Some(ref dir) if args.decay_replay_ratio > 0.0 => {
            let mut rl = ReplayMixer::open_replay_dir(dir, cfg.vocab_size, init_seq, init_bs)?;
            if world_size > 1 {
                rl = rl.with_dp_sharding(rank, world_size)?;
            }
            Some(rl)
        }
        _ => None,
    };
    let mut loader = ReplayMixer::new(primary, replay_loader, args.decay_replay_ratio)?;

    // Fixed-seq_len validation loader (never changes shape across curriculum stages; master only).
    let mut val_loader = if is_master {
        match args.val_shard {
            Some(ref p) => Some(PackedLoader::open(
                p,
                cfg.vocab_size,
                cfg.seq_len,
                args.batch_size,
            )?),
            None => None,
        }
    } else {
        None
    };

    let mut store = match args.out_dir {
        Some(ref dir) => Some(CheckpointStore::open(dir)?),
        None => None,
    };
    let metrics_writer = if is_master {
        match args.out_dir {
            Some(ref dir) => Some(MetricsWriter::open(dir)?),
            None => None,
        }
    } else {
        None
    };
    let heartbeat_writer = if is_master {
        match args.out_dir {
            Some(ref dir) => Some(HeartbeatWriter::open(dir)?),
            None => None,
        }
    } else {
        None
    };
    let mut uploader = if is_master {
        args.r2_ckpt_uri
            .clone()
            .map(|uri| AsyncR2Uploader::new(uri, None))
    } else {
        None
    };

    let mut start_step = 0usize;
    let mut tokens_seen = 0u64;
    if let Some(ref s) = store {
        if let Some((loaded_opt, meta)) = s.load_latest(&mut model, optim, device)? {
            optim = loaded_opt;
            if let (Some(ref mut mg), Some(muon_bytes)) =
                (&mut muon_group, s.read_latest_muon_bytes()?)
            {
                let specs = model.param_specs();
                mg.load_safetensors_bytes(&muon_bytes, &specs, device)?;
            }
            if let Some(ref cur) = curriculum {
                // Reconfigure to the stage that produced the saved cursor before loading state
                // so resuming on an exact stage boundary triggers clean reconfigure on the next step.
                let saved_step = meta.step.saturating_sub(1);
                let st = cur.stage_at(saved_step);
                loader.reconfigure(st.seq_len, st.batch_size)?;
            }
            loader.load_state(&meta.stream_state)?;
            if let (Some(ref mut bals), Some(saved_biases)) = (&mut balancers, meta.moe_biases) {
                for (bal, b) in bals.iter_mut().zip(saved_biases) {
                    bal.set_biases(b);
                }
            }
            if let (Some(ref mut bals), Some(saved_errs)) = (&mut balancers, meta.moe_prev_errs) {
                for (bal, e) in bals.iter_mut().zip(saved_errs) {
                    bal.set_prev_err(e);
                }
            }
            start_step = meta.step;
            tokens_seen = meta.tokens_seen;
            if is_master {
                println!(
                    "resumed from slot={} step={} tokens_seen={}",
                    meta.slot, start_step, tokens_seen
                );
            }
        } else {
            optim = build_fp32_master_adamw(args.weight_decay, args.beta2).init();
        }
    }
    if start_step == 0 {
        if let Some(ref wpath) = args.init_weights {
            let bytes = std::fs::read(wpath)?;
            model.load_safetensors_bytes(&bytes, device)?;
        }
    }

    let warmup = (total_steps / 6).max(1);
    let cos_sched = CosineSchedule::new(args.lr, warmup, total_steps);
    let wsd_sched = WsdSchedule::new(
        args.lr,
        0.0,
        warmup,
        total_steps,
        args.decay_frac,
        match args.decay_shape {
            DecayShapeChoice::Linear => DecayShape::Linear,
            DecayShapeChoice::Sqrt => DecayShape::Sqrt,
            DecayShapeChoice::Cosine => DecayShape::Cosine,
        },
    );
    let accum = args.grad_accum.max(1);
    let decay_start = wsd_sched.decay_start_step();
    let mut active_stage_idx = curriculum
        .as_ref()
        .map(|c| {
            if start_step > 0 {
                c.stage_index_at(start_step - 1)
            } else {
                0
            }
        })
        .unwrap_or(0);
    let mut stopped_early = false;
    let mut last_loss = 0.0f64;
    let mut last_tps = 0.0f64;

    // Build static BucketPlan once after resume/init-weights and synchronize ranks before
    // entering the training loop so init failures abort peers before NCCL comm_init_rank.
    let bucket_plan =
        comm.map(|_| BucketPlan::for_pretrain(&model, args.bucket_mb, args.detach_trunk));
    if let Some(c) = comm {
        c.barrier()?;
    }

    for step in start_step..total_steps {
        let (cur_seq, cur_bs) = if let Some(ref cur) = curriculum {
            let idx = cur.stage_index_at(step);
            let st = cur.stage_at(step);
            if idx != active_stage_idx {
                active_stage_idx = idx;
                loader.reconfigure(st.seq_len, st.batch_size)?;
            }
            (st.seq_len, st.batch_size)
        } else {
            (cfg.seq_len, args.batch_size)
        };

        let in_decay = matches!(args.lr_schedule, ScheduleChoice::Wsd) && wsd_sched.in_decay(step);
        let t_step = Instant::now();
        let mut micro_batches = Vec::with_capacity(accum);
        let mut step_tokens = 0u64;
        for m_i in 0..accum {
            let decay_micro_idx = step.saturating_sub(decay_start) * accum + m_i;
            let batch = loader.next_batch(in_decay, decay_micro_idx)?;
            step_tokens += (batch.batch_size * batch.seq_len) as u64;
            micro_batches.push(batch);
        }
        let step_lr = match args.lr_schedule {
            ScheduleChoice::Cosine => cos_sched.lr_at(step),
            ScheduleChoice::Wsd => wsd_sched.lr_at(step),
        };
        let progress = (step as f32) / (total_steps.max(1) as f32);
        let mtp_opts = MtpStepOptions {
            mtp_loss_weight: args.mtp_loss_weight,
            mtp_soft_kl_weight: args.mtp_soft_kl_weight,
            detach_trunk: args.detach_trunk,
        };
        let (next_model, loss, _) = train_step_active_unified(
            model,
            &mut optim,
            muon_group.as_mut(),
            balancers.as_deref_mut(),
            progress,
            &micro_batches,
            step_lr,
            args.grad_clip,
            chunk_ce,
            mtp_opts,
            comm,
            bucket_plan.as_ref(),
            false,
            device,
        )?;
        let step_s = t_step.elapsed().as_secs_f64().max(1e-9);
        model = next_model;
        let global_step_tokens = step_tokens * world_size as u64;
        tokens_seen += global_step_tokens;
        let tok_per_sec = global_step_tokens as f64 / step_s;
        last_loss = loss as f64;
        last_tps = tok_per_sec;
        if is_master {
            println!("step={step} lr={step_lr:.6e} loss={loss:.6}");
        }

        let completed = step + 1;
        let (val_loss, val_ppl, event) = if let Some(ref mut vl) = val_loader {
            if args.eval_every > 0
                && (completed.is_multiple_of(args.eval_every) || completed == total_steps)
            {
                let biases: Vec<Vec<f32>> = balancers
                    .as_ref()
                    .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect())
                    .unwrap_or_default();
                let (v_l, v_p) = eval_fixed_val_loss(&model, vl, &biases, 2, device)?;
                (Some(v_l), Some(v_p), "eval")
            } else {
                (None, None, "train")
            }
        } else {
            (None, None, "train")
        };

        if let Some(ref mw) = metrics_writer {
            mw.append(&MetricRecord {
                step,
                lr: step_lr,
                loss: loss as f64,
                val_loss,
                val_ppl,
                tokens_seen,
                tok_per_sec,
                moe_load_cv: mean_moe_load_cv(balancers.as_deref()),
                seq_len: cur_seq,
                batch_size: cur_bs,
                event: event.to_string(),
            })?;
        }
        if let Some(ref hb) = heartbeat_writer {
            hb.write(
                completed,
                tokens_seen,
                "running",
                Some(loss as f64),
                Some(tok_per_sec),
            )?;
        }

        let local_preempted = signal.is_triggered();
        let preempted = match comm {
            Some(c) => c.all_reduce_any_bool(local_preempted)?,
            None => local_preempted,
        };
        let should_ckpt = preempted
            || (args.ckpt_every > 0 && completed.is_multiple_of(args.ckpt_every))
            || completed == total_steps;
        if should_ckpt && is_master {
            if let Some(ref mut s) = store {
                if let Some(ref mut up) = uploader {
                    up.flush()?;
                }
                let saved_biases = balancers
                    .as_ref()
                    .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect());
                let saved_prev_errs = balancers
                    .as_ref()
                    .map(|bs| bs.iter().map(|b| b.prev_err().to_vec()).collect());
                let muon_bytes = match muon_group.as_ref() {
                    Some(mg) => Some(mg.export_safetensors_bytes(&model.param_specs())?),
                    None => None,
                };
                s.save_full(
                    &model,
                    cfg,
                    &optim,
                    muon_bytes.as_deref(),
                    completed,
                    tokens_seen,
                    loader.state(),
                    saved_biases,
                    saved_prev_errs,
                )?;
                if let Some(ref mut up) = uploader {
                    up.enqueue(s.root().to_path_buf())?;
                }
            }
        }
        if preempted {
            stopped_early = true;
            if is_master {
                if let Some(ref hb) = heartbeat_writer {
                    hb.write(
                        completed,
                        tokens_seen,
                        "preempted",
                        Some(loss as f64),
                        Some(tok_per_sec),
                    )?;
                }
                eprintln!(
                    "gorgon-train: SIGTERM/SIGINT received; drained cleanly at step {completed}"
                );
            }
            break;
        }
    }

    if !stopped_early && is_master {
        if let Some(ref hb) = heartbeat_writer {
            hb.write(
                total_steps,
                tokens_seen,
                "completed",
                Some(last_loss),
                Some(last_tps),
            )?;
        }
    }
    if let Some(ref mut up) = uploader {
        up.flush()?;
    }
    if is_master {
        if let Some(ref out_path) = args.out_weights {
            let biases: Vec<Vec<f32>> = balancers
                .as_ref()
                .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect())
                .unwrap_or_default();
            let bytes = model.to_safetensors_bytes(&biases)?;
            std::fs::write(out_path, bytes)?;
        }
    }
    Ok(())
}

fn run_posttrain<B: AutodiffBackend + GorgonKernelBackend>(
    cfg: &ModelConfig,
    args: &PosttrainArgs,
    device: &B::Device,
) -> Result<()> {
    let mut model = ActiveModel::<B>::init(cfg, args.seed, device);
    let mut optim = build_fp32_master_adamw(args.weight_decay, args.beta2).init();

    let mut store = match args.out_dir {
        Some(ref dir) => Some(CheckpointStore::open(dir)?),
        None => None,
    };
    let metrics_writer = match args.out_dir {
        Some(ref dir) => Some(MetricsWriter::open(dir)?),
        None => None,
    };
    let heartbeat_writer = match args.out_dir {
        Some(ref dir) => Some(HeartbeatWriter::open(dir)?),
        None => None,
    };

    let mut start_step = 0usize;
    let mut tokens_seen = 0u64;
    if let Some(ref s) = store {
        if let Some((loaded_opt, meta)) = s.load_latest(&mut model, optim, device)? {
            optim = loaded_opt;
            start_step = meta.step;
            tokens_seen = meta.tokens_seen;
            println!(
                "posttrain resumed from slot={} step={} tokens_seen={}",
                meta.slot, start_step, tokens_seen
            );
        } else {
            optim = build_fp32_master_adamw(args.weight_decay, args.beta2).init();
        }
    }
    if start_step == 0 {
        if let Some(ref wpath) = args.init_weights {
            let bytes = std::fs::read(wpath)?;
            model.load_safetensors_bytes(&bytes, device)?;
        }
    }

    let ref_model = if matches!(args.mode, PosttrainMode::Dpo | PosttrainMode::Sdpo) {
        let mut rm = ActiveModel::<B>::init(cfg, args.seed, device);
        if let Some(ref rpath) = args.ref_weights {
            let bytes = std::fs::read(rpath)?;
            rm.load_safetensors_bytes(&bytes, device)?;
        } else if let Some(ref wpath) = args.init_weights {
            let bytes = std::fs::read(wpath)?;
            rm.load_safetensors_bytes(&bytes, device)?;
        }
        Some(rm)
    } else {
        None
    };

    let sft_recs = if matches!(args.mode, PosttrainMode::Sft | PosttrainMode::Sdpo) {
        let recs = load_jsonl_records::<MaskedSeqBatch>(&args.data)?;
        for r in &recs {
            r.validate()?;
        }
        Some(recs)
    } else {
        None
    };
    let csft_recs = if matches!(args.mode, PosttrainMode::ContrastiveSft) {
        let recs = load_jsonl_records::<ContrastiveSftBatch>(&args.data)?;
        for r in &recs {
            r.validate()?;
        }
        Some(recs)
    } else {
        None
    };
    let dpo_recs = if matches!(args.mode, PosttrainMode::Dpo) {
        let recs = load_jsonl_records::<DpoBatch>(&args.data)?;
        for r in &recs {
            r.validate()?;
        }
        Some(recs)
    } else {
        None
    };
    let grpo_recs = if matches!(args.mode, PosttrainMode::Grpo) {
        let groups = load_jsonl_records::<GrpoRolloutGroup>(&args.data)?;
        let mut batches = Vec::with_capacity(groups.len());
        for g in &groups {
            let b = g.into_batch(0)?;
            b.validate()?;
            batches.push(b);
        }
        Some(batches)
    } else {
        None
    };

    let signal = PreemptionSignal::new();
    signal.install_os_handlers();
    let sched = CosineSchedule::new(args.lr, (args.steps / 6).max(1), args.steps);
    let mut stopped_early = false;
    let mut last_loss = 0.0f64;

    for step in start_step..args.steps {
        let t0 = Instant::now();
        let step_lr = sched.lr_at(step);
        let (loss_t, step_tokens, cur_seq, cur_bs) = match args.mode {
            PosttrainMode::Sft => {
                let recs = sft_recs.as_ref().unwrap();
                let b = &recs[step % recs.len()];
                let l = masked_sft_loss(&model, b, &[], device);
                (
                    l,
                    (b.batch_size * b.seq_len) as u64,
                    b.seq_len,
                    b.batch_size,
                )
            }
            PosttrainMode::ContrastiveSft => {
                let recs = csft_recs.as_ref().unwrap();
                let b = &recs[step % recs.len()];
                let l = contrastive_sft_loss(&model, b, args.margin, args.aux_weight, &[], device);
                (
                    l,
                    (b.pos.batch_size * b.pos.seq_len) as u64,
                    b.pos.seq_len,
                    b.pos.batch_size,
                )
            }
            PosttrainMode::Dpo => {
                let recs = dpo_recs.as_ref().unwrap();
                let b = &recs[step % recs.len()];
                let l = dpo_loss(&model, ref_model.as_ref(), b, args.beta, &[], device)?;
                (
                    l,
                    (b.chosen.batch_size * b.chosen.seq_len) as u64,
                    b.chosen.seq_len,
                    b.chosen.batch_size,
                )
            }
            PosttrainMode::Grpo => {
                let recs = grpo_recs.as_ref().unwrap();
                let b = &recs[step % recs.len()];
                let l = grpo_loss(
                    &model,
                    b,
                    GrpoConfig {
                        beta: args.beta,
                        use_gspo: args.use_gspo,
                        ..GrpoConfig::default()
                    },
                    &[],
                    device,
                );
                (
                    l,
                    (b.seq.batch_size * b.seq.seq_len) as u64,
                    b.seq.seq_len,
                    b.seq.batch_size,
                )
            }
            PosttrainMode::Sdpo => {
                let recs = sft_recs.as_ref().unwrap();
                let b = &recs[step % recs.len()];
                let teacher = ref_model.as_ref().expect("SDPO teacher initialized");
                let kl_mode = match args.sdpo_kl_mode {
                    SdpoKlChoice::ReverseKl => SdpoKlMode::ReverseKl,
                    SdpoKlChoice::ForwardKl => SdpoKlMode::ForwardKl,
                    SdpoKlChoice::Jsd => SdpoKlMode::Jsd,
                };
                let l = sdpo_loss(
                    &model,
                    teacher,
                    b,
                    SdpoConfig {
                        kl_mode,
                        temperature: args.temperature,
                        jsd_beta: 0.5,
                        ce_weight: args.ce_weight,
                    },
                    &[],
                    device,
                );
                (
                    l,
                    (b.batch_size * b.seq_len) as u64,
                    b.seq_len,
                    b.batch_size,
                )
            }
        };

        let (next_model, loss) =
            step_posttrain_loss(model, &mut optim, loss_t, step_lr, args.grad_clip);
        let step_s = t0.elapsed().as_secs_f64().max(1e-9);
        model = next_model;
        tokens_seen += step_tokens;
        let tps = step_tokens as f64 / step_s;
        last_loss = loss as f64;
        println!("posttrain step={step} lr={step_lr:.6e} loss={loss:.6}");

        let completed = step + 1;
        if let Some(ref mw) = metrics_writer {
            mw.append(&MetricRecord {
                step,
                lr: step_lr,
                loss: loss as f64,
                val_loss: None,
                val_ppl: None,
                tokens_seen,
                tok_per_sec: tps,
                moe_load_cv: None,
                seq_len: cur_seq,
                batch_size: cur_bs,
                event: "posttrain".to_string(),
            })?;
        }
        if let Some(ref hb) = heartbeat_writer {
            hb.write(
                completed,
                tokens_seen,
                "running",
                Some(loss as f64),
                Some(tps),
            )?;
        }

        let preempted = signal.is_triggered();
        if preempted
            || (args.ckpt_every > 0 && completed.is_multiple_of(args.ckpt_every))
            || completed == args.steps
        {
            if let Some(ref mut s) = store {
                s.save(
                    &model,
                    cfg,
                    &optim,
                    completed,
                    tokens_seen,
                    StreamState {
                        cursor: completed,
                        ..StreamState::default()
                    },
                )?;
            }
        }
        if preempted {
            stopped_early = true;
            if let Some(ref hb) = heartbeat_writer {
                hb.write(
                    completed,
                    tokens_seen,
                    "preempted",
                    Some(loss as f64),
                    Some(tps),
                )?;
            }
            break;
        }
    }

    if !stopped_early {
        if let Some(ref hb) = heartbeat_writer {
            hb.write(args.steps, tokens_seen, "completed", Some(last_loss), None)?;
        }
    }
    if let Some(ref out_path) = args.out_weights {
        let bytes = model.to_safetensors_bytes(&[])?;
        std::fs::write(out_path, bytes)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { config } => {
            let cfg = ModelConfig::from_file(&config)?;
            println!(
                "gorgon-train: loaded {} (d_model={}, n_layers={}, d_state={}, vocab_size={}, precision={}, grad_checkpoint={})",
                config.display(),
                cfg.d_model,
                cfg.n_layers,
                cfg.d_state,
                cfg.vocab_size,
                cfg.precision,
                cfg.grad_checkpoint
            );
            Ok(())
        }
        Command::Train(args) => {
            reject_non_cuda_bf16(args.backend, args.precision)?;
            if args.comm_backend == CommBackendChoice::Nccl
                && !matches!(args.backend, BackendChoice::Cuda)
            {
                return Err(TrainError::Invalid(
                    "--comm-backend nccl is only supported with --backend cuda".to_string(),
                ));
            }
            let cfg = ModelConfig::from_file(&args.config)?;
            match args.backend {
                BackendChoice::Cpu => {
                    #[cfg(feature = "cpu")]
                    {
                        use burn::backend::{Autodiff, NdArray};
                        spawn_ddp_train::<Autodiff<NdArray<f32>>, _, _>(
                            &cfg,
                            &args,
                            |_| Default::default(),
                            |h| Arc::new(LocalHostBackend::new(h)),
                        )
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "binary built without `cpu` feature".to_string(),
                        ))
                    }
                }
                BackendChoice::Metal => {
                    #[cfg(feature = "metal")]
                    {
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::wgpu::WgpuDevice;
                        use burn::backend::{Autodiff, Wgpu};
                        type MetalFused = Wgpu<f32, i32>;
                        if cfg.grad_checkpoint {
                            spawn_ddp_train::<Autodiff<MetalFused, BalancedCheckpointing>, _, _>(
                                &cfg,
                                &args,
                                |_| WgpuDevice::DefaultDevice,
                                |h| Arc::new(LocalHostBackend::new(h)),
                            )
                        } else {
                            spawn_ddp_train::<Autodiff<MetalFused>, _, _>(
                                &cfg,
                                &args,
                                |_| WgpuDevice::DefaultDevice,
                                |h| Arc::new(LocalHostBackend::new(h)),
                            )
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "rebuild with `--features metal` to use Apple Silicon Metal"
                                .to_string(),
                        ))
                    }
                }
                BackendChoice::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::cuda::CudaDevice;
                        use burn::backend::{Autodiff, Cuda};
                        use burn::tensor::bf16;
                        use gorgon_train::dist::CubeNcclBackend;

                        let base_dev = args.cuda_device;
                        let use_nccl = matches!(
                            args.comm_backend,
                            CommBackendChoice::Auto | CommBackendChoice::Nccl
                        );
                        match (args.precision, cfg.grad_checkpoint) {
                            (PrecisionChoice::Fp32, true) => spawn_ddp_train::<
                                Autodiff<Cuda<f32, i32>, BalancedCheckpointing>,
                                _,
                                _,
                            >(
                                &cfg,
                                &args,
                                |r| CudaDevice::new(base_dev + r),
                                |h| {
                                    if use_nccl {
                                        Arc::new(CubeNcclBackend::new(h, base_dev))
                                            as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                    } else {
                                        Arc::new(LocalHostBackend::new(h))
                                            as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                    }
                                },
                            ),
                            (PrecisionChoice::Fp32, false) => {
                                spawn_ddp_train::<Autodiff<Cuda<f32, i32>>, _, _>(
                                    &cfg,
                                    &args,
                                    |r| CudaDevice::new(base_dev + r),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, base_dev))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        }
                                    },
                                )
                            }
                            (PrecisionChoice::Bf16, true) => spawn_ddp_train::<
                                Autodiff<Cuda<bf16, i32>, BalancedCheckpointing>,
                                _,
                                _,
                            >(
                                &cfg,
                                &args,
                                |r| CudaDevice::new(base_dev + r),
                                |h| {
                                    if use_nccl {
                                        Arc::new(CubeNcclBackend::new(h, base_dev))
                                            as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                    } else {
                                        Arc::new(LocalHostBackend::new(h))
                                            as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                    }
                                },
                            ),
                            (PrecisionChoice::Bf16, false) => {
                                spawn_ddp_train::<Autodiff<Cuda<bf16, i32>>, _, _>(
                                    &cfg,
                                    &args,
                                    |r| CudaDevice::new(base_dev + r),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, base_dev))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        }
                                    },
                                )
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "rebuild with `--features cuda` on a CUDA host to use NVIDIA CUDA"
                                .to_string(),
                        ))
                    }
                }
            }
        }
        Command::Smoke {
            config,
            train_shard,
            val_shard,
            backend,
            precision,
            cuda_device,
            steps,
            batch_size,
            atol,
            seed,
        } => {
            reject_non_cuda_bf16(backend, precision)?;
            let cfg = ModelConfig::from_file(&config)?;
            let tmp = std::env::temp_dir().join(format!("gorgon-smoke-{}", std::process::id()));
            let report = match backend {
                BackendChoice::Cpu => {
                    let _ = precision;
                    #[cfg(feature = "cpu")]
                    {
                        use burn::backend::{Autodiff, NdArray};
                        let device = Default::default();
                        run_m4_smoke_gate::<Autodiff<NdArray<f32>>>(
                            &cfg,
                            &train_shard,
                            &val_shard,
                            &tmp,
                            steps,
                            batch_size,
                            atol,
                            seed,
                            &device,
                        )?
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        return Err(TrainError::Invalid(
                            "binary built without `cpu` feature".to_string(),
                        ));
                    }
                }
                BackendChoice::Metal => {
                    let _ = precision;
                    #[cfg(feature = "metal")]
                    {
                        use burn::backend::wgpu::WgpuDevice;
                        use burn::backend::{Autodiff, Wgpu};
                        let device = WgpuDevice::DefaultDevice;
                        run_m4_smoke_gate::<Autodiff<Wgpu<f32, i32>>>(
                            &cfg,
                            &train_shard,
                            &val_shard,
                            &tmp,
                            steps,
                            batch_size,
                            atol,
                            seed,
                            &device,
                        )?
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        return Err(TrainError::Invalid(
                            "rebuild with `--features metal` to use Apple Silicon Metal"
                                .to_string(),
                        ));
                    }
                }
                BackendChoice::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        use burn::backend::cuda::CudaDevice;
                        use burn::backend::{Autodiff, Cuda};
                        use burn::tensor::bf16;

                        let device = CudaDevice::new(cuda_device);
                        match precision {
                            PrecisionChoice::Fp32 => run_m4_smoke_gate::<Autodiff<Cuda<f32, i32>>>(
                                &cfg,
                                &train_shard,
                                &val_shard,
                                &tmp,
                                steps,
                                batch_size,
                                atol,
                                seed,
                                &device,
                            )?,
                            PrecisionChoice::Bf16 => {
                                run_m4_smoke_gate::<Autodiff<Cuda<bf16, i32>>>(
                                    &cfg,
                                    &train_shard,
                                    &val_shard,
                                    &tmp,
                                    steps,
                                    batch_size,
                                    atol,
                                    seed,
                                    &device,
                                )?
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (precision, cuda_device);
                        return Err(TrainError::Invalid(
                            "rebuild with `--features cuda` on a CUDA host to use NVIDIA CUDA"
                                .to_string(),
                        ));
                    }
                }
            };
            let _ = std::fs::remove_dir_all(&tmp);
            println!(
                "smoke PASSED: steps={} split={} max_resume_diff={:.3e} max_preempt_diff={:.3e} val_loss={:.4} val_ppl={:.2}",
                report.steps,
                report.split_step,
                report.max_resume_diff,
                report.max_preempt_diff,
                report.val_loss,
                report.val_ppl
            );
            Ok(())
        }
        Command::Bench {
            config,
            shard,
            backend,
            precision,
            cuda_device,
            world_size,
            grad_accum,
            comm_backend,
            bucket_mb,
            warmup_steps,
            bench_steps,
            batch_size,
            seed,
            verify_parity,
            json_out,
        } => {
            reject_non_cuda_bf16(backend, precision)?;
            if comm_backend == CommBackendChoice::Nccl && !matches!(backend, BackendChoice::Cuda) {
                return Err(TrainError::Invalid(
                    "--comm-backend nccl is only supported with --backend cuda".to_string(),
                ));
            }
            let cfg = ModelConfig::from_file(&config)?;
            let precision_str = match precision {
                PrecisionChoice::Fp32 => "fp32",
                PrecisionChoice::Bf16 => "bf16",
            };
            let resolved_comm = match (backend, comm_backend) {
                (BackendChoice::Cuda, CommBackendChoice::Auto | CommBackendChoice::Nccl) => {
                    "cube-nccl"
                }
                _ => "local-host",
            };
            let make_bcfg = |backend_label: &str| DdpBenchConfig {
                backend: backend_label.to_string(),
                precision: precision_str.to_string(),
                comm_backend: resolved_comm.to_string(),
                world_size,
                grad_accum,
                bucket_mb,
                warmup_steps,
                bench_steps,
                batch_size,
                seed,
                verify_parity,
            };
            let report = match backend {
                BackendChoice::Cpu => {
                    #[cfg(feature = "cpu")]
                    {
                        let _ = cuda_device;
                        use burn::backend::{Autodiff, NdArray};
                        let bcfg = make_bcfg("rust-burn-cpu");
                        run_ddp_benchmark::<Autodiff<NdArray<f32>>, _, _>(
                            &cfg,
                            &shard,
                            &bcfg,
                            |_rank| Default::default(),
                            |h| Arc::new(LocalHostBackend::new(h)),
                        )?
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        let _ = cuda_device;
                        return Err(TrainError::Invalid(
                            "binary built without `cpu` feature".to_string(),
                        ));
                    }
                }
                BackendChoice::Metal => {
                    #[cfg(feature = "metal")]
                    {
                        let _ = cuda_device;
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::wgpu::WgpuDevice;
                        use burn::backend::{Autodiff, Wgpu};
                        type MetalFused = Wgpu<f32, i32>;
                        if cfg.grad_checkpoint {
                            let bcfg = make_bcfg("rust-burn-metal-fused-ckpt");
                            run_ddp_benchmark::<Autodiff<MetalFused, BalancedCheckpointing>, _, _>(
                                &cfg,
                                &shard,
                                &bcfg,
                                |_rank| WgpuDevice::DefaultDevice,
                                |h| Arc::new(LocalHostBackend::new(h)),
                            )?
                        } else {
                            let bcfg = make_bcfg("rust-burn-metal-fused");
                            run_ddp_benchmark::<Autodiff<MetalFused>, _, _>(
                                &cfg,
                                &shard,
                                &bcfg,
                                |_rank| WgpuDevice::DefaultDevice,
                                |h| Arc::new(LocalHostBackend::new(h)),
                            )?
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = cuda_device;
                        return Err(TrainError::Invalid(
                            "rebuild with `--features metal` to use Apple Silicon Metal"
                                .to_string(),
                        ));
                    }
                }
                BackendChoice::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::cuda::CudaDevice;
                        use burn::backend::{Autodiff, Cuda};
                        use burn::tensor::bf16;
                        use gorgon_train::dist::{CollectiveBackend, CubeNcclBackend};

                        let use_nccl = resolved_comm == "cube-nccl";
                        match (precision, cfg.grad_checkpoint) {
                            (PrecisionChoice::Fp32, true) => {
                                let bcfg = make_bcfg("rust-burn-cuda-fp32-ckpt");
                                run_ddp_benchmark::<
                                    Autodiff<Cuda<f32, i32>, BalancedCheckpointing>,
                                    _,
                                    _,
                                >(
                                    &cfg,
                                    &shard,
                                    &bcfg,
                                    |rank| CudaDevice::new(cuda_device + rank),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, cuda_device))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        }
                                    },
                                )?
                            }
                            (PrecisionChoice::Fp32, false) => {
                                let bcfg = make_bcfg("rust-burn-cuda-fp32");
                                run_ddp_benchmark::<Autodiff<Cuda<f32, i32>>, _, _>(
                                    &cfg,
                                    &shard,
                                    &bcfg,
                                    |rank| CudaDevice::new(cuda_device + rank),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, cuda_device))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<f32, i32>>>
                                        }
                                    },
                                )?
                            }
                            (PrecisionChoice::Bf16, true) => {
                                let bcfg = make_bcfg("rust-burn-cuda-bf16-ckpt");
                                run_ddp_benchmark::<
                                    Autodiff<Cuda<bf16, i32>, BalancedCheckpointing>,
                                    _,
                                    _,
                                >(
                                    &cfg,
                                    &shard,
                                    &bcfg,
                                    |rank| CudaDevice::new(cuda_device + rank),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, cuda_device))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        }
                                    },
                                )?
                            }
                            (PrecisionChoice::Bf16, false) => {
                                let bcfg = make_bcfg("rust-burn-cuda-bf16");
                                run_ddp_benchmark::<Autodiff<Cuda<bf16, i32>>, _, _>(
                                    &cfg,
                                    &shard,
                                    &bcfg,
                                    |rank| CudaDevice::new(cuda_device + rank),
                                    |h| {
                                        if use_nccl {
                                            Arc::new(CubeNcclBackend::new(h, cuda_device))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        } else {
                                            Arc::new(LocalHostBackend::new(h))
                                                as Arc<dyn CollectiveBackend<Cuda<bf16, i32>>>
                                        }
                                    },
                                )?
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = cuda_device;
                        return Err(TrainError::Invalid(
                            "rebuild with `--features cuda` on a CUDA host to use NVIDIA CUDA"
                                .to_string(),
                        ));
                    }
                }
            };
            if let Some(ref out_path) = json_out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                let payload = serde_json::to_string_pretty(&report)
                    .map_err(|e| TrainError::Invalid(format!("serialize DdpBenchReport: {e}")))?;
                std::fs::write(out_path, payload)?;
            }
            println!(
                "bench [{} comm={} ws={} accum={}]: B={} L={} first={:.1}ms mean={:.1}ms p50={:.1}ms p95={:.1}ms | fwd_bwd={:.1}ms pack={:.1}ms comm={:.1}ms unpack={:.1}ms opt={:.1}ms (overhead={:.1}%) | global_tok/s={:.1} per_gpu_tok/s={:.1} busbw={:.2}GB/s loss={:.4}->{:.4} parity={:?}",
                report.backend,
                report.comm_backend,
                report.world_size,
                report.grad_accum,
                report.batch_size,
                report.seq_len,
                report.first_step_ms,
                report.mean_step_ms,
                report.p50_step_ms,
                report.p95_step_ms,
                report.fwd_bwd_ms,
                report.pack_ms,
                report.comm_ms,
                report.unpack_ms,
                report.opt_ms,
                report.comm_overhead_pct,
                report.global_tokens_per_sec,
                report.per_gpu_tokens_per_sec,
                report.busbw_gbps,
                report.first_loss,
                report.last_loss,
                report.parity_passed
            );
            Ok(())
        }
        Command::Posttrain(args) => {
            reject_non_cuda_bf16(args.backend, args.precision)?;
            let cfg = ModelConfig::from_file(&args.config)?;
            match args.backend {
                BackendChoice::Cpu => {
                    #[cfg(feature = "cpu")]
                    {
                        use burn::backend::{Autodiff, NdArray};
                        let device = Default::default();
                        run_posttrain::<Autodiff<NdArray<f32>>>(&cfg, &args, &device)
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "binary built without `cpu` feature".to_string(),
                        ))
                    }
                }
                BackendChoice::Metal => {
                    #[cfg(feature = "metal")]
                    {
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::wgpu::WgpuDevice;
                        use burn::backend::{Autodiff, Wgpu};
                        type MetalFused = Wgpu<f32, i32>;
                        let device = WgpuDevice::DefaultDevice;
                        if cfg.grad_checkpoint {
                            run_posttrain::<Autodiff<MetalFused, BalancedCheckpointing>>(
                                &cfg, &args, &device,
                            )
                        } else {
                            run_posttrain::<Autodiff<MetalFused>>(&cfg, &args, &device)
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "rebuild with `--features metal` to use Apple Silicon Metal"
                                .to_string(),
                        ))
                    }
                }
                BackendChoice::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::cuda::CudaDevice;
                        use burn::backend::{Autodiff, Cuda};
                        use burn::tensor::bf16;

                        let device = CudaDevice::new(args.cuda_device);
                        match (args.precision, cfg.grad_checkpoint) {
                            (PrecisionChoice::Fp32, true) => {
                                run_posttrain::<Autodiff<Cuda<f32, i32>, BalancedCheckpointing>>(
                                    &cfg, &args, &device,
                                )
                            }
                            (PrecisionChoice::Fp32, false) => {
                                run_posttrain::<Autodiff<Cuda<f32, i32>>>(&cfg, &args, &device)
                            }
                            (PrecisionChoice::Bf16, true) => {
                                run_posttrain::<Autodiff<Cuda<bf16, i32>, BalancedCheckpointing>>(
                                    &cfg, &args, &device,
                                )
                            }
                            (PrecisionChoice::Bf16, false) => {
                                run_posttrain::<Autodiff<Cuda<bf16, i32>>>(&cfg, &args, &device)
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (cfg, args);
                        Err(TrainError::Invalid(
                            "rebuild with `--features cuda` on a CUDA host to use NVIDIA CUDA"
                                .to_string(),
                        ))
                    }
                }
            }
        }
        Command::Soup {
            inputs,
            weights,
            output,
        } => {
            let report = soup_safetensors(&inputs, weights.as_deref(), &output)?;
            println!(
                "gorgon-train soup: averaged {} checkpoints ({} tensors, {} params) -> {} (config_copied={})",
                report.inputs,
                report.tensors,
                report.total_params,
                report.output.display(),
                report.config_copied
            );
            Ok(())
        }
    }
}
