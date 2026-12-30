//! CLI entry point for `gorgon-train`.

use std::path::{Path, PathBuf};

use burn::tensor::backend::AutodiffBackend;
use clap::{Parser, Subcommand, ValueEnum};
use gorgon_train::bench::run_benchmark;
use gorgon_train::checkpoint::{AsyncR2Uploader, CheckpointStore, PreemptionSignal};
use gorgon_train::data::PackedLoader;
use gorgon_train::hybrid::ActiveModel;
use gorgon_train::kernels::GorgonKernelBackend;
use gorgon_train::muon::{
    BalanceMode, DecayShape, MoEBalancer, MuonConfig, MuonGroup, WsdSchedule,
};
use gorgon_train::optim::{build_fp32_master_adamw, train_step_active_accum, CosineSchedule};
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

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-train",
    about = "Local-first Rust training harness for Gorgon"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate a Gorgon model config and print resolved dimensions.
    Inspect {
        #[arg(long)]
        config: PathBuf,
    },
    /// Run a local training loop with double-buffered checkpointing,
    /// `SIGTERM` graceful drain, and optional async R2 upload.
    Train {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        shard: PathBuf,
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
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Optional initial `weights.safetensors` to load before step 0 (for Python parity).
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Optional path to write final portable `weights.safetensors`.
        #[arg(long)]
        out_weights: Option<PathBuf>,
        /// Optional double-buffered `CheckpointStore` directory (enables resume + SIGTERM drain).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Save a checkpoint every N steps when `--out-dir` is set.
        #[arg(long, default_value_t = 25)]
        ckpt_every: usize,
        /// Optional `s3://bucket/prefix` R2 destination for non-blocking background uploads.
        #[arg(long)]
        r2_ckpt_uri: Option<String>,
    },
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
    /// Benchmark cold-start latency and steady-state `tokens/sec` on CPU or Apple Silicon Metal.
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
        /// CUDA GPU index when `--backend cuda` is selected.
        #[arg(long, default_value_t = 0)]
        cuda_device: usize,
        #[arg(long, default_value_t = 2)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 5)]
        bench_steps: usize,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_train<B: AutodiffBackend + GorgonKernelBackend>(
    cfg: &ModelConfig,
    shard: &Path,
    steps: usize,
    batch_size: usize,
    grad_accum: usize,
    lr_schedule: ScheduleChoice,
    decay_frac: f64,
    decay_shape: DecayShapeChoice,
    lr: f64,
    grad_clip: f32,
    weight_decay: f32,
    beta2: f32,
    optimizer_choice: OptimizerChoice,
    chunk_ce_tokens: usize,
    seed: u64,
    init_weights: Option<PathBuf>,
    out_weights: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    ckpt_every: usize,
    r2_ckpt_uri: Option<String>,
    device: &B::Device,
) -> Result<()> {
    let mut model = ActiveModel::<B>::init(cfg, seed, device);
    let mut optim = build_fp32_master_adamw(weight_decay, beta2).init();
    let use_muon = match optimizer_choice {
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
    let chunk_ce = (chunk_ce_tokens > 0).then_some(chunk_ce_tokens);
    let mut loader = PackedLoader::open(shard, cfg.vocab_size, cfg.seq_len, batch_size)?;

    let mut store = match out_dir {
        Some(ref dir) => Some(CheckpointStore::open(dir)?),
        None => None,
    };
    let mut uploader = r2_ckpt_uri.map(|uri| AsyncR2Uploader::new(uri, None));

    let mut start_step = 0usize;
    let mut tokens_seen = 0u64;
    if let Some(ref s) = store {
        if let Some((loaded_opt, meta)) = s.load_latest(&mut model, optim, device)? {
            optim = loaded_opt;
            loader.load_state(&meta.stream_state);
            if let (Some(ref mut bals), Some(saved_biases)) = (&mut balancers, meta.moe_biases) {
                for (bal, b) in bals.iter_mut().zip(saved_biases) {
                    bal.set_biases(b);
                }
            }
            start_step = meta.step;
            tokens_seen = meta.tokens_seen;
            println!(
                "resumed from slot={} step={} tokens_seen={}",
                meta.slot, start_step, tokens_seen
            );
        } else {
            optim = build_fp32_master_adamw(weight_decay, beta2).init();
        }
    }
    if start_step == 0 {
        if let Some(ref wpath) = init_weights {
            let bytes = std::fs::read(wpath)?;
            model.load_safetensors_bytes(&bytes, device)?;
        }
    }

    let signal = PreemptionSignal::new();
    signal.install_os_handlers();
    let warmup = (steps / 6).max(1);
    let cos_sched = CosineSchedule::new(lr, warmup, steps);
    let wsd_sched = WsdSchedule::new(
        lr,
        0.0,
        warmup,
        steps,
        decay_frac,
        match decay_shape {
            DecayShapeChoice::Linear => DecayShape::Linear,
            DecayShapeChoice::Sqrt => DecayShape::Sqrt,
            DecayShapeChoice::Cosine => DecayShape::Cosine,
        },
    );
    let accum = grad_accum.max(1);

    for step in start_step..steps {
        let mut micro_batches = Vec::with_capacity(accum);
        let mut step_tokens = 0u64;
        for _ in 0..accum {
            let batch = loader.next_batch()?;
            step_tokens += (batch.batch_size * batch.seq_len) as u64;
            micro_batches.push(batch);
        }
        let step_lr = match lr_schedule {
            ScheduleChoice::Cosine => cos_sched.lr_at(step),
            ScheduleChoice::Wsd => wsd_sched.lr_at(step),
        };
        let progress = (step as f32) / (steps.max(1) as f32);
        let (next_model, loss) = train_step_active_accum(
            model,
            &mut optim,
            muon_group.as_mut(),
            balancers.as_deref_mut(),
            progress,
            &micro_batches,
            step_lr,
            grad_clip,
            chunk_ce,
            device,
        );
        model = next_model;
        tokens_seen += step_tokens;
        println!("step={step} lr={step_lr:.6e} loss={loss:.6}");

        let completed = step + 1;
        let preempted = signal.is_triggered();
        let should_ckpt = preempted
            || (ckpt_every > 0 && completed.is_multiple_of(ckpt_every))
            || completed == steps;
        if should_ckpt {
            if let Some(ref mut s) = store {
                if let Some(ref mut up) = uploader {
                    up.flush()?;
                }
                let saved_biases = balancers
                    .as_ref()
                    .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect());
                s.save_with_biases(
                    &model,
                    cfg,
                    &optim,
                    completed,
                    tokens_seen,
                    loader.state(),
                    saved_biases,
                )?;
                if let Some(ref mut up) = uploader {
                    up.enqueue(s.root().to_path_buf())?;
                }
            }
        }
        if preempted {
            eprintln!("gorgon-train: SIGTERM/SIGINT received; drained cleanly at step {completed}");
            break;
        }
    }

    if let Some(ref mut up) = uploader {
        up.flush()?;
    }
    if let Some(ref out_path) = out_weights {
        let biases: Vec<Vec<f32>> = balancers
            .as_ref()
            .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect())
            .unwrap_or_default();
        let bytes = model.to_safetensors_bytes(&biases)?;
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
        Command::Train {
            config,
            shard,
            backend,
            precision,
            cuda_device,
            steps,
            batch_size,
            grad_accum,
            lr_schedule,
            decay_frac,
            decay_shape,
            lr,
            grad_clip,
            weight_decay,
            beta2,
            optimizer,
            chunk_ce_tokens,
            seed,
            init_weights,
            out_weights,
            out_dir,
            ckpt_every,
            r2_ckpt_uri,
        } => {
            let cfg = ModelConfig::from_file(&config)?;
            match backend {
                BackendChoice::Cpu => {
                    #[cfg(feature = "cpu")]
                    {
                        use burn::backend::{Autodiff, NdArray};
                        let device = Default::default();
                        run_train::<Autodiff<NdArray<f32>>>(
                            &cfg,
                            &shard,
                            steps,
                            batch_size,
                            grad_accum,
                            lr_schedule,
                            decay_frac,
                            decay_shape,
                            lr,
                            grad_clip,
                            weight_decay,
                            beta2,
                            optimizer,
                            chunk_ce_tokens,
                            seed,
                            init_weights,
                            out_weights,
                            out_dir,
                            ckpt_every,
                            r2_ckpt_uri,
                            &device,
                        )
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        let _ = (
                            cfg,
                            shard,
                            steps,
                            batch_size,
                            grad_accum,
                            lr_schedule,
                            decay_frac,
                            decay_shape,
                            lr,
                            grad_clip,
                            weight_decay,
                            beta2,
                            optimizer,
                            chunk_ce_tokens,
                            seed,
                            init_weights,
                            out_weights,
                            out_dir,
                            ckpt_every,
                            r2_ckpt_uri,
                        );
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
                            run_train::<Autodiff<MetalFused, BalancedCheckpointing>>(
                                &cfg,
                                &shard,
                                steps,
                                batch_size,
                                grad_accum,
                                lr_schedule,
                                decay_frac,
                                decay_shape,
                                lr,
                                grad_clip,
                                weight_decay,
                                beta2,
                                optimizer,
                                chunk_ce_tokens,
                                seed,
                                init_weights,
                                out_weights,
                                out_dir,
                                ckpt_every,
                                r2_ckpt_uri,
                                &device,
                            )
                        } else {
                            run_train::<Autodiff<MetalFused>>(
                                &cfg,
                                &shard,
                                steps,
                                batch_size,
                                grad_accum,
                                lr_schedule,
                                decay_frac,
                                decay_shape,
                                lr,
                                grad_clip,
                                weight_decay,
                                beta2,
                                optimizer,
                                chunk_ce_tokens,
                                seed,
                                init_weights,
                                out_weights,
                                out_dir,
                                ckpt_every,
                                r2_ckpt_uri,
                                &device,
                            )
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = (
                            cfg,
                            shard,
                            steps,
                            batch_size,
                            grad_accum,
                            lr_schedule,
                            decay_frac,
                            decay_shape,
                            lr,
                            grad_clip,
                            weight_decay,
                            beta2,
                            optimizer,
                            chunk_ce_tokens,
                            seed,
                            init_weights,
                            out_weights,
                            out_dir,
                            ckpt_every,
                            r2_ckpt_uri,
                        );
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

                        let device = CudaDevice::new(cuda_device);
                        match (precision, cfg.grad_checkpoint) {
                            (PrecisionChoice::Fp32, true) => {
                                run_train::<Autodiff<Cuda<f32, i32>, BalancedCheckpointing>>(
                                    &cfg,
                                    &shard,
                                    steps,
                                    batch_size,
                                    grad_accum,
                                    lr_schedule,
                                    decay_frac,
                                    decay_shape,
                                    lr,
                                    grad_clip,
                                    weight_decay,
                                    beta2,
                                    optimizer,
                                    chunk_ce_tokens,
                                    seed,
                                    init_weights,
                                    out_weights,
                                    out_dir,
                                    ckpt_every,
                                    r2_ckpt_uri,
                                    &device,
                                )
                            }
                            (PrecisionChoice::Fp32, false) => {
                                run_train::<Autodiff<Cuda<f32, i32>>>(
                                    &cfg,
                                    &shard,
                                    steps,
                                    batch_size,
                                    grad_accum,
                                    lr_schedule,
                                    decay_frac,
                                    decay_shape,
                                    lr,
                                    grad_clip,
                                    weight_decay,
                                    beta2,
                                    optimizer,
                                    chunk_ce_tokens,
                                    seed,
                                    init_weights,
                                    out_weights,
                                    out_dir,
                                    ckpt_every,
                                    r2_ckpt_uri,
                                    &device,
                                )
                            }
                            (PrecisionChoice::Bf16, true) => {
                                run_train::<Autodiff<Cuda<bf16, i32>, BalancedCheckpointing>>(
                                    &cfg,
                                    &shard,
                                    steps,
                                    batch_size,
                                    grad_accum,
                                    lr_schedule,
                                    decay_frac,
                                    decay_shape,
                                    lr,
                                    grad_clip,
                                    weight_decay,
                                    beta2,
                                    optimizer,
                                    chunk_ce_tokens,
                                    seed,
                                    init_weights,
                                    out_weights,
                                    out_dir,
                                    ckpt_every,
                                    r2_ckpt_uri,
                                    &device,
                                )
                            }
                            (PrecisionChoice::Bf16, false) => {
                                run_train::<Autodiff<Cuda<bf16, i32>>>(
                                    &cfg,
                                    &shard,
                                    steps,
                                    batch_size,
                                    grad_accum,
                                    lr_schedule,
                                    decay_frac,
                                    decay_shape,
                                    lr,
                                    grad_clip,
                                    weight_decay,
                                    beta2,
                                    optimizer,
                                    chunk_ce_tokens,
                                    seed,
                                    init_weights,
                                    out_weights,
                                    out_dir,
                                    ckpt_every,
                                    r2_ckpt_uri,
                                    &device,
                                )
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (
                            cfg,
                            shard,
                            precision,
                            cuda_device,
                            steps,
                            batch_size,
                            grad_accum,
                            lr_schedule,
                            decay_frac,
                            decay_shape,
                            lr,
                            grad_clip,
                            weight_decay,
                            beta2,
                            optimizer,
                            chunk_ce_tokens,
                            seed,
                            init_weights,
                            out_weights,
                            out_dir,
                            ckpt_every,
                            r2_ckpt_uri,
                        );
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
            warmup_steps,
            bench_steps,
            batch_size,
            seed,
        } => {
            let cfg = ModelConfig::from_file(&config)?;
            let report = match backend {
                BackendChoice::Cpu => {
                    #[cfg(feature = "cpu")]
                    {
                        let _ = (precision, cuda_device);
                        use burn::backend::{Autodiff, NdArray};
                        let device = Default::default();
                        run_benchmark::<Autodiff<NdArray<f32>>>(
                            "rust-burn-cpu",
                            &cfg,
                            &shard,
                            warmup_steps,
                            bench_steps,
                            batch_size,
                            seed,
                            &device,
                        )?
                    }
                    #[cfg(not(feature = "cpu"))]
                    {
                        let _ = (precision, cuda_device);
                        return Err(TrainError::Invalid(
                            "binary built without `cpu` feature".to_string(),
                        ));
                    }
                }
                BackendChoice::Metal => {
                    #[cfg(feature = "metal")]
                    {
                        let _ = (precision, cuda_device);
                        use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
                        use burn::backend::wgpu::WgpuDevice;
                        use burn::backend::{Autodiff, Wgpu};
                        type MetalFused = Wgpu<f32, i32>;
                        let device = WgpuDevice::DefaultDevice;
                        if cfg.grad_checkpoint {
                            run_benchmark::<Autodiff<MetalFused, BalancedCheckpointing>>(
                                "rust-burn-metal-fused-ckpt",
                                &cfg,
                                &shard,
                                warmup_steps,
                                bench_steps,
                                batch_size,
                                seed,
                                &device,
                            )?
                        } else {
                            run_benchmark::<Autodiff<MetalFused>>(
                                "rust-burn-metal-fused",
                                &cfg,
                                &shard,
                                warmup_steps,
                                bench_steps,
                                batch_size,
                                seed,
                                &device,
                            )?
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = (precision, cuda_device);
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

                        let device = CudaDevice::new(cuda_device);
                        match (precision, cfg.grad_checkpoint) {
                            (PrecisionChoice::Fp32, true) => {
                                run_benchmark::<Autodiff<Cuda<f32, i32>, BalancedCheckpointing>>(
                                    "rust-burn-cuda-fp32-ckpt",
                                    &cfg,
                                    &shard,
                                    warmup_steps,
                                    bench_steps,
                                    batch_size,
                                    seed,
                                    &device,
                                )?
                            }
                            (PrecisionChoice::Fp32, false) => {
                                run_benchmark::<Autodiff<Cuda<f32, i32>>>(
                                    "rust-burn-cuda-fp32",
                                    &cfg,
                                    &shard,
                                    warmup_steps,
                                    bench_steps,
                                    batch_size,
                                    seed,
                                    &device,
                                )?
                            }
                            (PrecisionChoice::Bf16, true) => {
                                run_benchmark::<Autodiff<Cuda<bf16, i32>, BalancedCheckpointing>>(
                                    "rust-burn-cuda-bf16-ckpt",
                                    &cfg,
                                    &shard,
                                    warmup_steps,
                                    bench_steps,
                                    batch_size,
                                    seed,
                                    &device,
                                )?
                            }
                            (PrecisionChoice::Bf16, false) => {
                                run_benchmark::<Autodiff<Cuda<bf16, i32>>>(
                                    "rust-burn-cuda-bf16",
                                    &cfg,
                                    &shard,
                                    warmup_steps,
                                    bench_steps,
                                    batch_size,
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
            println!(
                "bench [{}]: B={} L={} first_step={:.1}ms mean_step={:.1}ms tok/s={:.1} loss={:.4}->{:.4}",
                report.backend,
                report.batch_size,
                report.seq_len,
                report.first_step_ms,
                report.mean_step_ms,
                report.tokens_per_sec,
                report.first_loss,
                report.last_loss
            );
            Ok(())
        }
    }
}
