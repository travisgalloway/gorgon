//! CLI entry point for `gorgon-train`.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use gorgon_train::ModelConfig;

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
    /// Run a local CPU fp32 training loop on a packed `.bin` shard.
    #[cfg(feature = "cpu")]
    Train {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        shard: PathBuf,
        #[arg(long, default_value_t = 50)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 3e-4)]
        lr: f64,
        #[arg(long, default_value_t = 1.0)]
        grad_clip: f32,
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        #[arg(long, default_value_t = 0.999)]
        beta2: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Optional initial `weights.safetensors` to load before step 0 (for Python parity).
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Optional path to write final portable `weights.safetensors`.
        #[arg(long)]
        out_weights: Option<PathBuf>,
    },
}

fn main() -> gorgon_train::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { config } => {
            let cfg = ModelConfig::from_file(&config)?;
            println!(
                "gorgon-train: loaded {} (d_model={}, n_layers={}, d_state={}, vocab_size={}, precision={})",
                config.display(),
                cfg.d_model,
                cfg.n_layers,
                cfg.d_state,
                cfg.vocab_size,
                cfg.precision
            );
            Ok(())
        }
        #[cfg(feature = "cpu")]
        Command::Train {
            config,
            shard,
            steps,
            batch_size,
            lr,
            grad_clip,
            weight_decay,
            beta2,
            seed,
            init_weights,
            out_weights,
        } => {
            use burn::backend::{Autodiff, NdArray};
            use gorgon_train::data::PackedLoader;
            use gorgon_train::model::GorgonMambaLm;
            use gorgon_train::optim::{build_adamw, train_step, CosineSchedule};

            type CpuAd = Autodiff<NdArray<f32>>;
            let cfg = ModelConfig::from_file(&config)?;
            let device = Default::default();
            let mut model = GorgonMambaLm::<CpuAd>::init(&cfg, seed, &device);
            if let Some(ref wpath) = init_weights {
                let bytes = std::fs::read(wpath)?;
                model.load_safetensors_bytes(&bytes, &device)?;
            }

            let mut loader = PackedLoader::open(&shard, cfg.vocab_size, cfg.seq_len, batch_size)?;
            let mut optim = build_adamw(weight_decay, beta2).init();
            let sched = CosineSchedule::new(lr, (steps / 6).max(1), steps);

            for step in 0..steps {
                let batch = loader.next_batch()?;
                let step_lr = sched.lr_at(step);
                let (next_model, loss) =
                    train_step(model, &mut optim, &batch, step_lr, grad_clip, &device);
                model = next_model;
                println!("step={step} lr={step_lr:.6e} loss={loss:.6}");
            }

            if let Some(ref out_path) = out_weights {
                let bytes = model.to_safetensors_bytes()?;
                std::fs::write(out_path, bytes)?;
            }
            Ok(())
        }
    }
}
