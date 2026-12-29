//! CLI entry point for `gorgon-train`.

use std::path::PathBuf;

use clap::Parser;
use gorgon_train::ModelConfig;

#[derive(Debug, Parser)]
#[command(
    name = "gorgon-train",
    about = "Local-first Rust training harness for Gorgon"
)]
struct Cli {
    /// Path to a Gorgon model config (`.yaml` or `.config.json`).
    #[arg(long)]
    config: PathBuf,
}

fn main() -> gorgon_train::Result<()> {
    let cli = Cli::parse();
    let cfg = ModelConfig::from_file(&cli.config)?;
    println!(
        "gorgon-train: loaded {} (d_model={}, n_layers={}, d_state={}, vocab_size={}, precision={})",
        cli.config.display(),
        cfg.d_model,
        cfg.n_layers,
        cfg.d_state,
        cfg.vocab_size,
        cfg.precision
    );
    Ok(())
}
