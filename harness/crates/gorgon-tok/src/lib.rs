//! Cross-platform Rust byte-level BPE tokenizer, pure-Rust Parquet reader,
//! deterministic SplitMix64 FIM transformer, and uint16 shard / repo-DAG packer.

pub mod bpe;
pub mod fim;
pub mod format;
pub mod packing;
pub mod parquet;
pub mod pretokenizer;
pub mod tokenizer;
pub mod trainer;

pub use bpe::Bpe;
pub use fim::{FimMode, FimOptions, FimStats, SplitMix64};
pub use format::{TokenizerError, TokenizerFormat};
pub use packing::{Manifest, PackedDoc, PackingError, RepoFileEntry, RepoProject, ShardInfo};
pub use parquet::{read_string_column, ParquetError};
pub use pretokenizer::pretokenize;
pub use tokenizer::{Tokenizer, FILE_SEP_TOKEN, REPO_NAME_TOKEN};
pub use trainer::train;
