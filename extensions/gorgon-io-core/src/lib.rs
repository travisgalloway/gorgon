//! Pure-Rust Cloudflare R2 (`object_store`) and zero-copy `MmapShard` I/O primitives.
//!
//! Shared between the Python PyO3 binding crate (`extensions/gorgon-io`) and the
//! Rust training harness (`harness/crates/gorgon-train`).

pub mod r2;
pub mod shard;
