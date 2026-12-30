//! Deterministic packed token shard loader matching `src/data/loader.py`.

use std::path::Path;

use gorgon_io_core::shard::{MmapShard, ShardDtype};
use serde::{Deserialize, Serialize};

use crate::{Result, TrainError};

/// One `(inputs, targets)` microbatch of shape `[batch_size, seq_len]` with optional document `seg_ids`.
#[derive(Debug, Clone)]
pub struct TokenBatch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub inputs: Vec<i64>,
    pub targets: Vec<i64>,
    pub seg_ids: Option<Vec<Vec<i32>>>,
}

/// Serializable cursor state for byte-exact training resume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamState {
    pub cursor: usize,
    pub epoch: usize,
}

/// Deterministic sequential loader over a packed `uint16`/`uint32` `.bin` shard.
pub struct PackedLoader {
    shard: MmapShard,
    vocab_size: usize,
    seq_len: usize,
    batch_size: usize,
    n_chunks: usize,
    cursor: usize,
    epoch: usize,
}

impl PackedLoader {
    pub fn open(path: &Path, vocab_size: usize, seq_len: usize, batch_size: usize) -> Result<Self> {
        let dtype = if vocab_size < 65_536 {
            ShardDtype::Uint16
        } else {
            ShardDtype::Uint32
        };
        let file_bytes = std::fs::metadata(path)?.len() as usize;
        let itemsize = dtype.itemsize();
        let n_tokens = file_bytes / itemsize;
        let shard = MmapShard::open(path, dtype, n_tokens)?;
        let stride = seq_len + 1;
        let n_chunks = if seq_len == 0 || n_tokens < stride {
            0
        } else {
            n_tokens / stride
        };
        if n_chunks < batch_size {
            return Err(TrainError::Invalid(format!(
                "shard {} has {} chunks (stride={}), fewer than batch_size={}",
                path.display(),
                n_chunks,
                stride,
                batch_size
            )));
        }
        Ok(Self {
            shard,
            vocab_size,
            seq_len,
            batch_size,
            n_chunks,
            cursor: 0,
            epoch: 0,
        })
    }

    pub fn state(&self) -> StreamState {
        StreamState {
            cursor: self.cursor,
            epoch: self.epoch,
        }
    }

    pub fn load_state(&mut self, state: &StreamState) {
        self.cursor = state.cursor % self.n_chunks.max(1);
        self.epoch = state.epoch;
    }

    /// Read the next deterministic microbatch, wrapping cleanly at epoch boundary.
    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let mut chunk_indices = Vec::with_capacity(self.batch_size);
        for _ in 0..self.batch_size {
            if self.cursor >= self.n_chunks {
                self.cursor = 0;
                self.epoch += 1;
            }
            chunk_indices.push(self.cursor);
            self.cursor += 1;
        }
        let mut inputs = vec![0i64; self.batch_size * self.seq_len];
        let mut targets = vec![0i64; self.batch_size * self.seq_len];
        self.shard.fill_batch_into(
            &chunk_indices,
            self.seq_len + 1,
            Some(self.vocab_size as i64),
            &mut inputs,
            &mut targets,
        )?;
        Ok(TokenBatch {
            batch_size: self.batch_size,
            seq_len: self.seq_len,
            inputs,
            targets,
            seg_ids: None,
        })
    }
}

/// Generate a deterministic synthetic `uint16` packed shard for unit/smoke tests.
pub fn write_synthetic_u16_shard(
    path: &Path,
    n_tokens: usize,
    vocab_size: usize,
    seed: u64,
) -> Result<()> {
    let mut state = seed.wrapping_add(0x1234_5678_9abc_def0);
    let mut bytes = Vec::with_capacity(n_tokens * 2);
    for _ in 0..n_tokens {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let tok = ((state >> 33) as usize % vocab_size) as u16;
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}
