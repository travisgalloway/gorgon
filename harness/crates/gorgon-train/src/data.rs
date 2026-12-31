//! Deterministic packed token shard loader, R2 streaming shard loader with local
//! ring-buffer prefetch, WSD decay-phase replay mixer, and length curriculum scheduler.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use gorgon_io_core::shard::{
    download_s3_uri_to_file, read_s3_uri_bytes, MmapShard, ShardDtype, DEFAULT_RANGE_CHUNK_BYTES,
    DEFAULT_RANGE_CONCURRENCY,
};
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

/// Serializable cursor state for byte-exact training resume across local shards,
/// multi-shard R2 streams, and WSD decay-phase replay.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StreamState {
    #[serde(default)]
    pub shard_idx: usize,
    pub cursor: usize,
    pub epoch: usize,
    #[serde(default)]
    pub replay_cursor: usize,
    #[serde(default)]
    pub replay_epoch: usize,
}

/// Deterministic sequential loader over a packed `uint16`/`uint32` `.bin` shard.
pub struct PackedLoader {
    path: PathBuf,
    shard: MmapShard,
    vocab_size: usize,
    seq_len: usize,
    batch_size: usize,
    n_tokens: usize,
    n_chunks: usize,
    cursor: usize,
    epoch: usize,
    dp_rank: usize,
    world_size: usize,
}

impl PackedLoader {
    pub fn open(path: &Path, vocab_size: usize, seq_len: usize, batch_size: usize) -> Result<Self> {
        let dtype = if vocab_size < 65_536 {
            ShardDtype::Uint16
        } else {
            ShardDtype::Uint32
        };
        let file_bytes = fs::metadata(path)?.len() as usize;
        let itemsize = dtype.itemsize();
        let n_tokens = file_bytes / itemsize;
        let shard = MmapShard::open(path, dtype, n_tokens)?;
        let n_chunks = compute_chunks(n_tokens, seq_len);
        if n_chunks < batch_size {
            return Err(TrainError::Invalid(format!(
                "shard {} has {} chunks (stride={}), fewer than batch_size={}",
                path.display(),
                n_chunks,
                seq_len + 1,
                batch_size
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            shard,
            vocab_size,
            seq_len,
            batch_size,
            n_tokens,
            n_chunks,
            cursor: 0,
            epoch: 0,
            dp_rank: 0,
            world_size: 1,
        })
    }

    /// Enable data-parallel rank sharding (`dp_rank` in `0..world_size`).
    ///
    /// Rank `r` consumes contiguous `batch_size` blocks offset by `r * batch_size` and
    /// advances by `world_size * batch_size` per call, so `world_size=W, batch_size=B`
    /// covers the exact same token set as `world_size=1, batch_size=B, grad_accum=W`.
    pub fn with_dp_sharding(mut self, dp_rank: usize, world_size: usize) -> Result<Self> {
        if world_size == 0 || dp_rank >= world_size {
            return Err(TrainError::Invalid(format!(
                "invalid DP sharding: dp_rank={dp_rank}, world_size={world_size}"
            )));
        }
        let min_chunks = self.batch_size * world_size;
        if self.n_chunks < min_chunks {
            return Err(TrainError::Invalid(format!(
                "shard {} has {} chunks, fewer than batch_size * world_size ({min_chunks})",
                self.path.display(),
                self.n_chunks
            )));
        }
        self.dp_rank = dp_rank;
        self.world_size = world_size;
        Ok(self)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn reconfigure(&mut self, seq_len: usize, batch_size: usize) -> Result<()> {
        if self.seq_len == seq_len && self.batch_size == batch_size {
            return Ok(());
        }
        let n_chunks = compute_chunks(self.n_tokens, seq_len);
        let min_chunks = batch_size * self.world_size.max(1);
        if n_chunks < min_chunks {
            return Err(TrainError::Invalid(format!(
                "shard {} has {} chunks (stride={}), fewer than batch_size * world_size ({min_chunks})",
                self.path.display(),
                n_chunks,
                seq_len + 1,
            )));
        }
        self.seq_len = seq_len;
        self.batch_size = batch_size;
        self.n_chunks = n_chunks;
        self.cursor = 0;
        Ok(())
    }

    pub fn state(&self) -> StreamState {
        StreamState {
            shard_idx: 0,
            cursor: self.cursor,
            epoch: self.epoch,
            replay_cursor: 0,
            replay_epoch: 0,
        }
    }

    pub fn load_state(&mut self, state: &StreamState) {
        self.cursor = state.cursor % self.n_chunks.max(1);
        self.epoch = state.epoch;
    }

    /// Read the next deterministic microbatch, wrapping cleanly at epoch boundary.
    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let mut chunk_indices = Vec::with_capacity(self.batch_size);
        if self.world_size <= 1 {
            for _ in 0..self.batch_size {
                if self.cursor >= self.n_chunks {
                    self.cursor = 0;
                    self.epoch += 1;
                }
                chunk_indices.push(self.cursor);
                self.cursor += 1;
            }
        } else {
            let group_span = self.batch_size * self.world_size;
            let rank_offset = self.dp_rank * self.batch_size;
            for i in 0..self.batch_size {
                let idx = (self.cursor + rank_offset + i) % self.n_chunks;
                chunk_indices.push(idx);
            }
            self.cursor += group_span;
            if self.cursor >= self.n_chunks {
                self.cursor %= self.n_chunks;
                self.epoch += 1;
            }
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

fn compute_chunks(n_tokens: usize, seq_len: usize) -> usize {
    let stride = seq_len + 1;
    if seq_len == 0 || n_tokens < stride {
        0
    } else {
        n_tokens / stride
    }
}

/// One shard entry inside an R2/local streaming `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardEntry {
    /// Relative key (joined under the manifest prefix) or absolute `s3://` / file path.
    pub path: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ShardManifest {
    shards: Vec<ShardEntry>,
}

enum ShardBackend {
    R2 { base_uri: String },
    LocalDir { root: PathBuf },
}

/// Multi-shard streaming loader with a bounded local ring-buffer prefetch cache
/// and deterministic `StreamState` (`shard_idx`, `cursor`, `epoch`) resume.
///
/// Accepts either an `s3://bucket/prefix` URI (reading `<prefix>/manifest.json`
/// and streaming shards via `gorgon-io-core`) or a local directory containing
/// `manifest.json` or sorted `*.bin` files.
pub struct R2StreamingLoader {
    backend: ShardBackend,
    entries: Vec<ShardEntry>,
    cache_dir: PathBuf,
    prefetch_ahead: usize,
    vocab_size: usize,
    seq_len: usize,
    batch_size: usize,
    dp_rank: usize,
    world_size: usize,
    shard_idx: usize,
    epoch: usize,
    active: Option<PackedLoader>,
    /// Ring buffer of local cached shard paths indexed by `shard_idx`.
    ring: VecDeque<(usize, PathBuf)>,
    /// In-flight background prefetch handles keyed by `shard_idx`.
    inflight: BTreeMap<usize, (mpsc::Receiver<Result<PathBuf>>, JoinHandle<()>)>,
}

impl R2StreamingLoader {
    pub fn open(
        source: &str,
        cache_dir: &Path,
        prefetch_ahead: usize,
        vocab_size: usize,
        seq_len: usize,
        batch_size: usize,
    ) -> Result<Self> {
        fs::create_dir_all(cache_dir)?;
        let (backend, entries) = if source.starts_with("s3://") {
            let base = source.trim_end_matches('/').to_string();
            let manifest_uri = format!("{base}/manifest.json");
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let raw = rt.block_on(read_s3_uri_bytes(&manifest_uri, None, 3, 250))?;
            let manifest: ShardManifest = serde_json::from_slice(&raw)
                .map_err(|e| TrainError::Invalid(format!("invalid R2 manifest.json: {e}")))?;
            (ShardBackend::R2 { base_uri: base }, manifest.shards)
        } else {
            let root = PathBuf::from(source);
            let manifest_path = root.join("manifest.json");
            let entries = if manifest_path.exists() {
                let raw = fs::read(&manifest_path)?;
                let manifest: ShardManifest = serde_json::from_slice(&raw)
                    .map_err(|e| TrainError::Invalid(format!("invalid manifest.json: {e}")))?;
                manifest.shards
            } else {
                let mut bins: Vec<String> = fs::read_dir(&root)?
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("bin"))
                    .map(|e| e.file_name().to_string_lossy().to_string())
                    .collect();
                bins.sort();
                bins.into_iter()
                    .map(|path| ShardEntry {
                        path,
                        bytes: None,
                        sha256: None,
                    })
                    .collect()
            };
            (ShardBackend::LocalDir { root }, entries)
        };

        if entries.is_empty() {
            return Err(TrainError::Invalid(format!(
                "streaming shard source '{source}' contains no shards"
            )));
        }

        let mut loader = Self {
            backend,
            entries,
            cache_dir: cache_dir.to_path_buf(),
            prefetch_ahead: prefetch_ahead.max(1),
            vocab_size,
            seq_len,
            batch_size,
            dp_rank: 0,
            world_size: 1,
            shard_idx: 0,
            epoch: 0,
            active: None,
            ring: VecDeque::new(),
            inflight: BTreeMap::new(),
        };
        loader.schedule_prefetches();
        loader.activate_current_shard(0)?;
        Ok(loader)
    }

    /// Configure rank/world_size data-parallel sharding across all streamed shards.
    pub fn with_dp_sharding(mut self, dp_rank: usize, world_size: usize) -> Result<Self> {
        if world_size == 0 || dp_rank >= world_size {
            return Err(TrainError::Invalid(format!(
                "invalid DP sharding for R2StreamingLoader: dp_rank={dp_rank}, world_size={world_size}"
            )));
        }
        self.dp_rank = dp_rank;
        self.world_size = world_size;
        if let Some(active) = self.active.take() {
            self.active = Some(active.with_dp_sharding(dp_rank, world_size)?);
        }
        Ok(self)
    }

    pub fn num_shards(&self) -> usize {
        self.entries.len()
    }

    pub fn cached_ring_len(&self) -> usize {
        self.ring.len()
    }

    fn cache_path_for(&self, idx: usize) -> PathBuf {
        self.cache_dir.join(format!("shard_{idx:06}.bin"))
    }

    fn is_valid_cached_file(path: &Path, entry: &ShardEntry) -> bool {
        let Ok(meta) = fs::metadata(path) else {
            return false;
        };
        if meta.len() == 0 {
            return false;
        }
        if let Some(expected) = entry.bytes {
            if meta.len() != expected {
                return false;
            }
        }
        true
    }

    fn schedule_prefetches(&mut self) {
        let n = self.entries.len();
        let max_ring = self.prefetch_ahead + 1;
        for offset in 0..=self.prefetch_ahead {
            if offset >= n {
                break;
            }
            let target = (self.shard_idx + offset) % n;
            let dst = self.cache_path_for(target);
            if Self::is_valid_cached_file(&dst, &self.entries[target])
                || self.inflight.contains_key(&target)
            {
                continue;
            }
            let entry = self.entries[target].clone();
            let (tx, rx) = mpsc::channel();
            let handle = match &self.backend {
                ShardBackend::R2 { base_uri } => {
                    let uri = if entry.path.starts_with("s3://") {
                        entry.path.clone()
                    } else {
                        format!("{base_uri}/{}", entry.path.trim_start_matches('/'))
                    };
                    let dst_c = dst.clone();
                    thread::spawn(move || {
                        let res = (|| -> Result<PathBuf> {
                            let rt = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()?;
                            rt.block_on(download_s3_uri_to_file(
                                &uri,
                                &dst_c,
                                None,
                                entry.bytes,
                                entry.sha256.as_deref(),
                                DEFAULT_RANGE_CHUNK_BYTES,
                                DEFAULT_RANGE_CONCURRENCY,
                                3,
                                250,
                            ))?;
                            Ok(dst_c)
                        })();
                        let _ = tx.send(res);
                    })
                }
                ShardBackend::LocalDir { root } => {
                    let src = root.join(&entry.path);
                    let dst_c = dst.clone();
                    let tmp_c = self
                        .cache_dir
                        .join(format!(".tmp-shard-{}-{target:06}.bin", std::process::id()));
                    thread::spawn(move || {
                        let res = (|| -> Result<PathBuf> {
                            fs::copy(&src, &tmp_c)?;
                            fs::rename(&tmp_c, &dst_c)?;
                            Ok(dst_c)
                        })();
                        let _ = tx.send(res);
                    })
                }
            };
            self.inflight.insert(target, (rx, handle));
        }

        // Evict stale cached shards outside the active ring window.
        while self.ring.len() > max_ring {
            if let Some((old_idx, old_path)) = self.ring.pop_front() {
                if old_idx != self.shard_idx {
                    let _ = fs::remove_file(&old_path);
                } else {
                    self.ring.push_back((old_idx, old_path));
                    break;
                }
            }
        }
    }

    fn wait_for_shard(&mut self, idx: usize) -> Result<PathBuf> {
        let dst = self.cache_path_for(idx);
        if let Some((rx, handle)) = self.inflight.remove(&idx) {
            let res = rx.recv().map_err(|e| {
                TrainError::Invalid(format!(
                    "prefetch worker channel closed for shard {idx}: {e}"
                ))
            })?;
            let _ = handle.join();
            let path = res?;
            if !self.ring.iter().any(|(i, _)| *i == idx) {
                self.ring.push_back((idx, path.clone()));
            }
            return Ok(path);
        }
        if Self::is_valid_cached_file(&dst, &self.entries[idx]) {
            if !self.ring.iter().any(|(i, _)| *i == idx) {
                self.ring.push_back((idx, dst.clone()));
            }
            return Ok(dst);
        }
        self.schedule_prefetches();
        if let Some((rx, handle)) = self.inflight.remove(&idx) {
            let res = rx.recv().map_err(|e| {
                TrainError::Invalid(format!(
                    "prefetch worker channel closed for shard {idx}: {e}"
                ))
            })?;
            let _ = handle.join();
            let path = res?;
            if !self.ring.iter().any(|(i, _)| *i == idx) {
                self.ring.push_back((idx, path.clone()));
            }
            Ok(path)
        } else {
            Err(TrainError::Invalid(format!(
                "failed to materialize shard {idx}"
            )))
        }
    }

    fn activate_current_shard(&mut self, cursor: usize) -> Result<()> {
        // Release previous mmap before evicting old shards from ring buffer.
        self.active = None;
        let path = self.wait_for_shard(self.shard_idx)?;
        let mut loader = PackedLoader::open(&path, self.vocab_size, self.seq_len, self.batch_size)?;
        if self.world_size > 1 {
            loader = loader.with_dp_sharding(self.dp_rank, self.world_size)?;
        }
        loader.cursor = cursor % loader.n_chunks.max(1);
        self.active = Some(loader);
        self.schedule_prefetches();
        Ok(())
    }

    pub fn reconfigure(&mut self, seq_len: usize, batch_size: usize) -> Result<()> {
        if self.seq_len == seq_len && self.batch_size == batch_size {
            return Ok(());
        }
        self.seq_len = seq_len;
        self.batch_size = batch_size;
        if let Some(ref mut loader) = self.active {
            loader.reconfigure(seq_len, batch_size)?;
        }
        Ok(())
    }

    pub fn state(&self) -> StreamState {
        let cursor = self.active.as_ref().map(|l| l.cursor).unwrap_or(0);
        StreamState {
            shard_idx: self.shard_idx,
            cursor,
            epoch: self.epoch,
            replay_cursor: 0,
            replay_epoch: 0,
        }
    }

    pub fn load_state(&mut self, state: &StreamState) -> Result<()> {
        let target_shard = state.shard_idx % self.entries.len();
        self.epoch = state.epoch;
        if target_shard != self.shard_idx || self.active.is_none() {
            self.shard_idx = target_shard;
            self.activate_current_shard(state.cursor)?;
        } else if let Some(ref mut loader) = self.active {
            loader.cursor = state.cursor % loader.n_chunks.max(1);
        }
        Ok(())
    }

    /// Read the next deterministic microbatch, advancing across shard boundaries seamlessly.
    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let (need_advance, n_chunks) = {
            let loader = self.active.as_ref().ok_or_else(|| {
                TrainError::Invalid("streaming loader has no active shard".into())
            })?;
            (
                loader.cursor + self.batch_size > loader.n_chunks,
                loader.n_chunks,
            )
        };
        if need_advance && n_chunks > 0 {
            let prev_idx = self.shard_idx;
            self.shard_idx = (self.shard_idx + 1) % self.entries.len();
            if self.shard_idx == 0 {
                self.epoch += 1;
            }
            self.activate_current_shard(0)?;
            // Evict the just-finished shard if there are more shards than the ring size.
            if self.entries.len() > self.prefetch_ahead + 1 {
                if let Some(pos) = self.ring.iter().position(|(i, _)| *i == prev_idx) {
                    if let Some((_, old_path)) = self.ring.remove(pos) {
                        let _ = fs::remove_file(&old_path);
                    }
                }
            }
        }
        let loader = self
            .active
            .as_mut()
            .ok_or_else(|| TrainError::Invalid("streaming loader has no active shard".into()))?;
        loader.next_batch()
    }
}

impl Drop for R2StreamingLoader {
    fn drop(&mut self) {
        self.active = None;
        for (_, (_, handle)) in std::mem::take(&mut self.inflight) {
            let _ = handle.join();
        }
    }
}

/// Unified primary data source supporting either a single local `.bin` shard or an
/// R2 / multi-shard streaming source.
pub enum DataSource {
    Local(PackedLoader),
    Streaming(Box<R2StreamingLoader>),
}

impl DataSource {
    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        match self {
            Self::Local(l) => l.next_batch(),
            Self::Streaming(s) => s.next_batch(),
        }
    }

    pub fn reconfigure(&mut self, seq_len: usize, batch_size: usize) -> Result<()> {
        match self {
            Self::Local(l) => l.reconfigure(seq_len, batch_size),
            Self::Streaming(s) => s.reconfigure(seq_len, batch_size),
        }
    }

    pub fn state(&self) -> StreamState {
        match self {
            Self::Local(l) => l.state(),
            Self::Streaming(s) => s.state(),
        }
    }

    pub fn load_state(&mut self, state: &StreamState) -> Result<()> {
        match self {
            Self::Local(l) => {
                l.load_state(state);
                Ok(())
            }
            Self::Streaming(s) => s.load_state(state),
        }
    }
}

/// Deterministic WSD decay-phase replay mixer (`--replay-data-dir` + `--decay-replay-ratio`).
///
/// Outside the decay phase (or when `ratio == 0.0`), draws strictly from `primary`.
/// During the decay phase (`in_decay == true`), deterministically draws a replay batch
/// whenever `((decay_step + 1) * ratio).floor() > (decay_step * ratio).floor()`.
pub struct ReplayMixer {
    primary: DataSource,
    replay: Option<PackedLoader>,
    ratio: f64,
}

impl ReplayMixer {
    pub fn new(primary: DataSource, replay: Option<PackedLoader>, ratio: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&ratio) {
            return Err(TrainError::Invalid(format!(
                "decay_replay_ratio must be in [0.0, 1.0], got {ratio}"
            )));
        }
        Ok(Self {
            primary,
            replay,
            ratio,
        })
    }

    /// Resolve a replay `.bin` path from either a direct file or a directory containing `train.bin` / first `.bin`.
    pub fn open_replay_dir(
        replay_dir: &Path,
        vocab_size: usize,
        seq_len: usize,
        batch_size: usize,
    ) -> Result<PackedLoader> {
        let shard_path = if replay_dir.is_file() {
            replay_dir.to_path_buf()
        } else {
            let direct = replay_dir.join("train.bin");
            if direct.exists() {
                direct
            } else {
                let mut bins: Vec<PathBuf> = fs::read_dir(replay_dir)?
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("bin"))
                    .collect();
                bins.sort();
                bins.into_iter().next().ok_or_else(|| {
                    TrainError::Invalid(format!(
                        "no .bin shard found in replay dir {}",
                        replay_dir.display()
                    ))
                })?
            }
        };
        PackedLoader::open(&shard_path, vocab_size, seq_len, batch_size)
    }

    pub fn should_use_replay(&self, in_decay: bool, decay_micro_idx: usize) -> bool {
        if !in_decay || self.replay.is_none() || self.ratio <= 0.0 {
            return false;
        }
        if self.ratio >= 1.0 {
            return true;
        }
        let prev = (decay_micro_idx as f64 * self.ratio).floor() as usize;
        let next = ((decay_micro_idx + 1) as f64 * self.ratio).floor() as usize;
        next > prev
    }

    pub fn next_batch(&mut self, in_decay: bool, decay_micro_idx: usize) -> Result<TokenBatch> {
        if self.should_use_replay(in_decay, decay_micro_idx) {
            if let Some(ref mut rep) = self.replay {
                return rep.next_batch();
            }
        }
        self.primary.next_batch()
    }

    pub fn reconfigure(&mut self, seq_len: usize, batch_size: usize) -> Result<()> {
        self.primary.reconfigure(seq_len, batch_size)?;
        if let Some(ref mut rep) = self.replay {
            rep.reconfigure(seq_len, batch_size)?;
        }
        Ok(())
    }

    pub fn state(&self) -> StreamState {
        let mut st = self.primary.state();
        if let Some(ref rep) = self.replay {
            let rst = rep.state();
            st.replay_cursor = rst.cursor;
            st.replay_epoch = rst.epoch;
        }
        st
    }

    pub fn load_state(&mut self, state: &StreamState) -> Result<()> {
        self.primary.load_state(state)?;
        if let Some(ref mut rep) = self.replay {
            rep.load_state(&StreamState {
                shard_idx: 0,
                cursor: state.replay_cursor,
                epoch: state.replay_epoch,
                replay_cursor: 0,
                replay_epoch: 0,
            });
        }
        Ok(())
    }
}

/// One length curriculum stage: `(seq_len, batch_size)` held for `steps` optimizer steps.
#[derive(Debug, Clone, PartialEq)]
pub struct CurriculumStage {
    pub index: usize,
    pub until_frac: f64,
    pub seq_len: usize,
    pub batch_size: usize,
    pub steps: usize,
}

/// Ordered sequence of length curriculum stages matching `src/train/curriculum.py`.
///
/// Spec syntax: `'until_frac:seq_len[:batch_size],...'` (e.g. `'0.3:256:8,0.7:512:4,1.0:1024:2'`).
#[derive(Debug, Clone)]
pub struct LengthCurriculum {
    pub stages: Vec<CurriculumStage>,
    first_steps: Vec<usize>,
}

impl LengthCurriculum {
    pub fn parse(
        spec: &str,
        base_seq_len: usize,
        base_batch_size: usize,
        total_steps: usize,
    ) -> Result<Self> {
        let parts: Vec<&str> = spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(TrainError::Invalid("empty --curriculum spec".into()));
        }
        let mut parsed = Vec::with_capacity(parts.len());
        let mut prev_frac = 0.0f64;
        for (i, part) in parts.iter().enumerate() {
            let fields: Vec<&str> = part.split(':').map(str::trim).collect();
            if fields.len() != 2 && fields.len() != 3 {
                return Err(TrainError::Invalid(format!(
                    "invalid curriculum stage '{part}': expected 'until_frac:seq_len[:batch_size]'"
                )));
            }
            let until_frac: f64 = fields[0].parse().map_err(|_| {
                TrainError::Invalid(format!("invalid until_frac '{}' in '{part}'", fields[0]))
            })?;
            let seq_len: usize = fields[1].parse().map_err(|_| {
                TrainError::Invalid(format!("invalid seq_len '{}' in '{part}'", fields[1]))
            })?;
            let batch_size: usize = if fields.len() == 3 {
                fields[2].parse().map_err(|_| {
                    TrainError::Invalid(format!("invalid batch_size '{}' in '{part}'", fields[2]))
                })?
            } else {
                ((base_seq_len * base_batch_size) / seq_len.max(1)).max(1)
            };
            if until_frac <= prev_frac || until_frac > 1.0 + 1e-9 {
                return Err(TrainError::Invalid(format!(
                    "curriculum until_frac must be strictly increasing in (0, 1], got {until_frac} after {prev_frac}"
                )));
            }
            if seq_len == 0 || batch_size == 0 {
                return Err(TrainError::Invalid(format!(
                    "curriculum stage {i} requires seq_len > 0 and batch_size > 0"
                )));
            }
            parsed.push((until_frac.min(1.0), seq_len, batch_size));
            prev_frac = until_frac;
        }
        if (prev_frac - 1.0).abs() > 1e-6 {
            return Err(TrainError::Invalid(format!(
                "final curriculum stage must end at until_frac=1.0, got {prev_frac}"
            )));
        }

        let mut stages = Vec::with_capacity(parsed.len());
        let mut first_steps = Vec::with_capacity(parsed.len());
        let mut acc = 0usize;
        let last_idx = parsed.len() - 1;
        for (i, (until_frac, seq_len, batch_size)) in parsed.into_iter().enumerate() {
            let target_end = if i == last_idx {
                total_steps
            } else {
                ((total_steps as f64) * until_frac).round() as usize
            };
            let steps = target_end.saturating_sub(acc).max(1);
            first_steps.push(acc);
            stages.push(CurriculumStage {
                index: i,
                until_frac,
                seq_len,
                batch_size,
                steps,
            });
            acc += steps;
        }

        Ok(Self {
            stages,
            first_steps,
        })
    }

    pub fn total_steps(&self) -> usize {
        self.stages.iter().map(|s| s.steps).sum()
    }

    pub fn stage_index_at(&self, step: usize) -> usize {
        let pos = self.first_steps.partition_point(|&s| s <= step);
        pos.saturating_sub(1).min(self.stages.len() - 1)
    }

    pub fn stage_at(&self, step: usize) -> &CurriculumStage {
        &self.stages[self.stage_index_at(step)]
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
    fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn r2_streaming_loader_multi_shard_resume_and_ring_buffer_eviction() {
        let src = tempdir().unwrap();
        let cache = tempdir().unwrap();
        // 4 shards, each with 10 chunks of stride 17 (170 tokens) -> 2 batches of B=4 per shard
        for i in 0..4 {
            let p = src.path().join(format!("train_{i:02}.bin"));
            write_synthetic_u16_shard(&p, 170, 256, 100 + i as u64).unwrap();
        }

        let mut full =
            R2StreamingLoader::open(src.path().to_str().unwrap(), cache.path(), 1, 256, 16, 4)
                .unwrap();
        assert_eq!(full.num_shards(), 4);

        let mut all_batches = Vec::new();
        let mut mid_state = None;
        for step in 0..10 {
            if step == 5 {
                mid_state = Some(full.state());
            }
            all_batches.push(full.next_batch().unwrap());
        }
        // Ring buffer evicts consumed shards beyond prefetch_ahead + 1
        assert!(full.cached_ring_len() <= 2);

        // Resume from step 5 into a fresh cache dir and verify exact token identity across shards
        let cache2 = tempdir().unwrap();
        let mut resumed =
            R2StreamingLoader::open(src.path().to_str().unwrap(), cache2.path(), 1, 256, 16, 4)
                .unwrap();
        let saved = mid_state.unwrap();
        assert!(saved.shard_idx > 0, "expected shard_idx to advance");
        resumed.load_state(&saved).unwrap();
        for expected in &all_batches[5..] {
            let got = resumed.next_batch().unwrap();
            assert_eq!(got.inputs, expected.inputs);
            assert_eq!(got.targets, expected.targets);
        }
    }

    #[test]
    fn wsd_decay_replay_mixing_ratio_and_deterministic_resume() {
        let dir = tempdir().unwrap();
        let main_p = dir.path().join("main.bin");
        let rep_p = dir.path().join("replay.bin");
        write_synthetic_u16_shard(&main_p, 1024, 128, 1).unwrap();
        // Distinct token range [128..256) in replay shard to detect replay vs primary cleanly
        let mut rep_bytes = Vec::with_capacity(1024 * 2);
        for i in 0..1024u16 {
            rep_bytes.extend_from_slice(&(128 + (i % 128)).to_le_bytes());
        }
        fs::write(&rep_p, rep_bytes).unwrap();

        let primary = DataSource::Local(PackedLoader::open(&main_p, 256, 16, 2).unwrap());
        let replay = PackedLoader::open(&rep_p, 256, 16, 2).unwrap();
        let mut mixer = ReplayMixer::new(primary, Some(replay), 0.25).unwrap();

        // Outside decay: 0% replay
        for i in 0..8 {
            let b = mixer.next_batch(false, i).unwrap();
            assert!(b.inputs.iter().all(|&t| t < 128));
        }

        // Inside decay: exactly 25% replay (5 of 20 batches)
        let mut replay_hits = 0usize;
        let mut saved_state = None;
        let mut tail_expected = Vec::new();
        for i in 0..20 {
            if i == 10 {
                saved_state = Some(mixer.state());
            }
            let b = mixer.next_batch(true, i).unwrap();
            let is_rep = b.inputs.iter().all(|&t| t >= 128);
            if is_rep {
                replay_hits += 1;
            }
            if i >= 10 {
                tail_expected.push(b);
            }
        }
        assert_eq!(replay_hits, 5);

        // Resume at i=10 and verify exact replay + primary trajectory
        let primary2 = DataSource::Local(PackedLoader::open(&main_p, 256, 16, 2).unwrap());
        let replay2 = PackedLoader::open(&rep_p, 256, 16, 2).unwrap();
        let mut mixer2 = ReplayMixer::new(primary2, Some(replay2), 0.25).unwrap();
        mixer2.load_state(&saved_state.unwrap()).unwrap();
        for (offset, exp) in tail_expected.iter().enumerate() {
            let got = mixer2.next_batch(true, 10 + offset).unwrap();
            assert_eq!(got.inputs, exp.inputs);
            assert_eq!(got.targets, exp.targets);
        }
    }

    #[test]
    fn curriculum_stage_parsing_and_boundary_transitions() {
        let cur = LengthCurriculum::parse("0.3:32:8,0.7:64,1.0:128:2", 128, 2, 20).unwrap();
        assert_eq!(cur.stages.len(), 3);
        assert_eq!(cur.stages[0].seq_len, 32);
        assert_eq!(cur.stages[0].batch_size, 8);
        assert_eq!(cur.stages[1].seq_len, 64);
        assert_eq!(cur.stages[1].batch_size, 4); // auto-scaled (128 * 2) / 64 = 4
        assert_eq!(cur.stages[2].seq_len, 128);
        assert_eq!(cur.stages[2].batch_size, 2);
        assert_eq!(cur.total_steps(), 20);

        assert_eq!(cur.stage_index_at(0), 0);
        assert_eq!(cur.stage_index_at(5), 0);
        assert_eq!(cur.stage_index_at(6), 1);
        assert_eq!(cur.stage_index_at(13), 1);
        assert_eq!(cur.stage_index_at(14), 2);
        assert_eq!(cur.stage_index_at(19), 2);
    }

    #[test]
    fn packed_loader_dp_sharding_rejects_small_shard() {
        let dir = tempdir().unwrap();
        let shard = dir.path().join("tiny.bin");
        // 100 tokens with seq_len=16 (stride=17) -> 5 chunks; batch_size=4, world_size=2 needs 8
        write_synthetic_u16_shard(&shard, 100, 64, 1).unwrap();
        let loader = PackedLoader::open(&shard, 64, 16, 4).unwrap();
        assert!(loader.with_dp_sharding(0, 2).is_err());
    }
}
