//! Double-buffered crash-safe checkpointing (`slot-a`/`slot-b`/`LATEST`),
//! in-process `SIGTERM`/`SIGINT` preemption drain, and non-blocking async R2 upload.
//!
//! Mirrors `src/train/checkpoint.py::CheckpointStore` so portable weights
//! (`weights.safetensors` + `weights.safetensors.config.json`) load directly
//! into `gorgon-serve` and Python with zero conversion.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use burn::module::AutodiffModule;
use burn::optim::Optimizer;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder};
use burn::tensor::backend::{AutodiffBackend, Backend};
use gorgon_config::ModelConfig;
use gorgon_io_core::r2::{
    build_s3_store, parse_s3_uri, upload_dir_to_store, R2Config, UploadOptions,
};
use serde::{Deserialize, Serialize};

use crate::data::StreamState;
use crate::hybrid::{ActiveModel, GorgonHybridLm};
use crate::model::GorgonMambaLm;
use crate::{Result, TrainError};

/// Portable `safetensors` serialization contract shared by `GorgonMambaLm`,
/// `GorgonHybridLm`, and `ActiveModel`.
pub trait PortableModel<B: Backend> {
    fn to_portable_safetensors(&self, route_biases: &[Vec<f32>]) -> Result<Vec<u8>>;
    fn load_portable_safetensors(
        &mut self,
        bytes: &[u8],
        device: &B::Device,
    ) -> Result<Option<Vec<Vec<f32>>>>;
}

impl<B: Backend> PortableModel<B> for GorgonMambaLm<B> {
    fn to_portable_safetensors(&self, _route_biases: &[Vec<f32>]) -> Result<Vec<u8>> {
        self.to_safetensors_bytes()
    }

    fn load_portable_safetensors(
        &mut self,
        bytes: &[u8],
        device: &B::Device,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        self.load_safetensors_bytes(bytes, device)?;
        Ok(None)
    }
}

impl<B: Backend> PortableModel<B> for GorgonHybridLm<B> {
    fn to_portable_safetensors(&self, route_biases: &[Vec<f32>]) -> Result<Vec<u8>> {
        self.to_safetensors_bytes(route_biases)
    }

    fn load_portable_safetensors(
        &mut self,
        bytes: &[u8],
        device: &B::Device,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        self.load_safetensors_bytes(bytes, device)?;
        Ok(None)
    }
}

impl<B: Backend> PortableModel<B> for ActiveModel<B> {
    fn to_portable_safetensors(&self, route_biases: &[Vec<f32>]) -> Result<Vec<u8>> {
        self.to_safetensors_bytes(route_biases)
    }

    fn load_portable_safetensors(
        &mut self,
        bytes: &[u8],
        device: &B::Device,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        self.load_safetensors_bytes(bytes, device)?;
        Ok(None)
    }
}

const LATEST_FILE: &str = "LATEST";
const WEIGHTS_FILE: &str = "weights.safetensors";
const OPTIMIZER_STEM: &str = "optimizer";
const RESUME_META_FILE: &str = "resume_meta.json";

/// Active double-buffer slot name matching `src/train/checkpoint.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    SlotA,
    SlotB,
}

impl Slot {
    pub fn dir_name(self) -> &'static str {
        match self {
            Self::SlotA => "slot-a",
            Self::SlotB => "slot-b",
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::SlotA => Self::SlotB,
            Self::SlotB => Self::SlotA,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "slot-a" => Some(Self::SlotA),
            "slot-b" => Some(Self::SlotB),
            _ => None,
        }
    }
}

/// Serializable resume metadata stored alongside weights and optimizer state in each slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumeMeta {
    pub step: usize,
    pub tokens_seen: u64,
    pub stream_state: StreamState,
    pub slot: String,
    #[serde(default)]
    pub moe_biases: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    pub moe_prev_errs: Option<Vec<Vec<f32>>>,
}

/// Atomic, crash-durable file write via `.tmp-<filename>` + `sync_all()` + rename.
/// Uses the `.tmp-` prefix so `gorgon-io-core::collect_upload_plan` ignores leftover temp files.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|f| f.to_str()).unwrap_or("part");
    let tmp = parent.join(format!(".tmp-{fname}"));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Double-buffered crash-safe checkpoint store (`<root>/slot-a`, `<root>/slot-b`, `<root>/LATEST`).
pub struct CheckpointStore {
    root: PathBuf,
    next_slot: Slot,
}

impl CheckpointStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root)?;
        let latest = Self::read_latest_slot(&root)?;
        let next_slot = match latest {
            Some(slot) => slot.other(),
            None => Slot::SlotA,
        };
        Ok(Self { root, next_slot })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn read_latest_slot(root: &Path) -> Result<Option<Slot>> {
        let latest_path = root.join(LATEST_FILE);
        if !latest_path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&latest_path)?;
        Slot::parse(&raw)
            .ok_or_else(|| TrainError::Invalid(format!("corrupt LATEST pointer: '{raw}'")))
            .map(Some)
    }

    /// Return the path to the latest committed `weights.safetensors`, if any.
    pub fn latest_weights_path(&self) -> Result<Option<PathBuf>> {
        Ok(Self::read_latest_slot(&self.root)?
            .map(|slot| self.root.join(slot.dir_name()).join(WEIGHTS_FILE)))
    }

    /// Commit portable weights, `.config.json` sidecar, optimizer record, and `resume_meta.json`
    /// into the inactive slot, then atomically flip `LATEST`.
    pub fn save<B, M, O>(
        &mut self,
        model: &M,
        cfg: &ModelConfig,
        optimizer: &O,
        step: usize,
        tokens_seen: u64,
        stream_state: StreamState,
    ) -> Result<PathBuf>
    where
        B: AutodiffBackend,
        M: AutodiffModule<B> + PortableModel<B>,
        O: Optimizer<M, B>,
    {
        self.save_with_biases(model, cfg, optimizer, step, tokens_seen, stream_state, None)
    }

    /// Commit portable weights (including optional MoE routing biases), `.config.json` sidecar,
    /// optimizer record, and `resume_meta.json` into the inactive slot, then atomically flip `LATEST`.
    #[allow(clippy::too_many_arguments)]
    pub fn save_with_biases<B, M, O>(
        &mut self,
        model: &M,
        cfg: &ModelConfig,
        optimizer: &O,
        step: usize,
        tokens_seen: u64,
        stream_state: StreamState,
        moe_biases: Option<Vec<Vec<f32>>>,
    ) -> Result<PathBuf>
    where
        B: AutodiffBackend,
        M: AutodiffModule<B> + PortableModel<B>,
        O: Optimizer<M, B>,
    {
        self.save_with_moe_state(
            model,
            cfg,
            optimizer,
            step,
            tokens_seen,
            stream_state,
            moe_biases,
            None,
        )
    }

    /// Commit portable weights, optimizer record, and full MoE balancer state (`biases` + ID
    /// `prev_err`) for byte-exact hybrid MoE resume.
    #[allow(clippy::too_many_arguments)]
    pub fn save_with_moe_state<B, M, O>(
        &mut self,
        model: &M,
        cfg: &ModelConfig,
        optimizer: &O,
        step: usize,
        tokens_seen: u64,
        stream_state: StreamState,
        moe_biases: Option<Vec<Vec<f32>>>,
        moe_prev_errs: Option<Vec<Vec<f32>>>,
    ) -> Result<PathBuf>
    where
        B: AutodiffBackend,
        M: AutodiffModule<B> + PortableModel<B>,
        O: Optimizer<M, B>,
    {
        self.save_full(
            model,
            cfg,
            optimizer,
            None,
            step,
            tokens_seen,
            stream_state,
            moe_biases,
            moe_prev_errs,
        )
    }

    /// Commit portable weights, AdamW record, optional Muon state (`muon.safetensors`),
    /// and full MoE balancer state (`biases` + ID `prev_err`) with `sync_all()` durability.
    #[allow(clippy::too_many_arguments)]
    pub fn save_full<B, M, O>(
        &mut self,
        model: &M,
        cfg: &ModelConfig,
        optimizer: &O,
        muon_state_bytes: Option<&[u8]>,
        step: usize,
        tokens_seen: u64,
        stream_state: StreamState,
        moe_biases: Option<Vec<Vec<f32>>>,
        moe_prev_errs: Option<Vec<Vec<f32>>>,
    ) -> Result<PathBuf>
    where
        B: AutodiffBackend,
        M: AutodiffModule<B> + PortableModel<B>,
        O: Optimizer<M, B>,
    {
        let slot = self.next_slot;
        let slot_dir = self.root.join(slot.dir_name());
        std::fs::create_dir_all(&slot_dir)?;

        // 1. Portable weights + config sidecar (loadable by gorgon-serve & Python)
        let weights_path = slot_dir.join(WEIGHTS_FILE);
        let bias_slice = moe_biases.as_deref().unwrap_or(&[]);
        let weights_bytes = model.to_portable_safetensors(bias_slice)?;
        write_atomic(&weights_path, &weights_bytes)?;

        let sidecar_path = ModelConfig::sidecar_path_for(&weights_path);
        let cfg_json = serde_json::to_vec_pretty(cfg)
            .map_err(|e| TrainError::Invalid(format!("config json serialize: {e}")))?;
        write_atomic(&sidecar_path, &cfg_json)?;

        // 2. Backend-local Burn optimizer state (NamedMpkFileRecorder -> .tmp-optimizer.mpk -> optimizer.mpk)
        let optim_tmp_stem = slot_dir.join(format!(".tmp-{OPTIMIZER_STEM}"));
        let optim_final_path = slot_dir.join(format!("{OPTIMIZER_STEM}.mpk"));
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        recorder
            .record(optimizer.to_record(), optim_tmp_stem)
            .map_err(|e| TrainError::Invalid(format!("optimizer record save: {e}")))?;
        let optim_tmp_file = slot_dir.join(format!(".tmp-{OPTIMIZER_STEM}.mpk"));
        if let Ok(f) = std::fs::File::open(&optim_tmp_file) {
            let _ = f.sync_all();
        }
        std::fs::rename(&optim_tmp_file, &optim_final_path)?;

        // 2b. Optional Muon momentum & fp32 master weights
        let muon_path = slot_dir.join("muon.safetensors");
        if let Some(mbytes) = muon_state_bytes {
            write_atomic(&muon_path, mbytes)?;
        } else if muon_path.exists() {
            let _ = std::fs::remove_file(&muon_path);
        }

        // 3. Resume metadata
        let meta = ResumeMeta {
            step,
            tokens_seen,
            stream_state,
            slot: slot.dir_name().to_string(),
            moe_biases,
            moe_prev_errs,
        };
        let meta_json = serde_json::to_vec_pretty(&meta)
            .map_err(|e| TrainError::Invalid(format!("resume_meta json serialize: {e}")))?;
        write_atomic(&slot_dir.join(RESUME_META_FILE), &meta_json)?;

        // 4. Atomic LATEST pointer flip strictly last
        write_atomic(
            &self.root.join(LATEST_FILE),
            format!("{}\n", slot.dir_name()).as_bytes(),
        )?;

        self.next_slot = slot.other();
        Ok(slot_dir)
    }

    /// Read optional `muon.safetensors` bytes from the latest committed slot, if present.
    pub fn read_latest_muon_bytes(&self) -> Result<Option<Vec<u8>>> {
        let Some(slot) = Self::read_latest_slot(&self.root)? else {
            return Ok(None);
        };
        let muon_path = self.root.join(slot.dir_name()).join("muon.safetensors");
        if !muon_path.exists() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&muon_path)?))
    }

    /// Load the latest committed slot into `model` and `optimizer`, returning updated
    /// `(optimizer, ResumeMeta)` or `None` if no checkpoint exists yet.
    pub fn load_latest<B, M, O>(
        &self,
        model: &mut M,
        optimizer: O,
        device: &B::Device,
    ) -> Result<Option<(O, ResumeMeta)>>
    where
        B: AutodiffBackend,
        M: AutodiffModule<B> + PortableModel<B>,
        O: Optimizer<M, B>,
    {
        let Some(slot) = Self::read_latest_slot(&self.root)? else {
            return Ok(None);
        };
        let slot_dir = self.root.join(slot.dir_name());

        let weights_bytes = std::fs::read(slot_dir.join(WEIGHTS_FILE))?;
        model.load_portable_safetensors(&weights_bytes, device)?;

        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        let optim_record = recorder
            .load(slot_dir.join(OPTIMIZER_STEM), device)
            .map_err(|e| TrainError::Invalid(format!("optimizer record load: {e}")))?;
        let optimizer = optimizer.load_record(optim_record);

        let meta_raw = std::fs::read_to_string(slot_dir.join(RESUME_META_FILE))?;
        let meta: ResumeMeta = serde_json::from_str(&meta_raw)
            .map_err(|e| TrainError::Invalid(format!("resume_meta parse: {e}")))?;

        Ok(Some((optimizer, meta)))
    }
}

/// Process-wide preemption flag wired to `SIGINT` and Unix `SIGTERM`.
#[derive(Debug, Clone, Default)]
pub struct PreemptionSignal {
    triggered: Arc<AtomicBool>,
}

impl PreemptionSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_triggered(&self) -> bool {
        self.triggered.load(Ordering::Acquire)
    }

    /// Manually trigger preemption (used by tests and simulated drain gates).
    pub fn trigger(&self) {
        self.triggered.store(true, Ordering::Release);
    }

    /// Spawn a background thread listening for `SIGINT` (and Unix `SIGTERM`),
    /// blocking briefly until the OS handlers are registered so startup signals are never missed.
    pub fn install_os_handlers(&self) {
        let flag = Arc::clone(&self.triggered);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let spawned = thread::Builder::new()
            .name("gorgon-signal-watch".to_string())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    let _ = ready_tx.send(());
                    return;
                };
                rt.block_on(async move {
                    #[cfg(unix)]
                    {
                        use tokio::signal::unix::{signal, SignalKind};
                        let sigterm = signal(SignalKind::terminate());
                        let _ = ready_tx.send(());
                        if let Ok(mut st) = sigterm {
                            tokio::select! {
                                _ = tokio::signal::ctrl_c() => {}
                                _ = st.recv() => {}
                            }
                        } else {
                            let _ = tokio::signal::ctrl_c().await;
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = ready_tx.send(());
                        let _ = tokio::signal::ctrl_c().await;
                    }
                    flag.store(true, Ordering::Release);
                });
            });
        if spawned.is_ok() {
            let _ = ready_rx.recv();
        }
    }
}

/// Single-in-flight background R2 checkpoint uploader with strict slot-reuse safety.
///
/// Mirrors `extensions/gorgon-io-core` pointer-last ordering (`LATEST` uploaded strictly last).
pub struct AsyncR2Uploader {
    dst_uri: String,
    endpoint_url: Option<String>,
    in_flight: Option<JoinHandle<Result<Vec<String>>>>,
}

impl Drop for AsyncR2Uploader {
    fn drop(&mut self) {
        if let Some(handle) = self.in_flight.take() {
            let _ = handle.join();
        }
    }
}

impl AsyncR2Uploader {
    pub fn new(dst_uri: impl Into<String>, endpoint_url: Option<String>) -> Self {
        Self {
            dst_uri: dst_uri.into(),
            endpoint_url,
            in_flight: None,
        }
    }

    /// Wait for any prior upload to finish (protecting double-buffer slot reuse),
    /// then launch a background Tokio multipart upload of the active slot + `LATEST`.
    pub fn enqueue(&mut self, local_root: PathBuf) -> Result<()> {
        self.flush()?;
        let dst_uri = self.dst_uri.clone();
        let endpoint_url = self.endpoint_url.clone();
        let handle = thread::Builder::new()
            .name("gorgon-r2-uploader".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()?;
                let cfg = R2Config::from_env(endpoint_url);
                let (bucket, prefix) = parse_s3_uri(&dst_uri)?;
                let store = build_s3_store(&bucket, &cfg)?;
                let opts = UploadOptions {
                    active_slot_only: true,
                    ..UploadOptions::default()
                };
                let uploaded = rt.block_on(upload_dir_to_store(
                    store,
                    &bucket,
                    &prefix,
                    &local_root,
                    opts,
                ))?;
                Ok(uploaded)
            })?;
        self.in_flight = Some(handle);
        Ok(())
    }

    /// Join any in-flight R2 upload, propagating I/O or storage errors.
    pub fn flush(&mut self) -> Result<Option<Vec<String>>> {
        if let Some(handle) = self.in_flight.take() {
            let res = handle
                .join()
                .map_err(|_| TrainError::Invalid("R2 upload worker panicked".to_string()))??;
            return Ok(Some(res));
        }
        Ok(None)
    }
}

/// Summary emitted by [`soup_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoupReport {
    pub inputs: usize,
    pub tensors: usize,
    pub total_params: usize,
    pub output: PathBuf,
    pub config_copied: bool,
}

fn decode_tensor_f64(view: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<f64>> {
    let raw = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(TrainError::Invalid(format!(
                    "tensor '{name}' F32 byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b) as f64)
                .collect())
        }
        safetensors::Dtype::F64 => {
            if !raw.len().is_multiple_of(8) {
                return Err(TrainError::Invalid(format!(
                    "tensor '{name}' F64 byte length {} not divisible by 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect())
        }
        safetensors::Dtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(TrainError::Invalid(format!(
                    "tensor '{name}' BF16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f64())
                .collect())
        }
        safetensors::Dtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(TrainError::Invalid(format!(
                    "tensor '{name}' F16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f64())
                .collect())
        }
        other => Err(TrainError::Invalid(format!(
            "tensor '{name}' has unsupported soup dtype {other:?}"
        ))),
    }
}

/// Average two or more portable `weights.safetensors` checkpoints in `f64` precision
/// (uniform or normalized weighted average), writing an atomic `F32` `safetensors` output
/// and copying `<input[0]>.config.json` sidecar if present.
///
/// Mirrors `scripts/soup_checkpoints.py` under `#![forbid(unsafe_code)]`.
pub fn soup_safetensors(
    inputs: &[PathBuf],
    weights: Option<&[f64]>,
    output: &Path,
) -> Result<SoupReport> {
    if inputs.is_empty() {
        return Err(TrainError::Invalid(
            "soup_safetensors requires at least 1 input checkpoint".into(),
        ));
    }
    let norm_weights: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != inputs.len() {
                return Err(TrainError::Invalid(format!(
                    "soup weights length ({}) must match inputs length ({})",
                    ws.len(),
                    inputs.len()
                )));
            }
            if ws.iter().any(|w| !w.is_finite() || *w < 0.0) {
                return Err(TrainError::Invalid(
                    "soup weights must be finite and >= 0.0".into(),
                ));
            }
            let sum: f64 = ws.iter().sum();
            if sum <= 0.0 {
                return Err(TrainError::Invalid("soup weights sum must be > 0.0".into()));
            }
            ws.iter().map(|w| w / sum).collect()
        }
        None => vec![1.0 / inputs.len() as f64; inputs.len()],
    };

    let mut acc: std::collections::BTreeMap<String, (Vec<usize>, Vec<f64>)> =
        std::collections::BTreeMap::new();
    for (idx, (path, &w)) in inputs.iter().zip(norm_weights.iter()).enumerate() {
        let bytes = std::fs::read(path)?;
        let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| {
            TrainError::Invalid(format!(
                "failed to read safetensors {}: {e}",
                path.display()
            ))
        })?;
        let names = st.names();
        if idx == 0 {
            for name in names {
                let view = st
                    .tensor(name)
                    .map_err(|e| TrainError::Invalid(format!("tensor '{name}' read error: {e}")))?;
                let shape = view.shape().to_vec();
                let vals = decode_tensor_f64(&view, name)?
                    .into_iter()
                    .map(|v| v * w)
                    .collect();
                acc.insert(name.to_string(), (shape, vals));
            }
        } else {
            if names.len() != acc.len() {
                return Err(TrainError::Invalid(format!(
                    "checkpoint {} has {} tensors, expected {}",
                    path.display(),
                    names.len(),
                    acc.len()
                )));
            }
            for name in names {
                let view = st
                    .tensor(name)
                    .map_err(|e| TrainError::Invalid(format!("tensor '{name}' read error: {e}")))?;
                let Some((exp_shape, sum_vals)) = acc.get_mut(name) else {
                    return Err(TrainError::Invalid(format!(
                        "checkpoint {} contains unexpected tensor '{name}'",
                        path.display()
                    )));
                };
                if view.shape() != exp_shape.as_slice() {
                    return Err(TrainError::Invalid(format!(
                        "tensor '{name}' shape mismatch in {}: got {:?}, expected {:?}",
                        path.display(),
                        view.shape(),
                        exp_shape
                    )));
                }
                let vals = decode_tensor_f64(&view, name)?;
                for (a, v) in sum_vals.iter_mut().zip(vals) {
                    *a += v * w;
                }
            }
        }
    }

    let mut total_params = 0usize;
    let mut encoded: std::collections::BTreeMap<String, (Vec<usize>, Vec<u8>)> =
        std::collections::BTreeMap::new();
    for (name, (shape, vals)) in acc {
        total_params += vals.len();
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
        encoded.insert(name, (shape, bytes));
    }

    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = encoded
        .iter()
        .map(|(k, (shape, data))| {
            (
                k.clone(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    shape.clone(),
                    data.as_slice(),
                )
                .expect("valid f32 safetensors view"),
            )
        })
        .collect();
    let out_bytes = safetensors::serialize(views, &None)
        .map_err(|e| TrainError::Invalid(format!("serialize soup safetensors: {e}")))?;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = output.with_extension("safetensors.tmp");
    std::fs::write(&tmp, out_bytes)?;
    std::fs::rename(&tmp, output)?;

    // Copy `<inputs[0]>.config.json` sidecar if present so `gorgon-serve` loads directly.
    let src_cfg = PathBuf::from(format!("{}.config.json", inputs[0].display()));
    let config_copied = if src_cfg.exists() {
        let dst_cfg = PathBuf::from(format!("{}.config.json", output.display()));
        std::fs::copy(&src_cfg, &dst_cfg)?;
        true
    } else {
        false
    };

    Ok(SoupReport {
        inputs: inputs.len(),
        tensors: encoded.len(),
        total_params,
        output: output.to_path_buf(),
        config_copied,
    })
}

#[cfg(test)]
mod soup_tests {
    use tempfile::tempdir;

    use super::*;

    fn write_f32_st(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let encoded: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(k, shape, vals)| {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                ((*k).to_string(), shape.clone(), bytes)
            })
            .collect();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = encoded
            .iter()
            .map(|(k, shape, data)| {
                (
                    k.clone(),
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        shape.clone(),
                        data.as_slice(),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, &None).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn soup_safetensors_uniform_weighted_sidecar_and_validation() {
        let dir = tempdir().unwrap();
        let a = dir.path().join("ckpt_a.safetensors");
        let b = dir.path().join("ckpt_b.safetensors");
        let out_u = dir.path().join("soup_uniform.safetensors");
        let out_w = dir.path().join("soup_weighted.safetensors");

        write_f32_st(
            &a,
            &[
                ("w", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
                ("b", vec![2], vec![10.0, 20.0]),
            ],
        );
        std::fs::write(format!("{}.config.json", a.display()), r#"{"d_model":64}"#).unwrap();
        write_f32_st(
            &b,
            &[
                ("w", vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]),
                ("b", vec![2], vec![30.0, 40.0]),
            ],
        );

        let rep = soup_safetensors(&[a.clone(), b.clone()], None, &out_u).unwrap();
        assert_eq!(rep.inputs, 2);
        assert_eq!(rep.tensors, 2);
        assert_eq!(rep.total_params, 6);
        assert!(rep.config_copied);
        assert!(PathBuf::from(format!("{}.config.json", out_u.display())).exists());

        let bytes = std::fs::read(&out_u).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let w_vals = decode_tensor_f64(&st.tensor("w").unwrap(), "w").unwrap();
        assert_eq!(w_vals, vec![3.0, 4.0, 5.0, 6.0]);

        // Weighted average (0.25 * a + 0.75 * b)
        soup_safetensors(&[a.clone(), b.clone()], Some(&[1.0, 3.0]), &out_w).unwrap();
        let bytes_w = std::fs::read(&out_w).unwrap();
        let st_w = safetensors::SafeTensors::deserialize(&bytes_w).unwrap();
        let b_vals = decode_tensor_f64(&st_w.tensor("b").unwrap(), "b").unwrap();
        assert_eq!(b_vals, vec![25.0, 35.0]);

        // Reject mismatched shape
        let bad = dir.path().join("bad.safetensors");
        write_f32_st(
            &bad,
            &[
                ("w", vec![4], vec![1.0, 2.0, 3.0, 4.0]),
                ("b", vec![2], vec![0.0, 0.0]),
            ],
        );
        assert!(soup_safetensors(&[a.clone(), bad], None, &out_u).is_err());
        assert!(soup_safetensors(&[], None, &out_u).is_err());
        assert!(soup_safetensors(&[a, b], Some(&[1.0]), &out_u).is_err());
    }
}
