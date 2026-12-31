//! Single-node multi-GPU / multi-rank Distributed Data Parallel (DDP) collectives,
//! gradient all-reduce, MoE load all-reduce, and all-rank `SIGTERM` preemption barrier
//! (`all_reduce(MAX)` on stop flag, mirroring `scripts/train_dist.py::_dist_flag_any`).
//!
//! Strictly `unsafe_code = "forbid"` — works across CPU, Apple Silicon Metal, and
//! multi-GPU NVIDIA CUDA (`CudaDevice::new(rank)` per worker thread).

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{DType, TensorData};

use crate::data::TokenBatch;
use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::muon::{MoEBalancer, MuonGroup};
use crate::optim::MtpStepOptions;
use crate::{Result, TrainError};

/// Collective reduction operation across data-parallel ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommReduceOp {
    Sum,
    Mean,
}

/// Zero-`unsafe` collective transport abstraction across CPU, Metal, and multi-GPU CUDA.
pub trait CollectiveBackend<B: Backend>: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn name(&self) -> &'static str;

    /// In-place on-device all-reduce on a contiguous owned 1D bucket.
    /// Callers pass an unshared contiguous tensor so `burn-cubecl` hits the zero-copy
    /// in-place NCCL path (`handle.can_mut() && is_contiguous()`).
    fn all_reduce_bucket_inplace(
        &self,
        bucket: Tensor<B, 1>,
        op: CommReduceOp,
    ) -> Result<Tensor<B, 1>>;

    /// Pipelined multi-bucket all-reduce: submits all buckets before resolving so
    /// CUDA `comm_stream` overlaps NCCL transfers across buckets.
    fn all_reduce_buckets_inplace(
        &self,
        buckets: Vec<Tensor<B, 1>>,
        op: CommReduceOp,
    ) -> Result<Vec<Tensor<B, 1>>> {
        let mut out = Vec::with_capacity(buckets.len());
        for b in buckets {
            out.push(self.all_reduce_bucket_inplace(b, op)?);
        }
        Ok(out)
    }

    /// Non-blocking GPU-side event wait (`comm_stream -> compute_stream`).
    fn sync_collective(&self, _device: &B::Device) {}

    /// Fused small host-side scalar reduction (loss + MoE loads + flags).
    fn all_reduce_host_f32(&self, local: &[f32], op: CommReduceOp) -> Result<Vec<f32>>;
    fn all_reduce_any_bool(&self, flag: bool) -> Result<bool>;
    fn barrier(&self) -> Result<()>;
}

/// Host-memory collective backend backed by [`RankHandle`] / [`LocalProcessGroup`].
/// Works on CPU, Apple Silicon Metal, and as a `--comm-backend host` fallback on CUDA.
#[derive(Clone)]
pub struct LocalHostBackend {
    handle: RankHandle,
}

impl LocalHostBackend {
    pub fn new(handle: RankHandle) -> Self {
        Self { handle }
    }

    pub fn handle(&self) -> &RankHandle {
        &self.handle
    }
}

impl<B: Backend> CollectiveBackend<B> for LocalHostBackend {
    fn rank(&self) -> usize {
        self.handle.rank()
    }

    fn world_size(&self) -> usize {
        self.handle.world_size()
    }

    fn name(&self) -> &'static str {
        "local-host"
    }

    fn all_reduce_bucket_inplace(
        &self,
        bucket: Tensor<B, 1>,
        op: CommReduceOp,
    ) -> Result<Tensor<B, 1>> {
        if self.handle.world_size() <= 1 {
            return Ok(bucket);
        }
        let device = bucket.device();
        let dtype = bucket.dtype();
        let [len] = bucket.dims();
        let local = bucket
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("bucket f32");
        let reduced = match op {
            CommReduceOp::Sum => self.handle.all_reduce_sum_f32(&local)?,
            CommReduceOp::Mean => self.handle.all_reduce_mean_f32(&local)?,
        };
        Ok(Tensor::<B, 1>::from_data(
            TensorData::new(reduced, [len]),
            (&device, dtype),
        ))
    }

    fn all_reduce_host_f32(&self, local: &[f32], op: CommReduceOp) -> Result<Vec<f32>> {
        match op {
            CommReduceOp::Sum => self.handle.all_reduce_sum_f32(local),
            CommReduceOp::Mean => self.handle.all_reduce_mean_f32(local),
        }
    }

    fn all_reduce_any_bool(&self, flag: bool) -> Result<bool> {
        self.handle.all_reduce_any_bool(flag)
    }

    fn barrier(&self) -> Result<()> {
        self.handle.barrier()
    }
}

/// Safe single-node CUDA NCCL collective backend backed by Burn `0.21`'s
/// `DistributedBackend::all_reduce` (`cudarc::nccl` on `comm_stream`) with zero `unsafe` code.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct CubeNcclBackend {
    device_ids: Vec<burn_backend::DeviceId>,
    host: RankHandle,
}

#[cfg(feature = "cuda")]
impl CubeNcclBackend {
    /// Construct a `CubeNcclBackend` for `world_size` CUDA devices starting at `base_device`.
    pub fn new(host: RankHandle, base_device: usize) -> Self {
        let device_ids = (0..host.world_size())
            .map(|r| burn_backend::DeviceId::new(0, (base_device + r) as u16))
            .collect();
        Self { device_ids, host }
    }

    pub fn device_ids(&self) -> &[burn_backend::DeviceId] {
        &self.device_ids
    }
}

#[cfg(feature = "cuda")]
impl<B: burn_backend::distributed::DistributedBackend> CollectiveBackend<B> for CubeNcclBackend {
    fn rank(&self) -> usize {
        self.host.rank()
    }

    fn world_size(&self) -> usize {
        self.host.world_size()
    }

    fn name(&self) -> &'static str {
        "cube-nccl"
    }

    fn all_reduce_bucket_inplace(
        &self,
        bucket: Tensor<B, 1>,
        op: CommReduceOp,
    ) -> Result<Tensor<B, 1>> {
        if self.host.world_size() <= 1 {
            return Ok(bucket);
        }
        let reduce_op = match op {
            CommReduceOp::Sum => burn_backend::distributed::ReduceOperation::Sum,
            CommReduceOp::Mean => burn_backend::distributed::ReduceOperation::Mean,
        };
        let prim = bucket.into_primitive().tensor();
        let resolved = B::all_reduce(prim, reduce_op, self.device_ids.clone()).resolve();
        Ok(Tensor::from_primitive(
            burn::tensor::TensorPrimitive::Float(resolved),
        ))
    }

    fn all_reduce_buckets_inplace(
        &self,
        buckets: Vec<Tensor<B, 1>>,
        op: CommReduceOp,
    ) -> Result<Vec<Tensor<B, 1>>> {
        if self.host.world_size() <= 1 {
            return Ok(buckets);
        }
        let reduce_op = match op {
            CommReduceOp::Sum => burn_backend::distributed::ReduceOperation::Sum,
            CommReduceOp::Mean => burn_backend::distributed::ReduceOperation::Mean,
        };
        // Enqueue every bucket onto `comm_stream` before resolving so NCCL transfers pipeline.
        let pending: Vec<burn_backend::distributed::CollectiveTensor<B>> = buckets
            .into_iter()
            .map(|b| {
                B::all_reduce(
                    b.into_primitive().tensor(),
                    reduce_op,
                    self.device_ids.clone(),
                )
            })
            .collect();
        Ok(pending
            .into_iter()
            .map(|ct| Tensor::from_primitive(burn::tensor::TensorPrimitive::Float(ct.resolve())))
            .collect())
    }

    fn sync_collective(&self, device: &B::Device) {
        if self.host.world_size() > 1 {
            B::sync_collective(device);
        }
    }

    fn all_reduce_host_f32(&self, local: &[f32], op: CommReduceOp) -> Result<Vec<f32>> {
        match op {
            CommReduceOp::Sum => self.host.all_reduce_sum_f32(local),
            CommReduceOp::Mean => self.host.all_reduce_mean_f32(local),
        }
    }

    fn all_reduce_any_bool(&self, flag: bool) -> Result<bool> {
        self.host.all_reduce_any_bool(flag)
    }

    fn barrier(&self) -> Result<()> {
        self.host.barrier()
    }
}

/// One parameter's slice inside a contiguous [`GradBucket`].
#[derive(Debug, Clone)]
pub struct BucketEntry {
    pub id: ParamId,
    pub shape: Vec<usize>,
    pub ndim: usize,
    pub offset: usize,
    pub numel: usize,
}

/// One contiguous same-`DType` gradient slab packed for zero-copy all-reduce.
#[derive(Debug, Clone)]
pub struct GradBucket {
    pub dtype: DType,
    pub total_numel: usize,
    pub entries: Vec<BucketEntry>,
}

/// Static gradient bucketing plan computed once at startup (`BucketPlan::from_model`),
/// eliminating per-step `ParamShapeCollector` traversals and `present_flags` collectives.
#[derive(Debug, Clone)]
pub struct BucketPlan {
    pub buckets: Vec<GradBucket>,
    pub total_grad_bytes: u64,
}

fn dtype_elem_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::U64 => 8,
        DType::F32 | DType::Flex32 | DType::I32 | DType::U32 => 4,
        DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
        _ => 1,
    }
}

impl BucketPlan {
    /// Build a deterministic static bucket plan grouped by `DType` with target slab size `bucket_mb`.
    pub fn from_model<B: Backend>(model: &ActiveModel<B>, bucket_mb: usize) -> Self {
        Self::from_model_filtered(model, bucket_mb, |_, _| true)
    }

    /// Build a pretraining bucket plan that excludes unused `critic_heads.*` parameters and,
    /// when `detach_trunk` is true (Stage 6 MTP self-distillation), excludes frozen trunk
    /// parameters so AdamW/Muon weight decay never mutates frozen weights.
    pub fn for_pretrain<B: Backend>(
        model: &ActiveModel<B>,
        bucket_mb: usize,
        detach_trunk: bool,
    ) -> Self {
        Self::from_model_filtered(model, bucket_mb, |name, _ndim| {
            if name.starts_with("critic_heads.") {
                return false;
            }
            if detach_trunk {
                return name.starts_with("mtp_blocks.");
            }
            true
        })
    }

    /// Build a deterministic static bucket plan including only parameters matching `include`.
    pub fn from_model_filtered<B: Backend, F>(
        model: &ActiveModel<B>,
        bucket_mb: usize,
        mut include: F,
    ) -> Self
    where
        F: FnMut(&str, usize) -> bool,
    {
        let specs = model.param_specs();
        let mut collector = ParamShapeCollector {
            shapes: HashMap::with_capacity(specs.len()),
        };
        model.visit(&mut collector);

        let max_bytes = bucket_mb.max(1).saturating_mul(1024 * 1024);
        type BucketParamList = Vec<(ParamId, Vec<usize>, usize, usize)>;
        let mut by_dtype: Vec<(DType, BucketParamList)> = Vec::new();
        let mut total_grad_bytes = 0u64;

        for (id, name, ndim) in specs {
            if !include(&name, ndim) {
                continue;
            }
            let Some((shape, dtype)) = collector.shapes.get(&id) else {
                continue;
            };
            if shape.len() != ndim || !(1..=3).contains(&ndim) {
                continue;
            }
            let numel: usize = shape.iter().product();
            total_grad_bytes += (numel * dtype_elem_bytes(*dtype)) as u64;
            if let Some((_, list)) = by_dtype.iter_mut().find(|(dt, _)| dt == dtype) {
                list.push((id, shape.clone(), ndim, numel));
            } else {
                by_dtype.push((*dtype, vec![(id, shape.clone(), ndim, numel)]));
            }
        }

        let mut buckets = Vec::new();
        for (dtype, params) in by_dtype {
            let elem_bytes = dtype_elem_bytes(dtype).max(1);
            let max_numel = (max_bytes / elem_bytes).max(1);
            let mut cur_entries = Vec::new();
            let mut cur_offset = 0usize;

            for (id, shape, ndim, numel) in params {
                if !cur_entries.is_empty() && cur_offset + numel > max_numel {
                    buckets.push(GradBucket {
                        dtype,
                        total_numel: cur_offset,
                        entries: std::mem::take(&mut cur_entries),
                    });
                    cur_offset = 0;
                }
                cur_entries.push(BucketEntry {
                    id,
                    shape,
                    ndim,
                    offset: cur_offset,
                    numel,
                });
                cur_offset += numel;
            }
            if !cur_entries.is_empty() {
                buckets.push(GradBucket {
                    dtype,
                    total_numel: cur_offset,
                    entries: cur_entries,
                });
            }
        }

        Self {
            buckets,
            total_grad_bytes,
        }
    }
}

/// Synchronized timing breakdown of [`all_reduce_grads_bucketed`] (populated only in bench mode).
#[derive(Debug, Clone, Copy, Default)]
pub struct BucketTiming {
    pub pack_ms: f64,
    pub comm_ms: f64,
    pub unpack_ms: f64,
}

/// On-device bucketed gradient all-reduce (`MEAN`) using a static [`BucketPlan`].
///
/// Missing gradients (e.g. an unrouted MoE expert on one rank) are packed as zeros on-device,
/// eliminating the extra `present_flags` collective and keeping every bucket contiguous/unshared.
pub fn all_reduce_grads_bucketed<B: AutodiffBackend>(
    comm: &dyn CollectiveBackend<B::InnerBackend>,
    plan: &BucketPlan,
    grads: &mut GradientsParams,
    device: &B::Device,
    sync_stages: bool,
) -> Result<BucketTiming> {
    if comm.world_size() <= 1 || plan.buckets.is_empty() {
        return Ok(BucketTiming::default());
    }

    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let t_pack = Instant::now();
    let mut packed_buckets: Vec<Tensor<B::InnerBackend, 1>> =
        Vec::with_capacity(plan.buckets.len());

    for bucket in &plan.buckets {
        let mut slices: Vec<Tensor<B::InnerBackend, 1>> = Vec::with_capacity(bucket.entries.len());
        for entry in &bucket.entries {
            let flat = match entry.ndim {
                1 => grads
                    .remove::<B::InnerBackend, 1>(entry.id)
                    .map(|g| g.reshape([entry.numel])),
                2 => grads
                    .remove::<B::InnerBackend, 2>(entry.id)
                    .map(|g| g.reshape([entry.numel])),
                3 => grads
                    .remove::<B::InnerBackend, 3>(entry.id)
                    .map(|g| g.reshape([entry.numel])),
                _ => None,
            };
            let slice = flat.unwrap_or_else(|| {
                Tensor::<B::InnerBackend, 1>::zeros([entry.numel], (device, bucket.dtype))
            });
            slices.push(slice);
        }
        let slab = if slices.len() == 1 {
            slices.pop().expect("non-empty bucket")
        } else {
            Tensor::cat(slices, 0)
        };
        packed_buckets.push(slab);
    }
    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let pack_ms = if sync_stages {
        t_pack.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    let t_comm = Instant::now();
    let reduced_buckets = comm.all_reduce_buckets_inplace(packed_buckets, CommReduceOp::Mean)?;
    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let comm_ms = if sync_stages {
        t_comm.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    let t_unpack = Instant::now();
    for (bucket, reduced) in plan.buckets.iter().zip(reduced_buckets.into_iter()) {
        for entry in &bucket.entries {
            let slice = reduced
                .clone()
                .slice(entry.offset..(entry.offset + entry.numel));
            match entry.ndim {
                1 => {
                    grads.register::<B::InnerBackend, 1>(entry.id, slice.reshape([entry.shape[0]]))
                }
                2 => grads.register::<B::InnerBackend, 2>(
                    entry.id,
                    slice.reshape([entry.shape[0], entry.shape[1]]),
                ),
                3 => grads.register::<B::InnerBackend, 3>(
                    entry.id,
                    slice.reshape([entry.shape[0], entry.shape[1], entry.shape[2]]),
                ),
                _ => {}
            }
        }
    }
    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let unpack_ms = if sync_stages {
        t_unpack.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    Ok(BucketTiming {
        pack_ms,
        comm_ms,
        unpack_ms,
    })
}

struct BarrierState {
    generation: u64,
    arrived: usize,
    aborted: bool,
}

struct SharedGroup {
    world_size: usize,
    barrier_state: Mutex<BarrierState>,
    barrier_cv: Condvar,
    f32_slots: Mutex<Vec<Vec<f32>>>,
    bool_slots: Mutex<Vec<bool>>,
}

impl SharedGroup {
    fn wait_barrier(&self) -> Result<()> {
        let mut st = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        if st.aborted {
            return Err(TrainError::Invalid(
                "DDP process group aborted by a peer rank".into(),
            ));
        }
        let gen = st.generation;
        st.arrived += 1;
        if st.arrived == self.world_size {
            st.arrived = 0;
            st.generation = st.generation.wrapping_add(1);
            self.barrier_cv.notify_all();
            Ok(())
        } else {
            while st.generation == gen && !st.aborted {
                st = self.barrier_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.aborted {
                Err(TrainError::Invalid(
                    "DDP process group aborted by a peer rank".into(),
                ))
            } else {
                Ok(())
            }
        }
    }

    fn abort(&self) {
        let mut st = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        st.aborted = true;
        self.barrier_cv.notify_all();
    }
}

/// Per-rank handle into a [`LocalProcessGroup`] supporting abortable synchronous `all_reduce`
/// over gradients, MoE load vectors, and preemption stop flags.
#[derive(Clone)]
pub struct RankHandle {
    rank: usize,
    shared: Arc<SharedGroup>,
}

impl Drop for RankHandle {
    fn drop(&mut self) {
        // If a worker thread unwinds due to a panic, wake all peer ranks immediately
        // instead of leaving them deadlocked at a barrier.
        if std::thread::panicking() {
            self.shared.abort();
        }
    }
}

/// In-process synchronous collective group for single-node multi-GPU / multi-rank DDP.
pub struct LocalProcessGroup;

impl LocalProcessGroup {
    /// Create `world_size` linked [`RankHandle`]s (one per worker thread / GPU).
    pub fn spawn(world_size: usize) -> Result<Vec<RankHandle>> {
        if world_size == 0 {
            return Err(TrainError::Invalid(
                "world_size must be >= 1 for LocalProcessGroup".into(),
            ));
        }
        let shared = Arc::new(SharedGroup {
            world_size,
            barrier_state: Mutex::new(BarrierState {
                generation: 0,
                arrived: 0,
                aborted: false,
            }),
            barrier_cv: Condvar::new(),
            f32_slots: Mutex::new(vec![Vec::new(); world_size]),
            bool_slots: Mutex::new(vec![false; world_size]),
        });
        Ok((0..world_size)
            .map(|rank| RankHandle {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

struct ParamShapeCollector {
    shapes: HashMap<ParamId, (Vec<usize>, DType)>,
}

impl<B: Backend> ModuleVisitor<B> for ParamShapeCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let t = param.val();
        self.shapes.insert(param.id, (t.dims().to_vec(), t.dtype()));
    }
}

impl RankHandle {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.shared.world_size
    }

    pub fn is_master(&self) -> bool {
        self.rank == 0
    }

    /// Abort the process group so any peer rank waiting on a barrier fails fast instead of hanging.
    pub fn abort(&self) {
        self.shared.abort();
    }

    pub fn barrier(&self) -> Result<()> {
        if self.shared.world_size <= 1 {
            return Ok(());
        }
        self.shared.wait_barrier()
    }

    /// All-reduce `SUM` over equal-length `f32` slices across all ranks.
    pub fn all_reduce_sum_f32(&self, local: &[f32]) -> Result<Vec<f32>> {
        if self.shared.world_size == 1 {
            return Ok(local.to_vec());
        }
        {
            let mut slots = self
                .shared
                .f32_slots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slots[self.rank] = local.to_vec();
        }
        self.shared.wait_barrier()?;
        let summed = {
            let slots = self
                .shared
                .f32_slots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let len = local.len();
            for (r, slot) in slots.iter().enumerate() {
                if slot.len() != len {
                    self.shared.abort();
                    return Err(TrainError::Invalid(format!(
                        "all_reduce_sum_f32 length mismatch: rank {} has len {}, rank {} has len {}",
                        self.rank,
                        len,
                        r,
                        slot.len()
                    )));
                }
            }
            let mut acc = vec![0.0f64; len];
            for slot in slots.iter() {
                for (a, &v) in acc.iter_mut().zip(slot.iter()) {
                    *a += v as f64;
                }
            }
            acc.into_iter().map(|v| v as f32).collect::<Vec<f32>>()
        };
        // Second barrier ensures no rank overwrites slots before all ranks finish reading.
        self.shared.wait_barrier()?;
        Ok(summed)
    }

    /// All-reduce `MEAN` over equal-length `f32` slices across all ranks.
    pub fn all_reduce_mean_f32(&self, local: &[f32]) -> Result<Vec<f32>> {
        let mut vals = self.all_reduce_sum_f32(local)?;
        let inv = 1.0f32 / self.shared.world_size as f32;
        for v in &mut vals {
            *v *= inv;
        }
        Ok(vals)
    }

    /// All-reduce `MAX` / logical OR over a boolean flag across all ranks.
    ///
    /// Mirrors `scripts/train_dist.py::_dist_flag_any`: if ANY rank receives `SIGTERM`
    /// or hits a stop condition, every rank observes `true` at the exact same step.
    pub fn all_reduce_any_bool(&self, local_flag: bool) -> Result<bool> {
        if self.shared.world_size == 1 {
            return Ok(local_flag);
        }
        {
            let mut slots = self
                .shared
                .bool_slots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slots[self.rank] = local_flag;
        }
        self.shared.wait_barrier()?;
        let any = {
            let slots = self
                .shared
                .bool_slots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slots.iter().any(|&f| f)
        };
        self.shared.wait_barrier()?;
        Ok(any)
    }

    /// Synchronize and average all parameter gradients across all `world_size` ranks in `f32`,
    /// preserving each tensor's compute `DType` (`fp32` / `bf16` / `f16`) on write-back.
    ///
    /// Deterministically packs every parameter in `ids` using `param_shapes` (substituting zeros
    /// when a parameter has `None` gradient on one rank, e.g. an unrouted MoE expert) so flat
    /// buffers are guaranteed identical in length and layout across all ranks.
    pub fn all_reduce_grads<B: AutodiffBackend>(
        &self,
        ids: &[(ParamId, usize)],
        param_shapes: &HashMap<ParamId, (Vec<usize>, DType)>,
        grads: &mut GradientsParams,
        device: &B::Device,
    ) -> Result<()> {
        if self.shared.world_size <= 1 {
            return Ok(());
        }
        enum GradMeta {
            R1(ParamId, [usize; 1], DType),
            R2(ParamId, [usize; 2], DType),
            R3(ParamId, [usize; 3], DType),
        }
        let mut metas = Vec::with_capacity(ids.len());
        let mut flat = Vec::new();
        let mut present_flags = Vec::with_capacity(ids.len());

        for &(id, rank) in ids {
            let Some((p_shape, p_dtype)) = param_shapes.get(&id) else {
                continue;
            };
            let n_elem: usize = p_shape.iter().product();
            match rank {
                1 if p_shape.len() == 1 => {
                    let shape = [p_shape[0]];
                    if let Some(g) = grads.remove::<B::InnerBackend, 1>(id) {
                        let vals = g
                            .into_data()
                            .convert::<f32>()
                            .to_vec::<f32>()
                            .expect("grad1 f32");
                        flat.extend_from_slice(&vals);
                        present_flags.push(1.0f32);
                    } else {
                        flat.resize(flat.len() + n_elem, 0.0f32);
                        present_flags.push(0.0f32);
                    }
                    metas.push(GradMeta::R1(id, shape, *p_dtype));
                }
                2 if p_shape.len() == 2 => {
                    let shape = [p_shape[0], p_shape[1]];
                    if let Some(g) = grads.remove::<B::InnerBackend, 2>(id) {
                        let vals = g
                            .into_data()
                            .convert::<f32>()
                            .to_vec::<f32>()
                            .expect("grad2 f32");
                        flat.extend_from_slice(&vals);
                        present_flags.push(1.0f32);
                    } else {
                        flat.resize(flat.len() + n_elem, 0.0f32);
                        present_flags.push(0.0f32);
                    }
                    metas.push(GradMeta::R2(id, shape, *p_dtype));
                }
                3 if p_shape.len() == 3 => {
                    let shape = [p_shape[0], p_shape[1], p_shape[2]];
                    if let Some(g) = grads.remove::<B::InnerBackend, 3>(id) {
                        let vals = g
                            .into_data()
                            .convert::<f32>()
                            .to_vec::<f32>()
                            .expect("grad3 f32");
                        flat.extend_from_slice(&vals);
                        present_flags.push(1.0f32);
                    } else {
                        flat.resize(flat.len() + n_elem, 0.0f32);
                        present_flags.push(0.0f32);
                    }
                    metas.push(GradMeta::R3(id, shape, *p_dtype));
                }
                _ => {}
            }
        }

        let any_present = self.all_reduce_sum_f32(&present_flags)?;
        let avg = self.all_reduce_mean_f32(&flat)?;
        let mut offset = 0usize;
        for (meta, &has_grad) in metas.into_iter().zip(any_present.iter()) {
            match meta {
                GradMeta::R1(id, shape, dtype) => {
                    let len = shape[0];
                    if has_grad > 0.0 {
                        let t = Tensor::<B::InnerBackend, 1>::from_data(
                            TensorData::new(avg[offset..offset + len].to_vec(), shape),
                            (device, dtype),
                        );
                        grads.register::<B::InnerBackend, 1>(id, t);
                    }
                    offset += len;
                }
                GradMeta::R2(id, shape, dtype) => {
                    let len = shape[0] * shape[1];
                    if has_grad > 0.0 {
                        let t = Tensor::<B::InnerBackend, 2>::from_data(
                            TensorData::new(avg[offset..offset + len].to_vec(), shape),
                            (device, dtype),
                        );
                        grads.register::<B::InnerBackend, 2>(id, t);
                    }
                    offset += len;
                }
                GradMeta::R3(id, shape, dtype) => {
                    let len = shape[0] * shape[1] * shape[2];
                    if has_grad > 0.0 {
                        let t = Tensor::<B::InnerBackend, 3>::from_data(
                            TensorData::new(avg[offset..offset + len].to_vec(), shape),
                            (device, dtype),
                        );
                        grads.register::<B::InnerBackend, 3>(id, t);
                    }
                    offset += len;
                }
            }
        }
        Ok(())
    }
}

/// Execute one synchronized DDP training step on a single rank via the unified
/// [`crate::optim::train_step_active_unified`] pipeline using [`LocalHostBackend`] and a
/// static [`BucketPlan`].
#[allow(clippy::too_many_arguments)]
pub fn ddp_train_step<B, O>(
    handle: &RankHandle,
    model: ActiveModel<B>,
    adamw: &mut O,
    muon: Option<&mut MuonGroup<B::InnerBackend>>,
    balancers: Option<&mut [MoEBalancer]>,
    progress: f32,
    micro_batches: &[TokenBatch],
    lr: f64,
    grad_clip: f32,
    chunk_ce_tokens: Option<usize>,
    mtp_opts: MtpStepOptions,
    device: &B::Device,
) -> Result<(ActiveModel<B>, f32)>
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<ActiveModel<B>, B>,
{
    let comm = LocalHostBackend::new(handle.clone());
    let plan = BucketPlan::for_pretrain(&model, 64, mtp_opts.detach_trunk);
    let (next_model, mean_loss, _timing) = crate::optim::train_step_active_unified(
        model,
        adamw,
        muon,
        balancers,
        progress,
        micro_batches,
        lr,
        grad_clip,
        chunk_ce_tokens,
        mtp_opts,
        Some(&comm),
        Some(&plan),
        false,
        device,
    )?;
    Ok((next_model, mean_loss))
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use std::thread;

    use burn::backend::{Autodiff, NdArray};
    use tempfile::tempdir;

    use super::*;
    use crate::checkpoint::{CheckpointStore, PreemptionSignal};
    use crate::conformance::toy_test_config;
    use crate::data::{write_synthetic_u16_shard, PackedLoader, StreamState};
    use crate::optim::{build_fp32_master_adamw, train_step_active_accum, CosineSchedule};

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn ddp_2rank_matches_1rank_grad_accum_10_steps_fp32() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("train.bin");
        write_synthetic_u16_shard(&shard, 4096, cfg.vocab_size, 17).unwrap();

        let steps = 10usize;
        let sched = CosineSchedule::new(3e-4, 2, steps);

        // 1. Reference: 1-rank with batch_size=4, grad_accum=2
        let dev0 = Default::default();
        let mut ref_model = ActiveModel::<CpuAd>::init(&cfg, 42, &dev0);
        let mut ref_optim = build_fp32_master_adamw(0.01, 0.999).init();
        let mut ref_loader = PackedLoader::open(&shard, cfg.vocab_size, cfg.seq_len, 4).unwrap();
        let mut ref_losses = Vec::with_capacity(steps);
        for s in 0..steps {
            let b0 = ref_loader.next_batch().unwrap();
            let b1 = ref_loader.next_batch().unwrap();
            let (m_next, loss) = train_step_active_accum(
                ref_model,
                &mut ref_optim,
                None,
                None,
                s as f32 / steps as f32,
                &[b0, b1],
                sched.lr_at(s),
                1.0,
                None,
                &dev0,
            );
            ref_model = m_next;
            ref_losses.push(loss);
        }

        // 2. 2-rank DDP: world_size=2, batch_size=4, grad_accum=1 per rank
        let handles = LocalProcessGroup::spawn(2).unwrap();
        let mut join_handles = Vec::new();
        for handle in handles {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            join_handles.push(thread::spawn(move || {
                let dev = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 42, &dev);
                let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 4)
                    .unwrap()
                    .with_dp_sharding(handle.rank(), handle.world_size())
                    .unwrap();
                let mut losses = Vec::with_capacity(steps);
                for s in 0..steps {
                    let b = loader.next_batch().unwrap();
                    let (m_next, loss) = ddp_train_step(
                        &handle,
                        model,
                        &mut optim,
                        None,
                        None,
                        s as f32 / steps as f32,
                        &[b],
                        sched.lr_at(s),
                        1.0,
                        None,
                        MtpStepOptions::default(),
                        &dev,
                    )
                    .unwrap();
                    model = m_next;
                    losses.push(loss);
                }
                (losses, model.to_safetensors_bytes(&[]).unwrap())
            }));
        }

        let mut rank_results = Vec::new();
        for jh in join_handles {
            rank_results.push(jh.join().expect("rank thread"));
        }
        // Both ranks agree bit-for-bit on losses and match 1-rank grad_accum=2 within <= 1e-4
        for (s, &ref_l) in ref_losses.iter().enumerate().take(steps) {
            let r0 = rank_results[0].0[s];
            let r1 = rank_results[1].0[s];
            assert!(
                (r0 - r1).abs() <= 1e-6,
                "step {s}: rank0={r0} != rank1={r1}"
            );
            let diff = (r0 as f64 - ref_l as f64).abs();
            assert!(
                diff <= 1e-4,
                "step {s}: 2-rank DDP loss {r0} vs 1-rank grad_accum=2 {ref_l} (diff={diff:.3e})",
            );
        }
        // Final weights identical between rank 0 and rank 1
        assert_eq!(rank_results[0].1, rank_results[1].1);
    }

    #[test]
    fn ddp_rank1_sigterm_drains_all_ranks_and_resumes_identically() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("train.bin");
        let ckpt_dir = dir.path().join("ckpt");
        write_synthetic_u16_shard(&shard, 4096, cfg.vocab_size, 23).unwrap();

        let total_steps = 8usize;
        let preempt_step = 4usize;
        let sched = CosineSchedule::new(3e-4, 2, total_steps);

        // 1. Uninterrupted 2-rank reference
        let ref_handles = LocalProcessGroup::spawn(2).unwrap();
        let mut ref_threads = Vec::new();
        for handle in ref_handles {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            ref_threads.push(thread::spawn(move || {
                let dev = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 7, &dev);
                let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 2)
                    .unwrap()
                    .with_dp_sharding(handle.rank(), handle.world_size())
                    .unwrap();
                let mut losses = Vec::new();
                for s in 0..total_steps {
                    let b = loader.next_batch().unwrap();
                    let (m_next, loss) = ddp_train_step(
                        &handle,
                        model,
                        &mut optim,
                        None,
                        None,
                        s as f32 / total_steps as f32,
                        &[b],
                        sched.lr_at(s),
                        1.0,
                        None,
                        MtpStepOptions::default(),
                        &dev,
                    )
                    .unwrap();
                    model = m_next;
                    losses.push(loss);
                }
                losses
            }));
        }
        let ref_losses = ref_threads.remove(0).join().unwrap();
        let _ = ref_threads.remove(0).join().unwrap();

        // 2. Run 2 ranks where ONLY rank 1 triggers SIGTERM at step 4; rank 0 saves checkpoint
        let handles1 = LocalProcessGroup::spawn(2).unwrap();
        let mut threads1 = Vec::new();
        for handle in handles1 {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            let ckpt_c = ckpt_dir.clone();
            threads1.push(thread::spawn(move || {
                let dev = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 7, &dev);
                let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 2)
                    .unwrap()
                    .with_dp_sharding(handle.rank(), handle.world_size())
                    .unwrap();
                let sig = PreemptionSignal::new();
                let mut drained_at = None;
                for s in 0..total_steps {
                    if handle.rank() == 1 && s + 1 == preempt_step {
                        sig.trigger();
                    }
                    let b = loader.next_batch().unwrap();
                    let (m_next, _loss) = ddp_train_step(
                        &handle,
                        model,
                        &mut optim,
                        None,
                        None,
                        s as f32 / total_steps as f32,
                        &[b],
                        sched.lr_at(s),
                        1.0,
                        None,
                        MtpStepOptions::default(),
                        &dev,
                    )
                    .unwrap();
                    model = m_next;
                    // All-rank preemption barrier: rank 0 MUST see rank 1's SIGTERM
                    if handle.all_reduce_any_bool(sig.is_triggered()).unwrap() {
                        let completed = s + 1;
                        if handle.is_master() {
                            let mut store = CheckpointStore::open(&ckpt_c).unwrap();
                            store
                                .save(
                                    &model,
                                    &cfg_c,
                                    &optim,
                                    completed,
                                    (completed * 2 * 2 * cfg_c.seq_len) as u64,
                                    loader.state(),
                                )
                                .unwrap();
                        }
                        drained_at = Some(completed);
                        break;
                    }
                }
                drained_at
            }));
        }
        let d0 = threads1.remove(0).join().unwrap();
        let d1 = threads1.remove(0).join().unwrap();
        assert_eq!(
            d0,
            Some(preempt_step),
            "rank 0 did not drain at preempt_step"
        );
        assert_eq!(
            d1,
            Some(preempt_step),
            "rank 1 did not drain at preempt_step"
        );

        // 3. Resume BOTH ranks from rank-0's CheckpointStore and verify exact trajectory
        let handles2 = LocalProcessGroup::spawn(2).unwrap();
        let mut threads2 = Vec::new();
        for handle in handles2 {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            let ckpt_c = ckpt_dir.clone();
            threads2.push(thread::spawn(move || {
                let dev = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 999, &dev);
                let store = CheckpointStore::open(&ckpt_c).unwrap();
                let (mut optim, meta) = store
                    .load_latest(
                        &mut model,
                        build_fp32_master_adamw(0.01, 0.999).init(),
                        &dev,
                    )
                    .unwrap()
                    .expect("checkpoint committed by rank 0");
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 2)
                    .unwrap()
                    .with_dp_sharding(handle.rank(), handle.world_size())
                    .unwrap();
                loader.load_state(&StreamState {
                    cursor: meta.stream_state.cursor,
                    epoch: meta.stream_state.epoch,
                    ..StreamState::default()
                });
                let mut tail_losses = Vec::new();
                for s in meta.step..total_steps {
                    let b = loader.next_batch().unwrap();
                    let (m_next, loss) = ddp_train_step(
                        &handle,
                        model,
                        &mut optim,
                        None,
                        None,
                        s as f32 / total_steps as f32,
                        &[b],
                        sched.lr_at(s),
                        1.0,
                        None,
                        MtpStepOptions::default(),
                        &dev,
                    )
                    .unwrap();
                    model = m_next;
                    tail_losses.push((s, loss));
                }
                tail_losses
            }));
        }
        let tail0 = threads2.remove(0).join().unwrap();
        let tail1 = threads2.remove(0).join().unwrap();
        for ((s, l0), (_, l1)) in tail0.iter().zip(tail1.iter()) {
            assert!((l0 - l1).abs() <= 1e-6);
            let diff = (*l0 as f64 - ref_losses[*s] as f64).abs();
            assert!(
                diff <= 1e-4,
                "resumed DDP step {s}: {l0} vs ref {} (diff={diff:.3e})",
                ref_losses[*s]
            );
        }
    }

    #[test]
    fn ddp_abort_unblocks_peer_rank_without_deadlock() {
        let mut handles = LocalProcessGroup::spawn(2).unwrap();
        let h0 = handles.remove(0);
        let h1 = handles.remove(0);

        let t0 = thread::spawn(move || h0.all_reduce_sum_f32(&[1.0, 2.0]));
        // Rank 1 fails early and aborts instead of entering the barrier
        h1.abort();
        let r0 = t0.join().expect("rank 0 must not panic");
        assert!(
            r0.is_err(),
            "rank 0 should fail fast with Err after peer abort instead of deadlocking"
        );
    }

    #[test]
    fn ddp_2rank_hybrid_3d_moe_matches_1rank_grad_accum_fp32() {
        use crate::muon::{BalanceMode, MuonConfig};

        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.attn_layers = Some(vec![1]);
        cfg.n_attn_heads = Some(2);
        cfg.n_kv_heads = Some(1);
        cfg.n_experts = 4;
        cfg.top_k = 2;
        cfg.n_shared_experts = 1;
        cfg.moe_d_ff = Some(32);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("hybrid_ddp.bin");
        write_synthetic_u16_shard(&shard, 4096, cfg.vocab_size, 31).unwrap();

        let steps = 4usize;
        let sched = CosineSchedule::new(3e-4, 1, steps);

        // 1. Reference: 1-rank with batch_size=2, grad_accum=2
        let dev0 = Default::default();
        let mut ref_model = ActiveModel::<CpuAd>::init(&cfg, 99, &dev0);
        let mut ref_optim = build_fp32_master_adamw(0.01, 0.999).init();
        let mut ref_muon = MuonGroup::new(MuonConfig::default());
        let mut ref_balancers: Vec<MoEBalancer> = (0..cfg.n_layers)
            .map(|_| MoEBalancer::new(cfg.n_experts, 1e-3, 0.1, BalanceMode::Id))
            .collect();
        let mut ref_loader = PackedLoader::open(&shard, cfg.vocab_size, cfg.seq_len, 2).unwrap();
        let mut ref_losses = Vec::with_capacity(steps);
        for s in 0..steps {
            let b0 = ref_loader.next_batch().unwrap();
            let b1 = ref_loader.next_batch().unwrap();
            let (m_next, loss) = train_step_active_accum(
                ref_model,
                &mut ref_optim,
                Some(&mut ref_muon),
                Some(&mut ref_balancers),
                s as f32 / steps as f32,
                &[b0, b1],
                sched.lr_at(s),
                1.0,
                None,
                &dev0,
            );
            ref_model = m_next;
            ref_losses.push(loss);
        }

        // 2. 2-rank DDP: world_size=2, batch_size=2, grad_accum=1 per rank with BucketPlan
        let handles = LocalProcessGroup::spawn(2).unwrap();
        let mut joins = Vec::new();
        for h in handles {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            joins.push(thread::spawn(move || {
                let dev = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 99, &dev);
                let plan = BucketPlan::from_model(&model, 1);
                let comm = LocalHostBackend::new(h.clone());
                let mut optim = build_fp32_master_adamw(0.01, 0.999).init();
                let mut muon = MuonGroup::new(MuonConfig::default());
                let mut balancers: Vec<MoEBalancer> = (0..cfg_c.n_layers)
                    .map(|_| MoEBalancer::new(cfg_c.n_experts, 1e-3, 0.1, BalanceMode::Id))
                    .collect();
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 2)
                    .unwrap()
                    .with_dp_sharding(h.rank(), h.world_size())
                    .unwrap();
                let mut losses = Vec::with_capacity(steps);
                for s in 0..steps {
                    let b = loader.next_batch().unwrap();
                    let (m_next, loss, _) = crate::optim::train_step_active_unified(
                        model,
                        &mut optim,
                        Some(&mut muon),
                        Some(&mut balancers),
                        s as f32 / steps as f32,
                        std::slice::from_ref(&b),
                        sched.lr_at(s),
                        1.0,
                        None,
                        MtpStepOptions::default(),
                        Some(&comm),
                        Some(&plan),
                        false,
                        &dev,
                    )
                    .unwrap();
                    model = m_next;
                    losses.push(loss);
                }
                let biases: Vec<Vec<f32>> = balancers.iter().map(|b| b.biases().to_vec()).collect();
                (losses, biases)
            }));
        }
        let (l0, b0) = joins.remove(0).join().unwrap();
        let (l1, b1) = joins.remove(0).join().unwrap();
        assert_eq!(b0, b1, "both ranks must have identical MoE router biases");
        let ref_biases: Vec<Vec<f32>> = ref_balancers.iter().map(|b| b.biases().to_vec()).collect();
        for (layer, (rb, db)) in ref_biases.iter().zip(b0.iter()).enumerate() {
            for (e, (a, b)) in rb.iter().zip(db.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "layer {layer} expert {e} bias mismatch: ref={a} ddp={b}"
                );
            }
        }
        for s in 0..steps {
            assert!((l0[s] - l1[s]).abs() <= 1e-6);
            assert!(
                (l0[s] - ref_losses[s]).abs() <= 1e-4,
                "hybrid 3D MoE DDP step {s}: ddp={} vs ref={}",
                l0[s],
                ref_losses[s]
            );
        }
    }

    #[test]
    fn all_reduce_grads_bucketed_partial_none_produces_exact_mean() {
        let mut cfg = toy_test_config();
        cfg.d_model = 16;
        cfg.n_layers = 1;
        cfg.head_dim = 8;
        cfg.d_state = 4;
        cfg.vocab_size = 32;
        cfg.seq_len = 8;
        cfg.chunk_size = Some(4);
        cfg.validate().unwrap();

        let dev = Default::default();
        let model = ActiveModel::<CpuAd>::init(&cfg, 11, &dev);
        let plan = BucketPlan::from_model(&model, 1);
        let target_entry = plan
            .buckets
            .iter()
            .flat_map(|b| b.entries.iter())
            .find(|e| e.ndim == 1)
            .expect("at least one 1D param")
            .clone();

        let handles = LocalProcessGroup::spawn(2).unwrap();
        let mut joins = Vec::new();
        for h in handles {
            let plan_c = plan.clone();
            let entry_c = target_entry.clone();
            joins.push(thread::spawn(move || {
                let d = Default::default();
                let comm = LocalHostBackend::new(h.clone());
                let mut grads = GradientsParams::new();
                if h.rank() == 1 {
                    let vals: Vec<f32> =
                        (0..entry_c.numel).map(|i| (i as f32 + 1.0) * 2.0).collect();
                    let t = Tensor::<NdArray<f32>, 1>::from_data(
                        TensorData::new(vals, [entry_c.shape[0]]),
                        &d,
                    );
                    grads.register::<NdArray<f32>, 1>(entry_c.id, t);
                }
                all_reduce_grads_bucketed::<CpuAd>(&comm, &plan_c, &mut grads, &d, false)
                    .expect("bucketed all-reduce");
                grads
                    .get::<NdArray<f32>, 1>(entry_c.id)
                    .expect("reduced grad registered on both ranks")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            }));
        }
        let g0 = joins.remove(0).join().unwrap();
        let g1 = joins.remove(0).join().unwrap();
        assert_eq!(g0, g1, "both ranks must receive identical reduced grad");
        for (i, &v) in g0.iter().enumerate() {
            let expected = i as f32 + 1.0;
            assert!(
                (v - expected).abs() < 1e-6,
                "idx {i}: expected {expected}, got {v}"
            );
        }
    }

    #[test]
    fn ddp_detach_trunk_preserves_frozen_trunk_weights_under_weight_decay() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.mtp_depth = 1;
        cfg.mtp_loss_weight = 0.5;
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("mtp_detach.bin");
        write_synthetic_u16_shard(&shard, 4096, cfg.vocab_size, 53).unwrap();

        let dev0 = Default::default();
        let init_model = ActiveModel::<CpuAd>::init(&cfg, 77, &dev0);
        let init_bytes = init_model.to_safetensors_bytes(&[]).unwrap();
        let init_st = safetensors::SafeTensors::deserialize(&init_bytes).unwrap();

        let mtp_opts = MtpStepOptions {
            mtp_loss_weight: Some(0.5),
            mtp_soft_kl_weight: None,
            detach_trunk: true,
        };

        let handles = LocalProcessGroup::spawn(2).unwrap();
        let mut joins = Vec::new();
        for h in handles {
            let cfg_c = cfg.clone();
            let shard_c = shard.clone();
            joins.push(thread::spawn(move || {
                let d = Default::default();
                let mut model = ActiveModel::<CpuAd>::init(&cfg_c, 77, &d);
                // Intentionally pass a full (unfiltered) BucketPlan to verify
                // train_step_active_unified still protects frozen trunk params.
                let full_plan = BucketPlan::from_model(&model, 1);
                let comm = LocalHostBackend::new(h.clone());
                let mut optim = build_fp32_master_adamw(0.5, 0.999).init();
                let mut loader = PackedLoader::open(&shard_c, cfg_c.vocab_size, cfg_c.seq_len, 2)
                    .unwrap()
                    .with_dp_sharding(h.rank(), h.world_size())
                    .unwrap();
                for s in 0..3 {
                    let b = loader.next_batch().unwrap();
                    let (m_next, loss, _) = crate::optim::train_step_active_unified(
                        model,
                        &mut optim,
                        None,
                        None,
                        s as f32 / 3.0,
                        std::slice::from_ref(&b),
                        1e-2,
                        1.0,
                        None,
                        mtp_opts,
                        Some(&comm),
                        Some(&full_plan),
                        false,
                        &d,
                    )
                    .unwrap();
                    assert!(loss.is_finite());
                    model = m_next;
                }
                model.to_safetensors_bytes(&[]).unwrap()
            }));
        }
        let r0_bytes = joins.remove(0).join().unwrap();
        let r1_bytes = joins.remove(0).join().unwrap();
        assert_eq!(
            r0_bytes, r1_bytes,
            "both ranks must stay bit-for-bit identical"
        );

        let final_st = safetensors::SafeTensors::deserialize(&r0_bytes).unwrap();
        let mut saw_mtp_change = false;
        for name in init_st.names() {
            let before = init_st.tensor(name).unwrap().data();
            let after = final_st.tensor(name).unwrap().data();
            if name.starts_with("mtp_blocks.") {
                if before != after {
                    saw_mtp_change = true;
                }
            } else {
                assert_eq!(
                    before, after,
                    "frozen trunk param `{name}` mutated under DDP --detach-trunk"
                );
            }
        }
        assert!(
            saw_mtp_change,
            "expected at least one mtp_blocks.* weight to update"
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_ddp_tests {
    use std::sync::Arc;

    use burn::backend::cuda::CudaDevice;
    use burn::backend::{Autodiff, Cuda};
    use burn::tensor::bf16;
    use tempfile::tempdir;

    use super::*;
    use crate::bench::{run_ddp_benchmark, DdpBenchConfig};
    use crate::conformance::toy_test_config;
    use crate::data::write_synthetic_u16_shard;

    fn cuda_gpu_count() -> usize {
        std::process::Command::new("nvidia-smi")
            .arg("-L")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .count()
            })
            .unwrap_or(0)
    }

    #[test]
    fn cuda_ddp_2rank_matches_1rank_grad_accum() {
        if cuda_gpu_count() < 2 {
            eprintln!("skipping cuda_ddp_2rank_matches_1rank_grad_accum (< 2 CUDA GPUs)");
            return;
        }
        let mut cfg = toy_test_config();
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 128;
        cfg.seq_len = 32;
        cfg.chunk_size = Some(16);
        cfg.validate().unwrap();

        let dir = tempdir().unwrap();
        let shard = dir.path().join("cuda_ddp.bin");
        write_synthetic_u16_shard(&shard, 8192, cfg.vocab_size, 41).unwrap();

        let bcfg_fp32 = DdpBenchConfig {
            backend: "rust-burn-cuda-fp32".into(),
            precision: "fp32".into(),
            comm_backend: "cube-nccl".into(),
            world_size: 2,
            grad_accum: 1,
            bucket_mb: 16,
            warmup_steps: 1,
            bench_steps: 3,
            batch_size: 2,
            seed: 42,
            verify_parity: true,
        };
        let rep_fp32 = run_ddp_benchmark::<Autodiff<Cuda<f32, i32>>, _, _>(
            &cfg,
            &shard,
            &bcfg_fp32,
            CudaDevice::new,
            |h| Arc::new(CubeNcclBackend::new(h, 0)),
        )
        .expect("CUDA fp32 2-GPU NCCL DDP bench");
        assert_eq!(rep_fp32.parity_passed, Some(true));

        let bcfg_bf16 = DdpBenchConfig {
            backend: "rust-burn-cuda-bf16".into(),
            precision: "bf16".into(),
            ..bcfg_fp32
        };
        let rep_bf16 = run_ddp_benchmark::<Autodiff<Cuda<bf16, i32>>, _, _>(
            &cfg,
            &shard,
            &bcfg_bf16,
            CudaDevice::new,
            |h| Arc::new(CubeNcclBackend::new(h, 0)),
        )
        .expect("CUDA bf16 2-GPU NCCL DDP bench");
        assert!(rep_bf16.last_loss.is_finite());
        assert_eq!(rep_bf16.parity_passed, Some(true));
    }
}
