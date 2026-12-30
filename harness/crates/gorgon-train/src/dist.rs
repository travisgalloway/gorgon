//! Single-node multi-GPU / multi-rank Distributed Data Parallel (DDP) collectives,
//! gradient all-reduce, MoE load all-reduce, and all-rank `SIGTERM` preemption barrier
//! (`all_reduce(MAX)` on stop flag, mirroring `scripts/train_dist.py::_dist_flag_any`).
//!
//! Strictly `unsafe_code = "forbid"` — works across CPU, Apple Silicon Metal, and
//! multi-GPU NVIDIA CUDA (`CudaDevice::new(rank)` per worker thread).

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{DType, TensorData};

use crate::data::TokenBatch;
use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::mtp::mtp_combined_loss;
use crate::muon::{MoEBalancer, MuonGroup};
use crate::optim::{
    chunked_linear_cross_entropy, clip_global_grad_norm_device, cross_entropy_loss, MtpStepOptions,
};
use crate::{Result, TrainError};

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

/// Execute one synchronized DDP training step on a single rank:
/// forward/backward on local microbatches → `all_reduce_grads` (mean) → global L2 grad-norm
/// clip → optimizer step → `all_reduce_sum_f32` MoE load balancing → `all_reduce_mean_f32` loss.
#[allow(clippy::too_many_arguments)]
pub fn ddp_train_step<B, O>(
    handle: &RankHandle,
    model: ActiveModel<B>,
    adamw: &mut O,
    mut muon: Option<&mut MuonGroup<B::InnerBackend>>,
    mut balancers: Option<&mut [MoEBalancer]>,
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
    if micro_batches.is_empty() {
        return Err(TrainError::Invalid(
            "ddp_train_step requires non-empty micro_batches".into(),
        ));
    }
    let n_micro = micro_batches.len() as f32;
    let specs = model.param_specs();
    let ids: Vec<(ParamId, usize)> = specs.iter().map(|(id, _, r)| (*id, *r)).collect();
    let mut shape_collector = ParamShapeCollector {
        shapes: HashMap::with_capacity(ids.len()),
    };
    model.visit(&mut shape_collector);

    let route_biases: Vec<Vec<f32>> = balancers
        .as_deref()
        .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect())
        .unwrap_or_default();

    let use_mtp = model.has_mtp();
    let mtp_weight = mtp_opts
        .mtp_loss_weight
        .unwrap_or_else(|| model.mtp_loss_weight());

    let mut accum_grads = GradientsParams::new();
    let mut local_loss_sum = 0.0f32;
    let mut load_acc: Vec<Vec<f32>> = Vec::new();

    for batch in micro_batches {
        let (loss, layer_loads) = if use_mtp {
            let (logits, aux_logits, loads) = model.forward_with_mtp_device(
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                batch.seg_ids.as_deref(),
                &route_biases,
                mtp_opts.mtp_soft_kl_weight,
                mtp_opts.mtp_loss_weight,
                mtp_opts.detach_trunk,
                device,
            );
            let l = mtp_combined_loss(
                logits,
                aux_logits,
                &batch.targets,
                batch.batch_size,
                batch.seq_len,
                mtp_weight,
                device,
            );
            (l, loads)
        } else if let Some(chunk_tokens) = chunk_ce_tokens {
            let (hidden, loads) = model.forward_hidden_device(
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                batch.seg_ids.as_deref(),
                &route_biases,
                device,
            );
            let lm_w = model.lm_head_weight();
            let l =
                chunked_linear_cross_entropy(hidden, lm_w, &batch.targets, chunk_tokens, device);
            (l, loads)
        } else {
            let (logits, loads) = model.forward_logits_device(
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                batch.seg_ids.as_deref(),
                &route_biases,
                device,
            );
            let l = cross_entropy_loss(logits, &batch.targets, device);
            (l, loads)
        };

        let loss_scaled = if micro_batches.len() > 1 {
            loss / n_micro
        } else {
            loss
        };
        let loss_v = loss_scaled
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("scalar loss")[0];
        local_loss_sum += loss_v;

        if balancers.is_some() && !layer_loads.is_empty() {
            let vals: Vec<Vec<f32>> = layer_loads
                .into_iter()
                .map(|t| {
                    t.inner()
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .expect("moe load f32")
                })
                .collect();
            if load_acc.is_empty() {
                load_acc = vals;
            } else {
                for (acc, v) in load_acc.iter_mut().zip(vals) {
                    for (a, x) in acc.iter_mut().zip(v) {
                        *a += x;
                    }
                }
            }
        }

        let grads = loss_scaled.backward();
        let mut step_grads = GradientsParams::from_grads(grads, &model);
        if micro_batches.len() == 1 {
            accum_grads = step_grads;
        } else {
            for &(id, rank) in &ids {
                match rank {
                    1 => {
                        if let Some(g) = step_grads.remove::<B::InnerBackend, 1>(id) {
                            let merged = match accum_grads.remove::<B::InnerBackend, 1>(id) {
                                Some(prev) => prev + g,
                                None => g,
                            };
                            accum_grads.register::<B::InnerBackend, 1>(id, merged);
                        }
                    }
                    2 => {
                        if let Some(g) = step_grads.remove::<B::InnerBackend, 2>(id) {
                            let merged = match accum_grads.remove::<B::InnerBackend, 2>(id) {
                                Some(prev) => prev + g,
                                None => g,
                            };
                            accum_grads.register::<B::InnerBackend, 2>(id, merged);
                        }
                    }
                    3 => {
                        if let Some(g) = step_grads.remove::<B::InnerBackend, 3>(id) {
                            let merged = match accum_grads.remove::<B::InnerBackend, 3>(id) {
                                Some(prev) => prev + g,
                                None => g,
                            };
                            accum_grads.register::<B::InnerBackend, 3>(id, merged);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // All-reduce gradients across DP ranks BEFORE clipping so every rank computes the
    // exact same global norm and applies the exact same optimizer update.
    handle.all_reduce_grads::<B>(&ids, &shape_collector.shapes, &mut accum_grads, device)?;

    if grad_clip > 0.0 {
        clip_global_grad_norm_device::<B>(&ids, &mut accum_grads, grad_clip);
    }

    let mut muon_grads: HashMap<ParamId, Tensor<B::InnerBackend, 2>> = HashMap::new();
    if muon.is_some() {
        for (id, name, rank) in &specs {
            if *rank == 2 && crate::muon::is_muon_param(name, *rank) {
                if let Some(g) = accum_grads.remove::<B::InnerBackend, 2>(*id) {
                    muon_grads.insert(*id, g);
                }
            }
        }
    }

    let mut next_model = adamw.step(lr, model, accum_grads);
    if let Some(ref mut m) = muon {
        if !muon_grads.is_empty() {
            next_model = crate::optim::apply_muon_updates(next_model, m, muon_grads, lr);
        }
    }

    if let Some(ref mut bals) = balancers {
        for (bal, local_loads) in bals.iter_mut().zip(load_acc) {
            let global_loads = handle.all_reduce_sum_f32(&local_loads)?;
            bal.update(&global_loads, progress);
        }
    }

    let mean_loss = handle.all_reduce_mean_f32(&[local_loss_sum])?[0];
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
}
