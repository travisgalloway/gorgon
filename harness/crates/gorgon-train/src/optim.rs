//! LR schedules, fp32 cross-entropy loss, global L2 grad-norm clipping, and AdamW train step.

use std::collections::HashMap;

use burn::module::{AutodiffModule, ModuleMapper, Param, ParamId};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::{AdamWConfig, GradientsParams, LearningRate, Optimizer, SimpleOptimizer};
use burn::prelude::*;
use burn::record::{PrecisionSettings, Record};
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{DType, FloatDType, Int, TensorData};

use crate::data::TokenBatch;
use crate::hybrid::ActiveModel;
use crate::kernels::GorgonKernelBackend;
use crate::model::GorgonMambaLm;
use crate::mtp::mtp_combined_loss;
use crate::muon::{is_muon_param, MoEBalancer, MuonGroup};

/// Linear warmup + cosine decay schedule matching `src/train/schedule.py::CosineSchedule`.
#[derive(Debug, Clone, Copy)]
pub struct CosineSchedule {
    pub base_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineSchedule {
    pub fn new(base_lr: f64, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            base_lr,
            min_lr: base_lr * 0.1,
            warmup_steps,
            total_steps: total_steps.max(1),
        }
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f64 / self.warmup_steps as f64);
        }
        let denom = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress =
            ((step.saturating_sub(self.warmup_steps)) as f64 / denom as f64).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cos
    }
}

/// Exact fp32 cross-entropy loss over `logits: (B, L, V)` and `targets: (B, L)`.
///
/// Targets equal to `-100` are masked out (matching PyTorch `F.cross_entropy(..., ignore_index=-100)`).
pub fn cross_entropy_loss<B: Backend>(
    logits: Tensor<B, 3>,
    targets: &[i64],
    device: &B::Device,
) -> Tensor<B, 1> {
    let [b, l, v] = logits.dims();
    let n = b * l;
    let log_probs = log_softmax(logits.reshape([n, v]).cast(FloatDType::F32), 1); // (N, V) in fp32

    let has_ignore = targets.iter().take(n).any(|&t| t < 0);
    if !has_ignore {
        let idx =
            Tensor::<B, 2, Int>::from_data(TensorData::new(targets[..n].to_vec(), [n, 1]), device);
        return log_probs.gather(1, idx).reshape([n]).neg().mean();
    }

    let mut safe_targets = Vec::with_capacity(n);
    let mut mask_vals = Vec::with_capacity(n);
    let mut valid_count = 0.0f32;
    for &t in targets.iter().take(n) {
        if t < 0 {
            safe_targets.push(0i64);
            mask_vals.push(0.0f32);
        } else {
            safe_targets.push(t);
            mask_vals.push(1.0f32);
            valid_count += 1.0;
        }
    }

    let idx = Tensor::<B, 2, Int>::from_data(TensorData::new(safe_targets, [n, 1]), device);
    let nll = log_probs.gather(1, idx).reshape([n]).neg();
    let mask = Tensor::<B, 1>::from_data(TensorData::new(mask_vals, [n]), (device, DType::F32));
    let denom = valid_count.max(1.0);
    (nll * mask).sum() / denom
}

/// Memory-efficient chunked linear cross-entropy over `hidden: (B, L, D)` and
/// `lm_head_weight: (V, D)`, avoiding materializing the full `(B * L, V)` logits tensor.
pub fn chunked_linear_cross_entropy<B: Backend>(
    hidden: Tensor<B, 3>,
    lm_head_weight: Tensor<B, 2>,
    targets: &[i64],
    chunk_tokens: usize,
    device: &B::Device,
) -> Tensor<B, 1> {
    let [b, l, d] = hidden.dims();
    let n = b * l;
    let chunk = chunk_tokens.max(1).min(n.max(1));
    let h_flat = hidden.reshape([n, d]);
    let w_t = lm_head_weight.transpose(); // (D, V)

    let has_ignore = targets.iter().take(n).any(|&t| t < 0);
    let total_valid: f32 = if has_ignore {
        targets.iter().take(n).filter(|&&t| t >= 0).count() as f32
    } else {
        n as f32
    };
    let denom = total_valid.max(1.0);

    let mut total_nll: Option<Tensor<B, 1>> = None;
    let mut start = 0;
    while start < n {
        let end = (start + chunk).min(n);
        let len = end - start;
        let h_c = h_flat.clone().slice([start..end, 0..d]);
        let logits_c = h_c.matmul(w_t.clone()).cast(FloatDType::F32); // (len, V) in fp32
        let log_probs = log_softmax(logits_c, 1);

        let chunk_sum = if !has_ignore {
            let idx = Tensor::<B, 2, Int>::from_data(
                TensorData::new(targets[start..end].to_vec(), [len, 1]),
                device,
            );
            log_probs.gather(1, idx).reshape([len]).neg().sum()
        } else {
            let mut safe_t = Vec::with_capacity(len);
            let mut mask_v = Vec::with_capacity(len);
            for &t in &targets[start..end] {
                if t < 0 {
                    safe_t.push(0i64);
                    mask_v.push(0.0f32);
                } else {
                    safe_t.push(t);
                    mask_v.push(1.0f32);
                }
            }
            let idx = Tensor::<B, 2, Int>::from_data(TensorData::new(safe_t, [len, 1]), device);
            let nll = log_probs.gather(1, idx).reshape([len]).neg();
            let mask =
                Tensor::<B, 1>::from_data(TensorData::new(mask_v, [len]), (device, DType::F32));
            (nll * mask).sum()
        };
        total_nll = Some(match total_nll {
            Some(acc) => acc + chunk_sum,
            None => chunk_sum,
        });
        start = end;
    }
    total_nll.expect("non-empty sequence") / denom
}

/// Build an AdamW optimizer matching MLX/PyTorch defaults (`betas=(0.9, beta2)`, `eps=1e-8`).
///
/// Note: global L2 grad-norm clipping is applied explicitly in [`train_step`] rather than
/// Burn's per-parameter `GradientClippingConfig::Norm`.
pub fn build_adamw(weight_decay: f32, beta_2: f32) -> AdamWConfig {
    AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(beta_2)
        .with_epsilon(1e-8)
        .with_weight_decay(weight_decay)
}

/// Tensor wrapper whose [`Record`] implementation always serializes and restores in `f32`,
/// preventing `Tensor<B, D>::from_item` from truncating `f32` master weights or optimizer
/// moments down to `B::FloatElem` (`bf16`/`f16`) on checkpoint reload.
#[derive(Clone, Debug)]
pub struct Fp32Tensor<B: Backend, const D: usize>(pub Tensor<B, D>);

impl<B: Backend, const D: usize> Record<B> for Fp32Tensor<B, D> {
    type Item<S: PrecisionSettings> = TensorData;

    fn into_item<S: PrecisionSettings>(self) -> Self::Item<S> {
        self.0.into_data().convert::<f32>()
    }

    fn from_item<S: PrecisionSettings>(item: Self::Item<S>, device: &B::Device) -> Self {
        Self(Tensor::from_data(
            item.convert::<f32>(),
            (device, DType::F32),
        ))
    }
}

/// Configuration for [`Fp32MasterAdamW`], matching PyTorch/MLX AdamW defaults while
/// keeping `f32` master weights and `f32` AdamW moments on reduced-precision backends (`bf16`/`f16`).
#[derive(Debug, Clone, Copy)]
pub struct Fp32MasterAdamWConfig {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}

impl Fp32MasterAdamWConfig {
    pub fn new(weight_decay: f32, beta_2: f32) -> Self {
        Self {
            beta_1: 0.9,
            beta_2,
            epsilon: 1e-8,
            weight_decay,
        }
    }

    pub fn build(&self) -> Fp32MasterAdamW {
        Fp32MasterAdamW {
            beta_1: self.beta_1,
            beta_2: self.beta_2,
            epsilon: self.epsilon,
            weight_decay: self.weight_decay,
        }
    }

    pub fn init<B: AutodiffBackend, M: AutodiffModule<B>>(
        &self,
    ) -> OptimizerAdaptor<Fp32MasterAdamW, M, B> {
        OptimizerAdaptor::from(self.build())
    }
}

/// Build an [`Fp32MasterAdamWConfig`] matching Gorgon defaults (`betas=(0.9, beta2)`, `eps=1e-8`).
///
/// On `fp32` backends this adds zero extra weight copies; on `bf16`/`f16` backends it maintains
/// full-precision `f32` master weights and `f32` first/second moments to prevent update underflow.
pub fn build_fp32_master_adamw(weight_decay: f32, beta_2: f32) -> Fp32MasterAdamWConfig {
    Fp32MasterAdamWConfig::new(weight_decay, beta_2)
}

/// Persistent `f32` state for [`Fp32MasterAdamW`].
#[derive(Record, Clone, Debug)]
pub struct Fp32MasterAdamWState<B: Backend, const D: usize> {
    pub time: usize,
    pub moment_1: Fp32Tensor<B, D>,
    pub moment_2: Fp32Tensor<B, D>,
    pub master_weight: Option<Fp32Tensor<B, D>>,
}

/// Mixed-precision AdamW optimizer that keeps `f32` moments and `f32` master weights on
/// reduced-precision (`bf16`/`f16`) backends while running with zero extra shadow-weight
/// memory on `fp32` backends.
#[derive(Clone, Debug)]
pub struct Fp32MasterAdamW {
    beta_1: f32,
    beta_2: f32,
    epsilon: f32,
    weight_decay: f32,
}

impl<B: Backend> SimpleOptimizer<B> for Fp32MasterAdamW {
    type State<const D: usize> = Fp32MasterAdamWState<B, D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<B, D>,
        grad: Tensor<B, D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<B, D>, Option<Self::State<D>>) {
        let compute_dtype: FloatDType = tensor.dtype().into();
        let is_reduced_precision = compute_dtype != FloatDType::F32;

        let grad_f32 = grad.cast(FloatDType::F32);
        let factor_1 = 1.0 - self.beta_1;
        let factor_2 = 1.0 - self.beta_2;

        let (time, moment_1, moment_2, prev_master) = if let Some(prev) = state {
            let m1 = prev
                .moment_1
                .0
                .cast(FloatDType::F32)
                .mul_scalar(self.beta_1)
                .add(grad_f32.clone().mul_scalar(factor_1));
            let m2 = prev
                .moment_2
                .0
                .cast(FloatDType::F32)
                .mul_scalar(self.beta_2)
                .add(grad_f32.square().mul_scalar(factor_2));
            (prev.time + 1, m1, m2, prev.master_weight.map(|w| w.0))
        } else {
            let m1 = grad_f32.clone().mul_scalar(factor_1);
            let m2 = grad_f32.square().mul_scalar(factor_2);
            (1usize, m1, m2, None)
        };

        let t_i32 = time as i32;
        let m1_hat = moment_1
            .clone()
            .div_scalar(1.0_f32 - self.beta_1.powi(t_i32));
        let m2_hat = moment_2
            .clone()
            .div_scalar(1.0_f32 - self.beta_2.powi(t_i32));
        let raw_delta = m1_hat.div(m2_hat.sqrt().add_scalar(self.epsilon));

        let master_w = if is_reduced_precision {
            match prev_master {
                Some(mw) => mw.cast(FloatDType::F32),
                None => tensor.cast(FloatDType::F32),
            }
        } else {
            tensor
        };

        let decay_rate = lr * (self.weight_decay as f64);
        let decayed = if decay_rate == 0.0 {
            master_w
        } else {
            master_w.mul_scalar(1.0 - decay_rate)
        };
        let updated_f32 = decayed - raw_delta.mul_scalar(lr);

        let (out_tensor, next_master) = if is_reduced_precision {
            (
                updated_f32.clone().cast(compute_dtype),
                Some(Fp32Tensor(updated_f32)),
            )
        } else {
            (updated_f32, None)
        };

        let next_state = Fp32MasterAdamWState {
            time,
            moment_1: Fp32Tensor(moment_1),
            moment_2: Fp32Tensor(moment_2),
            master_weight: next_master,
        };
        (out_tensor, Some(next_state))
    }

    fn to_device<const D: usize>(mut state: Self::State<D>, device: &B::Device) -> Self::State<D> {
        state.moment_1 = Fp32Tensor(state.moment_1.0.to_device(device));
        state.moment_2 = Fp32Tensor(state.moment_2.0.to_device(device));
        state.master_weight = state
            .master_weight
            .map(|w| Fp32Tensor(w.0.to_device(device)));
        state
    }
}

/// Collect all trainable `(ParamId, rank)` pairs for a `GorgonMambaLm` (including MTP and critics).
fn collect_param_ids<B: Backend>(model: &GorgonMambaLm<B>) -> Vec<(ParamId, usize)> {
    model
        .param_specs()
        .into_iter()
        .map(|(id, _, rank)| (id, rank))
        .collect()
}

/// Compute global L2 gradient norm on-device in `FloatDType::F32` with a single scalar sync
/// and scale all parameter gradients in place by `min(1.0, max_norm / (global_norm + 1e-6))`,
/// matching `src/model/cuda_train_step.py`.
pub fn clip_global_grad_norm<B: AutodiffBackend>(
    model: &GorgonMambaLm<B>,
    grads: &mut GradientsParams,
    max_norm: f32,
) -> f64 {
    let ids = collect_param_ids(model);
    let mut total_sq: Option<Tensor<B::InnerBackend, 1>> = None;

    for &(id, rank) in &ids {
        let sq: Option<Tensor<B::InnerBackend, 1>> = match rank {
            1 => grads.get::<B::InnerBackend, 1>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            2 => grads.get::<B::InnerBackend, 2>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            3 => grads.get::<B::InnerBackend, 3>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            _ => None,
        };
        if let Some(s) = sq {
            total_sq = Some(match total_sq {
                Some(acc) => acc + s,
                None => s,
            });
        }
    }

    let sq_sum = match total_sq {
        Some(t) => t
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("scalar f32 grad norm")[0] as f64,
        None => 0.0,
    };

    let global_norm = sq_sum.sqrt();
    if max_norm > 0.0 {
        let scale = (max_norm as f64 / (global_norm + 1e-6)).min(1.0);
        if scale < 1.0 {
            let s = scale as f32;
            for &(id, rank) in &ids {
                match rank {
                    1 => {
                        if let Some(g) = grads.remove::<B::InnerBackend, 1>(id) {
                            grads.register::<B::InnerBackend, 1>(id, g * s);
                        }
                    }
                    2 => {
                        if let Some(g) = grads.remove::<B::InnerBackend, 2>(id) {
                            grads.register::<B::InnerBackend, 2>(id, g * s);
                        }
                    }
                    3 => {
                        if let Some(g) = grads.remove::<B::InnerBackend, 3>(id) {
                            grads.register::<B::InnerBackend, 3>(id, g * s);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    global_norm
}

/// Branchless on-device global L2 gradient-norm clipping with **zero GPU->CPU sync**.
///
/// Computes `scale = min(1.0, max_norm / (sqrt(sum(g * g)) + 1e-6))` on device and scales
/// every parameter gradient in place without stalling the command queue.
pub fn clip_global_grad_norm_device<B: AutodiffBackend>(
    ids: &[(ParamId, usize)],
    grads: &mut GradientsParams,
    max_norm: f32,
) {
    if max_norm <= 0.0 {
        return;
    }
    let mut total_sq: Option<Tensor<B::InnerBackend, 1>> = None;
    for &(id, rank) in ids {
        let sq: Option<Tensor<B::InnerBackend, 1>> = match rank {
            1 => grads.get::<B::InnerBackend, 1>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            2 => grads.get::<B::InnerBackend, 2>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            3 => grads.get::<B::InnerBackend, 3>(id).map(|g| {
                let g32 = g.cast(FloatDType::F32);
                (g32.clone() * g32).sum()
            }),
            _ => None,
        };
        if let Some(s) = sq {
            total_sq = Some(match total_sq {
                Some(acc) => acc + s,
                None => s,
            });
        }
    }
    let Some(sq) = total_sq else {
        return;
    };
    let scale_1d_f32 = (sq.sqrt() + 1e-6_f32)
        .recip()
        .mul_scalar(max_norm)
        .clamp_max(1.0_f32);

    for &(id, rank) in ids {
        match rank {
            1 => {
                if let Some(g) = grads.remove::<B::InnerBackend, 1>(id) {
                    let g_dtype: FloatDType = g.dtype().into();
                    let s = scale_1d_f32.clone().cast(g_dtype);
                    grads.register::<B::InnerBackend, 1>(id, g * s);
                }
            }
            2 => {
                if let Some(g) = grads.remove::<B::InnerBackend, 2>(id) {
                    let g_dtype: FloatDType = g.dtype().into();
                    let s = scale_1d_f32.clone().cast(g_dtype).reshape([1, 1]);
                    grads.register::<B::InnerBackend, 2>(id, g * s);
                }
            }
            3 => {
                if let Some(g) = grads.remove::<B::InnerBackend, 3>(id) {
                    let g_dtype: FloatDType = g.dtype().into();
                    let s = scale_1d_f32.clone().cast(g_dtype).reshape([1, 1, 1]);
                    grads.register::<B::InnerBackend, 3>(id, g * s);
                }
            }
            _ => {}
        }
    }
}

fn accumulate_grads<B: AutodiffBackend>(
    ids: &[(ParamId, usize)],
    step_grads: &mut GradientsParams,
    accum_grads: &mut GradientsParams,
) {
    for &(id, rank) in ids {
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

struct MuonMapper<'a, B: AutodiffBackend> {
    muon: &'a mut MuonGroup<B::InnerBackend>,
    muon_grads_2d: HashMap<ParamId, Tensor<B::InnerBackend, 2>>,
    muon_grads_3d: HashMap<ParamId, Tensor<B::InnerBackend, 3>>,
    base_lr: f64,
}

pub(crate) fn apply_muon_updates<B: AutodiffBackend>(
    model: ActiveModel<B>,
    muon: &mut MuonGroup<B::InnerBackend>,
    muon_grads_2d: HashMap<ParamId, Tensor<B::InnerBackend, 2>>,
    muon_grads_3d: HashMap<ParamId, Tensor<B::InnerBackend, 3>>,
    base_lr: f64,
) -> ActiveModel<B> {
    let mut mapper = MuonMapper::<B> {
        muon,
        muon_grads_2d,
        muon_grads_3d,
        base_lr,
    };
    model.map(&mut mapper)
}

impl<B: AutodiffBackend> ModuleMapper<B> for MuonMapper<'_, B> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let id = param.id;
        if D == 2 {
            let Some(grad) = self.muon_grads_2d.remove(&id) else {
                return param;
            };
            let (param_id, tensor, mapper) = param.consume();
            let inner_w: Tensor<B::InnerBackend, 2> = Tensor::from_primitive(
                burn::tensor::TensorPrimitive::Float(tensor.inner().into_primitive().tensor()),
            );
            let updated_inner = self.muon.step_2d(param_id, inner_w, grad, self.base_lr);
            let updated: Tensor<B, D> =
                Tensor::from_primitive(burn::tensor::TensorPrimitive::Float(B::from_inner(
                    updated_inner.into_primitive().tensor(),
                )))
                .require_grad();
            Param::from_mapped_value(param_id, updated, mapper)
        } else if D == 3 {
            let Some(grad) = self.muon_grads_3d.remove(&id) else {
                return param;
            };
            let (param_id, tensor, mapper) = param.consume();
            let inner_w: Tensor<B::InnerBackend, 3> = Tensor::from_primitive(
                burn::tensor::TensorPrimitive::Float(tensor.inner().into_primitive().tensor()),
            );
            let updated_inner = self.muon.step_3d(param_id, inner_w, grad, self.base_lr);
            let updated: Tensor<B, D> =
                Tensor::from_primitive(burn::tensor::TensorPrimitive::Float(B::from_inner(
                    updated_inner.into_primitive().tensor(),
                )))
                .require_grad();
            Param::from_mapped_value(param_id, updated, mapper)
        } else {
            param
        }
    }
}

/// Optional Multi-Token Prediction runtime overrides passed into [`train_step_active_accum_with_mtp`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpStepOptions {
    pub mtp_loss_weight: Option<f64>,
    pub mtp_soft_kl_weight: Option<f64>,
    pub detach_trunk: bool,
}

/// Synchronized per-stage timing breakdown emitted by [`train_step_active_unified`] when
/// `sync_stages = true` (benchmark mode only).
#[derive(Debug, Clone, Copy, Default)]
pub struct StepTiming {
    pub fwd_bwd_ms: f64,
    pub pack_ms: f64,
    pub comm_ms: f64,
    pub unpack_ms: f64,
    pub opt_ms: f64,
}

/// Unified training step over `ActiveModel<B>` (both pure-Mamba and paired Hybrid) with:
/// - gradient accumulation + optional `seg_ids`
/// - optional `chunked_linear_cross_entropy` (`chunk_ce_tokens`)
/// - optional `MuonGroup` hybrid optimizer (2D hidden weights via Muon, rest via AdamW)
/// - optional `MoEBalancer` update deferred to step end (zero mid-forward GPU->CPU sync)
/// - branchless on-device global L2 grad-norm clipping and deferred loss readback
#[allow(clippy::too_many_arguments)]
pub fn train_step_active_accum<B, O>(
    model: ActiveModel<B>,
    adamw: &mut O,
    muon: Option<&mut MuonGroup<B::InnerBackend>>,
    balancers: Option<&mut [MoEBalancer]>,
    progress: f32,
    micro_batches: &[TokenBatch],
    lr: f64,
    grad_clip: f32,
    chunk_ce_tokens: Option<usize>,
    device: &B::Device,
) -> (ActiveModel<B>, f32)
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<ActiveModel<B>, B>,
{
    train_step_active_accum_with_mtp(
        model,
        adamw,
        muon,
        balancers,
        progress,
        micro_batches,
        lr,
        grad_clip,
        chunk_ce_tokens,
        MtpStepOptions::default(),
        device,
    )
}

/// Unified training step over `ActiveModel<B>` with Multi-Token Prediction (Soft-MTP KL
/// + `--detach-trunk` frozen-trunk self-distillation) support.
#[allow(clippy::too_many_arguments)]
pub fn train_step_active_accum_with_mtp<B, O>(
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
) -> (ActiveModel<B>, f32)
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<ActiveModel<B>, B>,
{
    let (next_model, loss, _) = train_step_active_unified(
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
        None,
        None,
        false,
        device,
    )
    .expect("single-device train_step_active_unified cannot fail on collectives");
    (next_model, loss)
}

/// Unified single-device and multi-rank DDP training step over `ActiveModel<B>` with:
/// - gradient accumulation + optional `seg_ids` + optional MTP
/// - optional static [`crate::dist::BucketPlan`] + [`crate::dist::CollectiveBackend`] gradient all-reduce
/// - on-device global L2 grad-norm clipping + hybrid AdamW/Muon (2D + 3D packed MoE) update
/// - single deferred host control-plane scalar sync (`[loss_sum, layer_0..L-1 loads]`) after optimizer enqueue
/// - optional synchronized per-stage timing breakdown (`sync_stages = true` in `bench` only)
#[allow(clippy::too_many_arguments)]
pub fn train_step_active_unified<B, O>(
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
    comm: Option<&dyn crate::dist::CollectiveBackend<B::InnerBackend>>,
    bucket_plan: Option<&crate::dist::BucketPlan>,
    sync_stages: bool,
    device: &B::Device,
) -> crate::Result<(ActiveModel<B>, f32, StepTiming)>
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<ActiveModel<B>, B>,
{
    if micro_batches.is_empty() {
        return Err(crate::TrainError::Invalid(
            "train_step_active_unified requires non-empty micro_batches".into(),
        ));
    }
    let n_micro = micro_batches.len() as f32;
    let specs = model.param_specs();
    let ids: Vec<(ParamId, usize)> = specs.iter().map(|(id, _, r)| (*id, *r)).collect();
    let route_biases: Vec<Vec<f32>> = balancers
        .as_deref()
        .map(|bs| bs.iter().map(|b| b.biases().to_vec()).collect())
        .unwrap_or_default();

    let mut accum_grads = GradientsParams::new();
    let mut loss_acc: Option<Tensor<B::InnerBackend, 1>> = None;
    let mut load_acc: Vec<Tensor<B::InnerBackend, 1>> = Vec::new();
    let use_mtp = model.has_mtp();
    let mtp_weight = mtp_opts
        .mtp_loss_weight
        .unwrap_or_else(|| model.mtp_loss_weight());

    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let t_fwd_bwd = std::time::Instant::now();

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
        } else if let Some(chunk) = chunk_ce_tokens {
            let (hidden, loads) = model.forward_hidden_device(
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                batch.seg_ids.as_deref(),
                &route_biases,
                device,
            );
            let w = model.lm_head_weight();
            let l = chunked_linear_cross_entropy(hidden, w, &batch.targets, chunk, device);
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
        let loss_inner = loss_scaled.clone().inner();
        loss_acc = Some(match loss_acc {
            Some(acc) => acc + loss_inner,
            None => loss_inner,
        });

        if balancers.is_some() && !layer_loads.is_empty() {
            if load_acc.is_empty() {
                load_acc = layer_loads.into_iter().map(|t| t.inner()).collect();
            } else {
                for (acc, t) in load_acc.iter_mut().zip(layer_loads) {
                    *acc = acc.clone() + t.inner();
                }
            }
        }

        let grads = loss_scaled.backward();
        let mut step_grads = GradientsParams::from_grads(grads, &model);
        if micro_batches.len() == 1 {
            accum_grads = step_grads;
        } else {
            accumulate_grads::<B>(&ids, &mut step_grads, &mut accum_grads);
        }
    }

    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let fwd_bwd_ms = if sync_stages {
        t_fwd_bwd.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // Bucketed on-device gradient all-reduce across DP ranks BEFORE clipping so every rank
    // computes the exact same global norm and applies the exact same optimizer update.
    let bucket_timing = if let Some(c) = comm {
        if c.world_size() > 1 {
            let owned_plan;
            let plan = if mtp_opts.detach_trunk {
                // Never pack/reduce frozen trunk parameters during `--detach-trunk` MTP;
                // registering zero grads for frozen params would trigger AdamW/Muon weight decay.
                owned_plan = crate::dist::BucketPlan::for_pretrain(&model, 64, true);
                &owned_plan
            } else {
                match bucket_plan {
                    Some(p) => p,
                    None => {
                        owned_plan = crate::dist::BucketPlan::for_pretrain(&model, 64, false);
                        &owned_plan
                    }
                }
            };
            crate::dist::all_reduce_grads_bucketed::<B>(
                c,
                plan,
                &mut accum_grads,
                device,
                sync_stages,
            )?
        } else {
            crate::dist::BucketTiming::default()
        }
    } else {
        crate::dist::BucketTiming::default()
    };

    let t_opt = std::time::Instant::now();
    if grad_clip > 0.0 {
        clip_global_grad_norm_device::<B>(&ids, &mut accum_grads, grad_clip);
    }

    // Partition 2D & 3D (packed MoE) Muon parameters out of AdamW grads when Muon is active.
    let mut muon_grads_2d: HashMap<ParamId, Tensor<B::InnerBackend, 2>> = HashMap::new();
    let mut muon_grads_3d: HashMap<ParamId, Tensor<B::InnerBackend, 3>> = HashMap::new();
    if muon.is_some() {
        for (id, name, rank) in &specs {
            if !is_muon_param(name, *rank) {
                continue;
            }
            if *rank == 2 {
                if let Some(g) = accum_grads.remove::<B::InnerBackend, 2>(*id) {
                    muon_grads_2d.insert(*id, g);
                }
            } else if *rank == 3 {
                if let Some(g) = accum_grads.remove::<B::InnerBackend, 3>(*id) {
                    muon_grads_3d.insert(*id, g);
                }
            }
        }
    }

    let mut next_model = adamw.step(lr, model, accum_grads);
    if let Some(ref mut m) = muon {
        if !muon_grads_2d.is_empty() || !muon_grads_3d.is_empty() {
            next_model = apply_muon_updates(next_model, m, muon_grads_2d, muon_grads_3d, lr);
        }
    }
    if sync_stages {
        let _ = B::InnerBackend::sync(device);
    }
    let opt_ms = if sync_stages {
        t_opt.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // Single deferred control-plane host readback + reduction strictly after optimizer enqueue.
    let local_loss = loss_acc
        .expect("non-empty micro_batches")
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("scalar f32 loss")[0];

    let mut local_loads: Vec<Vec<f32>> = Vec::with_capacity(load_acc.len());
    if balancers.is_some() {
        for load_t in load_acc {
            local_loads.push(
                load_t
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("expert loads f32"),
            );
        }
    }

    let loss_val = if let Some(c) = comm.filter(|c| c.world_size() > 1) {
        let mut ctrl = Vec::with_capacity(1 + local_loads.iter().map(Vec::len).sum::<usize>());
        ctrl.push(local_loss);
        for v in &local_loads {
            ctrl.extend_from_slice(v);
        }
        let reduced = c.all_reduce_host_f32(&ctrl, crate::dist::CommReduceOp::Sum)?;
        if let Some(ref mut bals) = balancers {
            let mut cursor = 1usize;
            for (bal, local_v) in bals.iter_mut().zip(local_loads.iter()) {
                let end = cursor + local_v.len();
                bal.update(&reduced[cursor..end], progress);
                cursor = end;
            }
        }
        reduced[0] / (c.world_size() as f32)
    } else {
        if let Some(ref mut bals) = balancers {
            for (bal, host) in bals.iter_mut().zip(local_loads.iter()) {
                bal.update(host, progress);
            }
        }
        local_loss
    };

    Ok((
        next_model,
        loss_val,
        StepTiming {
            fwd_bwd_ms,
            pack_ms: bucket_timing.pack_ms,
            comm_ms: bucket_timing.comm_ms,
            unpack_ms: bucket_timing.unpack_ms,
            opt_ms,
        },
    ))
}

/// Execute one AdamW training step with global L2 grad-norm clipping over 1 or more
/// gradient-accumulated microbatches, returning `(updated_model, mean_loss_f32)`.
pub fn train_step_accum<B, O>(
    model: GorgonMambaLm<B>,
    optimizer: &mut O,
    micro_batches: &[TokenBatch],
    lr: f64,
    grad_clip: f32,
    device: &B::Device,
) -> (GorgonMambaLm<B>, f32)
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<GorgonMambaLm<B>, B>,
{
    assert!(!micro_batches.is_empty(), "micro_batches must be non-empty");
    if micro_batches.len() == 1 {
        return train_step(model, optimizer, &micro_batches[0], lr, grad_clip, device);
    }

    let n = micro_batches.len() as f32;
    let ids = collect_param_ids(&model);
    let mut accum_grads = GradientsParams::new();
    let mut loss_acc: Option<Tensor<B::InnerBackend, 1>> = None;

    for batch in micro_batches {
        let inputs = Tensor::<B, 2, Int>::from_data(
            TensorData::new(batch.inputs.clone(), [batch.batch_size, batch.seq_len]),
            device,
        );
        let logits = model.forward(inputs, batch.seg_ids.as_deref());
        let loss = cross_entropy_loss(logits, &batch.targets, device) / n;
        let loss_inner = loss.clone().inner();
        loss_acc = Some(match loss_acc {
            Some(acc) => acc + loss_inner,
            None => loss_inner,
        });
        let grads = loss.backward();
        let mut step_grads = GradientsParams::from_grads(grads, &model);
        accumulate_grads::<B>(&ids, &mut step_grads, &mut accum_grads);
    }

    if grad_clip > 0.0 {
        clip_global_grad_norm_device::<B>(&ids, &mut accum_grads, grad_clip);
    }
    let model = optimizer.step(lr, model, accum_grads);
    let total_loss = loss_acc
        .expect("non-empty micro_batches")
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("scalar f32 loss")[0];
    (model, total_loss)
}

/// Execute one AdamW training step with global L2 grad-norm clipping, returning `(updated_model, loss_f32)`.
pub fn train_step<B, O>(
    model: GorgonMambaLm<B>,
    optimizer: &mut O,
    batch: &TokenBatch,
    lr: f64,
    grad_clip: f32,
    device: &B::Device,
) -> (GorgonMambaLm<B>, f32)
where
    B: AutodiffBackend + GorgonKernelBackend,
    O: Optimizer<GorgonMambaLm<B>, B>,
{
    let inputs = Tensor::<B, 2, Int>::from_data(
        TensorData::new(batch.inputs.clone(), [batch.batch_size, batch.seq_len]),
        device,
    );
    let logits = model.forward(inputs, batch.seg_ids.as_deref());
    let loss = cross_entropy_loss(logits, &batch.targets, device);
    let loss_inner = loss.clone().inner();
    let grads = loss.backward();
    let mut grads_params = GradientsParams::from_grads(grads, &model);
    if grad_clip > 0.0 {
        let ids = collect_param_ids(&model);
        clip_global_grad_norm_device::<B>(&ids, &mut grads_params, grad_clip);
    }
    let model = optimizer.step(lr, model, grads_params);
    let loss_val = loss_inner
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("scalar f32 loss")[0];
    (model, loss_val)
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::NdArray;

    use super::*;

    type CpuB = NdArray<f32>;

    #[test]
    fn chunked_linear_ce_matches_full_ce() {
        let dev = Default::default();
        let h_data: Vec<f32> = (0..2 * 10 * 16)
            .map(|i| ((i * 23 % 41) as f32 - 20.0) * 0.05)
            .collect();
        let w_data: Vec<f32> = (0..32 * 16)
            .map(|i| ((i * 17 % 37) as f32 - 18.0) * 0.05)
            .collect();
        let h = Tensor::<CpuB, 3>::from_data(TensorData::new(h_data, [2, 10, 16]), &dev);
        let w = Tensor::<CpuB, 2>::from_data(TensorData::new(w_data, [32, 16]), &dev);
        let mut targets: Vec<i64> = (0..20).map(|i| (i * 5) % 32).collect();
        targets[3] = -100;
        targets[17] = -100;

        let logits = h
            .clone()
            .reshape([20, 16])
            .matmul(w.clone().transpose())
            .reshape([2, 10, 32]);
        let full = cross_entropy_loss(logits, &targets, &dev)
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
        let chunked = chunked_linear_cross_entropy(h, w, &targets, 6, &dev)
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(
            (full - chunked).abs() < 1e-5,
            "chunked CE mismatch: full={full}, chunked={chunked}"
        );
    }

    #[test]
    fn active_hybrid_muon_chunked_ce_and_checkpoint_roundtrip() {
        use burn::backend::Autodiff;
        use gorgon_config::ModelConfig;

        use crate::checkpoint::CheckpointStore;
        use crate::data::StreamState;
        use crate::muon::{BalanceMode, MuonConfig};

        type AdB = Autodiff<CpuB>;
        let dev = Default::default();
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "d_model": 32,
                "n_layers": 2,
                "d_state": 8,
                "expand": 2,
                "d_conv": 4,
                "head_dim": 16,
                "dt_rank": "auto",
                "chunk_size": 8,
                "vocab_size": 64,
                "seq_len": 16,
                "tie_embeddings": true,
                "block_mode": "paired",
                "attn_every": 2,
                "n_attn_heads": 2,
                "n_kv_heads": 2,
                "n_experts": 2,
                "top_k": 1,
                "n_shared_experts": 1,
                "moe_d_ff": 32,
                "use_engram": true,
                "engram_layers": [0],
                "engram_orders": [2],
                "engram_n_heads": 2,
                "engram_head_dim": 8,
                "engram_table_size": 31,
                "engram_conv_width": 0,
                "use_block_attn_res": true,
                "attn_res_block_size": 1,
                "attn_res_granularity": "layer"
            }"#,
        )
        .unwrap();
        cfg.validate().unwrap();

        let mut model = ActiveModel::<AdB>::init(&cfg, 7, &dev);
        assert!(model.is_hybrid());
        let mut adamw = build_adamw(0.01, 0.999).init();
        let mut muon = MuonGroup::<CpuB>::new(MuonConfig::default());
        let mut balancers: Vec<MoEBalancer> = (0..cfg.n_layers)
            .map(|_| MoEBalancer::new(cfg.n_experts, 1e-3, 0.1, BalanceMode::Id))
            .collect();

        let batch = TokenBatch {
            batch_size: 1,
            seq_len: 16,
            inputs: (0..16).map(|i| (i * 3 + 1) % 64).collect(),
            targets: (0..16).map(|i| (i * 3 + 2) % 64).collect(),
            seg_ids: Some(vec![vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]]),
        };

        let (m1, loss1) = train_step_active_accum(
            model,
            &mut adamw,
            Some(&mut muon),
            Some(&mut balancers),
            0.0,
            std::slice::from_ref(&batch),
            1e-3,
            1.0,
            Some(8),
            &dev,
        );
        assert!(loss1.is_finite() && loss1 > 0.0, "bad loss1={loss1}");
        model = m1;

        // Verify 3D-packed MoE expert weights were stepped by MuonGroup and roundtrip state bytes.
        let specs = model.param_specs();
        let moe_3d_ids: Vec<ParamId> = specs
            .iter()
            .filter(|(_, name, rank)| {
                *rank == 3
                    && (name.ends_with(".experts.w_gate_up") || name.ends_with(".experts.w_down"))
            })
            .map(|(id, _, _)| *id)
            .collect();
        assert!(
            !moe_3d_ids.is_empty(),
            "expected 3D packed MoE expert params in hybrid model"
        );
        for id in &moe_3d_ids {
            assert!(
                muon.tracks_param(*id),
                "3D packed MoE expert param {id:?} must be tracked by MuonGroup"
            );
        }
        let muon_bytes = muon.export_safetensors_bytes(&specs).unwrap();
        let mut muon_reloaded = MuonGroup::<CpuB>::new(muon.config);
        muon_reloaded
            .load_safetensors_bytes(&muon_bytes, &specs, &dev)
            .unwrap();
        for id in &moe_3d_ids {
            assert!(
                muon_reloaded.tracks_param(*id),
                "reloaded MuonGroup must retain 3D MoE state for {id:?}"
            );
        }

        // Verify CheckpointStore roundtrip with moe_biases persisted in ResumeMeta.
        let tmp = std::env::temp_dir().join(format!("gorgon-hybrid-ckpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut store = CheckpointStore::open(&tmp).unwrap();
        let saved_biases: Vec<Vec<f32>> = balancers.iter().map(|b| b.biases().to_vec()).collect();
        store
            .save_with_biases(
                &model,
                &cfg,
                &adamw,
                1,
                16,
                StreamState {
                    cursor: 1,
                    epoch: 0,
                    ..StreamState::default()
                },
                Some(saved_biases.clone()),
            )
            .unwrap();

        let mut reloaded = ActiveModel::<AdB>::init(&cfg, 99, &dev);
        let fresh_opt = build_adamw(0.01, 0.999).init();
        let (_, meta) = store
            .load_latest(&mut reloaded, fresh_opt, &dev)
            .unwrap()
            .expect("saved slot");
        assert_eq!(meta.step, 1);
        assert_eq!(meta.moe_biases, Some(saved_biases));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fp32_master_adamw_matches_burn_adamw_with_zero_shadow_overhead() {
        use burn::backend::Autodiff;

        use crate::conformance::toy_test_config;

        type AdB = Autodiff<CpuB>;
        let dev = Default::default();

        // Direct SimpleOptimizer check: on fp32 backend, master_weight stays None (zero extra memory).
        let opt = build_fp32_master_adamw(0.01, 0.999).build();
        let w = Tensor::<CpuB, 1>::from_data(TensorData::new(vec![1.0f32, -0.5, 0.25], [3]), &dev);
        let g = Tensor::<CpuB, 1>::from_data(TensorData::new(vec![0.1f32, -0.2, 0.3], [3]), &dev);
        let (_, st) = SimpleOptimizer::<CpuB>::step(&opt, 1e-3, w, g, None);
        let st = st.expect("state initialized");
        assert!(
            st.master_weight.is_none(),
            "fp32 backend should not allocate shadow master_weight"
        );

        // 4-step end-to-end equivalence vs Burn AdamW on toy GorgonMambaLm
        let mut cfg = toy_test_config();
        cfg.seq_len = 16;
        let mut m_ref = GorgonMambaLm::<AdB>::init(&cfg, 19, &dev);
        let bytes = m_ref.to_safetensors_bytes().unwrap();
        let mut m_fp32 = GorgonMambaLm::<AdB>::init(&cfg, 0, &dev);
        m_fp32.load_safetensors_bytes(&bytes, &dev).unwrap();

        let mut o_ref = build_adamw(0.01, 0.999).init();
        let mut o_fp32 = build_fp32_master_adamw(0.01, 0.999).init();

        for step in 0..4usize {
            let batch = TokenBatch {
                batch_size: 2,
                seq_len: 16,
                inputs: (0..32)
                    .map(|i| ((i * 7 + step * 11) % 256) as i64)
                    .collect(),
                targets: (0..32)
                    .map(|i| ((i * 7 + step * 11 + 1) % 256) as i64)
                    .collect(),
                seg_ids: None,
            };
            let (mr, lr_loss) = train_step(m_ref, &mut o_ref, &batch, 3e-4, 1.0, &dev);
            let (mf, lf_loss) = train_step(m_fp32, &mut o_fp32, &batch, 3e-4, 1.0, &dev);
            m_ref = mr;
            m_fp32 = mf;
            assert!(
                (lr_loss - lf_loss).abs() < 1e-6,
                "step {step} loss mismatch: ref={lr_loss}, fp32_master={lf_loss}"
            );
        }
    }
}
