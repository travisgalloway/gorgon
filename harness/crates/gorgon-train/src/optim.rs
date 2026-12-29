//! LR schedules, fp32 cross-entropy loss, global L2 grad-norm clipping, and AdamW train step.

use burn::module::ParamId;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Int, TensorData};

use crate::data::TokenBatch;
use crate::model::GorgonMambaLm;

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
    let log_probs = log_softmax(logits.reshape([n, v]), 1); // (N, V)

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
    let mask = Tensor::<B, 1>::from_data(TensorData::new(mask_vals, [n]), device);
    let denom = valid_count.max(1.0);
    (nll * mask).sum() / denom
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

/// Collect all trainable `(ParamId, rank)` pairs for a `GorgonMambaLm`.
fn collect_param_ids<B: Backend>(model: &GorgonMambaLm<B>) -> Vec<(ParamId, usize)> {
    let mut ids = vec![(model.embedding.id, 2), (model.final_norm.weight.id, 1)];
    if let Some(ref head) = model.lm_head {
        ids.push((head.weight.id, 2));
        if let Some(ref b) = head.bias {
            ids.push((b.id, 1));
        }
    }
    for layer in &model.layers {
        ids.push((layer.norm.weight.id, 1));
        ids.push((layer.in_proj.weight.id, 2));
        ids.push((layer.conv_weight.id, 3));
        ids.push((layer.conv_bias.id, 1));
        ids.push((layer.x_proj.weight.id, 2));
        ids.push((layer.dt_proj.weight.id, 2));
        if let Some(ref b) = layer.dt_proj.bias {
            ids.push((b.id, 1));
        }
        ids.push((layer.a_log.id, 1));
        ids.push((layer.d_skip.id, 1));
        ids.push((layer.out_proj.weight.id, 2));
    }
    ids
}

/// Compute global L2 gradient norm in fp64 and scale all parameter gradients in place
/// by `min(1.0, max_norm / (global_norm + 1e-6))`, matching `src/model/cuda_train_step.py`.
pub fn clip_global_grad_norm<B: AutodiffBackend>(
    model: &GorgonMambaLm<B>,
    grads: &mut GradientsParams,
    max_norm: f32,
) -> f64 {
    let ids = collect_param_ids(model);
    let mut sq_sum = 0.0f64;

    for &(id, rank) in &ids {
        let sum_val: Option<f32> = match rank {
            1 => grads.get::<B::InnerBackend, 1>(id).map(|g| {
                g.powf_scalar(2.0)
                    .sum()
                    .into_data()
                    .to_vec::<f32>()
                    .expect("f32 norm")[0]
            }),
            2 => grads.get::<B::InnerBackend, 2>(id).map(|g| {
                g.powf_scalar(2.0)
                    .sum()
                    .into_data()
                    .to_vec::<f32>()
                    .expect("f32 norm")[0]
            }),
            3 => grads.get::<B::InnerBackend, 3>(id).map(|g| {
                g.powf_scalar(2.0)
                    .sum()
                    .into_data()
                    .to_vec::<f32>()
                    .expect("f32 norm")[0]
            }),
            _ => None,
        };
        if let Some(v) = sum_val {
            sq_sum += v as f64;
        }
    }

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
    B: AutodiffBackend,
    O: Optimizer<GorgonMambaLm<B>, B>,
{
    let inputs = Tensor::<B, 2, Int>::from_data(
        TensorData::new(batch.inputs.clone(), [batch.batch_size, batch.seq_len]),
        device,
    );
    let logits = model.forward(inputs, None);
    let loss = cross_entropy_loss(logits, &batch.targets, device);
    let loss_val = loss
        .clone()
        .into_data()
        .to_vec::<f32>()
        .expect("scalar f32 loss")[0];
    let grads = loss.backward();
    let mut grads_params = GradientsParams::from_grads(grads, &model);
    if grad_clip > 0.0 {
        clip_global_grad_norm(&model, &mut grads_params, grad_clip);
    }
    let model = optimizer.step(lr, model, grads_params);
    (model, loss_val)
}
