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

    let total_valid: f32 = targets.iter().take(n).filter(|&&t| t >= 0).count() as f32;
    let denom = total_valid.max(1.0);

    let mut total_nll: Option<Tensor<B, 1>> = None;
    let mut start = 0;
    while start < n {
        let end = (start + chunk).min(n);
        let len = end - start;
        let h_c = h_flat.clone().slice([start..end, 0..d]);
        let logits_c = h_c.matmul(w_t.clone()); // (len, V)
        let log_probs = log_softmax(logits_c, 1);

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
        let mask = Tensor::<B, 1>::from_data(TensorData::new(mask_v, [len]), device);
        let chunk_sum = (nll * mask).sum();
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

/// Compute global L2 gradient norm on-device with a single scalar sync and scale all
/// parameter gradients in place by `min(1.0, max_norm / (global_norm + 1e-6))`,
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
            1 => grads
                .get::<B::InnerBackend, 1>(id)
                .map(|g| g.powf_scalar(2.0).sum()),
            2 => grads
                .get::<B::InnerBackend, 2>(id)
                .map(|g| g.powf_scalar(2.0).sum()),
            3 => grads
                .get::<B::InnerBackend, 3>(id)
                .map(|g| g.powf_scalar(2.0).sum()),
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
    B: AutodiffBackend,
    O: Optimizer<GorgonMambaLm<B>, B>,
{
    assert!(!micro_batches.is_empty(), "micro_batches must be non-empty");
    if micro_batches.len() == 1 {
        return train_step(model, optimizer, &micro_batches[0], lr, grad_clip, device);
    }

    let n = micro_batches.len() as f32;
    let ids = collect_param_ids(&model);
    let mut accum_grads = GradientsParams::new();
    let mut total_loss = 0.0f32;

    for batch in micro_batches {
        let inputs = Tensor::<B, 2, Int>::from_data(
            TensorData::new(batch.inputs.clone(), [batch.batch_size, batch.seq_len]),
            device,
        );
        let logits = model.forward(inputs, None);
        let loss = cross_entropy_loss(logits, &batch.targets, device) / n;
        let loss_val = loss
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("scalar f32 loss")[0];
        total_loss += loss_val;
        let grads = loss.backward();
        let mut step_grads = GradientsParams::from_grads(grads, &model);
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

    if grad_clip > 0.0 {
        clip_global_grad_norm(&model, &mut accum_grads, grad_clip);
    }
    let model = optimizer.step(lr, model, accum_grads);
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
        .convert::<f32>()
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
}
