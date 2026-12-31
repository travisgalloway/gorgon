//! Multi-Token Prediction (MTP) auxiliary heads with Soft-MTP straight-through KL
//! gradient recovery (`#356`, `#463`, `#595`) and frozen-trunk (`--detach-trunk`) support.
//!
//! Matches `src/model/cuda_backend.py::MTPBlock` and `CUDAMambaModel.forward_with_mtp`
//! with identical `safetensors` key naming (`mtp_blocks.{idx}.*`).

use std::collections::BTreeMap;

use burn::module::ParamId;
use burn::prelude::*;
use gorgon_config::ModelConfig;
use safetensors::SafeTensors;

use crate::kernels::GorgonKernelBackend;
use crate::model::{make_named_param, LinearParam, Mamba2Block, RmsNorm};
use crate::optim::cross_entropy_loss;
use crate::{Result, TrainError};

/// One sequential Multi-Token Prediction block (`mtp_blocks.{idx}.*`).
#[derive(Module, Debug)]
pub struct MtpBlock<B: Backend> {
    pub norm_h: RmsNorm<B>,
    pub norm_e: RmsNorm<B>,
    pub proj: LinearParam<B>,
    pub layer: Mamba2Block<B>,
    pub norm_f: RmsNorm<B>,
    d_model: usize,
}

impl<B: Backend> MtpBlock<B> {
    pub fn init(prefix: &str, cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let d_model = cfg.d_model;
        let norm_h = RmsNorm::new(&format!("{prefix}.norm_h.weight"), d_model, device);
        let norm_e = RmsNorm::new(&format!("{prefix}.norm_e.weight"), d_model, device);
        let proj = LinearParam::init_seeded(
            &format!("{prefix}.proj"),
            2 * d_model,
            d_model,
            false,
            (1.0 / (2.0 * d_model as f64)).sqrt() * 0.5,
            seed.wrapping_add(17),
            device,
        );
        let layer = Mamba2Block::init_seeded(
            &format!("{prefix}.layer"),
            cfg,
            seed.wrapping_add(101),
            device,
        );
        let norm_f = RmsNorm::new(&format!("{prefix}.norm_f.weight"), d_model, device);
        Self {
            norm_h,
            norm_e,
            proj,
            layer,
            norm_f,
            d_model,
        }
    }

    /// Forward pass returning `(aux_logits, h_out)` over `h: (B, L', D)` and `embed: (B, L', D)`.
    pub fn forward(
        &self,
        h: Tensor<B, 3>,
        embed: Tensor<B, 3>,
        shared_lm_head_weight: Tensor<B, 2>,
        seg_ids: Option<&[Vec<i32>]>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>)
    where
        B: GorgonKernelBackend,
    {
        let [b, l, _] = h.dims();
        let h_n = self.norm_h.forward_fused(h);
        let e_n = self.norm_e.forward_fused(embed);
        let he = Tensor::cat(vec![h_n, e_n], 2); // (B, L', 2*D)
        let x = self.proj.forward_3d(he);
        let out = self.layer.forward(x, seg_ids);
        let h_out = self.norm_f.forward_fused(out);
        let [v, d] = shared_lm_head_weight.dims();
        debug_assert_eq!(d, self.d_model);
        let logits = h_out
            .clone()
            .reshape([b * l, d])
            .matmul(shared_lm_head_weight.transpose())
            .reshape([b, l, v]);
        (logits, h_out)
    }

    pub fn param_specs(&self, prefix: &str, out: &mut Vec<(ParamId, String, usize)>) {
        out.push((self.norm_h.weight.id, format!("{prefix}.norm_h.weight"), 1));
        out.push((self.norm_e.weight.id, format!("{prefix}.norm_e.weight"), 1));
        out.push((self.proj.weight.id, format!("{prefix}.proj.weight"), 2));
        self.layer.param_specs(&format!("{prefix}.layer"), out);
        out.push((self.norm_f.weight.id, format!("{prefix}.norm_f.weight"), 1));
    }

    pub fn write_safetensors(
        &self,
        prefix: &str,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        insert_tensor(
            tensors,
            &format!("{prefix}.norm_h.weight"),
            self.norm_h.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.norm_e.weight"),
            self.norm_e.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.proj.weight"),
            self.proj.weight.val(),
        )?;
        self.layer
            .write_safetensors(&format!("{prefix}.layer"), tensors)?;
        insert_tensor(
            tensors,
            &format!("{prefix}.norm_f.weight"),
            self.norm_f.weight.val(),
        )?;
        Ok(())
    }

    pub fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        self.norm_h.weight = make_named_param(
            &format!("{prefix}.norm_h.weight"),
            load_st_1d(st, &format!("{prefix}.norm_h.weight"), device)?,
        );
        self.norm_e.weight = make_named_param(
            &format!("{prefix}.norm_e.weight"),
            load_st_1d(st, &format!("{prefix}.norm_e.weight"), device)?,
        );
        self.proj.weight = make_named_param(
            &format!("{prefix}.proj.weight"),
            load_st_2d(st, &format!("{prefix}.proj.weight"), device)?,
        );
        self.layer
            .load_safetensors(&format!("{prefix}.layer"), st, device)?;
        self.norm_f.weight = make_named_param(
            &format!("{prefix}.norm_f.weight"),
            load_st_1d(st, &format!("{prefix}.norm_f.weight"), device)?,
        );
        Ok(())
    }
}

/// Multi-Token Prediction head container (`mtp_blocks.0..mtp_depth`).
#[derive(Module, Debug)]
pub struct MtpHead<B: Backend> {
    pub blocks: Vec<MtpBlock<B>>,
    pub mtp_loss_weight: f64,
    pub mtp_soft_kl_weight: f64,
}

impl<B: Backend> MtpHead<B> {
    pub fn init(cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let blocks = (0..cfg.mtp_depth)
            .map(|idx| {
                MtpBlock::init(
                    &format!("mtp_blocks.{idx}"),
                    cfg,
                    seed.wrapping_add((idx as u64 + 1) * 100_003),
                    device,
                )
            })
            .collect();
        Self {
            blocks,
            mtp_loss_weight: cfg.mtp_loss_weight,
            mtp_soft_kl_weight: cfg.mtp_soft_kl_weight,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn depth(&self) -> usize {
        self.blocks.len()
    }

    /// Run sequential MTP blocks over `(h_trunk, embed)` with optional Soft-MTP straight-through
    /// KL gradient recovery and optional `detach_trunk` (Stage 6 frozen-trunk self-distillation).
    ///
    /// Returns `(h_ntp_shifted, aux_logits)` where `h_ntp_shifted` has the same forward values
    /// as `h_trunk` (modulo floating-point identity `0.0`) and carries straight-through Soft-MTP
    /// gradients into `mtp_blocks.*`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_soft_kl(
        &self,
        h_trunk: Tensor<B, 3>,
        embed: Tensor<B, 3>,
        shared_lm_head_weight: Tensor<B, 2>,
        seg_ids: Option<&[Vec<i32>]>,
        soft_kl_weight_override: Option<f64>,
        loss_weight_override: Option<f64>,
        detach_trunk: bool,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>)
    where
        B: GorgonKernelBackend,
    {
        let h_base = if detach_trunk {
            h_trunk.detach()
        } else {
            h_trunk
        };
        let embed_base = if detach_trunk { embed.detach() } else { embed };
        let shared_w = if detach_trunk {
            shared_lm_head_weight.detach()
        } else {
            shared_lm_head_weight
        };

        if self.blocks.is_empty() {
            return (h_base, Vec::new());
        }

        let [b, l, d] = h_base.dims();
        let device = h_base.device();
        let alpha = soft_kl_weight_override.unwrap_or(self.mtp_soft_kl_weight);
        let lam = loss_weight_override.unwrap_or(self.mtp_loss_weight);
        let mut curr_h = h_base.clone();
        let mut aux_logits = Vec::with_capacity(self.blocks.len());
        let mut kl_shift: Option<Tensor<B, 3>> = None;

        for (idx, block) in self.blocks.iter().enumerate() {
            let k = idx + 1;
            if l <= k {
                break;
            }
            let l_rem = l - k;
            let h_in = curr_h.slice([0..b, 0..l_rem, 0..d]);
            let e_in = embed_base.clone().slice([0..b, k..l, 0..d]);
            let seg_sliced: Option<Vec<Vec<i32>>> = seg_ids.map(|rows| {
                rows.iter()
                    .map(|r| r[..l_rem.min(r.len())].to_vec())
                    .collect()
            });
            let (mtp_logit, next_h) =
                block.forward(h_in, e_in, shared_w.clone(), seg_sliced.as_deref());
            aux_logits.push(mtp_logit);

            if alpha > 0.0 && lam > 0.0 {
                let c_k = alpha * lam * (l as f64 / l_rem as f64);
                let delta = (next_h.clone().detach() - next_h.clone()) * c_k;
                let pad = Tensor::<B, 3>::zeros([b, k, d], &device);
                let padded = Tensor::cat(vec![pad, delta], 1);
                kl_shift = Some(match kl_shift {
                    Some(acc) => acc + padded,
                    None => padded,
                });
            }
            curr_h = next_h;
        }

        let h_ntp = match kl_shift {
            Some(shift) => h_base + shift,
            None => h_base,
        };
        (h_ntp, aux_logits)
    }

    pub fn param_specs(&self, out: &mut Vec<(ParamId, String, usize)>) {
        for (idx, block) in self.blocks.iter().enumerate() {
            block.param_specs(&format!("mtp_blocks.{idx}"), out);
        }
    }

    pub fn write_safetensors(
        &self,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        for (idx, block) in self.blocks.iter().enumerate() {
            block.write_safetensors(&format!("mtp_blocks.{idx}"), tensors)?;
        }
        Ok(())
    }

    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>, device: &B::Device) -> Result<()> {
        for (idx, block) in self.blocks.iter_mut().enumerate() {
            block.load_safetensors(&format!("mtp_blocks.{idx}"), st, device)?;
        }
        Ok(())
    }
}

/// Compute combined NTP + Multi-Token Prediction loss:
/// `L = CE(trunk_logits, targets) + mtp_loss_weight * mean_k CE(aux_logits[k-1], targets[:, k..L])`.
pub fn mtp_combined_loss<B: Backend>(
    trunk_logits: Tensor<B, 3>,
    aux_logits: Vec<Tensor<B, 3>>,
    targets: &[i64],
    batch_size: usize,
    seq_len: usize,
    mtp_loss_weight: f64,
    device: &B::Device,
) -> Tensor<B, 1> {
    let ntp_loss = cross_entropy_loss(trunk_logits, targets, device);
    if aux_logits.is_empty() || mtp_loss_weight <= 0.0 {
        return ntp_loss;
    }
    let mut aux_sum: Option<Tensor<B, 1>> = None;
    let mut aux_count = 0usize;
    for (idx, logits_k) in aux_logits.into_iter().enumerate() {
        let k = idx + 1;
        if seq_len <= k {
            break;
        }
        let l_rem = seq_len - k;
        let mut shifted = Vec::with_capacity(batch_size * l_rem);
        for bi in 0..batch_size {
            let row_start = bi * seq_len;
            shifted.extend_from_slice(&targets[(row_start + k)..(row_start + seq_len)]);
        }
        let loss_k = cross_entropy_loss(logits_k, &shifted, device);
        aux_sum = Some(match aux_sum {
            Some(acc) => acc + loss_k,
            None => loss_k,
        });
        aux_count += 1;
    }
    match aux_sum {
        Some(sum) if aux_count > 0 => ntp_loss + (sum / aux_count as f64) * mtp_loss_weight,
        _ => ntp_loss,
    }
}

fn insert_tensor<B: Backend, const D: usize>(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    tensor: Tensor<B, D>,
) -> Result<()> {
    let shape = tensor.dims().to_vec();
    let vals: Vec<f32> = tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| TrainError::Invalid(format!("export tensor {name}: {e:?}")))?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    tensors.insert(name.to_string(), (shape, bytes));
    Ok(())
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .map_err(|e| TrainError::Invalid(format!("missing safetensors key {name}: {e}")))?;
    let shape = view.shape().to_vec();
    let raw = view.data();
    let vals: Vec<f32> = match view.dtype() {
        safetensors::Dtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        safetensors::Dtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        safetensors::Dtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        other => {
            return Err(TrainError::Invalid(format!(
                "unsupported dtype {other:?} for {name}"
            )))
        }
    };
    Ok((shape, vals))
}

fn load_st_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 1 {
        return Err(TrainError::Invalid(format!(
            "expected 1D tensor for {name}, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(TensorData::new(vals, [shape[0]]), device))
}

fn load_st_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let (shape, vals) = read_st_f32(st, name)?;
    if shape.len() != 2 {
        return Err(TrainError::Invalid(format!(
            "expected 2D tensor for {name}, got {shape:?}"
        )));
    }
    Ok(Tensor::from_data(
        TensorData::new(vals, [shape[0], shape[1]]),
        device,
    ))
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::backend::{Autodiff, NdArray};
    use burn::tensor::{Int, TensorData};

    use super::*;
    use crate::conformance::{assert_allclose, toy_test_config, FP32_ATOL, FP32_RTOL};
    use crate::model::GorgonMambaLm;

    type CpuAd = Autodiff<NdArray<f32>>;

    #[test]
    fn mtp_frozen_trunk_detach_and_soft_kl_gradients() {
        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.mtp_depth = 2;
        cfg.mtp_loss_weight = 0.3;
        cfg.mtp_soft_kl_weight = 0.5;
        cfg.validate().unwrap();

        let dev = Default::default();
        let model = GorgonMambaLm::<CpuAd>::init(&cfg, 42, &dev);
        let tokens: Vec<i64> = (0..32).map(|i| (i * 7 + 3) % 64).collect();
        let targets: Vec<i64> = (0..32).map(|i| ((i + 1) * 7 + 3) % 64).collect();
        let tok_t =
            Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(tokens.clone(), [2, 16]), &dev);

        // 1. Frozen-trunk mode (`detach_trunk = true`): trunk grads MUST be None, MTP grads finite & non-zero
        let (logits_det, aux_det) =
            model.forward_with_mtp(tok_t.clone(), None, Some(0.5), Some(0.3), true);
        assert_eq!(aux_det.len(), 2);
        assert_eq!(aux_det[0].dims(), [2, 15, 64]);
        assert_eq!(aux_det[1].dims(), [2, 14, 64]);
        let loss_det = mtp_combined_loss(logits_det.clone(), aux_det, &targets, 2, 16, 0.3, &dev);
        let g_det = loss_det.backward();

        assert!(
            model.embedding.grad(&g_det).is_none(),
            "embedding grad must be None when detach_trunk=true"
        );
        assert!(
            model.final_norm.weight.grad(&g_det).is_none(),
            "final_norm grad must be None when detach_trunk=true"
        );
        for (li, layer) in model.layers.iter().enumerate() {
            assert!(
                layer.in_proj.weight.grad(&g_det).is_none(),
                "trunk layer {li} grad must be None when detach_trunk=true"
            );
        }
        for (bi, blk) in model.mtp.blocks.iter().enumerate() {
            let proj_g = blk
                .proj
                .weight
                .grad(&g_det)
                .unwrap_or_else(|| panic!("mtp_blocks.{bi}.proj grad missing"))
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert!(proj_g.iter().all(|v| v.is_finite()));
            assert!(
                proj_g.iter().any(|v| v.abs() > 1e-7),
                "mtp_blocks.{bi}.proj grad is all zeros"
            );
        }

        // 2. Soft-MTP KL straight-through leaves forward trunk logits identical to soft_kl=0
        let (logits_nokl, _) =
            model.forward_with_mtp(tok_t.clone(), None, Some(0.0), Some(0.3), false);
        assert_allclose(
            &logits_det.into_data().to_vec::<f32>().unwrap(),
            &logits_nokl.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "soft_kl_zero_forward_shift",
        );

        // 3. Safetensors roundtrip preserves both trunk and aux MTP logits
        let bytes = model.to_safetensors_bytes().unwrap();
        let mut reloaded = GorgonMambaLm::<CpuAd>::init(&cfg, 999, &dev);
        reloaded.load_safetensors_bytes(&bytes, &dev).unwrap();
        let (l1, a1) = model.forward_with_mtp(tok_t.clone(), None, Some(0.0), Some(0.3), false);
        let (l2, a2) = reloaded.forward_with_mtp(tok_t, None, Some(0.0), Some(0.3), false);
        assert_allclose(
            &l1.into_data().to_vec::<f32>().unwrap(),
            &l2.into_data().to_vec::<f32>().unwrap(),
            FP32_RTOL,
            FP32_ATOL,
            "mtp_safetensors_roundtrip_trunk",
        );
        for (k, (ak1, ak2)) in a1.into_iter().zip(a2).enumerate() {
            assert_allclose(
                &ak1.into_data().to_vec::<f32>().unwrap(),
                &ak2.into_data().to_vec::<f32>().unwrap(),
                FP32_RTOL,
                FP32_ATOL,
                &format!("mtp_safetensors_roundtrip_aux_{k}"),
            );
        }
    }

    #[test]
    fn mtp_cross_language_python_fp32_parity() {
        use std::path::PathBuf;
        use std::process::Command;
        use tempfile::tempdir;

        // Locate repo root + .venv/bin/python (skip gracefully if torch is unavailable)
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .unwrap();
        let py_candidates = [
            repo_root.join(".venv/bin/python"),
            repo_root
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join(".venv/bin/python"))
                .unwrap_or_else(|| PathBuf::from("python3")),
        ];
        let py = match py_candidates.iter().find(|p| p.exists()) {
            Some(p) => p.clone(),
            None => return,
        };
        let probe = Command::new(&py)
            .args(["-c", "import torch, safetensors"])
            .output();
        if !matches!(probe, Ok(ref o) if o.status.success()) {
            return;
        }

        let mut cfg = toy_test_config();
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.head_dim = 16;
        cfg.d_state = 8;
        cfg.vocab_size = 64;
        cfg.seq_len = 16;
        cfg.chunk_size = Some(8);
        cfg.mtp_depth = 2;
        cfg.mtp_loss_weight = 0.3;
        cfg.mtp_soft_kl_weight = 0.0;
        cfg.validate().unwrap();

        let dev = Default::default();
        let model = GorgonMambaLm::<CpuAd>::init(&cfg, 19, &dev);
        let tokens: Vec<i64> = (0..32).map(|i| (i * 5 + 1) % 64).collect();
        let targets: Vec<i64> = (0..32).map(|i| ((i + 1) * 5 + 1) % 64).collect();
        let tok_t =
            Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(tokens.clone(), [2, 16]), &dev);

        let (trunk_logits, aux_logits) =
            model.forward_with_mtp(tok_t, None, Some(0.0), Some(0.3), false);
        let trunk_v = trunk_logits.clone().into_data().to_vec::<f32>().unwrap();
        let aux0_v = aux_logits[0].clone().into_data().to_vec::<f32>().unwrap();
        let aux1_v = aux_logits[1].clone().into_data().to_vec::<f32>().unwrap();

        let loss = mtp_combined_loss(trunk_logits, aux_logits, &targets, 2, 16, 0.3, &dev);
        let grads = loss.backward();
        let proj0_grad = model.mtp.blocks[0]
            .proj
            .weight
            .grad(&grads)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        let dir = tempdir().unwrap();
        let weights_path = dir.path().join("weights.safetensors");
        std::fs::write(&weights_path, model.to_safetensors_bytes().unwrap()).unwrap();
        let ref_json = dir.path().join("rust_ref.json");
        std::fs::write(
            &ref_json,
            serde_json::to_vec(&serde_json::json!({
                "tokens": tokens,
                "targets": targets,
                "trunk": trunk_v,
                "aux0": aux0_v,
                "aux1": aux1_v,
                "proj0_grad": proj0_grad,
            }))
            .unwrap(),
        )
        .unwrap();

        let script = r#"
import json, sys, numpy as np, torch, torch.nn.functional as F
from safetensors.numpy import load_file
sys.path.insert(0, sys.argv[1])
from src.model.blocks import MambaConfig
from src.model.cuda_backend import CUDAMambaModel

cfg = MambaConfig(
    d_model=32, n_layers=2, d_state=8, expand=2, d_conv=4, head_dim=16,
    vocab_size=64, seq_len=16, tie_embeddings=True, precision="fp32",
    chunk_size=8, mtp_depth=2, mtp_loss_weight=0.3, mtp_soft_kl_weight=0.0,
)
model = CUDAMambaModel(cfg, device="cpu")
raw = load_file(sys.argv[2])
model._load_portable(raw)

ref = json.load(open(sys.argv[3]))
toks = np.array(ref["tokens"], dtype=np.int64).reshape(2, 16)
tgts = torch.tensor(ref["targets"], dtype=torch.long).reshape(2, 16)

logits, aux = model.forward_with_mtp(toks, detach_trunk=False)
loss = F.cross_entropy(logits.reshape(-1, 64), tgts.reshape(-1))
aux_loss = 0.5 * (
    F.cross_entropy(aux[0].reshape(-1, 64), tgts[:, 1:].reshape(-1))
    + F.cross_entropy(aux[1].reshape(-1, 64), tgts[:, 2:].reshape(-1))
)
(loss + 0.3 * aux_loss).backward()

checks = [
    ("trunk", logits.detach().numpy().ravel(), np.array(ref["trunk"], dtype=np.float32)),
    ("aux0", aux[0].detach().numpy().ravel(), np.array(ref["aux0"], dtype=np.float32)),
    ("aux1", aux[1].detach().numpy().ravel(), np.array(ref["aux1"], dtype=np.float32)),
    ("proj0_grad", model.mtp_blocks[0].proj.weight.grad.detach().numpy().ravel(), np.array(ref["proj0_grad"], dtype=np.float32)),
]
for name, py_v, rs_v in checks:
    diff = float(np.max(np.abs(py_v - rs_v)))
    assert diff <= 1e-4, f"{name} max_abs_diff={diff:.3e} > 1e-4"
print("PYTHON_MTP_PARITY_OK")
"#;
        let out = Command::new(&py)
            .args([
                "-c",
                script,
                repo_root.to_str().unwrap(),
                weights_path.to_str().unwrap(),
                ref_json.to_str().unwrap(),
            ])
            .output()
            .expect("spawn python parity check");
        assert!(
            out.status.success(),
            "Python MTP parity failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
