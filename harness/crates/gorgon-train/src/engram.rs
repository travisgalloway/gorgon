//! Engram conditional N-gram memory block in Burn matching `src/model/engram.py`
//! and `harness/crates/gorgon-serve/src/engine/engram.rs`.

use std::collections::BTreeMap;

use burn::module::{Module, Param};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::{Int, TensorData};
use gorgon_config::ModelConfig;
use safetensors::SafeTensors;

use crate::kernels::GorgonKernelBackend;
use crate::model::{
    init_embedding_param, insert_tensor, load_st_1d, load_st_2d, load_st_3d, make_named_param,
    LinearParam, RmsNorm,
};
use crate::{Result, TrainError};

/// Fixed SplitMix64 seed (`"GORGON_E"` in ASCII) matching `src/model/engram.py`.
pub const ENGRAM_HASH_SEED: u64 = 0x474F_5247_4F4E_5F45;

#[inline]
fn splitmix64_next(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (s, z)
}

/// Deterministic odd `u64` hash multipliers of shape `(n_heads, max_order)`.
pub fn engram_hash_multipliers(n_heads: usize, max_order: usize) -> Vec<Vec<u64>> {
    let mut state = ENGRAM_HASH_SEED;
    let mut out = vec![vec![0u64; max_order]; n_heads];
    for row in &mut out {
        for cell in row.iter_mut() {
            let (next_state, val) = splitmix64_next(state);
            state = next_state;
            *cell = val | 1;
        }
    }
    out
}

/// Compute batched Engram table indices of shape `(n_tables, B * L)` for `tokens` of shape `(B, L)`.
pub fn compute_engram_indices_batched(
    tokens: &[i64],
    batch_size: usize,
    seq_len: usize,
    orders: &[usize],
    n_heads: usize,
    table_size: usize,
) -> Vec<Vec<i64>> {
    compute_engram_indices_batched_segmented(
        tokens, batch_size, seq_len, orders, n_heads, table_size, None,
    )
}

/// Compute batched Engram table indices with optional `seg_ids` document-boundary isolation.
pub fn compute_engram_indices_batched_segmented(
    tokens: &[i64],
    batch_size: usize,
    seq_len: usize,
    orders: &[usize],
    n_heads: usize,
    table_size: usize,
    seg_ids: Option<&[Vec<i32>]>,
) -> Vec<Vec<i64>> {
    let max_order = orders.iter().copied().max().unwrap_or(2);
    let hist_len = max_order.saturating_sub(1);
    let mult = engram_hash_multipliers(n_heads, max_order);
    let p = table_size as u64;
    let n_tables = orders.len() * n_heads;
    let mut out = vec![vec![0i64; batch_size * seq_len]; n_tables];

    for b in 0..batch_size {
        let mut full = Vec::with_capacity(hist_len + seq_len);
        full.resize(hist_len, 0u64);
        for t in 0..seq_len {
            full.push(tokens[b * seq_len + t].max(0) as u64);
        }
        let seg_row = seg_ids.and_then(|s| s.get(b));
        let mut t_idx = 0;
        for &order in orders {
            for mult_k in mult.iter().take(n_heads) {
                for pos in 0..seq_len {
                    let cur_idx = hist_len + pos;
                    let cur_seg = seg_row.and_then(|r| r.get(pos)).copied();
                    let mut acc = full[cur_idx].wrapping_mul(mult_k[0]);
                    for (m, &mul) in mult_k.iter().enumerate().take(order).skip(1) {
                        let same_doc = match (cur_seg, seg_row) {
                            (Some(cs), Some(r)) if pos >= m => r.get(pos - m).copied() == Some(cs),
                            (Some(_), Some(_)) => false,
                            _ => true,
                        };
                        if same_doc {
                            acc ^= full[cur_idx - m].wrapping_mul(mul);
                        }
                    }
                    out[t_idx][b * seq_len + pos] = (acc % p) as i64;
                }
                t_idx += 1;
            }
        }
    }
    out
}

/// Differentiable Engram conditional N-gram memory block matching `gorgon-serve/src/engine/engram.rs`.
#[derive(Module, Debug)]
pub struct EngramBlock<B: Backend> {
    pub tables: Vec<Param<Tensor<B, 2>>>,
    pub w_k: LinearParam<B>,
    pub w_v: LinearParam<B>,
    pub norm_h: RmsNorm<B>,
    pub norm_k: RmsNorm<B>,
    pub norm_u: Option<RmsNorm<B>>,
    pub conv_weight: Option<Param<Tensor<B, 3>>>,
    pub conv_bias: Option<Param<Tensor<B, 1>>>,
    conv_width: usize,
    d_model: usize,
    head_dim: usize,
    inv_sqrt_d: f32,
}

impl<B: Backend> EngramBlock<B> {
    pub fn init(prefix: &str, cfg: &ModelConfig, seed: u64, device: &B::Device) -> Self {
        let n_tables = cfg.engram_n_tables();
        let table_size = cfg.engram_table_size;
        let head_dim = cfg.engram_head_dim;
        let d_engram = cfg.engram_d_engram();
        let d_model = cfg.d_model;
        let std = (1.0 / d_engram.max(1) as f64).sqrt() * 0.5;

        let tables = (0..n_tables)
            .map(|t| {
                init_embedding_param(
                    &format!("{prefix}.engram_tables.{t}.weight"),
                    table_size,
                    head_dim,
                    seed.wrapping_add((t as u64 + 1) * 17),
                    device,
                )
            })
            .collect();
        let w_k = LinearParam::init_seeded(
            &format!("{prefix}.w_k"),
            d_engram,
            d_model,
            false,
            std,
            seed.wrapping_add(1001),
            device,
        );
        let w_v = LinearParam::init_seeded(
            &format!("{prefix}.w_v"),
            d_engram,
            d_model,
            false,
            std,
            seed.wrapping_add(1002),
            device,
        );
        let norm_h = RmsNorm::new(&format!("{prefix}.norm_h.weight"), d_model, device);
        let norm_k = RmsNorm::new(&format!("{prefix}.norm_k.weight"), d_model, device);

        let conv_width = cfg.engram_conv_width;
        let (norm_u, conv_weight, conv_bias) = if conv_width > 0 {
            let nu = RmsNorm::new(&format!("{prefix}.norm_u.weight"), d_model, device);
            let cw = make_named_param(
                &format!("{prefix}.conv.weight"),
                Tensor::zeros([d_model, 1, conv_width], device),
            );
            let cb = make_named_param(
                &format!("{prefix}.conv.bias"),
                Tensor::zeros([d_model], device),
            );
            (Some(nu), Some(cw), Some(cb))
        } else {
            (None, None, None)
        };

        Self {
            tables,
            w_k,
            w_v,
            norm_h,
            norm_k,
            norm_u,
            conv_weight,
            conv_bias,
            conv_width,
            d_model,
            head_dim,
            inv_sqrt_d: (d_model as f32).sqrt().recip(),
        }
    }

    pub fn param_specs(&self, prefix: &str, out: &mut Vec<(burn::module::ParamId, String, usize)>) {
        for (t, tbl) in self.tables.iter().enumerate() {
            out.push((tbl.id, format!("{prefix}.engram_tables.{t}.weight"), 2));
        }
        out.push((self.w_k.weight.id, format!("{prefix}.w_k.weight"), 2));
        out.push((self.w_v.weight.id, format!("{prefix}.w_v.weight"), 2));
        out.push((self.norm_h.weight.id, format!("{prefix}.norm_h.weight"), 1));
        out.push((self.norm_k.weight.id, format!("{prefix}.norm_k.weight"), 1));
        if let Some(ref nu) = self.norm_u {
            out.push((nu.weight.id, format!("{prefix}.norm_u.weight"), 1));
        }
        if let Some(ref cw) = self.conv_weight {
            out.push((cw.id, format!("{prefix}.conv.weight"), 3));
        }
        if let Some(ref cb) = self.conv_bias {
            out.push((cb.id, format!("{prefix}.conv.bias"), 1));
        }
    }

    /// Compute the Engram residual delta for `h: (B, L, d_model)` given precomputed
    /// `indices` of shape `(n_tables, B * L)` and optional packed-document `seg_ids`.
    pub fn forward_delta(
        &self,
        h: Tensor<B, 3>,
        indices: &[Vec<i64>],
        seg_ids: Option<&[Vec<i32>]>,
    ) -> Tensor<B, 3>
    where
        B: GorgonKernelBackend,
    {
        let [b, l, _] = h.dims();
        let device = h.device();

        let mut parts = Vec::with_capacity(self.tables.len());
        for (t, table) in self.tables.iter().enumerate() {
            let idx_t = Tensor::<B, 1, Int>::from_data(
                TensorData::new(indices[t].clone(), [b * l]),
                &device,
            );
            let gathered = table.val().select(0, idx_t).reshape([b, l, self.head_dim]);
            parts.push(gathered);
        }
        let e = Tensor::cat(parts, 2); // (B, L, d_engram)

        let k = self.w_k.forward_3d(e.clone());
        let v = self.w_v.forward_3d(e);
        let nh = self.norm_h.forward_fused(h);
        let nk = self.norm_k.forward_fused(k);
        let dot = (nh * nk).sum_dim(2) * self.inv_sqrt_d; // (B, L, 1)
        let alpha = sigmoid(dot);
        let u = alpha * v; // (B, L, d_model)

        if self.conv_width == 0 {
            return u;
        }
        let un = self
            .norm_u
            .as_ref()
            .expect("norm_u")
            .forward_fused(u.clone());
        let w = self.conv_weight.as_ref().expect("conv_weight").val();
        let bias = self
            .conv_bias
            .as_ref()
            .expect("conv_bias")
            .val()
            .reshape([1, 1, self.d_model]);
        let k_w = self.conv_width;
        let pad = Tensor::zeros([b, k_w - 1, self.d_model], &device);
        let x_ext = Tensor::cat(vec![pad, un], 1);
        let mut acc: Option<Tensor<B, 3>> = None;
        for tap in 0..k_w {
            let lag = k_w - 1 - tap;
            let mut slice = x_ext.clone().slice([0..b, tap..(tap + l), 0..self.d_model]);
            if lag > 0 {
                if let Some(sids) = seg_ids {
                    let mut mask_vals = vec![0.0_f32; b * l];
                    for (bi, row) in sids.iter().enumerate().take(b) {
                        for t in lag..l {
                            if row[t] == row[t - lag] {
                                mask_vals[bi * l + t] = 1.0;
                            }
                        }
                    }
                    let mask =
                        Tensor::<B, 3>::from_data(TensorData::new(mask_vals, [b, l, 1]), &device);
                    slice = slice * mask;
                }
            }
            let wk = w
                .clone()
                .slice([0..self.d_model, 0..1, tap..(tap + 1)])
                .reshape([1, 1, self.d_model]);
            let term = slice * wk;
            acc = Some(match acc {
                Some(a) => a + term,
                None => term,
            });
        }
        let uc = acc.expect("conv_width >= 1") + bias;
        u + silu(uc)
    }

    pub fn write_safetensors(
        &self,
        prefix: &str,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    ) -> Result<()> {
        for (t, table) in self.tables.iter().enumerate() {
            insert_tensor(
                tensors,
                &format!("{prefix}.engram_tables.{t}.weight"),
                table.val(),
            )?;
        }
        insert_tensor(
            tensors,
            &format!("{prefix}.w_k.weight"),
            self.w_k.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.w_v.weight"),
            self.w_v.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.norm_h.weight"),
            self.norm_h.weight.val(),
        )?;
        insert_tensor(
            tensors,
            &format!("{prefix}.norm_k.weight"),
            self.norm_k.weight.val(),
        )?;
        if self.conv_width > 0 {
            if let Some(ref nu) = self.norm_u {
                insert_tensor(tensors, &format!("{prefix}.norm_u.weight"), nu.weight.val())?;
            }
            if let Some(ref cw) = self.conv_weight {
                insert_tensor(
                    tensors,
                    &format!("{prefix}.conv.weight"),
                    cw.val().swap_dims(1, 2),
                )?;
            }
            if let Some(ref cb) = self.conv_bias {
                insert_tensor(tensors, &format!("{prefix}.conv.bias"), cb.val())?;
            }
        }
        Ok(())
    }

    pub fn load_safetensors(
        &mut self,
        prefix: &str,
        st: &SafeTensors<'_>,
        device: &B::Device,
    ) -> Result<()> {
        for (t, table) in self.tables.iter_mut().enumerate() {
            *table = make_named_param(
                &format!("{prefix}.engram_tables.{t}.weight"),
                load_st_2d(st, &format!("{prefix}.engram_tables.{t}.weight"), device)?,
            );
        }
        self.w_k.weight = make_named_param(
            &format!("{prefix}.w_k.weight"),
            load_st_2d(st, &format!("{prefix}.w_k.weight"), device)?,
        );
        self.w_v.weight = make_named_param(
            &format!("{prefix}.w_v.weight"),
            load_st_2d(st, &format!("{prefix}.w_v.weight"), device)?,
        );
        self.norm_h.weight = make_named_param(
            &format!("{prefix}.norm_h.weight"),
            load_st_1d(st, &format!("{prefix}.norm_h.weight"), device)?,
        );
        self.norm_k.weight = make_named_param(
            &format!("{prefix}.norm_k.weight"),
            load_st_1d(st, &format!("{prefix}.norm_k.weight"), device)?,
        );
        if self.conv_width > 0 {
            if let Some(ref mut nu) = self.norm_u {
                nu.weight = make_named_param(
                    &format!("{prefix}.norm_u.weight"),
                    load_st_1d(st, &format!("{prefix}.norm_u.weight"), device)?,
                );
            }
            let raw = load_st_3d(st, &format!("{prefix}.conv.weight"), device)?;
            let dims = raw.dims();
            let c1k = if dims == [self.d_model, 1, self.conv_width] {
                raw
            } else if dims == [self.d_model, self.conv_width, 1] {
                raw.swap_dims(1, 2)
            } else {
                return Err(TrainError::Invalid(format!(
                    "unexpected {prefix}.conv.weight shape: {dims:?}"
                )));
            };
            self.conv_weight = Some(make_named_param(&format!("{prefix}.conv.weight"), c1k));
            self.conv_bias = Some(make_named_param(
                &format!("{prefix}.conv.bias"),
                load_st_1d(st, &format!("{prefix}.conv.bias"), device)?,
            ));
        }
        Ok(())
    }
}
