//! Engram conditional N-gram memory (#461, #550) in pure Rust.
//!
//! Uses native `u64` SplitMix64 (`0x474F52474F4E5F45`) bit-identical to `src/model/engram.py`,
//! compact safe INT8/fp32 table lookup (zero `unsafe`), RMSNorm gate, and depthwise causal Conv1d.

use candle_core::{DType, Device, Tensor, D};

use crate::engine::config::ModelConfig;
use crate::engine::ops::{
    causal_depthwise_conv1d_prefill, causal_depthwise_conv1d_step, normalize_conv1d_weight,
    sigmoid, silu, RmsNorm,
};
use crate::engine::quant::{EngramTable, LinearLayer, WeightStore};
use crate::error::Result;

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

/// Deterministic odd `u64` hash multipliers of shape `(n_heads, max_order)`
/// bit-identical to `src/model/engram.py::engram_hash_multipliers`.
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

/// Compute Engram table indices `(n_tables, tokens.len())` for a sequence with optional
/// prior token history `(max_order - 1)` and return `(indices, new_history)`.
///
/// Bit-identical to `src/model/engram.py::compute_engram_indices_np` and
/// `compute_engram_step_indices_np`.
pub fn compute_engram_indices(
    tokens: &[u32],
    history: &[u32],
    orders: &[usize],
    n_heads: usize,
    table_size: usize,
) -> (Vec<Vec<usize>>, Vec<u32>) {
    let max_order = orders.iter().copied().max().unwrap_or(2);
    let hist_len = max_order.saturating_sub(1);
    let mult = engram_hash_multipliers(n_heads, max_order);
    let p = table_size as u64;

    // Build combined buffer: [history (padded left with 0 to hist_len), tokens]
    let mut full = Vec::with_capacity(hist_len + tokens.len());
    if history.len() < hist_len {
        full.resize(hist_len - history.len(), 0u32);
        full.extend_from_slice(history);
    } else {
        full.extend_from_slice(&history[history.len() - hist_len..]);
    }
    full.extend_from_slice(tokens);

    let l = tokens.len();
    let n_tables = orders.len() * n_heads;
    let mut out = vec![vec![0usize; l]; n_tables];

    let mut t_idx = 0;
    for &order in orders {
        for mult_k in mult.iter().take(n_heads) {
            for (pos, slot) in out[t_idx].iter_mut().enumerate() {
                let cur_idx = hist_len + pos;
                let mut acc = (full[cur_idx] as u64).wrapping_mul(mult_k[0]);
                for (m, &mul) in mult_k.iter().enumerate().take(order).skip(1) {
                    let lag_tok = full[cur_idx - m] as u64;
                    acc ^= lag_tok.wrapping_mul(mul);
                }
                *slot = (acc % p) as usize;
            }
            t_idx += 1;
        }
    }

    let new_history = full[full.len() - hist_len..].to_vec();
    (out, new_history)
}

/// Recurrent conv state for a single `EngramBlock`.
#[derive(Debug, Clone)]
pub struct EngramBlockState {
    pub conv_state: Option<Tensor>,
}

/// Lightweight ReplaySSM buffer for an `EngramBlock` during `verify_block`.
#[derive(Debug, Clone)]
pub struct EngramReplay {
    pub pre_conv_state: Option<Tensor>,
    /// Normalized gated values `un` of shape `(1, M, d_model)` for fast rollback.
    pub un_seq: Option<Tensor>,
}

/// Pre-block Engram conditional N-gram memory module.
#[derive(Debug, Clone)]
pub struct EngramBlock {
    pub tables: Vec<EngramTable>,
    pub w_k: LinearLayer,
    pub w_v: LinearLayer,
    pub norm_h: RmsNorm,
    pub norm_k: RmsNorm,
    pub norm_u: Option<RmsNorm>,
    pub conv_w: Option<Tensor>,
    pub conv_b: Option<Tensor>,
    pub conv_width: usize,
    pub d_model: usize,
    pub head_dim: usize,
    pub inv_sqrt_d: f64,
}

impl EngramBlock {
    pub fn load(store: &WeightStore, prefix: &str, config: &ModelConfig) -> Result<Self> {
        let n_tables = config.engram_n_tables();
        let mut tables = Vec::with_capacity(n_tables);
        for t in 0..n_tables {
            tables.push(store.get_engram_table(&format!("{prefix}.engram_tables.{t}"))?);
        }
        let w_k = store.get_linear(&format!("{prefix}.w_k"), false)?;
        let w_v = store.get_linear(&format!("{prefix}.w_v"), false)?;
        let norm_h = RmsNorm::new(store.get_f32(&format!("{prefix}.norm_h.weight"))?);
        let norm_k = RmsNorm::new(store.get_f32(&format!("{prefix}.norm_k.weight"))?);
        let conv_width = config.engram_conv_width;
        let (norm_u, conv_w, conv_b) = if conv_width > 0 {
            (
                Some(RmsNorm::new(
                    store.get_f32(&format!("{prefix}.norm_u.weight"))?,
                )),
                Some(normalize_conv1d_weight(
                    store.get_f32(&format!("{prefix}.conv.weight"))?,
                    config.d_model,
                    conv_width,
                )?),
                Some(store.get_f32(&format!("{prefix}.conv.bias"))?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            tables,
            w_k,
            w_v,
            norm_h,
            norm_k,
            norm_u,
            conv_w,
            conv_b,
            conv_width,
            d_model: config.d_model,
            head_dim: config.engram_head_dim,
            inv_sqrt_d: 1.0 / (config.d_model as f64).sqrt(),
        })
    }

    pub fn init_state(&self, device: &Device) -> Result<EngramBlockState> {
        if self.conv_width == 0 {
            return Ok(EngramBlockState { conv_state: None });
        }
        let st = Tensor::zeros((1, self.conv_width - 1, self.d_model), DType::F32, device)?;
        Ok(EngramBlockState {
            conv_state: Some(st),
        })
    }

    fn gather_seq(&self, indices: &[Vec<usize>], device: &Device) -> Result<Tensor> {
        let l = indices.first().map_or(0, Vec::len);
        let mut parts = Vec::with_capacity(self.tables.len());
        for (t, table) in self.tables.iter().enumerate() {
            let rows = table.gather_rows_f32(&indices[t])?;
            let tensor = Tensor::from_vec(rows, (1, l, self.head_dim), device)?;
            parts.push(tensor);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Ok(Tensor::cat(&refs, D::Minus1)?)
    }

    fn gate_and_mul(&self, h: &Tensor, e: &Tensor) -> Result<Tensor> {
        let k = self.w_k.forward(e)?;
        let v = self.w_v.forward(e)?;
        let nh = self.norm_h.forward(h)?;
        let nk = self.norm_k.forward(&k)?;
        let dot = ((nh * nk)?.sum_keepdim(D::Minus1)? * self.inv_sqrt_d)?;
        let alpha = sigmoid(&dot)?;
        Ok(alpha.broadcast_mul(&v)?)
    }

    /// Sequence prefill with optional prior state and optional replay capture.
    ///
    /// - `h`: `(1, L, d_model)`
    /// - `indices`: `(n_tables, L)`
    pub fn forward_prefill(
        &self,
        h: &Tensor,
        indices: &[Vec<usize>],
        state: Option<&EngramBlockState>,
        return_delta: bool,
        capture_replay: bool,
    ) -> Result<(Tensor, EngramBlockState, Option<EngramReplay>)> {
        let e = self.gather_seq(indices, h.device())?;
        let u = self.gate_and_mul(h, &e)?;
        if self.conv_width == 0 {
            let out = if return_delta { u } else { (h + u)? };
            let replay = if capture_replay {
                Some(EngramReplay {
                    pre_conv_state: None,
                    un_seq: None,
                })
            } else {
                None
            };
            return Ok((out, EngramBlockState { conv_state: None }, replay));
        }
        let un = self.norm_u.as_ref().expect("norm_u").forward(&u)?;
        let prev_conv = state.and_then(|s| s.conv_state.as_ref());
        let (uc, new_conv) = causal_depthwise_conv1d_prefill(
            &un,
            self.conv_w.as_ref().expect("conv_w"),
            self.conv_b.as_ref().expect("conv_b"),
            prev_conv,
        )?;
        let delta = (u + silu(&uc)?)?;
        let out = if return_delta { delta } else { (h + delta)? };
        let replay = if capture_replay {
            Some(EngramReplay {
                pre_conv_state: prev_conv.cloned(),
                un_seq: Some(un),
            })
        } else {
            None
        };
        Ok((
            out,
            EngramBlockState {
                conv_state: Some(new_conv),
            },
            replay,
        ))
    }

    fn gather_step_batch(&self, indices: &[Vec<usize>], device: &Device) -> Result<Tensor> {
        let b = indices.first().map_or(0, Vec::len);
        let mut parts = Vec::with_capacity(self.tables.len());
        for (t, table) in self.tables.iter().enumerate() {
            let rows = table.gather_rows_f32(&indices[t])?;
            let tensor = Tensor::from_vec(rows, (b, self.head_dim), device)?;
            parts.push(tensor);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Ok(Tensor::cat(&refs, D::Minus1)?)
    }

    /// Single-token step (supports arbitrary batch size `B >= 1`).
    ///
    /// - `h`: `(B, d_model)`
    /// - `indices`: `(n_tables, B)`
    pub fn step(
        &self,
        h: &Tensor,
        indices: &[Vec<usize>],
        state: &EngramBlockState,
        return_delta: bool,
    ) -> Result<(Tensor, EngramBlockState)> {
        let e = self.gather_step_batch(indices, h.device())?; // (B, d_engram)
        let u = self.gate_and_mul(h, &e)?;
        if self.conv_width == 0 {
            let out = if return_delta { u } else { (h + u)? };
            return Ok((out, state.clone()));
        }
        let un = self.norm_u.as_ref().expect("norm_u").forward(&u)?;
        let prev_conv = state
            .conv_state
            .as_ref()
            .expect("engram conv_state initialized");
        let (uc, new_conv) = causal_depthwise_conv1d_step(
            &un,
            self.conv_w.as_ref().expect("conv_w"),
            self.conv_b.as_ref().expect("conv_b"),
            prev_conv,
        )?;
        let delta = (u + silu(&uc)?)?;
        let out = if return_delta { delta } else { (h + delta)? };
        Ok((
            out,
            EngramBlockState {
                conv_state: Some(new_conv),
            },
        ))
    }

    /// Roll back conv state strictly to `accepted` tokens from a `verify_block` replay.
    pub fn rollback_state(
        &self,
        replay: &EngramReplay,
        accepted: usize,
    ) -> Result<EngramBlockState> {
        if self.conv_width == 0 {
            return Ok(EngramBlockState { conv_state: None });
        }
        let pad_len = self.conv_width - 1;
        let Some(un_seq) = replay.un_seq.as_ref() else {
            return Ok(EngramBlockState {
                conv_state: replay.pre_conv_state.clone(),
            });
        };
        let device = un_seq.device();
        let pre = match replay.pre_conv_state.as_ref() {
            Some(s) => s.clone(),
            None => Tensor::zeros((1, pad_len, self.d_model), DType::F32, device)?,
        };
        if accepted == 0 || pad_len == 0 {
            return Ok(EngramBlockState {
                conv_state: Some(pre),
            });
        }
        let kept = un_seq.narrow(1, 0, accepted)?;
        let ext = Tensor::cat(&[&pre, &kept], 1)?;
        let total = ext.dim(1)?;
        let new_conv = ext.narrow(1, total - pad_len, pad_len)?;
        Ok(EngramBlockState {
            conv_state: Some(new_conv),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_engram_indices_match_step_by_step() {
        let orders = [2usize, 3];
        let n_heads = 4;
        let table_size = 127;
        let tokens = [11u32, 42, 7, 99, 13, 255];

        let (seq_idx, seq_hist) =
            compute_engram_indices(&tokens, &[], &orders, n_heads, table_size);
        let mut hist = vec![0u32; 2];
        for (pos, &tok) in tokens.iter().enumerate() {
            let (step_idx, next_hist) =
                compute_engram_indices(&[tok], &hist, &orders, n_heads, table_size);
            hist = next_hist;
            for t in 0..seq_idx.len() {
                assert_eq!(
                    seq_idx[t][pos], step_idx[t][0],
                    "table {t} pos {pos} mismatch"
                );
            }
        }
        assert_eq!(seq_hist, hist);
    }

    #[test]
    fn splitmix64_engram_handles_edge_tokens_and_len_one() {
        let orders = [2usize, 3];
        let n_heads = 4;
        let table_size = 127;
        let vocab_max = 65535u32;

        // Single-token sequences at bounds 0 and vocab_size - 1
        for tok in [0u32, vocab_max] {
            let (idx, hist) = compute_engram_indices(&[tok], &[], &orders, n_heads, table_size);
            assert_eq!(idx.len(), orders.len() * n_heads);
            assert_eq!(hist, vec![0, tok]);
            for table_idx in &idx {
                assert_eq!(table_idx.len(), 1);
                assert!(table_idx[0] < table_size);
            }
        }

        // Edge-token sequence prefill == step parity
        let edge_tokens = [0u32, vocab_max, 0, vocab_max, 1, 0];
        let (seq_idx, seq_hist) =
            compute_engram_indices(&edge_tokens, &[], &orders, n_heads, table_size);
        let mut hist = vec![0u32; 2];
        for (pos, &tok) in edge_tokens.iter().enumerate() {
            let (step_idx, next_hist) =
                compute_engram_indices(&[tok], &hist, &orders, n_heads, table_size);
            hist = next_hist;
            for t in 0..seq_idx.len() {
                assert_eq!(seq_idx[t][pos], step_idx[t][0]);
            }
        }
        assert_eq!(seq_hist, hist);
    }
}
