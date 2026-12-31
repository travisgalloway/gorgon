//! Shared zero-unsafe CubeCL 0.10 GPU kernels and portable CPU fallbacks for Gorgon.
//!
//! Modules:
//! - [`common`]: `rms_norm`, `causal_conv1d_silu`, `block_attn_res_read`, and `engram_gate` forward kernels
//! - [`w4_gemv`]: 4-row-reusing `plane_sum` W4A16 `group_size=64` GEMV with packed `u32` `f16` `(scale, bias)`
//! - [`moe_gemv`]: GPU-indexed batched top-k active-expert MoE GEMV (zero host syncs)
//! - [`mamba2_step`]: single-launch fused Mamba-2 `M=1` recurrent decode step
//! - [`attention_step`]: single-launch fused GQA QK-Norm/RoPE/KV-cache + gated online-softmax decode attention

pub mod attention_step;
pub mod common;
pub mod mamba2_step;
pub mod moe_gemv;
pub mod w4_gemv;

/// Pack two `half::f16` values (`scale` in low 16 bits, `bias` in high 16 bits) into a single `u32`.
#[inline]
pub fn pack_f16_pair(scale: half::f16, bias: half::f16) -> u32 {
    (scale.to_bits() as u32) | ((bias.to_bits() as u32) << 16)
}

/// Unpack `(scale, bias)` from a packed `u32` created by [`pack_f16_pair`].
#[inline]
pub fn unpack_f16_pair(packed: u32) -> (f32, f32) {
    let s = half::f16::from_bits((packed & 0xFFFF) as u16).to_f32();
    let b = half::f16::from_bits(((packed >> 16) & 0xFFFF) as u16).to_f32();
    (s, b)
}
