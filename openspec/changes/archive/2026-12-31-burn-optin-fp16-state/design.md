# Design: Opt-In FP16 `ssm_state` and KV Cache (`burn-optin-fp16-state`)

## Context

See `proposal.md` for motivation and scope.
`BurnGorgonEngine` currently allocates all GPU-resident `GpuMambaState::ssm_cur`/`ssm_alt`, `GpuMambaReplay::pre_ssm_state`, and `GpuAttentionState::k_cache`/`v_cache` as `f32` `CubeTensor<R>` buffers via `zeros_f32` / `upload_f32` / `read_f32`. Meanwhile, `gorgon-serve` already parses `--dtype <f32|f16|bf16>` into `WeightPrecision` in `main.rs`, but does not yet forward it to `BurnGorgonEngine`.

## Goals / Non-Goals

**Goals:**
- Halve GPU DRAM bandwidth for `ssm_state` (`75.5 -> 37.75 MB/tok`) and GQA KV caches under `WeightPrecision::F16` via `half::f16` CubeCL tensors.
- Keep all recurrence math (`softplus`, `exp`, `da * h + dx * B`, `h * C`) and GQA QK-norm/RoPE/online-softmax math in `f32`.
- Keep `StateSnapshot` / `HostMambaState` / `BurnAttentionState` in portable `Vec<f32>` so prefix caching and cross-backend snapshots remain unchanged.
- Keep `--dtype f32` and `--parity-fixture` strictly `f32` (`<= 1e-4` rel fp32 parity).

**Non-Goals:**
- Converting `conv_state` (only 36 KB/layer) or scratch activations to `f16`.
- Implementing `bf16` GPU state kernels (`WeightPrecision::BF16` maps to `f32` state on Metal where `bf16` is unsupported, or stays `f32`).

## Architecture & Data Flow

```mermaid
flowchart LR
    CLI["gorgon-serve --engine burn --dtype f16|f32"] --> Load["BurnGorgonEngine::load_from_files_with_precision"]
    Load -->|"dtype == F16"| F16["GpuGorgonModel (f16_state = true)\nssm_state: CubeTensor<f16>\nKV cache: CubeTensor<f16>"]
    Load -->|"dtype == F32 (default parity)"| F32["GpuGorgonModel (f16_state = false)\nssm_state: CubeTensor<f32>\nKV cache: CubeTensor<f32>"]
    F16 -->|"f16 load -> f32 math -> f16 store"| Kernels["mamba2_dt_ssm_step_gated_f16_vec4\ngqa_qk_norm_rope_cache_f16\ngqa_decode_attn_gated_f16"]
    F16 -->|"read_f16_as_f32"| Snap["Portable Host StateSnapshot (Vec<f32>)"]
```

## Decisions

### 1. `half::f16` CubeTensor Helpers (`harness/crates/gorgon-serve/src/engine/burn_engine/quant.rs`)
- **Decision:** Define `pub type RawCubeF16<R> = CubeBackend<R, half::f16, i32, u32>;` and helpers:
  - `zeros_f16(len, dev)`
  - `upload_f32_as_f16(data: &[f32], dev)` (converts `f32` -> `half::f16::from_f32`, clamps finite values safely within `f16` range)
  - `read_f16_as_f32(t, len)` (reads `half::f16::from_bytes(&bytes)` and converts `.to_f32()`)
- **Rationale:** Matches `RawCube<R>` (`CubeBackend<R, f32, i32, u32>`) cleanly with zero `unsafe` code and works on both `WgpuRuntime` (Metal) and `CudaRuntime`.

### 2. `f16` Buffer Copy/Zero Kernels (`harness/crates/gorgon-kernels/src/common.rs`)
- **Decision:** Add `vec_slice_copy_f16_kernel`, `vec_copy_to_offset_f16_kernel`, and `zero_f16_kernel` + launchers (`launch_vec_slice_copy_f16`, `launch_vec_copy_to_offset_f16`, `launch_zero_f16`) operating on `Tensor<half::f16>`.
- **Rationale:** Needed for `GpuMambaState::deep_clone`, `GpuMambaReplay::capture_pre_state`, `GpuAttentionState::ensure_capacity` / `from_host` / `deep_clone`, and `GpuMtpBlock` scratch state zeroing when `f16_state == true`.

### 3. `f16`-State Mamba-2 & GQA Kernels (`mamba2_step.rs`, `attention_step.rs`)
- **Decision:**
  - `mamba2_dt_ssm_step_gated_f16_vec4_kernel`: takes `ssm_state: &Tensor<Vector<half::f16, Const<4>>>` and `next_ssm_state: &mut Tensor<Vector<half::f16, Const<4>>>`. Loads `let s_prev = Vector::<f32, Const<4>>::cast_from(ssm_state[s_base + n]);`, computes `h_new = s_prev * da + dx * B` in `f32`, stores `next_ssm_state[s_base + n] = Vector::<half::f16, Const<4>>::cast_from(h_new);`, and accumulates `y_ssm` in `f32`.
  - `mamba2_ssm_step_gated_f16_kernel`: scalar `half::f16` state variant for `rollback_state_gpu` and non-fused `dt_proj` paths.
  - `gqa_qk_norm_rope_cache_f16_kernel`: writes `half::f16::cast_from(...)` into `k_cache` and `v_cache`.
  - `gqa_decode_attn_gated_f16_kernel`: reads `f32::cast_from(k_cache[...])` and `f32::cast_from(v_cache[...])`, running all dot products and online softmax in `f32`.
- **Rationale:** Zero precision loss in recurrence/softmax arithmetic while halving DRAM state traffic.

### 4. Precision Plumbing & Defaults (`main.rs`, `model.rs`, `mamba2.rs`, `attention.rs`)
- **Decision:**
  - `BurnGorgonEngine::load_from_store_with_precision(config, store, device, precision: WeightPrecision)` and `load_from_files_with_precision(weights, config, device, precision)`.
  - Existing `load_from_store` and `load_from_files` delegate with `WeightPrecision::F32` (zero breaking change for existing callers and parity tests!).
  - `main.rs`:
    - `--parity-fixture` uses `cli.dtype.map(WeightPrecision::from).unwrap_or(WeightPrecision::F32)` (so `tests/test_gorgon_serve_parity.py` runs in strict `F32`).
    - Normal serving / RLVR uses `cli.dtype.map(WeightPrecision::from).unwrap_or_else(|| if matches!(burn_dev, BurnDevice::Metal | BurnDevice::Cuda) { WeightPrecision::F16 } else { WeightPrecision::F32 })`.
  - `f16_state = precision == WeightPrecision::F16`.

## Risks / Trade-offs

- **[Risk] `f16` dynamic range overflow (`> 65504`) in `ssm_state` or KV cache**: Unbounded activations could saturate to `±inf` in `f16`. → **Mitigation:** Gorgon `0.1.0` uses QK-Norm and RMSNorm throughout, keeping state magnitudes O(1); `f32` mode (`--dtype f32`) remains available for any pathological checkpoint.
- **[Risk] `MambaStateCodec::get_mut` / `get_attn_mut` re-uploading `Host` snapshots**: When restoring a `StateSnapshot` (which is `Host` `f32`) onto an `f16_state == true` GPU model, `from_host` must respect `self.f16_state`! → **Mitigation:** Pass `f16_state: bool` into `get_mut` / `get_attn_mut` / `from_host` so restored states match the model's `f16_state` mode!
