# 02. Native Rust Training and Post-Training (`gorgon-train`)

> **Primary Stack (2026-12-31).** All further training, post-training, debugging, and optimization run in Rust [`harness/crates/gorgon-train`](../../harness/crates/gorgon-train) powered by **Burn `0.21` + CubeCL `0.10`** and zero-`unsafe` `gorgon-kernels`. The legacy Python training harness (`src/train/`, `scripts/train*.py`, `scripts/mvp_*.py`) is **deprecated** and retained strictly for benchmarking and validating `fp32` numerical parity (`<= 1e-4` rel).

```mermaid
flowchart LR
  Shards["gorgon-tok Shards (uint16 / R2)"] --> Data["gorgon-train::data"]
  Cfg["config/*.yaml (gorgon-config)"] --> Model["Burn Hybrid Model + gorgon-kernels"]
  Data --> Loop["gorgon-train (train | posttrain | smoke | bench | soup)"]
  Model --> Loop
  Loop --> Opt["Muon (Polar Express) + AdamW Hybrid"]
  Loop --> Ckpt["Portable .safetensors + Resume State"]
  Ckpt --> Serve["gorgon-serve (local / training pod)"]
  Ckpt -. "fp32 <= 1e-4 parity check" .-> PyRef["Deprecated Python src/model/ Oracle"]
```

---

## 1. Rust Training CLI (`gorgon-train`, `#655`)

Located in `harness/crates/gorgon-train`, the training CLI shares model configs (`gorgon-config`) and GPU kernels (`gorgon-kernels`) with `gorgon-serve`.

- **`gorgon-train inspect`.** Validates `config/*.yaml`, prints parameter breakdowns (active vs. total, MoE, Engram), and checks memory budgets.
- **`gorgon-train smoke`.** Runs a fast end-to-end forward/backward pass, loss finiteness check, and checkpoint resume exactness gate.
- **`gorgon-train train`.** Runs pretraining with a WSD learning-rate schedule (`warmup` → `stable` → `linear/cosine decay`), Polar Express **Muon + AdamW** hybrid optimizer, gradient accumulation, ID Balancing for MoE routing, and portable `.safetensors` checkpoint export.
- **`gorgon-train posttrain`.** Runs supervised fine-tuning (SFT with response-only masked CE), DPO, and RLVR policy updates. On-policy rollout generation is tracked in `#654`.
- **`gorgon-train bench`.** Runs throughput (`tok/s`), MFU, and VRAM micro-benchmarks across Metal (WGPU) and CUDA (`burn-cuda` / CubeCL).
- **`gorgon-train soup`.** Computes deterministic fp32-accumulated checkpoint soups over WSD annealing checkpoints and emits a SHA-256 manifest.

## 2. Active Rust Training Roadmap

- **Optimizer and parallelism scaling.** ZeRO-1/2 sharding for Muon + AdamW (`#651`) and MoE Expert Parallelism (`EP=2/4/8`) via CubeCL `to_client_tensor` (`#652`).
- **Native quantization export.** Rust `gorgon-train quantize` for W4A16/KV8 + INT8 Engram export (`#653`).
- **On-policy post-training.** Rust-driven on-policy rollout generation for DPO/RLVR (`#654`), interfacing with colocated `gorgon-serve` or Python/Linux `src/lsp/` reward verifiers.
- **Test coverage.** Integration tests under `harness/crates/gorgon-train/tests/` (`#662`).

## 3. Optimizer and Curriculum Invariants

- **Muon / AdamW split.** 2D hidden weight matrices (attention projections, MoE experts, Mamba `out_proj`, Engram `w_k`/`w_v`) use Polar Express orthogonalized **Muon** with Moonlight RMS scaling and decoupled weight decay. Embeddings, norms, 1D biases, routers, `dt_bias`, and Mamba `in_proj`/`x_proj` use **AdamW**.
- **Checkpointing contract.** Portable weights (`.safetensors` plus `.config.json` with `stage_meta`) remain strictly separated from optimizer and scheduler resume state so any checkpoint loads directly into `gorgon-serve` or Python parity verifiers.
- **Training run records (`AGENTS.md` pillar).** Every training run that publishes a checkpoint must add a dated record in `docs/training-runs/<YYYY-MM-DD>-<version>-<stage>.md`, update `docs/benchmarks.md`, and check in raw eval JSONs under `results/`.

## 4. Deprecated Python Hardware Seam (Parity and Benchmark Reference Only)

- **Single seam (`src/model/interface.py`).** Portable Python above the seam (`src/data/`, `src/train/`, `src/serve/`, `src/eval/`, `src/conformance/`, `src/lsp/`, `src/runtime/`) must never import `mlx`, `torch`, or `bitsandbytes`. `tests/test_import_guard.py` enforces this boundary.
- **9 backend modules in `src/model/`.** Only `backend.py`, `cuda_backend.py`, `cuda_train_step.py`, `cuda_muon.py`, `cuda_distributed.py`, `mlx_backend.py`, `mlx_train_step.py`, `metal_kernels.py`, and `mlx_lm_adapter.py` may touch hardware libraries.
- **Policy.** Do not invest new feature work in Python training (`#619`, `#630`, `#631`, and `#632` are parked). Keep the Python stack working strictly as the `fp32` numerical parity oracle and historical benchmark baseline for `gorgon-train`.
