# Proposal

## Why

Before committing cloud budget to Stage 3 multi-GPU pretraining of Gorgon `0.1.0` (`config/gorgon-0.1.0.yaml`: 28 paired `[Mamba-2 + MoE]` blocks, `32 top-4 + 1 shared` experts, `d_model=1536`, `moe_d_ff=1024`, ~5.11B total / ~1.14B active params), the CUDA training stack needs an empirical, reproducible benchmark and Go/No-Go gate covering fine-grained MoE kernels (`torch._grouped_mm` vs. `Dao-AILab/sonic-moe`), PyTorch-native Hopper SM90 FP8 (`torchao` vs. Transformer Engine), resident Expert-Parallel (EP) sharding without FSDP2 all-gather of sparse experts, and fused linear cross-entropy (`Liger-Kernel` / `Cut Cross-Entropy`) alongside `Soft-MTP` auxiliary heads. Without a turnkey harness and resident-EP sharding contract verified locally on CPU and ready for one-command execution on Spot H100 SXM (`4x`/`8x`) and A100 hosts, Stage 3 runs risk avoidable MFU loss, HBM OOM at 64k context, or unstable FP8 backward passes.

Affected GitHub issues: `#532` (primary), related to `#240` (Hopper FP8 verification), `#531` (FLA Triton kernels), `#534` (SkyPilot spot failover), and `#576` (`0.1.0` lean 30B pretraining config).

## What Changes

- **Add a comprehensive CUDA MoE, FP8, Fused-CE, and Wave 2 Go/No-Go benchmark suite (`scripts/bench_cuda_moe_fp8.py`)** with a portable gate-evaluation and reporting helper (`src/train/cuda_bench_gates.py`, registered in `tests/test_import_guard.py::PORTABLE_MODULES`, zero `torch`/`mlx` imports):
  - Microbenchmarks `torch._grouped_mm` vs. `Dao-AILab/sonic-moe` (tile-aware token rounding) vs. Gorgon's grouped-gather baseline at `0.1.0` MoE dimensions (`32 top-4 + 1 shared`, `d_model=1536`, `moe_d_ff=1024`), checking forward/backward fp32 parity against the dense oracle.
  - Evaluates `torchao` (`float8_training` rowwise/tensorwise) on Hopper SM90 dense projections vs. BF16 and Transformer Engine (`cuda-fp8`), plus an explicit SM90 FP8 grouped-GEMM backward maturity probe vs. BF16 MoE experts.
  - Benchmarks `Liger-Kernel` / `Cut Cross-Entropy` fused linear cross-entropy throughput and peak VRAM savings vs. PyTorch reference CE, including compatibility alongside `Soft-MTP` auxiliary heads (`mtp_depth > 0`).
  - Measures regional `torch.compile` cold-start latency to step 1 and 50-step `0` NaN/Inf numerical stability, evaluating all Wave 2 Go/No-Go numeric gates (`>= 38-45%` BF16 MFU, `>= 1.35x` SM90 FP8 speedup, peak HBM `< 72 GB` / 80GB H100 at `8k` and `64k`, `0` NaN/Inf over 50 steps, regional compile `< 90s` to step 1).
  - Gracefully reports `skipped`/`unavailable` when optional CUDA packages (`sonic-moe`, `torchao`, `liger-kernel`, `cut-cross-entropy`) or GPUs are absent, and supports deterministic `--device cpu --smoke` mode for CI/local verification.
- **Upgrade FSDP2 + EP sharding to keep sparse routed experts resident on EP ranks (`src/model/cuda_distributed.py`)**:
  - Update `wrap_backbone` so that when `ep_size > 1` (single-node `4x`/`8x` GPU `EP=4`/`EP=8`), sparse routed `MoEBlock.experts` remain resident on their owning EP ranks (never wrapped in `fully_shard` / never all-gathered by FSDP2 per microbatch, per the OLMo-core 3 lesson), while dense/SSM/attention/Engram/shared-expert/router parameters are FSDP2-sharded on `dp_mesh` and DP gradient averaging hooks preserve exact `DP x EP` multi-step training parity when `dp_size > 1`.
- **Add hardware target profiles & cloud benchmark launcher**:
  - Add an `l40s` template (`NVIDIA L40S`, 48GB VRAM, `~$0.71–$0.79/hr` for SFT/DPO/evals) alongside existing Spot H100 SXM (`4x-h100-sxm`, `8x-h100-sxm`) in `scripts/cloud_pod.py`, and add a SkyPilot benchmark recipe (`deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`) targeting Spot H100 SXM (`~$0.00248/TFLOP-hr`) for one-command Wave 2 gate execution.
  - Add optional `cuda-torchao` dependency extra in `pyproject.toml` while preserving `cuda-fp8` (Transformer Engine) unchanged.
- **Update living documentation**:
  - Document benchmark methodology, CLI commands, Wave 2 Go/No-Go gate criteria, and a strictly honest hardware-pending vs. locally CPU-verified results ledger in `docs/benchmarks.md` and `docs/design/25-training-and-serving-frameworks-audit.md` (zero fabricated GPU numbers), plus `docs/feature-matrix.md` and `docs/test-plan.md`.

### Non-Goals

- Do **not** fabricate or extrapolate A100/H100 GPU timing, MFU, or HBM measurements on a non-CUDA host; GPU cells must remain explicitly marked `Hardware-pending` until executed on live NVIDIA A100/H100 hardware.
- Do **not** replace or remove Gorgon's existing `MoEBlock._moe_dense` reference oracle, `_moe_gather` fallback, or `cuda-fp8` Transformer Engine integration (`#240`).
- Do **not** alter `config/gorgon-0.1.0.yaml` default hyperparameters or promote FP8/SonicMoE into production defaults before live H100 Go/No-Go gate sign-off.
- Do **not** introduce `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` imports above the `src/model/interface.py` hardware seam.

## Capabilities

### New Capabilities
- `training/cuda-moe-fp8-benchmarking`: Reproducible CUDA MoE kernel (`torch._grouped_mm` vs. `SonicMoE` vs. gather), `torchao` SM90 FP8 dense/grouped-GEMM, fused linear cross-entropy (`Liger-Kernel`/`Cut Cross-Entropy` + `Soft-MTP`), and Wave 2 Go/No-Go gate benchmark harness with graceful optional-package handling, deterministic CPU smoke parity mode, and Spot H100 SXM / L40S cloud launch profiles.

### Modified Capabilities
- `training/distributed-pretraining`: Enforce OLMo-core 3 resident Expert-Parallel sharding in `wrap_backbone` so sparse routed experts stay resident on EP ranks (zero FSDP2 all-gather of sparse expert weights per microbatch) while FSDP2 shards dense/SSM/attention/Engram/router/shared-expert parameters over `dp_mesh` with exact `DP x EP` gradient parity.

## Impact

- **New files:** `src/train/cuda_bench_gates.py` (portable Go/No-Go gate evaluator & ledger formatter), `scripts/bench_cuda_moe_fp8.py` (benchmark CLI), `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml` (SkyPilot Spot H100 benchmark job), `tests/test_cuda_moe_fp8_bench.py`.
- **Modified files:** `src/model/cuda_distributed.py` (resident-EP `wrap_backbone`), `scripts/cloud_pod.py` (`l40s` template + spot H100 cost notes), `pyproject.toml` (optional `cuda-torchao` extra), `tests/test_cuda_distributed.py` (resident-EP sharding assertions), `tests/test_import_guard.py` (register `src.train.cuda_bench_gates`), `docs/benchmarks.md`, `docs/design/25-training-and-serving-frameworks-audit.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Dependencies:** All new CUDA kernel packages (`sonic-moe`, `torchao`, `liger-kernel`, `cut-cross-entropy`) are strictly optional and lazily probed inside `scripts/bench_cuda_moe_fp8.py` (and `cuda_train_step.py`), keeping base CPU/MLX installs unaffected.
