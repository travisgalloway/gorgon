# Design

## Context

See `proposal.md` for motivation and GitHub issue `#532` context.

Currently in Gorgon:
- `config/gorgon-0.1.0.yaml` defines the frozen `0.1.0` paired `[Mamba-2 + MoE]` backbone (`n_layers=28`, `d_model=1536`, `n_experts=32`, `top_k=4`, `n_shared_experts=1`, `moe_d_ff=1024`, `vocab_size=49152`, `fused_cross_entropy: true`, `torch_compile_regional: true`, `precision: bf16`).
- `src/model/cuda_backend.py` implements `MoEBlock._moe_dense`, `_moe_gather` (Python loop over `E` experts with `counts.tolist()`), `_moe_gather_ep` (differentiable `_AllToAllSingle` dispatch/combine), and Transformer Engine `te.Linear` (`cuda-fp8`, `#240`).
- `src/model/cuda_distributed.py::wrap_backbone` currently calls `fully_shard(layer.moe, mesh=mesh, ...)` on the entire `MoEBlock`, which wraps sparse routed `layer.moe.experts` in FSDP2 alongside dense submodules (`router`, `shared_experts`, `norm`).
- `src/model/cuda_train_step.py` implements `fused_linear_cross_entropy` (`Liger-Kernel` / `Cut Cross-Entropy` with PyTorch fp32 fallback) and `Soft-MTP` (`mtp_depth > 0`), and `_global_grad_norm` already handles both `DTensor` and plain-tensor `ep_params` (all-reducing local EP squared norms across `ep_group`).
- `tests/test_import_guard.py` strictly forbids `mlx`, `torch`, `bitsandbytes`, `fla`, and `triton` in all portable modules under `src/` above `src/model/interface.py`.

## Architecture Overview

```mermaid
flowchart TB
    subgraph Portable["Portable Layer (Above Seam — Zero torch/mlx imports)"]
        CFG["config/gorgon-0.1.0.yaml"]
        GATES["src/train/cuda_bench_gates.py<br/>Wave 2 Go/No-Go Evaluator + Ledger Formatter"]
    end

    subgraph BenchCLI["Benchmark & Cloud Launchers"]
        CLI["scripts/bench_cuda_moe_fp8.py<br/>--mode moe|fp8|ce|ep|compile|stability|all"]
        SKY["deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml<br/>Spot H100 SXM (4x/8x)"]
        POD["scripts/cloud_pod.py<br/>4x/8x-h100-sxm + l40s"]
    end

    subgraph CUDABelowSeam["CUDA Layer (Below Seam)"]
        MOE["MoE Microbench<br/>gather vs torch._grouped_mm vs SonicMoE"]
        FP8["SM90 FP8 Probe<br/>BF16 vs torchao float8 vs TE + Grouped-GEMM Bwd"]
        CE["Fused CE + Soft-MTP<br/>PyTorch vs Liger-Kernel vs Cut Cross-Entropy"]
        DIST["src/model/cuda_distributed.py<br/>wrap_backbone(..., resident_ep_experts=True)"]
    end

    CFG --> CLI
    CLI --> MOE
    CLI --> FP8
    CLI --> CE
    CLI --> DIST
    CLI --> GATES
    SKY --> CLI
    POD --> CLI
```

## Goals / Non-Goals

**Goals:**
- Provide a single, deterministic CLI (`scripts/bench_cuda_moe_fp8.py`) covering all `#532` benchmark arms (`moe`, `fp8`, `ce`, `ep`, `compile`, `stability`, `all`) with `--device auto|cuda|cpu`, `--smoke`, `--json <path>`, and `--strict-gates`.
- Keep gate-evaluation math, Wave 2 threshold constants, and provenance-honest Markdown/JSON formatting in a portable module (`src/train/cuda_bench_gates.py`) tested in CI without requiring CUDA hardware.
- Eliminate FSDP2 all-gather of sparse routed experts under `ep_size > 1` in `src/model/cuda_distributed.py::wrap_backbone` while preserving exact `DP x EP` multi-step training parity and DCP checkpoint compatibility.
- Supply turnkey Spot H100 SXM (`deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`) and `l40s` (`scripts/cloud_pod.py`) hardware definitions.

**Non-Goals:**
- Replacing `MoEBlock._moe_gather` in `src/model/cuda_backend.py` with `SonicMoE` or `torch._grouped_mm` before live H100 benchmark numbers clear the Wave 2 gate (keep production inference/training kernels untouched until H100 validation completes).
- Adding `torch` imports to any portable module in `src/train/` or `src/data/`.
- Modifying `config/gorgon-0.1.0.yaml` defaults.

## Decisions

### 1. Split portable gate evaluation (`src/train/cuda_bench_gates.py`) from torch benchmark execution (`scripts/bench_cuda_moe_fp8.py`)
- **Decision:** Put Wave 2 Go/No-Go threshold definitions (`Wave2GateConfig`), evaluation logic (`evaluate_wave2_gates`), MFU calculation (`compute_achieved_mfu`), and Markdown ledger row formatting in `src/train/cuda_bench_gates.py` (pure Python + `dataclasses`/`math`, zero `torch` imports, registered in `tests/test_import_guard.py::PORTABLE_MODULES`). Keep all `torch` / `torchao` / `sonic-moe` / `liger-kernel` / `cut-cross-entropy` / `transformer_engine` lazy imports inside `scripts/bench_cuda_moe_fp8.py`.
- **Rationale:** Matches Gorgon's single-seam convention (`src/train/parallel.py` vs. `src/model/cuda_distributed.py`; `scripts/bench_cuda_train_step.py` local `torch` imports) and lets gate evaluation be exhaustively unit-tested on any host (macOS, Linux CPU, CI).
- **Alternatives considered:** Putting gate logic directly in `scripts/bench_cuda_moe_fp8.py` — rejected because downstream orchestration (`scripts/mvp_pretrain.py` or CI artifact checks) benefits from importing portable gate helpers without pulling in `torch`.

### 2. Resident Expert-Parallel sharding in `src/model/cuda_distributed.py::wrap_backbone`
- **Decision:** Add `resident_ep_experts: bool = True` to `wrap_backbone(model, mesh, *, reshard_after_forward: bool = True, resident_ep_experts: bool = True)`. When `resident_ep_experts` is `True` and a `MoEBlock` (standalone or `layer.moe` inside `PairedBlock`) has `ep_size > 1`:
  - Do **not** call `fully_shard` on the `MoEBlock` or `moe.experts`. Sparse routed experts remain plain local `nn.Module` parameters resident on their owning EP rank (zero FSDP2 all-gather per microbatch, per OLMo-core 3).
  - Call `fully_shard(..., mesh=mesh, reshard_after_forward=reshard_after_forward)` on dense 2D submodules of `MoEBlock`: `moe.router`, each `se` in `moe.shared_experts`, and `moe.latent_down` / `moe.latent_up` when present.
  - Register the existing DP gradient-averaging post-accumulate hook (`dist.all_reduce(SUM)` + `div_(dp_size)`) on `moe.experts` parameters, `moe.norm` parameters, and `moe.latent_norm` (when present) whenever `mesh.size() > 1`.
  - When `ep_size == 1` or `resident_ep_experts=False`, retain the existing `fully_shard(layer.moe, ...)` behavior byte-for-byte.
- **Rationale:** On `4x`/`8x` single-node `EP=4`/`EP=8` (`dp_size=1`), sparse experts never incur FSDP2 hook/all-gather overhead; on hybrid `DP x EP` (e.g., `8x` GPU with `DP=2, EP=4` or CI `gloo` `DP=2, EP=2`), resident local experts avoid per-microbatch all-gather while DP grad-averaging hooks and `_global_grad_norm`'s existing non-DTensor `ep_params` branch guarantee exact fp32 parity with single-rank execution.
- **Alternatives considered:** Using `DeviceMesh` 2D hybrid FSDP2 over `(dp, ep)` — rejected because Gorgon's EP experts are distinct rank-local `ModuleDict` entries (not shards of one global tensor), and OLMo-core 3 explicitly recommends keeping sparse experts resident rather than FSDP2-gathered.

### 3. Graceful optional-package probing & deterministic `--device cpu --smoke` mode
- **Decision:** In `scripts/bench_cuda_moe_fp8.py`, wrap every optional dependency (`torch._grouped_mm`, `sonic_moe`, `torchao`, `transformer_engine`, `liger_kernel`, `cut_cross_entropy`) in lazy probe helpers returning `(available: bool, detail: str)`.
  - For `torch._grouped_mm`, verify both attribute presence (`hasattr(torch, "_grouped_mm")` or `torch.nn.functional.grouped_mm`) and runtime device/dtype support (catching `NotImplementedError`/`RuntimeError` cleanly on CPU or older PyTorch builds).
  - For `torchao`, probe `torchao.float8.convert_to_float8_training` and `Float8LinearConfig.from_recipe_name("rowwise" | "tensorwise")`; require `SM >= 90` (`torch.cuda.get_device_capability() >= (9, 0)`) before claiming SM90 FP8 speedup, and explicitly probe FP8 grouped-GEMM backward (`torchao` or `torch._scaled_grouped_mm`) to record maturity vs. BF16 experts.
  - For `ce` mode, benchmark both standard CE and `fused_linear_cross_entropy` (from `src/model/cuda_train_step.py`), plus a `Soft-MTP` (`mtp_depth=1`) forward+backward check confirming fused CE and MTP auxiliary heads compose cleanly without NaN/Inf or shape errors.
  - `--smoke` uses a compact `0.1.0`-topology proxy (e.g., `n_layers=2`, `d_model=128`, `n_experts=8`, `top_k=2`, `moe_d_ff=64`, `vocab_size=256`, `seq_len=32`) so CPU tests finish in seconds while exercising the exact same code paths.

### 4. Hardware profiles & SkyPilot benchmark recipe
- **Decision:**
  - Add `"l40s"` to `scripts/cloud_pod.py::TEMPLATES` (`NVIDIA L40S`, 48GB VRAM, `gpu_count: 1`, `approx_hourly_cost: 0.75`, targeting SFT/DPO/evals per `#532`).
  - Add `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml` targeting Spot H100 SXM (`accelerators: H100:4`, `use_spot: true`, overridable to `--gpus H100:8` or `--gpus A100-80GB:4`) invoking `scripts/bench_cuda_moe_fp8.py --config config/gorgon-0.1.0.yaml --mode all --ep-size "${GORGON_EP_SIZE}" --json "${GORGON_BENCH_OUT}" --strict-gates`.
  - Add optional `cuda-torchao = ["torch>=2.5", "torchao>=0.8"]` extra in `pyproject.toml` without touching `cuda-fp8`.

## Risks / Trade-offs

- **[Risk] `torch._grouped_mm` API signature or CPU support varies across PyTorch 2.6–2.8 releases** → Mitigation: Probe both `torch._grouped_mm` and `torch.nn.functional.grouped_mm` lazily, validate with a tiny tensor probe, and emit `status: "unavailable"` with the exact PyTorch version and reason if unsupported on the host device.
- **[Risk] `SonicMoE` requires Hopper/Blackwell CUDA compilation and is not available as a CPU wheel** → Mitigation: Keep `sonic-moe` strictly optional via lazy import, document its install command (`pip install git+https://github.com/Dao-AILab/sonic-moe.git`), and verify parity/reporting logic in CI using the dense oracle + grouped-gather + mocked/synthetic arm tests.
- **[Risk] `wrap_backbone` resident-EP change could subtly break DCP save/load or `DP=2, EP=2` gradient norm parity** → Mitigation: Run existing `tests/test_cuda_distributed.py` (including `test_v7` 4-rank `DP=2, EP=2` Muon/AdamW parity and `test_v8` DCP save/load) plus new explicit assertions verifying `MoEBlock.experts` are NOT `DTensor`s under `resident_ep_experts=True`.
- **[Risk] Temptation to populate GPU benchmark tables with estimates** → Mitigation: Enforce strict `hardware_pending` status in `src/train/cuda_bench_gates.py` whenever CUDA measurements are absent, and explicitly label every GPU row in `docs/benchmarks.md` as `*Hardware-pending*` until executed on an A100/H100 host.

## Migration Plan

1. No breaking changes to existing configs, checkpoints, or CLI flags.
2. `wrap_backbone` defaults to `resident_ep_experts=True` only when `ep_size > 1`; `ep_size == 1` runs are completely unchanged, and `resident_ep_experts=False` provides an immediate opt-out if needed for A/B comparison.
3. Once executed on a live Spot H100 SXM pod via `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`, replace the `*Hardware-pending*` rows in `docs/benchmarks.md` with the captured JSON output and flip `#532` to final Go/No-Go sign-off.
