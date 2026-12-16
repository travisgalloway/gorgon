# 2025–2026 Training, RLVR & Serving Frameworks Audit

[← Index](README.md)

**Status:** Adopted ecosystem audit & build-vs-buy plan (`#531`–`#536`, `#436`).

This document records the 2025–2026 audit of open-source pretraining, kernel, RLVR/post-training, Apple Silicon MLX, stateful serving, quantization, data, evaluation, and cloud orchestration frameworks against Gorgon's from-scratch hybrid SSM/Transformer MoE architecture (`Mamba-2` / `GDN-2` + `Gated GQA` + `MoE` + `Engram` + `Soft-MTP`) and single hardware seam (`src/model/interface.py`).

**Core finding:** No monolithic 2025–2026 training or RLVR framework natively supports Gorgon's custom non-HuggingFace hybrid architecture, Polar Express MuonClip, explicit $O(1)$ SSM `snapshot`/`rewind`, and dual CUDA/MLX parity. Gorgon should **keep its custom core loop, RLVR trainer, and hardware seam**, while **adopting targeted leaf libraries** (`FLA`, `torchao`, benchmark-gated `SonicMoE`, `Trackio`, `Inspect AI` / `EvalPlus`, optional `SkyPilot`) and **borrowing proven systems patterns** (`TorchTitan`, `OLMo-core`, `verl`, `slime`, `vLLM v1`, `llama.cpp`).

```mermaid
flowchart LR
    G["Gorgon Core (Keep Custom)<br/>ModelInterface + Loop + MuonClip<br/>GSPO/DAPO RLVR + Stateful Server"]
    K["CUDA Kernels (#531, #532)<br/>FLA Triton + FSDP2/grouped_mm<br/>torchao FP8 + SonicMoE"]
    R["RLVR Patterns (#533)<br/>Async LSP Queue + TIS<br/>Router Drift + verifiers/Harbor"]
    M["MLX & Serving (#535, #536)<br/>mlx-lm GDN/SwitchGLU<br/>Post-MVP llama.cpp / vLLM v1"]
    O["Ops & Evals (#534, #436)<br/>DataTrove + Trackio + SkyPilot<br/>Inspect AI + EvalPlus + Multi-SWE-bench"]

    K --> G
    R --> G
    M --> G
    O --> G
```

---

## 1. Build-vs-Buy Decision Matrix

| Layer | **Adopt / Evaluate** | **Borrow Patterns Only** | **Keep Custom in Gorgon** | **Skip** |
| :--- | :--- | :--- | :--- | :--- |
| **CUDA Kernels & Pretraining** | [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) (`#531`), PyTorch native **FSDP2 + `torch._grouped_mm` + DCP**, [`torchao`](https://github.com/pytorch/ao) (`float8_training`), benchmark [`SonicMoE`](https://github.com/Dao-AILab/sonic-moe) (`#532`) | [`TorchTitan`](https://github.com/pytorch/torchtitan) (`DeviceMesh` FSDP2+EP + `AllToAllTokenDispatcher`), [`OLMo-core`](https://github.com/allenai/OLMo-core) (resident EP experts, no FSDP gather), [`microsoft/dion`](https://github.com/microsoft/dion) (sharded Muon comm) | `src/model/cuda_muon.py`, `src/model/interface.py`, Engram, Soft-MTP, `src/train/loop.py` | `Megatron-Core`, `Nanotron`, `LLM-Foundry`, `LitGPT`, `MegaBlocks` |
| **Post-Training & RLVR** | Trainer-agnostic task/sandbox libs: [`PrimeIntellect-ai/verifiers`](https://github.com/PrimeIntellect-ai/verifiers), [`harbor-framework/harbor`](https://github.com/harbor-framework/harbor), procedural [`SWE-smith`](https://github.com/SWE-bench/SWE-smith) tooling (clean-license repos only; `#533`) | [`verl`](https://github.com/volcengine/verl) / [`slime`](https://github.com/THUDM/slime) (**R3** router replay + **RDC** + **TIS**), [`AReaL`](https://github.com/inclusionAI/AReaL) / [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) (decoupled async rollout/LSP queue; `#533`) | `src/train/grpo.py`, `src/train/mvp_rlvr.py`, `src/train/mvp_dpo.py`, `src/lsp/` | `verl`, `prime-rl`, `OpenRLHF`, `SkyRL`, `AReaL`, `slime`, `TRL`, `Tinker`, `Gradiated/grad` (as core trainer) |
| **MLX, Serving & Quantization** | [`mlx-lm`](https://github.com/ml-explore/mlx-lm) (`SwitchGLU`, GDN Metal kernel patterns; `#535`), [`llm-compressor`](https://github.com/vllm-project/llm-compressor) / `AutoRound` / `torchao` for baseline W4A16/FP8 with SSM layer skipping | [`vLLM v1`](https://github.com/vllm-project/vllm) (`--mamba-cache-mode align`, shared-prefix SSM checkpoints), [`SGLang`](https://github.com/sgl-project/sglang) (fused GDN + RadixAttention), [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`--ctx-checkpoints`; `#536`) | `src/model/mlx_backend.py`, `src/serve/server.py` (explicit `snapshot`/`rewind`), [`Quamba2`](https://github.com/enyac-group/Quamba) / MambaQuant offline rotations (`#462`, `#438`) | Rewriting Gorgon into `vLLM`/`SGLang`/`mistral.rs` before Stage 3/4 weights exist |
| **Data, Cloud, Eval & Tracking** | [`DataTrove`](https://github.com/huggingface/datatrove) (keep), [`Trackio`](https://github.com/gradio-app/trackio) (`#534`), [`Inspect AI`](https://github.com/UKGovernmentBEIS/inspect_ai) + [`EvalPlus`](https://github.com/evalplus/evalplus) + `Multi-SWE-bench` TS subset (`#436`), optional [`SkyPilot`](https://github.com/skypilot-org/skypilot) (`#534`) | MosaicML [`Streaming`](https://github.com/mosaicml/streaming) / [`LitData`](https://github.com/Lightning-AI/litData) (elastic shard-cursor resume semantics without `torch` in `src/data/`), `Dolma` Rust Bloom filter if exact dedup bottlenecks | Portable `uint16` FIM/SPM R2 shard loader, custom FIM/RepoBench/`code_needle`/`code_recall` probes, Rust `harness/` | `NeMo Curator`, `Ray Data`, `Daft`, `Megatron-Energon`, `torchft`, `dstack`, `Aim`, `SwanLab` |

---

## 2. Tracked Backlog Decisions (`#531`–`#536`, `#436`)

1. **`#531` — FLA Triton Kernels behind `cuda_backend.py` (P1, shipped):** Wire `fla-org/flash-linear-attention` (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, Mamba-2, and native `cu_seqlens` varlen doc boundaries) as an auto-detected accelerator behind `src/model/cuda_backend.py` (`pip install -e ".[dev,data,cuda-fla]"`, `fla_status()`, `GORGON_DISABLE_FLA=1`/`true`/`yes` kill-switch), keeping `mamba-ssm`/`causal-conv1d` optional and preserving fp32 `~1e-4` parity + portable seam isolation.
2. **`#532` — `SonicMoE` vs. `torch._grouped_mm` & `torchao` SM90 FP8 Benchmark (P1, CUDA host):** Benchmark fine-grained MoE kernels on `code-large-v2` (`32 top-4`, `d_model=1536`, `moe_d_ff=1024`), validate `torchao` Hopper dense FP8 vs. Transformer Engine, and verify resident-EP sharding (`EP=4`/`EP=8`, no FSDP2 gathering of sparse experts per microbatch).
3. **`#533` — Decoupled Async Rollout/LSP Verifier Queue + TIS & Router-Drift Telemetry (P1, Shipped):** Implemented in `src/train/async_rlvr.py`, `src/train/grpo.py`, `src/train/mvp_rlvr.py`, and `scripts/rlvr.py` — overlaps CPU/IO-bound Docker + `src/lsp/` verification with GPU policy updates using bounded queues + live `policy_version` staleness gating (`0 <= v_now - v_rollout <= max_staleness`), detached Truncated Importance Sampling (TIS) with scale-invariant Kish ESS, non-vacuous live rollout-vs-train top-$k$ MoE router agreement % under active R3 replay + optional `r3_kl_delta` telemetry, and clean-license evaluation of `verifiers`/`Harbor`/`SWE-smith` procedural tooling (Section 4).
4. **`#534` — `Trackio` Local SQLite Tracker & Optional `SkyPilot` Spot Failover (P2, Shipped):** Shipped rank-0 local-first `TrackioLogger` + `CompositeLogger` (`src/train/logging.py`) with WAL SQLite, RFC 8259 non-finite normalization, and atomic online-backup `metrics_snapshot/` SQLite/Parquet export + stale-artifact cleanup before R2 sync (`scripts/train.py`, `scripts/train_dist.py`); elastic `(shard_idx, sample_offset, rng_state)` shard-cursor persistence and double-checkpoint-safe restoration (`src/data/r2_shard_stream.py`, `src/train/stream.py`); and an optional stateless `SkyPilot` Managed Jobs spot-failover recipe (`deploy/skypilot/gorgon-spot-pretrain.yaml`).
5. **`#535` — `mlx-lm` GDN Metal Kernel & `SwitchGLU` Patterns (P2):** Adopt `mlx-lm`'s fused `SwitchGLU` and Qwen3-Next/Qwen3.5 GDN Metal forward kernel patterns inside `src/model/mlx_backend.py` to accelerate local Apple Silicon MoE and v2.1 `paired_gdn2` decode.
6. **`#536` — Post-MVP `llama.cpp` (GGUF) & `vLLM v1` Distribution Evaluation (P2):** Once Stage 3/4 weights exist, evaluate GGUF export (using `llama.cpp`'s native GDN+MoE kernels and `--ctx-checkpoints`) for zero-Python local serving alongside `harness/`, and an out-of-tree `vLLM v1` plugin for high-concurrency CUDA serving.
7. **`#436` (updated) — Standardized External Benchmarks:** Pair Gorgon's custom diagnostic probes (`code_recall`, `code_needle`, FIM, RepoBench) with `Inspect AI` / `Harbor` sandboxed agent evals, `EvalPlus` (`HumanEval+`/`MBPP+`), and `Multi-SWE-bench` (TypeScript subset).

---

## 3. Open Technical Spikes

- **Option C Phase-Rotated GDN-2 in FLA (`#531`, Resolved):** Verified mathematically and empirically against Gorgon's fp32 `~1e-4` conformance suite (`tests/test_cuda_fla.py`, [22-gdn2-phase-hybrid.md](22-gdn2-phase-hybrid.md) §4). Option C's RoPE phase rotation ($R(\theta_t) \in SO(d_k)$ applied to L2-normalized $q_t, k_t$) and 2-tap trapezoidal write discretization ($\bar{v}_t = (1 - \gamma_t) v_t + \gamma_t v_{t-1}$) produce exact real-valued unit-norm $\tilde{q}_t, \tilde{k}_t$ and real-valued $\bar{v}_t$. Under $g_t = \log(\alpha_t)$, $\beta_t = b_t$, and $v^{\text{fla}}_t = (w_t / b_t)\bar{v}_t$ (guarded by $\min(b) \ge 10^{-2}$ with exact pure-PyTorch fallback below that threshold), Gorgon's decoupled erase/write GDN-2 recurrence is algebraically identical to FLA's real-valued `chunk_gated_delta_rule` (with `cu_seqlens` varlen packing) and `fused_recurrent_gated_delta_rule`. **Decision: no custom Triton kernel fork is required.**
- **SM90 FP8 Grouped GEMM Maturity (`#532`):** `torchao`'s most mature MoE FP8 path targets Blackwell MXFP8 (`_to_mxfp8_then_scaled_grouped_mm`); verify SM90 grouped-GEMM backward readiness vs. BF16 MoE experts (`SonicMoE` / `torch._grouped_mm`) + H100 FP8 dense projections.
- **`mlx-lm` Cache Snapshot API (`#535`):** Confirm whether `MambaCache`/`ArraysCache` exposes a clean deep-copy/snapshot primitive usable by `src/serve/rewind.py`.
- **Clean-License Boundary on External SWE Harnesses (`#533`, `#436`):** Only procedural repo-to-Docker tooling may be used on permissively licensed repositories; never ingest Claude-generated problem statements, patches, or trajectories into SFT, DPO, or RLVR corpora.

---

## 4. Clean-License External Task & Sandbox Library Evaluation (`#533`)

To scale Stage 4 RLVR coding environments beyond Gorgon's built-in Python/TypeScript/LSP verifiers without adopting monolithic RL trainers (`verl`, `prime-rl`, `AReaL`) or compromising corpus provenance, we evaluated three trainer-agnostic task/sandbox libraries against Gorgon's hard architectural and licensing boundaries.

| Library | License | Build-vs-Buy Verdict | Runtime Boundary | Hard Data / Provenance Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| [`PrimeIntellect-ai/verifiers`](https://github.com/PrimeIntellect-ai/verifiers) | **MIT** | **Evaluate / Selective Adapter (RLVR-only):** Reuse its lightweight multi-turn `Environment` / `Rubric` task abstraction only as an optional adapter feeding `src/train/async_rlvr.py::AsyncVerifierQueue`. **Skip** its `prime-rl` / vLLM trainer stack. | **Python RLVR only** (`src/train/verifiers/`); NEVER imported in `src/serve/`, `src/runtime/`, or Rust `harness/`. | Only load clean-license, execution-verified tasks (MIT / Apache-2.0 / BSD / CC0). Reject any Hub environment dataset containing Claude-generated prompts, synthetic trajectories, or non-commercial licenses (`src/data/corpus_registry.py`). |
| [`harbor-framework/harbor`](https://github.com/harbor-framework/harbor) | **Apache-2.0** | **Adopt for Sandboxed Eval & Optional RLVR Container Backend (`#436`, `#533`):** Strong container lifecycle & benchmark harness (Terminal-Bench / SWE container orchestration) complementary to `src/runtime/sandbox.py` `:ro` test-harness mounts. **Keep** Gorgon's own `scripts/rlvr.py` loop and `src/lsp/` oracles. | **Python/Linux RLVR & Offline Eval only**; NEVER bundled in live serving or cross-platform Rust `harness/`. | Execute tests strictly against permissively licensed repositories with read-only mounted test harnesses. Do **not** harvest or train on third-party model rollouts or Claude-generated solutions. |
| [`SWE-bench/SWE-smith`](https://github.com/SWE-bench/SWE-smith) (procedural tooling only) | **MIT** | **Procedural Repo-to-Docker Harness Only (`#533`):** Borrow or invoke only the deterministic AST/procedural bug-injection and repo-to-Docker image builder on permissively licensed OSS repos to synthesize verifiable test-failure environments. **Reject** pre-built trajectory datasets. | **Offline RLVR environment generation only** (Linux Docker host); NEVER in live serving or Rust `harness/`. | **ZERO CLAUDE-GENERATED TEXT:** Pre-published `SWE-smith` trajectories and LLM-authored problem statements/patches generated with Claude (or any restricted commercial model) are **strictly prohibited** from entering pretrain, SFT, DPO, or RLVR corpora. All RLVR training rollouts must be generated solely by Gorgon's own policy and scored purely by deterministic test execution + `src/lsp/` diagnostics. |

### Integration Contract with `src/train/async_rlvr.py`

1. **Single Seam & LSP Isolation:** Any future adapter wrapping `verifiers`, `Harbor`, or procedural `SWE-smith` Docker containers MUST live under `src/train/verifiers/` (above `src/model/interface.py`, zero `mlx`/`torch`/`bitsandbytes` imports) and expose a synchronous callable `reward(completion, reference, **kwargs) -> float` executed inside `AsyncVerifierQueue` worker threads.
2. **No Live-Serving / Rust-Harness Leakage:** External container harnesses and `src/lsp/` remain strictly offline RLVR reward infrastructure; `tests/test_import_guard.py::test_inference_and_agent_modules_do_not_import_lsp` enforces zero leakage into `src/serve/` and `src/runtime/`.
3. **Provenance Gate:** Before any external task set is wired into `scripts/rlvr.py`, its repository list and prompt source must pass `src/data/corpus_registry.py` clean-license and zero-Claude-text checks.
