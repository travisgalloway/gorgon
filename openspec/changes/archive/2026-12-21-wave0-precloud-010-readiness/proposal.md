# Proposal

## Why

Before launching billable cloud GPU pretraining and post-training for Gorgon `0.1.0`, the training, data, RLVR, and serving seams require spot-instance resilience, incremental corpus delta merging, a frozen lean `30B` WSD config, compute-cost optimizations, and an end-to-end zero-cost verification gate. Delivering these Wave 0 / P0 readiness primitives now prevents wasted cloud GPU hours from silent spot preemptions, orphaned pods, full-corpus re-packing, cold JIT/container startup overhead, and late-stage format mismatches between Python training and Rust/Candle serving.

## What Changes

Addresses **GitHub Issue #576** (`[Wave 0 / P0] Pre-cloud 0.1.0 readiness`, coordinating with `#534`, `#545`, `#546`, and deferring experimental architecture flags to `0.2.0` `#577`):

1. **Spot-training resilience, in-pod self-termination, and pre-baked CUDA image:**
   - Add an in-pod `EXIT` trap and internal idle watchdog in `scripts/cloud_pod.py` (and SkyPilot recipe `deploy/skypilot/gorgon-spot-pretrain.yaml`) that flushes atomic R2 sync and invokes RunPod GraphQL terminate / `runpodctl remove pod "$RUNPOD_POD_ID"` so pods reliably reach `TERMINATED` even if the local laptop sleeps or disconnects.
   - Wire `SIGTERM` immediate checkpoint + elastic shard cursor (`#534`) flush to R2 in both pretraining (`scripts/mvp_pretrain.py`, `scripts/train_dist.py`) and RLVR (`scripts/mvp_rlvr.py`, `scripts/rlvr.py`), and default periodic atomic R2 checkpointing to a 15–20 minute wall-clock cadence alongside step cadence.
   - Verify ephemeral local NVMe R2 shard streaming (`/tmp/gorgon-cache`, no region-locked volumes) and elastic cursor resume across GPU count changes (`8x <-> 4x` with adjusted `grad_accum`) with `0` duplicate tokens.
   - Add a pre-baked CUDA Docker image recipe (`deploy/docker/Dockerfile.gorgon-cuda`) bundling PyTorch, `flash-linear-attention`, `torchao`, Gorgon Python deps, and `gorgon-tok` targeting `< 90s` spot cold starts.

2. **Incremental `--only-sources` & atomic R2 delta manifest merge:**
   - Extend `src/data/datatrove_pipeline.py` and `scripts/build_corpus.py` to extract, clean, and AST-FIM-pack a named subset of sources (`--only-sources stack-github-issues,finepdfs-edu,commitpackft,official-docs`) and atomically append delta shards into existing R2 manifests (`stage1-8k`, `stage2-32k`, `stage3-64k`) without re-packing the existing `62.93B` tokens from `#545`/`#546`.
   - Add per-stage token capping and source/domain priority weights so `0.1.0`'s lean `30B` WSD slice prioritizes `stack-edu`, `official-docs`, `stack-github-issues`, `finepdfs-edu`, `commitpackft`, and `finemath`/`MegaMath` over generic `fineweb-v1.4`.

3. **Freeze `0.1.0` lean `30B` training config & WSD curriculum:**
   - Create `config/gorgon-0.1.0.yaml` locking the proven paired Mamba-2/MoE backbone with empirically verified low-risk flags (`use_block_attn_res: true`, baseline `use_engram: true`) and exact WSD stage budgets (`23.4B` `8k` [78%] stable + `3.6B` `32k` [12%] mid-train -> `0.1.0-stable-27B` snapshot -> `3.0B` `64k` [10%] anneal).
   - Wire YAML `wsd_curriculum` (`--curriculum`) into `scripts/mvp_pretrain.py` and update `src/train/mvp_pretrain.py::validate_plan` to accept the canonical `30B` `0.1.0` budget (`23.4B / 3.6B / 3.0B`, `0.1.0-stable-27B` pre-decay snapshot) without requiring `--allow-non-mvp-budget`.

4. **Pretraining compute-cost optimizations:**
   - Wire Fused Linear Cross-Entropy (`Liger-Kernel` or `Cut Cross-Entropy` with graceful PyTorch reference fallback when absent, `<= 1e-4` rel fp32 parity) into `src/model/cuda_backend.py` / `src/model/cuda_train_step.py` behind config/interface hooks.
   - Enable regional `torch.compile` per layer block (`torch_compile_regional: true`) for ~10x faster spot JIT restarts.
   - Configure `2k -> 4k -> 8k` sequence-length warmup inside Stage 1 of `config/gorgon-0.1.0.yaml` and the WSD curriculum loader.

5. **RLVR compute-cost optimizations:**
   - Extend `src/train/grpo.py` and `scripts/mvp_rlvr.py` with `GRESO` pre-rollout zero-variance prompt filtering, `AR3PO` adaptive group sizing + verified-rollout replay buffer, `Dr. GRPO` length-unbiased loss defaults, and progressive max-length curriculum (`2k -> 4k -> 8k -> 16k`).
   - Extend `src/runtime/sandbox.py` with a local AST/`tsc` fast pre-filter and an `OverlayFS` warm container pool (`< 10 ms` reset) for decoupled CPU verifiers while preserving the portable hardware seam.

6. **Zero-cost synthetic E2E seam test:**
   - Add a deterministic synthetic E2E test passing a tiny `0.1.0`-schema checkpoint through `mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr -> quantize_checkpoint.py (W4A16 + INT8 Engram) -> Rust/Candle gorgon-serve -> native gorgon CLI`, verifying logits `<= 1e-4` rel fp32 and `0` missing keys.

### Explicit Scope & Non-Goals

- **In Scope:** Pre-cloud `0.1.0` readiness engineering in Python (`src/`, `scripts/`, `config/`, `deploy/`, `tests/`) and Rust E2E seam verification (`harness/`), all testable locally at zero cloud GPU cost.
- **Non-Goals:**
  - Executing billable cloud GPU pretraining, SFT, DPO, or RLVR runs (Wave 1+ execution).
  - Enabling experimental `0.2.0` architecture flags (GDN-2, Latent MoE, Soft-MTP, non-baseline Engram ratios — tracked in `#577`).
  - Re-packing or mutating the already-published `62.93B` base shards on R2 (`#545`/`#546`).
  - Modifying the single hardware seam boundary or introducing `torch`/`mlx`/`bitsandbytes` imports into portable modules.
  - Using Claude-generated data in any corpus or synthetic fixture.

## Capabilities

### New Capabilities
- `serving/e2e-synthetic-seam-verification`: Zero-cost end-to-end synthetic pipeline verification across `mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr -> quantize_checkpoint.py (W4A16 + INT8 Engram) -> Rust/Candle gorgon-serve -> native gorgon CLI` enforcing `<= 1e-4` rel fp32 logit parity and `0` missing keys.

### Modified Capabilities
- `cloud-ops/runpod-provisioning`: Add in-pod `EXIT` trap + internal idle watchdog self-termination (`TERMINATED` status after R2 sync) and pre-baked CUDA Docker image recipe (`< 90s` cold start).
- `cloud-ops/r2-checkpoint-sync`: Add 15–20 min wall-clock periodic atomic R2 checkpoint cadence, `SIGTERM` checkpoint + elastic shard cursor flush in both pretraining and RLVR loops, and elastic `8x <-> 4x` GPU resume over `/tmp/gorgon-cache` with `0` duplicate tokens.
- `cloud-ops/skypilot-spot-failover`: Update SkyPilot spot pretraining recipe to use `config/gorgon-0.1.0.yaml`, pre-baked image support, `/tmp/gorgon-cache`, 15–20 min checkpoint cadence, and in-pod `EXIT` trap flush/teardown.
- `data/pretrain-and-anneal-corpus`: Add incremental `--only-sources` extraction/cleaning/AST-FIM-packing with atomic R2 delta manifest merge (`stage1-8k`, `stage2-32k`, `stage3-64k`), per-stage token capping, and source/domain priority weights for the `30B` `0.1.0` slice.
- `training/wsd-three-stage-curriculum`: Freeze `config/gorgon-0.1.0.yaml` (`23.4B / 3.6B / 3.0B` with `0.1.0-stable-27B` snapshot), wire YAML `wsd_curriculum` into `scripts/mvp_pretrain.py` and `src/train/mvp_pretrain.py::validate_plan`, and add `2k -> 4k -> 8k` Stage 1 sequence-length warmup.
- `training/distributed-pretraining`: Add Fused Linear Cross-Entropy (`Liger-Kernel` / `Cut Cross-Entropy` with reference fallback, `<= 1e-4` rel fp32) and regional `torch.compile` per layer block.
- `training/rlvr-gspo-dapo`: Add `GRESO` pre-rollout zero-variance filtering, `AR3PO` adaptive group sizing + verified-rollout replay buffer, `Dr. GRPO` length-unbiased loss, and progressive max-length curriculum (`2k -> 4k -> 8k -> 16k`).
- `runtime/sandbox-test-isolation`: Add local AST/`tsc` fast pre-filter and `OverlayFS` warm container pool (`< 10 ms` reset) for decoupled CPU verifiers above the hardware seam.

## Impact

- **Cloud Ops & Deployment:** `scripts/cloud_pod.py`, `deploy/skypilot/gorgon-spot-pretrain.yaml`, `deploy/docker/Dockerfile.gorgon-cuda` (new), `src/train/preemption.py`, `scripts/train_dist.py`, `scripts/rlvr.py`.
- **Data Pipeline:** `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`, `src/data/r2_shard_stream.py`, `src/data/r2_sync.py`.
- **Model & Training Configs:** `config/gorgon-0.1.0.yaml` (new), `src/model/blocks.py`, `src/model/interface.py`, `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`, `src/train/curriculum.py`, `src/train/loop.py`.
- **RLVR & Sandbox Runtime:** `src/train/grpo.py`, `src/train/mvp_rlvr.py`, `scripts/mvp_rlvr.py`, `src/runtime/sandbox.py`, `tests/test_import_guard.py`.
- **E2E Verification & Docs:** `tests/test_e2e_synthetic_010_seam.py` (new), `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/infrastructure.md`.
- **Optional Dependencies:** `liger-kernel` / `cut-cross-entropy` remain strictly optional (graceful PyTorch fallback when absent); no new hard dependencies in core Python or Rust builds.
