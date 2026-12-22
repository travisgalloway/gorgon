# Design

## Context

See `proposal.md` for motivation and GitHub Issue `#576` scope. Gorgon's existing infrastructure already provides:
- `src/train/preemption.py::PreemptionGuard` (cooperative `SIGTERM`/`SIGINT` + budget/runtime guard + atomic `heartbeat.json`),
- `src/data/r2_sync.py` (two-phase `LATEST`-last atomic R2 sync + async background worker),
- `src/data/r2_shard_stream.py` and `src/data/loader.py` (bounded-cache R2 shard streaming + elastic `(shard_idx, sample_offset, rng_state)` cursor `#534`),
- `scripts/cloud_pod.py` and `deploy/skypilot/gorgon-spot-pretrain.yaml` (RunPod GraphQL launcher and SkyPilot Managed Jobs recipe),
- `src/data/datatrove_pipeline.py` and `scripts/build_corpus.py` (Datatrove corpus ingestion + `gorgon-tokenize` uint16 shard packing),
- `config/code-large-v2.yaml` (paired Mamba-2/MoE + Engram + 3-stage `wsd_curriculum`),
- `src/train/grpo.py` (GSPO, DAPO zero-variance filtering, Dr. GRPO `normalize_std=False`, SAPO, R3) and `src/runtime/sandbox.py` (Docker/Podman containerized execution with `:ro` `/tests`),
- `scripts/quantize_checkpoint.py` (`--w4-kv8-policy`, `--engram-int8`) and `harness/` (`gorgon-serve` Candle server + `gorgon` CLI).

Hard architectural constraints:
1. **Single hardware seam (`src/model/interface.py`):** Portable modules (`src/data/`, `src/train/`, `src/serve/`, `src/eval/`, `src/conformance/`, `src/lsp/`, `src/runtime/`) MUST NEVER import `mlx`, `torch`, or `bitsandbytes`. Every new portable module must be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
2. **Numerical parity:** Fused Linear Cross-Entropy, regional `torch.compile`, and Python-to-Candle serving logits MUST match fp32 reference within `<= 1e-4` relative tolerance.
3. **Clean-license data only:** Zero Claude-generated text in any corpus delta or synthetic E2E test fixture.

## Architecture Overview

```mermaid
flowchart TD
    subgraph CloudSpot["1. Spot Resilience & Pre-Baked Image"]
        IMG["deploy/docker/Dockerfile.gorgon-cuda<br/>(PyTorch + FLA + torchao + gorgon-tok)"]
        POD["scripts/cloud_pod.py &amp; SkyPilot YAML<br/>(in-pod EXIT trap + idle watchdog -> TERMINATED)"]
        SIG["PreemptionGuard (SIGTERM + 15-20m timer)<br/>mvp_pretrain &amp; mvp_rlvr -> atomic R2 flush"]
        CACHE["/tmp/gorgon-cache (ephemeral NVMe)<br/>Elastic cursor 8x &lt;-&gt; 4x (0 dup tokens)"]
    end

    subgraph CorpusDelta["2. Incremental Corpus &amp; 30B Freeze"]
        ONLY["scripts/build_corpus.py --only-sources<br/>(delta extract/clean/AST-FIM pack)"]
        MERGE["Atomic R2 Delta Manifest Merge<br/>(stage1-8k / stage2-32k / stage3-64k)"]
        CFG["config/gorgon-0.1.0.yaml<br/>(23.4B 8k + 3.6B 32k -&gt; stable-27B -&gt; 3.0B 64k)"]
    end

    subgraph ComputeOpt["3. Pretrain &amp; RLVR Compute Optimizations"]
        FLCE["src/model/cuda_backend.py + cuda_train_step.py<br/>(Fused Linear CE + regional torch.compile)"]
        SEQW["Stage 1 Seq-Len Warmup<br/>(2k -&gt; 4k -&gt; 8k)"]
        RLVR["src/train/grpo.py + scripts/mvp_rlvr.py<br/>(GRESO + AR3PO + Dr. GRPO + 2k-&gt;16k)"]
        SBX["src/runtime/sandbox.py<br/>(Local AST/tsc pre-filter + OverlayFS pool &lt;10ms)"]
    end

    subgraph E2E["4. Zero-Cost Synthetic 0.1.0 E2E Seam"]
        PIPE["mvp_pretrain -&gt; mvp_sft -&gt; mvp_dpo -&gt; mvp_rlvr"]
        QUANT["quantize_checkpoint.py<br/>(W4A16 + INT8 Engram)"]
        CANDLE["gorgon-serve (Candle) -&gt; gorgon CLI<br/>(0 missing keys, &lt;=1e-4 rel fp32)"]
    end

    IMG --> POD --> SIG --> CACHE
    ONLY --> MERGE --> CFG
    CFG --> FLCE --> SEQW
    RLVR --> SBX
    PIPE --> QUANT --> CANDLE
```

## Goals / Non-Goals

**Goals:**
- Guarantee zero orphaned RunPod instances on laptop sleep/disconnect via in-pod `EXIT` trap + internal idle watchdog.
- Bound maximum lost spot compute to 15–20 minutes and achieve `< 90s` spot cold starts with a pre-baked CUDA image and regional `torch.compile`.
- Append missing 2026 corpus sources incrementally to existing R2 stage manifests without re-packing `62.93B` tokens.
- Freeze `config/gorgon-0.1.0.yaml` for the `30B` lean WSD run and wire its curriculum natively into `mvp_pretrain.py`.
- Reduce pretraining VRAM/step time (Fused Linear CE + `2k->4k->8k` warmup) and RLVR rollout/verification waste (GRESO + AR3PO + Dr. GRPO + AST/`tsc` pre-filter + OverlayFS warm pool).
- Prove full `0.1.0`-schema compatibility from Python pretrain through Rust/Candle CLI serving in a single zero-cost local test.

**Non-Goals:**
- Launching or paying for cloud GPU runs during this change.
- Turning on `0.2.0` experimental architecture features (`#577`: GDN-2, Latent MoE, Soft-MTP).
- Adding new hard runtime dependencies (`liger-kernel`, `cut-cross-entropy`, Docker/OverlayFS kernel mounts degrade gracefully when absent).

## Decisions

### 1. In-pod Self-Termination & Pre-Baked Spot Image
- **Files:** `scripts/cloud_pod.py`, `deploy/skypilot/gorgon-spot-pretrain.yaml`, `deploy/docker/Dockerfile.gorgon-cuda` (new), `src/train/preemption.py`, `src/train/loop.py`, `scripts/train_dist.py`, `scripts/mvp_pretrain.py`, `scripts/mvp_rlvr.py`, `scripts/rlvr.py`.
- **Approach:**
  - Add a shell wrapper builder in `scripts/cloud_pod.py` (e.g. `build_self_terminating_command(...)`) that installs a POSIX `trap '_gorgon_on_exit' EXIT TERM INT` inside the pod command and spawns a lightweight background idle watchdog checking `heartbeat.json` mtime. On exit or idle timeout, the trap runs a final atomic R2 sync and calls `runpodctl remove pod "$RUNPOD_POD_ID"` with a Python/curl GraphQL `podTerminate` fallback (using parameterized variables via `RUNPOD_API_KEY`), verifying pod state transitions to `TERMINATED`.
  - Extend `PreemptionGuard` and `src/train/loop.py` with `ckpt_every_minutes: Optional[float] = 15.0` (accepting 15–20 min default in `MVPPretrainPlan` and `MVPRLVRPlan`, CLI `--ckpt-every-minutes`), triggering an atomic checkpoint + elastic shard cursor flush whenever either step cadence OR wall-clock cadence elapses, or immediately on `SIGTERM`.
  - Wire `PreemptionGuard` + R2 checkpoint sync + elastic prompt/step cursor persistence into `scripts/rlvr.py` and `scripts/mvp_rlvr.py` (`--r2-ckpt-uri`, `--ckpt-every-minutes`, `SIGTERM` handler).
  - Default ephemeral shard cache directory to `/tmp/gorgon-cache` (`r2_cache_dir="/tmp/gorgon-cache"`) across `MVPPretrainPlan`, `scripts/train_dist.py`, and `deploy/skypilot/gorgon-spot-pretrain.yaml`.
  - Add `deploy/docker/Dockerfile.gorgon-cuda` based on `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (multi-stage with Rust toolchain stage building `gorgon-tokenize` / `gorgon-tok` copied into `/usr/local/bin/`), pre-installing `flash-linear-attention`, `torchao`, `s3fs`, and `pip install --no-build-isolation -e ".[data,cuda-fast,logging]"`.
- **Alternatives considered:** Relying solely on laptop-side `scripts/cloud_pod.py watch` was rejected because workstation sleep or network drops leave billable GPU pods running indefinitely.

### 2. Incremental `--only-sources` & Atomic R2 Delta Manifest Merge
- **Files:** `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`, `src/data/r2_sync.py`.
- **Approach:**
  - Add `--only-sources <csv>` to `scripts/build_corpus.py` and `only_sources: Optional[Sequence[str]]` to `src/data/datatrove_pipeline.py`. Validate every requested source against the canonical source registry before running; filter the blend dict strictly to those sources while preserving source metadata, license checks, and AST-FIM packing.
  - Add `merge_delta_manifest(base_manifest, delta_shards, *, stage_name, token_cap, priority_weights)` in `src/data/datatrove_pipeline.py` (or `src/data/r2_sync.py`) that:
    1. Reads existing stage `manifest.json` (`stage1-8k`, `stage2-32k`, `stage3-64k`),
    2. Assigns collision-free shard indices/filenames (`delta-<source>-part-XXXXX.bin`) with SHA-256 checksums,
    3. Uploads all new `.bin`, `.bounds`, `.domains` payload files before atomically replacing `manifest.json` (preserving all existing shard entries untouched),
    4. Applies per-stage `--stage-token-cap` and `--source-priority` ordering (`stack-edu > official-docs > stack-github-issues > finepdfs-edu > commitpackft > finemath/MegaMath > fineweb-v1.4`) to emit the lean `30B` `0.1.0` slice selection view in the manifest without deleting underlying shards.
- **Alternatives considered:** Re-running full corpus packing was rejected because re-packing `62.93B` tokens wastes CPU pod hours and risks breaking already-verified R2 checksums.

### 3. Frozen `config/gorgon-0.1.0.yaml` & `30B` WSD Curriculum Wiring
- **Files:** `config/gorgon-0.1.0.yaml` (new), `src/model/blocks.py`, `src/train/curriculum.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`.
- **Approach:**
  - Create `config/gorgon-0.1.0.yaml` derived from `config/code-large-v2.yaml` with locked `0.1.0` flags:
    - `block_mode: paired`, `recurrent_mixer: mamba2`, `d_model: 1536`, `n_layers: 28`, `n_experts: 32`, `top_k: 4`, `n_shared_experts: 1`,
    - `use_block_attn_res: true`, `attn_res_block_size: 4`, `attn_res_granularity: layer`,
    - `use_engram: true`, `engram_layers: [2, 14]`,
    - `fused_cross_entropy: true`, `torch_compile_regional: true`,
    - `wsd_curriculum` with `total_tokens: 30_000_000_000`, `pre_decay_snapshot_tag: "0.1.0-stable-27B"`, and stages:
      - `stable_core`: `fraction: 0.78` (`23.4B`), `seq_len: 8192`, `seq_len_warmup: [2048, 4096, 8192]`, `rope_base: 10000.0`, `lr_phase: stable`,
      - `mid_train_long_ctx`: `fraction: 0.12` (`3.6B`), `seq_len: 32768`, `rope_base: 1000000.0`, `lr_phase: stable`, `snapshot_tag: "0.1.0-stable-27B"`,
      - `anneal_decay`: `fraction: 0.10` (`3.0B`), `seq_len: 65536`, `rope_base: 1000000.0`, `lr_phase: decay`, `decay_shape: linear`, `min_lr_ratio: 0.0`.
  - Update `src/train/curriculum.py` to parse optional `seq_len_warmup` schedules (`2k -> 4k -> 8k`) inside a WSD stage and convert `wsd_curriculum` YAML blocks into the `--curriculum` spec consumed by `scripts/train_dist.py`.
  - Update `src/train/mvp_pretrain.py::validate_plan` to define `RELEASE_010_TOKENS = 30_000_000_000` (accepting `total_tokens == 30_000_000_000` when `config/gorgon-0.1.0.yaml` or a `30B` WSD curriculum is configured, alongside the existing `50B–70B` MVP range, without requiring `--allow-non-mvp-budget`), emit `--curriculum` automatically when `wsd_curriculum` is present in YAML, and record the `0.1.0-stable-27B` pre-decay snapshot token boundary (`27_000_000_000`).

### 4. Pretraining Compute-Cost Optimizations
- **Files:** `src/model/blocks.py`, `src/model/interface.py`, `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`.
- **Approach:**
  - Add `fused_cross_entropy: bool = False` and `torch_compile_regional: bool = False` to `MambaConfig` in `src/model/blocks.py` (default `False` so all existing configs remain byte-identical; enabled in `config/gorgon-0.1.0.yaml`).
  - Add an optional `forward_hidden` + fused LM-head CE helper in `src/model/cuda_train_step.py` (with `ModelInterface` seam documentation in `src/model/interface.py`):
    - When `cfg.fused_cross_entropy` is `True`, probe `liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss` first, then `cut_cross_entropy.linear_cross_entropy`, and fall back cleanly (with a one-time warning) to chunked/standard PyTorch `F.cross_entropy(F.linear(hidden, weight), targets)` when neither package is installed.
    - Verify fp32 loss and gradient parity `<= 1e-4` rel against standard `forward() -> F.cross_entropy`.
  - In `src/model/cuda_backend.py`, when `cfg.torch_compile_regional` is `True`, apply `torch.compile(block)` individually to each layer in `self.layers` instead of compiling the full unrolled `forward` graph (mutually exclusive with full-model compile so each identical layer shape shares compiled kernels across repeated blocks, yielding ~10x faster spot JIT warmup).

### 5. RLVR Compute-Cost Optimizations & Decoupled CPU Verifier Pool
- **Files:** `src/train/grpo.py`, `src/train/mvp_rlvr.py`, `scripts/mvp_rlvr.py`, `scripts/rlvr.py`, `src/runtime/sandbox.py`, `tests/test_import_guard.py`.
- **Approach (strictly above the hardware seam — pure Python/NumPy):**
  - **`GRESO` (`GresoPromptFilter` in `src/train/grpo.py`):** Maintain rolling per-prompt pass/fail counts and zero-variance streak; skip prompts with repeated zero-variance outcomes with probability `1 - probe_rate` before rollout generation, exposing `skipped` and `probed` telemetry.
  - **`AR3PO` (`Ar3poController` + `VerifiedRolloutReplayBuffer` in `src/train/grpo.py`):** Dynamically choose group size $K \in [K_{\min}, K_{\max}]$ based on empirical prompt pass-rate entropy $p(1-p)$, and store bounded verified passing rollouts per prompt; when a fresh group is all-fail, inject a buffered verified rollout to restore non-zero advantage signal.
  - **`Dr. GRPO` & progressive max-length curriculum:** Add `dr_grpo_length_unbiased_loss(...)` (normalizing token loss sum by the stage constant `max_new_tokens` rather than per-sequence length `|y_i|` and setting `normalize_std=False`) and `ProgressiveLengthCurriculum(stages=(2048, 4096, 8192, 16384), step_boundaries=...)` wired into `MVPRLVRPlan` and `scripts/mvp_rlvr.py`.
  - **Local AST/`tsc` pre-filter & `OverlayFS` warm container pool (`src/runtime/sandbox.py`):**
    - Add `fast_syntax_prefilter(code, language)` using Python `ast.parse` (zero subprocess overhead) and cached/fast `tsc --noEmit` check for TypeScript, short-circuiting syntactically invalid rollouts with `reward=0.0` before container dispatch.
    - Add `OverlayFSContainerPool` in `src/runtime/sandbox.py` managing warm pre-started containers with a read-only base workspace and ephemeral `upper`/`work` overlay directories (or fast tmpfs workspace reset fallback when running without Linux `CAP_SYS_ADMIN`/overlay mount privileges on macOS/CI), achieving `< 10 ms` reset latency while preserving `:ro` `/tests` isolation.

### 6. Zero-Cost Synthetic `0.1.0` E2E Seam Verification
- **Files:** `tests/test_e2e_synthetic_010_seam.py` (new), `harness/crates/gorgon-serve/` (verification only; fix any key/config mismatch discovered).
- **Approach:**
  - Construct a tiny synthetic `0.1.0`-schema `MambaConfig` (`block_mode="paired"`, `recurrent_mixer="mamba2"`, `d_model=64`, `n_layers=4`, `attn_every=2`, `n_experts=4`, `top_k=2`, `n_shared_experts=1`, `use_block_attn_res=True`, `use_engram=True`, `engram_layers=[1]`, `vocab_size=256`, `seq_len=32`).
  - Run deterministic 1–2 step synthetic passes through `mvp_pretrain` -> `mvp_sft` -> `mvp_dpo` -> `mvp_rlvr` writing portable `.safetensors` + `.config.json` sidecars at each stage and verifying `0` missing/unexpected keys on every handoff.
  - Run `scripts/quantize_checkpoint.py --w4-kv8-policy --engram-int8` on the post-RLVR checkpoint.
  - Launch `gorgon-serve` (Candle) against both the unquantized fp32 checkpoint (asserting logits match Python `ModelInterface.forward` within `<= 1e-4` rel fp32 with `0` missing keys) and the W4A16 + INT8 Engram quantized checkpoint, then invoke the native `gorgon` CLI against the live server and verify a clean non-empty completion and clean server shutdown.

## Risks / Trade-offs

- **[Risk] Optional CUDA kernels (`liger-kernel`, `cut-cross-entropy`) or Linux `OverlayFS` mounts are unavailable on macOS dev machines** → **Mitigation:** Implement clean runtime capability detection with deterministic fallback paths (PyTorch reference CE; tmpfs/directory swap reset fallback for `OverlayFSContainerPool`) and unit-test both the native/mocked kernel paths and fallback paths in CI.
- **[Risk] `gorgon-serve` (Candle) might lack a weight-key loader path for `use_block_attn_res: true` or combined `W4A16 + INT8 Engram` sidecar metadata** → **Mitigation:** The zero-cost synthetic E2E test (`tests/test_e2e_synthetic_010_seam.py`) exercises the exact `0.1.0` schema against `gorgon-serve` locally before any cloud spend, surfacing and fixing any key-mapping gap immediately.
- **[Risk] Elastic `8x <-> 4x` GPU resume could duplicate or drop boundary batches if `grad_accum` changes mid-epoch** → **Mitigation:** Persist global sample offset `(shard_idx, sample_offset, rng_state)` independent of `world_size` and verify `0` duplicate/skipped tokens in an explicit `8x -> 4x` resume unit test.
- **[Risk] In-pod `EXIT` trap could fail to terminate if `runpodctl` is missing or `RUNPOD_API_KEY` is unset** → **Mitigation:** Chain `runpodctl remove pod` with a Python GraphQL `podTerminate` fallback, log explicit teardown status, and verify both paths via mocked subprocess/HTTP tests.

## Migration Plan

1. Implement vertical slices 1–6 in order on the `feat/wave0-precloud-010-readiness` branch, running targeted pytest and Cargo checks per slice.
2. Register any new portable modules in `tests/test_import_guard.py::PORTABLE_MODULES` and confirm `tests/test_import_guard.py` passes.
3. Update `docs/feature-matrix.md`, `docs/test-plan.md`, and `docs/infrastructure.md` in the same change to reflect `0.1.0` readiness, pre-baked image usage, `--only-sources` delta merges, and the synthetic E2E gate.
4. Rollback is trivial: `config/gorgon-0.1.0.yaml`, `deploy/docker/Dockerfile.gorgon-cuda`, and all new optimization flags default to off on existing configs (`config/code-large-v2.yaml` remains backward-compatible).
