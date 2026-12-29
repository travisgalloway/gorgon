# Cloud infrastructure — running the pipeline on object storage + rented GPUs

This is the operational runbook for taking the data and training pipeline off a laptop and onto
**durable object storage + on-demand GPU hosts**. It is written **generically first** (any
S3-compatible store + any CUDA host), then with the **specifics we use: Cloudflare R2 + RunPod**.
The generic topology, R2 specifics, and RunPod pod-role split below are reusable foundation for
any cloud run, including the live M12 program; the **distillation-specific stages** (frozen
teacher-signal precompute, the three-class `poc-distill/` layout, the Path B run) are **reserve**,
inherited from the dropped M10 program.

For the *why* behind the corpus design, see
[`design/08-corpus-pipeline.md`](design/08-corpus-pipeline.md); for the (reserve) distillation
strategy these artifacts fed, see [`reserve/10-distillation.md`](reserve/10-distillation.md); for
the live M12 plan, see [`design/13-code-model-moe.md`](design/13-code-model-moe.md).

> **Status.** The storage **layout** is implemented and is the single source of truth
> ([`src/data/storage.py`](../src/data/storage.py)); the same path strings are valid local
> directories *and* object-store prefixes. The **R2/RunPod readers/writers and the M10 cloud run
> harness** described below were **never finished** — they were mid-build
> ([#80](https://github.com/travisgalloway/gorgon/issues/80),
> [#81](https://github.com/travisgalloway/gorgon/issues/81)) when M10 was dropped 2026-07-19 —
> treat those pieces as reserve, not a live build target. What follows is the **M10-era intended**
> flow, kept for its generic R2/RunPod topology; build and unit-test locally first, then rent a
> pod for the few stages that need one.

---

## Principle: cloud is on-demand

Almost the entire stack is **Mac-doable today** (MLX, or CUDA-on-torch-CPU for conformance):
the data pipeline on a slice, the manifest/sizing tooling, the SFT/DPO/GRPO machinery, and — for
the reserve M10 path — the teacher loader, student init at toy scale, and the distillation loss +
train step. **Build and unit-test all of it locally before renting anything.** This principle
carries over to M12; the paid-stage table below is the M10-era example (reserve).

Rent a pod only for the handful of stages that genuinely need one (M10-era example, reserve):

| Paid stage | Why it needs a pod | Issue |
|---|---|---|
| Teacher top-k logit precompute (corpus scale) | the dominant compute cost; runs the Qwen3-4B teacher over the whole corpus | [#94](https://github.com/travisgalloway/gorgon/issues/94) |
| R2 + storage plumbing | wiring the `s3fs` readers/writers + secrets | [#80](https://github.com/travisgalloway/gorgon/issues/80) |
| Cloud distill smoke run | full flow dress-rehearsal on a cheap GPU | [#81](https://github.com/travisgalloway/gorgon/issues/81) |
| ≥1B distill / pretrain runs | throughput needs the card; relies on the `state-spaces/mamba` CUDA kernels | [#75](https://github.com/travisgalloway/gorgon/issues/75) |

**Training** runs on CUDA (where the fused Mamba kernels live); the **inference** target stays
Apple Silicon / MLX. No pod stands idle — bring it up, run the stage, sync results to durable
storage, tear it down.

---

## Generic overview (any S3-compatible store + CUDA host)

The pipeline is **storage-URI agnostic**: every artifact path is produced by
[`src/data/storage.py`](../src/data/storage.py), which returns plain path strings that work both
as local directories and as object-store prefixes (the data drivers go through `fsspec`/`s3fs`,
so `file://` today swaps to `s3://` later with no path changes). The shape is the same on any
provider:

1. **Durable object store** holds every artifact: the cleaned corpus, the tokenized training
   shards, the precomputed teacher outputs, the SFT/RL sets, and **checkpoints** (compute hosts
   are ephemeral — checkpoints must be synced off them).
2. **A CPU host** runs the heavy data stages (ingest / clean / dedup / tokenize), reading and
   writing the object store directly.
3. **A GPU host** runs training only: it **pulls** the relevant tokenized subset + teacher
   outputs to a fast local/volume disk, trains, and **pushes checkpoints back** to the store.
4. **Keep compute network-close to storage** so the train-time pull is fast and egress is cheap.

### The three-class storage layout (reserve — M10 distillation)

One layout keeps the **student architecture downstream of every frozen artifact**, so a layout
sweep invalidates nothing upstream (the whole point of the M10 distillation strategy — kept here
as reserve/example; the live M12 corpus build, #193, has no frozen-teacher class to isolate):

```
<store>://<bucket>/
  poc-distill/      corpus/{cleaned, tokenized/<tok>-<k>}/      # frozen distillation corpus (#92)
                    teacher-outputs/{topk-logits, hidden-states}/   # precomputed teacher signal (#94)
                    manifests/
  shared/           sft/{cleaned/<kind>, tokenized/<tok>-<k>}/  # instruct/reasoning/tool SFT (#95/#96/#102)
                    rl/{math-verifiable, code-verifiable}/      # verifiable RL sets (#103)
                    eval/
  reserve-pretrain/ cleaned/  tokenized/<ver>-<tok>-<k>/  manifests/   # from-scratch corpus (#70/#71)
  ckpt/             <run>/...                                   # checkpoints synced off the GPU host
```

Two invariants the layout enforces (encoded in `storage.py`):

- **Cleaned text and RL problems are tokenizer-agnostic and durable** — re-tokenize cheaply when
  the tokenizer or `seq_len` changes; never re-clean.
- **Every tokenized folder name-pins `<tokenizer>-<seqlen_k>`** (e.g. `qwen3-8k`), so multiple
  tokenized views coexist without collision (the reserve-pretrain corpus stays `qwen25`).

**What invalidates what:** changing the **teacher** invalidates `teacher-outputs/`; changing the
**tokenizer** invalidates the tokenized views (ids shift); changing the **student layout**
invalidates **nothing** — fix the teacher and tokenizer first, then sweep students freely.

### Cost shape (provider-independent)

- Prefer **few large shards** (high-hundreds-of-MB to low-GB) over many small files — per-request
  ("Class A") operations dominate at small sizes.
- Keep secrets (store key/secret, HF token) in the host's secret store / env — **never committed**.
- Treat the GPU host as **non-durable**: checkpoint to the object store on a cadence, not just at
  the end.

---

## Cloudflare R2 specifics

R2 is our durable store — **S3-compatible with no egress fees**, which suits the repeated
train-time pulls. Concretely:

- **Access:** the `datatrove`/`fsspec` S3 reader/writer address R2 through the **`s3://`**
  scheme (R2 exposes an S3 API; point the S3 client at the R2 endpoint). The three artifact
  prefixes — `poc-distill/` · `shared/` · `reserve-pretrain/` — are exactly the strings from
  `src/data/storage.py`. `ckpt/` is a separate checkpoint-sync prefix (a run-output convention,
  not a `storage.py` constant).
- **Secrets:** R2 key/secret + HF token live in the pod's secrets/env, never in the repo.
- **Sizing:** target ~1–2 TB working set, growing with the reserve corpus. Few large shards
  (R2 Class A ops cost per million).
- **Checkpoints:** the durable copy belongs at `s3://<bucket>/ckpt/<run>/`. Single-GPU
  `scripts/train.py` writes checkpoints to local/volume disk (`store.save(...)`) and relies on an
  operator `src/data/r2_sync.py up` step; distributed `scripts/train_dist.py` automates async
  Slot-A/Slot-B R2 checkpoint sync and preemption recovery directly (see [Durable R2 checkpoint
  sync and preemption recovery (#431)](#durable-r2-checkpoint-sync-and-preemption-recovery-431)).
- **Install:** the data extras pull `fsspec`/`pyarrow` — `pip install -e ".[data]"` — but the
  S3 filesystem backend is separate: also `pip install "s3fs==<fsspec-pin>"` so `s3://` URLs
  resolve (pin `s3fs` to the same release as `fsspec`, since `datasets` caps `fsspec<=2026.2.0`;
  a bare `pip install s3fs` upgrades `fsspec` and breaks `datasets`). The cloud corpus engine
  adds `pip install -e ".[datatrove]"`.

### Syncing an artifact tree to R2 (#80, first piece)

The builders write **local directory trees**; `src/data/r2_sync.py` mirrors one to/from any
fsspec backend (`file://` locally, `s3://` on R2), reading Cloudflare R2 credentials and endpoint
from `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT_URL_S3`, and `R2_DEFAULT_REGION`
(falling back to legacy `AWS_*` vars only when `R2_*` vars are unset, keeping `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, and `AWS_ENDPOINT_URL_S3` isolated for Software
Heritage S3 — see `.env.example`). Build locally, then push:

```bash
set -a; . ./.env; set +a                                   # load HF/R2 secrets
python -m src.data.r2_sync up   data/poc-distill s3://<bucket>/poc-distill   # mirror a built tree to R2
python -m src.data.r2_sync down s3://<bucket>/poc-distill data/poc-distill   # pull on a pod
```

### Building the scale corpus with datatrove (#80)

The full-source build (FineWeb-Edu + supplements, cross-source MinHash) runs the datatrove port
in `src/data/datatrove_pipeline.py` + `scripts/build_corpus.py`. It reuses the project filter/dedup
*logic* (`filters.py`/`dedup.py`) as datatrove blocks and writes **cleaned text shards**; the
existing `src/data/shard.py` tokenizes them to the Qwen2.5 uint32 trainer shards.

> **M12 code corpus differs (`#468`/`#543`/`#544`).** The reserve build above tokenizes in Python
> (`src/data/shard.py`, Qwen2.5). The **M12 code path** cleans in Python and invokes the
> cross-platform Rust `gorgon-tokenize pack` (`harness/crates/gorgon-tok`) with the 49,152-vocab
> HuggingFace `tokenizer.json` (+ `tokenizer_config.json`) into the same uint16 shard layout:
> **Python cleans → Rust tokenizes+packs** (`src/data/shard.py`'s `--tokenizer code` path no
> longer exists). `scripts/build_corpus.py` composes `--stage {base,anneal,both}` with
> `--extract-raw`, `--pretokenize`, and `--tokenize-pack` (default-on hygiene filters
> `--[no-]quality`, `--[no-]license-filter`, `--[no-]drop-minified`, `--[no-]drop-autogen`,
> `--[no-]scrub` plus default-on `#498` canary decontamination), requires either
> `--official-docs-dir <path_or_uri>` or `--skip-official-docs` (failing fast if neither is
> provided), writes partitioned `--output-format {jsonl.gz,parquet}` shards, and streams
> bounded chunks (`--pack-chunk-docs` default `50000`, `--pack-chunk-bytes` default `268435456` /
> 256 MiB) through AST-FIM (`--fim-mode ast`, `--ast-node-rate 0.70`) + Rust packing with aligned
> `.domains` sidecars, per-shard `sha256`/`bytes` in `manifest.json`, and atomic manifest-last R2
> publication (ready for `scripts/train_dist.py --stream-r2-shards --verify-manifest`). It
> **fails fast** if `gorgon-tokenize` or a 49,152-vocab `tokenizer.json` is missing (no
> `vocab-32768.json` or parity auto-train fallback). `scripts/build_ts_clean_corpus.py` still
> emits `cleaned.jsonl` directly, while `src/data/corpus.py`'s Parquet shards are readable
> directly by `gorgon-tokenize` (pure-Rust `SNAPPY`/`UNCOMPRESSED` reader, no zstd decoder) when
> written with `compression="snappy"`.

**Environment caveat.** datatrove supports Python ≤3.12 and pulls C-extension/`spacy` deps, so it
runs in a **dedicated py3.11 venv** matching the RunPod `py3.11` images — *not* the main py3.14
`.venv`:

```bash
python3.11 -m venv .venv-dt && .venv-dt/bin/pip install -e ".[dev,data,datatrove]" && .venv-dt/bin/pip install spacy
set -a; . ./.env; set +a
# CPU pod (M12 stream-partitioned Stage A/B build + bounded AST-FIM + manifest-last R2 upload, #544):
.venv-dt/bin/python scripts/build_corpus.py \
    --stage base --extract-raw --pretokenize --tokenize-pack \
    --official-docs-dir s3://gorgon-training/official-docs-snapshots \
    --output-format jsonl.gz --tasks 64 --workers 16 \
    --fim-mode ast --ast-node-rate 0.70 \
    --pack-chunk-docs 50000 --pack-chunk-bytes 268435456 \
    --tokenizer data/tokenizer/tokenizer.json \
    --out s3://gorgon-training/stage-a

# Reserve FineWeb-Edu path: clean + cross-source MinHash dedup straight to R2, then Python shard:
.venv-dt/bin/python scripts/build_corpus.py --source fineweb-edu \
    --out s3://gorgon-training/reserve-pretrain --executor slurm --tasks 200 \
    --quality --license-filter --scrub --dedup
.venv-dt/bin/python -m src.data.shard --in <out>/dedup/deduplicated \
    --out <out>/tokenized/v1-qwen25-8k --tokenizer qwen25 --seq-len 8192
```

A bounded local smoke (`--limit N --executor local`) validates the wiring; note that `--limit`
truncates the HF streaming reader early, which leaves the process hanging at interpreter exit
(a non-daemon datasets thread) — harmless, and absent on full (no-`limit`) pod runs.

---

## Available compute resources & hosting providers

Because all Gorgon artifacts (cleaned corpora, `uint16` shards, checkpoints, and `metrics_snapshot/`
bundles) live in **Cloudflare R2** (`s3://gorgon-training/`), compute hosts are stateless and
interchangeable. Choose the cheapest host that satisfies the stage's VRAM, interconnect, and
sandbox constraints:

| Provider | Billing & Access | GPU Tiers | Multi-GPU / NCCL | Docker Sandboxes | Automation Status | Best-Fit Gorgon Stages |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RunPod** | On-demand Community (`~30–60%` cheaper) & Secure Cloud (`RUNPOD_API_KEY`) | `1×` RTX 4090 / A40 / L40S / A100 / H100; `4×–8×` A100 / H100 SXM | Yes (`4×–8×` NVLink) | Yes (on VM/supported pods) | **Native CLI** (`scripts/cloud_pod.py --provider runpod`, REST v2 `#587`/`#614`) | Stage 3 `30B` pretraining (`8× H100`), multi-GPU NCCL validation, data offload pods |
| **Shadeform** | Unified multi-cloud marketplace (`SHADEFORM_API_KEY`, `api.shadeform.ai/v1`) aggregating Lambda, Nebius, Crusoe, Hyperstack, Scaleway, etc. | `1×–8×` L40S, A100, H100, H200 across underlying clouds | Yes (`4×–8×` NVLink) | Yes | **Native CLI** (`scripts/cloud_pod.py --provider shadeform`, `#614`) | Multi-provider H100/A100 stock fallback when RunPod lacks `8×` capacity |
| **Vast.ai** | Interruptible & on-demand marketplace (`VAST_API_KEY`, `console.vast.ai/api/v0`) | `1×–8×` RTX 4090, A40, L40S, A100, H100 | Yes (verify host NVLink & reliability) | Partial (Docker-in-Docker host-dependent) | **Native CLI** (`scripts/cloud_pod.py --provider vast`, `#614`) | Low-cost `1×` SFT/DPO, small-rung ablations, interruptible `4×–8×` runs with R2 sync |
| **SkyPilot** | Multi-cloud Managed Jobs orchestrator (`deploy/skypilot/*.yaml`) over RunPod, Lambda, GCP, AWS | Any cloud-backed `1×–8×` A100/H100 | Yes | Cloud-dependent | **Native CLI & YAML** (`scripts/cloud_pod.py --provider skypilot` / `sky jobs launch`, `#534`/`#614`) | Automated spot `FAILOVER` recovery across clouds/regions |
| **Google Colab** | Included subscription (**2,000 Compute Units / month**, background execution up to **24h/session**) | **Single-GPU only:** `1×` L4 (24 GB), `1×` A100 (40/80 GB), `1×` H100 (80 GB, priority-based) | **No** (1 GPU max) | **No** (no nested Docker/Podman) | **Bootstrap generator** (`scripts/cloud_pod.py colab-bootstrap`, `#614`) | Stage 2 / T3 CUDA & FP8 verification, small-rung ablations, Stage 4.1–4.2 SFT/DPO, Stage 6 eval & quantization |

### Multi-provider CLI usage (`#614`)

`scripts/cloud_pod.py` defaults to `--provider runpod` for 100% backwards compatibility and supports
all five providers through `src/ops/cloud/` (`RunPodProvider`, `ShadeformProvider`, `VastProvider`,
`SkyPilotProvider`, and `ColabProvider`). Configure `RUNPOD_API_KEY`, `SHADEFORM_API_KEY`, and/or
`VAST_API_KEY` in `.env` (see `.env.example`):

```bash
# Compare live H100 pricing across all configured API providers (unconfigured keys are skipped):
python scripts/cloud_pod.py prices --provider all --filter H100 --gpu-count 4 --in-stock

# Launch with ordered provider fallback (RunPod -> Shadeform -> Vast):
python scripts/cloud_pod.py launch --template 4x-h100-sxm \
    --fallback-providers runpod,shadeform,vast --name gorgon-pretrain

# Launch directly on Shadeform, Vast.ai, or SkyPilot Managed Jobs:
python scripts/cloud_pod.py launch --provider shadeform --template 4x-h100-sxm --name gorgon-sf
python scripts/cloud_pod.py launch --provider vast --template rtx4090 --name gorgon-vast-sft
python scripts/cloud_pod.py launch --provider skypilot --recipe deploy/skypilot/gorgon-spot-pretrain.yaml --name gorgon-sky

# Generate a single-GPU Google Colab notebook (.ipynb) or shell bootstrap (.sh):
# (Fails fast on --gpu-count > 1, config/gorgon-0.1.0.yaml full pretraining, or --workload rlvr)
python scripts/cloud_pod.py colab-bootstrap \
    --config config/code-small-poc.yaml --workload poc \
    --r2-ckpt-uri s3://gorgon-training/ckpt/colab-poc/ \
    --out runs/colab/poc.ipynb

# Plan MVP 30B/50B-70B pretraining for a specific provider (rejects --provider colab with exit code 2):
python scripts/mvp_pretrain.py plan --config config/gorgon-0.1.0.yaml \
    --template 4x-h100-sxm --total-tokens 30000000000 --provider shadeform
```

### Stage-to-provider routing

| Gorgon Stage | Primary Resource | Secondary / Fallback | Do Not Use |
| :--- | :--- | :--- | :--- |
| **Stage 2 / T3 CUDA & Kernel Gates** (`smoke_test.py --backend cuda`, `bench_cuda_train_step.py`, `test_cuda_fp8.py`, small-rung MoE ablations) | **Google Colab** (`1× L4`/`A100`/`H100`, `$0` marginal cost) | Vast.ai (`1×` RTX 4090 / A40) or RunPod | Multi-GPU `8× H100` pods |
| **Stage 3 Full `0.1.0` Pretraining** (`config/gorgon-0.1.0.yaml`, `5.11B` total / `1.14B` active, `30B` tokens) | **RunPod** (`8× H100 SXM` Community) or **Shadeform** (`8× H100`) | SkyPilot (`FAILOVER`) or verified Vast.ai `8× H100` | **Google Colab** (single-GPU VRAM ceiling + CU budget) |
| **Stage 4.1–4.2 SFT & Pre-RLVR DPO** (`scripts/mvp_sft.py`, `scripts/mvp_dpo.py`) | **Google Colab** (`1× A100 80GB` / `1× H100`) | RunPod / Vast.ai / Shadeform (`1× L40S` or `1× A100`) | `8× H100` |
| **Stage 4.3 RLVR** (`scripts/mvp_rlvr.py`, `scripts/azr_sdpo.py`) | **RunPod / Shadeform** (`1×–2× H100` or `2×–4× L40S`) + separate high-CPU Docker verifier host | Colab GPU paired with an external CPU Docker verifier via the async queue | Colab standalone for Docker-sandboxed multi-file repos (`SWE-rebench-V2`, `SWE-Gym`) |
| **Stage 6 Quantization & Eval** (`quantize_checkpoint.py`, `code_needle.py`, `EvalPlus`, `lm-eval`) | **Google Colab** (`1× L4`/`A100`/`H100`) | RunPod / Vast.ai `1× L40S` | Multi-GPU pods |

### Google Colab operational notes (2,000 CU / month)

- **Approximate monthly capacity** (rates fluctuate dynamically; check *View resources* in Colab):
  - `1× L4 (24 GB)`: ~3–5 CU/hr (~400–650 hrs/month)
  - `1× A100 (40/80 GB)`: ~10–13 CU/hr (~150–200 hrs/month)
  - `1× H100 (80 GB)`: ~18+ CU/hr (~110 hrs/month)
- **Why full `0.1.0` pretraining stays off Colab:** `config/gorgon-0.1.0.yaml` (`5.11B` total params)
  plus Muon/AdamW optimizer states and `8k → 64k` activations exceed a single 80 GB card (requiring
  FSDP2 + Expert Parallelism across `4×–8×` GPUs), and `30B` tokens at ~`125k` tok/s per H100
  (~67–100+ H100-hours) would exhaust the monthly CU pool across multiple 24-hour disconnects.
- **Durability & quota hygiene:**
  - Store `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT_URL_S3`, and `HF_TOKEN` in
    Colab Secrets (`google.colab.userdata`) — never in notebook cells.
  - Stream shards into `/tmp/gorgon-cache` (`--stream-r2-shards`) and sync checkpoints to R2 every
    15–20 minutes (`--ckpt-every-minutes 15 --r2-ckpt-uri ...`) so 24-hour background disconnects
    lose minimal work.
  - Wrap long background cells in `try ... finally: from google.colab import runtime; runtime.unassign()`
    so idle runtimes release immediately instead of burning Compute Units.
- **Kernel wheel matching:** Check `torch.__version__` and `torch.version.cuda` on the assigned
  Colab runtime before installing `.[cuda-fast]` (`mamba-ssm`, `causal-conv1d`) or `.[cuda-fp8]`
  (`transformer-engine`) to avoid slow C++ source builds. Pure-Triton `.[cuda-fla]`
  (`flash-linear-attention`) installs cleanly without native compilation.

### Shadeform & Vast.ai operational notes

- **Shadeform (`SHADEFORM_API_KEY`, `https://api.shadeform.ai/v1`):** Exposes a single REST API
  (`GET /instances/types`, `POST /instances/create`, `GET /instances/{id}/info`,
  `POST /instances/{id}/delete`) over multiple underlying GPU clouds (Lambda, Nebius, Crusoe,
  Hyperstack, Scaleway, etc.). Use it as the primary `8× H100` / `8× A100` stock fallback when
  RunPod Community Cloud lacks capacity; pass the pre-baked `ghcr.io/travisgalloway/gorgon-cuda:0.1.0`
  image and stateless R2 streaming flags so instances remain disposable.
- **Vast.ai (`VAST_API_KEY`, `https://console.vast.ai/api/v0`):** Marketplace REST API
  (`GET /bundles/?q=...`, `PUT /asks/{offer_id}/` with `onstart`, `DELETE /instances/{id}/`).
  Always filter for verified hosts with high reliability and sufficient disk for `/tmp/gorgon-cache`,
  and enable `--ckpt-every-minutes 15 --r2-ckpt-uri ...` on interruptible offers.

> **Multi-provider VM refactor & deterministic fleet automation (`#614`, `#621`–`#623`):**
> `scripts/cloud_pod.py` currently implements RunPod directly (`RunPodClient`, REST v2 `#587`).
> Issue [#614](https://github.com/travisgalloway/gorgon/issues/614) scopes extracting a portable
> `ComputeProvider` abstraction above the hardware seam covering **RunPod**, **Shadeform**,
> **Vast.ai**, **SkyPilot**, and **Google Colab** (bootstrap/notebook generator with
> single-GPU/Docker guardrails and `runtime.unassign()` teardown). On top of `#614` and PR `#620`
> (`--grad-checkpoint-layers`, `--r2-cache-shared`, `--fsdp-reduce-dtype`, `--async-dcp`,
> `--dcp-double-buffer`), the deterministic preemptible fleet runner is phased across
> [#621](https://github.com/travisgalloway/gorgon/issues/621) (immutable R2 `commit-<step>-<token>/`
> checkpoints + `lease.json` fencing + host-agnostic `global_tokens_per_step` resume),
> [#622](https://github.com/travisgalloway/gorgon/issues/622) (15-second automated GPU pre-flight
> gate), and [#623](https://github.com/travisgalloway/gorgon/issues/623) (`scripts/fleet_runner.py`
> `$/B tok` scheduler, machine quarantine, hard USD budget ledger, and bounded `google-genai`
> escalation advisor).

---

## Lessons learned — Gorgon `0.1.0` Stage 1 pretraining (`#573`)

Empirical operational findings from the `0.1.0` Stage 1 pretraining run across Vast.ai, Shadeform,
and RunPod. Apply these guardrails before committing spend on any new host.

### 1. Cloud hardware & pre-flight guardrails

- **Always run a pre-flight gate before `pip install`:** Cheap marketplace listings can have silent
  hardware cripples that only surface under load. Check `torch.cuda.is_available()`, GPU count,
  `power.limit` / SM clocks, and a 5-second `torchrun` 128 MB NCCL AllReduce (`busbw >= 15 GB/s`)
  before installing dependencies:
  - **Vast.ai `mach=140139` (Nebraska H100 NVL):** dual-NUMA PCIe Gen4 `SYS` interconnect
    (`0.68 GB/s` NCCL busbw, `17.1k tok/s`).
  - **Vast.ai `mach=161177` (Wyoming `8× A100 SXM4`):** hard operator power cap at `100 W` /
    `210 MHz` (`17.95k tok/s`).
  - **RunPod `caamjkifeh6u` (`8× A100 SXM`):** broken `nvidia-fabricmanager` (`CUDA Error 802`).
  - **Healthy benchmark references:** Vast.ai `mach=150663` (NC `8× A100 SXM4 80GB`, `400 W` /
    `1410 MHz`, `NV12` NVSwitch, `198.03 GB/s` busbw, `~94k tok/s`) and Shadeform `8× H200 SXM5`
    (`NV18` NVSwitch, `331–397 GB/s` busbw, `~248k tok/s`).
- **Use `-devel` CUDA images, never `-runtime`:** Triton JIT requires `gcc` at runtime;
  `pytorch:2.5.1-cuda12.4-cudnn9-runtime` failed immediately on compile, whereas `-devel` worked
  cleanly.
- **Cost-per-token favors verified `A100 SXM4` over `H200` for this workload:** On
  `config/gorgon-0.1.0.yaml`, `8× A100 SXM4` (`$11.30/hr`, `~89k tok/s` net wall-clock) delivered
  `~28.4M tok/$` vs. `8× H200 SXM5` (`$32.00/hr`, `~245k tok/s`, `~27.6M tok/$`), with lower hourly
  burn and multi-day stability (`42+` hours uninterrupted).

#### Automated 15-second GPU pre-flight gate (`scripts/preflight_gpu.py`, `#622`)

Run `scripts/preflight_gpu.py` (backed by the portable, stdlib-only engine in
`src/ops/fleet/preflight.py`) immediately after SSH comes up on any freshly provisioned GPU host,
before `pip install` or shard downloads:

```bash
# Default SXM / NVSwitch gate (8x A100/H100/H200: >= 350 W, >= 500 MHz max SM, >= 400 GB /tmp, >= 100 GB/s NCCL)
python3 scripts/preflight_gpu.py --json --expected-gpus 8

# PCIe multi-GPU tier override (e.g. 4x L40S / RTX 4090 / PCIe A100)
python3 scripts/preflight_gpu.py --json --expected-gpus 4 --min-power-w 250 --min-busbw-gbps 15

# Single-GPU host (skips NCCL AllReduce cleanly with nccl_busbw_gbps=null)
python3 scripts/preflight_gpu.py --json --expected-gpus 1
```

Key flags: `--json`, `--expected-gpus`, `--min-power-w` (`350.0`), `--min-sm-clock-mhz` (`500`),
`--cache-dir` (`/tmp`), `--min-disk-gb` (`400.0`), `--min-busbw-gbps` (`100.0` SXM/NVSwitch;
`15.0` PCIe), `--nccl-size-mb` (`128`), `--nccl-duration-s` (`5.0`), `--nccl-timeout-s` (`30.0`),
and `--skip-nccl`.

| `failure_code` | Exit Code | Trigger |
|----------------|-----------|---------|
| `PASS` | `0` | All applicable checks succeeded |
| `PREFLIGHT_NO_GCC` | `10` | `gcc` missing or failed (`-runtime` CUDA container) |
| `PREFLIGHT_CUDA_ERROR` | `11` | `nvidia-smi` failure, CUDA Error 802 / broken `nvidia-fabricmanager`, `0` GPUs, or `--expected-gpus` mismatch |
| `PREFLIGHT_LOW_POWER` | `12` | Any GPU `power.limit < --min-power-w` or `clocks.max.sm < --min-sm-clock-mhz` |
| `PREFLIGHT_LOW_DISK` | `13` | `df -BG <cache_dir>` failed or free space `< --min-disk-gb` |
| `PREFLIGHT_LOW_NCCL` | `14` | `torchrun` 128 MB NCCL AllReduce `busbw < --min-busbw-gbps`, non-zero exit, or timeout |

With `--json`, stdout emits a single RFC 8259 JSON verdict object with stable keys for `#614`
(`ComputeProvider`) and `#623` (`scripts/fleet_runner.py`):
`passed`, `failure_code`, `gpu_name`, `gpu_count`, `min_power_limit_w`, `free_nvme_gb`,
`nccl_busbw_gbps`, `cuda_version`, `details`, and `warnings` (unmeasured metrics are `null` on
early failures or when NCCL is skipped).

#### Deterministic preemptible fleet runner & bounded Gemini advisor (`scripts/fleet_runner.py`, `#623`)

Run `scripts/fleet_runner.py` from a single controller host to orchestrate multi-day pretraining
across preemptible cloud GPUs (`#614` `RunPodProvider`, `ShadeformProvider`, `VastProvider`) with
durable R2 state (`src/ops/fleet/state.py`), deterministic `$/B tok` ranking & 72h quarantine
(`src/ops/fleet/scheduler.py`), R2 fencing lease coordination (`#621`), 15s pre-flight gating
(`#622`), stale heartbeat stall recovery (`> 20 min`), hard USD budget enforcement
(`src/ops/fleet/runner.py`), and an optional bounded `google-genai` escalation advisor
(`src/ops/fleet/advisor.py`).

```bash
python3 scripts/fleet_runner.py \
  --run-id gorgon-stage1 \
  --state-uri s3://gorgon-training/fleet/stage1 \
  --ckpt-uri s3://gorgon-training/ckpt/stage1 \
  --providers runpod,shadeform,vast \
  --gpu-filter "H100 SXM" --gpu-count 8 \
  --min-nvme-gb 400 --max-hourly-usd 25.0 --max-budget-usd 250.0 \
  --heartbeat-timeout-min 20 --quarantine-hours 72 \
  --target-steps 10000 --advisor-model gemini-2.5-flash \
  --max-advisor-calls 3 --advisor-cooldown-sec 900
```

- **Crash-idempotent state machine:** Transitions `IDLE -> PROVISIONING -> PREFLIGHT -> SYNCING_DATA -> TRAINING -> DRAINING -> COMPLETED | BUDGET_EXHAUSTED | HALTED` are persisted atomically to `<state-uri>/fleet_state.json`. Restarting after `SIGKILL` reconciles live provider instances (including an orphan scan via `list_instances()`) before provisioning so zero duplicate hosts are launched. Operate a single controller process per `--run-id`.
- **Deterministic `$/B tok` scheduling & 72h quarantine:** Filters offers by GPU topology/count, local NVMe capacity, `--max-hourly-usd`, stock, and active `(provider, machine_id)` quarantine; ranks by `(hourly_rate_usd / 3600) * (1e9 / tok_per_sec)` with EMA throughput prior updates from measured runs. Any non-`PASS` pre-flight verdict terminates the host immediately before shard sync, bills its elapsed spend into `cumulative_usd`, and quarantines `(provider, machine_id)` for `--quarantine-hours` (`72h` default).
- **Budget & heartbeat guards:** `cumulative_usd` monotonically accounts for all billed compute including failed pre-flight spend and auto-terminates active hosts into `BUDGET_EXHAUSTED` once `--max-budget-usd` is reached. During `TRAINING`, a stale R2 `heartbeat.json` beyond `--heartbeat-timeout-min` (`20 min` default) terminates the stalled host and re-provisions a replacement.
- **Bounded `google-genai` escalation advisor (optional `pip install -e ".[advisor]"`):** Invoked only on unclassified errors, repeated crash loops, or loss-NaN/divergence (never on `PREFLIGHT_*`, `BUDGET_EXHAUSTED`, or single preemption). Scrubs all secrets (`R2_*`, `AWS_*`, `HF_TOKEN`, `*_API_KEY`, bearer tokens, URL credentials) before dispatch, constrains outputs to `QUARANTINE_HOST_AND_RETRY`, `ADJUST_LAUNCH_FLAGS` (whitelisted flags validated in Python to preserve `global_tokens_per_step`), `ROLLBACK_CHECKPOINT`, or `HALT_AND_ALERT`, enforces `--max-advisor-calls` and `--advisor-cooldown-sec`, and fails safely to `HALT_AND_ALERT` if `GEMINI_API_KEY` or `google-genai` is absent, times out, or emits invalid output.

### 2. Empirical throughput A/B findings (what worked vs. what hurt)

- **What worked:**
  - **Local NVMe shards (when disk `>= 300 GB`):** Eliminated R2 streaming stalls (`~8–11%`
    wall-clock gain on H200). On smaller disks (`250 GB` on `68182554`), streaming with
    `--r2-cache-max-shards 4` and omitting `--verify-manifest` kept wall-clock within `~5%` of
    steady-state compute (`~89k` vs. `94k tok/s`).
  - **Larger micro-batch on `141 GB` H200:** `--batch-size 4 --grad-accum 2` reduced FSDP2/comm
    overhead on H200; on `80 GB` A100, `--batch-size 2 --grad-accum 4 --grad-checkpoint-mode full`
    sat cleanly at `69.3 / 81.9 GiB` VRAM.
- **What hurt (empirically disproven — do not repeat without architecture changes):**
  - **`--fp8` on H200 (`torchao==0.18.0` + `torch 2.10`):** Ran slower than BF16 (`216k–232k` vs.
    `247k–250k tok/s`) due to dynamic quantization overhead, missing C++ extension on `torch 2.10`,
    and higher `moe_max_vio`. Inapplicable on Ampere (`sm_80`).
  - **`--ep-size 2/4/8` under current EP layout:** Because `dp_size = world_size // ep_size`,
    non-MoE layers (`24` Mamba-2 + `8` Attention) replicate identical compute across EP ranks.
    Isolated `ep=2` on `8× H200` dropped throughput `-64%` (`89.1k` vs. `248k tok/s`). Defer EP
    until Attention/SSM are data-parallelized across all ranks.
  - **`--compile-mode max-autotune-no-cudagraphs`:** Added `8+` min compile warmup while cuBLAS
    `mm` and `_scaled_grouped_mm` still beat Triton autotuned kernels.
  - **`--grad-checkpoint-mode sac --chunk-size 256` on A100 `80 GB`:** Pushed VRAM to
    `80.1 / 81.9 GiB` and ran slower (`85.1k–88.4k` vs. `91.8k–94k tok/s` for `full` +
    `chunk-size 128`).

### 3. Checkpointing, R2 sync & crash-safety

- **Skip intermediate portable `.safetensors` exports:** Gathering full portable weights
  (`20.4 GB`) on every time-based checkpoint added `~2 min` of GPU barrier pauses and `20–40 GB` of
  redundant R2 uploads. Adding `--skip-intermediate-portable` in `scripts/train_dist.py` (while
  still exporting `.safetensors` on final completion) removed the barrier overhead.
- **Parallelize R2 payload uploads with atomic marker ordering:** Switching `upload_dir` in
  `src/data/r2_sync.py` to an 8-thread `ThreadPoolExecutor` (with `active_slot_only=True` in
  `BackgroundCheckpointSync`) cut `43.27 GB` DCP sync time from `~15–18 min` to `~3–4 min` while
  preserving sequential `dcp_meta.json -> LATEST`-last atomic commit semantics.
- **Avoid `SIGTERM` when preserving local DCP cache:** `PreemptionGuard` traps `SIGTERM` and begins
  an emergency DCP write into `/tmp/gorgon-stage1/resume/`; interrupting it leaves half-written
  `.distcp` files of identical byte size. Either let the emergency save finish, use `pkill -KILL`
  after a verified R2 commit, or wipe `resume/` + `.presync_complete` before re-syncing from R2.
- **Keep `.presync_complete` outside `resume/`:** Placing `.presync_complete` at
  `/tmp/gorgon-stage1/.presync_complete` prevents it from being uploaded to R2 or clobbered during
  DCP directory operations.
- **30-min distributed timeout:** Raising `GORGON_DIST_TIMEOUT_SEC=1800` in
  `src/model/cuda_distributed.py` prevented false NCCL timeouts during long compile warmups and
  checkpoint barriers.

### 4. Operations & monitoring

- **Single-writer discipline + consistent R2 handoffs:** Running strictly one host against
  `s3://gorgon-training/checkpoints/0.1.0-stage1-run1/` and verifying all 8 `.distcp` shards +
  `.metadata` + `dcp_meta.json` + `LATEST` before terminating Shadeform (`step=15,212`) made the
  `H200 -> A100` host transition seamless with zero lost steps.
- **Cadence alignment:** Setting `--ckpt-every-minutes 45` with a 30-minute monitoring cron (`:20`
  and `:50`) kept checkpoint overhead negligible (`<0.5%`) while confirming every R2 commit within
  minutes of completion and tracking Vast.ai auto-refills cleanly.
- **Keep default API contracts backward-compatible:** Defaulting
  `upload_dir(..., active_slot_only=False)` while opting `BackgroundCheckpointSync` into
  `active_slot_only=True` preserved all 21 existing tests in `tests/test_r2_sync.py` and
  `tests/test_import_guard.py`.

---

## RunPod specifics

RunPod provides the on-demand compute. Two roles, kept separate:

- **CPU pod** — the data stages (ingest / clean / dedup / tokenize). Install `datatrove` +
  `s3fs` + tokenizer deps; its S3 reader/writer point at R2.
- **GPU pod** — single-card training. Pull the tokenized subset + teacher outputs from R2 to a
  network volume, train, checkpoint back to R2.
- **Multi-GPU training pod (#271)** — FSDP2 + in-node expert-parallel training, the only pod role
  that needs `torch.distributed`/NCCL. See "Multi-GPU training pod" below; this is what unblocks
  **#223** (Large A does not fit one card — see the single-GPU warning below).

### Region pin — a one-way decision

RunPod network volumes are **region-locked** and cannot be moved once created — every later pod
that needs the corpus + checkpoints must be schedulable in that same region, so the pin is
effectively permanent. Choose the region by **where the card you will actually train on has
capacity** — H100 for the M12 large run (#223; but see the single-GPU warning under "GPU pod"
below — #223 also needs **#271** built before it is runnable at all; the `d_model` conflict,
**#272**, is already resolved) — not by proximity to R2. R2 has no egress fee
(above), so "network-close to R2" is a *latency*, not a *cost*, consideration: worth weighing once
the H100-capacity region is chosen, but subordinate to it.

### Instance tiering — never pay H100 rates for CPU work

The pod-role split above says *which stage* runs where; this is *which tier*. Every CPU-bound
stage — datatrove clean/dedup (`scripts/build_corpus.py`), the M12 TS corpus build
(`scripts/build_ts_clean_corpus.py`), and BPE train/encode/pack via the cross-platform Rust
`gorgon-tokenize` CLI (`harness/crates/gorgon-tok`, `#468`/`#543`) — is integer/CPU work with **no CUDA path at all** (no
MLX either — BPE is CPU/integer work). Run these on an **A40/4090-class** pod, or a plain CPU pod;
an H100 there buys nothing and burns the most expensive hour on the menu.

The same rule picks the card for the dress rehearsal in the bring-up order below: steps 2–3 (toy
smoke gate, train-step bench) are deliberately cheap-card work before step 4 commits to the real
card — tier the pod to the step, not to the run.

Ordering only, no $/hr figures: **H200 > H100 SXM ≫ L40S/A40/4090 ≫ CPU**. Rates are an external market that
changes; re-price at rental time (the same discipline the reserve run's cost notes keep,
always re-checking live rates). For Gorgon `0.1.0` (`5.11B` total params), **Spot H100 SXM** is the
primary `$/TFLOP` winner for multi-GPU pretraining (`#573`, avoiding H200's ~35% higher `$/TFLOP`
when 80GB/GPU HBM is already sufficient with FSDP2+EP), while **L40S** is the cost-optimal tier for
SFT, DPO, evals, and `1×–2×` RLVR rollouts (`#574`, `#426`–`#436`).
[`reserve/path-b-run.md`](reserve/path-b-run.md)).

### Billing hygiene — stop is not terminate; the Startup Program

**Stop ≠ terminate.** A *stopped* RunPod pod still bills — its container disk is retained. The
state that must survive a pod is the **network volume** plus whatever was pushed to R2; neither
needs the pod alive. So the concrete mechanics of "no pod stands idle" (above): sync off, then
**terminate** — let the volume carry state to the next pod, not a stopped instance.

**Network volume storage bills independently of any pod**, for as long as the volume exists —
the other half of why the region pin above is effectively permanent: a wrong region pin costs
money until the volume is deleted, not just until the pod is stopped.

**RunPod Startup Program** offers eligible projects up to **≤1000 free H100-hours** — check
eligibility and apply *before* spending on the M12 large run (#223), the program's dominant GPU
cost. Terms are external and change; verify at application time, same as the external-rate
discipline above.

### Checkpoint cadence on interruptible pods

1. **Target: a committed checkpoint every 20–30 minutes.** Interruptible/spot capacity can vanish
   without warning; the exposure window between commits is the loss budget.
2. **The knob is a step count, not wall-clock.** `--ckpt-every` (`scripts/train.py:58`, CLI
   default **500**) sets `TrainConfig.ckpt_every` (`src/train/loop.py:38`, dataclass default
   **100** — the CLI default wins for `scripts/train.py`; the two must not be conflated), and the
   loop fires on `step % cfg.ckpt_every == 0` (`src/train/loop.py:120`). There is **no timer** —
   the operator must convert minutes to steps.
3. **The arithmetic:**

   ```
   ckpt_every ≈ target_minutes × 60 / measured_s_per_step
   ```

   Worked against the repo's only published baseline — **~99 s/step on an M1 Pro / MLX** run,
   batch 32 × grad_accum 4 × seq 1024 = 131,072 tok/step, fp16 (`scripts/bench_train_step.py`,
   #31/#30) — **not** a CUDA or H100 number: 20 min → `1200/99 ≈ 12` steps; 30 min →
   `1800/99 ≈ 18` steps. At that rate the shipped CLI default of 500 is **~13.7 hours of
   exposure** and must be lowered explicitly. Invert it: on a card fast enough to hit ~2 s/step,
   the same 20–30 min window is ~600–900 steps and 500 is already about right. The number is
   **per-pod and must be computed from a measurement**, never copied from this doc — measure with
   `scripts/bench_cuda_train_step.py` (step 3 of the bring-up order below) before setting the
   flag.
4. **Cost of the write.** Each commit rewrites the inactive slot in full — weights, optimizer
   state, and `resume_meta.json`, every file fsync'd, then the `LATEST` flip
   (`src/train/checkpoint.py:179-200`). Time one `store.save` on the pod and keep the interval a
   comfortable multiple of it; the repo has not measured this cost, so don't quote a number here.
5. **Where the checkpoint lands — and does not.** `store` roots at `<out>/resume`, on the pod's
   local disk / volume (`scripts/train.py:117-118`), and `on_checkpoint` calls only
   `store.save(...)` (`scripts/train.py:130-134`). **`scripts/train.py` does not push to R2.**
   Getting the checkpoint durable is an operator responsibility: a side loop calling
   `python -m src.data.r2_sync up <out>/resume s3://<bucket>/ckpt/<run>/`
   (`src/data/r2_sync.py`) — the correction to the R2-specifics checkpoint note above. The
   double-buffered layout makes a mid-sync copy safe to interpret: `LATEST` is the single commit
   point (`src/train/checkpoint.py:126-139`).

> **Status.** A checkpoint restores **model weights, optimizer state, step, and fp16 loss-scale
> state — and nothing else.** `resume_meta.json` holds exactly `{step, loss_scale_state}`
> (`src/train/checkpoint.py:189`), and resume reads back only those
> (`scripts/train.py:120-126`). **No dataloader/stream state is saved.** The data position is
> *re-derived* from `start_step * grad_accum` (`src/train/loop.py:95-96`) against the loader's
> epoch length (`src/train/loop.py:60-67`, `src/data/loader.py:46-48`).

The operational consequence is the whole point of the callout: the stream is reproduced **only if
every implicit input is byte-identical** across the kill —

- `--seed`
- `--batch-size`
- `--grad-accum`
- `seq_len` (from the config)
- the packed `train.bin` itself (its token count sets `n_chunks`, hence `len(train_loader)`)

Change any one of these — resize the batch to fit a different card, repack the corpus, resume
against a different split — and the resumed run silently reads a **different** data order,
re-reading seen data and corrupting epoch accounting. **Nothing detects this.** That is precisely
the gap [#216](https://github.com/travisgalloway/gorgon/issues/216) is open to close
("interruptible pods need explicit dataloader state saved alongside model/optimizer"); until it
lands, the invariance is an **operator discipline**, enforced by the checklist below.

One genuine positive, verified: the fast-forward itself is **free** —
`epoch(skip_batches=...)` slices the already-shuffled index (`src/data/loader.py:64-65`) without
reading any chunk, so a resume deep into the corpus costs no replay time.

### Shard dtype

Trainer shards pack as **uint16** when the vocab is `< 65536` (`src/data/pack.py:30-33`, #90),
with the dtype recorded in the `.meta.json` sidecar so the loader reads it back without parsing
during training (`pack.py:86`, `pack.py:94-99`). M12's own BPE is well under the ceiling, so M12
shards are uint16 — half the bytes to move and mmap per pull. Already implemented, and the Swift
packer emits the same layout (above); nothing to do here.

**GPU pod spec.** The card choice is driven by **precision**, not a blanket rule: the **1B
training** configs (`config/student-1b.yaml`, `config/1b.yaml`) are **bf16**, which needs an
**Ampere-or-newer** card (a T4/Turing has no bf16). The cheaper **smoke gate** (`config/toy.yaml`,
fp32) and **train-step bench** (`config/poc.yaml`, fp16) below run fine on a **T4/L4** — so a
T4/L4 is enough to dry-run the flow, and you only need Ampere+ for the actual bf16 run. Use a
RunPod **`-devel`** image so the build sees the preinstalled CUDA torch (e.g.
`runpod/pytorch:2.4.0-...-devel-ubuntu22.04` or the `2.8.0-...-cudnn-devel` image). Then:

```bash
# 1. Backend install (the [cuda] extra pulls torch; mlx is Mac-only).
#    For any GPU TRAINING/precompute run use [cuda-fast] (fused mamba-ssm Triton SSD scan +
#    causal-conv1d, #40) and [cuda-fla] (flash-linear-attention Triton kernels for GDN-2 +
#    optional Mamba-2 with native cu_seqlens doc boundaries, #531). Without them the mixers
#    fall back to pure PyTorch (much slower); the CUDA backend logs a RuntimeWarning at model
#    build if it's running on GPU without them, so you catch a missing install early.
pip install -e ".[dev,data,cuda-fast,cuda-fla]"
#    Check active kernel dispatch (opt out of FLA for A/B timing via GORGON_DISABLE_FLA=1|true|yes):
python -c "from src.model.cuda_backend import fast_path_status, fla_status; print('fast=', fast_path_status(), 'fla=', fla_status())"
#    [cuda] alone (no fused kernels) is fine only for CPU-parity tests / data-prep:
#    pip install -e ".[dev,data,cuda]"

# 2. CUDA smoke gate — prove the torch backend resumes bit-exactly through the
#    double-buffered CheckpointStore. Build a tiny toy split on the pod, then:
python scripts/smoke_test.py --backend cuda --data <toy-split>     # config/toy.yaml (dense)
#    Or exercise the CUDA MoE path (#214 — MoE is no longer MLX-only) the same way:
python scripts/smoke_test.py --backend cuda --config config/toy-moe.yaml --moe-impl gather \
    --data <toy-split>

# 3. Train-step bench — s/step, tokens/s, and PEAK GPU MEMORY for the real path,
#    BEFORE paying for big cards:
python scripts/bench_cuda_train_step.py --config config/poc.yaml --batch 32 --grad-accum 4

# 4. Pull the subset from R2 to the network volume, then train (checkpoints → R2):
python scripts/train.py --backend cuda --config config/<student-or-poc>.yaml \
    --data <local-volume-split> --out <run-dir> --total-tokens <N> --batch-size 32 --grad-accum 4
```

Bring the pod up **in that order** so a config or throughput problem surfaces *before* the long
run. The CUDA backend is done and was A40-verified **at M8** (the full suite was green on a rented
A40); the fused kernels auto-detect at runtime and degrade gracefully when absent. That run
predates the M12 MoE work — the CUDA MoE block, fp8 experts and the 8-bit optimizer have **not**
been exercised on that or any other GPU; see the manual-verification checklist below.

> **⚠️ Every OTHER pod recipe in this document is single-GPU, and that is a real ceiling, not an
> omission.** Multi-GPU sharding (FSDP2/ZeRO-2 + in-node expert parallel, **#271**) is now
> *built and gloo/CPU-provable* (`src/model/cuda_distributed.py`, `scripts/train_dist.py`,
> `tests/test_cuda_distributed.py`) — but **NCCL, real multi-GPU memory savings, and throughput
> are still unverified on any host this repo has touched**; see "Multi-GPU training pod" below
> for the checklist that closes that gap. Practically, until that checklist is run:
> - **#222** (small MoE, ~700M total) fits one card and is runnable on the single-GPU recipes
>   above today — it does not need #271 at all.
> - **#223** (Large A, ~700M-active/3.5B-total) does **not** fit one card. Model + optimizer
>   state alone exceeds one 80GB card before activations. Renting an H100 for #223 before running
>   the checklist below buys a pod that might not actually save the memory #271 claims.
>
> #272 (the `d_model` conflict) is **resolved** — Large A is now `d_model 768`, 56 layers,
> 3.88B total / 710M active, so one dense run (#200) seeds both rungs. #271's mechanism is now
> built; **its multi-GPU verification checklist below is still the gate on #223** — a green CI
> run alone (CPU-only everywhere in this repo's CI) is not sufficient evidence to schedule it.

### Multi-GPU training pod (#271)

The only pod role that needs real NCCL — everything else in this document runs on a single card
or no GPU at all. `scripts/train_dist.py` is the `torchrun` entry point; `docs/design/
13-code-model-moe.md` records the ZeRO-2-vs-3 and expert-parallel-degree decisions this recipe
implements.

```bash
# 1. Same backend install as the single-GPU recipe above ([cuda] or [cuda-fast]).

# 2. Multi-GPU gloo/CPU sanity check FIRST (cheap, catches config mistakes before NCCL):
#    the exact command tests/test_cuda_distributed.py's spawn-based tests exercise
#    piece-by-piece, run end-to-end here as the real torchrun launcher.
torchrun --standalone --nproc_per_node=2 scripts/train_dist.py \
    --config config/toy-moe-dist.yaml --ep-size 2 --total-steps 20 \
    --data <fresh toy split> --out runs/toy-moe-dist-check
#    Expect: [dist] world_size=2 dp_size=1 ep_size=2 ... then a normal training log, ending
#    in a committed checkpoint under runs/toy-moe-dist-check/resume.

# 3. Real multi-GPU run. --nproc_per_node = number of GPUs on the pod; --ep-size must divide
#    both --nproc_per_node and the config's n_experts (ParallelConfig raises loudly if not).
#    dp_size = nproc_per_node // ep_size is the FSDP2 replica count.
torchrun --standalone --nproc_per_node=<N> scripts/train_dist.py \
    --config config/poc-moe-large.yaml --ep-size <E> \
    --data <local-volume-split> --out <run-dir> --total-tokens <N>
```

**Manual verification (#271's CUDA-DEFERRED items — see `.claude/plans/issue-271.md`'s
Verification section for the full state table; none of this is CI-testable):**

- [ ] **NCCL path** — process-group init, `all_to_all_single` EP dispatch, and FSDP2 param
      sharding all succeed over real GPUs (not just gloo/CPU). The gloo-sim tests prove the
      COLLECTIVE ALGORITHM; they cannot prove NCCL itself works on this hardware/driver/NIC combo.
- [ ] **Actual memory savings** — peak per-GPU bytes at 1 GPU vs `--nproc_per_node=N`, at the
      Large A (#223) shape. This is the entire point of the issue; nothing on a CPU host measures
      it. Compare against the single-GPU OOM this checklist exists to fix.
- [ ] **Throughput / scaling efficiency** — s/step at N GPUs vs N x (s/step at 1 GPU), and
      whether the per-step host syncs (`bincount(...).tolist()` in `_moe_gather`/
      `_moe_gather_ep`) and the EP count `all_gather`/`all_to_all_single` round trips dominate.
- [ ] **`torch.compile` x FSDP2 x data-dependent all-to-all shapes** — graph breaks and
      recompile storms are a known risk (compiled regions + FSDP2 hooks + EP's per-step varying
      split sizes); not resolvable off a CPU host.
- [ ] **fp8 experts (#240) x expert parallel** — TE amax bookkeeping is per-process; EP adds a
      second unverified layer on top of fp8's own already-unverified status (see the fp8
      checklist above).
- [ ] **Bit-exact resume at a FIXED world size > 1 under NCCL** — the smoke gate's multi-GPU
      analogue; `tests/test_cuda_distributed.py`'s V8 proves the DCP reshard mechanism works on
      gloo/CPU, not that it is bit-exact under real NCCL collectives.
- [x] **The `fully_shard`-bypasses-`__call__` workaround resolved (#288)** — refactored block
      invocation to standard `forward()` protocol so `__call__` hooks fire automatically.
      FSDP2 unshard and reshard cycle per-layer properly under `grad_checkpoint: true`
      (verified in `tests/test_cuda_distributed.py` V6b with 2-rank gloo loss parity and
      DTensor reshard checks).

### Manual verification: 8-bit optimizer + fp8 experts (#214)

Both levers are real code paths, not stubs, but neither is CI-testable: `cuda-cpu` runs on CPU
torch with no `bitsandbytes`/`transformer-engine` installed at all, and `full-macos`/`portable`
have no CUDA. What CI DOES cover (`tests/test_cuda_8bit_optimizer.py`, `tests/test_cuda_fp8.py`):
config surface, `optimizer_sizing_key`, the `SystemExit`/`NotImplementedError` seam guards, and
the lazy-import guarantee (`tests/test_import_guard.py`'s `FORBIDDEN_ROOTS`). Everything below
needs real hardware and is a merge-adjacent checklist item, not a blocking gate.

**8-bit AdamW (`optimizer_8bit: true`, any Ampere+ card):**

```bash
pip install -e ".[dev,data,cuda-8bit]"     # bitsandbytes — CUDA-only wheels, no macOS build
python scripts/smoke_test.py --backend cuda --config config/toy-moe-8bit.yaml --data <toy-split>
```
- [ ] Model builds and trains without the `SystemExit`/`ImportError` path firing.
- [ ] `nvidia-smi`/`torch.cuda.max_memory_allocated()` shows a lower optimizer-state footprint
      than the same config with `optimizer_8bit: false` (the whole point of the lever).
- [ ] The resume-exactness phase of the smoke gate still passes — a bitsandbytes state-dict
      round trip through `CheckpointStore` must not silently drop or requantize state.
- [ ] Confirm the tied embedding's optimizer state actually stayed 32-bit: inspect
      `bnb.optim.GlobalOptimManager.get_instance().pid2config` for `id(model.embedding.weight)`,
      or diff its per-param memory footprint against a non-embedding AdamW8bit param of similar
      size.
- [ ] `muon` + `optimizer_8bit` stacked: confirm the memory savings are small relative to plain
      `adamw` + `optimizer_8bit` — Muon already owns the expert matrices and the embedding is
      forced to 32-bit either way, so this is a sanity check, not a real lever.

**fp8 MoE experts (`fp8_experts: true`, Hopper+/sm_90 only — H100, H200, etc.):**

```bash
pip install -e ".[dev,data,cuda-fp8]"      # transformer-engine — Hopper-only prebuilt wheels
pytest -q tests/test_cuda_fp8.py           # un-skips the two Hopper-gated acceptance tests here
python scripts/smoke_test.py --backend cuda --config config/toy-moe.yaml --moe-impl gather \
    --data <toy-split>   # then repeat with fp8_experts: true set in the config
```
- [x] `[cuda] fp8 MoE experts ACTIVE (Transformer Engine, Hopper+).` printed at model build
      (`_report_fp8_status_once`) — a silent bf16 fallback here is a throughput trap, not a
      correctness bug, so it is easy to miss without checking this line.
- [x] `tests/test_cuda_fp8.py::test_fp8_expert_forward_matches_bf16` and
      `::test_fp8_expert_checkpoint_backward_finite_grads` pass (both skip everywhere else).
- [x] A real training step under `grad_checkpoint: true` + `fp8_experts: true` runs several
      hundred steps without the fp8 amax history diverging into non-finite loss — the `te.
      checkpoint` vs plain-checkpoint distinction this PR wires in is exactly the failure mode
      a short smoke run would not catch (amax drift compounds over many steps).
- [x] `torch.compile` (`--compile` on `smoke_test.py`, or `torch_compile: true`) still graph-breaks
      cleanly around `te.Linear`/`te.checkpoint` rather than hard-erroring.

---

## MVP 50B–70B multi-GPU pretraining orchestration (#430)

Production MVP pretraining (`config/code-large-v2.yaml`, 50B–70B tokens) uses three coordinated
CLIs so provisioning, bounded-cache R2 shard streaming, and stability monitoring are validated
before spending cloud GPU hours:

1. **Validate topology, token budget, and generate launch commands (`scripts/mvp_pretrain.py plan`)**:

   ```bash
   python scripts/mvp_pretrain.py plan \
       --config config/code-large-v2.yaml \
       --template 4x-a100-sxm4 \
       --ep-size 4 \
       --total-tokens 60000000000 \
       --data-uri s3://gorgon-training/data/shards/ \
       --network-volume-id <vol-id> \
       --r2-ckpt-uri s3://gorgon-training/ckpt/mvp \
       --max-budget-usd 750
   ```

   This verifies `50B <= total_tokens <= 70B` (overrideable with `--allow-non-mvp-budget`),
   FSDP2 + Expert Parallelism divisibility (`ep_size` divides both `world_size` and
   `cfg.n_experts`), hybrid Muon+AdamW + `bf16` configuration, and prints projected wall-clock
   hours, estimated USD cost, and exact provisioning + `torchrun` commands (`--json` emits
   machine-readable output; invalid plans exit with code `2`).

2. **Provision a multi-GPU RunPod node (`scripts/cloud_pod.py`)**:

   Inspect available single- and multi-GPU templates (`l40s` for SFT/DPO/evals, `4x-a40`,
   `4x-a100-sxm4`, `8x-a100-sxm4`, `4x-h100-sxm`, `8x-h100-sxm`):

   ```bash
   python scripts/cloud_pod.py templates
   python scripts/cloud_pod.py launch \
       --template 4x-a100-sxm4 --gpu-count 4 \
       --network-volume-id <vol-id> \
       --name gorgon-mvp-pretrain --max-budget 750
   ```

   Multi-GPU launches (`gpu_count > 1`) automatically inject `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`
   (overrideable via environment) alongside R2 credentials, pass `gpuCount` (default from template
   or `RUNPOD_GPU_COUNT`) and optional `--network-volume-id` (or `RUNPOD_NETWORK_VOLUME_ID`) via
   structured GraphQL/REST variables, and record `gpu_count` and aggregate hourly cost in
   `LifecycleTracker`.

3. **Stream packed shards directly from R2 (`scripts/train_dist.py --stream-r2-shards`)**:

   ```bash
   torchrun --standalone --nproc_per_node=4 scripts/train_dist.py \
       --config config/code-large-v2.yaml \
       --data-uri s3://gorgon-training/data/shards/ \
       --stream-r2-shards --r2-cache-max-shards 2 --verify-manifest \
       --ep-size 4 --out runs/mvp-pretrain --total-tokens 60000000000 \
       --batch-size 4 --grad-accum 8 --base-lr 3e-4 \
       --lr-schedule wsd --decay-frac 0.2 --decay-shape cosine \
       --freeze-router-bias-at-decay --eval-every 0
   ```

   Instead of downloading 100–140 GB of shards upfront, `--stream-r2-shards` (requires
   `--data-uri`) reads `manifest.json` from `--data-uri`, partitions chunks deterministically
   across DP ranks, prefetches the next shard in a background thread, verifies per-shard SHA-256
   digests when `--verify-manifest` is passed, and evicts completed shards in LRU order to keep
   per-rank local disk usage bounded by `--r2-cache-max-shards` (default `2`, minimum `1`; cached
   under `--r2-cache-dir`, defaulting to `/tmp/gorgon-cache`, at `<r2-cache-dir>/rank_<rank>`).
   When `--data` is omitted, pass `--eval-every 0` (the CLI default); setting `--eval-every > 0`
   requires `--data` containing `val.bin` and otherwise fails fast at argument parsing.

4. **Monitor sustained throughput, BPB curve, gradient norms, and LFB stability (`scripts/mvp_pretrain.py monitor`)**:

   ```bash
   python scripts/mvp_pretrain.py monitor runs/mvp-pretrain/metrics.jsonl \
       --min-tps 250000 --warmup-steps 5 --strict
   ```

   Evaluates global `dp_size`-scaled `tokens_per_sec` (`--min-tps`, default `250000`), steady
   decreasing `val_bpb` / `train_bpb` / `loss` trajectory, finite bounded `grad_norm`
   (`--max-grad-norm`, default `20.0`), and Loss-Free Balancing stability (`moe_max_vio`,
   `moe_first_layer_max_vio` via `--max-moe-vio`, default `0.50`; `moe_util_var` via
   `--max-moe-util-var`, default `0.25`). Add `--json` for machine-readable output.

   **Exit codes:** `0` when all checks pass (or when `--strict` is omitted), `1` when `--strict`
   is set and any acceptance check fails, and `2` when `metrics.jsonl` is missing or contains
   malformed JSON.

---

## Durable R2 checkpoint sync and preemption recovery (#431)

Distributed MVP runs (`scripts/train_dist.py`) pair double-buffered local checkpoints
(`slot-a` / `slot-b` + `LATEST`) with asynchronous Cloudflare R2 mirroring, cooperative
preemption/budget guards, and live-slot weight streaming for downstream evaluation.

### 1. Default Slot-A/Slot-B R2 checkpoint sync (every 1,000 steps)

`scripts/mvp_pretrain.py plan` defaults to `--r2-ckpt-uri s3://gorgon-training/ckpt/mvp/`
(`DEFAULT_R2_CKPT_URI`) and `--ckpt-every 1000` (pass `--no-r2-ckpt-sync` to omit R2 sync from
the generated `torchrun` command).

```bash
# Plan with default 1,000-step R2 sync + budget/runtime ceilings:
python scripts/mvp_pretrain.py plan \
    --config config/code-large-v2.yaml --template 4x-a100-sxm4 --ep-size 4 \
    --total-tokens 60000000000 \
    --ckpt-every 1000 --r2-ckpt-uri s3://gorgon-training/ckpt/mvp/ \
    --max-budget-usd 750 --hourly-rate-usd 9.96 --max-runtime-hours 72
```

When `scripts/train_dist.py` runs with `--r2-ckpt-uri`:

- **Immutable R2 Checkpoint Commits & Single-Writer Fencing Lease (`#621`):** Enabled by default
  whenever `--r2-ckpt-uri` is set (`--immutable-r2-commits` / `--no-immutable-r2-commits`).
  - **Single-writer fencing lease (`src/ops/fleet/lease.py`):** Rank 0 acquires
    `<r2-ckpt-uri>/lease.json` (`owner_id`, `host_id`, `expires_at`, monotonic `fencing_token`,
    `--r2-owner-id`, `--r2-host-id`, `--r2-lease-ttl-seconds`, default `600s`, with S3 conditional
    `If-None-Match`/`If-Match` PUT preconditions), renews on each checkpoint, re-verifies
    immediately before flipping `COMMIT_LATEST` (rejecting partitioned/zombie hosts with stale
    tokens), and releases on clean exit by zeroing `expires_at` while preserving `fencing_token`
    monotonicity.
  - **Immutable commit prefixes & SHA-256 manifest (`src/data/r2_sync.py`):** Each checkpoint
    publishes to `<r2-ckpt-uri>/commit-<step:08d>-<fencing_token>/` with `data_cursor.json` and
    `commit_manifest.json` recording exact `size_bytes` and `sha256` for every required artifact
    (`*.distcp`, `.metadata`, `dcp_meta.json`, `data_cursor.json`, optional `weights.safetensors`)
    plus `(global_step, tokens_seen, global_tokens_per_step, data_cursor)`. `COMMIT_LATEST` is
    written strictly last only after every manifest object is verified in R2 and the active
    fencing token passes verification.
  - **Retention & milestone tags:** Retains the newest `--r2-retain-commits` (default `2`) verified
    commits plus any named milestone tags under `<r2-ckpt-uri>/tags/` (e.g.
    `--r2-milestone-tag 0.1.0-stable-27B`) and prunes older unpinned commit prefixes.
  - **Self-healing startup restore & isolated `SIGTERM` emergency saves:** On startup, rank 0
    verifies local `<resume_root>` against remote `COMMIT_LATEST` and `commit_manifest.json`
    SHA-256 checksums; on mismatch or absence, it wipes local resume state, pulls `COMMIT_LATEST`,
    and automatically falls back to the newest prior verified commit if verification fails (or
    falls back cleanly to legacy `DCP_LATEST` / flat bundles when `COMMIT_LATEST` is absent).
    `SIGTERM` emergency saves write into a fresh `.tmp-emergency-*` staging directory and promote
    atomically only on completion, never clobbering an existing valid local slot.
  - **Host-agnostic deterministic resume (`--global-tokens-per-step`):** Pins
    `global_tokens_per_step` in `commit_manifest.json` and automatically derives per-host
    `(batch_size, grad_accum)` when resuming on a different GPU / DP world size (e.g. `8x -> 4x`),
    adapting stream counters and the elastic shard cursor with zero duplicated or skipped tokens
    (and failing fast with `ValueError` if `global_tokens_per_step` is not divisible by
    `seq_len * dp_size`).
- **Legacy two-phase atomic upload (`--no-immutable-r2-commits`, `src/data/r2_sync.py`):**
  `BackgroundCheckpointSync` runs on a single daemon thread on rank 0, skips `.tmp-*` swap files,
  uploads all payload files first, and writes commit markers (`manifest.json`, `dcp_meta.json`,
  `LATEST`) last — with `LATEST` very last so a mid-sync failure never corrupts the previously
  committed slot.
- **Retry, backoff, and coalescing:** transient upload errors retry with exponential backoff
  (`--r2-sync-retries`, default `3`; `--r2-sync-backoff`, default `1.0` s), superseded requests
  coalesce to the newest snapshot, `FencingTokenError`/`LeaseConflictError` fail fast without
  retrying, and rank-0 sync failures propagate across all ranks before the next collective
  checkpoint barrier.

### 2. Spot preemption, budget/runtime guards, and remote heartbeats

`PreemptionGuard` (`src/train/preemption.py`) traps `SIGTERM`/`SIGINT` (lock-free signal capture)
and checks wall-clock/spend ceilings across all ranks via a distributed `MAX` all-reduce so every
rank stops on the exact same step, saves an emergency checkpoint, drains R2 sync, and writes a
terminal `preempted` (or `completed`) heartbeat:

```bash
torchrun --standalone --nproc_per_node=4 scripts/train_dist.py \
    --config config/code-large-v2.yaml \
    --data-uri s3://gorgon-training/data/shards/ --stream-r2-shards --verify-manifest \
    --ep-size 4 --out runs/mvp-pretrain --total-tokens 60000000000 \
    --ckpt-every 1000 --r2-ckpt-uri s3://gorgon-training/ckpt/mvp/ \
    --r2-sync-retries 3 --r2-sync-backoff 1.0 \
    --max-budget-usd 750 --hourly-rate-usd 9.96 --max-runtime-hours 72
```

- **Guard flags (`scripts/train_dist.py`):**
  - `--max-budget-usd <USD>` + `--hourly-rate-usd <USD/hr>` (positive rate required when budget cap is set).
  - `--max-runtime-hours <H>` or `--max-runtime-seconds <S>` (mutually exclusive).
  - `--r2-heartbeat-uri <uri>` mirrors `<out>/heartbeat.json` (including `r2_sync` upload/retry
    telemetry and spend) to R2 — defaults to `<r2-ckpt-uri>/heartbeat.json`; disable with
    `--no-r2-heartbeat`.
- **External RunPod lifecycle watch (`scripts/cloud_pod.py watch`):**

```bash
python scripts/cloud_pod.py watch <pod_id> \
    --heartbeat-uri s3://gorgon-training/ckpt/mvp/heartbeat.json \
    --max-budget 750 --max-runtime-hours 72 --idle-timeout 30 --auto-action terminate
```

`watch --heartbeat-uri` polls the remote `heartbeat.json` on each cycle and advances the pod's
`last_heartbeat` only on valid, strictly newer finite timestamps (missing, stale, or corrupt JSON
is ignored without regressing the tracker).

### 3. Downstream eval weight streaming and verification CLI

Downstream evaluation suites can verify or pull only the live slot's portable weights
(`weights.safetensors`, `weights.safetensors.config.json`, `resume_meta.json`) without downloading
the inactive slot or multi-GB DCP optimizer shards:

```bash
set -a; . ./.env; set +a

# Verify LATEST -> live slot, config sidecar, 100% finite tensors, and SHA-256 digests:
python -m src.data.r2_sync verify-ckpt s3://gorgon-training/ckpt/mvp/ --json

# Stream only the live slot's portable weights + sidecar to a local directory:
python -m src.data.r2_sync fetch-weights s3://gorgon-training/ckpt/mvp/ runs/eval-ckpt --json
```

`verify-ckpt` optionally accepts `--cache-dir <dir>` to retain the downloaded live slot locally;
both commands exit non-zero on missing/invalid `LATEST` slots, corrupted sidecars/tensors, or
non-finite (`NaN`/`Inf`) weights.

---

## MVP WSD cosine decay completion and weight consolidation (#432)

Once stable-phase pretraining approaches the final 20% of the 50B–70B token budget, three
coordinated CLIs close out the run: plan the cosine WSD decay phase, gate on completion metrics,
and consolidate/publish canonical baseline weights.

### 1. Plan the final 20% cosine WSD decay phase (`scripts/mvp_pretrain.py decay-plan`)

`decay-plan` validates WSD cosine decay invariants (`--lr-schedule wsd`, `--decay-shape cosine`,
`0.0 < --decay-frac <= 0.5`, and `--freeze-router-bias-at-decay` active — passing
`--no-freeze-router-bias` fails fast with exit code `2`) and emits both the `torchrun` decay
command and the paired `scripts/consolidate_checkpoint.py` command:

```bash
# Continue from a CheckpointStore / DCP directory (--resume-dir -> --resume):
python scripts/mvp_pretrain.py decay-plan \
    --config config/code-large-v2.yaml --template 4x-a100-sxm4 --ep-size 4 \
    --total-tokens 60000000000 --decay-frac 0.2 --decay-shape cosine \
    --resume-dir runs/mvp-pretrain/resume \
    --baseline-out runs/mvp-baseline \
    --publish-uri s3://gorgon-training/baselines/mvp/ \
    --verify-backends auto --max-val-ppl 12.0 --max-val-bpb 0.85

# Or branch a decay run from a portable stable-phase checkpoint (--init-weights -> --init):
python scripts/mvp_pretrain.py decay-plan \
    --config config/code-large-v2.yaml --template 4x-a100-sxm4 --ep-size 4 \
    --total-tokens 60000000000 --init-weights runs/mvp-stable/weights.safetensors \
    --baseline-out runs/mvp-baseline --json
```

`--resume-dir` and `--init-weights` are mutually exclusive (specifying both exits `2`). The
generated `torchrun` command always wires `--freeze-router-bias-at-decay` so MoE router bias
updates freeze cleanly during the decay phase, and the paired consolidation command pre-wires
`--metrics`, `--min-tokens`, `--require-completion`, and any `--max-val-ppl` / `--max-val-bpb` /
`--publish-uri` gates.

### 2. Verify 50B–70B completion, WSD decay, and validation targets (`scripts/mvp_pretrain.py verify-completion`)

Before consolidating or publishing a baseline, gate the completed `metrics.jsonl` trace:

```bash
python scripts/mvp_pretrain.py verify-completion runs/mvp-pretrain/metrics.jsonl \
    --min-tokens 50000000000 --max-tokens 70000000000 \
    --decay-frac 0.2 --min-lr-ratio 0.1 \
    --max-val-ppl 12.0 --max-val-bpb 0.85 --strict --json
```

- **Checks enforced:**
  - Completed `tokens` / `tokens_seen` within `[--min-tokens, --max-tokens]` (defaults `50B`–`70B`;
    pass `--max-tokens 0` to disable the upper bound) and optional `--expected-total-steps`.
  - Monotonic non-increasing learning rate inside the trailing `--decay-frac` window decaying to
    `peak_lr * --min-lr-ratio` (default `0.1`, within relative tolerance).
  - Final `val_perplexity` (or `exp(val_loss)`) `<= --max-val-ppl` and `val_bpb <= --max-val-bpb`,
    plus non-regressing overall and decay-window validation trends (disable trend check with
    `--no-require-val-improvement`).
  - Finite bounded `grad_norm` and LFB stability (`moe_max_vio`, `moe_first_layer_max_vio`,
    `moe_util_var`; skip with `--no-stability-checks`).
- **Exit codes:** `0` when all checks pass (or when `--strict` is omitted), `1` when `--strict` is
  set and any completion check fails, and `2` when `metrics.jsonl` is missing, contains malformed
  JSON, or receives invalid threshold arguments.

### 3. Consolidate, verify conformance, and publish to R2 (`scripts/consolidate_checkpoint.py`)

`scripts/consolidate_checkpoint.py` resolves a committed `CheckpointStore` root (`LATEST` ->
`slot-a` / `slot-b`), direct `.safetensors` file, or remote fsspec/R2 URI, stages weights in a
temporary directory, runs all conformance and backend checks **before** writing to `--out`, and
optionally publishes the verified directory to Cloudflare R2:

```bash
set -a; . ./.env; set +a

python scripts/consolidate_checkpoint.py \
    --source runs/mvp-pretrain/resume \
    --out runs/mvp-baseline \
    --metrics runs/mvp-pretrain/metrics.jsonl --require-completion \
    --min-tokens 50000000000 --max-tokens 70000000000 \
    --max-val-ppl 12.0 --max-val-bpb 0.85 \
    --verify-backends cuda,mlx \
    --swift-verify-cmd "swift/engine/.build/release/gorgon-parity --weights" \
    --publish-uri s3://gorgon-training/baselines/mvp/
```

- **Completion gate (`--metrics`, `--require-completion`):** evaluates `metrics.jsonl` before
  staging weights; with `--require-completion`, a failed gate aborts before writing `--out` or
  uploading to R2 (`--require-completion` requires `--metrics`).
- **Portable & Swift MLX conformance (above the seam):**
  - `verify_portable_conformance` rejects non-finite tensors, `BF16` safetensors headers,
    non-portable floating/integer dtypes (`float64`/`int32` in unquantized weights), tied-embedding
    / `lm_head.weight` mismatches, untransposed PyTorch `(out, 1, k)` depthwise `conv1d` tensors
    (requires MLX-canonical `(out, k, 1)` across Mamba-2, GDN-2, and Engram), invalid
    `moe_route_bias.{i}` layer/shape/dtype, `MambaConfig.num_parameters()` mismatches, and
    incomplete `.config.json` sidecars.
  - `verify_swift_mlx_contract` validates all 25 `GorgonEngine/Config.swift` `CodingKeys`,
    `DtRank`, `Config.swift::validate()`, and `Checkpoint.swift` layout/header rules. Without
    `--swift-verify-cmd`, the manifest explicitly records `"live_verification": "not_run"`
    (anti-BLIND); when `--swift-verify-cmd` is provided, the command is invoked with the staged
    `weights.safetensors` path appended and records `"live_verification": "passed"`.
- **Backend loadability (`--verify-backends`):** accepts `auto` (default — all locally importable
  backends), `none`, `cuda`, `mlx`, or `cuda,mlx`. Each selected backend runs strict
  `check_weight_keys`, `_load_portable`, and a finite forward-pass logits smoke check.
- **Provenance & manifest-last atomic R2 upload (`--publish-uri`):** writes canonical
  `weights.safetensors`, `weights.safetensors.config.json`, and `consolidation_manifest.json`
  (containing SHA-256 digests, `portable_conformance`, `swift_mlx_contract`, `verified_backends`,
  validated `dcp_meta.json` `distributed` provenance `{world_size, ep_size, step}` when present,
  and the `completion` report). `upload_dir` (`src/data/r2_sync.py`) uploads payload files first
  and `consolidation_manifest.json` last (among `_POINTER_FILENAMES`), so downstream consumers
  never see a manifest pointing at incomplete weights.

---

## Local-first Trackio experiment tracking and SkyPilot Managed Jobs spot failover (#534)

Gorgon supports two complementary operational workflows for multi-day cloud pretraining:

| Workflow | Entry point | Best for | Persistence |
|---|---|---|---|
| **Manual on-demand RunPod launcher** | [`scripts/cloud_pod.py`](../scripts/cloud_pod.py) | Single-provider on-demand pods, interactive SSH debugging, RunPod network volumes | RunPod volume + R2 checkpoint sync |
| **Optional SkyPilot Managed Jobs spot failover** | [`deploy/skypilot/gorgon-spot-pretrain.yaml`](../deploy/skypilot/gorgon-spot-pretrain.yaml) | Automated spot-GPU preemption recovery (`FAILOVER`) across hosts/regions | Fully stateless against Cloudflare R2 (`--stream-r2-shards`, `--r2-ckpt-uri`) |

`scripts/cloud_pod.py` remains fully supported for manual on-demand RunPod workflows; SkyPilot is strictly optional. By default (`RUNPOD_API_MODE=rest`, `#587`), `scripts/cloud_pod.py` talks to **RunPod REST API v2** (`https://api.runpod.io/v2`) using `POST /v2/pods` (with strict pre-flight validation, `args` command serialization, and server-side RFC 3339 UTC `stopAt` populated automatically from `--max-runtime-hours`), cursor-paginated `GET /v2/pods`, `GET /v2/pods/{id}`, `POST /v2/pods/{id}/action` (`start`/`stop`/`restart`/`terminate`), `DELETE /v2/pods/{id}`, and `GET /v2/catalog/gpus` for live pricing and stock queries (`prices` and `--check-stock` / `--fallback-templates`). Set `RUNPOD_API_MODE=graphql` or `RUNPOD_API_MODE=sdk` only if an explicit legacy fallback is needed.

### 1. Local-first Trackio SQLite/Parquet tracking (`--tracker trackio`)

Both `scripts/train_dist.py` and `scripts/train.py` default to `--tracker jsonl` (writing `<out>/metrics.jsonl`) and accept `--tracker trackio` to layer local-first SQLite/Parquet tracking (`src/train/logging.py::TrackioLogger`) alongside `metrics.jsonl` via `CompositeLogger`:

```bash
# Install optional Trackio / W&B logging extras (never pulls torch/mlx above the seam):
pip install -e ".[logging]"

# Enable Trackio alongside metrics.jsonl:
torchrun --standalone --nproc_per_node=4 scripts/train_dist.py \
    --config config/code-large-v2.yaml \
    --data-uri s3://gorgon-training/data/shards/ --stream-r2-shards --verify-manifest \
    --r2-ckpt-uri s3://gorgon-training/ckpt/mvp/ \
    --out /tmp/gorgon-spot-run --total-tokens 50000000000 \
    --tracker trackio --trackio-project gorgon-mvp --trackio-run-name mvp-spot-1
```

- **Rank-0 isolation & strict JSON normalization:** Only rank 0 opens `--trackio-db` (default `<out>/trackio_metrics.sqlite`, WAL mode) and initializes the lazy `trackio` adapter; non-zero ranks are silent no-ops. Non-finite floats (`NaN`, `Inf`, `-Inf`) and NumPy scalars are normalized to RFC 8259 `null` / Python primitives across `metrics.jsonl`, SQLite, Parquet, and optional `trackio` forwarding.
- **Preemption-safe R2 snapshots:** Inside `on_checkpoint` (before `BackgroundCheckpointSync.submit(resume_root)`), rank 0 freezes `<resume_root>/metrics_snapshot/metrics_snapshot.sqlite` using SQLite's online backup API (`sqlite3.Connection.backup()`) via an atomic `.tmp-*` swap file + `os.replace`, atomically exports `metrics_snapshot.parquet` (when `pyarrow` is installed, or `metrics_snapshot.jsonl` when `pyarrow` is absent) plus `metrics_snapshot_meta.json`, and removes stale alternate `.parquet`/`.jsonl` snapshot artifacts on mode changes or when Parquet export is disabled. The live WAL database is never copied directly into R2.
- **Resume continuity:** Restarting against an existing run directory (`start_step > 0`) opens both `metrics.jsonl` and `trackio_metrics.sqlite` in append mode so prior steps are preserved without truncation.

### 2. Optional SkyPilot Managed Jobs spot failover (`deploy/skypilot/gorgon-spot-pretrain.yaml`)

The checked-in SkyPilot recipe targets Gorgon `0.1.0` (`config/gorgon-0.1.0.yaml`, `30B` tokens,
pre-baked image `docker:ghcr.io/travisgalloway/gorgon-cuda:0.1.0`, `--r2-cache-dir /tmp/gorgon-cache`,
`--ckpt-every-minutes 15`, `--decay-frac 0.10 --decay-shape linear`, `GORGON_R2_CKPT_URI=s3://gorgon-training/ckpt/0.1.0/`,
`GORGON_TRACKIO_PROJECT=gorgon-0.1.0`, and an in-pod `EXIT`/`TERM`/`INT` trap flushing R2 +
calling `runpodctl remove pod "$RUNPOD_POD_ID"`). It runs statelessly against Cloudflare R2 using
bounded-cache shard streaming (`--stream-r2-shards`), elastic `(shard_idx, sample_offset, rng_state)`
shard-cursor persistence in `MicroBatchStream`, automatic startup checkpoint restore
(`--r2-ckpt-uri`), and rank-0 Trackio snapshotting:

```bash
# 0. Check live RunPod Community Cloud vs. Secure Cloud GPU pricing & stock (RunPod retired Spot pods;
#    Community Cloud via `scripts/cloud_pod.py launch --cloud-type COMMUNITY` is ~30-60% cheaper than Secure):
.venv/bin/python scripts/cloud_pod.py prices --filter H100 --gpu-count 8
.venv/bin/python scripts/cloud_pod.py prices --gpu-count 4 --cloud-type COMMUNITY --in-stock
# Or launch with automatic stock down-selection across ordered fallback templates:
#   .venv/bin/python scripts/cloud_pod.py launch --template 8x-h100-sxm \
#       --fallback-templates 8x-a100-sxm4,4x-a100-sxm4 --cloud-type COMMUNITY --name gorgon-010-stage1

# 1. Validate the SkyPilot YAML locally without provisioning GPUs (SkyPilot 0.15+: `sky launch --dryrun`):
sky launch --dryrun deploy/skypilot/gorgon-spot-pretrain.yaml

# 2. Load R2 / HF / RunPod credentials from your local .env (never hardcode secrets in YAML):
set -a; . ./.env; set +a

# 3. Launch a Managed Job with automatic FAILOVER recovery (defaults to `use_spot: false` on RunPod):
sky jobs launch -n gorgon-010-spot deploy/skypilot/gorgon-spot-pretrain.yaml \
    --env R2_ACCESS_KEY_ID \
    --env R2_SECRET_ACCESS_KEY \
    --env R2_ENDPOINT_URL_S3 \
    --env HF_TOKEN \
    --env RUNPOD_API_KEY

# Optional GPU/cloud overrides at launch time:
#   --gpus H100:8               (or H100:4; elastic 8x <-> 4x cursor resume across restarts)
#   --cloud any --use-spot      (enable multi-cloud spot failover on spot-capable clouds: AWS/GCP/Lambda)

# 4. Monitor logs, inspect managed job queue, or cancel:
sky jobs queue
sky jobs logs --name gorgon-010-spot
sky jobs cancel -n gorgon-010-spot
```

When a spot instance is preempted, `PreemptionGuard` traps `SIGTERM`, commits a final checkpoint slot + frozen `metrics_snapshot/`, and flushes `BackgroundCheckpointSync` to `--r2-ckpt-uri`. SkyPilot's `FAILOVER` controller provisions a fresh spot host and re-runs `scripts/train_dist.py` against the same `--r2-ckpt-uri` and `--data-uri`, restoring weights, optimizer state, and exact elastic shard cursor position (preserving `_pending_cursor` so consecutive/double checkpoints without intermediate batch consumption remain exact) with zero duplicated or skipped batches. The checked-in YAML's `torchrun` flags are also validated directly against `scripts/train_dist.py`'s CLI parser in `tests/test_logging.py`.

For the pre-Stage-3 Wave 2 CUDA MoE / SM90 FP8 / Fused-CE Go/No-Go gate (`#532`), use the companion H100 SXM SkyPilot benchmark recipe `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml` (dry-run: `sky launch --dryrun deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml`; runs `scripts/bench_cuda_moe_fp8.py --strict-gates`); see [`docs/benchmarks.md`](benchmarks.md#cuda-moe-sm90-fp8-fused-ce--wave-2-gono-go-gate-532) for gate thresholds and the `l40s` SFT/DPO profile.

---

## Resumable-job checklist

A rented pod is interruptible; everything above exists to make an interruption a non-event. Work
through these before/during/after a run — grouped cheapest-first, so a failure surfaces before the
dominant spend.

### A. Before renting

- [ ] RunPod Startup Program eligibility checked (up to ≤1000 free H100-hours).
- [ ] Region chosen by **H100 availability**, not R2 proximity; network volume created there
      (effectively permanent once created).
- [ ] Instance tier picked per stage — CPU-bound work (corpus/tokenizer) kept off H100.

### B. Pod bring-up

- [ ] `[cuda-fast]` installed and the fused kernels actually engaged (#40) — the CUDA backend
      warns at model build if they're missing.
- [ ] `s3fs` pinned to the same release as `fsspec` (above).
- [ ] `r2_sync down` verified working in-region.
- [ ] Toy CUDA smoke gate green: `scripts/smoke_test.py --backend cuda`.

### C. Cadence sizing

- [ ] `scripts/bench_cuda_train_step.py` run at the real shape; `s/step` and peak memory recorded.
- [ ] `--ckpt-every` computed for the 20–30 min target and **explicitly passed** (not left at the
      500 default).
- [ ] One `store.save` timed and confirmed small against the checkpoint interval.

### D. Resume invariance (until #216 lands)

- [ ] The exact `scripts/train.py` command line recorded verbatim alongside the run.
- [ ] `--seed` / `--batch-size` / `--grad-accum` / config `seq_len` / `--data` pinned and reused
      byte-identically on resume.
- [ ] A deliberate kill-and-resume rehearsed once, early in the run — confirm
      `[resume] from step N` (`scripts/train.py:127`) and a continuous `metrics.jsonl`.

### E. Durability + teardown

- [ ] Checkpoints synced to `s3://<bucket>/ckpt/<run>/` via `r2_sync up` (manual — not automatic).
- [ ] Final `weights.safetensors` materialized (`scripts/train.py:161`).
- [ ] Pod **terminated**, not stopped.
- [ ] Volume kept only if the next stage needs it — otherwise deleted (it bills independently).

---

## End-to-end intended flow (M10-era, reserve — #80/#81 never fully landed before the pivot)

This flow is specific to the (dropped) M10 distillation program; kept as reserve/history, not a
live target. For the concrete, command-by-command Path B execution of this flow (the full-scale
~1B distillation run — exact commands, pod sizing, R2 paths, cost, and the Path A gotchas), see
[`reserve/path-b-run.md`](reserve/path-b-run.md); for the completed ~205M `poc-qwen` run's pod
recipe + asset inventory, see [`reserve/runpod-poc-run.md`](reserve/runpod-poc-run.md). The steps
below are the generic shape.

1. **Local (Mac):** build + unit-test the data pipeline on a slice, the teacher loader, student
   init, distillation loss, and the manifest/sweep — all at toy scale.
2. **CPU pod:** build the frozen distillation corpus and SFT/RL sets to `poc-distill/` and
   `shared/` in R2.
3. **GPU pod (precompute):** run the teacher over the corpus → `poc-distill/teacher-outputs/`.
4. **GPU pod (sweep):** train the candidate student layouts against the frozen signal; checkpoint
   to `ckpt/`; pick the layout that wins on math/code **and** the local-hardware target.
5. **GPU pod (post-train):** instruct SFT → reasoning SFT → optional tool-use → GRPO on the
   chosen student (re-targets the M9 machinery).
6. **Local (Mac / MLX):** serve the winner and measure the headline metric (context length +
   tokens/sec vs a same-size Transformer).

---

## Wave 0 (`0.1.0`) Pre-Cloud Spot Operations (#576)

- **Pre-baked CUDA spot image (`deploy/docker/Dockerfile.gorgon-cuda`):** Builds on
  `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` and bundles `flash-linear-attention`,
  `torchao`, `s3fs`, `.[data,cuda-fast,logging]`, `runpodctl`, and the native Rust `gorgon-tok`
  binary (symlinked to `gorgon-tokenize`) for `< 90s` spot cold starts. Default tag is
  `ghcr.io/travisgalloway/gorgon-cuda:0.1.0` (overrideable via `GORGON_PREBAKED_IMAGE`):

  ```bash
  docker build -f deploy/docker/Dockerfile.gorgon-cuda -t ghcr.io/travisgalloway/gorgon-cuda:0.1.0 .
  ```

- **In-pod self-termination & idle watchdog (`scripts/cloud_pod.py launch --prebaked-image --wrap-command`):**
  Passing `--prebaked-image` selects `PREBAKED_SPOT_IMAGE`, and `--wrap-command "<cmd>"` wraps the
  workload with `build_self_terminating_command()` via `docker_args` (injecting `RUNPOD_API_KEY`):

  ```bash
  python scripts/cloud_pod.py launch \
      --template 4x-h100-sxm --prebaked-image \
      --r2-ckpt-uri s3://gorgon-training/ckpt/0.1.0/ \
      --idle-timeout 30 --max-budget 300 \
      --wrap-command "torchrun --standalone --nproc_per_node=4 scripts/train_dist.py --config config/gorgon-0.1.0.yaml --data-uri s3://gorgon-training/data/shards/ --stream-r2-shards --r2-cache-dir /tmp/gorgon-cache --verify-manifest --ep-size 4 --out /tmp/gorgon-spot-run --total-tokens 30000000000 --lr-schedule wsd --decay-frac 0.1 --decay-shape linear --freeze-router-bias-at-decay --ckpt-every-minutes 15 --r2-ckpt-uri s3://gorgon-training/ckpt/0.1.0/"
  ```

  The wrapper installs a POSIX `EXIT`/`TERM`/`INT` trap and an internal idle watchdog controlled by
  `--heartbeat-mode {file,process}` (default `file`, polling `/tmp/gorgon-spot-run/heartbeat.json`
  against `--idle-timeout` minutes, defaulting to `1800` s / 30 min in
  `build_self_terminating_command` when `--idle-timeout` is unset; pass `--heartbeat-mode process`
  for non-training data-pipeline offload jobs so the watchdog tracks child-process liveness via
  `kill -0` instead of requiring training `heartbeat.json` writes). On exit, preemption, or idle
  timeout it flushes pending checkpoints from `/tmp/gorgon-spot-run` to `--r2-ckpt-uri` via
  `src.data.r2_sync.sync_checkpoint_to_r2` and terminates the pod via
  `runpodctl pod delete "$RUNPOD_POD_ID"` / `runpodctl remove pod "$RUNPOD_POD_ID"` with a RunPod
  REST API v2 (`DELETE /v2/pods/{id}` + `GET /v2/pods/{id}` status verification) fallback, even if
  the initiating laptop sleeps or disconnects. Passing `--max-runtime-hours` on
  `scripts/cloud_pod.py launch` also sets RunPod's server-side `stopAt` auto-stop timestamp on
  `POST /v2/pods` as an additional billing safeguard.

- **Ephemeral `/tmp/gorgon-cache` R2 streaming & 15-min wall-clock checkpointing:**
  `scripts/train_dist.py --stream-r2-shards` defaults `--r2-cache-dir` to `/tmp/gorgon-cache`
  (per-rank `/tmp/gorgon-cache/rank_<rank>`, bounded by `--r2-cache-max-shards`, default `2`,
  zero region-locked network volumes). `scripts/mvp_pretrain.py plan` defaults
  `--r2-cache-dir /tmp/gorgon-cache` and `--ckpt-every-minutes 15.0`. Passing
  `--ckpt-every-minutes 15` to `scripts/train_dist.py` commits periodic atomic R2 checkpoints on a
  15-minute wall-clock cadence in addition to `--ckpt-every` step cadence and immediate `SIGTERM`
  flushes.

- **Elastic `8x <-> 4x` cursor resume:** On resume across changed DP world sizes (e.g. preempted
  `8x H100` resuming on `4x H100` or vice versa), `scripts/train_dist.py` calls
  `adapt_cursor_for_world_size()` on `R2ShardStreamLoader` / `PackedLoader` to remap rank-0's
  saved `(shard_idx, sample_offset, rng_state)` cursor onto the new `dp_size` with zero duplicated
  or skipped tokens.

- **Incremental `#569`/`#570` R2 delta staging, merge & RunPod offload:** Append new canonical
  `corpus_registry` sources (`stack-github-issues`, `finepdfs-edu`, `commitpackft`, `official-docs`,
  `official-docs-anneal`) and the 4 new `UPSTREAM_OFFICIAL_DOCS` repos (`nodejs-docs`,
  `nextjs-docs`, `docker-docs`, `llvm-docs`) into existing R2 stage manifests (`stage1-8k`,
  `stage2-32k`, `stage3-64k`) without re-packing existing `62.93B` baseline shards:

  ```bash
  set -a; . ./.env; set +a

  # Option A — Launch a self-terminating RunPod offload job with process-liveness heartbeat:
  python scripts/cloud_pod.py launch \
      --template a40 --prebaked-image --heartbeat-mode process \
      --idle-timeout 30 --max-budget 25 \
      --wrap-command "python3 scripts/build_corpus.py --stage base --stage-official-docs --only-doc-sources nodejs-docs,nextjs-docs,docker-docs,llvm-docs --pretokenize --tokenize-pack --only-sources stack-github-issues,finepdfs-edu,official-docs --official-docs-dir s3://gorgon-training/data/official-docs-delta-569 --fim-mode ast --seq-len 8192 --shard-prefix delta-569-stage1-part- --tokenizer s3://gorgon-training/tokenizer/tokenizer.json --out s3://gorgon-training/data/cleaned/base-delta-569 --shards-out /workspace/delta-569/shards/stage1-8k --delta-merge-target stage1-8k=s3://gorgon-training/data/shards/stage1-8k && python3 -m src.data.r2_shard_stream --verify-uri s3://gorgon-training/data/shards/stage1-8k --seq-len 8192 --max-cache-shards 2"

  # Or render the full 5-step pre-wrapped self-terminating bash script (stages 1/2/3 + verify):
  python -c 'from scripts.cloud_pod import build_delta_569_offload_command; print(build_delta_569_offload_command())' > /tmp/delta_569_offload.sh

  # Option B — Run the stages directly on a CPU/data pod (or use --stage-official-docs on build_corpus.py):
  python -m src.data.official_docs_stager \
      --out s3://gorgon-training/data/official-docs-delta-569 \
      --only-doc-sources nodejs-docs,nextjs-docs,docker-docs,llvm-docs

  python scripts/build_corpus.py \
      --stage base --pretokenize --tokenize-pack \
      --only-sources stack-github-issues,finepdfs-edu,official-docs \
      --official-docs-dir s3://gorgon-training/data/official-docs-delta-569 \
      --fim-mode ast --seq-len 8192 --shard-prefix delta-569-stage1-part- \
      --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
      --out s3://gorgon-training/data/cleaned/base-delta-569 \
      --shards-out /workspace/delta-569/shards/stage1-8k \
      --delta-merge-target stage1-8k=s3://gorgon-training/data/shards/stage1-8k

  python scripts/build_corpus.py \
      --stage anneal --pretokenize --tokenize-pack \
      --only-sources commitpackft,official-docs-anneal \
      --official-docs-dir s3://gorgon-training/data/official-docs-delta-569 \
      --fim-mode ast --seq-len 32768 --shard-prefix delta-569-stage2-part- \
      --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
      --out s3://gorgon-training/data/cleaned/anneal-delta-569 \
      --shards-out /workspace/delta-569/shards/stage2-32k \
      --delta-merge-target stage2-32k=s3://gorgon-training/data/shards/stage2-32k

  python scripts/build_corpus.py \
      --stage anneal --tokenize-pack \
      --from-cleaned s3://gorgon-training/data/cleaned/anneal-delta-569 \
      --only-sources commitpackft,official-docs-anneal \
      --fim-mode ast --seq-len 65536 --shard-prefix delta-569-stage3-part- \
      --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
      --out /workspace/delta-569/stage3-64k \
      --shards-out /workspace/delta-569/shards/stage3-64k \
      --delta-merge-target stage3-64k=s3://gorgon-training/data/shards/stage3-64k

  # Bounded-cache streaming smoke verification across all 3 merged stage manifests:
  python -m src.data.r2_shard_stream --verify-uri s3://gorgon-training/data/shards/stage1-8k --seq-len 8192 --max-cache-shards 2
  python -m src.data.r2_shard_stream --verify-uri s3://gorgon-training/data/shards/stage2-32k --seq-len 32768 --max-cache-shards 2
  python -m src.data.r2_shard_stream --verify-uri s3://gorgon-training/data/shards/stage3-64k --seq-len 65536 --max-cache-shards 2
  ```

  `build_delta_569_offload_command()` in [`scripts/cloud_pod.py`](../scripts/cloud_pod.py) emits the
  complete self-terminating bash script (`heartbeat_mode="process"`, `verify_terminated=True`) for
  all five steps above. Notice that `build_delta_569_offload_command()` already wraps its output
  with `build_self_terminating_command()`; when invoking `scripts/cloud_pod.py launch --wrap-command`
  with custom inner commands, pass `--heartbeat-mode process` directly so the pod watchdog monitors
  child-process liveness without requiring a training `heartbeat.json`. Repeatable
  `--delta-merge-target <stage>=<uri>` (and single-target `--delta-merge-uri` +
  `--delta-stage-name`) also accepts optional `--stage-token-cap` and `--source-priority` JSON
  overrides.

- **Incremental `#571` post-training SFT & DPO delta-569 R2 materialization & RunPod offload:**
  Materialize, `#498` canary-decontaminate, `uint16`-tokenize with the frozen `49,152`-vocab M12
  tokenizer on R2, publish atomically (payload `.jsonl` files before `tokenized/manifest.json` and
  root `manifest.json` strictly last), and smoke-verify clean-license SFT (`oasst2`, `aya_dataset`,
  `taco_sft`) and DPO (`oasst2`, `helpsteer2`; `Anthropic/hh-rlhf` hard-excluded) corpora at
  `s3://gorgon-training/data/{sft,dpo}/delta-569/`:

  ```bash
  set -a; . ./.env; set +a

  # Option A — Launch a self-terminating RunPod offload job with process-liveness heartbeat:
  python scripts/cloud_pod.py launch \
      --template a40 --prebaked-image --heartbeat-mode process \
      --idle-timeout 30 --max-budget 25 \
      --wrap-command "python3 -m src.data.posttrain_delta --sft-sources oasst2 aya_dataset taco_sft --dpo-sources oasst2 helpsteer2 --tokenizer m12 --tokenizer-uri s3://gorgon-training/tokenizer/tokenizer.json --seq-len 8192 --max-seq-len 8192 --sft-out s3://gorgon-training/data/sft/delta-569 --dpo-out s3://gorgon-training/data/dpo/delta-569 --verify"

  # Or render the pre-wrapped self-terminating bash script directly:
  python -c 'from scripts.cloud_pod import build_sft_dpo_delta_569_offload_command; print(build_sft_dpo_delta_569_offload_command())' > /tmp/sft_dpo_delta_569_offload.sh

  # Option B — Run directly on a pod or smoke-verify already-published R2 URIs:
  python -m src.data.posttrain_delta \
      --sft-sources oasst2 aya_dataset taco_sft \
      --dpo-sources oasst2 helpsteer2 \
      --tokenizer m12 \
      --tokenizer-uri s3://gorgon-training/tokenizer/tokenizer.json \
      --seq-len 8192 --max-seq-len 8192 \
      --sft-out s3://gorgon-training/data/sft/delta-569 \
      --dpo-out s3://gorgon-training/data/dpo/delta-569 \
      --verify

  python -m src.data.posttrain_delta \
      --sft-out s3://gorgon-training/data/sft/delta-569 \
      --dpo-out s3://gorgon-training/data/dpo/delta-569 \
      --expected-vocab-size 49152 \
      --verify-only
  ```

  `build_sft_dpo_delta_569_offload_command()` in [`scripts/cloud_pod.py`](../scripts/cloud_pod.py)
  already wraps the materialization + `--verify` command in `build_self_terminating_command(...,
  heartbeat_mode="process", idle_timeout_seconds=1800, max_runtime_seconds=21600,
  verify_terminated=True)`. Use `--skip-sft` or `--skip-dpo` on `src.data.posttrain_delta` when
  materializing or verifying only one split.

- **Expanded `#569`/`#572` RLVR `0.1.0-569` prompt-set materialization, sandbox pre-flight & RunPod offload:**
  Materialize clean-license RLVR prompt sets (`swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`,
  multilingual procedural `swe_smith_env`, `commit0`, `ultraterminal`), decontaminate against all
  five held-out Stage 6 eval benchmark families (`Multi-SWE-bench`, `SWE-bench Verified/Lite`,
  `SkillsBench`, `MCP-Atlas`, `MCP-Universe`), execute stratified Docker/Podman sandbox pre-flight
  (image inspect, `#488` `:ro` `/tests` tamper probe, repeated-run flake quarantine via
  `src/runtime/sandbox_preflight.py`), publish atomically (payloads before `manifest.json` strictly
  last) to `s3://gorgon-training/data/rlvr/0.1.0-569/`, and verify:

  ```bash
  set -a; . ./.env; set +a

  # Option A — Launch a self-terminating RunPod offload job with process-liveness heartbeat:
  python scripts/cloud_pod.py launch \
      --template a40 --prebaked-image --heartbeat-mode process \
      --idle-timeout 30 --max-budget 25 \
      --wrap-command "python3 -m src.data.rlvr_569 --sources swe_rebench_v2 multi_swe_rl swe_gym_env swe_smith_env commit0 ultraterminal --swe-smith-langs python typescript rust --out s3://gorgon-training/data/rlvr/0.1.0-569 --preflight-engine docker --preflight-sample-per-stratum 5 --preflight-repeats 2 --preflight-timeout-s 60 --verify"

  # Or render the pre-wrapped self-terminating bash script directly:
  python -c 'from scripts.cloud_pod import build_rlvr_569_offload_command; print(build_rlvr_569_offload_command())' > /tmp/rlvr_569_offload.sh

  # Option B — Run directly on a Docker/Podman-enabled pod or verify an already-published R2 URI:
  python -m src.data.rlvr_569 \
      --sources swe_rebench_v2 multi_swe_rl swe_gym_env swe_smith_env commit0 ultraterminal \
      --swe-smith-langs python typescript rust \
      --out s3://gorgon-training/data/rlvr/0.1.0-569 \
      --preflight-engine docker \
      --preflight-sample-per-stratum 5 \
      --preflight-repeats 2 \
      --preflight-timeout-s 60 \
      --verify

  python -m src.data.rlvr_569 \
      --out s3://gorgon-training/data/rlvr/0.1.0-569 \
      --verify-only
  ```

  `build_rlvr_569_offload_command()` in [`scripts/cloud_pod.py`](../scripts/cloud_pod.py) already
  wraps the materialization + stratified pre-flight + `--verify` command in
  `build_self_terminating_command(..., heartbeat_mode="process", idle_timeout_seconds=1800,
  max_runtime_seconds=21600, verify_terminated=True)`. Pass `--eval-blocklist <path.json|jsonl>`
  for an external Stage 6 eval blocklist, `--pull-missing-images` to pull absent container images
  once during pre-flight, or `--skip-preflight` on non-Docker hosts (recorded explicitly in
  `manifest.json`).

- **Stage 4 RLVR `gorgon-serve` rollout offload (`#608`):**
  Offload Stage 4 `GSPO`/`R3` grouped rollout generation (`B = G` from a single `B = 1` prompt
  prefill) to a local `gorgon-serve --rlvr-only` daemon over Unix domain socket or loopback HTTP.
  On colocated `1×–2×` GPU spot pods, pass `--rollout-colocated-sleep` so `gorgon-serve` drops
  weights during PyTorch backward updates (`/v1/admin/sleep`) and reloads them before the next
  rollout (`/v1/admin/wake`):

  ```bash
  # 1. Start the RLVR rollout daemon (CUDA feature enabled on GPU pods):
  gorgon-serve --rlvr-only --device cuda --unix-socket /tmp/gorgon-serve.sock

  # 2. Launch Stage 4 RLVR pointed at the rollout server:
  python scripts/rlvr.py \
      --config config/code-large-v2.yaml --backend cuda \
      --init runs/mvp_sft/weights.safetensors --problems data/rlvr/problems.jsonl \
      --out runs/mvp_rlvr --use-gspo --use-r3 \
      --rollout-server unix:///tmp/gorgon-serve.sock \
      --rollout-colocated-sleep
  ```

  `--rollout-weight-dir` defaults to `/dev/shm/gorgon-policy-sync` when `/dev/shm` has `>= 25 GiB`
  free (sized for two `5.11B` `bf16` snapshots) and falls back cleanly to `<tempdir>/gorgon-policy-sync`
  on ephemeral NVMe when `/dev/shm` is smaller. Omitting `--rollout-server` preserves the default
  in-process Python rollout generator with zero behavioral change.

- **Rust R2 checkpoint & shard I/O accelerator (`extensions/gorgon-io/`, `#609`):**
  Build and install the standalone `abi3-py310` wheel (isolated outside `harness/` so
  `harness/Cargo.toml` keeps `unsafe_code = "forbid"`) in spot Docker images or local venvs:

  ```bash
  # Build a release abi3-py310 wheel (or install directly into the active venv):
  (cd extensions/gorgon-io && maturin build --release)
  (cd extensions/gorgon-io && maturin develop --release)
  ```

  When `gorgon_io` is installed, `src/data/r2_sync.py` (`upload_dir`, `download_dir`,
  `download_dir_if_exists`) and `src/data/r2_shard_stream.py` (`R2ShardStreamLoader`)
  automatically accelerate `s3://` transfers using concurrent multipart uploads (`16 MiB`
  threshold/chunk, `8` concurrent workers by default), strict `#440` sequential pointer-last
  publication (`LATEST` always last, optional `active_slot_only=True`), split `R2_*` vs `AWS_*`
  credential isolation (`region = "auto"`), parallel `16 MiB` HTTP range-GET shard prefetching
  with single-pass SHA-256 verification, and `memmap2` zero-copy NumPy batching. Set
  `GORGON_DISABLE_RUST_IO=1` at any time to revert to the pure-Python `fsspec` path; non-`s3://`
  URIs (`file://`, `memory://`, local paths) always use `fsspec`.

