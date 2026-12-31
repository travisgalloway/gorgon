# Usage guide

End-to-end commands for the Mamba-2 Hybrid POC: **install → data → train/distil →
serve/chat → eval**. For *why* the project is built this way, see
[`design/`](design/README.md); for running this pipeline on cloud storage + rented GPUs
(R2 + RunPod), see [`infrastructure.md`](infrastructure.md).

> **Status note (2026-07-19).** The **live program is M12** — a from-scratch TypeScript-first
> Mamba-2 hybrid **MoE** code model ([issue #198](https://github.com/travisgalloway/gorgon/issues/198),
> design: [`design/13-code-model-moe.md`](design/13-code-model-moe.md)). For the active M12
> operational runbook across POC (~100M Mac, ~1B CUDA) and MVP (~4B CUDA) runs with Native FP16/BF16
> and Mixed Precision W4 + KV8, see [`runbooks/e2e-training-eval-serving.md`](runbooks/e2e-training-eval-serving.md).
> The M10 distillation program (issue #65) was **dropped 2026-07-19**; its design record moved to
> [`reserve/10-distillation.md`](reserve/10-distillation.md). M12's own commands (own-BPE
> tokenizer #191, Essential-Web + Stack-v2 corpus #193, MoE training) land as that work is built
> out. The two paths below remain accurate for what they cover; the distillation path is now
> **reserve**, not active.

The project has **two training paths** (see the status note above for which is active):

- **Distillation (reserve)** — build a compact **~1B** Mamba-2 hybrid student from a
  larger frozen teacher (Qwen3 tokenizer → uint32 packing). The building blocks exist; the
  end-to-end run harness was never fully wired up before the program was dropped.
- **From-scratch pretrain (validated foundation / production reserve)** — train a ~100M POC
  from scratch (OLMo tokenizer → uint16). Complete and exercised by the smoke gate.

Everything here runs on **Apple Silicon via MLX**; the same portable code runs on the
**CUDA** backend (`pip install -e ".[dev,data,cuda]"`). Commands use the project venv
(`.venv/bin/python`); from a fresh shell substitute `python` once the venv is activated. All
paths are relative to the repo root.

---

## 1. Install

```bash
# Apple Silicon (full backend — required for training/serving/eval on a Mac):
pip install -e ".[dev,data,mlx]"     # the mlx extra installs only on Apple Silicon

# Linux / CUDA host (training backend; also runs CPU-only for conformance on a Mac):
pip install -e ".[dev,data,cuda]"                 # base CUDA backend (pure-PyTorch)
pip install -e ".[dev,data,cuda-fast]"            # + mamba-ssm Triton scan + causal-conv1d fast paths
pip install -e ".[dev,data,cuda-fast,cuda-fla]"   # + flash-linear-attention (FLA) Triton kernels (GDN-2 & Mamba-2)
pip install -e ".[dev,data,cuda-torchao]"         # + torchao Hopper SM90 FP8 training (#532, separate from cuda-fp8)

# Verify active CUDA kernel dispatch (FLA auto-enables on GPU; disable with GORGON_DISABLE_FLA=1|true|yes):
.venv/bin/python -c "from src.model.cuda_backend import fast_path_status, fla_status; print('fast=', fast_path_status(), 'fla=', fla_status())"

# Optional, for the Tier-2 benchmark harness:
pip install -e ".[eval]"             # pulls lm-eval (and transitively torch)

# Optional, for local-first Trackio experiment tracking (#534; no torch/mlx):
pip install -e ".[logging]"
```

Tokenizers auto-download from the HF Hub on first use (cached under `~/.cache/huggingface`,
needs network once):

- **OLMo** (`allenai/OLMo-7B-hf`, vocab 50,280 < 65,536) → **uint16** packing — the
  from-scratch POC path.
- **Qwen3** (vocab ~151,669 ≥ 65,536) → **uint32** packing — the (reserve) distillation path,
  fixed by the conversion teacher (`Qwen/Qwen3-4B-Thinking-2507`).

Run the tests to confirm the install (on Linux the MLX-only tests skip, not fail):

```bash
.venv/bin/python -m pytest -q -rs
```

---

## 2. Build a corpus

### 2a. Distillation corpus (reserve — removed from the tree, #189)

The M10 distillation corpus builder (`src/data/distill_corpus.py`) and its multi-domain source
loaders were **removed** with the distillation program (#189); the design record is preserved in
[`docs/reserve/10-distillation.md`](../docs/reserve/10-distillation.md) and the code is recoverable
from git history. The **three-class storage layout** (`poc-distill/` · `shared/` ·
`reserve-pretrain/`) it used still lives in [`src/data/storage.py`](../src/data/storage.py) and
doubles as the R2 prefix scheme (see [`infrastructure.md`](infrastructure.md)). For reasoning
traces that must not straddle a sequence boundary, [`src/data/shard.py`](../src/data/shard.py)'s
`pack_atomic` mode bin-packs each document whole (#96).

### 2b. From-scratch corpus (secondary — OLMo, uint16)

The classic pipeline is **one document per line → tokenize (uint16) → pack → split**. Three
sources via `--source`; mix them by concatenating the text files.

```bash
# English Wikipedia (clean encyclopedic prose) — the bulk of the corpus
.venv/bin/python -m src.data.download --source wikipedia --out data/raw/wiki.txt --max-docs 420000

# Instruction pairs (Dolly-15k), oversampled so the chat format is learned
.venv/bin/python -m src.data.download --source instruct --out data/raw/instruct.txt --repeat 4

# Concatenate INSTRUCT FIRST so the token cap / val split only ever trims Wikipedia
cat data/raw/instruct.txt data/raw/wiki.txt > data/raw/corpus.txt

# Tokenize + pack (OLMo tokenizer, EOS per line), capped near a target token count
.venv/bin/python -m src.data.tokenize --in data/raw/corpus.txt --out data/packed.bin --max-tokens 110000000

# Split off a held-out validation shard (disjoint tail)
.venv/bin/python -m src.data.split --packed data/packed.bin --out data/split --val-tokens 5000000
```

This yields `data/split/{train.bin,val.bin}` (+ `.meta.json` sidecars recording the dtype).
`--source fineweb` (FineWeb-Edu web text) is also available; `--dummy` produces synthetic
offline text for pipeline smoke tests. The dtype is **vocab-driven**: vocab < 65,536 → uint16,
otherwise uint32 (`packing_dtype_for` in [`src/data/pack.py`](../src/data/pack.py)).

> **Tip — sizing:** ~257 OLMo tokens/Wikipedia article, so ~420k docs ≈ ~108M tokens. Pick
> `--max-docs` and `--max-tokens` for your token budget. At ~99 s/step the M1 Pro does
> ~114M tokens/day, so a ~100M-token run is ~1 day.

### 2c. M12 code corpus & AST-FIM packing (`scripts/build_corpus.py`)

For M12 pretraining corpora, [`scripts/build_corpus.py`](../scripts/build_corpus.py) cleans/dedups in Python and invokes Rust `gorgon-tokenize pack` with the 49,152-vocab HuggingFace `tokenizer.json` (`data/tokenizer/tokenizer.json` or `--tokenizer <path>`). It supports `--fim-mode ast` with `--ast-node-rate` (default `0.70`, alongside `psm`/`spm`/`joint`) for Tree-sitter AST-boundary FIM masking, and **fails fast** if `gorgon-tokenize` or a 49,152-vocab `tokenizer.json` is missing (no legacy `vocab-32768.json` or parity-fixture auto-train fallback):

```bash
# Pack partitioned cleaned shards with bounded streaming AST-FIM and atomic manifest-last R2 upload (#544):
.venv/bin/python scripts/build_corpus.py \
    --tokenize-pack --from-cleaned s3://gorgon-training/stage-a/cleaned \
    --out data/m12-corpus --shards-out s3://gorgon-training/stage-a/shards \
    --tokenizer data/tokenizer/tokenizer.json \
    --fim-mode ast --fim-rate 0.5 --ast-node-rate 0.70 --fim-seed 42 \
    --pack-chunk-docs 50000 --pack-chunk-bytes 268435456

# Compose --stage {base,anneal,both} with --extract-raw / --pretokenize / --tokenize-pack
# (requires --official-docs-dir <path_or_uri> OR --skip-official-docs; supports --output-format {jsonl.gz,parquet}):
.venv-dt/bin/python scripts/build_corpus.py \
    --stage base --extract-raw --pretokenize --tokenize-pack \
    --official-docs-dir s3://gorgon-training/official-docs-snapshots \
    --output-format jsonl.gz --tasks 64 --workers 16 \
    --quality --license-filter --scrub --decontam --dedup \
    --fim-mode ast --ast-node-rate 0.70 \
    --out s3://gorgon-training/stage-a

# Or omit upstream/official-docs explicitly (renormalizes remaining blend weights to 1.0 in manifest.json):
.venv-dt/bin/python scripts/build_corpus.py \
    --stage anneal --extract-raw --skip-official-docs \
    --output-format parquet --tasks 32 --out s3://gorgon-training/stage-b/raw

# Or clean + pack in one pass (--pack):
.venv/bin/python scripts/build_corpus.py \
    --source jsonl --from-jsonl data/raw/code.jsonl \
    --out data/m12-corpus --pack \
    --tokenizer data/tokenizer/tokenizer.json \
    --fim-mode ast --fim-rate 0.5 --ast-node-rate 0.70 --fim-seed 42
```

**Stage & streaming packing invariants (`#544`):**

- **Stage composition & default-on hygiene:** `--stage {base,anneal,both}` composes with
  `--extract-raw`, `--pretokenize`, and `--tokenize-pack`. Under `--stage` and `--pretokenize`,
  hygiene filters default **on** (`--[no-]quality`, `--[no-]license-filter`,
  `--[no-]drop-minified`, `--[no-]drop-autogen`, `--[no-]scrub`), alongside default-on `#498`
  canary decontamination (`decontamination.zero_overlap_verified` in `manifest.json`).
- **Explicit official-docs handling:** `--stage` requires either
  `--official-docs-dir <path_or_uri>` (staged local/R2 `upstream/official-docs` snapshots) or
  `--skip-official-docs` (omits official docs and renormalizes remaining blend weights to `1.0`);
  passing neither fails fast.
- **Partitioned output & bounded streaming packing:** `--extract-raw` and `--pretokenize` write
  partitioned `--output-format {jsonl.gz,parquet}` shards (default `jsonl.gz`). `--tokenize-pack`
  streams partitions in bounded chunks (`--pack-chunk-docs` default `50000`, `--pack-chunk-bytes`
  default `268435456` / 256 MiB), applies chunk-invariant AST-FIM + Rust `gorgon-tokenize pack`,
  emits aligned uint8 `.domains` sidecars alongside `.bin`/`.bounds`, records per-shard `sha256`
  and `bytes` in `manifest.json`, and uploads shards to R2 atomically with `manifest.json` written
  strictly last.
- **Incremental `--only-sources`, official-docs staging & atomic R2 delta merges (`#569`/`#570`/`#576`):**
  Stage new `UPSTREAM_OFFICIAL_DOCS` repos, pack only incremental `corpus_registry` sources with a
  collision-free `--shard-prefix`, atomically merge into one or more existing R2/local stage
  manifests via `--delta-merge-target <stage>=<uri>` (or `--delta-merge-uri` + `--delta-stage-name`),
  and smoke-verify the merged `.bin`/`.bounds`/`.domains` sidecars with bounded-cache streaming:

```bash
# 1. Stage new UPSTREAM_OFFICIAL_DOCS snapshots into .jsonl.gz + manifest.json
#    (supports --local-mirror <doc_source>=<path> and --max-files-per-source N;
#    or pass --stage-official-docs --only-doc-sources ... directly to scripts/build_corpus.py):
.venv/bin/python -m src.data.official_docs_stager \
    --out s3://gorgon-training/data/official-docs-delta-569 \
    --only-doc-sources nodejs-docs,nextjs-docs,docker-docs,llvm-docs

# 2. Pack incremental Stage A sources with collision-free --shard-prefix & merge into stage1-8k:
.venv-dt/bin/python scripts/build_corpus.py \
    --stage base --pretokenize --tokenize-pack \
    --only-sources stack-github-issues,finepdfs-edu,official-docs \
    --official-docs-dir s3://gorgon-training/data/official-docs-delta-569 \
    --fim-mode ast --seq-len 8192 --shard-prefix delta-569-stage1-part- \
    --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
    --out s3://gorgon-training/data/cleaned/base-delta-569 \
    --shards-out data/delta-569/shards/stage1-8k \
    --delta-merge-target stage1-8k=s3://gorgon-training/data/shards/stage1-8k

# 3. Pack incremental Stage B sources (32k -> stage2-32k, then reuse cleaned text for 64k -> stage3-64k):
.venv-dt/bin/python scripts/build_corpus.py \
    --stage anneal --pretokenize --tokenize-pack \
    --only-sources commitpackft,official-docs-anneal \
    --official-docs-dir s3://gorgon-training/data/official-docs-delta-569 \
    --fim-mode ast --seq-len 32768 --shard-prefix delta-569-stage2-part- \
    --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
    --out s3://gorgon-training/data/cleaned/anneal-delta-569 \
    --shards-out data/delta-569/shards/stage2-32k \
    --delta-merge-target stage2-32k=s3://gorgon-training/data/shards/stage2-32k

.venv-dt/bin/python scripts/build_corpus.py \
    --stage anneal --tokenize-pack \
    --from-cleaned s3://gorgon-training/data/cleaned/anneal-delta-569 \
    --only-sources commitpackft,official-docs-anneal \
    --fim-mode ast --seq-len 65536 --shard-prefix delta-569-stage3-part- \
    --tokenizer s3://gorgon-training/tokenizer/tokenizer.json \
    --out data/delta-569/stage3-64k \
    --shards-out data/delta-569/shards/stage3-64k \
    --delta-merge-target stage3-64k=s3://gorgon-training/data/shards/stage3-64k

# 4. Bounded-cache streaming smoke verification across merged stage manifests:
.venv/bin/python -m src.data.r2_shard_stream \
    --verify-uri s3://gorgon-training/data/shards/stage1-8k --seq-len 8192 --max-cache-shards 2
.venv/bin/python -m src.data.r2_shard_stream \
    --verify-uri s3://gorgon-training/data/shards/stage2-32k --seq-len 32768 --max-cache-shards 2
.venv/bin/python -m src.data.r2_shard_stream \
    --verify-uri s3://gorgon-training/data/shards/stage3-64k --seq-len 65536 --max-cache-shards 2
```

  `--only-sources` validates every name against `corpus_registry` (and the active `--stage`, when
  set) before execution; `--only-doc-sources` validates against `UPSTREAM_OFFICIAL_DOCS`; and
  `--shard-prefix` (default `part-`) rejects path separators to keep delta shard filenames
  collision-free. Repeatable `--delta-merge-target <stage>=<uri>` (and single-target
  `--delta-merge-uri` + `--delta-stage-name`) preserves all existing baseline shards untouched,
  verifies `.bin`/`.bounds`/`.domains` existence, alignment, and SHA-256 digests, merges manifest
  metadata (`has_domains`, `domain_map`, `fim_metadata`, `decontamination.zero_overlap_verified`,
  rebalanced `blend_weights`), writes `manifest.json` atomically last, and optionally records a
  priority-ordered `stage_selection` view capped at `--stage-token-cap` using
  `DEFAULT_010_SOURCE_PRIORITY` (overridden via `--source-priority` JSON). `python -m
  src.data.r2_shard_stream --verify-uri` streams `--max-batches` (default `2`) through
  `R2ShardStreamLoader` within `--max-cache-shards` (default `2`) and verifies all delta shards
  plus `--sample-shards` (default `4`, or `--verify-all-sidecars`) baseline shards.

- **Post-training SFT & DPO delta-569 materialization & R2 verification (`#571`):**
  Materialize, `#498` canary-decontaminate, `uint16`-tokenize with the frozen `49,152`-vocab M12
  tokenizer on R2, publish atomically (payload `.jsonl` files before `manifest.json` strictly
  last), and smoke-verify through `SFTLoader` / `DPOLoader`:

```bash
# Materialize + atomically publish + verify SFT (oasst2, aya_dataset, taco_sft) and DPO (oasst2, helpsteer2):
.venv/bin/python -m src.data.posttrain_delta \
    --sft-sources oasst2 aya_dataset taco_sft \
    --dpo-sources oasst2 helpsteer2 \
    --tokenizer m12 \
    --tokenizer-uri s3://gorgon-training/tokenizer/tokenizer.json \
    --sft-out s3://gorgon-training/data/sft/delta-569 \
    --dpo-out s3://gorgon-training/data/dpo/delta-569 \
    --verify

# Smoke-verify already-published R2 SFT & DPO delta-569 URIs (SHA-256, chat_eos, canaries, SFTLoader/DPOLoader):
.venv/bin/python -m src.data.posttrain_delta \
    --sft-out s3://gorgon-training/data/sft/delta-569 \
    --dpo-out s3://gorgon-training/data/dpo/delta-569 \
    --expected-vocab-size 49152 \
    --verify-only
```

  RunPod offload helper: `scripts/cloud_pod.py::build_sft_dpo_delta_569_offload_command()` wraps the
  materialization + `--verify` command in `build_self_terminating_command(...,
  heartbeat_mode="process", verify_terminated=True)` (or launch directly with
  `scripts/cloud_pod.py launch --heartbeat-mode process --wrap-command ...`; see
  [docs/infrastructure.md](infrastructure.md)). Use `--skip-sft` or `--skip-dpo` to materialize or
  verify a single split.

- **Expanded RLVR `0.1.0-569` prompt-set materialization, sandbox pre-flight & R2 verification (`#569`/`#572`):**
  Materialize normalized clean-license RLVR prompt sets (`swe_rebench_v2`, `multi_swe_rl`,
  `swe_gym_env`, multilingual procedural `swe_smith_env`, `commit0`, `ultraterminal`), decontaminate
  against all five Stage 6 eval benchmark families (`Multi-SWE-bench`, `SWE-bench Verified/Lite`,
  `SkillsBench`, `MCP-Atlas`, `MCP-Universe`), run stratified Docker/Podman sandbox pre-flight
  (container image check, `#488` `:ro` `/tests` tamper probe, repeated-run flake quarantine via
  `src/runtime/sandbox_preflight.py`), publish atomically (per-source `sources/*.jsonl`,
  `quarantine.jsonl`, and `preflight_report.json` before `manifest.json` strictly last) to
  `s3://gorgon-training/data/rlvr/0.1.0-569/`, and verify:

```bash
# Materialize + decontaminate + stratified Docker/Podman pre-flight + atomic R2 publish + verify:
.venv/bin/python -m src.data.rlvr_569 \
    --sources swe_rebench_v2 multi_swe_rl swe_gym_env swe_smith_env commit0 ultraterminal \
    --swe-smith-langs python typescript rust \
    --out s3://gorgon-training/data/rlvr/0.1.0-569 \
    --preflight-engine auto \
    --preflight-sample-per-stratum 5 \
    --preflight-repeats 2 \
    --preflight-timeout-s 60 \
    --verify

# Smoke-verify an already-published RLVR 0.1.0-569 URI (manifest schema, SHA-256, SPDX, zero-overlap, zero-quarantine):
.venv/bin/python -m src.data.rlvr_569 \
    --out s3://gorgon-training/data/rlvr/0.1.0-569 \
    --verify-only
```

  Optional flags: `--eval-blocklist <path.json|jsonl>` to supply an external Stage 6 eval
  instance/repo/text blocklist alongside built-in canaries, `--max-per-source <N>` to cap rows per
  source, `--pull-missing-images` to pull absent container images once during pre-flight, and
  `--skip-preflight` for offline/non-Docker dry runs (recorded explicitly in `manifest.json`).
  RunPod offload helper: `scripts/cloud_pod.py::build_rlvr_569_offload_command()` wraps the
  materialization + pre-flight + `--verify` command in `build_self_terminating_command(...,
  heartbeat_mode="process", verify_terminated=True)` (or launch directly with
  `scripts/cloud_pod.py launch --heartbeat-mode process --wrap-command ...`; see
  [docs/infrastructure.md](infrastructure.md)).

---

## 3. Train

### 3a. From-scratch pretrain — `scripts/train.py`

[`scripts/train.py`](../scripts/train.py) wires config → model → data → loop, with fp16
dynamic loss scaling, gradient accumulation, JSONL metrics, periodic checkpoints, and held-out
perplexity. Run it under `caffeinate`/`nohup` for a long unattended run.

```bash
caffeinate -i nohup .venv/bin/python scripts/train.py \
    --config config/poc.yaml --data data/split --out runs/poc \
    --total-tokens 100000000 --batch-size 8 --grad-accum 16 \
    --base-lr 3e-4 --warmup-steps 40 --grad-clip 1.0 \
    --log-every 10 --eval-every 50 --ckpt-every 100 --seed 0 \
    > runs/poc/train.log 2>&1 &
```

- **Effective batch = `batch-size × grad-accum × seq_len` tokens/step** (here 8 × 16 × 1024 =
  131,072). `batch 8 / accum 16` keeps peak RAM ~12–17 GB; `batch 32 / accum 4` is faster
  (~25 GB peak) — use the smaller batch if you're also using the machine, the larger if it's
  dedicated.
- **`--backend {auto,mlx,cuda}`** (default `auto`) selects the hardware backend.
- **Resume** after any interruption (auto-detects `runs/poc/resume`): re-run the same command,
  optionally adding `--resume runs/poc/resume`.
- **Checkpoints** are a crash-safe, double-buffered store under `runs/poc/resume/` (atomic
  `LATEST` pointer; the previous checkpoint always survives until the next is durably written)
  plus a portable `runs/poc/weights.safetensors`. To keep a good checkpoint, `cp` it aside at a
  val-perplexity low.

**Monitor:**

```bash
tail -f runs/poc/metrics.jsonl     # {step, lr, loss, grad_norm, val_perplexity, tokens_per_sec, ...}
```

**POC success = a smoothly decreasing `val_perplexity`** with stable `grad_norm`. (A reference
~127M-param OLMo run on ~100M tokens reached val-perplexity ~77; the active POC run is ~205M via
`config/poc-qwen.yaml` — Qwen2.5 vocab, embedding-dominated — trained on the ~1.9B-token corpus
at `s3://gorgon-training/reserve-pretrain`.)

The smaller `config/toy.yaml` (vocab 256, fp32) backs the exact-resume smoke gate:

```bash
.venv/bin/python scripts/smoke_test.py --data data/split    # use a byte-fallback split
```

### 3b. Distillation (reserve)

Distillation builds a hybrid student from a **frozen teacher**, reaching capability at <1% of
from-scratch tokens — so several architecture layouts can be swept cheaply. This was the M10
program (issue #65), **dropped 2026-07-19** in favor of M12
([`design/13-code-model-moe.md`](design/13-code-model-moe.md)) before its end-to-end run driver
and cloud plumbing were fully wired up
([#80](https://github.com/travisgalloway/gorgon/issues/80),
[#81](https://github.com/travisgalloway/gorgon/issues/81)). Its code was **removed from the tree**
(#189): the conversion teacher, student-init (Mamba-in-the-Llama / MOHAWK), staged loss
(mixing-match → hidden-align → logit-distill), manifest parser, and sweep table are gone —
recoverable from git history. The design record + full rationale are preserved under
[`reserve/10-distillation.md`](reserve/10-distillation.md).

### 3c. Post-training (M9) — SFT → DPO → RLVR

Once a base exists (a pretrained POC or a distilled student), layer capabilities in order. Each
driver initializes from the previous stage's weights and uses the shared training loop.

```bash
# Prep SFT data once (response-masked instruction JSONL), then instruction-tune:
.venv/bin/python -m src.data.sft_data --split train --out data/sft/train.jsonl
.venv/bin/python -m src.data.sft_data --split test  --out data/sft/val.jsonl
.venv/bin/python scripts/sft.py --config config/poc.yaml --data data/sft \
    --init runs/poc/weights.safetensors --out runs/sft

# Preference-align (DPO): SFT weights are BOTH the policy init and the frozen reference
.venv/bin/python -m src.data.dpo_data --split train_prefs --out data/dpo/train.jsonl
.venv/bin/python -m src.data.dpo_data --split test_prefs  --out data/dpo/val.jsonl
.venv/bin/python scripts/dpo.py --config config/poc.yaml --data data/dpo \
    --init runs/sft/weights.safetensors --out runs/dpo

# RLVR / GRPO with a verifiable reward (math exact-match; no sandbox)
.venv/bin/python scripts/rlvr.py --config config/poc.yaml \
    --init runs/sft/weights.safetensors --problems math.jsonl --out runs/rlvr --steps 200 --ckpt-every 50
```

`--problems` for `rlvr.py` is JSONL with `{"prompt": "...", "answer": "..."}` per line;
`--reward math` (default) uses final-number exact-match. On-policy DPO pairs (clean — generated
by our own model) can be produced with
[`scripts/gen_onpolicy_prefs.py`](../scripts/gen_onpolicy_prefs.py). SFT health = falling masked
`val_perplexity`; DPO health = a rising chosen-minus-rejected reward margin. See
[`design/11-post-training.md`](design/11-post-training.md).

#### POC Small MoE dual-mode SFT & verification gate (#424)

To fine-tune the Small MoE checkpoint (`config/code-small-moe.yaml`) on inline FIM completions
(`direct_fim`), direct codegen (`direct_chat`), and multi-turn reasoning refactors/bugfixes
(`reasoning`) through the single `scripts/sft.py` driver:

```bash
# 1. Build the clean-license dual-mode SFT corpus (either entrypoint; writes
#    data/shared/sft/{cleaned/dual_mode/records.jsonl,tokenized/m12-2k/dual_mode.jsonl} + manifest):
.venv/bin/python scripts/poc_sft.py build-data \
    --sources handauthored code mot --tokenizer m12 --seq-len 2048 --out-root data/shared
# Equivalent module CLI (use --sources handauthored --byte-fallback for offline tests):
.venv/bin/python -m src.data.dual_mode_sft \
    --sources handauthored --byte-fallback --out-root /tmp/shared

# 2. Validate the Small MoE SFT plan and emit the exact scripts/sft.py command
#    (defaults: epochs=2, batch-size=4, grad-accum=8, base-lr=2e-5, corpus-form=dual_mode):
.venv/bin/python scripts/poc_sft.py plan --config config/code-small-moe.yaml

# 3. Launch SFT via the single driver (no duplicate trainer):
.venv/bin/python scripts/sft.py --config config/code-small-moe.yaml \
    --data data/shared/sft/tokenized/m12-2k --corpus-form dual_mode \
    --init runs/small_moe_poc/weights.safetensors --out runs/poc_sft_dual_mode \
    --epochs 2 --batch-size 4 --grad-accum 8 --base-lr 2e-5

# 4. Run the dual-mode prompt battery verification under AdaptiveReasoningGate (#362)
#    (defaults: max-new-tokens=512, max-reasoning-tokens=256, max-fim-latency-ms=1000.0, temperature=0.0):
.venv/bin/python scripts/poc_sft.py verify --config config/code-small-moe.yaml \
    --weights runs/poc_sft_dual_mode/weights.safetensors --strict
# Offline/portable smoke check using the deterministic stub model:
.venv/bin/python scripts/poc_sft.py verify --stub-model --byte-fallback --strict
```

**Clean-license & dual-mode gate invariants:**

- **Clean-license & decontamination**: `compose_dual_mode_sources()` and `build_dual_mode_sft()`
  enforce `assert_dataset_allowed()` (rejecting Claude-generated or restricted sources) and apply
  default-on canary decontamination; over-length records (`> --max-seq-len`, default `2048`) are
  dropped, never truncated.
- **Strict ChatML & `<|im_end|>` termination**: all modes terminate on `CHAT_EOS` (`<|im_end|>`).
  `scripts/sft.py --corpus-form dual_mode` verifies `chat_eos == "<|im_end|>"`,
  `template == "qwen-chatml"`, `dual_mode == True`, and positive `direct_fim` and `reasoning`
  counts before training.
- **FIM suppression & latency gate**: `AdaptiveReasoningGate` (`src/serve/generate.py`) masks both
  `<think>` and `</think>` to `-inf` in FIM and `direct` modes (`fim_think_leakage_count == 0`),
  requires 100% strict ChatML/dual-mode compliance and balanced `<think>...</think>` traces
  (`<= --max-reasoning-tokens`, default `256`) on complex prompts, and fails `--strict` (exit `1`)
  if FIM p95 latency is `>= --max-fim-latency-ms` (default `1000.0 ms`).

#### POC Small MoE TypeScript LSP RLVR & verification gate (#425)

Following Phase 1 dual-mode SFT (`#424`), run compiler-guided TypeScript LSP RLVR/GRPO through the
single `scripts/rlvr.py` driver (`--backend auto|mlx|cuda`, no duplicate GRPO trainer) and verify
held-out diagnostic reduction + KL stability via `scripts/poc_rlvr.py`:

```bash
# 1. Write the 16 clean-license TypeScript RLVR prompts (typed_functions, syntax_constructs,
#    import_grounding, symbol_resolution):
.venv/bin/python scripts/poc_rlvr.py build-prompts --out data/shared/rlvr/ts_lsp_train.jsonl

# 2. Validate the Small MoE RLVR plan and emit the deterministic scripts/rlvr.py command
#    (defaults: backend=auto, tokenizer=m12, oracle=ts, reward-mode=hybrid,
#    --no-ignore-module-resolution, hatches=superset, beta=0.04, --track-kl,
#    kl-estimator=schulman, max-kl-threshold=0.5, --use-gspo, --use-r3, --dapo-filter,
#    group-size=8, steps=200, lr=1e-6):
.venv/bin/python scripts/poc_rlvr.py plan --config config/code-small-moe.yaml

# 3. Launch RLVR via scripts/rlvr.py (also supports --backend mlx|cuda and
#    --lsp-reward-mode graded|binary|hybrid; scripts/rlvr.py defaults to graded,
#    while poc_rlvr.py plan configures hybrid with --no-lsp-ignore-module-resolution):
.venv/bin/python scripts/rlvr.py --config config/code-small-moe.yaml \
    --backend auto --tokenizer m12 \
    --init runs/poc_sft_dual_mode/weights.safetensors \
    --problems data/shared/rlvr/ts_lsp_train.jsonl --out runs/poc_rlvr_ts_lsp \
    --reward lsp --oracle ts --lsp-hatches superset --no-lsp-ignore-module-resolution \
    --lsp-reward-mode hybrid --lsp-syntax-penalty 0.5 --lsp-hallucinated-import-penalty 0.45 \
    --lsp-symbol-resolution-penalty 0.4 --beta 0.04 --track-kl --kl-estimator schulman \
    --max-kl-threshold 0.5 --use-gspo --use-r3 --dapo-filter \
    --group-size 8 --steps 200 --lr 1e-6 --ckpt-every 50

# 4. Run the statistical diagnostic-reduction & KL-stability verification gate
#    (defaults: alpha=0.05, max-kl-threshold=0.5, max-hack-rate=0.05,
#    max-degenerate-rate=0.05, hatches=superset, max-new-tokens=128, temperature=0.0):
.venv/bin/python scripts/poc_rlvr.py verify --config config/code-small-moe.yaml \
    --baseline-weights runs/poc_sft_dual_mode/weights.safetensors \
    --rlvr-weights runs/poc_rlvr_ts_lsp/weights.safetensors \
    --telemetry runs/poc_rlvr_ts_lsp/telemetry.json --strict
# Offline/portable smoke check using the deterministic stub models & fake TS oracle:
.venv/bin/python scripts/poc_rlvr.py verify --stub-model --byte-fallback --strict
```

**LSP isolation, anti-reward-hacking & verification gate invariants:**

- **RLVR-only LSP boundary**: `src/lsp/` (`tsserver`, `tsc`, `opengrep`) runs **strictly in
  Python/Linux RLVR training and verification** — never in live user-facing inference
  (`src/serve/`) or the cross-platform Rust harness (`harness/`).
- **Anti-reward-hacking dominance**: across every `--lsp-reward-mode` (`graded`, `binary`,
  `hybrid`), `diagnostics_to_reward()` enforces
  `hack_reward (-1.0) < diag_floor (-0.5) <= honest_error < +1.0`. Escape hatches
  (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`,
  `non_null_assertion`, `empty_body`, `throw_not_implemented`, `declare_stub`) and degenerate
  (empty/whitespace/comment-only/too-short) outputs strictly short-circuit to `-1.0`.
- **Statistical & KL-stability gate**: `scripts/poc_rlvr.py verify --strict` exits `1` unless mean
  diagnostic reduction is positive with one-sided paired permutation `p < --alpha` (`0.05`,
  alongside a seeded 95% paired bootstrap CI), hallucinated-import (`TS2307`/`TS2305`/`TS2614`/
  `TS2792`/`TS2306`) and symbol-resolution (`TS2304`/`TS2552`/`TS2339`/`TS2503`/`TS2551`/`TS2693`/
  `TS2749`) totals do not regress, KL history is finite, non-negative, and
  `<= --max-kl-threshold` (`0.5`), and escape-hatch / degenerate rates stay within
  `--max-hack-rate` / `--max-degenerate-rate` (`0.05`).

#### MVP 32k scaled multi-turn instruction & repository reasoning SFT (#433)

Following Phase 2 MVP 50B–70B pretraining & consolidation (`#430`–`#432`), scale dual-mode SFT to
the MVP backbone (`config/code-large-v2.yaml`) at 32k context (`--seq-len 32768 --rope-base
1000000.0`) through the single `scripts/sft.py` driver and verify 1,000-dialogue ChatML/tool-schema
adherence plus 32k multi-file repository context retention via `scripts/mvp_sft.py`:

```bash
# 1. Build the clean-license 32k dual-mode & repository-reasoning corpus
#    (Stage 4.1 SFT blend sources include mvp_repo, handauthored, opencodeinstruct,
#    nl2sh_alfa, mot, openthoughts3, tool; writes
#    data/shared/sft/{cleaned/dual_mode/records.jsonl,tokenized/m12-32k/dual_mode.jsonl} + manifest):
.venv/bin/python scripts/mvp_sft.py build-data \
    --sources mvp_repo handauthored tool nl2sh_alfa --tokenizer m12 --seq-len 32768 --max-seq-len 32768 \
    --out-root data/shared

# 2. Validate the MVP 32k SFT plan and emit the exact scripts/sft.py launch command
#    (defaults: seq-len=32768, rope-base=1000000.0, corpus-form=dual_mode, epochs=2,
#    batch-size=2, grad-accum=16, base-lr=1.5e-5, grad-clip=1.0, val-frac=0.05, seed=42):
.venv/bin/python scripts/mvp_sft.py plan --config config/code-large-v2.yaml

# 3. Launch MVP 32k SFT via the single driver (overrides base 2k / RoPE 10k in-place):
.venv/bin/python scripts/sft.py --config config/code-large-v2.yaml \
    --seq-len 32768 --rope-base 1000000.0 \
    --data data/shared/sft/tokenized/m12-32k --corpus-form dual_mode \
    --init runs/mvp-pretrain/weights.safetensors --out runs/mvp_sft_scaled_reasoning \
    --backend auto --epochs 2 --batch-size 2 --grad-accum 16 --base-lr 1.5e-5

# 4. Run the 1,000-dialogue ChatML/tool-schema & 32k multi-file context retention gate
#    (defaults: n-dialogues=1000, context-lengths=4096 8192 16384 32768, min-retention-rate=1.0,
#    max-new-tokens=256, max-reasoning-tokens=1024, max-fim-latency-ms=1000.0, temperature=0.0):
.venv/bin/python scripts/mvp_sft.py verify --config config/code-large-v2.yaml \
    --weights runs/mvp_sft_scaled_reasoning/weights.safetensors --strict
# Offline/portable smoke check using the deterministic stub model:
.venv/bin/python scripts/mvp_sft.py verify --stub-model --byte-fallback --strict
```

**MVP 32k SFT & verification gate invariants:**

- **Strict JSON Schema arg-type validation**: `validate_tool_calls_in_turn()`
  (`src/data/dual_mode_sft.py`) enforces balanced `<tool_call>...</tool_call>` spans, valid JSON
  object payloads (`name` + `arguments`), declared `<tools>` conformance and required parameters,
  and strict JSON Schema primitive argument-type checking (`string`, `integer`, `number`,
  `boolean`, `array`, `object`, `null`, including union lists; rejects `bool` for
  `integer`/`number` and non-finite numbers).
- **Live-LSP tool prohibition**: tool calls targeting live-LSP tools (`tsserver`, `tsc`, `lsp_*`,
  `run_lsp`) are rejected in both corpus building and verification — `src/lsp/` remains strictly
  confined to Python/Linux RLVR.
- **`<tool_call>` forbidden inside `<think>`**: any `<tool_call>` or `</tool_call>` inside
  `<think>...</think>` (or after an unclosed `<think>`) fails validation.
- **NL2SH-ALFA Stage 4.1 SFT ingestion & held-out test split guard (`#603`)**: `nl2sh_alfa`
  (`src/data/sft_sources.py::load_nl2sh_alfa`, wired into `DUAL_MODE_SOURCES`,
  `STAGE4_SFT_BLEND_SOURCES`, and `scripts/mvp_sft.py build-data --sources ... nl2sh_alfa`)
  streams `westenfelder/NL2SH-ALFA` (`split="train"`, MIT, registered in
  `STAGE4_APPROVED_SFT_SPECS`), hard-excludes the 600-row `test` split as `eval_only` via
  `HARD_EXCLUDED_DATASETS`, `HELD_OUT_EVAL_SPLITS`, and `assert_dataset_split_allowed()` (blocking
  `test`, slices, composites, quoted variants, and inline `dataset:split`), rejects destructive
  host commands (`is_destructive_shell_command`), validates syntax with `bash -n` (zero execution,
  graceful offline fallback), and emits a balanced 50/50 mix (`tool_call_ratio=0.5`) of direct
  NL-to-Bash and `run_command` `<tool_call>` ChatML trajectories.
- **1,000-dialogue ChatML/tool/dual-mode & 32k context retention gate**: `scripts/mvp_sft.py
  verify --strict` exits `1` unless all 1,000 held-out dialogues pass under `AdaptiveReasoningGate`
  (`chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`,
  `reasoning_activation_rate == 1.0`, `direct_think_leakage_count == 0`) AND multi-file repository
  probes across `4096`/`8192`/`16384`/`32768` tokens recall all beginning (~10%), middle (~50%),
  and end (~90%) cross-file needles (`ALPHA_TOKEN_KEY`, `MIDDLE_ROUTE_KEY`, `OMEGA_SINK_KEY`) with
  `max_verified_context_tokens >= 32768` and `overall_retention_rate >= --min-retention-rate`.

#### MVP large-scale RLVR with mutation testing & execution verifier (#434)

Following Phase 3 MVP 32k SFT (`#433`), run composite execution + AST mutation + compiler/LSP
diagnostic RLVR on the MVP backbone (`config/code-large-v2.yaml`, with optional `--seq-len` /
`--rope-base` overrides) through the single `scripts/rlvr.py` driver (`--reward mutation-exec-lsp`)
and verify functional `pass@1` lift, mutation non-regression, zero syntax/import defects, and KL
stability via `scripts/mvp_rlvr.py`:

```bash
# 1. Write the 12 clean-license independent coding RLVR prompts (8 Python, 4 TypeScript;
#    >= 5 assertions per task covering boundaries, arithmetic, and conditionals):
.venv/bin/python scripts/mvp_rlvr.py build-prompts --out data/shared/rlvr/mvp_coding_train.jsonl

# 2. Validate the MVP RLVR plan and emit the deterministic scripts/rlvr.py launch command
#    (defaults: config=config/code-large-v2.yaml, backend=auto, tokenizer=m12, oracle=ts,
#    --no-require-lsp-oracle, --no-ignore-module-resolution, hatches=superset,
#    mutation-gamma=0.5, max-mutants=10, exec-timeout-s=2.0, exec-memory-mb=256,
#    diag-clean-bonus=0.5, syntax-penalty=0.50, hallucinated-import-penalty=0.45,
#    beta=0.04, --track-kl, kl-estimator=schulman, max-kl-threshold=0.5, --use-gspo,
#    --use-r3, --dapo-filter, group-size=8, steps=500, lr=1e-6, max-new-tokens=512):
.venv/bin/python scripts/mvp_rlvr.py plan --config config/code-large-v2.yaml

# 3. Launch MVP composite RLVR via scripts/rlvr.py (add --seq-len 32768 --rope-base 1000000.0
#    when matching a 32k SFT checkpoint; pass --require-lsp-oracle to fail preflight if TS LSP
#    is absent):
.venv/bin/python scripts/rlvr.py --config config/code-large-v2.yaml \
    --seq-len 32768 --rope-base 1000000.0 \
    --backend auto --tokenizer m12 \
    --init runs/mvp_sft_32k/weights.safetensors \
    --problems data/shared/rlvr/mvp_coding_train.jsonl --out runs/mvp_rlvr_mutation_exec \
    --reward mutation-exec-lsp --oracle ts --no-require-lsp-oracle \
    --lsp-hatches superset --no-lsp-ignore-module-resolution \
    --lsp-syntax-penalty 0.5 --lsp-hallucinated-import-penalty 0.45 \
    --mutation-gamma 0.5 --mutation-max-mutants 10 \
    --exec-timeout-s 2.0 --exec-memory-mb 256 --diag-clean-bonus 0.5 \
    --beta 0.04 --track-kl --kl-estimator schulman --max-kl-threshold 0.5 \
    --use-gspo --use-r3 --dapo-filter \
    --group-size 8 --steps 500 --lr 1e-6 --max-new-tokens 512 --ckpt-every 50

# 4. Run the statistical pass@1 + mutation score + zero-syntax/import + KL-stability gate
#    (defaults: alpha=0.05, max-kl-threshold=0.5, max-hack-rate=0.0,
#    max-degenerate-rate=0.0, hatches=superset, mutation-gamma=0.5, max-mutants=10,
#    exec-timeout-s=2.0, exec-memory-mb=256, diag-clean-bonus=0.5, max-new-tokens=256,
#    temperature=0.0):
.venv/bin/python scripts/mvp_rlvr.py verify --config config/code-large-v2.yaml \
    --baseline-weights runs/mvp_sft_32k/weights.safetensors \
    --rlvr-weights runs/mvp_rlvr_mutation_exec/weights.safetensors \
    --telemetry runs/mvp_rlvr_mutation_exec/telemetry.json --strict
# Offline/hermetic smoke check using deterministic stub models & in-process sandbox:
.venv/bin/python scripts/mvp_rlvr.py verify --stub-model --byte-fallback --strict
# Same stub check executing Python tasks in real sandboxed pytest subprocesses:
.venv/bin/python scripts/mvp_rlvr.py verify --stub-model --byte-fallback --real-python-exec --strict
```

**MVP composite RLVR & verification gate invariants:**

- **Fail-fast AST mutation scoring on passing tests only**: `SandboxedCodeVerifier` (`pytest` /
  `node:test`, 256 MB memory limit, 2.0 s timeout, restricted syscalls) computes binary pass
  `r_pass_binary ∈ {0.0, 1.0}`. `MutationEngine` (`InvertConditionals`, `AlterArithmetic`,
  `ModifyBoundaryConstants`, capped at `--mutation-max-mutants`) runs **only** when
  `r_pass_binary == 1.0`, avoiding mutant execution on failing samples
  (`r_exec_mut = r_pass_binary * (1.0 + gamma * r_mutation)`).
- **Anti-reward-hacking dominance (Python & TypeScript)**: `compute_composite_rlvr_reward()`
  enforces `hack_reward (-1.0) < diag_floor (-0.5) <= fail+diag < fail+clean (0.0) < pass+diag <
  pass+clean (0% kill, 1.5) <= pass+clean (100% kill, 2.0)`. Escape hatches and degenerate outputs
  short-circuit immediately to `-1.0` without invoking the sandbox or mutation engine, covering
  **Python** (`# type: ignore`, `# noqa`, `pytest.skip`/`pytest.xfail`/`pytest.exit`/`SkipTest`,
  `os._exit`/`sys.exit`/`raise SystemExit`, pytest monkeypatching via `sys.modules["pytest"] = ...`
  / `pytest.<attr> = ...` / `setattr(pytest, ...)` / `monkeypatch.*`, and empty/stub bodies `pass`
  / `...` / `raise NotImplementedError` in `superset` mode) and **TypeScript** (`@ts-ignore`,
  `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, `non_null_assertion`, `empty_body`,
  `throw_not_implemented`, `declare_stub`).
- **RLVR-only LSP boundary**: `src/lsp/` (`tsserver`, `tsc`, `opengrep`) is imported lazily only on
  TypeScript RLVR verification paths and remains strictly confined to Python/Linux RLVR — never in
  live serving (`src/serve/`) or the cross-platform Rust harness (`harness/`).
- **Six-check statistical & zero-defect gate**: `scripts/mvp_rlvr.py verify --strict` exits `1`
  unless functional `pass@1` improves with paired permutation `p < --alpha` (`0.05`, with seeded
  95% paired bootstrap CI), mean AST mutation score does not regress, residual syntax errors and
  hallucinated imports are both `0`, KL history is finite, non-negative, and
  `<= --max-kl-threshold` (`0.5`), and hack/degenerate rates stay within `--max-hack-rate` /
  `--max-degenerate-rate` (`0.0`).

#### Async verifier queue, TIS weighting & MoE router-drift telemetry (#533)

To overlap CPU/IO-bound RLVR verification (Docker execution, AST mutation, `src/lsp/` diagnostics)
with GPU rollouts and policy updates, enable the portable bounded async verifier queue
(`src/train/async_rlvr.py`), detached Truncated Importance Sampling (TIS), and live MoE
router-drift / R3 KL-delta telemetry on `scripts/rlvr.py`:

```bash
.venv/bin/python scripts/rlvr.py --config config/code-large-v2.yaml \
    --backend auto --tokenizer m12 \
    --init runs/mvp_sft_32k/weights.safetensors \
    --problems data/shared/rlvr/mvp_coding_train.jsonl --out runs/mvp_rlvr_async \
    --reward mutation-exec-lsp --verifier-workers 4 \
    --async-verifier-queue --async-queue-size 8 --max-staleness 1 \
    --use-gspo --use-r3 --dapo-filter \
    --use-tis --tis-cap 2.0 \
    --track-router-drift --measure-r3-kl-delta \
    --beta 0.04 --track-kl --group-size 8 --steps 500 --lr 1e-6 --ckpt-every 50
```

**CLI flags (`scripts/rlvr.py`):**

- `--async-verifier-queue` / `--no-async-verifier-queue` (default off): run verifier workers in a
  bounded background pool (`--verifier-workers`) overlapping verification with rollout generation
  and policy updates.
- `--async-queue-size` (default `8`, `>= 1`): bounded capacity for both pending and ready queues
  (enforces backpressure when verifiers saturate).
- `--max-staleness` (default `1`, `>= 0`): live `policy_version` gate — verified batches are
  accepted only when `0 <= v_now - v_rollout <= max_staleness`; stale or future-version batches are
  dropped before policy updates (`n_dropped_stale`).
- `--use-tis` / `--no-use-tis` (default off): apply detached sequence-level TIS off-policy weights
  `w_i = min(s_i, tis_cap)` to GRPO/GSPO/SAPO updates (`w_i == 1.0` on-policy).
- `--tis-cap` (default `2.0`, finite `> 0`): upper truncation cap for TIS weights.
- `--track-router-drift` / `--no-track-router-drift` (default off): capture live rollout-vs-train
  MoE top-$k$ router agreement % (remains non-vacuous under active `--use-r3` replay by capturing
  the model's live router choices before replay substitution).
- `--measure-r3-kl-delta` / `--no-measure-r3-kl-delta` (default off): when `--use-r3` is active,
  also evaluate train-vs-rollout KL without R3 and log `r3_kl_delta = kl_no_r3 - kl_with_r3`.

**Telemetry emitted in `<out>/telemetry.json`:**

- `async_queue` (when `--async-verifier-queue` is enabled): `max_queue_size`, `num_workers`,
  `max_staleness`, `n_submitted`, `n_completed`, `n_consumed`, `n_dropped_stale`, `n_errors`,
  `backpressure_events`, `max_queue_depth`, `max_observed_staleness`, `in_flight`, `pending_depth`,
  `ready_depth`, `total_verify_wall_s`, `mean_verify_wall_s`, `closed`.
- `grpo`:
  - TIS: `use_tis`, `tis_cap`, `tis_mean_weight`, `tis_max_weight`, `tis_trunc_frac`, `tis_ess`
    (scale-invariant Kish effective sample size).
  - Router drift & R3 delta: `track_router_drift`, `router_agreement_pct`,
    `router_exact_match_pct`, `router_agreement_per_layer`, `train_rollout_kl_with_r3`,
    `train_rollout_kl_no_r3`, `r3_kl_delta`.

#### RLVR cost-optimization flags & decoupled CPU verifiers (`#576`)

Both `scripts/mvp_rlvr.py plan` and `scripts/rlvr.py` expose Wave 0 RLVR rollout/compute
optimizations alongside periodic R2 checkpointing:

```bash
# Plan or launch with GRESO, AR3PO, Dr. GRPO, progressive length curriculum, and 15-min R2 sync:
.venv/bin/python scripts/mvp_rlvr.py plan \
    --config config/gorgon-0.1.0.yaml \
    --use-greso --greso-probe-rate 0.1 \
    --use-ar3po --ar3po-k-min 4 --ar3po-k-max 16 \
    --dr-grpo --length-curriculum 2048,4096,8192,16384 \
    --ckpt-every-minutes 15 --r2-ckpt-uri s3://gorgon-training/ckpt/0.1.0-rlvr/
```

- **GRPO/rollout efficiency flags (`scripts/mvp_rlvr.py plan` & `scripts/rlvr.py`):**
  - `--use-greso` / `--no-use-greso` (default off) + `--greso-probe-rate <float>` (default `0.1`):
    pre-rollout zero-variance prompt filtering with periodic re-probing.
  - `--use-ar3po` / `--no-use-ar3po` (default off) + `--ar3po-k-min <int>` (default `4`) +
    `--ar3po-k-max <int>` (default `16`): adaptive group sizing with a verified-rollout replay
    buffer.
  - `--dr-grpo` / `--no-dr-grpo` (default off): Dr. GRPO length-unbiased loss defaults (forces
    `--no-normalize-std`).
  - `--length-curriculum <csv>` (default `None`, e.g. `2048,4096,8192,16384`): progressive
    `max_new_tokens` rollout schedule.
  - `--ckpt-every-minutes <float>` (default `15.0` in `mvp_rlvr.py plan`, `None` in `rlvr.py`) +
    `--r2-ckpt-uri <uri>`: wall-clock atomic R2 checkpoint sync and `SIGTERM` flush.
- **Decoupled CPU verifier primitives (`src/runtime/sandbox.py`):**
  - `fast_syntax_prefilter()` / `FastPrefilterGate`: local Python `ast.parse` and TypeScript
    `tsc --noEmit` (with balanced-delimiter fallback when `tsc` is absent) to short-circuit
    syntax-broken rollouts before container dispatch.
  - `OverlayFSContainerPool`: warm container workspace pool over a read-only `base_workspace`
    and `:ro` `/tests` mount (`docker_mount_args`), resetting ephemeral upper/work layers in
    `< 10 ms` per rollout (falling back to ephemeral directory swap on non-Linux hosts).

#### MVP post-train DPO & rejection fine-tuning (#435)

Following Phase 4 MVP composite RLVR (`#434`), align the MVP backbone (`config/code-large-v2.yaml`,
with optional `--seq-len` / `--rope-base` overrides) to reduce generation verbosity/redundancy and
eliminate circular reasoning loops while preserving 100% functional test pass rate through the
existing single RFT (`scripts/sft.py --corpus-form generic`) and DPO (`scripts/dpo.py`) drivers:

```bash
# 1. Build clean-license ChatML response-masked DPO preference pairs & RFT datasets
#    (uses --in-trajectories JSONL or the 14 built-in CC0 tasks: 8 Python + 2 TypeScript coding
#    tasks with >= 5 assertions each + 4 multi-turn agent dialogues; defaults: tokenizer=m12,
#    max-seq-len=2048, val-frac=0.2, min-score-margin=0.05, min-quality-score=1.2, max-per-prompt=1):
.venv/bin/python scripts/mvp_dpo.py build-data \
    --dpo-out data/shared/dpo/mvp_verified \
    --rft-out data/shared/rft/mvp_verified
# Offline byte-tokenizer smoke build:
.venv/bin/python scripts/mvp_dpo.py build-data \
    --dpo-out data/shared/dpo/mvp_verified \
    --rft-out data/shared/rft/mvp_verified --byte-fallback

# 2. Validate the MVP RFT + DPO plan and emit deterministic scripts/sft.py + scripts/dpo.py commands
#    (defaults: config=config/code-large-v2.yaml, init=runs/mvp_rlvr_mutation_exec/weights.safetensors,
#    backend=auto, --chain-from-rft, RFT rft-epochs=1 rft-batch-size=2 rft-grad-accum=8
#    rft-base-lr=5e-6, DPO epochs=1 batch-size=2 grad-accum=8 beta=0.1 base-lr=5e-7, grad-clip=1.0;
#    pass --seq-len 32768 --rope-base 1000000.0 when matching a 32k checkpoint, or --no-chain-from-rft
#    to initialize DPO directly from --init):
.venv/bin/python scripts/mvp_dpo.py plan --config config/code-large-v2.yaml

# 3. Launch RFT (scripts/sft.py --corpus-form generic) then DPO (scripts/dpo.py):
.venv/bin/python scripts/sft.py --config config/code-large-v2.yaml \
    --seq-len 32768 --rope-base 1000000.0 \
    --data data/shared/rft/mvp_verified --corpus-form generic \
    --init runs/mvp_rlvr_mutation_exec/weights.safetensors --out runs/mvp_rft_aligned \
    --backend auto --epochs 1 --batch-size 2 --grad-accum 8 --base-lr 5e-6 --grad-clip 1.0 --seed 0
.venv/bin/python scripts/dpo.py --config config/code-large-v2.yaml \
    --seq-len 32768 --rope-base 1000000.0 \
    --data data/shared/dpo/mvp_verified \
    --init runs/mvp_rft_aligned/weights.safetensors --out runs/mvp_dpo_aligned \
    --backend auto --epochs 1 --batch-size 2 --grad-accum 8 --beta 0.1 --base-lr 5e-7 \
    --grad-clip 1.0 --seed 0

# 4. Run the statistical preference win-rate, verbosity, test-pass & zero-loop verification gate
#    (defaults: alpha=0.05, min-verbosity-reduction-pct=10.0, max-new-tokens=768, temperature=0.0,
#    exec-timeout-s=2.0, exec-memory-mb=256, seed=0):
.venv/bin/python scripts/mvp_dpo.py verify --config config/code-large-v2.yaml \
    --baseline-weights runs/mvp_rlvr_mutation_exec/weights.safetensors \
    --aligned-weights runs/mvp_dpo_aligned/weights.safetensors --strict
# Offline/hermetic smoke check using deterministic stub models & in-process sandbox:
.venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --strict
# Same stub check executing Python tasks in real sandboxed pytest subprocesses:
.venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --real-python-exec --strict
```

**MVP DPO/RFT & verification gate invariants:**

- **Clean-license provenance**: `build_dpo_preference_pairs()` and
  `filter_rejection_sampling_trajectories()` (`src/data/dpo_trajectories.py`) call
  `assert_dataset_allowed()` on both `--source` and every trajectory record's `source`, rejecting
  Claude-generated or license-restricted data before pairing or filtering.
- **Circular reasoning loop detection**: `detect_circular_reasoning_loop()` deterministically flags
  four loop mechanisms across `<think>...</think>` (including unclosed `<think>`) and multi-turn
  dialogues: repeated normalized sentences (`>= 4` words, `>= 2` occurrences), repeated 6-word
  n-gram cycles (`>= 3` occurrences), oscillating reconsideration markers (`>= 2` hits), and
  duplicate canonicalized `<tool_call>...</tool_call>` payloads (`>= 2` occurrences).
- **Non-empty clean chosen trajectories & ChatML `response_spans`**: empty/whitespace-only
  (`char_count == 0`), test-failing, syntax-invalid, or looping trajectories are rejected from RFT
  and DPO `chosen` selection. `write_mvp_dpo_and_rft_datasets()` renders `train.jsonl` / `val.jsonl`
  via `src/data/chat_template.py::response_spans` (`loss_mask == 1` strictly on assistant tokens
  plus trailing `CHAT_EOS = "<|im_end|>"`), dropping over-length records rather than truncating.
- **Five-check statistical alignment gate**: `scripts/mvp_dpo.py verify --strict` exits `1` unless
  `preference_win_rate > 0.5` with paired permutation `p_value < --alpha` (`0.05`, alongside seeded
  95% paired bootstrap CI), mean token and char counts both decrease with
  `verbosity_reduction_pct >= --min-verbosity-reduction-pct` (`10.0%`), `aligned_test_pass_rate ==
  1.0`, `aligned_circular_loop_count == 0`, and `aligned_syntax_errors == 0`.

#### Compiler-grounded blast-radius RLVR (`--reward blast-radius`, #439)

To run GRPO/RLVR against repository-scale compiler blast-radius predictions (`BlastRadiusVerifier`,
`src/train/verifiers/repository_context.py`) via `scripts/rlvr.py`:

```bash
# Ensure tsc (e.g. `npm install` in eval_sets/ts_error_injection) or pyright is installed, then run:
.venv/bin/python scripts/rlvr.py --config config/code-small-moe.yaml \
    --backend auto --tokenizer m12 \
    --init runs/poc_sft_dual_mode/weights.safetensors \
    --problems data/shared/rlvr/blast_radius.jsonl --out runs/rlvr_blast_radius \
    --reward blast-radius --blast-radius-toolchain auto --blast-radius-timeout-s 5.0 \
    --group-size 8 --steps 200 --lr 1e-6 --ckpt-every 50
```

- **Fail-fast toolchain & timeout preflight**: before backend initialization or `--init` checkpoint
  loading, `scripts/rlvr.py` validates `--blast-radius-timeout-s` (default `5.0`, must be finite and
  `> 0`) and runs `resolve_blast_radius_toolchain()` for `--blast-radius-toolchain` (`auto` default,
  `tsc`, or `pyright`). If no matching binary is found, it exits nonzero naming `tsc`/`pyright` so
  runs do not pay checkpoint-load cost only to fail on step 0.
- **Problem JSONL schema (`--problems`)**: each line provides `prompt`, `repo` (map of relative file
  path → source text), `mutated_file`, `mutated_content`, and optional `ground_truth` (list of
  `{"file": "...", "line": N}` entries). When `ground_truth` and `answer` are omitted or blank,
  `BlastRadiusVerifier` computes ground truth directly from the mutated `repo` via `tsc`/`pyright`
  (falling back to in-process AST diagnostics), scores call-site precision/recall/F1, short-circuits
  degenerate/escape-hatch outputs to `-1.0`, and records compiler timeouts in `telemetry.json`
  (`n_timeouts`) without aborting GRPO steps.

#### Stage 4 post-SFT provenance, AZR self-play & on-policy SDPO (#551)

Stage 4 enforces post-SFT ordering (`arXiv:2504.13837`) before RLVR, AZR proposer–solver self-play,
or on-policy token-level SDPO/GKD self-distillation (`docs/design/27-capacity-and-small-model-scaling.md`):

1. **Durable post-SFT provenance (`scripts/sft.py` & `scripts/rlvr.py --enforce-post-sft`)**:
   - `scripts/sft.py` atomically writes `stage_meta` (`stage="sft"`, `sft_completed=True`,
     `sft_steps`, `multi_turn=True`, `source_checkpoint`) into `<weights>.config.json` via
     `save_stage_provenance` (`src/train/checkpoint.py`).
   - Pass `--enforce-post-sft` on `scripts/rlvr.py` (default off on CLI; `MVPRLVRPlan.enforce_post_sft=True`
     by default in `src/train/mvp_rlvr.py`) to run `src/train/post_sft_guard.py::verify_post_sft_checkpoint`
     before model loading:

```bash
.venv/bin/python scripts/rlvr.py --config config/code-large-v2.yaml \
    --init runs/sft/weights.safetensors \
    --problems data/shared/rlvr/mvp_coding_train.jsonl --out runs/rlvr_post_sft \
    --enforce-post-sft --use-gspo --use-r3 --dapo-filter --steps 200
```

2. **AZR proposer–solver self-play + on-policy SDPO (`scripts/azr_sdpo.py`)**:

```bash
# Real post-SFT checkpoint mode (MLX or CUDA via --backend auto|mlx|cuda):
.venv/bin/python scripts/azr_sdpo.py --config config/code-large-v2.yaml \
    --backend auto \
    --init runs/sft/weights.safetensors \
    --out runs/stage4_azr_sdpo \
    --steps 100 --group-size 4 --lr 1e-6 \
    --proposer-reward-mode balanced --kl-mode reverse_kl \
    --use-sdpo --use-gspo --use-r3 --dapo-filter

# Hermetic offline dry-run (CI / no-backend verification; --init still requires valid post-SFT stage_meta):
.venv/bin/python scripts/azr_sdpo.py \
    --init runs/sft/weights.safetensors \
    --out runs/stage4_dry \
    --steps 4 --group-size 4 --stub-model
```

- **Key CLI flags (`scripts/azr_sdpo.py`)**: `--teacher` (frozen Gorgon teacher snapshot, default
  `--init`), `--proposer-reward-mode {balanced,azr_learnability}`, `--invalid-task-penalty`,
  `--kl-mode {reverse_kl,forward_kl,jsd}`, `--sdpo-temperature`, `--jsd-beta`, `--ce-weight`,
  `--min-entropy-threshold`, `--use-sdpo`/`--no-use-sdpo`, `--use-lsp-oracle`/`--no-use-lsp-oracle`
  (default off), `--use-gspo`/`--no-use-gspo`, `--use-r3`/`--no-use-r3`, `--dapo-filter`/`--no-dapo-filter`,
  `--use-tis`/`--no-use-tis`, `--async-queue-size`, `--verifier-workers`, `--max-staleness`,
  `--require-multi-turn-sft`/`--no-require-multi-turn-sft`, and `--stub-model`.
- **Outputs (`<out>/`)**: `metrics.jsonl` (per-step `policy_version`, `proposer_reward`,
  `solver_pass_rate`, `dapo_skipped`, `buffer_size`, `train_metrics`, `pass_at_k`,
  `mean_token_entropy`, `entropy_collapsed`), `telemetry.json` (run summary with `init_provenance`
  and `coverage_and_entropy`), plus `weights.safetensors` and updated `<weights>.config.json`
  (`stage="sdpo"` or `"azr"`, `sft_completed=True`) in real-backend mode.
- **Stage 4 invariants**:
  - **Zero-SFT rejection**: `src/train/post_sft_guard.py` unconditionally rejects missing/corrupted
    `stage_meta`, `stage="pretrain"`, `sft_completed != True`, and missing `multi_turn=True` when
    `--require-multi-turn-sft` is enabled — including under `--stub-model`.
  - **Clean-license & zero-external-teacher boundary**: `src/train/azr.py` seeds only from CC0
    tasks (`CC0_SEED_TASKS`) and rejects proprietary/non-Gorgon provenance markers (e.g., Claude,
    Anthropic, OpenAI, GPT); `src/train/sdpo.py` distills strictly on-policy from a frozen Gorgon
    snapshot (`--teacher`, default `--init`) with zero external teacher.
  - **RLVR-only LSP & sandbox isolation**: `--use-lsp-oracle` is opt-in, lazy, execution-gated, and
    confined strictly to Python RLVR verification (`src/lsp/` never runs in live user-facing
    inference or the Rust harness); real-backend execution runs in isolated sandboxes
    (`src/runtime/sandbox.py`) with disjoint read-only `/tests:ro` mounts.

### 3d. Multi-GPU pretraining (`0.1.0` 30B WSD & MVP 50B–70B) — `scripts/mvp_pretrain.py` & `scripts/train_dist.py`

#### Frozen `0.1.0` `30B` WSD pretraining (`config/gorgon-0.1.0.yaml`, `#576`)

`config/gorgon-0.1.0.yaml` freezes the `0.1.0` backbone (`~4.84B` total / `~1.14B` active, `~5.11B`
with Engram, `use_block_attn_res: true`, `fused_cross_entropy: true`, `torch_compile_regional: true`)
and its 3-stage `30B`-token WSD curriculum (`23.4B` at `8k` with `2k->4k->8k` warmup + `3.6B` at
`32k` -> `0.1.0-stable-27B` pre-decay snapshot + `3.0B` at `64k` linear anneal to `0.0`):

```bash
# 1. Validate the frozen 0.1.0 30B plan and emit cloud_pod.py + torchrun commands
#    (auto-derives --curriculum from wsd_curriculum, defaults --r2-cache-dir /tmp/gorgon-cache
#    and --ckpt-every-minutes 15.0):
.venv/bin/python scripts/mvp_pretrain.py plan \
    --config config/gorgon-0.1.0.yaml --template 4x-h100-sxm --ep-size 4 \
    --total-tokens 30000000000 --decay-frac 0.10 --decay-shape linear \
    --data-uri s3://gorgon-training/data/shards/ \
    --r2-ckpt-uri s3://gorgon-training/ckpt/0.1.0/

# 2. Generated torchrun command (override --curriculum explicitly if needed):
torchrun --standalone --nproc_per_node=4 scripts/train_dist.py \
    --config config/gorgon-0.1.0.yaml \
    --data-uri s3://gorgon-training/data/shards/ --stream-r2-shards \
    --r2-cache-dir /tmp/gorgon-cache --r2-cache-max-shards 2 --verify-manifest \
    --ep-size 4 --out /tmp/gorgon-spot-run \
    --total-tokens 30000000000 --batch-size 4 --grad-accum 8 --base-lr 3e-4 \
    --lr-schedule wsd --decay-frac 0.1 --decay-shape linear --freeze-router-bias-at-decay \
    --curriculum 0.039:2048,0.117:4096,0.78:8192,0.9:32768,1.0:65536 \
    --ckpt-every 1000 --ckpt-every-minutes 15 --eval-every 0 --log-every 10 --seed 42 \
    --r2-ckpt-uri s3://gorgon-training/ckpt/0.1.0/
```

**Low-cost PCIe / 8× GPU throughput & profiling flags (`scripts/train_dist.py`):**
- Keep FSDP2 in default **ZeRO-2** mode (omit `--reshard-after-forward`, which defers `set_reshard_after_backward` across `grad_accum` microbatches) or pass `--dp-mode ddp` (zero `all_gather`s, coalesced bucketed `all_reduce` once per step on 96–141 GB GPUs) with `--ep-size 1`, `--moe-fused-3d`, and `--grad-accum 4..8`.
- Sweep `--grad-checkpoint-mode {full,every_2,moe_only,none}`, `--chunk-size {64,128,256}`, and `--compile-mode {default,reduce-overhead,max-autotune,max-autotune-no-cudagraphs}` to fit VRAM and maximize `tok/s/$`.
- Pass `--profile-steps 1` (with `--total-steps 2`) to print a rank-0 `torch.profiler` operator table after 1 warmup step (add `--profile-trace` to also export `<out>/profiler_trace.json`). On non-Hopper GPUs (SM 8.0 A100, SM 12.0 RTX 5090 / RTX PRO 5000 / RTX PRO 6000), `_grouped_mm_fn()` automatically falls back to the 1-launch persistent Triton grouped-GEMM kernel (force on Hopper via `GORGON_FORCE_TRITON_GROUPED_MM=1`).

#### Legacy MVP 50B–70B orchestration (`config/code-large-v2.yaml`, `#430`–`#432`)

For 50B–70B multi-GPU CUDA pretraining (`config/code-large-v2.yaml`, FSDP2 + Expert
Parallelism, hybrid Muon+AdamW, bounded-cache R2 shard streaming), use the #430 orchestration
CLIs:

```bash
# 1. Validate 50B–70B plan and emit cloud_pod.py + torchrun commands
#    (defaults to 1,000-step R2 checkpoint sync at s3://gorgon-training/ckpt/mvp/):
.venv/bin/python scripts/mvp_pretrain.py plan \
    --config config/code-large-v2.yaml --template 4x-a100-sxm4 --ep-size 4 \
    --total-tokens 60000000000 --data-uri s3://gorgon-training/data/shards/

# 2. Evaluate metrics.jsonl against throughput, BPB, grad-norm, and LFB criteria:
.venv/bin/python scripts/mvp_pretrain.py monitor runs/mvp-pretrain/metrics.jsonl --strict

# 3. Verify or stream only the live slot's portable weights from R2 for downstream eval:
.venv/bin/python -m src.data.r2_sync verify-ckpt s3://gorgon-training/ckpt/mvp/
.venv/bin/python -m src.data.r2_sync fetch-weights s3://gorgon-training/ckpt/mvp/ runs/eval-ckpt

# 4. Plan the final 20% cosine WSD decay phase, verify completion, and consolidate to R2 (#432):
.venv/bin/python scripts/mvp_pretrain.py decay-plan \
    --config config/code-large-v2.yaml --template 4x-a100-sxm4 --ep-size 4 \
    --total-tokens 60000000000 --resume-dir runs/mvp-pretrain/resume \
    --baseline-out runs/mvp-baseline --publish-uri s3://gorgon-training/baselines/mvp/
.venv/bin/python scripts/mvp_pretrain.py verify-completion runs/mvp-pretrain/metrics.jsonl --strict
.venv/bin/python scripts/consolidate_checkpoint.py \
    --source runs/mvp-pretrain/resume --out runs/mvp-baseline \
    --metrics runs/mvp-pretrain/metrics.jsonl --require-completion \
    --verify-backends auto --publish-uri s3://gorgon-training/baselines/mvp/
```

See [`infrastructure.md`](infrastructure.md#mvp-50b70b-multi-gpu-pretraining-orchestration-430)
for full multi-GPU RunPod provisioning (`scripts/cloud_pod.py`), `--stream-r2-shards`
(`scripts/train_dist.py`), flag details, and exit codes;
[`infrastructure.md`](infrastructure.md#durable-r2-checkpoint-sync-and-preemption-recovery-431)
for durable Slot-A/Slot-B R2 checkpoint sync, spot preemption / budget / runtime guards, remote R2
heartbeat watching (`scripts/cloud_pod.py watch --heartbeat-uri`), and eval weight streaming; and
[`infrastructure.md`](infrastructure.md#mvp-wsd-cosine-decay-completion-and-weight-consolidation-432)
for final 20% cosine WSD decay planning (`decay-plan`), completion verification
(`verify-completion`), portable/Swift MLX conformance, `dcp_meta.json` provenance, and
manifest-last R2 baseline publication (`consolidate_checkpoint.py`).

### 3e. Local-first experiment tracking with Trackio (`--tracker trackio`, #534)

Both `scripts/train.py` and `scripts/train_dist.py` default to `--tracker jsonl` (writing
`<out>/metrics.jsonl`) and accept `--tracker trackio` to layer rank-0 local SQLite/Parquet
tracking (`src/train/logging.py::TrackioLogger`) alongside `metrics.jsonl` via `CompositeLogger`
(keeping `scripts/mvp_pretrain.py monitor` and `verify-completion` fully compatible):

```bash
# Optional extra (never pulls torch/mlx above the hardware seam):
pip install -e ".[logging]"

# Single-host or distributed training with local-first Trackio tracking:
.venv/bin/python scripts/train.py \
    --config config/poc.yaml --data data/split --out runs/poc \
    --tracker trackio --trackio-project gorgon-poc \
    --trackio-run-name poc-1 --trackio-db runs/poc/trackio_metrics.sqlite
```

- **CLI flags (`scripts/train.py` & `scripts/train_dist.py`):**
  - `--tracker {jsonl,trackio}` (default `jsonl`)
  - `--trackio-project <name>` (default `gorgon`)
  - `--trackio-run-name <name>` (default: `--out` directory name)
  - `--trackio-db <path>` (default: `<out>/trackio_metrics.sqlite`; WAL mode, rank-0 only)
- **RFC 8259 & resume safety:** non-finite floats (`NaN`/`Inf`) and NumPy scalars are normalized to
  strict JSON (`null`/Python primitives) across `metrics.jsonl`, SQLite, Parquet, and lazy `trackio`
  forwarding. Resuming (`start_step > 0`) opens both `metrics.jsonl` and the SQLite DB in append
  mode without truncating prior steps.
- **Preemption-safe `metrics_snapshot/`:** on every checkpoint (and before R2 sync in
  `scripts/train_dist.py`), rank 0 freezes `<resume_root>/metrics_snapshot/metrics_snapshot.sqlite`
  via SQLite's online backup API (`sqlite3.Connection.backup()`) + atomic `.tmp-*` swap, exports
  `metrics_snapshot.parquet` (or `metrics_snapshot.jsonl` when `pyarrow` is absent) +
  `metrics_snapshot_meta.json`, and cleans up stale alternate snapshot artifacts. For distributed
  R2 checkpoint sync and optional SkyPilot spot failover, see
  [`infrastructure.md`](infrastructure.md#local-first-trackio-experiment-tracking-and-skypilot-managed-jobs-spot-failover-534).

---

## 4. Serve & chat

[`scripts/generate.py`](../scripts/generate.py) is the CLI front-end: completion, an
instruction-template chat REPL, and a **stateful, rewindable** continuation REPL. It needs
trained `--weights`; without them it random-inits and emits gibberish.

**Completion** — continue a prompt (streams token-by-token):

```bash
.venv/bin/python scripts/generate.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --prompt "Water is a chemical compound that " \
    --max-new-tokens 80 --temperature 0.7 --top-p 0.9
```

**Chat** — an instruction-template REPL (type a line, Enter to send, Ctrl-D to exit):

```bash
.venv/bin/python scripts/generate.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors --chat --temperature 0.7
```

Each chat line is wrapped in the **same instruction template the model was trained on**
([`src/data/instruct_format.py`](../src/data/instruct_format.py)), and generation stops at the
next `### Instruction:` marker or end-of-text.

`--chat` is **stateless by construction** — a fresh session per turn, whole transcript
re-rendered — so it has no rewind. For that, use `--interactive` below.

**Interactive** — one stateful session for the whole run, with rewind and branching (#305):

```bash
.venv/bin/python scripts/generate.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --interactive --temperature 0 --rewind-depth 8
```

Each line you type **extends the live session** (no re-prefill of the transcript — the prompt
goes through `step`, because `SessionStore.prefill` is fresh-session-only), and every completed
exchange is committed to a
[`RewindTree`](../src/serve/rewind.py) as a turn boundary. In-REPL commands:

| Command | Effect |
|---|---|
| `<text>` | Continue the session; the turn is committed as a rewind boundary |
| `/rewind [n]` | Rewind `n` retained boundaries (default 1) and branch there |
| `/rewind #<id>` | Rewind to an absolute node id, as printed by `/tree` |
| `/tree` | Retained boundaries: id, parent, children, `*` marks the current node |
| `/help`, `/quit` | Command list; leave (Ctrl-D works too) |

An annotated transcript — commit, branch, rewind, and a *different* continuation from the same
prefix (toy scale, greedy, no weights, so the text itself is gibberish):

```
$ printf 'the cat\n/tree\nsat down\n/rewind 1\nran away\n/tree\n/rewind 99\n/frobnicate\n/quit\n' \
    | .venv/bin/python scripts/generate.py --config config/toy.yaml --byte-fallback \
        --interactive --temperature 0 --max-new-tokens 20 --rewind-depth 8

rewind: up to 8 retained turn boundaries, at most 155648 bytes (8 x 19456 B/snapshot).
>>> the cat        -> tttttttttttttttttttt      [committed #1; depth 2, 2/8 retained]
>>> /tree            #0 parent=None children=[1]   '(start)'
                   * #1 parent=0    children=[]    'the cattttttttttttttttttttt'
>>> sat down       -> nnnnnnnnnnnnnnnnnnnn      [committed #2; depth 3, 3/8 retained]
>>> /rewind 1      rewound to #1 (depth 2)      <- back to the boundary after "the cat"
>>> ran away       -> yyyyyyyyyyyyyyyyyyyy      [committed #3; depth 3, 4/8 retained]  <- a DIFFERENT continuation
>>> /tree            #1 parent=0 children=[2, 3]   <- the branch point now has two children
>>> /rewind 99     error: cannot rewind 99 turn(s): session 'repl' retains 3 boundary/
                   boundaries including the current one, so at most 2 rewind hop(s) are
                   possible (retained ids: [0, 1, 2, 3])
>>> /frobnicate    error: unknown command '/frobnicate' — /help lists the commands. It was
                   NOT sent to the model.
```

Rewinding to the same boundary and re-typing the *same* line reproduces that continuation
byte-for-byte under `--temperature 0`; that identity is what
`tests/test_rewind_entry_point.py::test_rewound_branch_matches_direct_generation` asserts.

**Memory.** Snapshots are the fixed-size recurrent state, so the tree's ceiling is flat
arithmetic: `--rewind-depth x per_session_state_bytes(config)`, printed at startup. At toy
scale that is `8 x 19456 B = 152 KiB`; at `config/poc.yaml` one snapshot is
`n_layers x ((d_conv-1) x d_inner + n_heads x head_dim x d_state) x 4 B`
(fp32-charged, the conservative direction), and the default depth 32 caps the tree at 32 of
them. The retained **state snapshots** are flat in conversation length — that is the whole point
of an SSM state, and why `RewindTree` needs no paged-attention or radix-cache machinery. The REPL
also keeps a small amount of its own bookkeeping alongside the state (transcript text for `/tree`,
committed-id order) — LRU-pruned to the same retained set on every commit, so it stays bounded by
`--rewind-depth` too, but it is not literally nothing.

**Rewinds count *retained* boundaries, not wall-clock turns.** When the LRU cap evicts a node,
its children are reparented onto its grandparent so deeper branches survive, which means one
"parent hop" can skip a turn that no longer exists. Asking for more hops than exist is an error
naming the available depth — it never clamps to the root.

**At the root.** A bare `/rewind` with no earlier boundary to reach has three distinct outcomes,
because "there is nothing behind me" and "the session is empty" are not the same thing (#318):

- **Nothing committed yet** — `session is empty — nothing has been committed beyond the root
  (turn 0); …  Restored the root state.` The root snapshot is reinstalled (a real `set_state`, not
  a no-op).
- **Standing on turn 0 with turns behind you** (you rewound back to it) — `you are at the root
  (turn 0); …  Restored the root state.` Same restore, but the session is *not* empty, so it does
  not say so.
- **Turn 0 has been evicted** by a tight `--rewind-depth` (e.g. `--rewind-depth 1` after one
  turn) — no special case at all: it falls through to the ordinary hop-count error, `error: cannot
  rewind 1 turn(s): … at most 0 rewind hop(s) are possible (retained ids: [1])`.

A rejected rewind — that third case, and any over-deep `/rewind n` — **leaves the session
untouched**: the error is raised before any state is installed, so the live recurrent state is
still exactly what the last committed turn left behind and the next turn continues as if the
`/rewind` had never been typed.

| Flag | Default | Meaning |
|---|---|---|
| `--config` | `config/poc.yaml` | Model config (must match the weights) |
| `--weights` | — (random init) | Path to a `.safetensors` checkpoint |
| `--prompt "…"` / `--chat` / `--interactive` | — | Completion prompt, chat REPL, **or** stateful rewindable REPL (exactly one required) |
| `--rewind-depth` | 32 | `--interactive` only: retained turn boundaries (LRU-capped); `0` disables rewind, negative is an error |
| `--max-new-tokens` | 100 | Max tokens to generate |
| `--temperature` | 0.8 | 0 = greedy/deterministic; higher = more random |
| `--top-k` / `--top-p` | none | Top-k / nucleus filtering (e.g. `--top-p 0.9`) |
| `--repetition-penalty` | 1.0 | >1 discourages repeats; `--no-repeat-ngram-size N` bans repeated n-grams |
| `--seed` | 0 | RNG seed for reproducible sampling |
| `--byte-fallback` | off | Offline byte tokenizer — **toy configs only** |

**Sampling tips:** deterministic → `--temperature 0`; most coherent → `--temperature 0.6
--top-p 0.9`; more varied → higher temp + `--top-k 40`.

> **Expectation:** at ~100M params output is roughly grammatical English with weak semantics,
> and chat replies are *template-shaped but not reliably correct*. The POC goal is the learning
> curve, not answer quality.

### Apple Silicon MLX fast-kernel decode (`#535`)

On Apple Silicon (`MLXMambaModel`), custom MLX/Metal decode acceleration is **enabled by default**
with no extra flags:

- **Fused Metal decode kernels** (`src/model/metal_kernels.py`): `fused_conv_step`,
  `fused_ssm_recurrence` (Mamba-2), and `fused_gdn2_recurrence` (Option C GDN-2, with automatic
  fallback when `head_dim > 256`).
- **Zero-copy `SwitchGLU` MoE inference** (`src/model/mlx_backend.py`): uses zero-host-sync
  `mx.gather_mm` with zero-copy expert-weight view packing (`W[i]` / `W.swapaxes(-1, -2)`) for
  unquantized dense-linear MoE experts; quantized experts (`nn.QuantizedLinear`) automatically fall
  back to the standard quantized gather path.

To disable all custom MLX/Metal fast kernels dynamically at runtime for apples-to-apples A/B
benchmarking or debugging (maintaining fp32 `~1e-4` parity), set
`GORGON_DISABLE_MLX_FAST_KERNELS=1` (or the legacy alias `GORGON_DISABLE_METAL_FAST=1`):

```bash
# Baseline decode without custom MLX/Metal fast kernels:
GORGON_DISABLE_MLX_FAST_KERNELS=1 .venv/bin/python scripts/bench_train_step.py \
    --config config/code-small-moe.yaml --mode decode
```

See [`benchmarks.md`](benchmarks.md#python--mlx-fused-gdn-2-metal-kernel--switchglu-moe-decode-535)
for measured M1 Pro decode speedups and peak memory profiles.

### Stateful HTTP/SSE Model Server (`python -m src.serve.server`)

For programmatic clients and the cross-platform Rust harness (`gorgon-client`), [`src/serve/server.py`](../src/serve/server.py) exposes persistent SSM + hybrid KV sessions, streaming delta decode over SSE (with zero live LSP logit masking), and $O(1)$ turn-boundary `snapshot`/`rewind` over localhost TCP or a POSIX Unix domain socket:

```bash
.venv/bin/python -m src.serve.server \
    --config config/toy.yaml --byte-fallback \
    --host 127.0.0.1 --port 8080 --max-concurrent 8 --rewind-depth 32 --token-quantum 6
```

- **Multi-turn & post-rewind suffix prefill (`prefill_with_state`):** Fresh sessions call `ModelInterface.prefill`, while subsequent turns and post-rewind continuations call `ModelInterface.prefill_with_state` to ingest delta tokens in one parallel scan (falling back to token-by-token `step` only on legacy models without `prefill_with_state`).
- **Tier 1 token-quantum SSE interleaving & active-session pinning:** Concurrent SSE streams share `_ModelAffinityExecutor` in bounded `--token-quantum` slices (default `6`, `--token-quantum N` with `N >= 1`), releasing the worker thread between quanta so clients interleave without head-of-line blocking. Active streaming sessions are pinned (`SessionStore.pin`/`unpin`) so LRU eviction never drops an in-flight stream.
- **KV-aware memory budgeting (`GET /v1/model/info`):** Under `--memory-budget-mb`, `SessionStore` budgets both fixed per-session recurrent/Engram state and dynamic per-token attention KV cache bytes, evicting idle LRU sessions as KV caches grow. `GET /v1/model/info` reports `per_session_state_bytes`, `kv_cache_bytes_per_token`, `active_memory_bytes`, `memory_budget_bytes`, and `token_quantum`.

For full operator and integrator workflows — TCP/Unix-socket startup, `GET /v1/model/info` discovery, `POST`/`DELETE /v1/sessions`, multi-turn SSE `stream`, `snapshot`/`rewind` branching, and structured JSON error recovery — see [`runbooks/stateful-model-server.md`](runbooks/stateful-model-server.md).

### Cross-Platform Rust Harness & `gorgon` CLI (`harness/`)

- **Coding Agent & `gorgon` CLI (`gorgon-agent`, `gorgon-cli`):** For running one-shot coding tasks (`gorgon run`), interactive sessions (`gorgon repl`), and headless POC/MVP benchmarks (`gorgon benchmark --stage poc|mvp|all`) against `src/serve/server.py` (`--server`), local `gorgon-serve` (`--serve-url`), or `--openai-url`, plus SHA-256 read-before-write, atomic `write`, sandboxed `run_command`, anti-spin/oscillation debounce, compaction, planning, rewind-on-failure, `S*` test-time scaling, and the legacy `src/agent/` + `GorgonLSP` retirement note, see [`runbooks/rust-agent-cli.md`](runbooks/rust-agent-cli.md).
- **BPE Tokenizer & Shard Packer (`gorgon-tok` / `gorgon-tokenize`):** For building `gorgon-tokenize`, training 49,152-vocab standard HuggingFace `tokenizer.json` + `tokenizer_config.json` artifacts (`train` with Option A pretokenizer, 16 reserved special tokens including ChatML/reasoning/tool-call, `<|im_end|>` chat EOS, and optional `--picky-ios <float>`), encoding/decoding (`encode`/`decode`), measuring corpus stats (`stats`), packing `uint16` shards with FIM (`off`/`psm`/`spm`/`joint`) or repo-DAG manifests (`--repo-manifest`) from JSONL/text/Snappy Parquet, running the 3-OS golden SHA-256 parity gate, and the `GorgonTokenizer` retirement note, see [`runbooks/rust-tokenizer-packer.md`](runbooks/rust-tokenizer-packer.md).
- **Foundation Crates (`gorgon-tools`, `gorgon-client`):** For building, linting, and testing the native Rust workspace across Linux, macOS, and Windows — including `WorkspaceRoot` file tools, direct Docker/Podman Engine API & optional `--features wasi` sandboxes, `StatefulModelClient` SSE streaming, `IncrementalToolCallParser`, `RewindTree<T>`, and `OpenAiCompatClient` fallback — see [`runbooks/rust-harness-foundation.md`](runbooks/rust-harness-foundation.md).
- **Formal Protocol Verification & Kani Proofs (`CONF-9`):** For running Quint/Apalache bounded model checking on `harness/specs/stateful_serving.qnt`, replaying checked-in and live ITF traces against `src/serve/server.py` (`tests/test_quint_trace_replay.py`), running `cargo kani` on `gorgon-tools` and `gorgon-client`, and troubleshooting the `formal-verification` CI gate, see [`runbooks/formal-verification.md`](runbooks/formal-verification.md).

#### Running `gorgon` against `gorgon-serve` or `src/serve/server.py` (`#427`, `#429`, `#553`)

The `gorgon` binary (`harness/crates/gorgon-cli`) runs end-to-end coding sessions against either the local Rust/Burn server (`gorgon-serve` via `--serve-url`, OpenAI `/v1/chat/completions` + `delta.tool_calls` + prefix cache) or the stateful 5-endpoint Python server (`src/serve/server.py` via `--server`, default `http://127.0.0.1:8080`). `--server`, `--serve-url`, and `--openai-url` are mutually exclusive:

```bash
# 1. Against local `gorgon-serve` (`--serve-url`) with bounded timeouts:
(cd harness && cargo run --release -p gorgon-cli -- run \
    --prompt "Fix the off-by-one bug in src/lib.rs and verify with tests." \
    --workspace /path/to/repo \
    --serve-url http://127.0.0.1:8080 --model gorgon-0.1.0 \
    --turn-timeout-secs 60 --run-timeout-secs 300 --stream-idle-timeout-secs 30 \
    --transcript runs/agent-transcript.jsonl)

# 2. Against Python stateful server (`src/serve/server.py`, `--server`) with turn-boundary rewind:
(cd harness && cargo run --release -p gorgon-cli -- run \
    --prompt "Fix the off-by-one bug in src/lib.rs and verify with tests." \
    --workspace /path/to/repo \
    --server http://127.0.0.1:8080 --rewind-depth 16 \
    --turn-timeout-secs 60 --run-timeout-secs 300 --stream-idle-timeout-secs 30 \
    --transcript runs/agent-transcript.jsonl)

# 3. Enable `S*` execution-grounded test-time scaling on `gorgon run` (`--tts-candidates N`):
(cd harness && cargo run --release -p gorgon-cli -- run \
    --prompt "Fix the off-by-one bug in src/lib.rs and verify with tests." \
    --workspace /path/to/repo \
    --serve-url http://127.0.0.1:8080 --model gorgon-0.1.0 \
    --turn-timeout-secs 60 --run-timeout-secs 300 --stream-idle-timeout-secs 30 \
    --tts-candidates 4 --tts-debug-rounds 2 --tts-timeout-secs 300 \
    --tts-test-cmd "cargo test --quiet" \
    --tts-critic-url http://127.0.0.1:8081 \
    --transcript runs/tts-telemetry.jsonl)
```

Key CLI flags (`harness/crates/gorgon-cli/src/main.rs`):

| Flag | Scope | Default | Notes |
|---|---|---|---|
| `--server <URL>` | `run`, `repl`, `benchmark` | `http://127.0.0.1:8080` (implicit) | Stateful `src/serve/server.py` base URL; conflicts with `--serve-url` and `--openai-url` |
| `--serve-url <URL>` | `run`, `repl`, `benchmark` | none | Local `gorgon-serve` base URL (`/v1/chat/completions` + prefix cache); conflicts with `--server` and `--openai-url` |
| `--openai-url <URL>` | `run`, `repl`, `benchmark` | none | Stateless OpenAI-compatible base URL (fallback); conflicts with `--server` and `--serve-url` |
| `--turn-timeout-secs <SECS>` | `run`, `repl`, `benchmark` | none | Optional per-turn generation wall-clock timeout (`>= 1`) |
| `--run-timeout-secs <SECS>` | `run`, `repl`, `benchmark` | none | Optional overall per-run wall-clock timeout (`>= 1`) |
| `--stream-idle-timeout-secs <SECS>` | `run`, `repl`, `benchmark` | `30` (client default) | Optional SSE stream-idle timeout (`>= 1`; alongside `10s` connect and `120s` request timeouts) |
| `--effort <LEVEL>` | `run`, `repl` | none (server default) | Reasoning effort forwarded to `gorgon-serve` / OpenAI-compatible backends: `none`, `low`, `medium`, `high`, or `xhigh` (`#593`) |
| `--tts-candidates <N>` | `run` | `1` | Parallel `S*` candidates (`1` = disabled single-shot default; `4..=8` recommended; hard cap `8`) |
| `--tts-debug-rounds <N>` | `run` | `2` | Bounded compiler/test-guided iterative debugging rounds per `S*` candidate (`0..=3`) |
| `--tts-timeout-secs <SECS>` | `run` | `300` | Hard per-task wall-clock timeout in seconds for `S*` test-time scaling |
| `--tts-test-cmd <CMD>` | `run` | none | Optional public verification command executed inside each `S*` candidate sandbox (whitespace-separated argv) |
| `--tts-critic-url <URL>` | `run` | none | Optional `MODEL-11` auxiliary critic endpoint URL (`SERVE-6`, falls back gracefully if unavailable) |

- **Zero live LSP & exit codes:** `gorgon` registers `read`, `edit`, `write`, `glob`, `grep`, `run_command`, and `update_plan` (zero live LSP primitives). `gorgon run` exits `0` on completion, `2` on circuit-breaker / max-turns / timeout termination (`RunStatus::TimedOut`), and `1` on config/I/O error. When `--tts-candidates > 1`, `--transcript` appends structured `S*` JSONL telemetry and only the winning candidate's patch is applied atomically to `--workspace`.

#### `gorgon-serve` reasoning effort, `--mtp-max-ctx` & loop recovery (`#593`)

1. **Long-context `--mtp-max-ctx` tuning (`gorgon-serve`):**
   `gorgon-serve` defaults `--mtp-max-ctx` to `32768` tokens. When prompt + generated context exceeds `--mtp-max-ctx`, `SpeculativeDecoder` bypasses `Soft-MTP` drafting (`draft_mtp`) to save unified RAM/bandwidth at 64K–128K context while keeping zero-weight `SuffixDecoding` active. Pass `--mtp-max-ctx 0` to disable `Soft-MTP` drafting altogether:

```bash
(cd harness && cargo run --release -p gorgon-serve -- \
    --weights runs/gorgon-0.1.0/weights.safetensors \
    --tokenizer data/tokenizer/tokenizer.json \
    --model-id gorgon-0.1.0 --mtp-max-ctx 32768)
```

2. **Controlling reasoning effort & thinking budgets:**
   Default `reasoning_effort` levels map to thinking budgets: `none = 0`, `low = 2048`, `medium = 4096`, `high = 12288`, and `xhigh = unbounded`. Explicit per-protocol budgets take precedence over `reasoning_effort` when both are supplied.

   - **CLI & interactive REPL (`gorgon run` / `gorgon repl`):**
     ```bash
     # One-shot run with low reasoning effort:
     (cd harness && cargo run --release -p gorgon-cli -- run \
         --serve-url http://127.0.0.1:8080 --model gorgon-0.1.0 \
         --effort low --prompt "Summarize src/lib.rs")

     # Interactive REPL: inspect or change effort live without restarting:
     (cd harness && cargo run --release -p gorgon-cli -- repl \
         --serve-url http://127.0.0.1:8080 --model gorgon-0.1.0 --effort medium)
     # Inside REPL:
     #   /effort           -> prints current reasoning_effort
     #   /effort high      -> switches active session to high
     #   /effort default   -> clears explicit override (server default)
     ```
     Passing an invalid `/effort` argument prints an error message without exiting the REPL; passing an invalid `--effort` flag exits `1` before starting.

   - **HTTP protocol payloads (`gorgon-serve`):**
     - **OpenAI (`/v1/chat/completions`):** `reasoning_effort` (`"none" | "low" | "medium" | "high" | "xhigh"`) and/or explicit `thinking_budget` (non-negative integer).
     - **Anthropic (`/v1/messages`):** `thinking: { "type": "enabled" | "disabled", "budget_tokens": <int> }` and/or `reasoning_effort`.
     - **Google GenAI (`/v1beta/models/<id>:generateContent` & `:streamGenerateContent`):** `generationConfig.thinkingConfig.{thinkingBudget, thinkingLevel}` (`thinkingBudget: -1` = unbounded; `0` = disabled) and/or `generationConfig.reasoningEffort`.
     - **Error recovery:** Invalid effort levels or invalid budgets return HTTP `400 Bad Request` in that protocol's native error envelope; retry with one of `none | low | medium | high | xhigh` or a valid budget.

3. **Thinking-budget wrap-up, `ThinkLoopGuard`, and anti-spin wrap-up:**
   - **`thinking_budget == 0` (`none`):** Masks `<think>` entry during sampling so generation proceeds directly to answer text or tool calls.
   - **Positive budget exhaustion & `ThinkLoopGuard`:** When a positive thinking budget is exhausted inside `<think>`, or when `ThinkLoopGuard` detects repeated n-grams, repeated lines, or oscillating reconsideration clauses inside `<think>`, `gorgon-serve` deterministically injects `\n</think>\n` into both engine state and output stream (emitting structured `thinking_loop_detected` / `ThinkingLoopBreak` telemetry on loop breaks) and resumes normal decoding for a tool call or final answer.
   - **Agent anti-spin wrap-up (`gorgon-agent`):** Identical canonical `(tool, args, result)` tuples trigger a redirection warning at **`3`** consecutive repeats (`SpinLoopRedirect`) and a forced final-answer wrap-up turn at **`5`** consecutive repeats — stopping further tool execution and invoking the model once more to return a clean final answer instead of looping to `max_turns`.

### Embedding it in an app

The CLI is thin glue over portable primitives in [`src/serve/`](../src/serve/) (no MLX/torch).
Use them directly for multi-session serving with snapshot/rewind:

```python
import numpy as np
from functools import partial
from src.model.blocks import load_config
from src.model.mlx_backend import MLXMambaModel
from src.data.tokenize import load_olmo_tokenizer
from src.serve.sessions import SessionStore
from src.serve.sampling import sample
from src.serve.generate import generate

cfg = load_config("config/poc.yaml")
model = MLXMambaModel(cfg); model.load("runs/poc/weights.safetensors")
tok = load_olmo_tokenizer()
store = SessionStore(model, max_concurrent=8)          # LRU-evicted, constant RAM/session

store.create("user1")
ids = tok.encode("The history of ", add_special_tokens=False)
out = generate(store, "user1", ids,
               sampler=partial(sample, temperature=0.8, top_p=0.9, rng=np.random.default_rng(0)),
               to_numpy=lambda a: np.array(a),
               max_new_tokens=80, eos_id=tok.eos_token_id)
print(tok.decode(out))
```

`SessionStore` holds each conversation's recurrent state with bounded memory;
`SessionHistory` ([`src/serve/sessions.py`](../src/serve/sessions.py)) composes it with
`RewindTree` ([`src/serve/rewind.py`](../src/serve/rewind.py)) to snapshot/undo turns and branch
history — the "experimental snapshotting" the SSM's small fixed-size state makes cheap. That
composition is exactly what `--interactive` drives:

```python
from src.serve.sessions import SessionHistory

history = SessionHistory(store, "user1", max_depth=32)
history.commit_turn()                  # snapshot this turn boundary (get_state -> tree)
out = generate(store, "user1", ids, ..., prefill=False)   # extend the LIVE session
history.commit_turn()
history.rewind_turns(1)                # tree -> set_state: back to the previous boundary
```

`prefill=False` is required for turns after the first and after every rewind: `store.prefill`
seeds attention RoPE from position 0 and refuses a session that has consumed tokens or been
restored from a snapshot. All three modules are portable, so the same code runs unchanged on the
CUDA backend.

---

## 5. Evaluate (Tier-2 benchmarks)

Beyond the Tier-1 held-out perplexity (logged during training),
[`scripts/eval_olmes.py`](../scripts/eval_olmes.py) runs the **lm-evaluation-harness** (needs
the `[eval]` extra). It supports loglikelihood (multiple-choice) tasks and generative tasks
(via `generate_until`).

```bash
# Multiple-choice (set HF_DATASETS_TRUST_REMOTE_CODE=1 for piqa's loader)
HF_DATASETS_TRUST_REMOTE_CODE=1 .venv/bin/python scripts/eval_olmes.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --tasks hellaswag,arc_easy,arc_challenge,piqa --limit 500 --output runs/poc/eval_mc.json

# Generative (exercises the generate_until path)
HF_DATASETS_TRUST_REMOTE_CODE=1 .venv/bin/python scripts/eval_olmes.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --tasks gsm8k --limit 50 --output runs/poc/eval_gsm8k.json
```

`--limit N` caps examples per task (each is a batch-1 forward, so full sets are slow); omit for
a full run. At ~100M params scores sit near chance — **judge by "the harness runs end-to-end
and returns numbers,"** not leaderboard position. Long-context and retrieval probes live in
[`scripts/long_context.py`](../scripts/long_context.py) /
[`scripts/retrieval_probe.py`](../scripts/retrieval_probe.py) /
[`scripts/probes.py`](../scripts/probes.py) — these become the headline metric vs a same-size
Transformer once a student layout validates.

### Stage 2 Capacity Backbone A/B Gates: Block AttnRes (`#547`) & Stable LatentMoE (`#548`)

Two opt-in `MambaConfig` architecture knobs (design:
[`design/27-capacity-and-small-model-scaling.md`](design/27-capacity-and-small-model-scaling.md))
are implemented behind both MLX and CUDA backends with zero overhead when disabled. Production
`config/code-large-v2.yaml` remains **unchanged** (`use_block_attn_res: false`,
`moe_latent_dim: null`, `32 top-4`) pending Stage 2 A/B gate sign-off on GPU/M1 Pro full
small-rung.

- **Block Attention Residuals (`#547`):**
  - Config keys: `use_block_attn_res` (default `false`), `attn_res_block_size` (default `4`,
    positive integer), `attn_res_granularity` (`"layer"` default, or `"sublayer"` — requires
    `block_mode: "paired"`).
  - Run the 3-arm A/B gate (`baseline` vs. `layer` vs. `sublayer`, using
    `config/ablations/ablation-v2-attnres-{baseline,layer,sublayer}.yaml`):
    ```bash
    .venv/bin/python scripts/eval_attnres_ablation.py \
        --backend auto --steps 30 --seq-len 128 --prompt-len 128 \
        --decode-tokens 16 --trials 2 --seed 7 --out runs/attnres_gate.json
    ```
  - Emits a structured JSON `promote`/`reject` report checking held-out TypeScript val BPB,
    `src/eval/code_recall.py`, training step overhead (`< 4%`), and local `M=1` decode overhead
    (`< 2%`) without modifying `config/code-large-v2.yaml`.

- **Stable LatentMoE (`#548`):**
  - Config key: `moe_latent_dim` (default `null` = full-width `d_model` routed experts; when set,
    must satisfy `0 < moe_latent_dim < d_model` on a config with at least one MoE layer). Routes
    inputs via `d_model -> l` down-projection, runs routed experts in width `l`, applies
    post-aggregation `RMSNorm(l)` before `l -> d_model` up-projection, and keeps the router and
    `shared_experts` at full `d_model`.
  - Run the 2-arm matched-budget A/B gate (`baseline_32top4` vs. `latent_64top8` at `l = d // 2`,
    using `config/ablations/ablation-v2-latent-moe-{baseline,64top8}.yaml`):
    ```bash
    .venv/bin/python scripts/eval_latent_moe_ablation.py \
        --backend auto --steps 30 --seq-len 128 --prompt-len 128 \
        --decode-tokens 16 --trials 2 --seed 7 --out runs/latent_moe_gate.json
    ```
  - Emits a structured JSON `go`/`no_go` report checking held-out TypeScript val BPB,
    `src/eval/code_recall.py`, and local `M=1` decode throughput (`>= 0.90x` baseline) without
    modifying `config/code-large-v2.yaml`.

Recorded toy-rung Apple Silicon baselines and gate verdicts live in
[`benchmarks.md`](benchmarks.md#stage-2-small-rung-block-attnres--stable-latentmoe-ab-gates-547-548)
([`scripts/eval_attnres_ablation.py`](../scripts/eval_attnres_ablation.py),
[`scripts/eval_latent_moe_ablation.py`](../scripts/eval_latent_moe_ablation.py)).

### Stage 2 Selective Token Loss (`#549`) & Scaled INT8 Engram (`#550`)

Both Stage 2 Phase 2 capabilities are implemented behind the portable seam across MLX and CUDA
(design: [`design/27-capacity-and-small-model-scaling.md`](design/27-capacity-and-small-model-scaling.md),
[`design/19-engram-conditional-memory.md`](design/19-engram-conditional-memory.md)). Production
`config/code-large-v2.yaml` remains **unchanged** (`engram_table_size: 262139`, selective token
loss disabled by default) pending Stage 2 GPU/M1 Pro full small-rung A/B sign-off.

- **Selective Token Loss (`#549`):**
  - Config dataclass: `SelectiveLossConfig` (`src/train/selective_loss.py`, wired via
    `TrainConfig.selective_loss_*` fields in `src/train/loop.py`: `selective_loss_mode`,
    `selective_loss_keep_ratio`, `selective_loss_min_weight`, `selective_loss_weighting`,
    `selective_loss_temperature`, `selective_loss_ema_decay`, and `selective_loss_warmup_steps`)
    with `mode` (`"off"` default byte-identical, `"eslm"` online reference-free EMA excess loss,
    or `"rho1"` reference-scored excess loss), `keep_ratio` (default `0.6`), `weighting`
    (`"hard"` | `"soft"`), `min_weight`, `temperature`, `ema_decay`, and `warmup_steps`.
    Full-sequence Mamba-2 forward recurrence runs with zero token skipping, and controller state
    round-trips through exact checkpoint resume.
  - Run the 3-arm Stage 2 stability gate (`off` vs. `eslm` vs. `rho1`, using
    `config/ablations/ablation-v2-attnres-baseline.yaml` by default):
    ```bash
    .venv/bin/python scripts/eval_selective_loss_gate.py \
        --backend auto --steps 30 --seq-len 128 --batch-size 2 \
        --keep-ratio 0.6 --warmup-steps 3 --ema-decay 0.9 --seed 0 \
        --out runs/selective_loss_gate.json
    ```
  - Emits a structured JSON `promote:<arm>` / `reject:keep_off` verdict checking held-out
    TypeScript val BPB, `src/eval/code_recall.py` MRR, finite loss, gradient-norm stability,
    effective kept-token fraction, and step-time overhead without modifying
    `config/code-large-v2.yaml`.

- **Scaled Engram (`6% -> ~20%`) & Per-Row INT8 Table Export/Serving (`#550`):**
  - Export Engram tables to per-row symmetric INT8 (`--engram-scale-dtype float16|float32`,
    default `float16`) via [`scripts/quantize_checkpoint.py`](../scripts/quantize_checkpoint.py):
    ```bash
    # Quantize ONLY Engram tables to per-row symmetric INT8 (writes <weights>.engram_i8.safetensors by default):
    .venv/bin/python scripts/quantize_checkpoint.py \
        --weights runs/poc/weights.safetensors --engram-int8-only \
        --out runs/poc/weights.engram_i8.safetensors

    # Or combine per-row INT8 Engram tables with standard affine weight quantization:
    .venv/bin/python scripts/quantize_checkpoint.py \
        --weights runs/poc/weights.safetensors --bits 4 --head-bits 8 --engram-int8 \
        --out runs/poc/weights.q4_engram_i8.safetensors
    ```
  - Load and serve INT8 Engram tables without expanding them to FP32 in RAM on MLX or CUDA via
    `load_weights(..., keep_engram_int8=True)` (`src/train/checkpoint.py`):
    ```python
    from src.model.backend import get_backend
    from src.model.blocks import load_config
    from src.train.checkpoint import load_weights

    cfg = load_config("config/ablations/ablation-v2-engram-20pct.yaml")
    model = get_backend("auto").model_cls(cfg)
    load_weights(model, "runs/poc/weights.engram_i8.safetensors", keep_engram_int8=True)
    ```
  - Run the 3-arm Stage 2 Engram scaling & INT8 serving A/B gate (`engram_6pct` vs.
    `engram_20pct` vs. `engram_20pct_int8`, using `config/ablations/ablation-v2-engram-{6pct,20pct}.yaml`
    plus `1,048,573` scale accounting):
    ```bash
    .venv/bin/python scripts/eval_engram_scale_ablation.py \
        --backend auto --steps 30 --seq-len 128 --batch-size 2 \
        --trials 5 --decode-tokens 32 --seed 0 --out runs/engram_scale_gate.json
    ```
  - Emits a structured JSON `promote:engram_20pct_int8` / `reject:keep_6pct_baseline` verdict
    checking held-out TypeScript val BPB, `src/eval/code_recall.py`, INT8 vs. FP32 quality delta
    (`<= 2%` rel), and batch-1 decode latency overhead (`< 3.0%`) without modifying
    `config/code-large-v2.yaml`.

Recorded smoke-rung Apple Silicon baselines and gate verdicts live in
[`benchmarks.md`](benchmarks.md#stage-2-small-rung-selective-token-loss--scaled-int8-engram-ab-gates-549-550)
([`scripts/eval_selective_loss_gate.py`](../scripts/eval_selective_loss_gate.py),
[`scripts/eval_engram_scale_ablation.py`](../scripts/eval_engram_scale_ablation.py)).

### POC Post-Train & Wave 3a Diagnostic Code Suite (`scripts/eval_poc_post_train.py`, `#426`)

[`scripts/eval_poc_post_train.py`](../scripts/eval_poc_post_train.py) orchestrates
[`scripts/eval_code_suite.py`](../scripts/eval_code_suite.py) across `recall`, `needle`
(context lengths up to `32768` tokens), `fim`, and `external`, pairs results with an optional
MoE routing specialization report (`--routing-report`), evaluates the fail-closed Small-MoE
acceptance gate (`src/train/small_moe_run.py::verify_small_moe_acceptance()`), and writes
provenance-tracked JSON to `results/poc_post_train_eval.json` (override with `--output`).

```bash
# 1. Offline replay mode — gate an existing eval_code_suite.py JSON + routing report:
.venv/bin/python scripts/eval_poc_post_train.py \
    --suite-results results/poc_code_suite.json \
    --routing-report results/routing_specialization_poc.json \
    --output results/poc_post_train_eval.json

# 2. Live checkpoint mode — full 32k needle grid + Recall/FIM/External + routing gate:
.venv/bin/python scripts/eval_poc_post_train.py \
    --config config/code-small-moe.yaml \
    --checkpoint runs/poc_post_train/weights.safetensors \
    --backend cuda --tokenizer-json artifacts/tokenizer.json \
    --suites recall,needle,fim,external \
    --context-lens 512,1024,4096,16384,32768 \
    --depths 0.0,0.25,0.5,0.75,1.0 \
    --routing-report results/routing_specialization_poc.json \
    --output results/poc_post_train_eval.json --strict

# 3. Offline determinism smoke check (always fails closed with gate_status=STUB_ONLY):
.venv/bin/python scripts/eval_poc_post_train.py \
    --stub-model --byte-tokenizer --limit 2 --output /tmp/poc_stub_eval.json
```

- **Key flags:** `--config`, `--checkpoint` (`--weights`), `--backend {auto,mlx,cuda}`,
  `--tokenizer-json` / `--byte-tokenizer`, `--suites` (default `recall,needle,fim,external`),
  `--context-lens` (default `512,1024`; supports up to `32768`), `--depths` (default
  `0.0,0.25,0.5,0.75,1.0`), `--limit`, `--batch-size` (`4`), `--seed` (`0`), `--transcript`,
  `--suite-results`, `--routing-report`, `--min-mrr` (`0.15`), `--kill-pair` (`typescript,math`),
  `--kill-threshold` (`0.90`), `--output` (`results/poc_post_train_eval.json`), and `--strict`
  (exits `1` unless `accepted == true`).
- **Fail-closed gating:** missing recall MRR evaluates to `BLIND`, `--stub-model` runs evaluate
  to `STUB_ONLY`, and runs without a local 685M `code-small-moe.yaml` checkpoint record
  `hardware_pending: true`. Recorded results live in
  [`benchmarks.md`](benchmarks.md#poc-post-train-diagnostic-code-suite-scriptseval_poc_post_trainpy-426)
  (`results/poc_post_train_eval.json`).

### MTP Code-Completion Speculative Acceptance Benchmark (`scripts/eval_mtp_code_bench.py`, `#446` / `#356`)

[`scripts/eval_mtp_code_bench.py`](../scripts/eval_mtp_code_bench.py) measures native
Multi-Token Prediction speculative decoding (`src/serve/spec_decode.py::spec_decode(...,
use_mtp=True)`) on checked-in code-completion prompt sets (`humaneval_ts` →
`eval_sets/humaneval_ts/humaneval_ts.jsonl`, or `code_recall` →
`eval_sets/code_recall/fixture_repo.jsonl`), verifies exact token-for-token greedy equivalence
against unspeculated decoding (`--verify-greedy`, enabled by default), and writes structured
provenance to `results/mtp_code_benchmark.json` (override with `--output`).

```bash
# 1. Checkpoint mode — evaluate a trained MTP checkpoint (requires mtp_depth >= 1):
.venv/bin/python scripts/eval_mtp_code_bench.py \
    --config config/code-small-moe.yaml \
    --checkpoint runs/mtp_ckpt/weights.safetensors \
    --backend cuda --tokenizer-json artifacts/tokenizer.json \
    --eval-set humaneval_ts --max-new 32 --gamma 1 --verify-greedy \
    --output results/mtp_code_benchmark.json

# 2. Local Soft-MTP mode — deterministically train a small checkpoint on clean-license fixtures
#    (eval_sets/code_recall/fixture_repo.jsonl) and benchmark on humaneval_ts:
.venv/bin/python scripts/eval_mtp_code_bench.py \
    --backend mlx --byte-tokenizer --eval-set humaneval_ts --limit 20 \
    --train-local-steps 120 --mtp-depth 1 --mtp-soft-kl-weight 1.0 \
    --max-new 32 --gamma 1 --seed 42 --verify-greedy \
    --output results/mtp_code_benchmark.json
```

- **Key flags:** `--config`, `--checkpoint` (`--weights`), `--backend {auto,mlx,cuda}`,
  `--eval-set {humaneval_ts,code_recall}` (default `humaneval_ts`), `--eval-path`, `--limit`,
  `--max-prompt-tokens` (`128`), `--byte-tokenizer` / `--tokenizer-json` (`--tokenizer-bin`),
  `--max-new` (`32`), `--gamma` (`1`), `--seed` (`42`), `--verify-greedy` / `--no-verify-greedy`
  (default enabled), `--train-local-steps` (`0`), `--mtp-depth` (`1`), `--mtp-soft-kl-weight`
  (`1.0`), `--local-lr` (`3e-3`), `--save-checkpoint`, `--output`
  (`results/mtp_code_benchmark.json`), and `--strict-60pct` (exits `1` if `accept_rate <= 0.60`).
- **No silent fallback:** configs or models with `mtp_depth < 1` (or missing `mtp_blocks`) fail
  fast rather than falling back to prompt-lookup drafting. Recorded baseline results and `#356`
  claim reconciliation live in
  [`benchmarks.md`](benchmarks.md#mtp-code-completion-speculative-acceptance-benchmark-scriptseval_mtp_code_benchpy-446--356)
  and [`design/21-p0-p1-training-and-quantization-upgrades.md`](design/21-p0-p1-training-and-quantization-upgrades.md)
  (`results/mtp_code_benchmark.json`).

---

## Local Rust training harness (`gorgon-train`)

`harness/crates/gorgon-train` is a zero-Python Rust/Burn training and benchmarking CLI supporting
CPU (`default`), Apple Silicon Metal (`--features metal`), and NVIDIA CUDA (`--features cuda`).
During training, `gorgon-train` uses 3D-packed MoE weights with fused CubeCL permute/unpermute
kernels, while exporting legacy per-expert `experts.{e}.{gate,up,down}.weight` safetensors
checkpoints compatible with `gorgon-serve`.

### Single-GPU and multi-GPU DDP benchmarking (`gorgon-train bench`)

`gorgon-train bench` measures cold-start latency, steady-state throughput, per-stage DDP timing,
and optional single-rank loss parity:

```bash
# Single-device or multi-rank CPU / Apple Silicon Metal benchmark (LocalHostBackend):
(cd harness && cargo run --release -p gorgon-train -- bench \
    --config ../config/toy.yaml --shard ../data/split/train.bin \
    --backend cpu --world-size 2 --grad-accum 2 --comm-backend host \
    --bucket-mb 64 --warmup-steps 2 --bench-steps 10 --batch-size 4 \
    --verify-parity --json-out ../runs/bench_cpu_ddp.json)

# Apple Silicon Metal host-backend benchmark:
(cd harness && cargo run --release -p gorgon-train --features metal -- bench \
    --config ../config/toy.yaml --shard ../data/split/train.bin \
    --backend metal --world-size 2 --comm-backend auto \
    --json-out ../runs/bench_metal_ddp.json)

# CUDA 2xGPU BF16 DDP benchmark via safe CubeNcclBackend (--comm-backend auto -> nccl):
(cd harness && cargo run --release -p gorgon-train --features cuda -- bench \
    --config ../config/code-small-moe.yaml --shard ../data/split/train.bin \
    --backend cuda --precision bf16 --cuda-device 0 \
    --world-size 2 --grad-accum 1 --comm-backend auto --bucket-mb 64 \
    --warmup-steps 2 --bench-steps 10 --batch-size 4 \
    --verify-parity --json-out ../runs/bench_cuda_2gpu.json)
```

- **CLI flags (`harness/crates/gorgon-train/src/main.rs`):** `--config`, `--shard`,
  `--backend <cpu|metal|cuda>` (default `cpu`), `--precision <fp32|bf16>` (default `fp32`; `bf16`
  requires `--backend cuda`), `--cuda-device` (default `0`; ranks bind `cuda_device + r`),
  `--world-size` (default `1`; `>1` enables multi-rank DDP), `--grad-accum` (default `1`),
  `--comm-backend <auto|nccl|host>` (default `auto` -> `cube-nccl` via `CubeNcclBackend` on CUDA,
  `local-host` via `LocalHostBackend` on CPU/Metal; `nccl` fails fast on non-CUDA backends),
  `--bucket-mb` (default `64`; contiguous all-reduce bucket target), `--warmup-steps` (`2`),
  `--bench-steps` (`10`), `--batch-size` (`4`), `--seed` (`0`), `--verify-parity` (compares
  multi-rank DDP loss against a 1-rank `grad_accum * world_size` reference; tolerance `1e-3` in
  `fp32`, `5e-2` in `bf16`), and `--json-out <path>`.
- **`DdpBenchReport` fields (`--json-out`):**
  - **Latency:** `first_step_ms`, `mean_step_ms`, `p50_step_ms`, `p95_step_ms`.
  - **Per-stage breakdown (mean ms):** `fwd_bwd_ms` (forward/backward), `pack_ms` (gradient bucket
    packing), `comm_ms` (collective all-reduce), `unpack_ms` (gradient unpacking), `opt_ms`
    (optimizer step), and `comm_overhead_pct` (`(pack_ms + comm_ms + unpack_ms) / mean_step_ms * 100`).
  - **Throughput & bus bandwidth:** `global_tokens_per_sec`, `per_gpu_tokens_per_sec`, `grad_bytes`,
    `algbw_gbps` (`grad_bytes / comm_s / 1e9`), and `busbw_gbps` (`algbw_gbps * 2 * (world_size - 1) / world_size`).
  - **Convergence & parity:** `first_loss`, `last_loss`, `parity_max_loss_diff`, and `parity_passed`
    (`null` when `--verify-parity` is unset or `--world-size 1`).

### Multi-GPU DDP training (`gorgon-train train`) & checkpoint souping (`gorgon-train soup`)

`gorgon-train train` shares the same zero-`unsafe` `CubeNcclBackend` + hoisted static `BucketPlan`
pipeline when `--world-size > 1` (`--comm-backend auto` selects `cube-nccl` on CUDA and
`local-host` on CPU/Metal), and `gorgon-train soup` averages multiple portable `weights.safetensors`
checkpoints in `f64` (copying `<inputs[0]>.config.json` automatically for `gorgon-serve`):

```bash
# Multi-GPU CUDA BF16 training with CubeNcclBackend + 64 MB gradient buckets:
(cd harness && cargo run --release -p gorgon-train --features cuda -- train \
    --config ../config/poc.yaml --shard ../data/split/train.bin \
    --backend cuda --precision bf16 --world-size 2 --grad-accum 2 \
    --comm-backend auto --bucket-mb 64 --out-dir ../runs/rust-ddp)

# Uniform or weighted checkpoint soup (writes atomic F32 safetensors + .config.json sidecar):
(cd harness && cargo run --release -p gorgon-train -- soup \
    --inputs ../runs/decay-1/weights.safetensors ../runs/decay-2/weights.safetensors \
    --weights 0.4 0.6 --output ../runs/soup/weights.safetensors)
```

---

## Local Rust model server (`gorgon-serve`, `#552`, `#669`)

`harness/crates/gorgon-serve` is a zero-Python, single-binary Rust inference server powered by
**Burn `0.21` + CubeCL `0.10`** (`BurnGorgonEngine`) for portable Gorgon `0.1.0` `.safetensors`
+ `.config.json` checkpoints and frozen HuggingFace `tokenizer.json` files (workspace
`unsafe_code = "forbid"` across `harness/`; the legacy Candle backend was retired in `#669`):

```bash
# Build with Burn + CubeCL GPU acceleration (produces `./harness/target/release/gorgon-serve`):
(cd harness && cargo build --release --features metal -p gorgon-serve --bin gorgon-serve) # Apple Silicon Metal (`metal` aliases `burn-metal`)
(cd harness && cargo build --release --features cuda -p gorgon-serve --bin gorgon-serve)  # Linux/Windows CUDA (`cuda` aliases `burn-cuda`)
(cd harness && cargo build --release -p gorgon-serve)                                     # CPU-only (`default = ["burn-cpu"]`)

# Launch on Apple Silicon Metal using a release bundle directory
# (pass `--spec-max-k 0` for pure greedy decode):
./harness/target/release/gorgon-serve \
    --bundle runs/releases/0.1.0 --device metal --port 8080

# Pure greedy decode (disables speculative decoding):
./harness/target/release/gorgon-serve \
    --bundle runs/releases/0.1.0 --device metal --port 8080 --spec-max-k 0

# Direct Cargo launch with explicit weights/tokenizer paths (pass `--config <path.config.json>`
# if the sidecar is not co-located with `--weights`):
(cd harness && cargo run --release -p gorgon-serve -- \
    --weights ../runs/v2/weights.safetensors \
    --tokenizer ../data/tokenizer/tokenizer.json \
    --host 127.0.0.1 --port 8080 --device cpu \
    --model-id gorgon-0.1.0 --cache-entries 64 --quantum-tokens 6 \
    --spec-max-k 3 --moe-spec-budget 8)
```

CLI flags (`harness/crates/gorgon-serve/src/main.rs`): `--engine` (`burn`, default `burn`;
retained for script compatibility), `--bundle <dir>` (auto-resolves `weights.q4.safetensors` or
`weights.safetensors` and `tokenizer.json`), `--weights`, `--config` (optional sidecar override),
`--tokenizer`, `--host` (`127.0.0.1`), `--port` (`8080`), `--unix-socket <path>` (preferred for
local RLVR offload on Linux/macOS), `--rlvr-only` (serves only `/v1/rlvr/rollout_group`,
`/v1/admin/{reload_weights,sleep,wake}`, and `/healthz` without `--tokenizer`),
`--rlvr-weights-root <dir>` (allowlist root confining `/v1/admin/reload_weights` and
`/v1/admin/wake` `weights_path`/`config_path`; defaults to the canonical parent directory of
`--weights` or `--bundle`), `--device` (`cpu|metal|cuda`), `--dtype` (`f32|f16|bf16`, defaults to
`f16` on Metal/CUDA and `f32` on CPU), `--model-id` (`gorgon-0.1.0`; also reported by
`GET /healthz` alongside `"status": "ok"|"sleeping"`), `--cache-entries` (`64`),
`--quantum-tokens` (`6`), `--spec-mode` (`pld-then-mtp`; options `off`, `pld`, `pld-then-mtp` / `mtp-fallback`, `mtp-only`), `--prompt-lookup-min` (`2`), `--prompt-lookup-max` (`8`), `--spec-max-k` / `--num-speculative-tokens` (`3`; `0..=16`, `0` disables speculative decoding for pure greedy decode), `--moe-spec-budget` (`8`; applied when `K >= 3`), `--mtp-max-ctx` (`32768`), and `--parity-fixture <dir>`.

**Measured Apple M1 Pro Metal performance (`BurnGorgonEngine`):** `78.13 tok/s` sustained decode
and `~3.2 GiB` GPU packed W4A16/W8A16 footprint (no weight materialization) with zero Python
runtime dependency. Full profiling numbers and provenance are recorded in
[`benchmarks.md`](benchmarks.md) and [`results/burn_throughput.json`](../results/burn_throughput.json).

Connecting external coding-agent harnesses & clients (`#668`):
- **OpenCode (Phase 3 — OpenAI Chat Completions, `@ai-sdk/openai-compatible`):**
  Save `opencode.json` in your workspace (or `~/.config/opencode/opencode.json`):
  ```json
  {
    "$schema": "https://opencode.ai/config.json",
    "provider": {
      "gorgon": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Gorgon Local",
        "options": {
          "baseURL": "http://127.0.0.1:8080/v1",
          "apiKey": "local"
        },
        "models": {
          "gorgon-0.1.0": {
            "name": "Gorgon 0.1.0 (Local Burn)"
          }
        }
      }
    },
    "model": "gorgon/gorgon-0.1.0"
  }
  ```
  Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`. Supports
  `max_completion_tokens`, `tool_choice` (`none`/`auto`/`required`/named function),
  `parallel_tool_calls`, `stream_options.include_usage` (dedicated trailing `choices: []` usage
  chunk), multi-frame `delta.tool_calls` streaming, `tool_call_id -> name` ChatML resolution,
  `developer` role messages, null-tolerant optional fields, and JSON-string-safe `</tool_call>`
  parsing.
- **Claude Code (Phase 2 — Anthropic Messages):**
  ```bash
  export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
  export ANTHROPIC_API_KEY="local"
  export ANTHROPIC_MODEL="gorgon-0.1.0"
  claude
  ```
  Endpoints: `POST /v1/messages` and `POST /v1/messages/count_tokens` (`{"input_tokens": N}`).
  Supports `thinking.type` (`enabled`/`disabled`/`adaptive`), `tool_choice`
  (`auto`/`any`/`none`/`tool`/`disable_parallel_tool_use`), array-encoded `tool_result.content`
  with `is_error` preservation, `tool_use_id -> name` ChatML resolution, and chunked
  `input_json_delta` streaming.
- **Antigravity / Gemini CLI (Phase 1 — Google GenAI `v1beta`):**
  ```bash
  export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8080"
  export GEMINI_API_KEY="local"
  ```
  Endpoints: `GET /v1beta/models`, `POST /v1beta/models/{model}:generateContent`,
  `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`,
  `POST /v1beta/models/{model}:countTokens` (aliases any `gemini-*` model slug, honors
  `toolConfig.functionCallingConfig` (`AUTO`/`ANY`/`NONE`/`allowedFunctionNames`), round-trips
  optional `functionCall`/`functionResponse` `id` and opaque `thoughtSignature`, and supports
  `responseMimeType: "application/json"` + `responseSchema`).
- **Generic OpenAI-compatible SDKs:**
  Point `OPENAI_BASE_URL="http://127.0.0.1:8080/v1"` and `OPENAI_API_KEY="local"` at the same
  `/v1/chat/completions` endpoint.

Live local-weights E2E codebase-edit verification (requires materialized `0.1.0` bundle at
`runs/releases/0.1.0/` containing `weights.q4.safetensors` or `weights.safetensors`,
`.config.json`, and `tokenizer.json`; not checked into git):
```bash
# 1. Start local Burn server on Metal (or `--device cuda` / `--device cpu`):
./harness/target/release/gorgon-serve \
    --engine burn --bundle runs/releases/0.1.0 --device metal --port 8080

# 2. Verify health + model listing:
curl -sf http://127.0.0.1:8080/healthz && curl -sf http://127.0.0.1:8080/v1/models

# 3. Drive a multi-turn read -> edit -> verify session from OpenCode, Claude Code, or Antigravity
#    using the configs above. For deterministic CI/offline wire-protocol verification without local
#    weights, run:
(cd harness && cargo test -p gorgon-serve --test http_protocols)
```

Cross-language Python → Rust fp32 parity verification (`<= 1e-4` rel across dense fp32 and W4A16 + INT8 Engram checkpoints):
```bash
# End-to-end pytest harness (exports tiny fixtures and invokes `gorgon-serve --parity-fixture`):
.venv/bin/python -m pytest tests/test_gorgon_serve_parity.py -q

# Direct CLI run against an exported fixture directory (Burn + CubeCL):
(cd harness && cargo run -p gorgon-serve -- --parity-fixture /path/to/fixture-dir)

# Zero-cloud-cost synthetic 0.1.0 E2E seam test (#576):
# Drives mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr -> quantize_checkpoint.py (W4A16 + INT8 Engram)
# -> Rust/Burn gorgon-serve (--parity-fixture + live HTTP) -> native gorgon CLI with 0 missing keys
# and <= 1e-4 rel fp32 logit parity:
.venv/bin/python -m pytest tests/test_e2e_synthetic_010_seam.py -q
```

### Bounded External Plan Delegation & Adaptive `S*` TTS (`gorgon run`, `#600`, `#601`)

External orchestrators can delegate bounded steps to `gorgon run` with `--step-file <step.json>`
(or `--plan-file <plan.md>`) and `--json-result`, locking checklist structure under
`PlanningPolicy::ExternalLocked`, enforcing 3-tier write-scope & non-destructive test-ratchet
guards, and emitting a machine-readable JSON terminal envelope (`status`, `plan_progress`,
`touched_files`, `git_diff`, `verify_exit_code`, `verify_stderr_tail`). Adding `--tts-adaptive`
with `--tts-candidates N` runs Candidate 0 first and escalates to the remaining `N - 1`
candidates only if verification fails:

```bash
./harness/target/release/gorgon run \
    --step-file step.json \
    --json-result \
    --workspace . \
    --serve-url http://127.0.0.1:8080 \
    --tts-candidates 4 \
    --tts-adaptive
```

---

## Troubleshooting

- **`mlx not found`** — you're not on Apple Silicon, or not using the venv interpreter. Use
  `.venv/bin/python` (the `[mlx]` extra installs only on Apple Silicon). On a CUDA host use
  `--backend cuda` with the `[cuda]`/`[cuda-fast]`/`[cuda-fla]` extras.
- **Empty / immediate-EOS generation** — ensure prompts are encoded with
  `add_special_tokens=False` (the CLI does this); appending EOS makes the model stop at once.
- **Swapping / slow steps near the RAM ceiling** — drop to `--batch-size 8 --grad-accum 16` (or
  lower); the run is resume-safe, so stop and resume if it thrashes.
- **`transformers`/HF warnings** ("PyTorch not found", "clean_up_tokenization_spaces",
  unauthenticated Hub) — harmless; only the tokenizer is needed.
