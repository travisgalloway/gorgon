# Gorgon — SSM / Transformer MoE Hybrid Code Model

A from-scratch, **SSM / Transformer Mixture-of-Experts (MoE) hybrid** code model
architected behind **one hardware seam** supporting both **CUDA** and **MLX** backends, paired
with a cross-platform **Rust agent harness & BPE tokenizer** (`harness/`). The current program (**M12 / v2**) uses a paired `[Mixer + MoE]` Mamba-2 backbone with 4 Gated GQA attention layers (`14.3%`) for cross-file recall, sparse `32 top-4 + 1 shared` MoE FFNs, and `Engram` conditional $N$-gram memory (`config/code-large-v2.yaml`: **`1.14B` active / `4.84B` backbone / `5.11B` total** trained from scratch on a clean-license multilingual Essential-Web + Stack-v2 corpus with AST-FIM and its own 49,152-vocab BPE). A **secondary axis** uses language-server / static-analysis diagnostics strictly as RLVR reward signals during post-training. See [`docs/design/24-architecture-research-review.md`](docs/design/24-architecture-research-review.md), [`docs/design/27-capacity-and-small-model-scaling.md`](docs/design/27-capacity-and-small-model-scaling.md), and [issue #198](https://github.com/travisgalloway/gorgon/issues/198).

> The earlier **M10 distillation program** (distil a ~1B student from a frozen
> `Qwen/Qwen3-4B-Thinking-2507` teacher) was dropped 2026-07-19; its code was removed from the tree
> (#189) and its design record is kept under [`docs/reserve/`](docs/reserve/10-distillation.md). The from-scratch
> OLMo pretrain path is complete and stays in reserve.

**Usage:** [`docs/usage.md`](docs/usage.md) — end-to-end commands (install → data →
train → serve/chat → eval). **Roadmap:** [`docs/roadmap.md`](docs/roadmap.md) — full
lifecycle (`Local Dev → Local Testing → Cloud CUDA Train → Post-Train/RLVR → Full Model & Rust Harness Test`).
**Cloud:** [`docs/infrastructure.md`](docs/infrastructure.md) — running the data + training
pipeline on object storage + rented GPUs (R2 + RunPod).
**Design & rationale:** [`docs/design/`](docs/design/README.md) · **Specs:** [`openspec/`](openspec/config.yaml) · **Changelog & SemVer (`0.1.0`):** [`CHANGELOG.md`](CHANGELOG.md) (Python `pyproject.toml`/`src/__init__.py` and Rust `harness/Cargo.toml` versions stay in lockstep; pre-1.0 uses `0.y.z` with `MINOR` for milestone/arch/API changes and `PATCH` for fixes/docs; `1.0.0` marks the first hardware-verified end-to-end trained Gorgon v2 release).

> **Licensing note.** This project keeps its training corpus entirely **third-party/non-Claude**
> (Essential-Web, Stack-v2, Wikipedia, etc.). Anthropic's Usage Policy restricts training a model
> on *Claude's own* inputs/outputs — a different thing than using Claude Code as a coding
> assistant to build this pipeline, which is what happens here. No Claude-generated text enters the
> training corpus (this must hold for any M12 SSI reward / SFT data too). See [`AGENTS.md`](AGENTS.md)
> ("Hard Boundaries") and [`docs/reserve/10-distillation.md`](docs/reserve/10-distillation.md) for the
> standing guardrail and reserve M10 teacher-license record.

---

## TL;DR — what is this?

**The model.** Gorgon is a small language model built on a **hybrid SSM / Transformer**
architecture. Where a normal Transformer re-reads the whole conversation for every new word (a
cost and memory footprint that grow with length), a state-space model keeps a small fixed-size
running summary and updates it one token at a time. That means **constant memory per generated
token and no growing KV cache** — it stays fast and memory-efficient on local hardware, even for
long inputs (whole files, long reasoning traces). Pure state-space models are weak at _exact_
recall (copying a variable name, quoting a number), so Gorgon is a **hybrid**: it mixes in a
_few_ attention layers (roughly one in eight) to recover precise lookup where it matters — math
and code.

**How it's built.** Gorgon is a **code model trained from scratch**. To get strong capability
per parameter it uses a **Mixture-of-Experts (MoE)** (`32` routed experts `top-4` + `1` shared expert) paired with **Engram** $O(1)$ conditional $N$-gram memory. It is **multilingual across programming languages**, trained with **Tree-sitter AST fill-in-the-middle** on a 3-stage WSD curriculum (`config/code-large-v2.yaml`: `1.14B` active / `5.11B` total; small rungs are used for local Stage 2 ablations before the 50B–70B cloud run).

**The intended process, in order:**

1. **Build the corpus + tokenizer** — a general multilingual code+text mixture (Essential-Web +
   Stack-v2) and Gorgon's own 49,152-vocab byte-level BPE (`harness/crates/gorgon-tok`, emitting standard HF `tokenizer.json` + `tokenizer_config.json` in `#543`; corpus freeze in `#545`). Python cleans the corpus and the
   native Rust tokenizer packs cleaned Parquet shards directly into `uint16` binary shards.
2. **Build the MoE architecture & harness** — Loss-Free/ID Balancing router, the CUDA and MLX backends,
   AST fill-in-the-middle, a 3-stage WSD length curriculum, and the evals (bits-per-byte is the primary metric).
3. **Sweep small designs, then run** — cheaply ablate architecture and `v2+` capacity upgrades (`Block AttnRes`, `Engram 6% → 20%`, `Stable LatentMoE`, `Rho-1`) on small rungs, then train the frozen `code-large-v2.yaml` backbone from scratch on cloud GPUs.
4. **Run it anywhere** — serve it over the stateful HTTP/SSE seam (`CUDA` or `MLX` backends)
   with the cross-platform Rust harness, where constant-memory SSM state pays off.

Alongside this, a **secondary axis** asks whether feeding a language server's diagnostics into
generation helps — a validated way to raise type-cleanliness, though (so far) not functional
correctness; see [`docs/design/13-code-model-moe.md`](docs/design/13-code-model-moe.md).

This is a **proof of concept**: success is a smoothly improving learning curve plus a clear
local-hardware win (context length and tokens/sec that a same-size Transformer can't match), not a
leaderboard score. The tracker is [issue #198](https://github.com/travisgalloway/gorgon/issues/198).

---

## The seam (most important rule)

All hardware-specific code lives behind `src/model/interface.py` (`ModelInterface`).
Everything above it — `data/`, `train/`, `serve/`, `eval/`, `conformance/`, `lsp/`, `runtime/` — is portable
Python that **never imports MLX, PyTorch, or bitsandbytes**. Only the 8 backend modules in `src/model/` —
`cuda_backend.py`, `cuda_train_step.py`, `cuda_muon.py`, `cuda_distributed.py`, `mlx_backend.py`,
`mlx_train_step.py`, `metal_kernels.py`, and `mlx_lm_adapter.py` — touch a hardware library. `tests/test_import_guard.py`
enforces this.

`ModelInterface`: `forward` (parallel training path) · `step` (recurrence inference path) ·
`init_state` · `get_state`/`set_state` · `save`/`load` · `config`.

## Layout

```
config/                    model dims + run params (single source of truth)
  toy.yaml toy-hybrid.yaml toy-moe.yaml toy-muon.yaml   tiny smoke/correctness configs
  small.yaml                                 ~2.6M byte-vocab, fast local iteration
  poc.yaml  poc-small.yaml                   ~127M / ~97M from-scratch POC rungs (OLMo vocab, fp16)
  poc-qwen.yaml                              ~205M Qwen2.5-vocab run — COMPLETE (val-ppl 75.7)
  1b.yaml                                    ~1B from-scratch target (OLMo vocab, bf16, CUDA)
  student-1b.yaml                            ~1B distillation student (reserve; also the uint32 packing fixture)
src/model/                 interface (seam) · blocks (config + hybrid/MoE gating) · mlx/cuda backends
src/data/                  download · tokenize (olmo/qwen3/qwen25) · pack(uint16/uint32) · split · loader
                           corpus · shard (doc-boundary bounds) · storage (R2 layout)
                           sft_*/dpo_*/reasoning_* (post-training corpora)
swift/engine/              Apple-only Swift/MLX inference engine (GorgonEngine, gorgon-parity,
                           gorgon-generate, gorgon-bench, gorgon-train; invokes Rust gorgon-tokenize)
src/train/                 loop · schedule (warmup+cosine, WSD) · checkpoint · loss_scale
                           sft · dpo · grpo · verifiers
src/eval/                  val_loss (Tier-1) · olmes_adapter (Tier-2 lm-eval) · long_context · probes
src/conformance/           forward_step_parity · backend_parity · doc_boundary_parity (fp32 guards)
src/serve/                 sessions · rewind · sampling · generate · spec_decode · server (HTTP/SSE seam)
harness/                   cross-platform Rust workspace (`gorgon-tools`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`, `gorgon-tok` / `gorgon-tokenize`) — Linux/macOS/Windows
scripts/train.py           pretrain driver       scripts/generate.py   serve + chat CLI
scripts/smoke_test.py      milestone-4 gate
scripts/sft.py dpo.py rlvr.py   post-training    scripts/eval_olmes.py lm-eval harness
tests/                     unit tests
docs/usage.md              usage guide   docs/infrastructure.md  cloud runbook   docs/design/  rationale
```

## Status

The POC core (M1–M9), CUDA and MLX backends, native tokenizer, and agent/sandbox pipelines are
**code-complete and CI-verified**, with local hardware benchmarks confirming the long-context
SSM-hybrid win (`docs/benchmarks.md`). **Current priorities (see [`docs/roadmap.md`](docs/roadmap.md)):**

1. **Shipped Pre-Cloud Foundations (`#440`–`#491`, `#531`–`#535`):** Pre-cloud durability/security fixes, `config/code-large-v2.yaml` paired `[Mixer + MoE]` backbone (`1536d/28L`, Gated GQA, Engram, Soft-MTP, Polar Express MuonClip, ID Balancing, GSPO/SAPO/R3 + async verifier queue, FLA Triton + MLX GDN/SwitchGLU kernels, Trackio + SkyPilot) are code-complete and CI-verified ([`design/24`](docs/design/24-architecture-research-review.md), [`design/25`](docs/design/25-training-and-serving-frameworks-audit.md)).
2. **Stage 2 `v2+` Capacity & Efficiency Ablation Gates ([`docs/design/27`](docs/design/27-capacity-and-small-model-scaling.md)):** Small-rung A/B checks for `Block AttnRes`, scaled `Engram` (`6% → ~20%` INT8), `Stable LatentMoE` (`64 top-8` at `d/2`), and `Rho-1`/`ESLM` selective token loss before launching Stage 3 cloud runs.
3. **Cross-Platform Rust Harness & Local Serving ([`docs/design/20`](docs/design/20-cross-platform-harness.md), [`docs/design/26`](docs/design/26-local-candle-serving-harness.md)):** Single native Rust workspace (`harness/`) for **Linux, Windows, and macOS** (`gorgon-agent`, `gorgon-tools`, `gorgon-client`, `gorgon-tok` — Phases 1–4 shipped, `#465`–`#468`) talking to pluggable stateful model servers over streaming HTTP/SSE + $O(1)$ SSM `snapshot`/`rewind`, plus the specified headless Candle local model server (`gorgon-serve`) for Antigravity/Gemini CLI, Claude Code, and OpenAI clients. **`src/lsp/` stays strictly in Python RLVR training** (never shipped in the user-facing harness).
4. **Frozen HF Tokenizer, 50B–70B Cloud Pretraining & Post-Training (`#543`–`#546`, `#424`–`#438`):** Standard HF `tokenizer.json` + Option A pretokenizer (`#543`) and stream-partitioned stage extraction, bounded AST-FIM packing, official-docs ingestion, and atomic manifest-last R2 publication (`#544`) shipped; freeze vocab & pack the 50B–70B R2 corpus (`#545`–`#546`), run real multi-GPU CUDA pretraining, SFT + GSPO/AZR RLVR + DPO, and full-model E2E verification.

| Milestone | State |
|---|---|
| 1–9 Core POC, CUDA/MLX & Post-Training | **code-complete & CI-verified** (benchmarks recorded in `docs/benchmarks.md`) |
| 10 Distillation | **dropped 2026-07-19** (code removed `#189`; reserve record in `docs/reserve/10-distillation.md`) |
| 12 MHM Code Model & Upgrades | **active** — P0/P1 upgrades ahead of real 50B–70B cloud CUDA runs (`#430`–`#436`) |
| 13 Cross-Platform Rust Harness | **code-complete & CI-verified** — stateful server seam + 5-crate Rust `harness/` (`gorgon-tools`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`, `gorgon-tok`) across `Linux`/`Windows`/`macOS`, retiring `swift/Sources/GorgonLSP/`, `swift/Sources/GorgonTokenizer/`, and Python `src/agent/` |

**Reserve — M10 distillation (dropped 2026-07-19; code removed #189).** The frozen-teacher
machinery (teacher/student-init/staged-loss modules, manifest parser, sweep table,
`scripts/distill.py`) was **removed from the tree** (#189, recoverable via git history); the
design record and run playbook are kept under [`docs/reserve/`](docs/reserve/path-b-run.md).

**Two training paths (both reserve now).** The original **from-scratch pretrain** path
(`scripts/train.py`, OLMo tokenizer, uint16) is complete and validated — the POC's foundation and
production-reserve route ([#75](https://github.com/travisgalloway/gorgon/issues/75)). The
**distillation** path (Qwen3 tokenizer, uint32, `config/student-1b.yaml`) is reserve. M12 trains a
new code model from scratch on its own BPE.

## Hybrid architecture

The backbone is **Mamba-2 / SSD** (scalar A per head; chunked-matmul scan) + gradient
checkpointing — migrated from Mamba-1 for training throughput/memory. "Hybrid" means a small
fraction of layers are **causal attention** instead of Mamba, config-gated by `attn_every`
(layer `i` is attention iff `(i+1) % attn_every == 0`; Jamba-style ~1 attention layer per 8).
Optional **sparse MoE** FFN layers are likewise gated by `moe_every` / `n_experts` / `top_k`.
Both are off by default (pure Mamba) and live behind the seam. Sizing and the attention-fraction
sweep are in [`docs/design/09-hybrid-architectures.md`](docs/design/09-hybrid-architectures.md);
the M12 MoE code-model plan is in
[`docs/design/13-code-model-moe.md`](docs/design/13-code-model-moe.md), and the reserve
distillation rationale in [`docs/reserve/10-distillation.md`](docs/reserve/10-distillation.md).

Reference configs: `config/poc.yaml` = d_model 768 / 24 layers / d_state 16 / head_dim 64 (24
heads) / seq 1024 / ~3B tokens / OLMo vocab (pure Mamba). `config/student-1b.yaml` = d_model
2048 / 28 layers / d_state 128 / `attn_every` 8 / seq 8192 / Qwen3 vocab 151,669 / bf16 (the
~1B distillation student — a sweep seed, not a locked size; the 36-layer teacher's depth is
bridged by the adaptive Mamba-in-the-Llama init mapping). `config/toy*.yaml` are tiny fp32 smoke configs (`toy-hybrid` adds an
attention layer; `toy-moe` adds MoE). Conformance compares **fp32** at ~1e-4 rel.

## Experimental snapshotting — session rewind

The SSM carries a **small, fixed-size explicit state** per session, which makes whole-session
**snapshot / rewind** cheap and exact at turn boundaries — a feature that's awkward on a
KV-cache Transformer. Two portable primitives in [`src/serve/`](src/serve/) (no MLX/torch):

- **`SessionStore`** ([`src/serve/sessions.py`](src/serve/sessions.py)) — maps `session_id →`
  that session's recurrent state, with **constant memory per session**
  (`max_concurrent ≈ memory_budget / per_session_state`). Sessions run independently; no
  cross-session coupling.
- **`RewindTree`** ([`src/serve/rewind.py`](src/serve/rewind.py)) — snapshots the full
  cross-section of state at each turn as a node in a tree; `rewind` to any retained node makes
  it the new branch point, so a later `commit` **forks history** there. Retained nodes are
  LRU-capped (states are uniform size, so a flat count is the right budget). It rewinds the
  running summary in the fixed state — not exact per-token recall (an architectural limit, not
  a bug).

See the embedding example in [`docs/usage.md`](docs/usage.md#embedding-it-in-an-app). Because
both are portable, the same code runs unchanged on the CUDA backend.

## Quickstart

```bash
# Linux / CUDA host (primary training backend; runs CPU-only for conformance too):
pip install -e ".[dev,data,cuda]"        # base CUDA backend (pure-PyTorch)
pip install -e ".[dev,data,cuda-fast]"   # + mamba-ssm Triton scan + causal-conv1d

# Optional MLX backend (supported behind the same ModelInterface seam):
pip install -e ".[dev,data,mlx]"

pytest                            # runs portable + installed backend suites (missing backends skip)

# Data pipeline offline smoke (no network/tokenizer):
python -m src.data.download --dummy --out data/raw --max-docs 2000
python -m src.data.tokenize --in data/raw/dummy.txt --out data/ids.npy --byte-fallback
python -m src.data.pack --in data/ids.npy --out data/packed.bin
python -m src.data.split --packed data/packed.bin --out data/split --val-tokens 2000
```

For a **real corpus** and the full train → serve → eval flow, see
[`docs/usage.md`](docs/usage.md); for the **cloud** (R2 + RunPod) pipeline, see
[`docs/infrastructure.md`](docs/infrastructure.md). To **validate every stage locally** in one
offline command — and for the small local-training configs (`config/small.yaml`,
`config/poc-small.yaml`) — see
[`docs/local-development.md`](docs/local-development.md):

```bash
scripts/local_validate.sh      # data → smoke gate → small.yaml train  (M10 distill/teacher stages removed with #189)
```

Run the smoke gate (the M4 gate) to confirm the backend, training loop, and exact-resume all
pass before scaling:

```bash
python scripts/smoke_test.py --data data/split
```

### Scale run (from-scratch pretrain)

[`scripts/train.py`](scripts/train.py) is the from-scratch run driver: config → model → data →
loop, with fp16 dynamic loss scaling, gradient accumulation, JSONL metrics, periodic
checkpoints, and held-out val-perplexity. The recommended `config/poc.yaml` invocation (and the
one-time ~3B-token data prep) is recorded as comments in that file. Sketch:

```bash
# ... data prep into data/split (see config/poc.yaml comments and docs/usage.md) ...
python scripts/train.py --config config/poc.yaml --data data/split --out runs/poc \
    --total-tokens 3000000000 --batch-size 32 --grad-accum 4
# resume after an interruption (auto-detects runs/poc/resume if --resume omitted):
python scripts/train.py --config config/poc.yaml --data data/split --out runs/poc \
    --total-tokens 3000000000 --batch-size 32 --grad-accum 4 --resume runs/poc/resume
```

**POC success = a smoothly decreasing `val_perplexity` in `runs/poc/metrics.jsonl`** with a
stable `grad_norm` — not a benchmark score.

### Distillation (reserve — dropped 2026-07-19, code removed #189)

The M10 distillation program is no longer active and its code (distillation corpus, teacher
loader, student init, staged loss, manifest parser, sweep table) was **removed from the tree**
(#189). The design record and run playbook are preserved under
[`docs/reserve/10-distillation.md`](docs/reserve/10-distillation.md); the code is recoverable from
git history if the program is ever revived.

### Post-training (M9)

Once a base exists, instruction-tune, preference-align, and RL-polish it:

```bash
python scripts/sft.py  --config config/poc.yaml --data data/sft  --init runs/poc/weights.safetensors --out runs/sft
python scripts/dpo.py  --config config/poc.yaml --data data/dpo  --init runs/sft/weights.safetensors --out runs/dpo
python scripts/rlvr.py --config config/poc.yaml --init runs/sft/weights.safetensors --problems math.jsonl --out runs/rlvr
```

### Serve & chat (M7)

[`scripts/generate.py`](scripts/generate.py) is the CLI front-end over the trained weights —
completion and an instruction-template chat REPL:

```bash
# completion
python scripts/generate.py --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --prompt "Water is a chemical compound that " --max-new-tokens 80 --temperature 0.7 --top-p 0.9
# chat REPL (Ctrl-D to exit)
python scripts/generate.py --config config/poc.yaml --weights runs/poc/weights.safetensors --chat
```

At ~100M params expect roughly grammatical English, weak semantics — the goal is the learning
curve, not answer quality. See [`docs/usage.md`](docs/usage.md) for flags, sampling tips, and
embedding the generation core in an app, [`docs/runbooks/stateful-model-server.md`](docs/runbooks/stateful-model-server.md)
for the stateful HTTP/SSE model server workflows (`python -m src.serve.server`),
[`docs/runbooks/rust-agent-cli.md`](docs/runbooks/rust-agent-cli.md) for operating the standalone
cross-platform Rust coding agent and `gorgon` CLI (`gorgon run`, `gorgon repl`, `gorgon benchmark`),
[`docs/runbooks/rust-tokenizer-packer.md`](docs/runbooks/rust-tokenizer-packer.md) for training BPE
tokenizers and packing `uint16`/FIM/repo-DAG shards with Rust `gorgon-tokenize`,
[`docs/runbooks/rust-harness-foundation.md`](docs/runbooks/rust-harness-foundation.md) for building,
testing, and integrating the foundation Rust harness crates (`harness/`: `gorgon-tools` & `gorgon-client`), and
[`docs/runbooks/formal-verification.md`](docs/runbooks/formal-verification.md) for running Quint/Apalache
stateful-protocol verification, Python ITF trace replay, and bounded `cargo kani` Rust proofs.

### Eval (M6, Tier-2)

[`scripts/eval_olmes.py`](scripts/eval_olmes.py) runs the lm-evaluation-harness
(`pip install -e ".[eval]"`) over loglikelihood and generative tasks:

```bash
HF_DATASETS_TRUST_REMOTE_CODE=1 python scripts/eval_olmes.py \
    --config config/poc.yaml --weights runs/poc/weights.safetensors \
    --tasks hellaswag,arc_easy,arc_challenge,piqa --limit 500
```

Scores sit near chance at this scale — judge by "the harness runs end-to-end."
