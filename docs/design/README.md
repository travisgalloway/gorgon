# Design docs

Why **Gorgon** (the SSM / Transformer MoE hybrid code model) is built the way it is. These files explain the **design
choices and their rationale** — the *what* and *why*. The POC core (M1–M7), the **CUDA
backend (M8, A40-verified — that run predates the M12 MoE/fp8/8-bit paths, which have not
been exercised on it)**, and the **post-training machinery (M9, SFT/DPO/GRPO)** are
implemented and verified; the M1–M8 milestones were tracked in
[issue #2](https://github.com/travisgalloway/gorgon/issues/2). The **active program is M12 — the
from-scratch SSM / Transformer MoE hybrid code model** ([issue #198](https://github.com/travisgalloway/gorgon/issues/198));
see topic 13 below. (The earlier M10 distillation program, #65, was dropped 2026-07-19 — reserve
under [`../reserve/`](../reserve/10-distillation.md).) For the
project overview, see the root [`README.md`](../../README.md); for end-to-end commands
(install → data → train → serve/chat → eval) see [`../usage.md`](../usage.md), for the
cloud (R2 + multi-provider RunPod / Shadeform / Vast.ai / SkyPilot / Colab) runbook see [`../infrastructure.md`](../infrastructure.md), and for the
local dev loop (one-command validation, small training configs) see
[`../local-development.md`](../local-development.md).

Every claim here is sourced from a docstring or config comment in the code, with a
`src/...` or `config/...` path so you can jump to the source of truth.

## Topics

1. [Architecture: the hardware seam](01-architecture-seam.md) — one abstraction
   (`ModelInterface`) isolates MLX/CUDA so everything above it stays portable.
2. [Model: the Mamba block + selective SSM](02-model-ssm.md) — block dataflow,
   Mamba-2/SSD scalar-A (per-head) init, load-bearing per-head dt-bias, the SSD
   chunked-matmul scan, recurrence, gradient checkpointing.
3. [Conformance: fp32 parity](03-conformance.md) — forward-vs-step and
   backend-vs-backend equivalence checks, and why they run in fp32.
4. [Data pipeline](04-data-pipeline.md) — uint16 packing, the OLMo tokenizer,
   disjoint val split, the mmap loader.
5. [Training](05-training.md) — backend-free loop, the `scripts/train.py` driver,
   LR schedule, gradient accumulation, grad clipping, dynamic fp16 loss scaling,
   gradient checkpointing, and the two-concern checkpoint split.
6. [Smoke gate & eval](06-smoke-gate-and-eval.md) — why resume-exactness is *the*
   gate, and val perplexity as the success metric.
7. [Configs & locked decisions](07-configs-and-decisions.md) — `toy.yaml` /
   `poc.yaml` in full, plus the precision benchmark and sizing math.
8. [Corpus pipeline](08-corpus-pipeline.md) — the clean-license data flow: `datatrove`
   stages, the common schema, R2 storage layout, RunPod topology, and the optional standalone
   Rust R2 accelerator (`extensions/gorgon-io/`, `#609`). The reusable foundation for
   the M12 corpus (Essential-Web + Stack-v2, #193).
9. [Hybrid architectures](09-hybrid-architectures.md) — why the model is a Mamba-2
   hybrid (config-gated attention) and how it sizes.
10. **[Distillation → moved to reserve](../reserve/10-distillation.md)** — the M10 distillation
    design record (distil a ~1B hybrid from a frozen `Qwen/Qwen3-4B-Thinking-2507` teacher).
    **Dropped 2026-07-19**; kept under [`../reserve/`](../reserve/10-distillation.md) as history.
11. [Post-training](11-post-training.md) — instruct SFT → reasoning-trace SFT → optional
    tool-use → GRPO, the chat-template invariant. Design record; the M12 arms are #101/#103.
12. [LSP-in-the-loop (measurement + assessment)](12-lsp-in-the-loop.md) — the `tsc`-in-the-loop
    repair harness (#199), its measurement, and the **arc-level assessment**: a validated
    clean-rate tool (0.887→0.962) that leaves functional pass@1 flat (0.503) — the recorded
    rationale for demoting the LSP signal to secondary.
13. **[The M12 code model — Mamba-2 hybrid MoE + SSI](13-code-model-moe.md)** — the **live
    program** (#198): the MHM spine (49,152-vocab BPE — ported to Rust `gorgon-tok` in `#468`,
    migrated to HF `tokenizer.json` + Option A single-digit pretokenizer in `#543`, corpus sweep `#545` → Essential-Web + Stack-v2 corpus `#544`/`#546`
    → Loss-Free/ID Balancing MoE `#213`/`#491` **done** → CUDA MoE + FSDP2/EP `#214`/`#271`/`#288`/`#480`
    **done** → AST-FIM/WSD curriculum/evals `#215`/`#216`/`#221`/`#490` **done** → paired v2 backbone
    `config/code-large-v2.yaml` frozen in `#489`, see topic 24 & 27) and the secondary SSI
    structural-signal fold (`#225`/`#226`/`#227`/`#230`).
14. [The native inference + training engine (Swift + MLX)](14-inference-engine.md) — the M13
    engine (#163): prefill-via-scan, quantization, speculative decoding, the Swift train step +
    checkpoint I/O, and the B1–B4 investigation behind **Swift/MLX, Mac-first**. Results ledger:
    [docs/benchmarks.md](../benchmarks.md) (#170).
15. [The SSI measurement contract](15-ssi-measurement-contract.md) — **done** (#225): the M1–M5
    rules every SSI arm (#226/#227/#230) must satisfy — one variable per arm, ≥3 seeds + paired
    McNemar/sign-test/Wilcoxon, repo-level contamination split with a logged manifest,
    availability-vs-use null arms, and the ten-hatch shared escape-hatch lint gate.
16. [Target Configuration Matrix: POC to MVP](16-target-configuration-matrix.md) — the deployment
    & context roadmap: Mac-trained POC (~100M, 64k window), CUDA-trained POC (~1B active, 128k
    window), and CUDA-trained MVP (~4B active, 128k–256k window) across Native FP16/BF16 and
    Mixed Precision W4 + KV8. Operational procedures: [`../runbooks/e2e-training-eval-serving.md`](../runbooks/e2e-training-eval-serving.md).
17. [Agent harness: execution loop, compaction & discovery](17-agent-harness.md) — the M12 agent harness
    architecture (#349, #350, #366, #367): autonomous ReAct loop, staged context compaction (T4:
    soft elision + hard summarization), two-stage web search, in-turn caching, and anti-spin breakers.
18. [Containerized execution sandbox](18-container-sandbox.md) — isolated execution backend
    (Docker/Podman, #353): ephemeral container lifecycles, workspace filesystem mounting,
    resource/timeout limits, and seamless toggling between local subprocess and containerized
    execution for agent tools and RLVR verifiers.
19. [Engram conditional memory](19-engram-conditional-memory.md) — **implemented (`#461`)**, config-gated
    (`use_engram`) $N$-gram hashed lookup memory adapted for Gorgon's Mamba-2 Hybrid MoE:
    deterministic `uint64` multi-head prime hashing, boundary-safe `reset_mask` handling,
    context-aware RMSNorm gating, `forward`/`step` state parity, and AdamW/Muon routing (`0.1.0+` `20%` scaling target in topic 27).
20. [Cross-platform harness & stateful model seam](20-cross-platform-harness.md) — **shipped (Phases 1–4, `#465`–`#468`)**
    Linux/Windows/macOS Rust harness (`gorgon-agent`, `gorgon-tools`, `gorgon-client`, `gorgon-tok`) decoupled
    from pluggable stateful model servers via streaming HTTP/SSE + $O(1)$ SSM `snapshot`/`rewind`,
    keeping `src/lsp/` strictly in Python RLVR training.
21. [P0 & P1 training, MoE, RLVR & quantization upgrades](21-p0-p1-training-and-quantization-upgrades.md) —
    adopted 2025–2026 upgrades before MVP pretraining: GSPO + DAPO dynamic sampling,
    Drop-Upcycling, Global-Batch / Quantile Balancing, Polar Express + MuonClip (`QK-clip`),
    Engram, Quamba2/MambaQuant W4+KV8 rotations, and Soft-MTP.
22. [Phase-rotated Gated DeltaNet-2 hybrid (Option C)](22-gdn2-phase-hybrid.md) — future
    backbone ablation candidate fusing GDN-2's decoupled erase/write delta rule with Mamba-3's
    complex/RoPE phase rotation and trapezoidal discretization behind a 2-mixer (`GDN-2` + `MLA`)
    architecture.
23. [Model architecture verification strategy](23-model-verification-strategy.md) — 4-stage
    empirical verification ladder (autograd/causality & FSDP2/EP grad parity, step-0/$\mu$P
    coordinate checks, Parity/$S_5$ state-tracking synthetics, 3-point IsoFLOP gates) paired with
    lightweight non-Lean formal tools (`Quint`, `Kani`, `jaxtyping`, `Hypothesis`, `Herbie`; `#480`–`#485`).
24. [2024–2026 architecture research review & v2 recommendations](24-architecture-research-review.md) —
    **implemented (`#487`–`#491`, `#462`)** pre-cloud revision plan: exclude Mamba `in_proj`
    from Muon, fix GSPO clip bounds (`3e-4`–`4e-4`) + add Rollout Routing Replay (R3) & SAPO,
    froze paired `[Mixer + MoE]` v2 (`config/code-large-v2.yaml`: `d_model=1536`, `28L`, `d_state=128`, `32 top-4`, SDPA Output
    Gating + QK-Norm, Engram `[2, 14]`), adopted Tree-sitter AST-FIM + 3-stage WSD annealing soup, and
    forbade plain Hadamard rotations on Mamba-2 W4+KV8.
25. [2025–2026 training, RLVR & serving frameworks audit](25-training-and-serving-frameworks-audit.md) —
    build-vs-buy ecosystem audit (`#531`–`#536`, `#436`): keep Gorgon's core loop, RLVR trainer, and
    single hardware seam; adopt `flash-linear-attention` (FLA), `torchao`, benchmark-gated `SonicMoE`,
    `Trackio`, `Inspect AI` / `EvalPlus` / `Multi-SWE-bench`, and optional `SkyPilot`; borrow async
    RLVR queue + TIS/R3 patterns and `mlx-lm` GDN/SwitchGLU kernels; defer `llama.cpp` / `vLLM v1`
    export plugins to post-MVP.
26. [Local Candle model server (`gorgon-serve`)](26-local-candle-serving-harness.md) — headless,
    high-performance Rust/Candle inference server (`harness/crates/gorgon-serve`) exposing Gorgon 0.1.0
    directly to external coding agents (Antigravity/Gemini GenAI protocol first, then Claude
    Anthropic `/v1/messages` and ChatGPT/OpenAI `/v1/chat/completions`) with a turn-boundary prefix
    state cache, native `EngramBlock`, on-device MoE routing, Stage 4 RLVR grouped rollout offload
    (`/v1/rlvr/rollout_group`, `/v1/admin/{reload_weights,sleep,wake}`, `#608`), fused Mamba-2
    kernels, and `mistralrs-quant` W4 MoE.
27. [Capacity & low-parameter scaling plan (`0.1.0+`)](27-capacity-and-small-model-scaling.md) —
    adopted Stage 2 ablation gates and Stage 4/6 multipliers for scaling active/inactive capacity
    without bloating local size: `Block AttnRes` (`~43K` params, `1.25×` compute efficiency),
    `Engram 6% → ~20%` (`~1.07B` INT8 host-RAM/`mmap`), `Stable LatentMoE` (`d→d/2`, `64 top-8`
    A/B), `Rho-1`/`ESLM` selective token loss, clean-license `AZR`/`SDPO` self-play, and `S*`
    execution-grounded test-time selection (explicitly rejecting NVMe MoE streaming, expert
    merging, and token-level early-exit `MoR` on Mamba-2).

> **The live program is topic 13** (M12, [#198](https://github.com/travisgalloway/gorgon/issues/198)):
> a from-scratch Mamba-2 hybrid **MoE code model** with the structural-signal (SSI) fold as a
> secondary axis (topic 12 is its measurement record + assessment). Topics 8/9/11 are reusable
> **foundation** (corpus pipeline, hybrid-architecture sizing, post-training design). Topic 10 (the
> M10 distillation design record, epic #65) was **dropped 2026-07-19** and moved to
> [`../reserve/`](../reserve/10-distillation.md); its **machinery was removed from the tree**
> (#189/#248 — recoverable via git history), so only the design record survives. The from-scratch
> pretraining in 08 remains a production reserve (#75). Topic 14 is the **parallel M13 track**
> (#163) — the native Swift/MLX engine — which runs alongside M12 rather than gating it.

## Locked decisions at a glance

| Decision | Choice | Why | Source |
|---|---|---|---|
| Hardware isolation | one seam (`ModelInterface`) | clean MLX→CUDA migration | `src/model/interface.py` |
| Token storage | uint16/uint32 packing (per vocab, #90) | uint16 when vocab < 65536, uint32 at/above it (the M12 code BPE is uint16; the reserve Qwen3 vocab 151,669 is uint32). The Rust `gorgon-tokenize pack` emits this same layout (`#468`) | `src/data/pack.py` (Python), `harness/crates/gorgon-tok` (M12 code path) |
| Tokenizer (POC) | `allenai/OLMo-7B-hf` (vocab 50280) | fits uint16; matches AI2 for comparison | `src/data/tokenize.py` |
| Embedding | tied (input = output) | ~38M of ~100M budget at POC scale | `config/poc.yaml` |
| dt-bias init | inverse-softplus, log-uniform (per head) | **load-bearing** — model can't learn recall without it | `src/model/mlx_backend.py` |
| Selective SSM | Mamba-2 / SSD, scalar A per head | matmul scan; ~62× faster than diagonal-A at poc scale | `src/model/mlx_backend.py` |
| Selective scan | SSD chunked matmul (default 64) | scalar-A matmul form; overflow-safe by construction | `src/model/mlx_backend.py` |
| Memory at depth | gradient checkpointing | recompute layers in backward; fits the 24-layer poc backward in 32 GB | `config/poc.yaml` |
| Precision (poc) | fp16 + loss scaling | ~18% faster than bf16 on Metal (M1 benchmark) | `config/poc.yaml` |
| Precision (toy/smoke) | fp32 | exact, reproducible resume | `config/toy.yaml` |
| Conformance | compare in fp32, ~1e-4 rel | bf16 epsilon (~8e-3) too large to be meaningful | `src/conformance/` |
| Checkpoints | portable weights + separate resume bundle | weights port across backends; optimizer state doesn't need to | `src/train/checkpoint.py` |
| Success metric | held-out val perplexity (Tier-1) | a smoothly decreasing curve *is* the POC goal | `src/eval/val_loss.py` |
| OLMES / lm-eval | implemented (Tier-2); scores near chance at POC scale | loglikelihood + generative tasks run end-to-end | `src/eval/olmes_adapter.py` |
| Build method (M12) | **from-scratch** Mamba-2 hybrid **MoE** code model (not distillation) | model quality is the primary axis; MoE = capability per active param | `docs/design/13-code-model-moe.md` |
| Tokenizer (M12) | **own byte-level BPE — Rust `gorgon-tok`** (`harness/crates/gorgon-tok`, `#468`; HF `tokenizer.json` + Option A single-digit pretokenizer in `#543`, sweep in `#545`) | 3-OS bit-identical (macOS, Linux, Windows), `#![forbid(unsafe_code)]`, uint16, 49,152 vocab, 16 reserved special tokens, parallel/Picky BPE trainer; retired `swift/Sources/GorgonTokenizer` (`#468`) | `docs/design/13-code-model-moe.md`, `docs/design/20-cross-platform-harness.md` |
| Model sizes (M12 / v2) | small ablation rungs (`code-small-dense` / `code-small-moe`) + **frozen v2 MVP `config/code-large-v2.yaml`**: paired `d_model=1536`, `28L`, `d_state=128`, `32 top-4 + 1 shared`, Engram `[2, 14]` → **`1.14B` active / `4.84B` backbone / `5.11B` total** | **Superseded v1 `768d/56L` Large A in `#489`:** from-scratch wider paired MoE beats Drop-Upcycled `768d/56L` at 50B–70B tokens (`D2/D1 = 25–35×`). FSDP2/EP (`#271`, `#288`, `#480`) are shipped; `0.1.0+` capacity gates (`Block AttnRes`, `Engram ~20%`, `LatentMoE`) are tracked in topic 27 | `config/code-large-v2.yaml`, `docs/design/24-architecture-research-review.md`, `docs/design/27-capacity-and-small-model-scaling.md` |
| Structural signal (M12, secondary) | LSP/opengrep as measurement + training signal (SSI) | validated clean-rate tool, functional ceiling found; #225/#226/#227/#230 | `docs/design/13-code-model-moe.md` |
| SSI measurement contract | M1–M5: one variable/arm, ≥3 seeds + paired stats, repo-level split, null arms, ten-hatch lint gate | prevents confounded arms and reward hacking from reading as a win (#225) | `src/eval/ssi_contract.py`, `docs/design/15-ssi-measurement-contract.md` |
| Data framework | `datatrove` + R2 + RunPod | builds the M12 corpus (Essential-Web + Stack-v2, #193) + reserve data. For the M12 code corpus, Python **cleans** (→ `cleaned.jsonl`); Rust `gorgon-tokenize pack` **tokenizes+packs** (`#468`) | `docs/design/08-corpus-pipeline.md`, `docs/design/20-cross-platform-harness.md` |
| Native engine (superseded) | **Rust/Candle (`gorgon-serve`, `#552`)** — legacy `swift/engine/` (M13) superseded | zero-Python 3-OS native serving and profiling live in `harness/crates/gorgon-serve` (`design/26`); `swift/engine/` retained only as historical reference | `docs/design/26-local-candle-serving-harness.md`, `docs/design/14-inference-engine.md` |
| Build method (reserve) | **distillation** from a frozen teacher — Qwen3 vocab, `Qwen/Qwen3-4B-Thinking-2507`, ~1B student | M10 program, **dropped 2026-07-19**; machinery built then pruned from the tree (#189/#248), design record kept as history | `docs/reserve/10-distillation.md` |
| Sandboxed execution (M12) | Docker / Podman CLI with resource & timeout guards | environmental isolation for untrusted rollouts and verifiers (arXiv:2609.20804) | `src/runtime/sandbox.py`, `docs/design/18-container-sandbox.md` |
| Live LSP vs. RLVR | **LSP strictly in RLVR training; tools for live ops** | LSP logit masking hit a flat pass@1 ceiling; removes live `tsserver`/`VocabTrie` from user-facing harness | `docs/design/12-lsp-in-the-loop.md`, `docs/design/20-cross-platform-harness.md` |
| Cross-platform harness | **Rust workspace (`harness/`) + stateful HTTP/SSE seam** | single static binary for Linux/Windows/macOS (`gorgon-agent`, `gorgon-tools`, `gorgon-client`, `gorgon-tok`); $O(1)$ SSM `snapshot`/`rewind` over pluggable servers | `docs/design/20-cross-platform-harness.md` |
| P0/P1 model & training upgrades | **GSPO, Drop-Upcycling, Quantile Balancing, Polar Express + MuonClip, Engram, Quamba2 W4+KV8, Soft-MTP** | 2025–2026 drop-in upgrades adopted before the 50B–70B MVP pretraining run | `docs/design/19-engram-conditional-memory.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md` |
| Future backbone candidate | **Option C: Phase-Rotated GDN-2 + MLA** | 2-mixer ablation candidate (`recurrent_mixer: "gdn2"`) gated on small-rung `code_needle.py` win over Mamba-2 | `docs/design/22-gdn2-phase-hybrid.md` |
| Model verification | **4-stage empirical ladder + Quint / Kani / `jaxtyping` / Hypothesis / Herbie** (no continuous Lean CI mirror) | matches frontier LLM practice; closes autograd/FSDP2/GDN-2/protocol blind spots without theorem-prover CI tax (`#480`–`#485`) | `docs/design/23-model-verification-strategy.md` |
| 2024–2026 research review (`v2` plan) | **Paired `1536d/28L` `d_state=128` + Gated GQA, Muon `out_proj`-only, R3+SAPO/GSPO (`3e-4`), AST-FIM, KLT+Smooth-Fused W4+KV8** | closes pre-cloud design risks caught against Granite 4.0, Nemotron-H/3, Qwen3-Next, GDN-2, Muon Meets Mamba, R3/SAPO, and MambaQuant (`#487`–`#491`, `#462`) | `docs/design/24-architecture-research-review.md` |
| Ecosystem frameworks audit | **Keep custom core/seam + adopt leaf libs (`FLA`, `torchao`, `Trackio`, `SkyPilot`, `Inspect AI`, `mlx-lm` kernels)** | preserves custom hybrid SSM/MoE + dual CUDA/MLX parity while harvesting 2025–2026 kernel/RLVR/ops wins (`#531`–`#536`, `#436`) | `docs/design/25-training-and-serving-frameworks-audit.md` |
| Local model server (`gorgon-serve`) | **Pure Rust `candle-core` + `mistralrs-quant` W4A16 (`harness/crates/gorgon-serve`, post-Stage 3/4)** | zero-Python 3-OS serving for Antigravity/Gemini CLI (GenAI first), Claude Code (Anthropic), and OpenAI clients with turn-boundary SSM/KV prefix cache + ReplaySSM + cascaded `SuffixDecoding`→`Soft-MTP` | `docs/design/26-local-candle-serving-harness.md` |
| Capacity & small-model scaling (`0.1.0+`) | **Block AttnRes + Engram `~20%` (INT8) + LatentMoE A/B + Rho-1/ESLM + AZR/SDPO + S\* selection** (no NVMe MoE streaming, no expert merging, no `MoR` on SSM) | increases active expressivity and inactive capacity within the `~3–4 GB` local footprint and 50B–70B token budget while preserving `>= 250 tok/s` decode | `docs/design/27-capacity-and-small-model-scaling.md` |
| Versioning | **Semantic Versioning 2.0.0 (`0.1.0` first E2E release) in lockstep across Python & Rust** | `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml` stay synchronized; **`0.1.0`** marks the first hardware-verified end-to-end trained and post-trained Gorgon release served through the Rust/Candle harness (`gorgon-serve` + `gorgon`), replacing the legacy `"Gorgon 0.1.0"` moniker | `CHANGELOG.md` |
