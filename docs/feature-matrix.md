# Feature matrix

The single view of what exists and how far along it is. One table per capability area,
matching `docs/design/`. IDs are **stable** — use them in issue titles, test names and
`docs/test-plan.md`, which mirrors this file row for row.

**The per-layer columns are this repo's seam, not the generic UI/API/Data split.**
`docs/design/01-architecture-seam.md` is the architectural rule everything else obeys, so the
layers that make a half-sliced capability visible here are: **Portable** (above the seam —
`src/data`, `src/train`, `src/serve`, `src/eval`, `src/conformance`, `src/lsp`), **MLX** and
**CUDA** (the two backends behind `ModelInterface`), and **Swift** (the native `swift/` and
`swift/engine/` packages, outside the Python seam entirely). A cell is `done`, `none`, or `n/a`.

Status is one of `Planned`, `In progress`, `Shipped`, `Deprecated` — nothing else, and nothing
meaning *partially done*; that state lives in the per-layer columns. A capability reaches
`Shipped` only when its full definition of done passes.

Last audited 2026-09-23 (`/audit`, whole repo); updated 2026-12-19 for Rust harness/tokenizer retirements (`#467`, `#468`), `gorgon-serve` (`design/26`), and `0.1.0+` scaling plan (`design/27`).

**‡ Code-complete / simulated verification only (not yet hardware-verified on cloud GPUs).**
Rows marked `‡` (including POC/MVP pipeline runs `#421`–`#423`) have verified code paths and
local/simulated test coverage, but have **not** yet completed real multi-billion-token CUDA GPU
training runs (`#430`–`#432`). They remain `In progress` or explicitly flagged with `‡` until
real hardware checkpoints and eval artifacts are recorded.

## Data pipeline

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| DATA-1 | A person can download and clean a raw corpus | done | n/a | n/a | n/a | Shipped | #193 | design/04 |
| DATA-2 | A person can tokenize text to ids (Python + Rust `gorgon-tok`; Swift tokenizer retired `#468`) | done | n/a | n/a | retired | Shipped | #191, #468 | design/04, design/20 |
| DATA-3 | A person can pack ids into shards a loader reads (Python + Rust `gorgon-tok`; Swift retired `#468`) | done | n/a | n/a | retired | Shipped | #191, #468 | design/04, design/20 |
| DATA-4 | A person can split a packed corpus into train/val | done | n/a | n/a | n/a | Shipped | — | design/04 |
| DATA-5 | A person can sync a corpus to and from R2/S3 | done | n/a | n/a | n/a | Shipped | — | infrastructure |
| DATA-6 | A person can build a scale corpus with datatrove | done | n/a | n/a | n/a | Shipped | #193 | design/08 |
| DATA-7 | A person can build the clean-license 2026 pretrain + anneal corpus (`54.56B` Stage A + `8.37B` Stage B = `62.93B` baseline tokens, `zero_overlap_verified: true`), frozen `49,152`-vocab BBPE tokenizer (`s3://gorgon-training/tokenizer/`), AST-FIM `uint16` WSD shards (`stage1-8k`, `stage2-32k`, `stage3-64k`), 12-domain validation sets (`data/val/`), and incremental `#569`/`#570` append-only delta builds (`--shard-prefix`, portable `official_docs_stager` for `nodejs-docs`/`nextjs-docs`/`docker-docs`/`llvm-docs`, fsspec/R2 atomic multi-stage merge via `--delta-merge-target`, bounded-cache `.bin`/`.bounds`/`.domains` smoke verifier `src.data.r2_shard_stream --verify-uri`, and `cloud_pod.py` `heartbeat_mode="process"` + `build_delta_569_offload_command`) on R2 | done | n/a | n/a | n/a | Shipped | #252, #418, #419, #420, #545, #546, #570 | design/08, design/24 |
| DATA-8 | A person can build an SFT corpus (instruct/reasoning/tool/dual_mode, including `oasst2`/`aya_dataset`/`taco_sft`, `nl2sh_alfa` (`westenfelder/NL2SH-ALFA`, MIT, `train`-only with held-out 600-row `test` split `eval_only` leakage guard, `bash -n` syntax + destructive-command gate, balanced direct + `run_command` `<tool_call>` trajectories), FIM direct + multi-turn code reasoning, MCP naming/deferred discovery, Firecrawl extraction schemas, `SKILL.md` progressive disclosure, and `#571` atomic R2 `delta-569` materialization + `SFTLoader` verification via `src/data/posttrain_delta.py`) and train on it | done | n/a | n/a | n/a | Shipped | #306, #424, #496, #571, #603 | design/11, design/17 |
| DATA-9 | A person can build a DPO preference set (including clean human-ranked `oasst2`/`helpsteer2` and on-policy pairs, with `Anthropic/hh-rlhf` hard-excluded, plus `#571` ChatML atomic R2 `delta-569` materialization, `load_dpo_records` structural validation, and `DPOLoader` verification via `src/data/posttrain_delta.py`) | done | n/a | n/a | n/a | Shipped | #571 | design/11 |
| DATA-10 | A person can build a decontamination blocklist | done | n/a | n/a | n/a | Shipped | — | design/08 |
| DATA-11 | A person can sweep vocab size against a sample | done | n/a | n/a | n/a | Shipped | #251 | design/08 |
| DATA-12 | A person can train with FIM and a length curriculum | done | done | done | done | Shipped | #216 | design/13 |
| DATA-13 | A person can pack repository context by import-graph topological sort (Python + Rust `gorgon-tok`; Swift retired `#468`) | done | n/a | n/a | retired | Shipped | #359, #468 | design/13, design/20 |
| DATA-14 | A person can ingest the 2026 clean-license rounded coding corpus (`--stage {base,anneal,both}` composed with `--extract-raw`/`--pretokenize`/`--tokenize-pack`, Stage A `stack-github-issues`/`finepdfs-edu` & Stage B `commitpackft`, expanded `UPSTREAM_OFFICIAL_DOCS`, row-level `is_permissive_spdx()` hygiene, expanded `HARD_EXCLUDED_DATASETS`, default-on hygiene filters and `#498` canary decontamination, explicit `--official-docs-dir` snapshot ingestion or `--skip-official-docs` weight renormalization, multilingual/procedural Docker-only RLVR loaders, partitioned `.jsonl.gz`/Parquet output, and `#572` RLVR `0.1.0-569` prompt-set materialization via `src/data/rlvr_569.py` with 5-benchmark Stage 6 decontamination, stratified Docker/Podman sandbox pre-flight & quarantine via `src/runtime/sandbox_preflight.py`, atomic manifest-last R2 publication/verification, and RunPod self-terminating offload `build_rlvr_569_offload_command`) | done | n/a | n/a | n/a | Shipped | #469, #544, #572 | design/08 |
| DATA-15 | A person can apply deterministic Tree-sitter AST-FIM span masking with bounded streaming chunked packing (`--pack-chunk-docs` / `--pack-chunk-bytes`), aligned `.domains` sidecars, fail-fast tokenizer/binary guards, and atomic manifest-last R2 publication with per-shard SHA-256 checksums | done | n/a | n/a | n/a | Shipped | #490, #543, #544 | design/24 |
| DATA-16 | A person can generate, verify, and ingest clean-license multi-lab OpenRouter synthetic Agent Skills (`SKILL.md`) and Firecrawl/web-search research-to-code SFT trajectories with hard budget caps and auditable provenance | done | n/a | n/a | n/a | Shipped | #495 | design/11, design/17 |

## Native tokenizer (`harness/crates/gorgon-tok`, retired `swift/Sources/GorgonTokenizer` in `#468`)

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| TOK-1 | A person can train a byte-level BPE natively in Rust (`gorgon-tok` parallel heap-backed trainer + optional `--picky-ios`, emitting standard HF `tokenizer.json` + `tokenizer_config.json` with 16 reserved special tokens) | done | n/a | n/a | retired | Shipped | #191, #468, #543 | design/13, design/20 |
| TOK-2 | A person can encode and pack to the shard layout Python reads with Rust ↔ Python bit-identity (`gorgon-tok` + `M12Tokenizer` loading standard HF `tokenizer.json`) | done | n/a | n/a | retired | Shipped | #191, #468, #543 | design/13, design/20 |
| TOK-3 | A person gets bit-identical HF `tokenizer.json`, `tokenizer_config.json`, and shard output on macOS, Linux, and Windows (`gorgon-tok`) | done | n/a | n/a | retired | Shipped | #246, #468, #543 | design/13, design/20 |
| TOK-4 | A person can ingest Parquet in the pack path (`gorgon-tok`; Swift retired `#468`) | done | n/a | n/a | retired | Shipped | #247, #468 | design/13, design/20 |
| TOK-5 | A person can pack FIM-transformed shards natively (`gorgon-tok`; Swift retired `#468`) | done | n/a | n/a | retired | Shipped | #215, #468 | design/13, design/20 |
| TOK-6 | A person can pack shards with Suffix-Prefix-Middle and joint FIM sampling natively (`gorgon-tok`; Swift retired `#468`) | done | n/a | n/a | retired | Shipped | #358, #370, #468 | design/13, design/20 |
| TOK-7 | A person gets Option A non-lookahead pretokenization (no contraction mangling, unspaced digits, `\p{M}` combining marks), isolated newline tokens, and seeded 2/4/8/12/16-space indentation merges (`gorgon-tok`) | done | n/a | n/a | retired | Shipped | #357, #468, #543 | design/13, design/20 |

## Model and the seam

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| MODEL-1 | A person can build a Mamba-2 hybrid from a config (validated bounds + `jaxtyping`/`beartype` `ModelInterface` seam contracts) | done | done | done | done | Shipped | #482 | design/01, design/23 |
| MODEL-2 | A person can run the SSD chunked-matmul forward | n/a | done | done | done | Shipped | — | design/02 |
| MODEL-3 | A person can run the matching one-step recurrence | n/a | done | done | done | Shipped | — | design/02 |
| MODEL-4 | A person can run the same model on CUDA | n/a | n/a | done | n/a | Shipped | — | design/01 |
| MODEL-5 | A person can train an aux-loss-free MoE router | done | done | done | done | Shipped | #213 | design/13 |
| MODEL-6 | A person can sparse-upcycle a dense checkpoint to MoE | done | n/a | n/a | n/a | Shipped | #214 | design/13 |
| MODEL-7 | A person can size a config and estimate its train time | done | done | n/a | n/a | Shipped | — | design/07 |
| MODEL-8 | A person can quantize a checkpoint | done | done | n/a | done | Shipped | #196 | design/14 |
| MODEL-9 | A person can target the POC to MVP configuration matrix (100M Mac, 1B CUDA, 4B MVP) ‡ | done | done | done | done | Shipped | #272, #222, #223 | design/16 |
| MODEL-10 | A person can serve with Native FP16/BF16 and Mixed Precision W4 + KV8 | done | done | done | done | Shipped | #168 | design/16 |
| MODEL-11 | A person can attach an auxiliary decision-critic head to a backbone's hidden states | done | done | done | n/a | Shipped | #386 | design/13 |
| MODEL-12 | A person can configure a hybrid layer to use Multi-Head Latent Attention instead of plain MHA | done | done | done | n/a | Shipped | #355 | design/13 |
| MODEL-13 | A person can train with sequential Multi-Token Prediction and a speculative head (note: `#356` `>60%` real-code acceptance claim unverified — local small-checkpoint `humaneval_ts` rate is `28.25%`; full-scale Soft-MTP checkpoint pending) | done | done | done | n/a | Shipped | #356, #446 | design/13, design/21 |
| MODEL-14 | A person can run an architecture ablation sweep and an AR-harness ablation comparison | done | done | done | n/a | Shipped | #219, #200, #201 | design/13 |
| MODEL-15 | A person gets fused Metal SSD-scan/conv/GDN-2 decode kernels and zero-copy, zero-host-sync `SwitchGLU` (`mx.gather_mm`) MoE inference (with quantized MoE fallback) on the MLX backend | n/a | done | n/a | n/a | Shipped | #171, #443, #535 | design/14, design/25 |
| MODEL-16 | A person can enable Engram conditional N-gram memory (`use_engram`) with `uint64` wraparound parity, scaled prime table sizing (`1,048,573`), per-row symmetric INT8 table export/serving, portable `mmap` host-RAM lookup (`1.0 KB/token`), and Stage 2 `6% -> ~20%` A/B gate tooling | done | done | done | n/a | Shipped | #461, #482, #550 | design/19, design/23, design/27 |
| MODEL-17 | A person can apply Quamba2 / MambaQuant outlier rotations for W4+KV8 quantization | done | done | done | n/a | Shipped | #462 | design/21 |
| MODEL-18 | A person can train sequential MTP heads with Soft-MTP KL gradient recovery (`mtp_soft_kl_weight`) | done | done | done | n/a | Shipped | #463 | design/21 |
| MODEL-19 | A person can benchmark the Option C Phase-Rotated Trapezoidal GDN-2 backbone vs Mamba-2 | done | done | done | n/a | Shipped | #464 | design/22 |
| MODEL-20 | A person can build and train a paired `[Mixer + MoE]` v2 backbone (`code-large-v2.yaml`) with GQA, per-head QK-Norm, and SDPA Output Gating | done | done | done | n/a | Shipped | #489 | design/24 |
| MODEL-21 | A person gets auto-detected `flash-linear-attention` (`fla`) Triton kernels (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, optional Mamba-2) with native `cu_seqlens` varlen doc-boundary masking and `GORGON_DISABLE_FLA=1` fallback behind `cuda_backend.py` | n/a | n/a | done | n/a | Shipped | #531 | design/22, design/25 |
| MODEL-22 | A person can enable config-gated Block Attention Residuals (`use_block_attn_res`, `attn_res_block_size`, `attn_res_granularity` `"layer"` / `"sublayer"`) with `O(N * d)` residual bank, fp32 depth-wise softmax attention, and Stage 2 A/B gate tooling | done | done | done | n/a | Shipped | #547 | design/27 |
| MODEL-23 | A person can enable config-gated Stable LatentMoE (`moe_latent_dim`) with `d -> l` down-projection, latent-width routed experts, post-aggregation `RMSNorm(l)` before `l -> d` up-projection, full-width shared experts, ID Balancing preservation, and Stage 2 A/B gate tooling | done | done | done | n/a | Shipped | #548 | design/27 |

## Training

> **Deprecation notice (2026-12-31):** The Rust Burn/CubeCL training harness (`TRAIN-20`, `harness/crates/gorgon-train`) is now the primary training harness for all further training, debugging, and optimization. The legacy Python training harness (`TRAIN-1`–`TRAIN-19`, `src/train/`, `scripts/train*.py`) is **deprecated** and retained strictly for benchmarking and numerical parity validation.

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| TRAIN-1 | A person can run a real training run from a config | done | done | done | done | Shipped | — | design/05 |
| TRAIN-2 | A person can resume a run exactly from a checkpoint (async DCP + double-buffered slots `#616`; immutable SHA-256 R2 commits, single-writer `lease.json` fencing, self-healing startup restore with prior-commit fallback, isolated `SIGTERM` emergency saves, and host-agnostic `global_tokens_per_step` elastic resume `#621`) | done | done | done | done | Shipped | #616, #621 | design/05, infrastructure |
| TRAIN-3 | A person can train in fp16 with dynamic loss scaling | done | done | done | n/a | Shipped | — | design/05 |
| TRAIN-4 | A person can stream shards from remote storage with elastic `(shard_idx, sample_offset, rng_state)` cursor persistence | done | n/a | n/a | n/a | Shipped | #430, #534 | design/05, design/25 |
| TRAIN-5 | A person can use a WSD learning-rate schedule | done | done | done | n/a | Shipped | #238 | design/05 |
| TRAIN-6 | A person can train with the Muon/AdamW hybrid (Mamba `out_proj` + attn + MoE experts + Engram `w_k`/`w_v` on Muon; Mamba `in_proj`/`x_proj` on AdamW) | n/a | n/a | done | n/a | Shipped | #237, #487 | design/13, design/24 |
| TRAIN-7 | A person can shard a run across GPUs (FSDP2 + expert-parallel) | done | n/a | done | n/a | Shipped | #271, #480 | design/13, design/23 |
| TRAIN-8 | A person can train with 8-bit moments and fp8 expert GEMMs (Python/PyTorch path deprecated; `#619` parked in favor of Rust `gorgon-train`) | n/a | n/a | done | n/a | Deprecated | #240, #619 | design/13 |
| TRAIN-9 | A person can read structured progress from a run (JSONL + local-first Trackio SQLite/Parquet with preemption-safe online backup snapshots) | done | n/a | n/a | n/a | Shipped | #534 | design/05, design/25 |
| TRAIN-10 | A person can run a frozen-backbone training and calibration pipeline for the decision critic | done | n/a | n/a | n/a | Shipped | #387 | design/13 |
| TRAIN-11 | A person can run a WSD decay-phase general-knowledge replay buffer alongside the code corpus | done | n/a | n/a | n/a | Shipped | #364 | design/05 |
| TRAIN-12 | A person can execute the POC dense baseline tranche and sparse upcycle to Small MoE on real CUDA GPUs ‡ | done | done | done | n/a | In progress | #421, #422, #430, #431, #432 | design/16 |
| TRAIN-13 | A person can train with Polar Express polynomial orthogonalization, Moonlight RMS/WD & MuonClip QK-clip pretraining defaults, and first-MoE-layer `MaxVio`/`MinVio` load-span telemetry | n/a | n/a | done | n/a | Shipped | #457, #487 | design/21, design/24 |
| TRAIN-14 | A person can balance MoE experts with global-batch count sync, exact quantile / PID / ID Balancing updates, late-stage `gamma -> 0.0` bias-rate annealing, and optional sequence-wise balance loss (`alpha = 1e-4`) | done | done | done | n/a | Shipped | #458, #491 | design/21, design/24 |
| TRAIN-15 | A person can sparse-upcycle with Drop-Upcycling partial FFN re-initialization | done | n/a | n/a | n/a | Shipped | #459 | design/21 |
| TRAIN-16 | A person can orchestrate DP-sharded multi-GPU 50B–70B pretraining (multi-GPU RunPod templates, multi-provider refactor `#614` & deterministic preemptible fleet runner `#621`–`#623`, bounded-cache direct R2 shard streaming, global `dp_size` throughput + live `train_bpb` telemetry, `mvp_pretrain.py` plan/decay-plan/monitor/verify-completion defaulting to 1,000-step R2 sync to `s3://gorgon-training/ckpt/mvp/`, durable retry/backoff async R2 checkpoint sync with `.tmp-*` exclusion & live-slot eval weight streaming/verification, cooperative SIGTERM/budget/runtime preemption with remote R2 heartbeat mirroring & `cloud_pod.py watch --heartbeat-uri`, final 20% WSD cosine decay + completion gate, canonical weight consolidation with backend-free portable conformance, Swift MLX `Config.swift`/`Checkpoint.swift` contract + optional live verifier, `dcp_meta.json`/completion provenance, manifest-last R2 publication to `s3://gorgon-training/baselines/mvp/`, and dated `0.1.0-base` Stage 3 pretraining run record + benchmarks trajectory ledger) ‡ | done | done | done | n/a | Shipped | #430, #431, #432, #573, #614, #621, #622, #623, #665 | design/16, infrastructure, training-runs |
| TRAIN-17 | A person can configure a 3-stage WSD curriculum (`stable_core`/`mid_train_long_ctx`/`anneal_decay`) with linear decay to `0.0`, attention `rope_base` (`10k -> 1M`), and portable annealing checkpoint souping | done | done | done | n/a | Shipped | #490 | design/24 |
| TRAIN-18 | A person can enable config-gated portable selective token loss weighting (`off` default byte-identical, `rho1` reference-scored, and online reference-free `eslm`) with exact checkpoint resume, fp32 MLX/CUDA gradient parity, zero Mamba-2 token skipping, and Stage 2 stability gate tooling | done | done | done | n/a | Shipped | #549 | design/27 |
| TRAIN-19 | A person gets an auto-detected standalone Rust/PyO3 Cloudflare R2 I/O accelerator (`extensions/gorgon-io/`, `abi3-py310` via `maturin`, isolated outside `harness/` to preserve `unsafe_code = "forbid"`) behind `src/data/r2_sync.py` (concurrent multipart payload uploads, strict `#440` `LATEST`-last pointer ordering, `active_slot_only=True`, split `R2_*` vs `AWS_*` credential isolation) and `src/data/r2_shard_stream.py` (parallel HTTP range-GET shard prefetching, single-pass SHA-256 verification, `memmap2` zero-copy NumPy batching, bit-identical elastic cursor resume), gated by `GORGON_DISABLE_RUST_IO=1` with transparent `fsspec` fallback | done | n/a | n/a | n/a | Shipped | #609 | design/08, design/25 |
| TRAIN-20 | A person can train, benchmark, smoke-gate, post-train, and soup checkpoints natively in Rust via `harness/crates/gorgon-train` (Burn `0.21` + CubeCL `0.10`, primary training harness replacing deprecated Python `src/train/`) | done | n/a | done | n/a | Shipped | #655 | design/26, design/27 |

## Post-training

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| POST-1 | A person can run supervised fine-tuning | done | done | done | done | Shipped | #195, #101 | design/11 |
| POST-2 | A person can run DPO | done | done | done | n/a | Shipped | — | design/11 |
| POST-3 | A person can run GRPO/RLVR against a verifier reward (including `--reward blast-radius`, `tests/test_rlvr_blast_radius.py`) | done | done | done | n/a | Shipped | #230, #339, #340, #341, #342, #343, #344, #345, #346, #347, #348, #361, #439, #497 | design/11 |
| POST-4 | A person can generate on-policy preference pairs | done | done | n/a | n/a | Shipped | — | design/11 |
| POST-5 | A person can train RLVR with GSPO (`3e-4 / 4e-4`), SAPO soft gating, Rollout Routing Replay (R3) + FP32 router guard, train-vs-rollout KL telemetry, and DAPO dynamic sampling | done | done | done | n/a | Shipped | #460, #488 | design/21, design/24 |
| POST-6 | A person can run POC Small MoE dual-mode Instruction & Code SFT (`dual_mode` form via `scripts/sft.py`) with `AdaptiveReasoningGate` `<think>`/`</think>` FIM suppression and automated 100% format-compliance + sub-second FIM latency battery verification (`scripts/poc_sft.py`) ‡ | done | done | done | n/a | Shipped | #424, #362 | design/11, design/16 |
| POST-7 | A person can run compiler-guided POC TypeScript LSP RLVR/GRPO (`scripts/rlvr.py --reward lsp --no-lsp-ignore-module-resolution --lsp-reward-mode hybrid`, cross-backend MLX/CUDA + M12 tokenizer) with syntax/hallucinated-import/symbol-resolution penalties, KL-stability telemetry, and statistical held-out diagnostic-reduction + anti-reward-hacking verification (`scripts/poc_rlvr.py`) ‡ | done | done | done | n/a | Shipped | #425, #230 | design/11, design/12 |
| POST-8 | A person can run MVP 32k scaled multi-turn instruction & repository reasoning SFT (`scripts/sft.py --seq-len 32768 --rope-base 1000000.0 --corpus-form dual_mode` targeting `config/code-large-v2.yaml`) with strict `<tool_call>` schema enforcement, clean-license `mvp_repo` multi-file and `nl2sh_alfa` Stage 4.1 SFT blend sources (`STAGE4_SFT_BLEND_SOURCES`, `scripts/mvp_sft.py build-data --sources ... nl2sh_alfa`), 1,000-dialogue 100% ChatML/tool-schema adherence verification, and 32k multi-file repository context retention gating (`scripts/mvp_sft.py`) ‡ | done | done | done | n/a | Shipped | #433, #362, #603 | design/11, design/16 |
| POST-9 | A person can run MVP large-scale RLVR with composite mutation testing, sandboxed test execution, and compiler/LSP diagnostic rewards (`scripts/rlvr.py --reward mutation-exec-lsp` targeting `config/code-large-v2.yaml` with `--beta > 0`, `--track-kl`, and optional `--seq-len`/`--rope-base` overrides) and gate functional `pass@1` lift, AST mutation non-regression, zero syntax errors, zero hallucinated imports, KL stability, and zero reward hacking (`scripts/mvp_rlvr.py`) ‡ | done | done | done | n/a | Shipped | #434, #361, #425 | design/11, design/12 |
| POST-10 | A person can build clean-license verified ChatML DPO preference pairs & rejection-sampling fine-tuning (RFT) corpora (`src/data/dpo_trajectories.py`), run single-driver RFT (`scripts/sft.py --corpus-form generic`) + long-context DPO (`scripts/dpo.py --seq-len --rope-base`) targeting `config/code-large-v2.yaml`, and gate statistically significant preference win-rate (`p < alpha`, 95% bootstrap CI), reduced verbosity, 100% test pass rate, zero circular reasoning loops, and zero syntax errors (`scripts/mvp_dpo.py`) ‡ | done | done | done | n/a | Shipped | #435 | design/11 |
| POST-11 | A person can overlap CPU/IO-bound RLVR verification with GPU rollouts and policy updates via a portable bounded async verifier queue (`src/train/async_rlvr.py`, `scripts/rlvr.py --async-verifier-queue`) with live `policy_version` staleness gating (`0 <= v_now - v_rollout <= max_staleness`), detached Truncated Importance Sampling (TIS) off-policy weighting & scale-invariant Kish ESS, non-vacuous live rollout-vs-train MoE top-$k$ router-agreement % under active R3 replay & optional `r3_kl_delta` telemetry, and clean-license external sandbox evaluation (`verifiers`/`Harbor`/procedural `SWE-smith`, zero Claude text) | done | done | done | n/a | Shipped | #533 | design/25 |
| POST-12 | A person can enforce post-SFT checkpoint provenance (`src/train/post_sft_guard.py`, `stage_meta` sidecars, rejecting zero-SFT base checkpoints), run clean-license zero-external-data AZR proposer–solver self-play (`src/train/azr.py`: deduction/abduction/induction in Python & TypeScript, learnability-shaped proposer rewards, disjoint `/tests:ro` sandbox mounts, lazy execution-gated RLVR-only `src/lsp/` oracle, `AsyncVerifierQueue`, GSPO/R3/DAPO), and run on-policy token-level self-distillation (`src/train/sdpo.py`, MLX/CUDA `make_sdpo_train_step` from frozen Gorgon snapshots) with `pass@k` coverage and entropy-collapse telemetry (`scripts/azr_sdpo.py`) | done | done | done | n/a | Shipped | #551 | design/27 |
| POST-13 | A person can offload Stage 4 RLVR grouped rollouts (`B = G` from a single `B = 1` prefill) to `gorgon-serve` via `scripts/rlvr.py --rollout-server` (`--rollout-colocated-sleep`, `--rollout-weight-dir`) and `src/train/rollout_client.py` (portable, zero `torch`/`mlx`), capturing `fp32`/`fp64` `old_logp` and `u16` R3 `rollout_routing`, with atomic `.safetensors` `/v1/admin/reload_weights` (`PrefixStateCache` eviction) and colocated `/v1/admin/{sleep,wake}` VRAM lifecycle | done | done | done | n/a | Shipped | #608 | design/25, design/26 |
| POST-14 | A person can run Stage 6 post-RLVR frozen-trunk on-policy self-distillation of `Soft-MTP` draft heads (`src/train/mtp_distill.py`, `scripts/train_mtp_draft.py`) across MLX and CUDA/CPU (`forward_with_mtp(..., detach_trunk=True)`, `make_sft_train_step(..., freeze_trunk=True, mtp_ce_weight=...)`, `load_weights(..., allow_missing_mtp=True)` for both detached `0.1.0` `mtp_depth: 0` trunks and pretrain-initialized `0.5.0` `#605` heads) with bit-identical trunk + `moe_route_bias.*` invariance, `RolloutClient` (`--rollout-server`) or in-process clean-license rollout collection, and lossless `gorgon-serve` `SuffixDecoding -> Soft-MTP` + `ReplaySSM` parity & per-source acceptance telemetry | done | done | done | n/a | Shipped | #595 | design/21, design/26 |

## Serving

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| SERVE-1 | A person can generate text from a checkpoint | done | done | done | done | Shipped | — | design/14 |
| SERVE-2 | A person can control sampling (temp/top-p/repetition) | done | done | done | done | Shipped | — | design/14 |
| SERVE-3 | A person can rewind a session to a turn boundary and branch | done | done | none | none | Shipped | #305, #318 | design/14 |
| SERVE-4 | A person can constrain decoding to an allowed id set | done | done | done | done | Shipped | #226 | design/12 |
| SERVE-5 | A person can decode speculatively | done | done | n/a | done | Shipped | #172 | design/14 |
| SERVE-6 | A person can filter speculative-decode drafts and Best-of-N candidates with the critic before an LSP oracle call | done | done | done | n/a | Shipped | #388 | design/13 |
| SERVE-7 | A person can generate under an adaptive dual-mode gate that suppresses reasoning during inline FIM | done | done | done | n/a | Shipped | #362 | design/11 |
| SERVE-8 | A person can constrain decoding to a Tree-sitter grammar for TypeScript and Python (`src/serve/grammar.py`; Python serving path deprecated and unwired) | done | done | done | n/a | Deprecated | #360 | design/12 |

## Evaluation

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| EVAL-1 | A person can measure val loss and BPB, overall and per domain | done | done | done | n/a | Shipped | — | design/06 |
| EVAL-2 | A person can run the OLMES benchmark suite | done | done | n/a | n/a | Shipped | — | design/06 |
| EVAL-3 | A person can probe long-context behaviour | done | done | n/a | n/a | Shipped | — | design/06 |
| EVAL-4 | A person can evaluate against the real external code suites | done | n/a | n/a | n/a | Shipped | #304 | design/13 |
| EVAL-5 | A person can evaluate FIM infilling | done | done | n/a | n/a | Shipped | — | design/13 |
| EVAL-6 | A person can measure code recall (cross-file symbol ranking plus `verbatim_hunk` 3–8 line `old_text` vs. `#596` Hashline range-anchor targeting), code needle retrieval (`single`, `multikey`, `multivalue`, `var_tracking`, and `8K–64K` `anchor_copy` Hashline reproduction up to 128k), FIM, and external suites through the fail-closed POC post-train acceptance bridge | done | done | n/a | n/a | Shipped | #217, #426, #599 | design/13 |
| EVAL-7 | A person can run synthetic retrieval probes | done | done | n/a | n/a | Shipped | — | design/06 |
| EVAL-8 | A person can inspect MoE routing histograms | done | done | done | done | Shipped | #217 | design/13 |
| EVAL-9 | A person can evaluate tool-calling with BFCL | done | done | n/a | n/a | Shipped | — | design/11 |
| EVAL-10 | A person can check quantization parity | done | done | n/a | done | Shipped | #196 | design/14 |
| EVAL-11 | A person can hold SSI results to the measurement contract | done | n/a | n/a | n/a | Shipped | #225 | design/15 |
| EVAL-12 | A person can evaluate against the TS error-injection set | done | n/a | n/a | n/a | Shipped | #224 | design/15 |
| EVAL-13 | A person can run a technical-prose and general-knowledge recall probe | done | n/a | n/a | n/a | Shipped | #363 | design/06 |
| EVAL-14 | A person can measure a local-hardware headline metric, Mamba-2 hybrid vs a same-size transformer | done | done | n/a | n/a | Shipped | #104 | benchmarks |
| EVAL-15 | A person can measure MoE expert specialization and routing overlap for non-code domains ‡ | done | n/a | n/a | n/a | In progress | #365, #423 | design/13 |
| EVAL-16 | A person can run the decontaminated agentic eval suite (MCP-Atlas, MCP-Universe, SkillsBench paired eval, Firecrawl `scrape-content-dataset-v1`) with enforced eval-only isolation and default-on canary decontamination across pretrain, mid-train, and SFT builders | done | n/a | n/a | n/a | Shipped | #498 | design/20 |
| EVAL-17 | A person can evaluate Multi-Token Prediction (MTP) code-completion draft acceptance rates via `src/eval/mtp_code_bench.py` and `scripts/eval_mtp_code_bench.py` | done | done | done | n/a | Shipped | #446, #595 | design/21 |

## LSP / structural-signal integration

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| LSP-1 | A person can query a live tsserver oracle over generated code | done | n/a | n/a | done | Shipped | #220 | design/12 |
| LSP-2 | A person can run the diagnostics harness in the generation loop | done | done | n/a | done | Shipped | #197 | design/12 |
| LSP-3 | A person can mask logits to the LSP completion list | done | done | done | done | Shipped | #226 | design/12 |
| LSP-4 | A person can score generated code with an opengrep verifier | done | n/a | n/a | n/a | Shipped | #230 | design/15 |
| LSP-5 | A person can check generated code with the tsc oracle | done | n/a | n/a | n/a | Shipped | — | design/12 |
| LSP-6 | A person can normalize generated code with prettier | done | n/a | n/a | n/a | Shipped | — | design/12 |
| LSP-7 | A person can drive the harness with a chat/LM adapter | done | done | n/a | n/a | Shipped | — | design/12 |
| LSP-8 | A person can execute generated code and capture the result | done | n/a | n/a | n/a | Shipped | — | design/12 |
| LSP-9 | A person can run the LSP harness natively, no Python runtime (retired in `#467`; LSP stays in Python RLVR `src/lsp/`) | n/a | n/a | n/a | retired | Retired | #197, #467 | design/13, design/20 |
| LSP-10 | A person can get TS diagnostics without the LSP client debounce | done | n/a | n/a | none | Shipped | #279 | design/12 |
| LSP-11 | A person can compare a discrete-diffusion generation path against the autoregressive path | done | n/a | n/a | n/a | Shipped | #204 | design/12 |
| LSP-12 | A person can score multi-step coding RLVR rollouts with content-hashed diagnostic-delta process rewards, anti-reward-hacking edit-safety guards, and `execute_bash` CLI compiler diagnostic alignment (strictly RLVR-only) | done | n/a | n/a | n/a | Shipped | #497 | design/12 |

## Swift engine (`swift/engine/` — deprecated & removed; superseded by Rust `gorgon-serve`)

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| ENGINE-1 | A person gets Swift logits provably identical to Python/MLX (retired; `swift/engine/` removed) | n/a | done | n/a | n/a | Deprecated | #166, #468 | design/14 |
| ENGINE-2 | A person can benchmark prefill/decode/memory natively in Swift (retired; superseded by Rust `gorgon-serve`) | n/a | n/a | n/a | n/a | Deprecated | #170, #552 | benchmarks |
| ENGINE-3 | A person can run an MoE model in the Swift engine (retired) | n/a | n/a | n/a | n/a | Deprecated | #265, #552 | design/14 |
| ENGINE-4 | A person gets a stated fp16/bf16 parity contract shared between Python and Swift (`config/parity_tolerances.json`; Swift half retired) | n/a | n/a | n/a | n/a | Deprecated | #266, #482 | design/14, design/23 |
| ENGINE-5 | A person can read mixing matrices and hidden states in Swift (retired) | n/a | n/a | n/a | n/a | Deprecated | — | design/14 |
| ENGINE-6 | A person gets Swift/MLX parity gated at real poc scale (retired) | n/a | done | n/a | n/a | Deprecated | #267, #552 | design/14 |
| ENGINE-7 | A person can round-trip a checkpoint Swift to Python (retired) | done | done | n/a | n/a | Deprecated | #196, #552 | design/14 |
| ENGINE-8 | A person gets a fused Metal SSD-scan/conv kernel in the Swift engine (retired; superseded by Rust `gorgon-kernels` Burn/CubeCL) | n/a | n/a | n/a | n/a | Deprecated | #171, #658 | design/14 |
| ENGINE-9 | A person can decode speculatively in the Swift engine (retired; superseded by Rust `gorgon-serve`) | n/a | n/a | n/a | n/a | Deprecated | #172, #552 | design/14 |
| ENGINE-10 | A person can trust a checked-in parity oracle was not silently corrupted (`#298` closed; Swift track retired) | done | done | n/a | n/a | Deprecated | #298 | design/14 |

**Note (2026-12-31):** The Swift engine track (`swift/engine/`, `ENGINE-1`–`ENGINE-10`) is deprecated and removed from the repository; `#298` is closed. Native serving and training are consolidated in the Rust workspace (`harness/crates/gorgon-serve`, `gorgon-train`, `gorgon-kernels`).

## Agent harness (Python `src/agent/` retired in `#467` → superseded by `HARNESS-2`/`HARNESS-3`; `AGENT-5` retained for RLVR)

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| AGENT-1 | A person can run an autonomous multi-turn ReAct coding-agent loop with anti-spin circuit breakers (ported to Rust `gorgon-agent` in `HARNESS-3`; Python `src/agent/` retired `#467`) | done | n/a | n/a | n/a | Shipped | #349, #467 | design/17, design/20 |
| AGENT-2 | A person can run staged context compaction (soft elision, hard summarization) on a long agent session (ported to Rust `gorgon-agent` in `HARNESS-3`; Python `src/agent/` retired `#467`) | done | n/a | n/a | n/a | Shipped | #350, #467 | design/17, design/20 |
| AGENT-3 | A person can run the agent loop under deterministic safety gates (read-before-write, post-edit diagnostics, workspace containment; ported to Rust `gorgon-agent` in `HARNESS-3`, Python `src/agent/` retired `#467`) | done | n/a | n/a | n/a | Shipped | #351, #467 | design/17, design/20 |
| AGENT-4 | A person can drive the agent loop with capability-adaptive planning scaffolding (ported to Rust `gorgon-agent` in `HARNESS-3`; Python `src/agent/` retired `#467`) | done | n/a | n/a | n/a | Shipped | #352, #467 | design/17, design/20 |
| AGENT-5 | A person can execute RLVR verifiers inside a containerized sandbox (`src/runtime/sandbox.py`, retained for Python/Linux RLVR) with read-only test-harness mounting outside the writable workspace and stratified Docker/Podman pre-flight + flaky-harness quarantine (`src/runtime/sandbox_preflight.py`) | done | n/a | n/a | n/a | Shipped | #353, #488, #572 | design/18, design/24 |
| AGENT-6 | A person can give the agent loop native web tools (`web_search`, `fetch_web_page`, `scrape_url`, `map_site`, `extract_structured`) with SSRF guards and pluggable `SearchProvider` backends (schema contracts in `src/data/tool_sources.py`; runtime ported to Rust `HARNESS-2`/`HARNESS-3`, Python `src/agent/` retired `#467`) | done | n/a | n/a | n/a | Shipped | #366, #367, #368, #496, #467 | design/17, design/20 |
| AGENT-7 | A person can run an autonomous coding-agent benchmark harness (ported to Rust `gorgon benchmark` in `HARNESS-3`; Python `src/agent/` retired `#467`) ‡ | done | n/a | n/a | n/a | Shipped | #371, #467 | design/17, design/20 |

## Cross-platform Rust harness (`harness/`)

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| HARNESS-1 | A person can serve a stateful model over HTTP/SSE with O(1) SSM snapshot/rewind, stateful suffix prefill (`prefill_with_state`), Tier 1 token-quantum interleaving with active-session pinning, and KV-aware session memory budgeting | done | done | done | n/a | Shipped | #465, #555 | design/14, design/20, design/26 |
| HARNESS-2 | A person can run native cross-platform Rust tools and streaming model client on macOS, Linux, and Windows (`harness/crates/gorgon-tools`, `gorgon-client`), including Hashline content-addressed line anchors (`{line_number}:{hash}\| {text}`) in `read`, atomic bottom-up Hashline batch edits (`replace_range`, `insert_after`, `delete_range`), and a pruned 4-tier unique `old_text`/`new_text` fallback (`Exact`, `LineEndingNormalized`, `LineTrimmed`, `IndentationFlexible`) with anchored recovery windows (`#596`) | done | n/a | n/a | n/a | Shipped | #466, #596 | design/20, design/04 |
| HARNESS-3 | A person can run the standalone Rust coding agent (`harness/crates/gorgon-agent`, `gorgon-cli`) with zero live LSP coupling across macOS, Linux, and Windows, including `PlanningPolicy::ExternalLocked` checklist locking, 3-tier deterministic write-scope & pre-disk non-destructive test-ratchet guards (`WriteScopePolicy`/`WriteScopeGuard`), and structured `--step-file`/`--plan-file` + `--json-result` delegation envelopes (retires Python `src/agent/` and Swift `GorgonLSP`) | done | n/a | n/a | n/a | Shipped | #467, #600 | design/04, design/20 |
| HARNESS-4 | A person can run cross-platform Rust BPE tokenization (standard HF `tokenizer.json` + `tokenizer_config.json`, Option A pretokenizer, 16 reserved special tokens, parallel heap-backed / Picky BPE trainer), pure-Rust Parquet reading, and SplitMix64 FIM/SPM/repo-DAG packing (`harness/crates/gorgon-tok`, `gorgon-tokenize`) with 3-OS & Rust ↔ Python bit-identity | done | n/a | n/a | n/a | Shipped | #468, #543 | design/20 |
| HARNESS-5 | A person can run a zero-Python headless Rust/Burn local model server (`harness/crates/gorgon-serve`) exposing external-harness-compatible Google GenAI (`v1beta` with `toolConfig.functionCallingConfig` and `functionCall`/`functionResponse` `id` + `thoughtSignature`), Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`, `thinking.type: "adaptive"`, `tool_choice`, array `tool_result` + `is_error`, chunked `input_json_delta`), OpenAI Chat Completions (`/v1/chat/completions`, `/v1/models`, `/healthz`, `max_completion_tokens`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`, multi-frame `delta.tool_calls`, `tool_call_id -> name` resolution, null-tolerant payloads), JSON-string-safe `<tool_call>`/stray-tag streaming FSM, and Stage 4 RLVR grouped rollout + admin lifecycle routes (`/v1/rlvr/rollout_group`, `/v1/admin/{reload_weights,sleep,wake}` over HTTP/UDS) with turn-boundary SSM/KV prefix caching, on-device MoE routing + `u16` R3 capture, `EngramBlock` (SplitMix64 + safe INT8 tables), W4A16 affine MoE, ReplaySSM, configurable Prompt Lookup Decoding (`PromptLookupProposer`/`SuffixDecoder`, `--spec-mode off|pld|pld-then-mtp|mtp-only`, `--prompt-lookup-min/max`, `--spec-max-k`/`--num-speculative-tokens` `0..=16`, `--mtp-max-ctx` default `32768`) + `MoE-Spec` + per-session `SpeculativeSummary` telemetry, Tier 1 token-quantum multi-session interleaving, cross-protocol `reasoning_effort` / `thinking_budget` (`none=0` `<think>` masking, deterministic `</think>\n` wrap-up on budget exhaustion), and streaming `ThinkLoopGuard` circuit breaking with telemetry | done | n/a | n/a | n/a | Shipped | #552, #593, #598, #608, #668, #669 | design/03 |
| HARNESS-6 | A person can run end-to-end autonomous coding sessions across both `gorgon-serve` (structured OpenAI `delta.tool_calls` + `PrefixStateCache`) and stateful 5-endpoint servers using workspace-contained atomic `write`, sandboxed `run_command` (`CommandExecutor`), `read`/`edit`/`glob`/`grep`/`update_plan`, safety gates, compaction, rewind (`--serve-url`), and `--effort` / REPL `/effort` reasoning-effort control (live `0.1.0` macOS Metal & Linux CUDA benchmarks in `results/harness_benchmark*.json`) | done | n/a | n/a | n/a | Shipped | #427, #593, #663 | design/20, design/26 |
| HARNESS-7 | A person can observe structured harness failure-mode telemetry (`FailureMode`/`FailureCounters`), recover from periodic 2/3-step oscillation loops, identical `(tool, args, result)` spin loops (`3` warn / `5` forced final-answer wrap-up turn without further tool calls), and schema/edit mismatches with diagnostic hints, enforce bounded connect/request/stream-idle/turn/tool/run timeouts (`--turn-timeout-secs`, `--run-timeout-secs`, `--stream-idle-timeout-secs`), and run 100 consecutive crash-free chaos trials with zero leaked sessions or workers | done | n/a | n/a | n/a | Shipped | #429, #593 | design/20 |
| HARNESS-8 | A person can enable `S*` execution-grounded test-time scaling (`--tts-candidates N`, default `1` single-shot; `--tts-debug-rounds`, `--tts-timeout-secs`, `--tts-test-cmd`, `--tts-critic-url`, `--tts-adaptive` for `N=1 -> N=N` fast-path escalation) across `gorgon run` and `gorgon benchmark` with isolated parallel workspace cloning, prefix-cache/`snapshot` reuse, bounded `2–3` round test-guided debugging, pairwise distinguishing test matrices, `MODEL-11` critic (`SERVE-6`) tie-breaking with graceful fallback, strict caps, JSONL telemetry (`escalated`, `candidates_executed`, `debug_rounds_used`), and live `0.1.0` `N=1` vs `N=4` baseline (`results/tts_s_star_010_n{1,4}.json`) | done | n/a | n/a | n/a | Shipped | #553, #601, #666 | design/04, design/26, design/27 |
| HARNESS-9 | A person can serve Gorgon `0.1.0` locally via `gorgon-serve` (Burn `0.21` + CubeCL `0.10` default & sole engine, Candle retired in `#669`), shared `gorgon-config`, and zero-`unsafe` `gorgon-kernels` (on-device W4A16/W8A16 `g64` GEMV with packed `f16` `(scale, bias)`, GPU-indexed batched top-k MoE, fused Mamba-2 `M=1` step, GPU-resident Block AttnRes / Gated GQA KV cache / Engram with 1 host sync/token, `<= 1e-4` rel `fp32` Python & `gorgon-train` parity, `78.1 tok/s` measured on Apple M1 Pro Metal) | done | n/a | done | n/a | Shipped | #658, #669 | design/03 |
| HARNESS-10 | A person can run `gorgon-serve --engine burn` with GPU Soft-MTP speculative decoding, `M=16` prefill tiling, and opt-in `f16` SSM/KV state on Burn/CubeCL (`gorgon-serve` is strictly local/pod-only, not remote serving) | done | n/a | done | n/a | Shipped | #658 | design/26 |
| HARNESS-11 | A person can opt into a backend-agnostic `explore` code-graph read tool (`ExploreMode::Auto` via `spannercg.json`/`.spannercg/`, CLI `--explore`/`--no-explore`) backed by a bounded `SpannerCgExploreAdapter` (`ExploreBackend` trait, workspace `current_dir`, `15s` timeout, `24,576`-byte UTF-8 cap, non-fatal `grep`/`glob`/`read` fallback) with optional Hashline anchor stamping (`format_anchored_line`) and `FileReadRegistry` registration unlocking 1-turn `explore -> edit` while preserving zero live LSP primitives | done | n/a | n/a | n/a | Shipped | #597 | design/04 |

## Conformance

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| CONF-1 | A person can prove forward and step agree | done | done | done | done | Shipped | — | design/03 |
| CONF-2 | A person can prove MLX and CUDA agree numerically | done | done | done | n/a | Shipped | #303, #315, #322 | design/03 |
| CONF-3 | A person can prove document boundaries are respected (chunk-aligned, unaligned mid-chunk, and `L % chunk_size != 0`) | done | done | done | n/a | Shipped | #68, #482 | design/03, design/23 |
| CONF-4 | A person can prove fresh `prefill` and stateful `prefill_with_state` agree with decode | done | done | done | done | Shipped | #165, #555 | design/03 |
| CONF-5 | A person can prove a quantized model stays in tolerance | done | done | n/a | done | Shipped | #196 | design/03 |
| CONF-6 | A person can prove backward Jacobian causality, cross-doc backward isolation, `grad_checkpoint` `p.grad` exactness, and CUDA↔MLX backward parity | done | done | done | n/a | Shipped | #481 | design/23 |
| CONF-7 | A person can prove Stage 2 step-0 init health, CUDA `dt_bias` timescales, overfit-one-batch convergence across all active toggles, and μP width-sweep / Wortsman LR-sensitivity telemetry | done | done | done | n/a | Shipped | #483 | design/23 |
| CONF-8 | A person can benchmark `mamba2` vs Option C `gdn2` on Parity/ModArith/$S_5$ state-tracking with length extrapolation, audit $1\times \to 16\times$ recurrent state norms $\|S_t\|_F$, and verify fp64-referenced scalar stability (`dt_bias`, hardened GDN-2 `_safe_l2_norm`, `RMSNorm`) | done | done | done | n/a | Shipped | #484 | design/22, design/23 |
| CONF-9 | A person can formally verify the stateful HTTP/SSE serving protocol (`snapshot`/`rewind` non-aliasing across SSM/KV/Engram/GDN-2 slots, LRU eviction, turn-boundary restoration) in Quint/Apalache with ITF trace replay against `src/serve/server.py`, and run bounded Kani proofs (`cargo kani`) on `harness/` path, SSE, `RewindTree`, and `<tool_call>` guards | done | n/a | n/a | n/a | Shipped | #485 | design/20, design/23 |
| CONF-10 | A person can run a zero-cloud-cost synthetic `0.1.0`-schema E2E seam test (`tests/test_e2e_synthetic_010_seam.py`) driving `mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr -> quantize_checkpoint.py (W4A16 + INT8 Engram) -> Rust/Burn gorgon-serve -> native gorgon CLI` with `0` missing keys and `<= 1e-4` rel fp32 logit parity | done | n/a | done | n/a | Shipped | #576, #669 | design/03, design/06 |

## Operations

| ID | Capability | Portable | MLX | CUDA | Swift | Status | Issue | Design |
|----|-----------|----------|-----|------|-------|--------|-------|--------|
| OPS-1 | A person can run the M4 smoke gate (resume exactness + eval) | done | done | done | n/a | Shipped | — | design/06 |
| OPS-2 | A person gets every gate run automatically in CI | done | done | done | done | Shipped | #249, #302, #312 | design/06 |
| OPS-3 | A person can read a provenance-tagged benchmark ledger | done | n/a | n/a | done | Shipped | #170 | benchmarks |
| OPS-4 | A person can provision and manage single- and multi-GPU cloud pods over RunPod REST API v2 (`https://api.runpod.io/v2` default: `POST /v2/pods` with `args` & server-side `--max-runtime-hours` `stopAt`, cursor-paginated `GET /v2/pods`, `POST /v2/pods/{id}/action`, `DELETE /v2/pods/{id}`, `GET /v2/catalog/gpus` pricing/stock, templates, `--network-volume-id`, NCCL env, remote R2 `--heartbeat-uri` watch), portable multi-provider `src/ops/cloud/` adapters (`RunPodProvider`, `ShadeformProvider`, `VastProvider`, `SkyPilotProvider`, `ColabProvider`), cross-provider `prices --provider all`, `--fallback-providers`, provider-agnostic self-termination & tracker migration, `colab-bootstrap` guardrails, and `mvp_pretrain.py --provider` validation | done | n/a | done | n/a | Shipped | #354, #430, #431, #587, #614 | design/16, infrastructure |
| OPS-5 | A person can run optional SkyPilot Managed Jobs spot-GPU failover (`deploy/skypilot/gorgon-spot-pretrain.yaml`) statelessly against Cloudflare R2 alongside `scripts/cloud_pod.py` | done | n/a | done | n/a | Shipped | #534 | infrastructure, design/25 |
| OPS-6 | A person can launch pre-cloud `0.1.0` spot runs with `config/gorgon-0.1.0.yaml` (`30B` WSD + `2k->4k->8k` warmup + `0.1.0-stable-27B` snapshot), pre-baked CUDA Docker image (`deploy/docker/Dockerfile.gorgon-cuda`), in-pod `EXIT` trap + idle watchdog self-termination, 15–20m wall-clock + `SIGTERM` R2 flush, elastic `8x <-> 4x` cursor resume over `/tmp/gorgon-cache`, incremental `--only-sources` atomic R2 delta merges, Fused Linear CE + regional `torch.compile`, RLVR `GRESO`/`AR3PO`/`Dr. GRPO` + `2k->16k` curriculum, and AST/`tsc` pre-filter + `OverlayFSContainerPool` | done | n/a | done | n/a | Shipped | #576 | infrastructure, design/27 |
| OPS-7 | A person can benchmark CUDA MoE kernels (`grouped-gather` vs `torch._grouped_mm` vs `SonicMoE`), `torchao` SM90 FP8 dense & grouped-GEMM backward vs Transformer Engine, Fused Linear CE (`Liger-Kernel`/`Cut Cross-Entropy` + `Soft-MTP`), and Wave 2 Go/No-Go gates (`scripts/bench_cuda_moe_fp8.py`, `src/train/cuda_bench_gates.py`; live GPU run hardware-pending, Python training deprecated) | done | n/a | done | n/a | Shipped | #532 | benchmarks, design/25 |
| OPS-8 | A person can validate freshly provisioned cloud GPU hosts in ~15 seconds before dependency install via `scripts/preflight_gpu.py` and portable `src/ops/fleet/preflight.py` (`gcc` `-devel` check, `nvidia-smi` + isolated CUDA/fabricmanager Error 802 probe + GPU count check, per-GPU `power.limit` & `clocks.max.sm` check, `df -BG` NVMe free space check, and multi-GPU `torchrun` 128 MB NCCL AllReduce busbw check with single-GPU/`--skip-nccl` skip, deterministic exit codes `0`/`10`–`14`, and stable `--json` verdict schema) | done | n/a | done | n/a | Shipped | #622 | infrastructure |
| OPS-9 | A person can run a crash-safe, deterministic preemptible multi-provider GPU fleet controller via `scripts/fleet_runner.py` and portable `src/ops/fleet/{state,scheduler,advisor,runner}.py` (atomic R2 `fleet_state.json` state machine with `SIGKILL` live-provider & orphan reconciliation, `R2FencingLease` zombie rejection, deterministic `$/B tok` ranking with EMA throughput priors and 72h `(provider, machine_id)` pre-flight quarantine, hard `max_budget_usd` cap including failed pre-flight spend, `> 20 min` stale R2 heartbeat stall recovery, and optional lazy `google-genai` escalation advisor with secret redaction, `global_tokens_per_step` invariant validation, call/cooldown caps, and fail-safe `HALT_AND_ALERT`) | done | n/a | done | n/a | Shipped | #623 | infrastructure |
