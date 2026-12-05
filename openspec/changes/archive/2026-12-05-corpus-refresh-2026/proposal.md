# Proposal

## Why

The current `src/data/` corpus pipeline contains critical defects that block high-quality M12 training runs: Essential-Web is pinned to a single 2013 Common Crawl (`CC-MAIN-2013-20`), Stack-v2 defaults to TypeScript-only with an SWH S3 authentication mismatch between `stack_v2.py` and `datatrove_pipeline.py`, isolated-file `tsc_clean` rejected 200/200 sample files, SFT drivers lack the M12 49,152-vocab tokenizer while `scripts/build_corpus.py` defaults to `32768`, packed shards do not emit `.domains` sidecars, and post-training sources still point to 2023-era chat/DPO sets and small/contaminated RLVR splits. Refreshing the pipeline to the 2026 clean-license (strictly non-Claude) 4-stage coding-focused curriculum defined in `docs/design/08-corpus-pipeline.md` resolves these bugs and delivers an auditable, commercially safe, contamination-free data foundation for issue **#469**.

## What Changes

- **Explicit Scope (GitHub Issue #469):**
  1. **Pipeline Bug Fixes & Hygiene (`src/data/` & `scripts/build_corpus.py`):**
     - Unpin `ESSENTIAL_WEB_DIR` in `src/data/vocab_sample.py` from `crawl=CC-MAIN-2013-20` to multi-crawl 2013–2024 taxonomy filtering.
     - Add multi-language Stack-v2 support (TypeScript anchor + Python, Rust, Go, Java, C++, SQL, Bash) and unify Software Heritage S3 authentication across `src/data/stack_v2.py` and `src/data/datatrove_pipeline.py`.
     - Wire the M12 49,152-vocab tokenizer into `src/data/tokenize.py`, `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, and `src/data/tool_sft.py`; update `scripts/build_corpus.py` default vocab size from `32768` to `49152`.
     - **BREAKING:** Replace isolated-file `tsc_clean` default filtering in `src/data/ts_clean.py` with AST syntax-parse + code quality heuristics; expand `scrub_secrets` / `SecretScrubber` in `src/data/filters.py` to redact IPv4/IPv6 addresses, JWTs, and `sk-` / `sk-ant-` API keys.
     - Emit uint8 `.domains` sidecars alongside packed `.bin` / `.bounds` shards and record `domain_map` in `manifest.json` (`src/data/shard.py`, `src/data/datatrove_pipeline.py`).
  2. **2026 Clean-License 4-Stage Corpus & Hard Exclusions:**
     - Introduce a hard-exclusion registry enforcing zero Claude-contaminated trajectory sets (`SWE-bench/SWE-smith-trajectories`, `SWE-Gym` trajectories, `R2E-Gym` trajectories) and zero license-restricted/non-commercial splits (`llama-3.1-tulu-3-8b-preference-mixture`, `tulu-3-sft-mixture`, `facebook/natural_reasoning`, `LogiQA 2.0`, `Nemotron-CC-v2`, `Nemotron-CC-Math-v1`).
     - Wire Stage A Base Pretraining (~85–88%) readers and weighted blending (`stack-edu`, multi-language `the-stack-v2-dedup`, `opc-fineweb-code-corpus`, `fineweb` v1.4.0 through `CC-MAIN-2025-26`, `fineweb-edu`, `finewiki`, `Essential-Web` full taxonomy, `dolma3_mix-6T`, `common-pile` subsets, direct upstream official docs, `finemath`, `MegaMath`, `cosmopedia-v2`, `FOLIO`, `ProofWriter`, `MuSR`).
     - Wire Stage B WSD Annealing (final 12–15%) dedicated high-purity blend (`stack-edu` + official docs + `opc-annealing-corpus`, `FineWeb-Edu`/`FineWiki`/`Essential-Web` forgetting anchor, `FineMath-4+` + `OpenR1-Math-220k` + `OpenThoughts3-1.2M`, `OpenCodeInstruct` + `SmolTalk2` Qwen splits + `Dolci-Instruct-SFT`) emitting dedicated anneal shards with `.domains` sidecars.
     - Wire Stage C & D Modern SFT, On-Policy DPO, and GSPO RLVR loaders (`OpenCodeInstruct`, `OpenThoughts3-1.2M`, `Mixture-of-Thoughts`, `SmolTalk2` Qwen splits, `Nemotron-Post-Training-Dataset` filtered to `cc-by-4.0`, `Dolci-Instruct-SFT`, `DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, `DeepScaleR-Preview-Dataset`, and Docker-only task environments from `SWE-smith` and `SWE-rebench`).
  3. **Decontamination Blocklist Rebuild:**
     - Update `scripts/build_decontam_blocklist.py` and `src/eval/external_sets.py` to populate `eval_sets/decontam/blocklist.txt` and `blocklist.manifest.json` with HumanEval/MBPP, LiveCodeBench, RepoBench, Multi-SWE-bench, GSM8K, and MATH (supporting deterministic offline fixtures and pinned `--allow-network` pulls).

- **Non-Goals:**
  - Running multi-terabyte production downloads or RunPod/R2 full-scale corpus materialization during implementation (all new readers and pipelines are verified via unit tests, mocked/fixture shards, and an end-to-end local sample slice).
  - Modifying model architectures, training loops (`src/train/`), or the Rust harness (`harness/`).
  - Re-introducing or supporting reserve M10 distillation (`#189`).
  - Modifying the native Swift `monica-tokenize` binary itself (Python packing and `run_tokenization_packing` emit `.domains` sidecars cleanly alongside `.bin`/`.bounds`).

## Capabilities

### New Capabilities
- `data/corpus-hygiene-and-filtering`: Hard-exclusion enforcement for Claude-contaminated and license-restricted datasets, AST syntax-parse and code quality filtering, expanded secret/PII scrubbing, and multi-benchmark decontamination blocklist construction.
- `data/pretrain-and-anneal-corpus`: Multi-crawl Essential-Web taxonomy filtering, multi-language Stack-v2 ingestion with unified SWH S3 auth, weighted 2026 Base Pretraining and WSD Annealing corpus blending, M12 49,152-vocab default tokenization, and `.domains` sidecar emission on packed shards.
- `data/posttrain-corpus`: Clean-license 2026 SFT, on-policy DPO, and verifiable RLVR/Docker-only task environment loaders wired to the M12 49,152-vocab tokenizer.

### Modified Capabilities
<!-- No existing spec requirements are changing; all new portable modules comply with existing architecture/portable-seam-hygiene requirements. -->

## Impact

- **Affected Modules (`src/data/`):** `vocab_sample.py`, `stack_v2.py`, `ts_clean.py`, `filters.py`, `shard.py`, `tokenize.py`, `datatrove_pipeline.py`, `instruct_sft.py`, `reasoning_sft.py`, `tool_sft.py`, `sft_sources.py`, `reasoning_traces.py`, plus new portable registry/source modules (`corpus_registry.py`, `rlvr_sources.py`) registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Affected Scripts & Eval Sets:** `scripts/build_corpus.py`, `scripts/build_decontam_blocklist.py`, `scripts/build_rlvr_prompts.py`, `scripts/build_math_rlvr_prompts.py`, `src/eval/external_sets.py`, `eval_sets/decontam/blocklist.txt`, and `eval_sets/decontam/blocklist.manifest.json`.
- **Affected Tests & Docs:** Existing data/decontam test suites in `tests/`, `tests/test_import_guard.py`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
- **Hardware Seam:** All new and modified modules remain strictly above `src/model/interface.py` with zero `mlx`/`torch` imports and lazy optional dependency imports (`datasets`, `datatrove`, `pyarrow`, `fsspec`, `boto3`, `s3fs`).
