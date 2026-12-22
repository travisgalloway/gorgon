# Design

## Context

See `proposal.md` for motivation and affected issues (`#426`, `#446`). Current repository state inspected in this worktree:

- **Diagnostic eval suite (`scripts/eval_code_suite.py`)** already implements deterministic `recall`, `needle`, `fim`, and `external` suites, writing `summaries.{recall,needle,fim,external}.overall` (with `recall.overall.mrr` and `recall.overall.rank_top1_rate`).
- **Small-MoE acceptance gate (`src/train/small_moe_run.py`)** already implements `verify_recall_acceptance()`, `verify_routing_specialization()`, and `verify_small_moe_acceptance()`, but `verify_recall_acceptance()` currently looks up flat keys (`rank_top1` / `top1`, `ce_nats` / `ce`) instead of `eval_code_suite.py`'s nested `summaries.recall.overall` (`rank_top1_rate`, `ce`), and returns `passed=True` when `mrr is None` if `token_accuracy > 0`.
- **MTP speculative decode (`src/serve/spec_decode.py`)** already implements portable `spec_decode(..., use_mtp=True)` and `propose_mtp(...)`. However, `scripts/spec_decode.py` is an MLX-only single-prompt spike taking a binary split directory (`--data`), and `tests/test_mtp.py::test_spec_decode_native_mtp_code_benchmark` only tests a 2-layer toy on a repeating 6-integer cycle.
- **Available local checkpoints**: Only tiny toy checkpoints (`runs/demo_run/weights.safetensors`, `runs/local_e2e/weights.safetensors`, 2-layer `d_model=64`, no MoE, no MTP) exist in the main workspace's gitignored `runs/` directory; no trained 685M post-trained POC Small MoE checkpoint or trained MTP checkpoint is checked into git. Checked-in code eval sets include `eval_sets/humaneval_ts/humaneval_ts.jsonl` (164 TypeScript prompts), `eval_sets/code_recall/fixture_repo.jsonl` (14 TypeScript files), and `eval_sets/code_needle/haystack.jsonl`.
- **Hard architectural constraint**: Single hardware seam (`src/model/interface.py`). All new modules in `src/eval/` and `src/train/` MUST stay pure Python/numpy (zero module-level `mlx`/`torch`/`bitsandbytes` imports) and be registered in `tests/test_import_guard.py::PORTABLE_MODULES`. Backend imports stay strictly inside CLI entrypoints (`scripts/`).

## Architecture Overview

```mermaid
flowchart LR
    subgraph CLI["CLI Drivers (Backend Imports Local)"]
        PCLI["scripts/eval_poc_post_train.py"]
        MCLI["scripts/eval_mtp_code_bench.py"]
        EC["scripts/eval_code_suite.py"]
    end

    subgraph Portable["Portable Layer (Above Hardware Seam)"]
        PE["src/eval/poc_post_train_eval.py"]
        SMR["src/train/small_moe_run.py"]
        MB["src/eval/mtp_code_bench.py"]
        SD["src/serve/spec_decode.py"]
    end

    subgraph Artifacts["Checked-in Eval Sets & Results"]
        ES["eval_sets/{code_recall,code_needle,humaneval_ts,external}"]
        RPOC["results/poc_post_train_eval.json"]
        RMTP["results/mtp_code_benchmark.json"]
        DOCS["docs/{benchmarks,feature-matrix,test-plan}.md"]
    end

    PCLI --> PE
    PCLI --> EC
    PE --> SMR
    EC --> ES
    PCLI --> RPOC

    MCLI --> MB
    MB --> SD
    MB --> ES
    MCLI --> RMTP
    RPOC --> DOCS
    RMTP --> DOCS
```

## Goals / Non-Goals

**Goals:**
- Provide clean, portable, backend-agnostic orchestration for `#426` (`src/eval/poc_post_train_eval.py` + `scripts/eval_poc_post_train.py`) and `#446` (`src/eval/mtp_code_bench.py` + `scripts/eval_mtp_code_bench.py`).
- Align `src/train/small_moe_run.py::verify_recall_acceptance()` with `scripts/eval_code_suite.py` output schema and enforce fail-closed behavior on missing `mrr` or stub provenance.
- Produce real, honest, reproducible measurements in `results/poc_post_train_eval.json`, `results/mtp_code_benchmark.json`, and `docs/benchmarks.md`, with explicit provenance distinguishing local smoke/small checkpoints from full-scale 685M/4.8B post-trained checkpoints.
- Rename the synthetic repeating-cycle test in `tests/test_mtp.py` and honestly reconcile `#356`'s `>60%` claim across living docs if the real code-benchmark measurement is `<= 60%`.

**Non-Goals:**
- Changing MTP training code, Soft-MTP KL loss math, or model architectures.
- Launching paid cloud GPU jobs or fabricating 685M checkpoint results.

## Decisions

### 1. Bridge `scripts/eval_code_suite.py` via a dedicated portable orchestrator rather than duplicating suite logic
- **Choice**: Add `src/eval/poc_post_train_eval.py` (`POCPostTrainEvalPlan`, `extract_recall_metrics()`, `evaluate_poc_post_train_gate()`, `build_poc_post_train_report()`) and `scripts/eval_poc_post_train.py` that invokes `scripts/eval_code_suite.py` (or loads an existing `--suite-results` JSON) plus an optional `--routing-report` JSON (e.g., `results/routing_specialization_poc.json`), then passes normalized metrics into `src/train/small_moe_run.py::verify_small_moe_acceptance()`.
- **CLI flags (`scripts/eval_poc_post_train.py`)**:
  - `--config <yaml>`, `--checkpoint <safetensors>`, `--backend {auto,mlx,cuda}`, `--stub-model`
  - `--byte-tokenizer` or `--tokenizer-json <path>`
  - `--suites recall,needle,fim,external` (default)
  - `--context-lens 512,1024,4096,16384,32768` (configurable; default `512,1024` for fast local runs, `512,1024,4096,16384,32768` for full 32k runs)
  - `--depths 0.0,0.25,0.5,0.75,1.0`, `--limit <int>`, `--batch-size <int>`, `--seed <int>`
  - `--routing-report <json>` (optional path to MoE routing specialization report for combined `verify_small_moe_acceptance()`)
  - `--suite-results <json>` (optional pre-computed `eval_code_suite.py` JSON to gate offline without re-running)
  - `--min-mrr 0.15`, `--strict` (exit non-zero if `accepted` is `False`)
  - `--output results/poc_post_train_eval.json`, `--transcript <jsonl>`
- **Alternative considered**: Embedding `small_moe_run.py` gating directly inside `scripts/eval_code_suite.py`. Rejected because `eval_code_suite.py` is a general multi-milestone driver (`#221`, `#362`, `#365`) and should stay decoupled from POC Small-MoE acceptance policy.

### 2. Fail-closed `verify_recall_acceptance()` schema normalization in `src/train/small_moe_run.py`
- **Choice**: Update `verify_recall_acceptance(recall_results, *, min_mrr=0.15, provenance_kind=None)`:
  - Accept either a flat dict (`{"mrr": ..., "rank_top1": ...}`) or a full `eval_code_suite.py` results dict (`summaries.recall.overall`).
  - Read `top1` from `rank_top1_rate`, `rank_top1`, or `top1`, and `ce` from `ce_nats` or `ce`.
  - If `provenance_kind == "stub_offline"` (or `model.kind` starts with `"stub"`), return `status="STUB_ONLY"`, `passed=False` so stub runs never falsely clear quality gates.
  - If `mrr is None`, return `status="BLIND"`, `passed=False` (adhering to the BLIND rule already used in `verify_routing_specialization()`).
  - Preserve full backward compatibility for existing `tests/test_small_moe_run.py` callers passing valid flat dicts with numeric `mrr`.
- **Alternative considered**: Keeping `mrr is None` as `passed=True`. Rejected because it violates the repo's BLIND invariant ("a check that cannot observe its target reports `BLIND`, never healthy").

### 3. Portable MTP code-completion benchmark (`src/eval/mtp_code_bench.py` + `scripts/eval_mtp_code_bench.py`)
- **Choice**: Build a portable benchmark library `src/eval/mtp_code_bench.py` operating on any object exposing `step(tokens, state, return_hidden=...)` and `mtp_blocks` (conforming to `src/serve/spec_decode.py::spec_decode(..., use_mtp=True)`):
  - Prompt loaders for checked-in eval sets:
    - `humaneval_ts`: loads `eval_sets/humaneval_ts/humaneval_ts.jsonl` (`id`, `prompt`).
    - `code_recall`: loads `eval_sets/code_recall/fixture_repo.jsonl` (splits each file at a deterministic prefix ratio into a code-completion prompt).
  - Per-prompt evaluation:
    - Encodes prompt (via `--tokenizer-json` or `--byte-tokenizer`), runs `spec_decode(model, prompt_ids, max_new=..., gamma=..., use_mtp=True)`.
    - Optionally runs greedy-equivalence verification (`verify_greedy=True` by default on the first `N` prompts or all prompts) comparing `spec_decode(..., use_mtp=True)` token-for-token against unspeculated greedy `model.step` decoding.
    - Aggregates `total_drafted`, `total_accepted`, `accept_rate = total_accepted / total_drafted`, `mean_prompt_accept_rate`, `tokens_per_round`, `tokens_per_second`, and `meets_60pct_claim = (accept_rate > 0.60)`.
  - CLI driver `scripts/eval_mtp_code_bench.py` flags:
    - `--config <yaml>`, `--checkpoint <safetensors>`, `--backend {auto,mlx,cuda}`
    - `--eval-set {humaneval_ts,code_recall}` (default `humaneval_ts`), `--eval-path <jsonl>`, `--limit <int>` (e.g., `20` for fast local runs, `None` for full 164 prompts)
    - `--byte-tokenizer` or `--tokenizer-json <path>`
    - `--max-new 32`, `--gamma 1`, `--seed 0`, `--verify-greedy` (default `True`)
    - `--train-local-steps <int>` (optional: trains a small deterministic local checkpoint with `mtp_depth >= 1` and optional `--mtp-soft-kl-weight` on clean-license TypeScript files from `eval_sets/code_recall/fixture_repo.jsonl` or `data/` when no pre-trained MTP checkpoint exists on disk, saving it to a specified `--save-checkpoint` path and recording `provenance_kind: "local_trained_small_checkpoint"` — never claiming full-scale training!)
    - `--output results/mtp_code_benchmark.json`, `--strict-60pct` (optional gate flag; default exits `0` while accurately recording `meets_60pct_claim`)
- **Alternative considered**: Modifying `scripts/spec_decode.py` directly. Rejected because `scripts/spec_decode.py` is an MLX-only single-prompt spike tied to binary `PackedLoader` splits (`--data`), whereas `#446` requires evaluating checked-in code-completion JSONL sets across backends with structured provenance output.

### 4. Honest local measurement & claim reconciliation
- **Choice**:
  - For `#426`: Run `scripts/eval_poc_post_train.py` locally against a real local checkpoint (and `results/routing_specialization_poc.json`) to produce `results/poc_post_train_eval.json` with exact measured numbers, full provenance, and explicit `hardware_pending` / gate status noting that full 685M post-trained Small MoE (`config/code-small-moe.yaml`) weights are not checked in locally.
  - For `#446`: Run `scripts/eval_mtp_code_bench.py` on a real trained local MTP checkpoint (`mtp_depth=1`, `mtp_soft_kl_weight=1.0`, trained cleanly on local TypeScript code) over `eval_sets/humaneval_ts/humaneval_ts.jsonl`, write `results/mtp_code_benchmark.json`, and log the exact measured rate, checkpoint/config, eval set, and command in `docs/benchmarks.md`.
  - If the measured code-benchmark acceptance rate is `<= 60%`, update `docs/feature-matrix.md` (`MODEL-13`), `docs/design/21-p0-p1-training-and-quantization-upgrades.md` (and `docs/design/13-code-model-moe.md` if it mentions the claim), and `docs/test-plan.md` to reflect the honest measured status rather than leaving `#356`'s unverified `>60%` claim standing.

## Risks / Trade-offs

- **[Risk] No 685M post-trained POC checkpoint or full-scale MTP checkpoint exists on local disk** → Mitigation: Never fabricate metrics or pass quality gates on stub models. Record real local checkpoint runs with explicit `provenance_kind`, exact commands, and `hardware_pending` / `meets_60pct_claim: false` flags so that running the exact same CLI against a cloud-trained checkpoint later produces drop-in verified results.
- **[Risk] 32k-token needle evaluation on CPU/small local RAM can be slow if run at full 5-depth × 5-length grid** → Mitigation: Support configurable `--context-lens` and `--limit` on `scripts/eval_poc_post_train.py`, unit-test 32k grid plan validation and argument propagation statically/hermetically, and run the local measurement at a practical context-length grid while documenting the exact 32k command for GPU/full-checkpoint execution.
- **[Risk] Breaking existing `tests/test_small_moe_run.py` callers when tightening `verify_recall_acceptance()`** → Mitigation: Inspect all existing callers of `verify_recall_acceptance` before editing; keep the default signature backward-compatible and only return `BLIND`/`STUB_ONLY` when `mrr is None` or stub provenance is explicitly present.
