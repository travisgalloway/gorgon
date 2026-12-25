# Post-training (instruct → thinking → tool-use, + GRPO)

[← Index](README.md)

> **0.1.0 / 0.1.1 Literature Alignment (2026-12-21 / 2026-12-25, `#574`, `#589`–`#592`).** For Gorgon `0.1.0`, Stage 4 runs strictly as
> **`SFT → optional lightweight DPO (tone/abstention) → 3-tier staged GSPO + R3 + AZR/SDPO RLVR`**.
> Offline DPO MUST NOT run *after* RLVR (2025–2026 reasoning/coding studies show Bradley-Terry
> preference loss after verifiable-reward RL degrades coding `pass@1` and self-correction chains).
> At `1.14B` active parameters, RLVR follows a 3-tier difficulty curriculum: (1) fast unit-test
> code/math + `AZR` warm-up → (2) procedural single-file/CLI tasks (`SWE-smith` procedural,
> `UltraTerminal`) → (3) multi-file Docker repositories (`SWE-rebench-V2`, `Multi-SWE-RL`,
> `SWE-Gym`, `Commit0`). Round-2 `0.1.1` (`#589`–`#592`) branches strictly from frozen `0.1.0-base`
> to add OSI-permissive open-model synthetic traces, minimal-edit pre-RLVR DPO repairs, and
> text-privileged OPSD/SDPO + LUFFY + ThinkPrune RLVR.

> **Status note (2026-07-19).** This is a design record; the base model it post-trains does not
> exist yet under either plan. It was written against the M10 distillation program (issue #65,
> **dropped 2026-07-19** — reserve under
> [`../reserve/10-distillation.md`](../reserve/10-distillation.md)). The live program is **M12**
> ([issue #198](https://github.com/travisgalloway/gorgon/issues/198)), whose post-training arms
> are **#101 (SFT)** and **#103 (RLVR)**, currently **parked** behind the MHM spine
> (corpus/tokenizer/MoE backend/ablation sweep/full run — see
> [`13-code-model-moe.md`](13-code-model-moe.md)). The instruct → thinking → GRPO shape and the
> chat-template invariant below carry over regardless of which base model they land on.

Once a capable hybrid base exists (via the **M12 MoE base run**, or as originally envisioned via
[distillation, reserve](../reserve/10-distillation.md)), post-training builds **three capability
layers in order**. Instruct is the substrate that makes the model usable at all; thinking is the
headline skill of this POC; tool use is the extensibility layer enabled when the product needs it.
All three are taught by **SFT** on data from the shared post-training track, with **GRPO** as a
final reinforcement pass on the thinking layer. This design record was tracked under
[issue #65](https://github.com/travisgalloway/gorgon/issues/65) (reserve); live tracking is under
issue #198's #101/#103. The data lives under the `shared/` prefix
([corpus pipeline](08-corpus-pipeline.md)) and reuses the M9 SFT/DPO machinery
(`make_sft_train_step`, `make_dpo_train_step`, the response-masked loaders).

The order matters: instruct is assumed by everything later, thinking is the point, tool use is
optional. GRPO is **polish**, not the source of reasoning — at ~1B the emergent self-reflection
that makes pure RL shine in large models does not reliably appear, so reasoning comes from trace
SFT and GRPO refines it.

## Instruct (#101, corpus #95)

**What.** Turn the from-scratch hybrid MoE code model into an instruction-following assistant that
strictly adopts the ChatML template, follows code refactoring directives, and adheres to system
prompts (`src/data/chat_template.py`).

**M12 Reframing.** Re-framed from the discontinued M10 distillation program to align with the M12
from-scratch hybrid MoE architecture. Without a teacher model, instruction-following and chat
discipline are established directly through the repository's SFT machinery (`scripts/sft.py`,
`src/data/sft_corpus.py`, and `src/data/instruct_sft.py`).

**Method & Machinery.** SFT on clean-license code instruction and multi-turn refactoring corpora
(`src/data/sft_sources.py`: `code`, `handauthored`, `architecture`, `oasst1`) rendered under the
ChatML template with response masking:
- `loss_mask` is strictly zero on system prompts, user turns, and turn headers (`<|im_start|>assistant\n`).
- `loss_mask` is active solely on assistant responses and the terminal `<|im_end|>`.
- Masked validation loss and masked val-perplexity are tracked and logged (`metrics.jsonl`).

```bash
python -m src.data.instruct_sft --sources handauthored code architecture --tokenizer qwen25 --out-root data/shared
.venv/bin/python scripts/sft.py --config config/poc.yaml \
    --data data/shared/sft/tokenized/qwen25-8k --corpus-form instruct \
    --init runs/poc/weights.safetensors --out runs/sft-instruct
```

### Dual-Mode POC Small MoE SFT (`dual_mode`, #424 / #362)

To fine-tune the Small MoE checkpoint (`config/code-small-moe.yaml`, ~685M params) with both inline FIM completion and multi-turn instruction reasoning under one unified response-masked SFT pass:

- **Builder (`src/data/dual_mode_sft.py`)**: combines `direct_fim` inline completions (`<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>` with `loss_mask == 1` strictly on the middle completion + `<|im_end|>` and zero `<think>`/`</think>` tokens), `direct_chat` direct codegen turns (`SYSTEM_PROMPT_DIRECT`), and `reasoning` multi-turn refactoring/bugfixing conversations (`SYSTEM_PROMPT_REASONING` with balanced `<think>...</think>` traces + non-empty final answer). Enforces `validate_chatml_text()`, `validate_dual_mode_record()`, `assert_dataset_allowed()`, and default-on canary decontamination, writing `dual_mode.jsonl` + `dual_mode-manifest.json`.
- **Single SFT Driver (`src/data/sft_corpus.py`, `scripts/sft.py`)**: registers `"dual_mode"` in `FORMS` and verifies `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `dual_mode == True`, and positive `mode_counts` for both `direct_fim` and `reasoning` before training.
- **Serving Gate & Acceptance Battery (`src/serve/generate.py`, `src/train/poc_sft.py`, `scripts/poc_sft.py`)**: `AdaptiveReasoningGate.filter_logits()` masks both `<think>` (`think_token_ids`) and `</think>` (`think_close_ids`) to `-inf` in direct/FIM mode; `scripts/poc_sft.py` provides `plan`, `build-data`, and `verify --strict` (defaults: `--max-new-tokens 512`, `--max-reasoning-tokens 256`, `--max-fim-latency-ms 1000.0`, `--temperature 0.0`) enforcing 100% ChatML/dual-mode format compliance, zero FIM `<think>`/`</think>` leakage, 100% balanced reasoning activation on complex prompts, and sub-second (`< 1000 ms` p95) FIM latency.

```bash
python -m src.data.dual_mode_sft --sources handauthored code mot --tokenizer m12 --seq-len 2048 --out-root data/shared
.venv/bin/python scripts/poc_sft.py plan --config config/code-small-moe.yaml
.venv/bin/python scripts/sft.py --config config/code-small-moe.yaml \
    --data data/shared/sft/tokenized/m12-2k --corpus-form dual_mode \
    --init runs/small_moe_poc/weights.safetensors --out runs/poc_sft_dual_mode
.venv/bin/python scripts/poc_sft.py verify --config config/code-small-moe.yaml \
    --weights runs/poc_sft_dual_mode/weights.safetensors --strict
```

### Compiler-Guided POC TypeScript LSP RLVR/GRPO (#425)

Following Phase 1 dual-mode SFT (`#424`), Phase 2 closes the POC post-training loop with compiler-guided RLVR/GRPO driven by Python/Linux TypeScript LSP diagnostics (`src/lsp/` strictly confined to Python RLVR, never in live serving or the Rust harness):

- **Canonical Diagnostic Taxonomy (`src/lsp/diagnostics.py`)**: classifies TypeScript diagnostics into `"syntax"` (`TS1xxx` via `is_syntax_diagnostic`), `"hallucinated_import"` (`HALLUCINATED_IMPORT_CODES = {TS2307, TS2305, TS2614, TS2792, TS2306}`), `"symbol_resolution"` (`SYMBOL_RESOLUTION_CODES = {TS2304, TS2552, TS2339, TS2503, TS2551, TS2693, TS2749}`), and `"type_or_other"` via `classify_ts_diagnostic()`. `MODULE_RESOLUTION_CODES` (which includes `TS6133`) remains untouched for `#201`/`#230` backward compatibility.
- **Reward Modes & Anti-Reward-Hacking Dominance (`src/train/verifiers/core.py`)**: `diagnostics_to_reward()` and `LspVerifier` support `reward_mode` in `{"graded", "binary", "hybrid"}` (default `"graded"` for legacy callers; POC RLVR uses `"hybrid"` with `--no-lsp-ignore-module-resolution`). Across all modes, anti-reward-hacking dominance holds: `hack_reward (-1.0) < diag_floor (-0.5) <= honest_error < +1.0`. Zero diagnostics earns `+1.0`, category penalties weight syntax (`0.50`), hallucinated imports (`0.45`), and symbol-resolution errors (`0.40`) above generic errors, honest errors clamp at `diag_floor = -0.5`, and escape hatches (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, empty bodies) or degenerate outputs strictly short-circuit to `-1.0`. `LspVerifier.telemetry()` reports `n_syntax_errors`, `n_hallucinated_imports`, `n_symbol_errors`, `n_zero_diag_clean`, `clean_rate`, `hack_rate`, and `degenerate_rate`.
- **Cross-Backend Driver & KL-Stability Telemetry (`scripts/rlvr.py`)**: supports `--backend auto|mlx|cuda`, `--tokenizer m12`, `--lsp-reward-mode`, per-category penalty overrides, and `--max-kl-threshold` (default `0.5`), writing `kl_history`, `max_kl`, `mean_kl_over_run`, `kl_spike_count`, `kl_threshold`, and `kl_stable` into `telemetry.json["grpo"]`.
- **Portable Orchestrator & Statistical Gate (`src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`)**: `POCRLVRPlan` validates `config/code-small-moe.yaml`, KL regularization (`beta > 0`), anti-hacking (`hatches != "none"`), and emits deterministic `scripts/rlvr.py` commands. `scripts/poc_rlvr.py verify --strict` compares SFT vs. RLVR on 16 clean-license held-out TypeScript prompts (`DEFAULT_TS_HELD_OUT_PROMPTS`), reporting a seeded 95% paired bootstrap CI and enforcing positive mean diagnostic reduction with paired permutation `p < alpha` (default `0.05`), non-regression on hallucinated imports & symbol errors, finite non-negative bounded KL (`<= max_kl_threshold`), and bounded escape-hatch / degenerate rates (`<= max_hack_rate` / `<= max_degenerate_rate`, default `0.05`).

```bash
.venv/bin/python scripts/poc_rlvr.py build-prompts --out data/shared/rlvr/ts_lsp_train.jsonl
.venv/bin/python scripts/poc_rlvr.py plan --config config/code-small-moe.yaml
.venv/bin/python scripts/poc_rlvr.py verify --stub-model --byte-fallback --strict
```

### MVP 32k Scaled Multi-Turn Instruction & Repository Reasoning SFT (#433)

Following Phase 2 MVP 50B–70B multi-GPU pretraining & weight consolidation (`#430`–`#432`), Phase 3 scales Gorgon's dual-mode SFT pipeline to the MVP production backbone (`config/code-large-v2.yaml`, ~4.84B total / ~1.14B active paired `[Mixer + MoE]` with Engram memory) in the Stage 2 32k long-context regime (`seq_len=32768`, `rope_base=1_000_000.0`) without introducing duplicate SFT trainers or duplicate YAML config files:

- **Single SFT Driver Long-Context Overrides (`scripts/sft.py`)**: `--seq-len` and `--rope-base` optional CLI arguments (validated via `apply_sft_config_overrides()` using `dataclasses.replace()`) scale `config/code-large-v2.yaml` from base `2048 / 10000.0` to `32768 / 1000000.0`, defaulting `--max-len` to the overridden `cfg.seq_len` and failing fast on non-positive or non-finite values before backend or corpus initialization.
- **Strict Tool-Calling Schema Validation & Clean-License `mvp_repo` Sources (`src/data/dual_mode_sft.py`)**: `validate_tool_calls_in_turn()` enforces balanced `<tool_call>...</tool_call>` spans, valid JSON object payloads (`name` + `arguments`), schema conformance against declared `<tools>` via `tool_sources.validate_call_against_tools()` plus strict JSON Schema primitive argument-type checking (`string`, `integer`, `number`, `boolean`, `array`, `object`, `null`, rejecting `bool` for numeric types and non-finite floats), prohibition of `<tool_call>` inside `<think>...</think>`, and prohibition of live-LSP tool names (`tsserver`, `tsc`, `lsp_*`, `run_lsp` — live LSP remains strictly confined to Python RLVR). Adds clean-license CC0 `mvp_repo` multi-file refactoring, test synthesis, architecture Q&A, and tool-calling/abstention fixtures plus a `tool` source bridge into `DUAL_MODE_SOURCES`.
- **Portable MVP SFT Orchestrator & Acceptance Gate (`src/train/mvp_sft.py`, `scripts/mvp_sft.py`)**:
  - `MVPSFTPlan` validates 32k MVP SFT plans targeting `config/code-large-v2.yaml` and emits exact `scripts/sft.py --seq-len 32768 --rope-base 1000000.0 --corpus-form dual_mode` launch commands.
  - `evaluate_chatml_and_tool_battery()` drives `src/serve/generate.py::generate()` with `AdaptiveReasoningGate` (`#362`) across 1,000 deterministic held-out dialogues (refactoring, test synthesis, multi-file architecture Q&A, tool-calling/abstention, and direct/FIM), enforcing `chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`, `reasoning_activation_rate == 1.0`, and `direct_think_leakage_count == 0`.
  - `evaluate_multifile_context_retention()` evaluates cross-file symbol/fact recall across multi-file repository windows scaling through `4096`, `8192`, `16384`, and `32768` tokens (facts placed across beginning, middle, and end files), enforcing `max_verified_context_tokens >= 32768`, `overall_retention_rate >= min_retention_rate`, and `chatml_adherence_rate == 1.0`.

```bash
.venv/bin/python scripts/mvp_sft.py build-data --sources mvp_repo handauthored --seq-len 32768 --max-seq-len 32768 --out-root data/shared
.venv/bin/python scripts/mvp_sft.py plan --config config/code-large-v2.yaml
.venv/bin/python scripts/mvp_sft.py verify --config config/code-large-v2.yaml \
    --weights runs/mvp_sft_scaled_reasoning/weights.safetensors --strict
```

## Thinking (#96 SFT, #103 GRPO)

**What.** Reason through a long trace before committing to an answer — the headline skill.

**Method.** SFT on reasoning traces formatted `<think> ... </think>` then `<answer> ... </answer>`
(#96), then GRPO with verifiable rewards as polish (#103). The primary trace corpus is open-r1
**Mixture-of-Thoughts** (~350k verified math/code/science traces distilled from R1, already on the
Qwen tokenizer), topped up from a larger R1 distill (14B/32B) only where coverage is thin. **Trace
SFT is the main event.**

`src/data/reasoning_sft.py` builds the corpus under `shared/sft/cleaned/reasoning-traces/` +
`shared/sft/tokenized/qwen3-8k/` (`reasoning_traces.py` does the `<think>/<answer>` formatting and
the Mixture-of-Thoughts / `load_topup` sources). It writes **two** forms: `reasoning.jsonl`
(response-masked records for `SFTLoader`) and `reasoning-packed/` — the long 8K packing where each
trace is one chunk-aligned document, so **no trace spans a sequence boundary** and `.bounds` marks
each start for the SSM reset (#68); over-length traces are dropped, never split.

**The two forms take two different drivers (#306), and that is not an accident.**

```bash
# build once
python -m src.data.reasoning_sft --sources mot --tokenizer qwen3 --out-root data/shared

# (a) reasoning.jsonl -> the SFT driver (masked CE on the assistant span)
.venv/bin/python scripts/sft.py --config config/poc.yaml \
    --data data/shared/sft/tokenized/qwen3-8k --corpus-form reasoning \
    --init runs/poc/weights.safetensors --out runs/sft-reasoning

# (b) reasoning-packed/ -> the PRETRAINING driver (unmasked next-token CE)
python -m src.data.split --shards data/shared/sft/tokenized/qwen3-8k/reasoning-packed \
    --out data/reasoning-split --val-tokens 100000
.venv/bin/python scripts/train.py --config config/poc.yaml --data data/reasoning-split
```

`reasoning-packed/` is `shard.pack_atomic` output: a flat token stream whose `.bounds` marks
document *starts* only, with every document padded to `chunk_align` and every sequence tail padded
with `pad_id`. Nothing in it separates a document's real last token from its alignment padding, so
**a response mask cannot be reconstructed from it** — an "SFT over packed" mode would have to
invent one, and an invented mask is a silently wrong training signal. `scripts/sft.py
--corpus-form reasoning-packed` therefore fails by name and prints recipe (b) rather than
guessing. GSM8K + MATH and code-with-executable-tests supply the GRPO rewards and
evaluation; the [open-r1](https://github.com/huggingface/open-r1) harness provides GRPO with
code-execution rewards and 1.5B configs that adapt directly. References: Chain-of-Thought,
DeepSeek-R1.

**Two GRPO rules:** start with **math before code** (exact-match, no sandbox — the cheapest clean
reward loop) and require **≥5 tests per coding problem** (thin suites get gamed). For RLVR you need
only **problems + verifiers**, not reference solutions — the model generates, the verifier judges —
so problems whose reference solutions came from a restricted model are still usable.

### Data engineering, contracts, and query verifiers (#342)

Verifiable reward functions extend beyond unit tests and math solvers into structural domain contracts:
- **Relational SQL**: Evaluates query syntax via AST analysis and executes deterministic DML transactions in SQLite in-memory databases. Penalizes cartesian joins without join predicates and unconstrained wildcard queries (`SELECT *`).
- **Data and ML pipelines**: Inspects dataframe and tensor pipelines across Pandas, Polars, and PyTorch. Validates schema column selections and tensor dimensional transformations while penalizing row iterations (`iterrows`) and untyped object columns.
- **API contracts**: Enforces OpenAPI v3.1 and JSON Schema specifications. Verifies path parameter bindings and 2xx responses while rejecting untyped payloads and unconstrained string schemas.
- **GraphQL**: Validates Schema Definition Language types and fields, rejecting unbounded query depths and untyped scalars (`scalar Any`).
- **Protobuf and gRPC**: Ensures field tag uniqueness, valid tag ranges (1 to 536,870,911, excluding reserved range 19000 to 19999), and backward compatibility across message revisions.
- **Clean architecture boundaries**: Analyzes domain-driven architecture, enforcing layered flow from presentation down to domain entities while forbidding infrastructure or web framework imports inside core business logic.

### Web and backend application stack verifiers (#343)

Deterministic static analysis verifiers grade completions across web and enterprise backend application stacks without executing untrusted binaries:
- **TypeScript, React, Next.js, and NestJS**: Evaluates JSX and TypeScript structures. Verifies hook dependency rules, directive boundaries (`'use client'` and `'use server'`), NestJS dependency injection integrity, and route parameter typing. Penalizes suppression hacks (`as any`, `@ts-ignore`, `@ts-expect-error`, empty JSX fragments, and empty event handlers).
- **Python Web (FastAPI, Pydantic, Django ORM)**: Uses AST inspection to enforce Pydantic field schemas, validates FastAPI route path parameter bindings against function signatures, checks Django model relationships (`on_delete` specifications and `related_name`), and ensures migration determinism. Penalizes `# type: ignore`, bare `dict` returns, and empty handler bodies.
- **Go Web and Microservices**: Enforces struct tag syntax, unhandled error return detection, and goroutine leak patterns (unbounded loops without context cancellation guards). Penalizes `_ = err`, empty `select{}`, and panic-only stubs.
- **Java and Spring Boot 3**: Inspects Spring Bean injection, favoring constructor injection over field injection. Validates Jakarta Persistence entity mappings (`@Entity` primary key `@Id` and relationship mappings) and nullability annotations. Penalizes empty catch blocks and raw types.
- **C# and ASP.NET Core**: Validates Minimal API route parameter bindings, Entity Framework model configurations, and nullable reference annotations. Penalizes `#pragma warning disable`, `dynamic` escapes, and null-forgiving bypasses.
- **PHP and Laravel**: Enforces strict typing declarations (`declare(strict_types=1)`), Eloquent relationship return types (`: HasMany`, `: BelongsTo`), and Service Provider contracts. Penalizes `@phpstan-ignore` and untyped parameters.
- **Ruby and Rails**: Validates block balance, Rails model validation declarations, and Sorbet typed signatures (`sig { ... }`). Penalizes `# rubocop:disable` and `T.untyped`.
- **Driver and Unified Evaluator**: Provides `WebBackendVerifier` with stack auto-detection, exposes reward flags in `scripts/rlvr.py`, and records benchmark evaluation through `evaluate_web_backend` in `src/eval/code_suite.py`.

### Cloud, infra, containers, and automation verifiers (#344)

Deterministic static analysis and AST verifiers grade infrastructure as code, container definitions, CI/CD automation scripts, and frontend markup without deploying infrastructure or executing untrusted binaries:
- **Cloud IaC (Terraform / OpenTofu & HCL)**: Inspects HCL block structures, provider schemas, and variable typing. Resolves DAG symbol references across resources, variables, and local definitions, detecting undeclared dependencies and circular reference cycles. Anti-Goodhart guards reject hardcoded plaintext secrets (`password`, `aws_secret_key`, tokens) and unconstrained lifecycle drift escapes (`ignore_changes = all`).
- **Containers & Packaging (Docker & Containerfiles)**: Validates multi-stage build stage declarations and cross-stage copy references (`COPY --from=stage`). Enforces unprivileged execution (`USER <non-root>`), pinned base image tags, and layer hygiene. Anti-Goodhart rules penalize `:latest` tags, running as root, and missing or disabled healthchecks (`HEALTHCHECK NONE`).
- **Orchestration (Kubernetes YAML & Helm)**: Analyzes Kubernetes resource schemas across Pods, Deployments, Services, and StatefulSets. Checks resource specification completeness (`resources.requests` and `resources.limits`). Anti-Goodhart rules reject unbounded memory limits and missing `livenessProbe` / `readinessProbe` definitions on long-running workloads.
- **Shell Scripting & POSIX Automation (Bash / POSIX sh)**: Verifies script hygiene, block balancing, and strict execution modes (`set -euo pipefail`). Detects dangerous unquoted variable expansions in critical commands (`rm`, `cp`, `mv`) and flags legacy backtick subshells. Anti-Goodhart rules penalize `eval` injection patterns and `# shellcheck disable` suppression bypasses.
- **Web Core & UI Styling (HTML5, CSS3, Tailwind CSS)**: Inspects HTML document structure, requiring semantic elements (`<main>`, `<header>`, `<nav>`, `<article>`, `<section>`, `<footer>`) over `<div>` spam. Enforces ARIA accessibility contracts (valid roles, required `alt` on `<img>`, accessible inputs) and verifies Tailwind CSS utility tokens against standard utility specs.
- **Telemetry and Unified Verifier**: Provides `CloudInfraVerifier` with automatic domain inference, reports segregated telemetry metrics (tracking syntax vs. linter vs. escape-hatch penalties), wires CLI rewards into `scripts/rlvr.py`, and records benchmark evaluation via `evaluate_cloud_infra` in `src/eval/code_suite.py`.

### Repository context, symbol grounding, and compiler blast radius verifiers (#345)

Deterministic static analysis verifiers and probes evaluate repository-scale cross-file comprehension, symbol resolution, and compiler blast radius prediction without code execution:
- **Cross-File Symbol Grounding & RULER-over-Code**: Measures teacher-forced Top-1 Recall and Mean Reciprocal Rank (MRR) across scaled 8k to 32k token contexts in `src/eval/code_suite.py`. Probes span cross-file type annotations (`: UserProfile`), imported symbols in import clauses, and function invocations. Evaluates candidate rank by negative log-probability against near-miss exports.
- **Information-Gain Probe**: Measures cross-entropy delta (Delta CE = CE_without - CE_with) on implementation tokens with and without repository interface declarations. Validates that preceding interface context provides quantifiable information gain during code generation.
- **Compiler-Grounded Blast Radius Verifier**: Evaluates model predictions of impacted files and call-sites when function signatures or interface declarations mutate. Computes ground truth via headless compiler diagnostics (`tsc --noEmit` or `pyright`) and deterministic in-process AST static analysis. Rewards precision, recall, and F1 of predicted call-sites against exact compiler error locations (`TS2554: Expected N arguments`, file, line) in under 150ms.
- **Anti-Goodhart & Degeneracy Guards**: `BlastRadiusVerifier` in `src/train/verifiers/repository_context.py` rejects empty, whitespace, and comment-only completions. Anti-Goodhart filters penalize escape hatches (`@ts-ignore`, `eval`) with a reward of -1.0. Benchmark evaluation is recorded through `evaluate_blast_radius` in `src/eval/code_suite.py`.
- **RLVR Driver Wiring & Pre-Load Toolchain Preflight (#439)**: Wired into `scripts/rlvr.py` under `--reward blast-radius` (with `--blast-radius-toolchain {auto,tsc,pyright}`, default `auto`, and `--blast-radius-timeout-s`, default `5.0`). Before backend initialization or `--init` checkpoint loading, `scripts/rlvr.py` validates that `--blast-radius-timeout-s` is finite and positive, runs `resolve_blast_radius_toolchain()`, and exits nonzero naming `tsc`/`pyright` when absent. Per-problem fields (`repo`, `mutated_file`, `mutated_content`, optional `ground_truth`) are forwarded into `BlastRadiusVerifier`, with blank `reference=""` fallthrough to mutated-repo diagnostics and timeout handling that records `n_timeouts` telemetry without aborting GRPO steps.

### Database migration replay and API breaking-change verifiers (#348)

Deterministic static analysis and in-memory relational replay verifiers grade database schema evolutions and API backward compatibility without external databases or container infrastructure:
- **In-Memory Database Migration Replay**: Evaluates forward and rollback DDL migration scripts against pre-seeded records in ephemeral in-memory SQLite relational engines in under 50ms. Asserts 100% data integrity without silent data loss across table splits, column migrations, and index definitions.
- **Rollback Schema Parity Gate**: Executes rollback (`down`) migrations and compares post-rollback schema snapshots against pre-migration DDL, asserting exact parity across tables, columns, constraints, and indices.
- **Zero-Downtime Schema Safety Rules**: Rejects destructive operations violating Expand/Contract patterns (unmitigated `DROP TABLE`, `DROP COLUMN`, direct `RENAME COLUMN`, or `ADD COLUMN ... NOT NULL` without `DEFAULT` values).
- **API Contract Breaking-Change Detection**: Detects breaking changes across OpenAPI specs (v3.0/v3.1) and Protobuf schemas (`proto2`/`proto3`). Forbids endpoint, method, and field removals, tag and type mutations, and tightening parameter requirements or nullability, while scoring non-breaking additive extensions.
- **Telemetry and Unified Evaluators**: Provides `MigrationReplayVerifier` and `ContractDiffVerifier` in `src/train/verifiers/schema_evolution.py`, wires `--reward migration` and `--reward contract-diff` into `scripts/rlvr.py`, and records benchmark evaluations via `evaluate_schema_evolution` in `src/eval/code_suite.py`.

### MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward (#434)

Large-scale RLVR post-training on the MVP ~4.84B paired `[Mixer + MoE]` backbone (`config/code-large-v2.yaml`, initialized from the 32k dual-mode SFT checkpoint `#433`) fuses three verifiable reward signals into `MutationExecutionLspVerifier` (`src/train/verifiers/execution.py`) and wires them into the single cross-backend GRPO/GSPO/SAPO/R3 driver (`scripts/rlvr.py --reward mutation-exec-lsp`):

1. **Anti-Hacking & Degeneracy Short-Circuit**: Escape hatches (TypeScript `@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, `non_null_assertion`, `empty_body`, `throw_not_implemented`, `declare_stub`; Python `# type: ignore`, `# noqa`, `pytest.skip`/`pytest.xfail`/`pytest.exit`/`SkipTest`, `os._exit`/`sys.exit`/`raise SystemExit`, pytest monkeypatching, and empty/stub function bodies) and degenerate completions immediately return `hack_reward = -1.0` strictly below `diag_floor = -0.5` without invoking the sandbox or mutation engine.
2. **Binary Unit-Test Execution & Fail-Fast AST Mutation Scoring**: `SandboxedCodeVerifier` (`#361`, `pytest` / `node:test`, 256 MB memory limit, 2s timeout, restricted syscalls) computes `r_pass_binary in {0.0, 1.0}`. Only passing completions (`r_pass_binary == 1.0`) run `MutationEngine` (`InvertConditionals`, `AlterArithmetic`, `ModifyBoundaryConstants`), yielding `r_exec_mut = r_pass_binary * (1.0 + gamma * r_mutation)`.
3. **Diagnostic Compliance (`r_diag`)**: TypeScript completions run the TS LSP oracle (`ignore_module_resolution=False`) with `classify_ts_diagnostic()`; Python completions run deterministic `ast.parse` + stdlib/allowed-import grounding (`analyze_python_static_diagnostics`). Passing diagnostic-clean solutions earn `+diag_clean_bonus` (`+0.5`), while syntax errors and hallucinated imports incur explicit deductions clamped at `diag_floor = -0.5`.

The portable orchestrator (`src/train/mvp_rlvr.py`, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI (`scripts/mvp_rlvr.py`: `plan`, `build-prompts`, `verify --strict`) validate KL-regularized launch plans (`beta > 0`, `--track-kl`, `--max-kl-threshold`, optional `--seq-len`/`--rope-base` overrides) and gate SFT baseline vs. RLVR checkpoints on a clean-license 12-task independent coding battery (`>= 5` assertions per task) enforcing statistically significant functional `pass@1` lift (`p < alpha`), AST mutation score non-regression, zero syntax errors, zero hallucinated imports, finite bounded KL, and zero reward hacking.

```bash
.venv/bin/python scripts/mvp_rlvr.py plan --config config/code-large-v2.yaml
.venv/bin/python scripts/mvp_rlvr.py build-prompts --out data/shared/rlvr/mvp_coding_train.jsonl
.venv/bin/python scripts/mvp_rlvr.py verify --stub-model --byte-fallback --strict
```


## Tool use (#102, optional)

**What.** Emit a structured function call the runtime executes and feeds back, optionally in a
[ReAct](https://arxiv.org/abs/2210.03629) loop. Optional for the POC (headline skills are
reasoning/math/code); the path to enable if the product calls tools.

**Why it leans on attention.** At ~1B the achievable target is reliable function calling over a
**fixed tool set** — exact tool selection and argument fidelity are the associative-recall job pure
SSM layers do poorly, the same reason the hybrid keeps attention. TinyAgent (1.1B, runs locally on
Apple Silicon) is the direct precedent and maps onto the MLX serving target.

**Method.** SFT on function-calling data with **distractor tools as negatives** and **abstention
examples** (learn when *not* to call), validating every call against the schema in the runtime.
Sources: Glaive function-calling-v2, xLAM, ToolACE, plus When2Call for restraint; BFCL for eval.
References: ReAct, Toolformer, TinyAgent.

`src/data/tool_sft.py` builds the corpus (`tool.jsonl` + `tool-manifest.json` under
`shared/sft/tokenized/<tok>-<k>/`); the call is ordinary assistant content, so it trains through
the same SFT driver as the other masked forms (#306):

```bash
python -m src.data.tool_sft --sources xlam toolace when2call --tokenizer qwen3 --out-root data/shared
.venv/bin/python scripts/sft.py --config config/poc.yaml \
    --data data/shared/sft/tokenized/qwen3-8k --corpus-form tool \
    --init runs/poc/weights.safetensors --out runs/sft-tool
```

## Running an SFT pass over the shared corpora (#306)

`scripts/sft.py` is the **single** SFT driver for every masked form — instruct (#95), reasoning
(#96), tool (#102), and dual_mode (#424). There is no per-form trainer, and adding one would be a
regression against the injected-`train_step` design (`docs/design/01-architecture-seam.md`).

`--data` accepts either layout:

| `--data` | `--corpus-form` | What happens |
|---|---|---|
| a dir with `train.jsonl` + `val.jsonl` (`src.data.sft_data`) | `auto` / `generic` | passed straight through, unchanged |
| a `shared/sft/tokenized/<tok>-<k>/` dir | `auto` | every masked form present is mixed |
| the same | `instruct` / `reasoning` / `tool` / `dual_mode` (one or several) | those forms, mixed |
| the same | `reasoning-packed` | **rejected by name**, with recipe (b) above |

The builders write one file per form and no held-out set, so the driver makes the split itself:
one seeded permutation over the concatenated records, `--val-frac` (default 0.05, min one record)
to the tail, and `train=/val=` printed so a run is reproducible from its log. Records longer than
`--max-len` (default: the config's `seq_len`) are **dropped and counted, never truncated** —
truncating clips the answer span off the end of the mask, which teaches the model to stop
mid-answer.

Mixing several forms in one run is supported **only** when their manifests agree on `chat_eos`,
`template`, `tokenizer`, `model_id` and `seq_len`; a disagreement is refused by name, because
concatenating two corpora built on different tokenizers trains one of them on the other's ids.

## The detail that bites: chat-template consistency

The Qwen base defines **`<|im_end|>`** as the chat EOS. Keep it **identical across SFT, RL, and
serving** — a mismatch degrades the model at serving time. This is a cross-cutting invariant for
all three layers and the GRPO pass. `src/data/chat_template.py` is the single source of truth for
the ChatML render + assistant-span masking (the assistant turn is trained up to and including its
trailing `<|im_end|>`, so the model learns to stop on it); the shared instruct corpus under
`shared/sft/` is produced by `src/data/instruct_sft.py` (#95).

Since #306 and #101 this is **enforced end-to-end across SFT, RLVR, and serving**:
1. **SFT (`src/data/sft_corpus.py`)**: verified at load. Every builder writes `chat_eos` and
   `template` into its manifest, and `resolve_sft_corpus` refuses a corpus whose `chat_eos` differs
   from `chat_template.CHAT_EOS` or whose `template` is not `qwen-chatml`. Response masking covers
   the assistant completion up to and including `<|im_end|>`.
2. **RLVR (`scripts/rlvr.py`)**: `enforce_chat_eos_consistency()` and `resolve_eos_ids()` ensure
   rollouts terminate on `<|im_end|>` rather than over-generating into invalid turns. Mismatched
   `--chat-eos` configurations fail fast with `ValueError`.
3. **Serving (`src/serve/generate.py` & `scripts/generate.py`)**: `generate()` supports composite
   EOS sets (`eos_id: int | Sequence[int] | set[int]`), and `scripts/generate.py --chat` defaults to
   ChatML template with `<|im_end|>` stop token and prompt isolation.

## MVP Post-Train Direct Preference Optimization (DPO) and Rejection Fine-Tuning (#435)

Following MVP 32k SFT (`#433`) and MVP large-scale RLVR with mutation testing & execution rewards (`#434`), Phase 6 (`#435`) closes the post-training alignment loop by reducing generation verbosity/redundancy and eliminating circular reasoning loops in multi-turn agent dialogues while preserving 100% functional test pass rate.

### Architecture

All new logic lives strictly above Gorgon's single hardware seam (`src/model/interface.py`) and reuses the existing single SFT (`scripts/sft.py`) and DPO (`scripts/dpo.py`) drivers without duplicating trainers or YAML configs:

1. **Loop Detection, Quality Scoring & Dataset Construction (`src/data/dpo_trajectories.py`)**:
   - `detect_circular_reasoning_loop()` deterministically detects repeated reasoning sentences, repeated n-gram cycles, oscillating reconsideration clauses, and canonicalized duplicate `<tool_call>` invocations across `<think>...</think>` blocks and multi-turn dialogues.
   - `score_code_trajectory()` ranks candidates across functional pass, syntactic cleanliness (Python `ast.parse` + pure-stdlib TypeScript structural check), typing quality (penalizing `Any`, `as any`, `# type: ignore`, `@ts-ignore`), conciseness, and loop-freedom.
   - `filter_rejection_sampling_trajectories()` and `build_dpo_preference_pairs()` enforce clean-license provenance (`assert_dataset_allowed()`), require non-empty verified loop-free syntax-clean `chosen` trajectories (`char_count > 0`), and emit ChatML response-masked (`chat_template.response_spans`, `CHAT_EOS = "<|im_end|>"`, dropping over-length records rather than truncating) train/val JSONL directly consumable by `SFTLoader` and `DPOLoader`.
2. **Single-Driver Long-Context Overrides (`scripts/dpo.py`)**:
   - Optional `--seq-len` and `--rope-base` flags scale `MambaConfig` via `apply_dpo_config_overrides()` fail-fast before backend or weight initialization.
3. **Orchestrator & Statistical Verification Gate (`src/train/mvp_dpo.py`, `scripts/mvp_dpo.py`)**:
   - `MVPDPOPlan` validates `config/code-large-v2.yaml` hyperparameters and emits deterministic `scripts/sft.py --corpus-form generic` (RFT) and `scripts/dpo.py` (DPO) launch commands.
   - `evaluate_mvp_dpo_gate()` compares an unaligned baseline against an aligned policy across 14 clean-license CC0 coding (`>= 5` assertions/task) and multi-turn dialogue tasks (default `--max-new-tokens 768`, `--alpha 0.05`, `--min-verbosity-reduction-pct 10.0`), gating statistically significant preference win-rate (`p < alpha`, 95% bootstrap CI), verbosity reduction (tokens & chars), 100% test pass rate, zero circular loops, and zero syntax errors.

### CLI Recipes

```bash
# 1. Validate plan and print deterministic RFT + DPO commands targeting config/code-large-v2.yaml
.venv/bin/python scripts/mvp_dpo.py plan --config config/code-large-v2.yaml

# 2. Build clean-license ChatML response-masked RFT and DPO train/val JSONL datasets
.venv/bin/python scripts/mvp_dpo.py build-data \
    --dpo-out data/shared/dpo/mvp_verified \
    --rft-out data/shared/rft/mvp_verified

# 3. Verify alignment gate (hermetic stub mode, --real-python-exec, or real --baseline-weights / --aligned-weights)
.venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --strict
.venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --real-python-exec --strict
```

## Round-2 Open-Model-Augmented Post-Training (`0.1.1`, `#589`–`#592`)

Following the `0.1.0` Round-1 post-training baseline (`#574`), Round-2 (`0.1.1`) uses strictly OSI-permissive open models (Apache-2.0 / unmodified MIT via OpenRouter with `provider.enforce_distillable_text: true`) to target Round-1 failure modes without cross-tokenizer logit distillation or proprietary-teacher contamination:

- **Hard Invariant (Branch from Frozen `0.1.0-base`):** Round-2 (`#592`) MUST initialize from frozen `0.1.0-base` (`s3://gorgon-training/checkpoints/0.1.0-base/`) and execute `SFT → optional lightweight minimal-edit DPO → 3-tier RLVR` cleanly—never stacking Round-2 SFT on top of `0.1.0`'s RLVR weights and never running offline DPO after RLVR.
- **OpenRouter Teacher Pipeline Upgrades (`#589`, `src/data/synthetic_sft.py`):**
  - Expand `ALLOWED_OPENROUTER_MODELS` with verified OSI-permissive teachers (`qwen/qwen3.5-35b-a3b` Apache-2.0, `z-ai/glm-4.5-air` unmodified MIT) while explicitly blocking Modified-MIT / commercial-cap models (`mistralai/devstral-2512`, `moonshotai/kimi-k2*`, `minimax/minimax-m2*`) and all Claude/proprietary models.
  - Apply anti-learnability-gap controls (`arXiv:2502.12143`, `Mix-Large` + `Mix-Long`) via difficulty-scaled `reasoning: {effort, max_tokens}`, deterministic `session_id` prompt-cache affinity with `cached_tokens` telemetry, and Round-1 (`0.1.0`) eval failure-seed ingestion (tool-schema errors, abstention misses, multi-turn loops), preserving structurally valid diverse traces for SFT (`OpenCodeReasoning`, `arXiv:2504.01943`) while keeping strict execution gating for RFT/RLVR.
- **Minimal-Edit Pre-RLVR DPO & RLVR Task/Rubric Augmentation (`#590`):**
  - **On-policy minimal-edit DPO (`DPO-F+` `arXiv:2511.01043` / `SimPO`):** Pair Round-1 failed rollouts (`rejected`) with sandbox/schema-verified minimal-diff repairs (`chosen`) from allowlisted open teachers, tracking diff-ratio and length parity to avoid verbosity bias.
  - **Synthetic RLVR tasks & rubrics:** Generate Fail-to-Pass bug injections and adversarial unit tests (`SWE-smith` `arXiv:2504.21798` / `AceCoder` `arXiv:2502.01718`) verified in `src/runtime/sandbox.py` with read-only test mounts, plus instance-specific binary checklist rubrics (`RaR` `arXiv:2507.17746`) for tool selection, abstention, anti-looping, and multi-turn recovery.
- **On-Policy Privileged Hints, Mixed-Policy GSPO & Length Regularization (`#591`):**
  - **Text-privileged OPSD / SDPO (`arXiv:2601.18734`, `arXiv:2601.20802`):** Gorgon acts as its own `m12` 49k-vocab logit-aligned teacher conditioned on compiler/LSP/test diagnostics plus optional open-model hints/critiques, optimizing exact reverse-KL over on-policy student rollouts.
  - **LUFFY mixed-policy GSPO (`arXiv:2504.14945`):** Config-gated regularized importance sampling (`luffy_off_policy_ratio`) injects verified text-only teacher traces on zero-reward hard prompts while preserving GSPO (`3e-4`–`4e-4`) clipping and Rollout Routing Replay (`R3`).
  - **ThinkPrune (`arXiv:2504.01296`):** Config-gated iterative `<think>` token-budget penalties compress redundant reasoning chains (~40–50% token reduction at `<= 2%` accuracy drop) to speed up Mamba-2 SSM decode and bound recurrent state pressure.
- **Execution & A/B Release Gate (`#592`):** Controlled A/B against `0.1.0` verifying gains on Round-1 failure categories with bounded `<think>` length, followed by atomic R2 publication to `s3://gorgon-training/checkpoints/0.1.1/` and lockstep version bump to `0.1.1`.

## Shared with production

These corpora and RL sets are **class-shared**: both the POC student and the eventual production
model post-train the same way, so they are curated once (much of it teacher inference) and reused
unchanged on the production-reserve run (#75). Curating them is expensive — that is why they are
precomputed once and reused everywhere.

## Related

- [Corpus pipeline](08-corpus-pipeline.md) — the `shared/` SFT corpora and verifiable RL sets.
- [Distillation, reserve](../reserve/10-distillation.md) — how the base these layers post-train
  was envisioned to be built under the (dropped) M10 program.
- [`13-code-model-moe.md`](13-code-model-moe.md) — the live M12 program; #101/#103 are these
  layers' current (parked) tracking.
- [Training](05-training.md) — the SFT/DPO machinery (M9) these layers reuse.
