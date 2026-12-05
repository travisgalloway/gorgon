# Design

## Context

See `proposal.md` for motivation and issue **#469** scope, and `specs/data/*/spec.md` for behavioral contracts.

The current `src/data/` package sits entirely above the single hardware seam (`src/model/interface.py`) and is guarded by `tests/test_import_guard.py::PORTABLE_MODULES`. Optional heavy dependencies (`datasets`, `datatrove`, `pyarrow`, `fsspec`, `boto3`, `s3fs`) are imported lazily inside functions so the main Python environment and CI can import and test all portable logic without installing cloud/datatrove extras.

Key existing entry points and bottlenecks shaping this design:
- `src/data/vocab_sample.py:42` pins `ESSENTIAL_WEB_DIR` to `crawl=CC-MAIN-2013-20`.
- `src/data/stack_v2.py` uses signed `boto3` S3 clients while `src/data/datatrove_pipeline.py:366` falls back to `s3fs.S3FileSystem(anon=True)`, causing SWH auth mismatches.
- `src/data/ts_clean.py` invokes isolated-file `tsc --noEmit`, which rejected 200/200 real-world sample files due to unresolved project context and ambient types.
- `src/data/filters.py` redacts basic keys/emails via `_SCRUBBERS` but misses IPv4/IPv6 addresses, JWTs, and `sk-`/`sk-ant-` API keys.
- `src/data/shard.py` (`pack_sequences` / `pack_atomic`) writes `.bin` and `.bounds` sidecars but does not emit `.domains` uint8 sidecars.
- `src/data/tokenize.py` lacks an M12 49,152-vocab loader; `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, and `src/data/tool_sft.py` only accept `qwen3`/`qwen25`/`olmo`/`starcoder2`; `scripts/build_corpus.py:65` defaults to `vocab-32768.json`.
- `eval_sets/decontam/blocklist.txt` currently covers only checked-in TypeScript fixtures and lacks LiveCodeBench, Multi-SWE-bench, GSM8K, and MATH coverage.

```mermaid
flowchart LR
  subgraph Sources["2026 Clean-License Sources"]
    S1["Stage A: Base Pretraining (85-88%)"]
    S2["Stage B: WSD Annealing (12-15%)"]
    S3["Stage C/D: SFT, On-Policy DPO, RLVR"]
  end

  subgraph Guard["Hygiene & Exclusion Gate"]
    EX["corpus_registry.py\nHard-Exclusion Gate"]
    FLT["filters.py + ts_clean.py\nLicense, AST/Quality, SecretScrubber"]
    DEC["dedup.py + blocklist.txt\n13/7-gram Decontam"]
  end

  subgraph Pack["M12 49,152-Vocab Tokenize & Pack"]
    TOK["tokenize.py (m12 / uint16)"]
    SHD["shard.py + datatrove_pipeline.py\n.bin + .bounds + .domains + manifest.json"]
  end

  S1 --> EX
  S2 --> EX
  S3 --> EX
  EX --> FLT --> DEC --> TOK --> SHD
```

## Goals / Non-Goals

**Goals:**
- Centralize clean-license source metadata and hard-exclusion enforcement in a single portable module (`src/data/corpus_registry.py`) invoked before any reader opens remote or local shards.
- Unify Software Heritage S3 authentication, multi-crawl Essential-Web taxonomy filtering, and multi-language Stack-v2 ingestion without breaking offline fixture injection in tests.
- Provide deterministic weighted blending for Stage A (Base Pretraining) and Stage B (WSD Annealing) with `.domains` uint8 sidecar emission alongside `.bin`/`.bounds`.
- Wire the M12 49,152-vocab tokenizer (`m12`, `uint16`) across `scripts/build_corpus.py`, `src/data/tokenize.py`, `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, and `src/data/tool_sft.py`.
- Replace isolated-file `tsc_clean` with portable AST/syntax + code quality heuristics and expand `scrub_secrets` regexes without adding external parser dependencies.
- Rebuild `eval_sets/decontam/blocklist.txt` and `blocklist.manifest.json` reproducibly across HumanEval/MBPP, LiveCodeBench, RepoBench, Multi-SWE-bench, GSM8K, and MATH.

**Non-Goals:**
- Executing full 50B–150B token cloud downloads or R2 uploads in this change.
- Changing the Rust harness (`harness/`), model backends (`src/model/`), or native Swift `monica-tokenize` binary.
- Altering existing `PackedLoader` binary compatibility for `.bin`/`.bounds` files when `.domains` is absent.

## Decisions

### 1. Central Hard-Exclusion & Curriculum Registry (`src/data/corpus_registry.py`)
- **Decision:** Create a pure-stdlib module `src/data/corpus_registry.py` holding:
  - `HARD_EXCLUDED_DATASETS`: mapping canonical lowercased dataset identifiers and aliases to exclusion reasons (`"claude_contaminated"` vs `"license_restricted"`), plus `assert_dataset_allowed(dataset_id: str) -> None` raising `ValueError`.
  - `BASE_PRETRAIN_BLEND` (Stage A, 4 slices totaling 1.0: 45% filtered/repo code, 10% code web/docs/arch, 28% recent web/prose, 17% math/logic/reasoning) and `WSD_ANNEAL_BLEND` (Stage B, 4 slices totaling 1.0: 45% top-tier repo code + official docs, 20% web/docs forgetting anchor, 20% FineMath-4+ & open reasoning, 15% clean QA/code formatting).
  - `STACK_V2_LANGUAGES`: `("TypeScript", "Python", "Rust", "Go", "Java", "C++", "SQL", "Bash")` with normalized `lang` tags.
  - `DOMAIN_IDS`: canonical uint8 mapping (e.g. `0: unknown`, `1: code`, `2: code_docs`, `3: web_prose`, `4: math_reasoning`, `5: sft_qa`, `6: official_docs`) serialized into shard `manifest.json` under `domain_map`.
- **Rationale:** Every reader (`datatrove_pipeline.py`, `sft_sources.py`, `reasoning_traces.py`, `rlvr_sources.py`, `vocab_sample.py`) calls `assert_dataset_allowed()` before touching HF/S3/local data, making it impossible to bypass the non-Claude / commercial-safe invariant by accident.
- **Alternative Considered:** Scattering exclusion sets across `filters.py` and individual loaders. Rejected because new loaders could easily forget to check an exclusion set.

### 2. Multi-Crawl Essential-Web & Unified SWH S3 Auth (`src/data/vocab_sample.py`, `src/data/stack_v2.py`, `src/data/datatrove_pipeline.py`)
- **Decision:**
  - Replace the single-crawl constant `ESSENTIAL_WEB_DIR` in `src/data/vocab_sample.py` with `ESSENTIAL_WEB_DATA_ROOT = f"{ESSENTIAL_WEB_REPO}/data"` and `ESSENTIAL_WEB_CRAWL_RANGE = (2013, 2024)` plus `list_essential_web_files(crawls=None, taxonomy=None)` and optional `taxonomy_categories: Optional[Sequence[str]]` filtering in `iter_essential_web()` and `essential_web_reader()`. Keep `ESSENTIAL_WEB_DIR` as a deprecated alias pointing to `ESSENTIAL_WEB_DATA_ROOT` only if needed for backwards compatibility, or update all callers cleanly.
  - Unify SWH S3 access in `src/data/stack_v2.py`: `resolve_swh_s3()` returns an authenticated `boto3` S3 client when `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` are present (or optional `boto3` default session), and `datatrove_pipeline.py::_download_swh_blob()` delegates to `stack_v2.resolve_swh_s3()` / `stack_v2.download_contents()` instead of constructing `s3fs.S3FileSystem(anon=True)`. Tests continue injecting fake `s3_client` or `rows` with inline `text`/`content`.
- **Rationale:** SWH S3 requires signed requests; unifying on `stack_v2.resolve_swh_s3()` eliminates the auth mismatch between `vocab_sample.py` and `datatrove_pipeline.py`.
- **Alternative Considered:** Keeping `s3fs` with `anon=False` in `datatrove_pipeline.py`. Rejected because it duplicates credential resolution logic and diverges from `stack_v2.download_contents()`.

### 3. Replacing Isolated-File `tsc_clean` with AST Syntax-Parse + Code Quality Heuristics (`src/data/ts_clean.py`, `src/data/filters.py`)
- **Decision:**
  - Add `code_syntax_and_quality_clean(records, *, stats=None)` in `src/data/ts_clean.py` (and wire it as the default code quality filter in `datatrove_pipeline.py` and `scripts/build_ts_clean_corpus.py`):
    - For Python (`lang == "python"`): parse with stdlib `ast.parse()` (rejecting `SyntaxError`).
    - For brace-delimited / C-family / TS / JS / Rust / Go / Java / C++ / SQL / Bash: run a fast, pure-Python lexical/delimiter balance & structure validator (string/comment-aware `{}`, `()`, `[]` balance, non-empty meaningful code ratio, average/max line length bounds, alphanumeric/identifier density, no truncated/binary junk, and SQL/Bash keyword/syntax sanity checks).
  - Keep `tsc_clean()` available as an explicit opt-in legacy helper so existing unit tests or repo-level LSP tools aren't broken unexpectedly, while making `code_syntax_and_quality_clean` the default pipeline gate.
  - Expand `src/data/filters.py::_SCRUBBERS` with compiled regexes for:
    - OpenAI/Anthropic keys: `\bsk-(?:ant-[A-Za-z0-9_-]{16,}|(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,})\b` → `[API_KEY]`
    - JWTs: `\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b` → `[JWT]`
    - IPv4 addresses (valid 0–255 octets, excluding common non-PII loopback/unspecified `0.0.0.0`, `127.0.0.1` or scrubbing all routable IPs while avoiding semver `v1.2.3.4` via boundary checks) → `[IP_ADDRESS]`
    - IPv6 addresses (standard multi-colon forms) → `[IP_ADDRESS]`
- **Rationale:** Zero external dependencies (pure stdlib), keeps `tests/test_import_guard.py` green, and avoids the 100% false-rejection rate of isolated-file `tsc --noEmit`.
- **Alternative Considered:** Adding `tree-sitter` native grammars. Rejected for this milestone because it adds C/wheel build dependencies across Python 3.11/3.14 and macOS/Linux pods.

### 4. M12 49,152-Vocab Tokenizer Wiring & `.domains` Sidecars (`src/data/tokenize.py`, `src/data/shard.py`, `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`, `src/data/*_sft.py`)
- **Decision:**
  - Add `M12Tokenizer` / `load_m12_tokenizer(model_id: str | None = None)` in `src/data/tokenize.py` that loads Gorgon's M12 `vocab-49152.json` (JSON BPE vocabulary) via pure Python or `tokenizers` library when available, exposes `vocab_size == 49152`, `eos_token_id`, `encode()`, and `decode()`, and packs as `uint16`.
  - Wire `"m12"` into `_load_tokenizer()` and `--tokenizer` CLI choices in `src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, and `src/data/tool_sft.py` (making `"m12"` supported and documented as the M12 default alongside legacy `"qwen3"`/`"qwen25"`/`"olmo"`/`"starcoder2"`).
  - Update `scripts/build_corpus.py::find_default_tokenizer()` to check `vocab-49152.json` first and train fallback sample tokenizers with `--vocab-size 49152`.
  - Extend `src/data/shard.py::pack_sequences()` and `pack_atomic()` with optional `doc_domains: Optional[Iterable[int | str]] = None` and `domain_map: Optional[Dict[str, int]] = None`:
    - When `doc_domains` is provided (or when `run_tokenization_packing` packs docs with `domain`/`source` metadata), write `part-XXXXX.domains` (uint8 array of length `n_tokens`, matching `.bin` and `.bounds`) and record `"domain_map"` and `"has_domains": true` in `manifest.json`.
    - When `run_tokenization_packing` invokes the native Swift `monica-tokenize pack` (which does not yet write `.domains`), emit aligned `part-XXXXX.domains` sidecars from the input document domain stream or Python fallback packer so every packed shard directory produced by `run_tokenization_packing` has `.domains` sidecars.
    - Add `open_shard_domains(out_dir, name: str) -> Optional[np.memmap]` in `src/data/shard.py` without breaking `open_shard()`'s 2-tuple return signature.
- **Rationale:** Preserves backward compatibility for all existing `open_shard()` callers while delivering `.domains` sidecars for `src/eval/domain_bpb.py` and `src/eval/moe_routing.py`.

### 5. Weighted Stage A / Stage B Blending & Stage C / D Post-Training Loaders
- **Decision:**
  - Add `weighted_blend_reader(weighted_readers, *, seed=42, limit=-1)` and `stage_a_pretrain_readers(...)` / `stage_b_anneal_readers(...)` in `src/data/datatrove_pipeline.py`, plus `--stage {base,anneal,both}` flag on `scripts/build_corpus.py`. Each reader stamps `metadata["domain"]` (e.g. `"code"`, `"code_docs"`, `"web_prose"`, `"math_reasoning"`, `"sft_qa"`) so `.domains` sidecars populate automatically.
  - Add clean-license 2026 SFT loaders in `src/data/sft_sources.py` (`load_opencodeinstruct`, `load_smoltalk2_qwen`, `load_nemotron_post_training`, `load_dolci_instruct_sft`) and reasoning trace loaders in `src/data/reasoning_traces.py` (`load_openthoughts3`, `load_openr1_math`), each supporting an optional `rows=` parameter for deterministic offline unit tests and calling `assert_dataset_allowed()`.
  - Create `src/data/rlvr_sources.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) with loaders for `DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, `DeepScaleR-Preview-Dataset`, and Docker-only task environment extractors for `SWE-bench/SWE-smith` and `nebius/SWE-rebench` (stripping/rejecting any trajectory fields and enforcing `assert_dataset_allowed()`). Wire these into `scripts/build_rlvr_prompts.py` and `scripts/build_math_rlvr_prompts.py` via `--source` options.

### 6. Decontamination Blocklist Rebuild (`scripts/build_decontam_blocklist.py`, `src/eval/external_sets.py`)
- **Decision:**
  - Register `livecodebench` and `multi-swe-bench` in `src/eval/external_sets.py` with checked-in synthetic fixtures under `eval_sets/external/<name>/fixture.jsonl` (matching existing `repobench`, `multipl-e-humaneval-ts`, `multipl-e-mbpp-ts` pattern).
  - Add `gsm8k` and `math` (`eval_sets/math/gsm8k.jsonl`, `eval_sets/math/math.jsonl`) to `_BUILTIN` in `scripts/build_decontam_blocklist.py`.
  - Rebuild `eval_sets/decontam/blocklist.txt` and `eval_sets/decontam/blocklist.manifest.json` deterministically via `.venv/bin/python scripts/build_decontam_blocklist.py`.

## Risks / Trade-offs

- **[Risk] Swift `monica-tokenize pack` does not natively emit `.domains` sidecars** → Mitigation: In `run_tokenization_packing()`, when using `monica-tokenize`, track per-document domain IDs alongside `.bounds` doc-start boundaries (since each `1` in `.bounds` marks the exact start of the next packed document) to synthesize exact token-aligned `part-XXXXX.domains` files, verified by length assertions (`len(domains) == len(bounds) == len(tokens)`).
- **[Risk] IPv4 regex could over-scrub semantic version numbers (`1.2.3.4`) or test fixtures** → Mitigation: Require valid IPv4 octet range (`0-255`), negative lookbehind for version prefixes (`v`, `version`, `.`), and cover both true positives and false-positive version strings in `tests/test_filters.py`.
- **[Risk] Hugging Face dataset schema drift on 2026 datasets (`stack-edu`, `SmolTalk2`, `OpenCodeInstruct`, `Dolci-Instruct-SFT`)** → Mitigation: Design normalizers to inspect standard field aliases (e.g., `messages`/`conversations`, `prompt`/`input` + `output`/`solution`) with explicit validation errors on unexpected schemas, and unit-test every reader with schema-accurate fixtures.
- **[Risk] Breaking existing tests that assert legacy defaults (`32768`, `tsc_clean`, `qwen3`)** → Mitigation: Keep `tsc_clean` and legacy tokenizer choices (`qwen3`, `qwen25`, `olmo`, `starcoder2`) functional; update targeted assertions in `tests/` where default behavior intentionally changes (`49152`, `ESSENTIAL_WEB_DIR`, rebuilt blocklist).

## Migration Plan

1. Land `src/data/corpus_registry.py` and register all new portable modules in `tests/test_import_guard.py`.
2. Land pipeline bug fixes (`vocab_sample.py`, `stack_v2.py`, `ts_clean.py`, `filters.py`, `tokenize.py`, `shard.py`, `scripts/build_corpus.py`) with unit tests.
3. Land Stage A / Stage B readers & weighted blending in `src/data/datatrove_pipeline.py` and Stage C / D loaders (`sft_sources.py`, `reasoning_traces.py`, `rlvr_sources.py`, SFT/RLVR drivers).
4. Rebuild `eval_sets/decontam/blocklist.txt` and `blocklist.manifest.json`, then run end-to-end sample verification building both Base Pretraining and WSD Annealing shards with `.domains` sidecars and zero decontam overlap.
5. Update `docs/feature-matrix.md` and `docs/test-plan.md` in the final slice.
