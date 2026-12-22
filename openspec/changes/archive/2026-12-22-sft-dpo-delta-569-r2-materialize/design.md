# Design

## Context

See `proposal.md` for motivation and issue `#571` scope.

Current codebase state:
- `src/data/sft_sources.py` already implements `load_oasst2`, `load_aya_dataset`, and `load_taco_sft` (`apache-2.0`) behind `assert_dataset_allowed()`.
- `src/data/dpo_sources.py` already implements `load_oasst2_prefs` (`apache-2.0`) and `load_helpsteer2_prefs` (`cc-by-4.0`) behind `assert_dataset_allowed()` while hard-blocking `Anthropic/hh-rlhf`.
- `src/data/instruct_sft.py` builds Qwen ChatML masked SFT JSONL + `#498` canary decontamination, but its `build_instruct_sft` still defaults to `tokenizer="qwen3"` and omits `vocab_size`, `token_dtype`, `licenses`, and `zero_canary_overlap` from `manifest.json`.
- `src/data/dpo_data.py` still renders legacy `instruct_format.response_spans` rather than Qwen ChatML (`<|im_start|>`/`<|im_end|>`), has no canary decontamination, and emits no manifest.
- `src/data/tokenize.py::load_m12_tokenizer` only accepts local paths (not `s3://gorgon-training/tokenizer/` or `memory://` fsspec URIs).
- `src/data/dpo_loader.py` lacks structural record validation (`load_dpo_records`) matching `src/data/sft_loader.py::load_sft_records`.
- `src/data/r2_sync.py::upload_dir` already enforces two-phase atomic publication (all payload files first, `manifest.json` / `COMMIT` / `LATEST` strictly last).

Hard architectural constraints:
- All new and modified modules in `src/data/` MUST remain strictly above the hardware seam (`src/model/interface.py`): zero `torch`, `mlx`, or `bitsandbytes` imports, verified by `tests/test_import_guard.py`.
- All unit and E2E tests MUST be hermetic and offline (`memory://` / `tmp_path` + fixture rows), with zero live network/RunPod/production R2 writes.

## Goals / Non-Goals

**Goals:**
- Provide a single portable CLI and library (`src/data/posttrain_delta.py`) that atomically materializes, canary-decontaminates, `uint16`-tokenizes (M12 `49,152` vocab), publishes to fsspec/R2, and smoke-verifies both SFT (`s3://gorgon-training/data/sft/delta-569/`) and DPO (`s3://gorgon-training/data/dpo/delta-569/`) corpora.
- Guarantee manifest contract parity (`chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `vocab_size == 49152`, `token_dtype == "uint16"`, `n_decontam_dropped`, `zero_canary_overlap`, per-file SHA-256 digests).
- Provide a turnkey, self-terminating RunPod offload command builder in `scripts/cloud_pod.py` mirroring `#570`'s `build_delta_569_offload_command`.

**Non-Goals:**
- Changing the pretraining WSD shard format or `scripts/build_corpus.py`.
- Changing `scripts/sft.py` or `scripts/dpo.py` training loops.

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Sources["Clean-License Sources (#569)"]
        SFT_SRC["sft_sources.py<br/>oasst2, aya_dataset, taco_sft"]
        DPO_SRC["dpo_sources.py<br/>oasst2, helpsteer2<br/>(hh-rlhf blocked)"]
    end

    TOK["tokenize.py::load_m12_tokenizer<br/>s3://gorgon-training/tokenizer/<br/>(49,152 vocab, uint16)"]

    subgraph Builder["src/data/posttrain_delta.py (Portable)"]
        DECON["#498 Canary Decontaminator<br/>enforce_canaries=True"]
        CHAT["chat_template.py<br/>Qwen ChatML + &lt;|im_end|&gt;"]
        PACK["uint16 Bounds + SHA-256<br/>cleaned + tokenized + manifest.json"]
    end

    subgraph R2["Atomic fsspec / R2 Publication (r2_sync.upload_dir)"]
        R2_SFT["s3://gorgon-training/data/sft/delta-569/<br/>cleaned/records.jsonl<br/>tokenized/instruct.jsonl<br/>manifest.json (last)"]
        R2_DPO["s3://gorgon-training/data/dpo/delta-569/<br/>cleaned/records.jsonl<br/>tokenized/dpo.jsonl<br/>manifest.json (last)"]
    end

    subgraph Verify["Loader Smoke Validation (--verify)"]
        V_SFT["verify_sft_delta_uri<br/>SHA-256 + Canary + SFTLoader"]
        V_DPO["verify_dpo_delta_uri<br/>SHA-256 + Canary + DPOLoader"]
    end

    SFT_SRC --> DECON
    DPO_SRC --> DECON
    TOK --> CHAT
    DECON --> CHAT --> PACK
    PACK --> R2_SFT --> V_SFT
    PACK --> R2_DPO --> V_DPO
```

## Decisions

### 1. Remote Tokenizer Resolution in `src/data/tokenize.py::load_m12_tokenizer`
- **Decision:** When `model_id` is a string containing `"://"` (e.g., `s3://gorgon-training/tokenizer/` or `memory://<ns>/tokenizer/tokenizer.json`), lazily call `src.data.r2_sync._fs_for(str(model_id))`. If the remote path is a directory, append `/tokenizer.json`. Copy the file into a temporary directory, load via `M12Tokenizer` (which parses `tokenizer.json` eagerly into memory or `_HFTokenizer.from_file`), and clean up the temporary directory immediately after loading.
- **Rationale:** Matches `_materialize_tokenizer_json` in `src/data/datatrove_pipeline.py` while making `load_m12_tokenizer("s3://gorgon-training/tokenizer/")` work everywhere (`posttrain_delta.py`, `instruct_sft.py`, `sft_sources.py`, `dpo_sources.py`) without duplicating fsspec logic.
- **Alternative considered:** Requiring callers to manually download `tokenizer.json` before invoking `load_m12_tokenizer`. Rejected because issue `#571` explicitly targets `s3://gorgon-training/tokenizer/` as a first-class URI input.
- **Note on `M12Tokenizer.vocab_path`:** When loaded from a remote URI, ensure `M12Tokenizer` loads its BPE tables eagerly (or reads via `_hf_tok` / eagerly populated pure-Python tables) before the temporary file is removed so subsequent `.encode()` calls never fail on a deleted temp path.

### 2. Artifact Layout Under `s3://gorgon-training/data/{sft,dpo}/delta-569/`
- **Decision:** Publish a self-contained, `sft_corpus.py`-compatible tree under each delta URI:
  - **SFT (`<sft_uri>/`):**
    - `cleaned/records.jsonl` — tokenizer-agnostic `{messages, source, license}` rows post-canary-decontamination.
    - `tokenized/instruct.jsonl` — response-masked `{input_ids, target_ids, loss_mask}` rows rendered under Qwen ChatML (`chat_eos == "<|im_end|>"`).
    - `tokenized/manifest.json` — copy of the manifest so `sft_corpus.resolve_sft_corpus(<local>/tokenized, forms=["instruct"])` works directly out of the box.
    - `manifest.json` — root manifest written **strictly last** by `r2_sync.upload_dir` (since `manifest.json` is in `_POINTER_FILENAMES`).
  - **DPO (`<dpo_uri>/`):**
    - `cleaned/records.jsonl` — tokenizer-agnostic `{prompt, chosen, rejected, source, license}` rows post-canary-decontamination.
    - `tokenized/dpo.jsonl` — Qwen ChatML response-masked `{chosen_input_ids, chosen_target_ids, chosen_mask, rejected_input_ids, rejected_target_ids, rejected_mask}` rows.
    - `tokenized/manifest.json` — copy of the manifest alongside `dpo.jsonl`.
    - `manifest.json` — root manifest written **strictly last** by `r2_sync.upload_dir`.
- **Manifest schema (shared across SFT & DPO):**
  - `kind`: `"sft"` or `"dpo"`
  - `delta_id`: `"delta-569"`
  - `tokenizer`: `"m12"` (or configured tokenizer name)
  - `tokenizer_uri`: resolved URI/path (or `null` for `--byte-fallback`)
  - `vocab_size`: `int` (`49152` for M12; `256` for `ByteTokenizer`)
  - `token_dtype`: `"uint16"` (enforced `< 65536` and `< vocab_size`)
  - `template`: `"qwen-chatml"`
  - `chat_eos`: `"<|im_end|>"`
  - `seq_len`: `int` (default `8192`)
  - `max_seq_len`: `int` (default `8192`)
  - `enforce_canaries`: `bool` (default `True`)
  - `n_decontam_dropped`: `int`
  - `zero_canary_overlap`: `bool` (`True`)
  - `n_records`: `int`, `n_skipped`: `int`, `n_tokens` (SFT) / `n_tokens_chosen` & `n_tokens_rejected` (DPO)
  - `sources`: `{source_name: count}`
  - `licenses`: `{source_name: spdx_license}`
  - `files`: `{"cleaned/records.jsonl": {"bytes": ..., "sha256": ...}, "tokenized/{instruct|dpo}.jsonl": {"bytes": ..., "sha256": ...}}`
- **Rationale:** Putting `manifest.json` at the root AND `tokenized/manifest.json` inside `tokenized/` satisfies both atomic R2 publication (`upload_dir` writes `manifest.json` last) and direct `resolve_sft_corpus` / `SFTLoader` / `DPOLoader` consumption after `r2_sync.download_dir`.

### 3. ChatML Rendering for DPO Delta Materialization
- **Decision:** In `src/data/posttrain_delta.py` (and a reusable helper `build_chat_dpo_record`), render both `chosen` and `rejected` sides via `instruct_sft._record_from_messages` (`chat_template.response_spans`, Qwen ChatML with `<|im_end|>` as the trained stop token and zero extra EOS appended). Keep legacy `src/data/dpo_data.py::build_dpo_records` backward-compatible for existing tests while adding ChatML support cleanly.
- **Rationale:** Aligns DPO with SFT and serving on the `chat_eos == "<|im_end|>"` invariant (`docs/design/11-post-training.md`) without breaking existing legacy `test_dpo_data.py` tests.

### 4. CLI Flags for `python -m src.data.posttrain_delta`
- `--sft-sources` (default: `oasst2 aya_dataset taco_sft`)
- `--dpo-sources` (default: `oasst2 helpsteer2`)
- `--sft-out` (default: `s3://gorgon-training/data/sft/delta-569`)
- `--dpo-out` (default: `s3://gorgon-training/data/dpo/delta-569`)
- `--tokenizer` (default: `m12`, choices: `m12`, `qwen3`, `qwen25`, `olmo`, `starcoder2`)
- `--tokenizer-uri` / `--model-id` (default: `s3://gorgon-training/tokenizer/tokenizer.json` when `--tokenizer m12` and not `--byte-fallback`)
- `--byte-fallback` (offline testing only)
- `--seq-len` (default: `8192`), `--max-seq-len` (default: `8192`)
- `--max-per-source` (optional `int` cap for smoke runs)
- `--skip-sft` / `--skip-dpo` (allow running one corpus independently)
- `--verify` (run `verify_sft_delta_uri` / `verify_dpo_delta_uri` immediately after publishing)
- `--verify-only` (skip build/upload and only run smoke verification against `--sft-out` / `--dpo-out`)
- `--expected-vocab-size` (default: `49152`, or `256` when `--byte-fallback`)
- `--batch-size` (default: `2`, for `SFTLoader`/`DPOLoader` smoke batches)

### 5. `scripts/cloud_pod.py::build_sft_dpo_delta_569_offload_command`
- **Decision:** Add `build_sft_dpo_delta_569_offload_command(...)` mirroring `build_delta_569_offload_command`, invoking `python3 -m src.data.posttrain_delta` with `--verify`, wrapped in `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)`.

## Risks / Trade-offs

- **[Risk] `M12Tokenizer` lazy pure-Python table loading after temp file cleanup** → **Mitigation:** When `load_m12_tokenizer` downloads a remote `tokenizer.json` into a `TemporaryDirectory`, eagerly initialize `_ensure_py_tables()` if `_hf_tok is None` before exiting the temp context so pure-Python fallback encoding works without re-reading disk.
- **[Risk] `upload_dir` uploads both `tokenized/manifest.json` and root `manifest.json`** → **Mitigation:** `r2_sync.upload_dir` sorts pointer files by `(pointer_rank[p.name], rel_posix)`, so `manifest.json` (root, shorter path) would sort before `tokenized/manifest.json`! Wait: check `sorted` order: `"manifest.json" < "tokenized/manifest.json"` lexicographically, meaning `tokenized/manifest.json` would upload after root `manifest.json` (both after all `.jsonl` payloads). Both are strictly after all `.jsonl` payloads, which preserves payload-before-manifest atomicity; we can also name the root pointer or verify in tests that all `.jsonl` files strictly precede every `manifest.json` in `upload_dir`'s return order.
- **[Risk] Large HF splits (`oasst2`, `aya_dataset`, `taco_sft`, `helpsteer2`) in memory during cleaned+tokenized pass** → **Mitigation:** Stream cleaned JSONL to disk first, then re-read cleaned JSONL line-by-line during tokenization instead of holding all rows in a Python list in RAM.
- **[Risk] Silent mask shift in `DPOLoader`** → **Mitigation:** Add `load_dpo_records` structural validation in `src/data/dpo_loader.py` mirroring `load_sft_records`.
