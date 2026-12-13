# Design

## Context

See `proposal.md` for motivation and scope (#493). All affected data modules (`src/data/corpus_registry.py`, `src/data/sft_sources.py`, `src/data/tool_sources.py`, `src/data/dpo_sources.py`, `src/data/reasoning_traces.py`) reside **above the hardware seam** (pure Python stdlib, lazy `datasets` imports, guarded by `tests/test_import_guard.py`). Existing drivers `src/data/instruct_sft.py`, `src/data/tool_sft.py`, and `src/data/reasoning_sft.py` already implement `--tokenizer` defaulting to `"m12"` via `load_m12_tokenizer` (`src/data/tokenize.py`), whereas `sft_sources.py:main()` and `dpo_sources.py:main()` still call `load_olmo_tokenizer`.

```mermaid
flowchart TD
    subgraph Registry["src/data/corpus_registry.py"]
        EX["HARD_EXCLUDED_DATASETS\n(+ FORBIDDEN_DATASETS alias)\n+ _FORBIDDEN_SUBSTRINGS"]
        GUARD["assert_dataset_allowed(dataset_id)"]
        BLENDS["BASE_PRETRAIN_BLEND (dolma3_mix-6T-1025)\nWSD_ANNEAL_BLEND (smoltalk2 SFT/Qwen3)\nUPSTREAM_OFFICIAL_DOCS (per-source licenses)"]
        EX --> GUARD
    end

    subgraph Loaders["Above-the-Seam Data Loaders"]
        SFT["src/data/sft_sources.py\nNemotron v2, SmolTalk2 SFT/Qwen3\n(no ultrachat) + M12 CLI"]
        TOOL["src/data/tool_sources.py\nnvidia/When2Call\n(no glaive)"]
        DPO["src/data/dpo_sources.py\nOASST1, SHP + M12 CLI"]
        REAS["src/data/reasoning_traces.py\nMoT, OpenThoughts 1/2/3, OpenR1, load_topup()"]
        RLVR["src/data/rlvr_sources.py\n(already guarded)"]
    end

    SFT -->|pre-download check| GUARD
    TOOL -->|pre-download check| GUARD
    DPO -->|pre-download check| GUARD
    REAS -->|pre-download check| GUARD
    RLVR -->|pre-download check| GUARD
```

## Goals / Non-Goals

**Goals:**
- Ensure every Hugging Face repo ID, config, and split name in `src/data/` resolves cleanly against Hugging Face Hub metadata.
- Block `HuggingFaceH4/ultrachat_200k` and `glaiveai/glaive-function-calling-v2` at the central registry and remove them from active loaders.
- Guarantee `assert_dataset_allowed()` runs before every HF download or iteration across SFT, tool, reasoning (`load_topup` + all HF loaders), DPO, and RLVR loaders.
- Align `sft_sources.py` and `dpo_sources.py` CLIs with the M12 49,152-vocab tokenizer default.
- Align `docs/design/17-agent-harness.md` with the `AGENTS.md` LSP-strictly-in-RLVR boundary.

**Non-Goals:**
- Modifying `src/agent/safety.py` runtime code or `src/lsp/` modules.
- Introducing live network calls into `pytest` unit tests.

## Decisions

1. **Canonical Exclusion Registry + Alias (`src/data/corpus_registry.py`)**:
   - *Decision*: Keep `HARD_EXCLUDED_DATASETS` as the canonical mapping and add `FORBIDDEN_DATASETS = HARD_EXCLUDED_DATASETS` as a module-level alias. Add exact entries and `_FORBIDDEN_SUBSTRINGS` needles for `HuggingFaceH4/ultrachat_200k`, `ultrachat_200k`, `ultrachat`, `glaiveai/glaive-function-calling-v2`, `glaive-function-calling-v2`, and `glaive` under category `"commercial_distilled"`.
   - *Rationale*: Existing tests (`tests/test_filters.py`) import `HARD_EXCLUDED_DATASETS`, while issue #493 refers to `FORBIDDEN_DATASETS`. Aliasing preserves full backwards compatibility while satisfying both names.
   - *Alternative considered*: Renaming `HARD_EXCLUDED_DATASETS` to `FORBIDDEN_DATASETS` — rejected to avoid breaking existing imports.

2. **SmolTalk2 Config & Approved Qwen3 Split Handling (`src/data/sft_sources.py`, `src/data/corpus_registry.py`)**:
   - *Decision*: Define `SMOLTALK2_CONFIG = "SFT"` and `SMOLTALK2_QWEN3_SPLITS = ("smoltalk-everyday-convs-reasoning-Qwen3-32B", "smoltalk-systemchats-Qwen3-32B", "smoltalk-multilingual8-Qwen3-32B")`. Update `load_smoltalk2_qwen(split: str = SMOLTALK2_QWEN3_SPLITS[0], max_examples: Optional[int] = None, *, config: str = SMOLTALK2_CONFIG, rows: Optional[Iterable[dict]] = None)` to pass `config` as the second positional argument to `load_dataset(dataset, config, split=split, streaming=True)` and validate `"qwen" in split.lower()`. Also set `subset="SFT"` and `split="smoltalk-everyday-convs-reasoning-Qwen3-32B"` on `WSD_ANNEAL_BLEND`'s `smoltalk2-qwen` `SourceSpec`.
   - *Rationale*: `HuggingFaceTB/smoltalk2` on HF Hub organizes SFT splits under config `"SFT"` with explicit model-tagged split names; passing `split="qwen3_32b_sft"` without config `"SFT"` raises a `ValueError` on HF Hub.

3. **Versioned HF IDs (`src/data/tool_sources.py`, `src/data/sft_sources.py`, `src/data/corpus_registry.py`)**:
   - *Decision*:
     - `src/data/tool_sources.py:load_when2call`: `"when2call/When2Call"` → `"nvidia/When2Call"` (`cc-by-4.0`).
     - `src/data/sft_sources.py:load_nemotron_post_training`: `"nvidia/Nemotron-Post-Training-Dataset"` → `"nvidia/Nemotron-Post-Training-Dataset-v2"` (retaining strict per-row `license == "cc-by-4.0"` filter).
     - `src/data/corpus_registry.py:BASE_PRETRAIN_BLEND`: `"allenai/dolma3_mix-6T"` → `"allenai/dolma3_mix-6T-1025"`.

4. **Per-Source Licensing for `UPSTREAM_OFFICIAL_DOCS` (`src/data/corpus_registry.py`)**:
   - *Decision*: Replace blanket `"mit"` on the two `upstream/official-docs` `SourceSpec` entries in `BASE_PRETRAIN_BLEND` and `WSD_ANNEAL_BLEND` with `"per-source"`. Verify and accurately tag every tuple in `UPSTREAM_OFFICIAL_DOCS`:
     - `typescript-website`: `"cc-by-4.0"` (content/docs license; code snippets MIT)
     - `mdn-content`: `"cc-by-sa-4.0"`
     - `rust-book`: `"mit-or-apache-2.0"`
     - `kubernetes-website`: `"cc-by-4.0"`
     - `python-docs`: `"psfl"`
     - `rfcs`: `"ietf-trust"`
     And expose `UPSTREAM_OFFICIAL_DOCS_LICENSES: Dict[str, str] = {name: lic for name, _url, lic in UPSTREAM_OFFICIAL_DOCS}` for programmatic lookup.

5. **Uniform `assert_dataset_allowed()` Enforcement**:
   - *Decision*: Call `assert_dataset_allowed(dataset)` at the top of every HF loader function (before lazy `from datasets import load_dataset`) and `assert_dataset_allowed(name)` in every `iter_*` aggregator across:
     - `src/data/sft_sources.py`: `load_oasst1`, `load_flan_slice`, `load_dolly`, `load_opencodeinstruct`, `load_smoltalk2_qwen`, `load_nemotron_post_training`, `load_dolci_instruct_sft`, `iter_clean_sft`.
     - `src/data/tool_sources.py`: `load_xlam`, `load_toolace`, `load_when2call`, `iter_tool_sft`.
     - `src/data/dpo_sources.py`: `load_oasst1_prefs`, `load_shp_slice`, `iter_clean_dpo`.
     - `src/data/reasoning_traces.py`: `load_mixture_of_thoughts`, `load_openthoughts`, `load_openthoughts2`, `load_topup`, `load_openthoughts3`, `load_openr1_math`, `iter_reasoning_traces`.
     - `src/data/rlvr_sources.py`: already calls `assert_dataset_allowed()` in all loaders and `iter_rlvr_sources` (add explicit unit test coverage if not already present).

6. **CLI Tokenizer Default Alignment (`src/data/sft_sources.py`, `src/data/dpo_sources.py`)**:
   - *Decision*: Add `--tokenizer` argument with `choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2")` and `default="m12"` to both `sft_sources.py:main()` and `dpo_sources.py:main()`, using the same `_load_tokenizer(tokenizer, model_id, byte_fallback)` pattern as `instruct_sft.py` / `tool_sft.py` / `reasoning_sft.py`.

7. **LSP Documentation Alignment (`docs/design/17-agent-harness.md`)**:
   - *Decision*: Update §6 (`Immediate Post-Mutation Diagnostic Feedback`) and §8 (`Stage 1: POC Run`) in `docs/design/17-agent-harness.md` to remove the stale `TsLspService` live-harness dispatch and state explicitly that TypeScript/JavaScript LSP (`src/lsp/`, `tsserver`, `tsc`) is strictly restricted to Python/Linux RLVR reward verification per `AGENTS.md` and is never invoked in live user-facing inference or the cross-platform Rust harness.

## Risks / Trade-offs

- **[Risk] Removing `ultrachat_row_to_messages` / `glaive_row_to_messages` breaks existing unit tests** → *Mitigation*: Update `tests/test_sft_sources.py` and `tests/test_tool_sft.py` in the same change to remove those obsolete mapper tests and replace them with hard-exclusion tests asserting `ValueError` when requesting `ultrachat` or `glaive`.
- **[Risk] Substring exclusion `"glaive"` or `"ultrachat"` could accidentally match an unrelated future dataset** → *Mitigation*: Keep exact repo IDs in `HARD_EXCLUDED_DATASETS` and specific needles (`"ultrachat_200k"`, `"glaive-function-calling-v2"`) in `_FORBIDDEN_SUBSTRINGS` alongside exact short aliases (`"ultrachat"`, `"glaive"`) in `HARD_EXCLUDED_DATASETS`.
- **[Risk] Unit tests cannot hit HF Hub directly in CI** → *Mitigation*: Monkeypatch `datasets.load_dataset` in unit tests to assert the exact `(dataset_id, config, split)` arguments passed by `load_when2call`, `load_nemotron_post_training`, and `load_smoltalk2_qwen` while keeping tests 100% hermetic.
