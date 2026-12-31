# 05. Data Pipeline, Clean-License Policy and Python/Linux RLVR Verifiers

```mermaid
flowchart LR
  Sources["Clean-License Corpora<br/>Essential-Web · Stack-v2 · OSI Synthetic"] --> Filter["Dedup, Quality & Canary Decontam"]
  Filter --> Pack["Rust gorgon-tok<br/>HF tokenizer.json + AST-FIM/SPM uint16 Shards"]
  Pack --> Train["Rust gorgon-train (Pretrain / SFT)"]
  Train --> RLVR["RLVR Post-Training Loop"]
  RLVR --> Verifiers["Python/Linux RLVR Verifiers ONLY<br/>src/lsp/ (tsc, tsserver, prettier, opengrep)<br/>src/runtime/sandbox.py (:ro /tests)"]
```

---

## 1. Clean-License Data Policy (Hard Boundary)

- **Permitted sources.** Strictly clean-license, third-party open corpora (Essential-Web, Stack-v2 resolved via Software Heritage, and permissively licensed OSI open-model synthetic trajectories with `enforce_distillable_text: true`).
- **Hard exclusions (`FORBIDDEN_DATASETS`).**
  - **Zero Claude-generated text** in pretrain, SFT, DPO, or RLVR corpora.
  - **Zero commercial-model-distilled datasets**, explicitly including `glaiveai/glaive-function-calling-v2` (hard-excluded; never use as a tool-use SFT source).
  - **Eval-only isolation.** `firecrawl/scrape-content-dataset-v1`, `benchflow/skillsbench`, and all benchmark suites (`eval_sets/`) are blocked from every training loader and screened via default-on canary/holdout n-gram decontamination.

## 2. Tokenization and Packing (`harness/crates/gorgon-tok`)

- **Rust-native pipeline (`#468`, `#543`).** All BPE training, Parquet reading (`UNCOMPRESSED`/`SNAPPY`), AST-FIM / SPM / repo-DAG packing, and `uint16` shard generation run in Rust `gorgon-tok` (`gorgon-tokenize`). The tool emits standard HuggingFace `tokenizer.json` and `tokenizer_config.json` (`49,152` vocab, `16` reserved special tokens, `<|im_end|>` chat EOS).
- **Determinism.** Outputs match bit-for-bit via SHA-256 across Linux, macOS, and Windows (and Rust ↔ Python parity). Swift `GorgonTokenizer` is removed.

## 3. Python/Linux RLVR-Only Verifiers (`src/lsp/` and `src/runtime/`)

- **Strict RLVR boundary.** `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) and `src/runtime/sandbox.py` run **exclusively during Python/Linux RLVR reward verification**, never in live user-facing inference or `harness/`.
- **Execution-gated reward hierarchy.** Anti-reward-hacking guards (`hacked < fail+diag < fail+clean < pass+diag < pass+clean`) reject newly introduced escape hatches (`@ts-ignore`, `as any`, `pytest.skip`, `os._exit`, deleted tests). Test harnesses mount read-only (`:ro /tests`) outside the writable workspace (`src/runtime/sandbox.py`, `src/runtime/sandbox_preflight.py`).
- **SSI measurement contract.** Structural-signal arms (`src/eval/ssi_contract.py`) enforce escape-hatch floors and paired statistical gates whenever static or compiler signals are evaluated.
- **Multi-language RLVR expansion.** Protocol and language-oracle expansion for Python, JS, Rust, C++, Go, JVM, Web, Mobile, and Data compilers is tracked in `#638`–`#644`.
