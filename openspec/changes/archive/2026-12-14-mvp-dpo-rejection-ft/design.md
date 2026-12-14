# Design: MVP Post-Train Direct Preference Optimization (DPO) and Rejection Fine-Tuning (#435)

## Architecture Overview

Phase 6 (`#435`) builds strictly above Gorgon's single hardware seam (`src/model/interface.py`) and reuses the existing single SFT (`scripts/sft.py`) and DPO (`scripts/dpo.py`) drivers without duplicating trainers or YAML config files.

```mermaid
flowchart TD
    A["Verified Reasoning & Code Trajectories<br/>(Clean-License CC0 / On-Policy Rollouts)"] --> B["src/data/dpo_trajectories.py<br/>detect_circular_reasoning_loop()<br/>score_code_trajectory()"]
    B --> C["filter_rejection_sampling_trajectories()"]
    B --> D["build_dpo_preference_pairs()"]
    C --> E["write_mvp_dpo_and_rft_datasets()<br/>ChatML response_spans (CHAT_EOS = &lt;|im_end|&gt;)"]
    D --> E
    E --> F["rft/{train,val}.jsonl<br/>(SFTLoader)"]
    E --> G["dpo/{train,val}.jsonl<br/>(DPOLoader)"]
    F --> H["scripts/sft.py --corpus-form generic<br/>(Rejection Sampling Fine-Tuning)"]
    H --> I["RFT Checkpoint<br/>weights.safetensors"]
    I --> J["scripts/dpo.py --seq-len --rope-base<br/>(Direct Preference Optimization)"]
    G --> J
    J --> K["Aligned MVP Checkpoint<br/>weights.safetensors"]
    K --> L["src/train/mvp_dpo.py / scripts/mvp_dpo.py verify<br/>evaluate_mvp_dpo_gate()"]
    L --> M["Gate Verdict: Win-Rate p &lt; alpha + 95% CI<br/>Verbosity Reduced + 100% Tests + 0 Circular Loops"]
```

## Key Modules & File Paths

### 1. `src/data/dpo_trajectories.py` (New, Portable)
Registered in `tests/test_import_guard.py::PORTABLE_MODULES`. Pure Python + stdlib + `src.data.chat_template` + `src.data.corpus_registry` + `src.train.verifiers.execution.analyze_python_static_diagnostics` (zero `mlx`/`torch`/`bitsandbytes`/`src.lsp` imports).

- **`LoopDetectionResult` (frozen dataclass)** & **`detect_circular_reasoning_loop(text, ...)`**:
  - Extracts `<think>...</think>` blocks (and also scans full multi-turn text when `<think>` tags are absent or span multiple turns).
  - Four deterministic loop checks:
    1. **Repeated normalized sentences**: splits reasoning into sentences/lines (`>= 4` words, lowercased/punctuation-normalized) and flags any sentence occurring `>= max_repeated_sentences` (default `2`) times.
    2. **Repeated n-gram cycles**: slides a `min_ngram_words` (default `6`) word window across normalized reasoning tokens and flags any n-gram occurring `>= max_repeat_count` (default `3`) times.
    3. **Oscillating reconsideration markers**: counts backtracking/reconsideration loops (`"wait, let me reconsider"`, `"actually, let me check again"`, `"hold on, let's re-check"`, `"wait, no, actually"`, `"let me rethink this again"`, `"on second thought, let's go back"`); flags when `>= 2` oscillation markers appear.
    4. **Repeated identical `<tool_call>` invocations**: parses `<tool_call>...</tool_call>` JSON payloads (canonicalized via `json.dumps(..., sort_keys=True)`) and flags when the same `(name, arguments)` call repeats `>= max_repeated_tool_calls` (default `2`) times.
- **`TrajectoryQualityScore` (frozen dataclass)** & **`score_code_trajectory(...)`**:
  - Inputs: `completion: str`, `prompt: str = ""`, `language: str = "python"`, `test_passed: bool = True`, `allowed_imports: Sequence[str] = ()`, `is_dialogue: bool = False`, `reference_chars: Optional[int] = None`.
  - Evaluates:
    - `test_passed`: binary hard requirement (`+1.0` base when passing; `-1.0` when failing).
    - `syntax_errors`: Python checked via `analyze_python_static_diagnostics(full_code, allowed_imports=...)`; TypeScript checked via balanced delimiters (`()`, `{}`, `[]`), unclosed string literals, and invalid syntax patterns (pure stdlib, no `src.lsp`). Each syntax error or hallucinated import deducts heavily (`-0.5` each) and marks `syntax_clean=False`.
    - `typing_score` (`[0.0, 1.0]`): rewards explicit type annotations (Python parameter/return annotations, TS parameter/return types) and penalizes weak typing / escape hatches (`Any`, `as any`, `@ts-ignore`, `@ts-expect-error`, `# type: ignore`).
    - `conciseness_score` (`(0.0, 1.0]`): penalizes excess character/line length, boilerplate comments, and redundant intermediate variables (`redundant_lines` / `char_count` relative to concise target length).
    - `loop_result`: `detect_circular_reasoning_loop(completion)`; any detected loop applies a hard `-1.0` penalty and sets `has_circular_loop=True`.
  - Composite `quality_score` guarantees strict preference ordering:
    `concise_clean_typed_passing > verbose_or_weakly_typed_passing > looping_or_syntax_error_or_failing`.
- **`filter_rejection_sampling_trajectories(...)`**:
  - Groups trajectories by prompt/task ID, scores each candidate, rejects any candidate failing tests (`require_tests_passed=True`), having a circular loop (`require_no_loops=True`), having syntax errors (`require_syntax_clean=True`), or falling below `min_quality_score` / exceeding `max_chars`.
  - Retains top-`max_per_prompt` (default `1`) highest-scoring verified traces as ChatML message lists plus detailed rejection telemetry.
- **`build_dpo_preference_pairs(...)`**:
  - For each prompt group, selects the best verified (`test_passed=True`, `syntax_clean=True`, `has_circular_loop=False`) candidate as `chosen` and the lowest-scoring contrasting candidate (verbose/redundant passing, weakly-typed, or circular-loop trace) as `rejected` whenever `chosen.quality_score - rejected.quality_score >= min_score_margin` and text differs.
  - Validates source/license via `assert_dataset_allowed(source)` and tags clean-license metadata (`license="cc0"`).
- **`write_mvp_dpo_and_rft_datasets(...)`**:
  - Uses `chat_template.response_spans(messages, tokenizer)` so `loss_mask == 1` covers strictly assistant response tokens + trailing `CHAT_EOS` (`<|im_end|>`).
  - Drops records where `len(seq) - 1 > max_seq_len` (never truncates).
  - Splits deterministically with `seed` and `val_frac` (ensuring at least 1 train and 1 val record when `>= 2` records exist) into:
    - `dpo_out_dir/train.jsonl` + `dpo_out_dir/val.jsonl` + `dpo_out_dir/manifest.json` (`DPOLoader`-compatible 6-field JSONL: `chosen_input_ids`, `chosen_target_ids`, `chosen_mask`, `rejected_input_ids`, `rejected_target_ids`, `rejected_mask`).
    - `rft_out_dir/train.jsonl` + `rft_out_dir/val.jsonl` + `rft_out_dir/manifest.json` (`SFTLoader`-compatible 3-field JSONL: `input_ids`, `target_ids`, `loss_mask`).

### 2. `scripts/dpo.py` (Modified — Minimal, Single Driver)
- Add optional CLI flags `--seq-len` (`int`, default `None`) and `--rope-base` (`float`, default `None`).
- Before initializing the backend or loading `--init` weights, validate overrides via `apply_dpo_config_overrides(load_config(str(args.config)), seq_len=args.seq_len, rope_base=args.rope_base)`.
- Preserves all existing `scripts/dpo.py` flags and behavior verbatim when `--seq-len` / `--rope-base` are omitted.

### 3. `src/train/mvp_dpo.py` (New, Portable)
Registered in `tests/test_import_guard.py::PORTABLE_MODULES`. Pure Python + NumPy + stdlib (zero `mlx`/`torch`/`bitsandbytes`/`src.lsp` imports).

- **`apply_dpo_config_overrides(cfg, *, seq_len=None, rope_base=None)`**: identical validation semantics to `apply_sft_config_overrides` / `apply_rlvr_config_overrides` (rejects `bool`, `<= 0`, non-finite floats).
- **`MVPDPOPlan` (dataclass)**:
  - Defaults: `config_path=Path("config/code-large-v2.yaml")`, `init_checkpoint=Path("runs/mvp_rlvr_mutation_exec/weights.safetensors")`, `dpo_data_dir=Path("data/shared/dpo/mvp_verified")`, `dpo_out_dir=Path("runs/mvp_dpo_aligned")`, `rft_data_dir=Path("data/shared/rft/mvp_verified")`, `rft_out_dir=Path("runs/mvp_rft_aligned")`, `backend="auto"`, `beta=0.1`, `base_lr=5e-7`, `epochs=1`, `batch_size=2`, `grad_accum=8`, `grad_clip=1.0`, `rft_epochs=1`, `rft_base_lr=5e-6`, `rft_batch_size=2`, `rft_grad_accum=8`, `seed=0`, `seq_len=None`, `rope_base=None`.
  - `validate() -> MambaConfig`: validates all bounds and config existence.
  - `build_rft_command(python_executable=sys.executable) -> List[str]`: deterministic `scripts/sft.py --corpus-form generic ...` command (passing `--seq-len`/`--rope-base` when set).
  - `build_dpo_command(python_executable=sys.executable) -> List[str]`: deterministic `scripts/dpo.py ...` command (initialized from `rft_out_dir / "weights.safetensors"` when `chain_from_rft=True`, else `init_checkpoint`).
  - `to_dict() -> Dict[str, Any]`.
- **`MvpDpoBenchmarkTask` & `DEFAULT_MVP_DPO_BENCHMARK`** (14 clean-license CC0 hand-authored tasks):
  - **8 Python + 2 TypeScript executable coding tasks** (`>= 5` assertions each) where concise, well-typed implementations are compared against verbose, redundant, or weakly-typed passing implementations.
  - **4 multi-turn agentic reasoning dialogue tasks** (ChatML with `<think>...</think>` and `<tool_call>`/`<tool_response>` history) testing elimination of circular reasoning loops.
- **`build_default_mvp_trajectories()`**: deterministic clean-license CC0 verified trajectory bundle (preferred concise well-typed loop-free traces paired with verbose/redundant, weakly-typed, and circular-loop traces) used by `scripts/mvp_dpo.py build-data` when `--in-trajectories` is not supplied.
- **`evaluate_mvp_dpo_gate(...)`**:
  - Generates completions from `baseline_model` and `aligned_model` via `SessionStore` + `generate()`.
  - Evaluates executable coding tasks in `sandbox` (`StubExecutionSandbox` in stub mode; `SandboxedCodeVerifier` in real mode) and scores every task via `score_code_trajectory()` and `detect_circular_reasoning_loop()`.
  - Computes:
    - Per-task paired preference outcomes (`+1.0` aligned win, `0.0` tie, `-1.0` baseline win) and quality score deltas.
    - `preference_win_rate = wins / n_tasks` (and `win_loss_outcomes` fed into `paired_permutation_pvalue` and `paired_bootstrap_ci` from `src/train/poc_rlvr.py`).
    - Token count (`len(_encode(tokenizer, completion))`) and char count (`len(completion)`) per task -> `baseline_mean_tokens`, `aligned_mean_tokens`, `verbosity_reduction_pct = (baseline - aligned) / baseline * 100.0`, `baseline_mean_chars`, `aligned_mean_chars`.
    - `baseline_test_pass_rate`, `aligned_test_pass_rate` over all executable coding tasks.
    - `baseline_circular_loop_count`, `aligned_circular_loop_count` over all multi-turn agent dialogues (and overall).
    - `baseline_syntax_errors`, `aligned_syntax_errors`.
  - Gate passes iff ALL hold:
    1. `statistically_significant`: `preference_win_rate > 0.5` and `p_value < alpha`.
    2. `verbosity_reduced`: `aligned_mean_tokens < baseline_mean_tokens` and `aligned_mean_chars < baseline_mean_chars` and `verbosity_reduction_pct >= min_verbosity_reduction_pct`.
    3. `test_pass_rate_preserved`: `aligned_test_pass_rate == 1.0`.
    4. `zero_circular_loops`: `aligned_circular_loop_count == 0`.
    5. `zero_syntax_errors`: `aligned_syntax_errors == 0`.
- **`MvpDpoStubModel`**:
  - Deterministic portable NumPy stub implementing `SessionStore`'s model interface with modes: `"unaligned_baseline"`, `"dpo_aligned"`, `"dpo_unimproved"`, `"dpo_verbose"`, `"dpo_broken_tests"`, `"dpo_circular_loop"`.

### 4. `scripts/mvp_dpo.py` (New, CLI — zero `from scripts.*` imports)
Subcommands:
- `plan`: validates `MVPDPOPlan` and prints both `scripts/sft.py` (RFT) and `scripts/dpo.py` (DPO) commands (`--json-out` optional).
- `build-data`: builds clean-license DPO preference pairs (`--dpo-out`) and rejection-sampling SFT records (`--rft-out`) from `--in-trajectories` or `build_default_mvp_trajectories()`, with `--tokenizer`, `--byte-fallback`, `--max-seq-len`, `--val-frac`, `--seed`, `--json-out`.
- `verify`: runs `evaluate_mvp_dpo_gate()` with `--stub-model` (`--stub-aligned-mode`, `--real-python-exec`) or real `--baseline-weights` + `--aligned-weights`, `--alpha`, `--min-verbosity-reduction-pct`, `--strict`, `--json-out`.

### 5. Seam Guard, Tests, and Living Docs
- `tests/test_import_guard.py`: append `"src.data.dpo_trajectories"` and `"src.train.mvp_dpo"` to `PORTABLE_MODULES`.
- `tests/test_mvp_dpo.py`: unit + integration + fault-injection + CLI + `importlib.util.find_spec`-guarded real-backend `scripts/dpo.py` E2E test.
- `docs/design/11-post-training.md`, `docs/feature-matrix.md` (`POST-10`), `docs/test-plan.md` (`POST-10`).
