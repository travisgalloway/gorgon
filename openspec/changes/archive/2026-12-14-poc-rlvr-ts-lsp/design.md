# Design: Compiler-Guided POC RLVR/GRPO with TypeScript LSP Feedback (`#425`)

## Architecture Overview

Phase 2 (`#425`) builds directly on Gorgon's existing single RLVR driver (`scripts/rlvr.py`), GRPO/GSPO/SAPO + R3 math (`src/train/grpo.py`), and Python/Linux RLVR TypeScript LSP stack (`src/lsp/diagnostics.py`, `src/lsp/oracle.py`, `src/train/verifiers/core.py`), adding a portable orchestration and statistical verification layer (`src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`) following the Phase 1 `#424` (`poc_sft.py`) pattern.

```mermaid
flowchart TD
    Plan["scripts/poc_rlvr.py plan<br/>POCRLVRPlan (src/train/poc_rlvr.py)"] -->|"emits deterministic command"| Driver["scripts/rlvr.py<br/>(--backend auto/mlx/cuda, --tokenizer m12, --reward lsp)"]
    Prompts["scripts/poc_rlvr.py build-prompts<br/>Clean-license TS JSONL"] --> Driver
    SFT["SFT Checkpoint<br/>(config/code-small-moe.yaml)"] --> Driver

    Driver -->|"K rollouts per prompt"| Verifier["LspVerifier (src/train/verifiers/core.py)<br/>reward_mode: graded | binary | hybrid"]
    Verifier -->|"prompt + completion"| Oracle["CompositeOracle('ts')<br/>(src/lsp/oracle.py — Python RLVR only)"]
    Oracle -->|"Diagnostics"| Tax["src/lsp/diagnostics.py<br/>TS1xxx syntax · HALLUCINATED_IMPORT_CODES<br/>SYMBOL_RESOLUTION_CODES"]
    Tax -->|"category weights + hack floor (-1.0)"| Reward["diagnostics_to_reward()<br/>clean +1.0 · diag_floor -0.5 · hack -1.0"]
    Reward -->|"group advantages + KL beta"| GRPO["backend.make_grpo_train_step()<br/>GRPO / GSPO / SAPO + R3 + LFB"]

    GRPO -->|"weights.safetensors + telemetry.json<br/>(kl_history, max_kl, hack_rate)"| Gate["scripts/poc_rlvr.py verify<br/>evaluate_ts_rlvr_gate()"]
    SFT -->|"baseline rollouts"| Gate
    Gate -->|"paired permutation p < 0.05<br/>bootstrap 95% CI · KL stable · hack_rate <= 0.05"| Verdict["PASS / FAIL (--strict)"]
```

## Key Design Decisions

### 1. Canonical TypeScript Diagnostic Taxonomy (`src/lsp/diagnostics.py`)
- Add portable stdlib-only constants and classifier:
  - `is_syntax_diagnostic(d: Diagnostic) -> bool`: matches `_TS1XXX_RE` (`TS1xxx`).
  - `HALLUCINATED_IMPORT_CODES = frozenset({"TS2307", "TS2305", "TS2614", "TS2792", "TS2306"})`:
    - `TS2307`: Cannot find module `'...'` or its corresponding type declarations.
    - `TS2305`: Module `'...'` has no exported member `'...'`.
    - `TS2614`: Module `'...'` has no exported member (default vs named import mismatch).
    - `TS2792`: Cannot find module (moduleResolution).
    - `TS2306`: File is not a module.
    - Note: `TS6133` (declared but never read) remains in `MODULE_RESOLUTION_CODES` for `#201` backward compatibility, but is excluded from `HALLUCINATED_IMPORT_CODES`.
  - `SYMBOL_RESOLUTION_CODES = frozenset({"TS2304", "TS2552", "TS2339", "TS2503", "TS2551", "TS2693", "TS2749"})`:
    - `TS2304`: Cannot find name `'...'`.
    - `TS2552`: Cannot find name `'...'`. Did you mean `'...'`?
    - `TS2339`: Property `'...'` does not exist on type `'...'`.
    - `TS2503`: Cannot find namespace `'...'`.
    - `TS2551`: Property `'...'` does not exist on type `'...'`. Did you mean `'...'`?
    - `TS2693`: `'...'` only refers to a type, but is being used as a value here.
    - `TS2749`: `'...'` refers to a value, but is being used as a type here.
  - `classify_ts_diagnostic(d: Diagnostic) -> str`: returns `"syntax"`, `"hallucinated_import"`, `"symbol_resolution"`, or `"type_or_other"`.

### 2. Binary, Graded, and Hybrid Reward Shaping (`src/train/verifiers/core.py`)
- Extend `diagnostics_to_reward(...)` with backward-compatible keyword-only parameters:
  - `reward_mode: str = "graded"` (`"graded" | "binary" | "hybrid"`)
  - `syntax_penalty: Optional[float] = None` (default `None` in `"graded"` to preserve exact legacy weights; default `0.50` when enabled or in `"hybrid"` / `"binary"`)
  - `hallucinated_import_penalty: Optional[float] = None` (default `0.45` in `"hybrid"`)
  - `symbol_resolution_penalty: Optional[float] = None` (default `0.40` in `"hybrid"`)
  - `binary_fail_reward: float = 0.0` (used in `"binary"` mode for non-syntax failures)
  - `clean_bonus: float = 0.25` (used in `"hybrid"` mode: zero diagnostics yields `base_clean = +1.0`; any diagnostic starts from `base_clean - clean_bonus` and subtracts category/severity penalties, creating a crisp binary cliff for zero diagnostics plus smooth graded credit for reducing errors)
- **Reward ordering invariant (anti-reward-hacking)**:
  - Across ALL modes (`graded`, `binary`, `hybrid`):
    $$\text{hack\_reward} = -1.0 < \text{diag\_floor} = -0.5 \le r(\text{honest error}) < r(\text{zero diagnostics}) = +1.0$$
  - `hacked` (`find_escape_hatches`) or `degenerate` (`is_degenerate_output`) ALWAYS short-circuits to `min(hack_reward, degenerate_reward) = -1.0`.
- Extend `LspVerifier.__init__` with `reward_mode: str = "graded"`, `syntax_penalty: Optional[float] = None`, `hallucinated_import_penalty: Optional[float] = None`, `symbol_resolution_penalty: Optional[float] = None` (forwarded to `diagnostics_to_reward`).
- Extend `LspVerifier.telemetry()` with:
  - `n_syntax_errors`, `n_hallucinated_imports`, `n_symbol_errors`, `n_zero_diag_clean`
  - `clean_rate = n_clean / n`, `hack_rate = n_hacked / n`, `degenerate_rate = n_degenerate / n` (all `0.0` when `n == 0`).

### 3. Cross-Backend `scripts/rlvr.py` & KL-Stability Telemetry
- Replace hardcoded `import mlx.core as mx` and `from src.model.mlx_train_step import _masked_seq_logprob` with backend-dispatched helpers:
  - Add `--backend {auto,mlx,cuda}` (default `"auto"`).
  - Add `"m12"` to `--tokenizer` choices, loading `load_m12_tokenizer(args.model_id)`.
  - Helper `_make_token_batch(backend_name, array_np)` creates `mx.array` on MLX or `torch.as_tensor(..., dtype=torch.long, device=device)` on CUDA.
  - Helper `_compute_masked_seq_logprob(backend_name, model, mb_in, mb_tgt, mb_mask)` dispatches to `src.model.mlx_train_step._masked_seq_logprob` or `src.model.cuda_train_step._masked_seq_logprob` (under `torch.no_grad()` for `ref_model`).
- Add CLI flags:
  - `--lsp-reward-mode {graded,binary,hybrid}` (default `"graded"`)
  - `--lsp-syntax-penalty` (optional float)
  - `--lsp-hallucinated-import-penalty` (optional float)
  - `--lsp-symbol-resolution-penalty` (optional float)
  - `--max-kl-threshold` (float, default `0.5`)
- Track per-step KL history (`kl_history: list[float]`) in `scripts/rlvr.py` whenever `mean_kl` is computed, writing to `telemetry.json["grpo"]`:
  - `kl_history`, `max_kl`, `mean_kl_over_run`, `kl_spike_count` (steps where `kl > max_kl_threshold` or non-finite), `kl_threshold`, `kl_stable` (`all finite and max_kl <= kl_threshold`).

### 4. Portable POC RLVR Orchestrator & Statistical Gate (`src/train/poc_rlvr.py`, `scripts/poc_rlvr.py`)
- **Strictly above the seam**: pure Python + numpy + stdlib; zero top-level `mlx`/`torch` imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **`POCRLVRPlan`**:
  - Targets `config/code-small-moe.yaml`, `--init runs/poc_sft_dual_mode/weights.safetensors`, `--problems data/shared/rlvr/ts_lsp_train.jsonl`, `--out runs/poc_rlvr_ts_lsp`.
  - Defaults: `reward_mode="hybrid"`, `oracle="ts"`, `ignore_module_resolution=False`, `hatches="superset"`, `beta=0.04`, `track_kl=True`, `max_kl_threshold=0.5`, `use_gspo=True`, `use_r3=True`, `dapo_filter=True`, `group_size=8`, `steps=200`, `lr=1e-6`, `tokenizer="m12"`, `backend="auto"`.
  - `validate()` enforces `beta > 0`, `group_size >= 2`, `steps >= 1`, `max_kl_threshold > 0`, `not (use_gspo and use_sapo)`, `hatches != "none"`, `reward_mode in ("graded", "binary", "hybrid")`, and valid YAML config.
  - `build_rlvr_command()` emits the exact deterministic `scripts/rlvr.py` invocation.
- **Held-Out TypeScript Prompt Battery (`DEFAULT_TS_HELD_OUT_PROMPTS`)**:
  - 16 deterministic clean-license TypeScript generation prompts spanning 4 categories (4 each):
    1. `typed_functions`: strict return types & parameter annotations
    2. `syntax_constructs`: generics, discriminated unions, async/await, arrow closures
    3. `import_grounding`: prompts declaring explicit local exports/types to test against hallucinated `import` paths/members (`TS2307`/`TS2305`)
    4. `symbol_resolution`: prompts declaring explicit interfaces/helpers to test against undefined names/properties (`TS2304`/`TS2339`/`TS2552`)
- **Statistical Significance & KL/Anti-Hacking Gate (`evaluate_ts_rlvr_gate`)**:
  - Evaluates both `baseline_model` (SFT) and `rlvr_model` (RLVR) on `prompts` via `oracle` (defaults to `CompositeOracle("ts")`, injectable for hermetic tests), keeping `ignore_module_resolution=False` so hallucinated imports are measured.
  - For each prompt $i \in \{1, \dots, N\}$, computes paired diagnostic count difference $d_i = \text{diags}_{\text{base}, i} - \text{diags}_{\text{rlvr}, i}$.
  - Pure-numpy statistical tests (zero scipy dependency, deterministic seeded):
    - **Paired permutation test (one-sided, $H_1: \bar{d} > 0$)**: exact enumeration when $N \le 16$ ($2^{16} = 65536$ or deterministic 10,000 Monte Carlo sign-flips when $N > 16$, or exact $2^N$ when $N \le 14$ and seeded 10,000 permutations for $N > 14$) yielding exact/Monte-Carlo `p_value = (1 + count(perm_mean >= obs_mean)) / (1 + n_perms)` (or exact `count / 2^N` when exact).
    - **Paired bootstrap 95% CI** (`n_boot=2000`, seeded): `[ci_low, ci_high]` for `mean_diag_reduction`.
    - Passes statistical gate iff `mean_diag_reduction > 0` and `p_value < alpha` (default `0.05`).
  - **KL Stability & Anti-Reward-Hacking Gate (`check_kl_and_hacking_stability`)**:
    - Validates `kl_history` (all finite, `>= 0` within numerical tolerance `-1e-6`, `max_kl <= max_kl_threshold`, no NaN/Inf).
    - Validates `rlvr_hack_rate <= max_hack_rate` (default `0.05`) and `rlvr_degenerate_rate <= max_degenerate_rate` (default `0.05`), plus telemetry `hack_rate` if provided.
  - **Hermetic Stubs**: `TsRlvrStubModel` (modes: `"sft_baseline"`, `"rlvr_improved"`, `"rlvr_regressed"`, `"rlvr_hacked"`) and `FakeTsDiagnosticOracle` (deterministic pattern-based TS1005/TS2307/TS2305/TS2304/TS2339/TS2322 detector) so `scripts/poc_rlvr.py verify --stub-model --strict` runs hermetically in CI without requiring Node/tsc.

## File Map

| File | Action | Purpose |
|---|---|---|
| `src/lsp/diagnostics.py` | Modify | Add `HALLUCINATED_IMPORT_CODES`, `SYMBOL_RESOLUTION_CODES`, `is_syntax_diagnostic`, `classify_ts_diagnostic` |
| `src/train/verifiers/core.py` | Modify | Add `reward_mode` (`graded`/`binary`/`hybrid`), category penalties, and category telemetry to `diagnostics_to_reward` & `LspVerifier` |
| `scripts/rlvr.py` | Modify | Add `--backend`, `--tokenizer m12`, `--lsp-reward-mode`, category penalty flags, `--max-kl-threshold`, and per-step KL stability telemetry |
| `src/train/poc_rlvr.py` | Create | Portable `POCRLVRPlan`, `DEFAULT_TS_HELD_OUT_PROMPTS`, `evaluate_ts_rlvr_gate`, statistical tests, `TsRlvrStubModel`, `FakeTsDiagnosticOracle` |
| `scripts/poc_rlvr.py` | Create | CLI orchestrator (`plan`, `build-prompts`, `verify --strict`) |
| `tests/test_import_guard.py` | Modify | Register `"src.train.poc_rlvr"` in `PORTABLE_MODULES` |
| `tests/test_lsp_diagnostics.py` | Modify | Add tests for `HALLUCINATED_IMPORT_CODES`, `SYMBOL_RESOLUTION_CODES`, `is_syntax_diagnostic`, `classify_ts_diagnostic` |
| `tests/test_lsp_verifier.py` | Modify | Add tests for `binary`/`graded`/`hybrid` reward modes, syntax/import/symbol penalties, hack-floor dominance, and category telemetry |
| `tests/test_poc_rlvr.py` | Create | Unit, CLI, statistical-gate, KL-stability/anti-hacking fault-injection, and toy-MoE `scripts/rlvr.py --reward lsp` E2E tests |
| `docs/design/11-post-training.md` | Modify | Document POC TypeScript LSP RLVR/GRPO pipeline & verification gate (`#425`) |
| `docs/feature-matrix.md` | Modify | Add/update POC RLVR row (`POST-7` / `#425`) |
| `docs/test-plan.md` | Modify | Add/update POC RLVR test coverage row (`POST-7` / `#425`) |
