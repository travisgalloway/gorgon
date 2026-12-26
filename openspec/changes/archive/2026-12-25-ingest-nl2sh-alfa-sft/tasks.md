# Tasks: Ingest `westenfelder/NL2SH-ALFA` (MIT) into Stage 4.1 SFT (`#603`)

## 1. Registry & Leakage Guard

- [x] 1.1 Register `westenfelder/NL2SH-ALFA` (`train`, MIT) and hard-exclude its `test` split via `HARD_EXCLUDED_DATASETS`, `HELD_OUT_EVAL_SPLITS`, and `assert_dataset_split_allowed()` in `src/data/corpus_registry.py`; verify with unit tests via `.venv/bin/python -m pytest tests/test_sft_sources.py -k nl2sh`.

## 2. Stage 4.1 SFT Loader, Syntax/Safety Filter & ChatML Formatting

- [x] 2.1 Implement `is_destructive_shell_command`, `validate_bash_syntax`, `nl2sh_row_to_messages`, and `load_nl2sh_alfa` (`nl2sh_alfa` in `SOURCE_LICENSES` and `_LOADERS`) in `src/data/sft_sources.py`; verify with unit tests covering split leakage guard, `bash -n` + offline fallback, destructive command rejection, and balanced direct / `run_command` ChatML formatting via `.venv/bin/python -m pytest tests/test_sft_sources.py -k nl2sh`.

## 3. Stage 4.1 Dual-Mode SFT & `mvp_sft.py` Integration

- [x] 3.1 Wire `nl2sh_alfa` into `DUAL_MODE_SOURCES` and `compose_dual_mode_sources` in `src/data/dual_mode_sft.py` and Stage 4.1 SFT blend in `scripts/mvp_sft.py`; verify with tests in `tests/test_dual_mode_sft.py` and `tests/test_mvp_sft.py` via `.venv/bin/python -m pytest tests/test_dual_mode_sft.py tests/test_mvp_sft.py -k nl2sh`.

## 4. Portable Seam & Full Targeted Test Gate

- [x] 4.1 Verify `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_sft_sources.py tests/test_dual_mode_sft.py tests/test_mvp_sft.py` passes cleanly.
