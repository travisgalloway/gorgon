## ADDED Requirements

### Requirement: Dual-Mode SFT Corpus Builder for FIM Direct and Multi-Turn Code Reasoning
The post-training data pipeline SHALL provide a portable, clean-license dual-mode SFT corpus builder (`src/data/dual_mode_sft.py`) combining response-masked direct-mode FIM completions (zero `<think>`/`</think>` tokens) and multi-turn ChatML (`<|im_start|>`/`<|im_end|>`) refactoring, bugfixing, and code generation conversations with balanced `<think>...</think>` traces on complex prompts.

#### Scenario: Offline handauthored dual-mode corpus builds cleanly with strict masking
- **WHEN** `build_dual_mode_sft` is invoked on `handauthored_dual_mode_records()` with `byte_fallback=True`
- **THEN** it writes cleaned records to `<out_root>/sft/cleaned/dual_mode/records.jsonl`, tokenized masked records to `<out_root>/sft/tokenized/<tok>-<k>/dual_mode.jsonl`, and manifest metadata to `dual_mode-manifest.json`
- **AND** `dual_mode-manifest.json` records `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `dual_mode == True`, and positive `mode_counts` for both `direct_fim` and `reasoning`
- **AND** every emitted record has `len(input_ids) == len(target_ids) == len(loss_mask)` with at least one masked target token (`sum(loss_mask) > 0`) and `loss_mask == 0` on all system, user, and `<|im_start|>assistant\n` header positions

#### Scenario: Direct-mode FIM record with leaked reasoning tags is rejected at build time
- **WHEN** a direct-mode or FIM SFT record contains `<think>` or `</think>` in its target completion span
- **THEN** `validate_dual_mode_record` raises a `ValueError` identifying the mode violation so tainted records cannot enter training

#### Scenario: Reasoning-mode record with unbalanced or empty thinking tags is rejected at build time
- **WHEN** a reasoning-mode SFT record has an unclosed `<think>` tag, a stray `</think>` tag, empty reasoning content, or missing final answer content after `</think>`
- **THEN** `validate_dual_mode_record` raises a `ValueError` identifying the malformed reasoning trace

#### Scenario: Clean-license and canary decontamination guards are enforced
- **WHEN** `build_dual_mode_sft` ingests records with `enforce_canaries=True` (default) or composes external HF sources
- **THEN** any benchmark canary-contaminated record is dropped and counted in `n_decontam_dropped`, and any external source loader passes `assert_dataset_allowed()` before loading

### Requirement: Dual-Mode Form Resolution in Single SFT Driver
`src/data/sft_corpus.py` SHALL register `"dual_mode": ("dual_mode.jsonl", "dual_mode-manifest.json")` in `FORMS` so `scripts/sft.py --corpus-form dual_mode` (and `auto` / multi-form mixing) resolves, validates, filters, and splits dual-mode corpora through the single SFT driver.

#### Scenario: Single SFT driver resolves and validates dual_mode form
- **WHEN** `resolve_sft_corpus(tok_dir, forms=["dual_mode"])` is called on a valid dual-mode tokenized directory
- **THEN** it validates `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, and positive `direct_fim` and `reasoning` mode counts in `dual_mode-manifest.json`
- **AND** returns deterministic train/val splits ready for `SFTLoader` and `scripts/sft.py`

#### Scenario: Dual-mode manifest missing required mode balance fails fast
- **WHEN** `resolve_sft_corpus(tok_dir, forms=["dual_mode"])` is called on a `dual_mode-manifest.json` whose `mode_counts` has zero `direct_fim` or zero `reasoning` records
- **THEN** it raises a descriptive `ValueError` refusing to train an unbalanced dual-mode corpus
