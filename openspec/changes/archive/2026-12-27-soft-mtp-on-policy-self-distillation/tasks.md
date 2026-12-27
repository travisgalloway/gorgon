# Tasks: Post-RLVR On-Policy Self-Distillation of Soft-MTP Draft Head (`#595`)

## 1. Frozen-Trunk Soft-MTP & Detached Head Attachment (Seam + Backends)
- [x] Add `detach_trunk: bool = False` to `ModelInterface.forward_with_mtp` (`src/model/interface.py`) and implement trunk detachment (`torch.no_grad()` / `.detach()` in `src/model/cuda_backend.py`; `mx.stop_gradient` in `src/model/mlx_backend.py`) while preserving exact zero-overhead straight-through Soft-MTP KL gradient recovery.
- [x] Add `allow_missing_mtp: bool = False` to `src/train/checkpoint.py::load_weights` and backend `_load_portable` hooks (`src/model/cuda_backend.py`, `src/model/mlx_backend.py`) so `mtp_depth: 0` trunk checkpoints attach freshly initialized `mtp_blocks.*` safely while still failing fast on any missing trunk key or unexpected key.
- [x] Add `freeze_trunk: bool = False` and `mtp_ce_weight: Optional[float] = None` to `make_sft_train_step` (and `make_train_step`) in `src/model/cuda_train_step.py` and `src/model/mlx_train_step.py`, freezing non-`mtp_blocks` parameters and disabling MoE balancer/aux updates so trunk weights and routing biases remain bit-identical.
- [x] Verify backend frozen-trunk gradient exactness, bit-identical trunk invariance, `allow_missing_mtp`, and MLX↔CUDA fp32 gradient parity:
  - `.venv/bin/python -m pytest tests/test_mtp.py tests/test_mtp_self_distill.py -k "freeze_trunk or allow_missing_mtp or parity"`

## 2. Portable On-Policy Rollout Collector (`src/train/mtp_distill.py`)
- [x] Implement portable `src/train/mtp_distill.py` above `src/model/interface.py` (zero `torch`/`mlx`/`bitsandbytes` imports) supporting:
  - Clean-license prompt loading (`code`, `<think>`, `repo_edit`, `tool_call`) with `HARD_EXCLUDED_DATASETS` / external-teacher rejection.
  - On-policy rollout collection via both `RolloutClient` (`--rollout-server`) and in-process `SessionStore` / `src/serve/generate.py` with configurable `--target-tokens` budget and deterministic seeding.
  - Response-masked JSONL shard emission (`mask=0` prompt, `mask=1` completion), `rollout_manifest.json` provenance, fixed-`seq_len` microbatching, and trunk-invariance verification helper.
- [x] Register `src.train.mtp_distill` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] Verify import guard and collector unit tests:
  - `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_mtp_self_distill.py -k "collector or rollout or import"`

## 3. Stage 6 Distillation CLI (`scripts/train_mtp_draft.py`)
- [x] Implement `scripts/train_mtp_draft.py` supporting `--mode {collect,train,all}`, detached MTP attachment (`--mtp-depth`) on `mtp_depth: 0` trunks (`config/code-small-moe.yaml`, `config/gorgon-0.1.0.yaml`) as well as pretrain-initialized MTP checkpoints (`0.5.0` `#605`), `--mtp-soft-kl-weight` (default `1.0`), `--mtp-ce-weight`, `--verify-trunk-invariance`, and atomic `.safetensors` + `.config.json` (`stage_meta`) export.
- [x] Add end-to-end CLI tests in `tests/test_mtp_self_distill.py` covering detached-head attachment, pretrain-initialized MTP continuation, bit-identical trunk verification, and exported checkpoint reload across MLX and CPU/CUDA backends.
- [x] Verify CLI E2E tests:
  - `.venv/bin/python -m pytest tests/test_mtp_self_distill.py`

## 4. Stage 6 `gorgon-serve` Lossless Parity & Cascade Benchmark Gate
- [x] Extend `harness/crates/gorgon-serve/src/speculative.rs` to record per-source `SuffixDecoding` vs `Soft-MTP` draft/accept counters (`suffix_drafted`, `suffix_accepted`, `mtp_drafted`, `mtp_accepted`) and add Rust tests proving `0`-missing-key load of distilled `Soft-MTP` `safetensors`, `ReplaySSM` `<= 1e-4` rel fp32 parity, and 100% lossless greedy + deterministic-seed sampled cascade equivalence.
- [x] Extend `src/eval/mtp_code_bench.py` and `scripts/eval_mtp_code_bench.py` with Stage 6 cascade telemetry fields (`tau`, suffix/MTP breakdown, lossless greedy/sampled status) and run local smoke + parity verification on `config/code-small-moe.yaml`-compatible / synthetic weights.
- [x] Verify Rust harness gates and Python benchmark tests:
  - `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test -p gorgon-serve)`
  - `.venv/bin/python -m pytest tests/test_mtp.py tests/test_mtp_self_distill.py tests/test_import_guard.py`

## 5. Living Documentation Updates
- [x] Update `docs/benchmarks.md` with Stage 6 `Soft-MTP` self-distillation and `SuffixDecoding -> Soft-MTP` cascade benchmark provenance (recording local measured results and noting live `0.1.0` 30B Stage 4 weights `#574` are hardware-pending).
- [x] Update `docs/feature-matrix.md` and `docs/test-plan.md` (keeping rows 1:1 aligned) for Stage 6 on-policy `Soft-MTP` self-distillation (`#595`).
- [x] Run final verification gates:
  - `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_mtp.py tests/test_mtp_self_distill.py -q -rs`
  - `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`
