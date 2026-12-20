# Proposal

## Why

Multi-turn coding-agent sessions against Gorgon's Python reference model server (`src/serve/server.py`) currently suffer from three serving bottlenecks documented in `docs/design/26-local-candle-serving-harness.md` (§4.1–§4.2) and `docs/design/14-inference-engine.md`:
1. `ModelInterface.prefill` only supports fresh sessions (`pos == 0`), forcing every subsequent turn and post-rewind turn in `SessionStore` / `StatefulModelService` to fall back to sequential token-by-token `step()` calls (`O(L)` graph evaluations instead of one parallel scan).
2. `StatefulModelService.stream_session` holds `self._lock` on `_ModelAffinityExecutor` for the entire duration of a stream, causing head-of-line blocking whenever 2–4 local clients stream concurrently over `/v1/sessions/{id}/stream`.
3. `SessionStore` memory budgeting only accounts for fixed recurrent state bytes (`per_session_state_bytes`), ignoring both Engram state bytes and the growing attention KV cache (`kv_cache_memory_bytes`) in hybrid Mamba-2/GDN-2 + GQA/MLA models.

Fixing these three gaps in **Phase 3 (GitHub issue `#555`)** aligns the Python `ModelInterface` reference server with the Tier 1 serving architecture required by `gorgon-serve` and provides the fp32 numerical parity oracle for stateful suffix prefill.

## What Changes

- **Hardware Seam & Backends (`prefill_with_state`)**:
  - Add `prefill_with_state(token_batch, state, *, last_only=False) -> (logits, new_state)` to `ModelInterface` (`src/model/interface.py`), runtime shape/dtype contracts (`src/model/contracts.py`), `CUDAMambaModel` (`src/model/cuda_backend.py`), and `MLXMambaModel` (`src/model/mlx_backend.py`).
  - Thread existing recurrent/cache state through all block types: Mamba-2 `(conv_state, ssm_state)`, GDN-2 `(conv_state, S_state, prev_v, pos_offset)`, GQA/MHA `(k_cache, v_cache)` and MLA `(c_kv_cache, k_r_cache)` with RoPE offset from existing cache length, Engram `(engram_token_history, engram_conv_states)`, PairedBlock, Block AttnRes (`layer` and `sublayer` granularities), and LatentMoE.
  - Update `SessionStore.prefill()` (`src/serve/sessions.py`), `generate()` (`src/serve/generate.py`), and `StatefulModelService.stream_session()` (`src/serve/server.py`) so non-fresh and rewound sessions consume multi-token delta prompts via `prefill_with_state` instead of falling back to per-token `step()`.
- **Tier 1 Multi-Session Concurrency (Token-Quantum Interleaving)**:
  - Replace the whole-stream lock hold in `StatefulModelService.stream_session` (`src/serve/server.py`) with a configurable token-quantum scheduler (`token_quantum`, default `6`, configurable in `1..64` / CLI `--token-quantum`) running on the single `_ModelAffinityExecutor` worker thread.
  - Yield the worker thread after each prefill or `token_quantum` decode slice so 2–4 concurrent `/v1/sessions/{id}/stream` clients make interleaved progress without head-of-line blocking, while preserving MLX Metal thread-local stream affinity, per-session serialization, and zero state cross-contamination.
- **KV-Aware Session Memory Budgeting**:
  - Extend `SessionStore` (`src/serve/sessions.py`) to compute and track per-session memory as `fixed_state_bytes` (recurrent + Engram state) plus dynamic `kv_cache_memory_bytes(config, pos)` for live attention layers.
  - Enforce `memory_budget_bytes` across `create()`, `prefill()`, `step()`, and `set_state()` via LRU eviction of idle/other sessions when total live memory exceeds the budget, and expose memory budget telemetry (`active_memory_bytes`, `memory_budget_bytes`, `kv_cache_bytes_per_token`, `token_quantum`) in `GET /v1/model/info` while retaining all existing fields.
- **Conformance & Tests**:
  - Extend `src/conformance/prefill_decode_parity.py` with `check_prefill_with_state_parity` verifying fp32 `~1e-4` relative parity between `prefill_with_state(suffix, state)` and fresh full-prompt `prefill(prefix + suffix)` across Mamba-2, GDN-2, GQA/MLA, Engram, Block AttnRes, and LatentMoE on both CUDA/CPU and MLX backends.
  - Add portable and backend-gated tests (strictly guarded with `@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), ...)` / per-backend guards) in `tests/test_serve.py`, `tests/test_serve_server.py`, `tests/test_cuda_parity.py`, `tests/test_mlx_parity.py`, and `tests/test_backend_parity.py`.

## Explicit Scope & Non-Goals

- **In Scope**: GitHub issue `#555` (Python `ModelInterface` seam, CUDA/CPU and MLX backends, `src/serve/sessions.py`, `src/serve/generate.py`, `src/serve/server.py`, `src/conformance/prefill_decode_parity.py`, tests, and living docs `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/design/14-inference-engine.md`).
- **Non-Goals**:
  - No Rust `gorgon-serve` / Candle implementation (separate phases under `docs/design/26-local-candle-serving-harness.md`).
  - No Tier 2 batched decode (`step_batch` / `P = 2..4` slot pool) or Tier 3 paged continuous batching (`#536`).
  - No `seg_ids` support in `prefill` / `prefill_with_state` (remains training-only `forward`).
  - No live LSP logit masking (`src/lsp/` remains strictly isolated from `src/serve/`).
  - No changes to `swift/engine/`.

## Capabilities

### New Capabilities
<!-- None; all requirements extend the existing stateful model server seam capability. -->

### Modified Capabilities
- `serving/stateful-model-server-seam`: Add `ModelInterface.prefill_with_state` stateful suffix prefill across all layer types and backends; update `/v1/sessions/{id}/stream` to use parallel stateful prefill on subsequent/rewound turns and token-quantum interleaved scheduling across concurrent streams; extend `SessionStore` and `GET /v1/model/info` with KV-aware memory budgeting and eviction.

## Impact

- **Model Seam & Backends**: `src/model/interface.py`, `src/model/contracts.py`, `src/model/cuda_backend.py`, `src/model/mlx_backend.py`, `src/model/metal_kernels.py`.
- **Portable Serving Layer**: `src/serve/sessions.py`, `src/serve/generate.py`, `src/serve/server.py` (strictly above the hardware seam; zero `mlx`/`torch`/`bitsandbytes`/`src.lsp` imports, enforced by `tests/test_import_guard.py`).
- **Conformance & Tests**: `src/conformance/prefill_decode_parity.py`, `tests/test_serve.py`, `tests/test_serve_server.py`, `tests/test_generate.py`, `tests/test_cuda_parity.py`, `tests/test_mlx_parity.py`, `tests/test_backend_parity.py`.
- **Documentation**: `docs/design/14-inference-engine.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
