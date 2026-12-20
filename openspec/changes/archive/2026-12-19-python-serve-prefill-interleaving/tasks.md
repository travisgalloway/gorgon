# Tasks

## 1. Hardware Seam & Conformance Oracle (`prefill_with_state`)

- [x] 1.1 Add `prefill_with_state(token_batch, state, *, last_only=False) -> (logits, new_state)` to `ModelInterface` (`src/model/interface.py`) and register `_wrap_prefill_with_state` in `src/model/contracts.py`; verify seam isolation and contracts with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_config_contracts.py -q`.
- [x] 1.2 Add `check_prefill_with_state_parity(model, token_batch, ...)` to `src/conformance/prefill_decode_parity.py` verifying fp32 `~1e-4` relative parity (`atol=1e-5`) between `prefill_with_state(suffix, state_prefix)` and fresh `prefill(prefix + suffix)` (including `last_only=True`, state leaf equality, short suffix `L < d_conv - 1`, and non-mutation of input `state_prefix`); verify portability with `.venv/bin/python -m pytest tests/test_import_guard.py -q`.

## 2. CUDA/CPU & MLX Backend Implementations (`prefill_with_state`)

- [x] 2.1 Implement `prefill_with_state` in `src/model/cuda_backend.py` across `SelectiveSSM.parallel` (`initial_state`, pure-PyTorch + CUDA/FLA guards), `MambaBlock.forward_prefill`, `GDN2Block.forward_prefill` + `_chunkwise_scan`, `AttentionBlock.forward_prefill` (GQA/MHA & MLA with RoPE offset and explicit `(L, t0+L)` causal mask), `EngramBlock.forward_prefill` + `_engram_indices_seq(history=...)`, `PairedBlock`, `MoEBlock` / LatentMoE, and `_prefill_attn_res`; add backend-gated (`@pytest.mark.skipif(not HAVE_TORCH, ...)`) parity tests in `tests/test_cuda_parity.py` covering Mamba-2, GDN-2, GQA, MLA, Engram, Block AttnRes, LatentMoE, and `L=1` short suffix, and verify with `.venv/bin/python -m pytest tests/test_cuda_parity.py -k prefill_with_state -q`.
- [x] 2.2 Implement `prefill_with_state` in `src/model/mlx_backend.py` and `src/model/metal_kernels.py` (`fused_chunked_ssd_scan(..., initial_state=...)`) across all matching blocks (`SelectiveSSM`, `MambaBlock`, `GDN2Block`, `AttentionBlock` GQA/MLA, `EngramBlock`, `PairedBlock`, `MoEBlock` / LatentMoE, `_prefill_attn_res`); add backend-gated (`@pytest.mark.skipif(not HAVE_MLX, ...)`) parity tests in `tests/test_mlx_parity.py` and cross-backend MLX-vs-CUDA parity test in `tests/test_backend_parity.py` (with `requires_both_backends`), and verify with `.venv/bin/python -m pytest tests/test_mlx_parity.py -k prefill_with_state -q && .venv/bin/python -m pytest tests/test_backend_parity.py -k prefill_with_state -q`.

## 3. KV-Aware Session Memory Budgeting & Stateful `SessionStore.prefill`

- [x] 3.1 Extend `src/serve/sessions.py` with `engram_state_bytes(config)`, include it in `per_session_state_bytes(config)`, track per-session token position across `create`/`prefill`/`step`/`set_state` and `SessionHistory.commit_turn`/`rewind_to`, expose `session_memory_bytes(sid)` and `total_memory_bytes()`, and enforce KV-aware LRU eviction on `create`/`prefill`/`step` under `memory_budget_bytes` (never evicting the active session).
- [x] 3.2 Update `SessionStore.prefill` (`src/serve/sessions.py`) and `generate()` (`src/serve/generate.py`) so non-fresh and rewound sessions dispatch to `model.prefill_with_state` (falling back to `step` only if a legacy fake lacks `prefill_with_state`), and update `FakeModel` + add portable unit tests in `tests/test_serve.py` and `tests/test_generate.py` covering stateful continuation, rewound prefill, Engram + KV memory accounting, and KV-growth LRU eviction; verify with `.venv/bin/python -m pytest tests/test_serve.py tests/test_generate.py tests/test_rewind_entry_point.py -q`.

## 4. Tier 1 Token-Quantum Interleaving in `StatefulModelService`

- [x] 4.1 Refactor `StatefulModelService.stream_session` (`src/serve/server.py`) to add configurable `token_quantum: int = 6` (`--token-quantum` CLI flag), per-session locks (`_session_locks`), quantum-sliced `_ModelAffinityExecutor` execution (prefill slice + `<= token_quantum` decode slices with SSE writes performed off the worker thread), stateful `prefill_with_state` on subsequent/rewound turns, and KV-aware metadata fields (`kv_cache_bytes_per_token`, `active_memory_bytes`, `memory_budget_bytes`, `token_quantum`) in `GET /v1/model/info`.
- [x] 4.2 Extend `tests/test_serve_server.py` with portable tests for (a) 2–4 concurrent `/v1/sessions/{id}/stream` clients making interleaved progress without head-of-line blocking and with zero state cross-contamination, (b) subsequent and rewound turns using `prefill_with_state` (`prefill_used: true`), (c) client disconnect mid-stream without blocking peer streams, (d) KV-aware `/v1/model/info` fields and eviction metadata cleanup, and (e) backend-gated (`@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), ...)`) concurrent streaming parity tests on real `MLXMambaModel` / `CUDAMambaModel`; verify with `.venv/bin/python -m pytest tests/test_serve_server.py -q`.

## 5. Living Docs & End-to-End Verification

- [x] 5.1 Update `docs/design/14-inference-engine.md` (resolving the `SessionStore` KV-cache budget and fresh-session-only `prefill` caveats), `docs/feature-matrix.md`, and `docs/test-plan.md` to reflect Phase 3 (`#555`) status and test coverage.
- [x] 5.2 Run full seam-guard, portable, and backend-parity verification: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_serve.py tests/test_serve_server.py tests/test_generate.py tests/test_cuda_parity.py tests/test_mlx_parity.py tests/test_backend_parity.py -q -rs`.

## Workflow follow-up

- Sync delta specs to `openspec/specs/serving/stateful-model-server-seam/spec.md` and archive `python-serve-prefill-interleaving` after implementation and review gates pass.
