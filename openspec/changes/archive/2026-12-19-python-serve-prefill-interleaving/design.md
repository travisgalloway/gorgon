# Design

## Context

See `proposal.md` for motivation and scope (`#555`). Currently:
- `ModelInterface.prefill` (`src/model/interface.py`) only supports fresh sessions (`pos == 0`), because `MambaBlock.forward_prefill`, `GDN2Block.forward_prefill`, `AttentionBlock.forward_prefill`, and `EngramBlock.forward_prefill` assume zero initial recurrent/conv states and RoPE positions starting at `0`. `SessionStore.prefill` (`src/serve/sessions.py`) rejects any `pos != 0` or restored snapshot (`pos is None`), forcing `src/serve/generate.py` and `src/serve/server.py` to fall back to sequential token-by-token `step()`.
- `StatefulModelService.stream_session` (`src/serve/server.py`) submits a single monolithic closure to `_ModelAffinityExecutor` while holding `self._lock` for the entire stream, causing head-of-line blocking across concurrent HTTP/SSE clients.
- `SessionStore` (`src/serve/sessions.py`) budgets memory using only `per_session_state_bytes(config)` (recurrent Mamba-2/GDN-2 state only), omitting Engram state bytes and the growing per-token attention KV cache (`kv_cache_memory_bytes`).

Hard invariants that constrain this design:
- Single hardware seam: `src/serve/*` and `src/model/interface.py` / `src/model/contracts.py` MUST NEVER import `mlx`, `torch`, `bitsandbytes`, `fla`, `triton`, or `src.lsp` (`tests/test_import_guard.py`).
- Numerical parity: fp32 `~1e-4` relative tolerance (`atol=1e-5`) across `forward == step`, `prefill == decode`, `prefill_with_state == fresh prefill`, and `MLX == CUDA`.
- Single-thread MLX Metal affinity: every `ModelInterface` call in `StatefulModelService` must execute on the dedicated `_ModelAffinityExecutor` thread.

## Goals / Non-Goals

**Goals:**
- Provide an exact, parallel `prefill_with_state(token_batch, state, *, last_only=False) -> (logits, new_state)` across `ModelInterface`, `CUDAMambaModel`, and `MLXMambaModel` covering Mamba-2, GDN-2, GQA/MHA, MLA, Engram, PairedBlock, Block AttnRes, and LatentMoE.
- Eliminate head-of-line blocking for 2–4 concurrent `/v1/sessions/{id}/stream` clients via token-quantum interleaving on `_ModelAffinityExecutor` with network SSE I/O performed off the worker thread.
- Make `SessionStore` memory accounting and LRU eviction KV- and Engram-aware, and surface accurate budget telemetry in `GET /v1/model/info`.

**Non-Goals:**
- Cross-request batched decode (`step_batch` / Tier 2 slot pool) or paged KV continuous batching (Tier 3 / `#536`).
- `seg_ids` document packing inside `prefill_with_state`.
- Rust `gorgon-serve` or Swift engine changes.

## Architecture Overview

```mermaid
flowchart TB
    subgraph HTTP["ThreadingHTTPServer Handler Threads"]
        C1["Client 1 (/v1/sessions/s1/stream)"]
        C2["Client 2 (/v1/sessions/s2/stream)"]
        CTRL["Control Requests (create/snapshot/rewind/delete/info)"]
    end

    subgraph SVC["StatefulModelService (src/serve/server.py)"]
        PSLOCK["Per-Session Locks (_session_locks[sid])"]
        SCHED["Token-Quantum Loop (default token_quantum=6)"]
        EXEC["_ModelAffinityExecutor (Single Worker Thread)"]
        STORE["KV-Aware SessionStore (src/serve/sessions.py)<br/>fixed_state_bytes + kv_cache_bytes(pos)"]
    end

    subgraph SEAM["ModelInterface Seam (src/model/interface.py + contracts.py)"]
        IFACE["prefill() / prefill_with_state() / step() / clone_state()"]
    end

    subgraph BACKENDS["Concrete Backends"]
        CUDA["src/model/cuda_backend.py<br/>(CUDA / CPU PyTorch)"]
        MLX["src/model/mlx_backend.py + metal_kernels.py<br/>(Apple Silicon Metal)"]
    end

    C1 --> PSLOCK --> SCHED
    C2 --> PSLOCK
    CTRL --> EXEC
    SCHED -- "1. prefill / prefill_with_state slice" --> EXEC
    SCHED -- "2. decode quantum (<= N tokens)" --> EXEC
    SCHED -- "SSE flush off worker thread" --> C1
    EXEC --> STORE --> IFACE
    IFACE --> CUDA
    IFACE --> MLX
```

## Decisions

### Decision 1: `ModelInterface.prefill_with_state` Contract & Fallback Semantics

- **Signature**:
  ```python
  def prefill_with_state(
      self,
      token_batch: Array,
      state: State,
      *,
      last_only: bool = False,
  ) -> Tuple[Array, State]:
  ```
- **Default on `ModelInterface`**: Concrete method raising `NotImplementedError` (matching `forward_hidden`, `forward_with_critics`, `eval_token_ce`) rather than `@abstractmethod`.
  - *Rationale*: Existing training-harness stubs (`src/train/mvp_sft.py`, `poc_rlvr.py`, etc.) and duck-typed test fakes instantiate without breaking. `SessionStore.prefill` detects `prefill_with_state` support and uses it for non-fresh/rewound sessions, falling back to `step()` only if a legacy fake raises `NotImplementedError` or omits the method.
- **Runtime contract (`src/model/contracts.py`)**: Register `_wrap_prefill_with_state` in `_WRAPPERS` to enforce 2D integer `token_batch`, 2-tuple `(logits, new_state)` return, and `logits` shape (`(B, V)` for `last_only=True`, `(B, L, V)` for `last_only=False`).
- **Immutability**: `prefill_with_state` MUST NOT mutate the caller's `state` tensors in place (matching `step()`'s functional contract and `clone_state()` snapshot safety).
- *Alternative considered*: Overloading `prefill(token_batch, seg_ids=None, *, state=None, last_only=False)`. Rejected because the issue spec and `docs/design/26-local-candle-serving-harness.md` explicitly name `prefill_with_state(token_batch, state, *, last_only=False)` as the seam method, keeping `prefill` clean and avoiding `seg_ids`/`state` positional ambiguity.

### Decision 2: Per-Layer Stateful Suffix Prefill Math (`cuda_backend.py` & `mlx_backend.py`)

Every block's `forward_prefill` accepts an optional `state: Optional[State] = None` keyword argument. When `state is None`, behavior is bit-identical to existing fresh prefill; when `state is not None`, the block threads the prior state cleanly:

1. **Mamba-2 (`MambaBlock.forward_prefill` + `SelectiveSSM.parallel`)**:
   - **Causal depthwise conv**: Given `conv_state: (B, k-1, d_inner)` and `x_main: (B, L, d_inner)`, prepend `conv_state.to(cd)` to `x_main` forming `x_ext: (B, k-1+L, d_inner)`. Run depthwise conv with `padding=0` (valid conv on length `k-1+L` with kernel `k` yields exact length `L` outputs matching `step()`). New `conv_state = _f32(x_ext[:, -(k-1):])` when `k > 1` (else empty `(B, 0, d_inner)`), which naturally handles `L < k-1` (including `L == 1`).
   - **SSM chunked scan (`SelectiveSSM.parallel(..., return_state=True, initial_state=ssm_state)`)**:
     - Pure-PyTorch & pure-MLX SSD scan: seed slot 0 of the inter-chunk state tensor with `_f32(initial_state)[:, None]` instead of `zeros((B, 1, H, P, N))`. Since `chunk_tot` pads slot 0 with `0`, `decay_chunk` decays `initial_state` into every chunk `S_enter[:, c]` and produces the exact carry-out in `new_states[:, -1]` (tail padding has `delta=0` -> identity decay).
     - MLX fused Metal (`src/model/metal_kernels.py::fused_chunked_ssd_scan`): add optional `initial_state: Optional[Array] = None`, replacing `mx.zeros((B, 1, H, P, N))` with `_f32(initial_state)[:, None]` when provided.
     - CUDA fused scan (`mamba_chunk_scan_combined`) and FLA (`chunk_ssd`): pass `initial_states=_f32(initial_state)` when supported by `_fn_params`, otherwise fall back cleanly to the pure-PyTorch SSD scan.

2. **GDN-2 (`GDN2Block.forward_prefill` + `_chunkwise_scan`)**:
   - Unpack `conv_state, S_state, prev_v, pos_offset = state`.
   - **Conv**: prepend `conv_state` to `qkv_pre`, run `padding=0` depthwise conv -> length `L` outputs; new `conv_state = _f32(qkv_ext[:, -(K-1):])`.
   - **RoPE**: compute `pos = pos_offset[:, None] + arange(L)[None, :]` (per-batch offset); new `pos_state = pos_offset + L`.
   - **Trapezoidal `v_prev`**: when `use_trapezoidal`, set `v_prev = cat([prev_v[:, None], v[:, :-1]], dim=1)`; new `prev_v_state = v[:, -1]`.
   - **WY chunkwise scan**: initialize `S = _f32(S_state)` instead of zeros (and pass `initial_state=_f32(S_state)` to FLA `chunk_gated_delta_rule` when available).

3. **AttentionBlock (`GQA/MHA` and `MLA`)**:
   - **GQA/MHA**: unpack `(k_cache, v_cache)` with `t0 = k_cache.shape[2]`. Compute RoPE at `arange(t0, t0 + L)`, apply optional KV8 quantization to new `k, v`, concatenate `k_full = cat([k_cache, k], dim=2)` and `v_full = cat([v_cache, v], dim=2)` of total length `t0 + L`.
   - **MLA**: unpack `(c_kv_cache, k_r_cache)` with `t0 = c_kv_cache.shape[2]`. Compute RoPE for `qr, kr` at `arange(t0, t0 + L)`, apply optional KV8 quantization, concatenate `c_kv_full` and `k_r_full`, then up-project `kc, v` from `c_kv_full`.
   - **Causal offset mask**: query `i in [0, L)` attends to key `j in [0, t0 + L)` iff `j <= t0 + i`. When `t0 > 0`, PyTorch `F.scaled_dot_product_attention` MUST use explicit `attn_mask=allow` (not `is_causal=True`, which aligns the diagonal to `0` rather than `t0`).

4. **Engram (`EngramBlock.forward_prefill` + `_engram_indices_seq`)**:
   - Extend `_engram_indices_seq(ids, seg=None, history=None)`: when `history` `(B, M-1)` is provided, prepend `history` to `ids` (`full_toks = cat([history, ids], dim=1)`) and slice lag `m` as `full_toks[:, (M - 1 - m):(M - 1 - m + L)]`. Updated `engram_hist = full_toks[:, -(M-1):]` (exact even when `L < M-1`).
   - Extend `EngramBlock.forward_prefill(h, indices, *, conv_state=None, return_delta=False)`: when `conv_width > 0` and `conv_state is not None`, prepend `conv_state` to `un = norm_u(u)`, run `padding=0` depthwise conv -> length `L` outputs, and return new `conv_state = _f32(un_ext[:, -(conv_width-1):])`.

5. **MoEBlock / LatentMoE / PairedBlock / BlockAttnRes**:
   - `MoEBlock` (including LatentMoE) is token-independent (stateless); `forward_prefill(x, ..., state=None)` ignores `state`.
   - `PairedBlock.forward_prefill(x, ..., state=None)` threads `state` to `self.mixer.forward_prefill`.
   - `BlockAttnRes` (`_prefill_attn_res`) aggregates depth-wise across layers per token independently; threading `state` into each layer/Engram call preserves exact equivalence with `_step_attn_res`.

### Decision 3: Tier 1 Token-Quantum Interleaving on `_ModelAffinityExecutor`

```mermaid
sequenceDiagram
    participant H1 as HTTP Handler (Session 1)
    participant H2 as HTTP Handler (Session 2)
    participant W as _ModelAffinityExecutor (Single Thread)

    H1->>W: run(prefill_slice s1)
    H2->>W: enqueue(prefill_slice s2)
    W-->>H1: (logits_s1, prefill_used=True)
    W->>W: run(prefill_slice s2)
    H1->>W: enqueue(decode_quantum s1, k=6)
    W-->>H2: (logits_s2, prefill_used=True)
    W->>W: run(decode_quantum s1, k=6)
    H2->>W: enqueue(decode_quantum s2, k=6)
    W-->>H1: 6 token events
    Note over H1: Flushes 6 SSE frames<br/>OFF worker thread
    W->>W: run(decode_quantum s2, k=6)
    H1->>W: enqueue(decode_quantum s1, k=6)
    W-->>H2: 6 token events
    Note over H2: Flushes 6 SSE frames<br/>OFF worker thread
```

- **Configuration**: `StatefulModelService(..., token_quantum: int = 6)` (must be `int >= 1`, default `6`) and CLI flag `--token-quantum` in `build_arg_parser()`.
- **Concurrency & Locking**:
  - `self._lock` protects `SessionStore` and service metadata ONLY for the duration of a single `prefill` slice or a single `<= token_quantum` decode slice inside `_ModelAffinityExecutor`.
  - Per-session `threading.Lock` (`self._session_locks[session_id]`) serializes operations targeting the *same* session (e.g., overlapping streams or a concurrent `snapshot`/`rewind`/`delete` on the same session) so a session's token sequence and state never race across quantum boundaries, while *different* sessions interleave freely.
  - SSE frame formatting and `wfile.write`/`flush` happen on the HTTP handler thread *after* each quantum returns from `_ModelAffinityExecutor`, so a slow or stalled client socket never blocks the GPU/Metal worker thread.
  - Client disconnect (`on_token` returns `False`) terminates the handler loop immediately after flushing the current slice without submitting further quanta; `self._session_tokens[session_id]` reflects every token already stepped into `SessionStore`.
- *Alternative considered*: Rewriting the server to `asyncio` or adding a second worker thread. Rejected because `src/serve/server.py` deliberately uses stdlib `ThreadingHTTPServer` with zero third-party deps, and MLX Metal streams require a single OS thread for all `ModelInterface` calls.

### Decision 4: KV-Aware Session Memory Budgeting

- **Fixed state bytes (`src/serve/sessions.py`)**:
  - Add `engram_state_bytes(config: MambaConfig) -> int`: returns `0` when Engram is disabled (`not getattr(config, "use_engram", False)` or `not getattr(config, "engram_layers", ())`); otherwise `(max(engram_max_order - 1, 0) * 8) + len(engram_layers) * max(engram_conv_width - 1, 0) * d_model * 4` (int64 token history + fp32 conv states).
  - Include `engram_state_bytes(config)` in `per_session_state_bytes(config)` (when Engram is disabled, output is unchanged).
- **Dynamic KV cache bytes**:
  - `SessionStore` tracks `self.memory_budget_bytes = memory_budget_bytes` and `self._kv_bytes_per_token = kv_cache_memory_bytes(model.config, 1, precision="fp32")` (conservative fp32 upper bound, matching `AttentionBlock`'s fp32 KV cache storage and `per_session_state_bytes`'s conservative default).
  - Track exact per-session token position `self._positions[session_id]` across `create` (`0`), `prefill` (`pos + len(prompt_ids)`), `step` (`pos + 1`), and `set_state(session_id, state, *, position=None)` (if `position` is omitted, infer KV length from attention state leaf shape if available, otherwise retain `0` for KV accounting). `SessionHistory` records `position` alongside each `RewindTree` node id and passes `position=...` to `store.set_state` on `rewind_to`.
  - Expose `session_memory_bytes(session_id) -> int` (`_per_session_bytes + (pos or 0) * _kv_bytes_per_token`) and `total_memory_bytes() -> int` (sum over all live sessions).
  - **Eviction**:
    - `create(sid)`: enforces both `max_concurrent` (if set) and `total_memory_bytes() <= memory_budget_bytes` (evicting LRU other sessions).
    - `prefill(sid, prompt_ids)` and `step(sid, token)`: after advancing `sid`, if `memory_budget_bytes is not None` and `max_concurrent is None`, evict LRU *other* sessions (never `sid` itself) until `total_memory_bytes() <= memory_budget_bytes`, recording evicted IDs in `self.last_evicted` so `StatefulModelService` drops their metadata cleanly.
- **`GET /v1/model/info`**:
  - Adds `kv_cache_bytes_per_token`, `active_memory_bytes`, `memory_budget_bytes`, and `token_quantum` alongside all existing keys (strictly additive, backward-compatible).

## Risks / Trade-offs

- **[Risk] CUDA/FLA fused Mamba-2 or GDN-2 kernels may have version-dependent `initial_states` kwargs** -> **Mitigation**: Inspect `_fn_params(fn)` before passing `initial_states`/`initial_state`; fall back to the pure-PyTorch chunked scan when a fused kernel does not accept an initial state, and gate both paths with fp32 `~1e-4` parity tests.
- **[Risk] PyTorch `F.scaled_dot_product_attention(..., is_causal=True)` silently uses the wrong causal diagonal when `L_q != L_k` (`t0 > 0`)** -> **Mitigation**: Always build an explicit `(L, t0 + L)` boolean mask `j <= t0 + i` whenever `t0 > 0` in both GQA/MHA and MLA paths, verified by `check_prefill_with_state_parity`.
- **[Risk] A session streaming concurrently could be LRU-evicted by another session's KV growth between token quanta** -> **Mitigation**: Eviction never evicts the currently executing session; if an idle/paused session is evicted between quanta, the next quantum detects `session_id not in self.store` and cleanly terminates its SSE stream with an `error` event (`session_not_found`) instead of crashing.
- **[Risk] Portable CI job (`portable (pytest, no backend)`) has neither `mlx` nor `torch` installed** -> **Mitigation**: Guard every backend-dependent test with `@pytest.mark.skipif(not HAVE_TORCH, ...)` / `@pytest.mark.skipif(not HAVE_MLX, ...)` / `@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), ...)` and keep all `SessionStore` / `StatefulModelService` interleaving & budgeting tests runnable with portable fake models.
