# Design

## Context

See `proposal.md` for motivation and `#485` scope. Two shipped subsystems form the target boundary:
- **Python stateful model server seam** (`src/serve/server.py`, `src/serve/sessions.py`, `src/serve/rewind.py`, `#465`): exposes `GET /v1/model/info`, `POST /v1/sessions`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`, and `POST /v1/sessions/{id}/rewind` over `SessionStore` (LRU-bounded session map) and `SessionHistory`/`RewindTree` (LRU-bounded turn-boundary tree with child reparenting). Beneath `ModelInterface`, hybrid models carry mutable state across six logical components: SSM state, attention KV cache, Engram `engram_token_history` + `engram_conv_state`, and Option C GDN-2 `gdn_prev_v` + `gdn_pos_offset`.
- **Rust cross-platform agent harness** (`harness/crates/monica-tools`, `harness/crates/monica-client`, `#466`): enforces `#![forbid(unsafe_code)]`, workspace-inherited clippy `-D warnings` across Linux/macOS/Windows, and contains pure security/protocol state machines in `path.rs`, `sse.rs`, `rewind.rs`, and `tool_call.rs`.
- **CI contract** (`.github/workflows/ci.yml`, `tests/test_workflow_triggers.py`, `tests/test_ci_macos_budget.py`): every job in `ci.yml` runs on `pull_request`, `push` to `main`, `workflow_dispatch`, and monthly `schedule` with **zero `if:` guards**, and all non-`rust-harness` jobs in `ci.yml` must run on `ubuntu-latest`.

## Goals / Non-Goals

**Goals:**
- Provide a compact, self-contained Quint spec (`harness/specs/stateful_serving.qnt`) whose Apalache bounded verification completes in seconds–minutes on `ubuntu-latest` CI.
- Bridge the spec-to-implementation gap via Quint ITF trace replay (`harness/specs/traces/*.itf.json` + `tests/test_quint_trace_replay.py`) against `src/serve/server.py` with an in-place-mutating multi-slot `ModelInterface` stand-in.
- Prove panic-freedom, overflow-freedom, and core security/protocol invariants in `monica-tools` and `monica-client` using fast, bounded `#[kani::proof]` harnesses with explicit `#[kani::unwind(...)]` limits.
- Wire both Quint and Kani into a single `formal-verification` job on `ubuntu-latest` in `.github/workflows/ci.yml` without degrading 3-OS `rust-harness` clippy checks or violating `tests/test_workflow_triggers.py`.

**Non-Goals:**
- Unbounded verification or full-filesystem symbolic execution in Kani (syscalls like `fs::canonicalize` are tested by existing unit/integration tests; Kani proves the pure lexical/prefix/component guards).
- Verifying `wasmtime`, `reqwest`, `hyper`, or `tokio` internals with Kani.
- Installing `quint` or `kani` on macOS/Windows CI runners or requiring them in the Python `portable` pytest job (checked-in ITF fixtures keep `portable` 100% hermetic).

## Architecture Overview

```mermaid
flowchart LR
    subgraph FormalSpecs["Formal Specs & Traces"]
        QNT["harness/specs/stateful_serving.qnt"]
        ITF["harness/specs/traces/*.itf.json"]
        QNT -- "quint typecheck / verify (Apalache)" --> APAL["Apalache Safety Invariants"]
        QNT -- "quint run --out-itf" --> ITF
    end

    subgraph PythonSeam["Python Stateful Serving Seam"]
        REPLAY["tests/test_quint_trace_replay.py"]
        SRV["src/serve/server.py (StatefulModelService + HTTP/SSE)"]
        FAKE["InPlaceMultiSlotFakeModel (SSM, KV, Engram, GDN-2)"]
        ITF --> REPLAY
        REPLAY --> SRV
        SRV --> FAKE
    end

    subgraph RustHarness["Rust Harness Kani Proofs"]
        PATH["monica-tools/src/path.rs"]
        SSE["monica-client/src/sse.rs"]
        REW["monica-client/src/rewind.rs"]
        TC["monica-client/src/tool_call.rs"]
        KANI["cargo kani (-p monica-tools / -p monica-client)"]
        PATH --> KANI
        SSE --> KANI
        REW --> KANI
        TC --> KANI
    end

    subgraph CI["ci.yml (ubuntu-latest, zero if: guards)"]
        FV["formal-verification job"]
        APAL --> FV
        REPLAY --> FV
        KANI --> FV
    end
```

## Decisions

### Decision 1: Quint Spec Location, State Model, and Apalache Bounds

- **Choice**: Place the Quint spec at `harness/specs/stateful_serving.qnt` and checked-in ITF traces under `harness/specs/traces/` (`linear_snapshot_rewind.itf.json`, `branching_and_eviction.itf.json`, `multi_session_lru_and_errors.itf.json`).
- **State representation**:
  - Bounded domain constants for fast Apalache checking: `SESSION_IDS = Set("s1", "s2", "s3")`, `MAX_CONCURRENT = 2`, `TOKENS = Set(1, 2, 3)`, `MAX_DEPTH_CHOICES = Set(0, 2, 3)`.
  - Explicit 6-slot state record `ModelState`:
    ```quint
    type ModelState = {
      ssm_state: int,
      kv_cache: List[int],
      engram_token_history: List[int],
      engram_conv_state: int,
      gdn_prev_v: int,
      gdn_pos_offset: int,
    }
    ```
  - Explicit **heap-style buffer table** (`slot_store: int -> ModelState`, `next_slot_id: int`) where each live session holds a `live_slot: int` pointer and each `RewindTree` node holds a `snap_slot: int` pointer.
  - **Why a heap-style slot table?** In Quint, records/maps are mathematically immutable values, so modeling `state` directly as a value would make aliasing *impossible by construction* (vacuous). By modeling `live_slot` and `snap_slot` as integer handles into `slot_store` and explicitly performing in-place mutation of `slot_store.get(live_slot)` during `stream` while `snapshot` and `rewind` allocate fresh slot IDs (mirroring `SessionStore.get_state` / `set_state` calling `model.clone_state`), the non-aliasing invariant:
    - `allLiveAndSnapshotSlotsDisjoint`: no live session's `live_slot` equals any retained snapshot's `snap_slot`, and no two distinct live sessions or retained snapshots share a slot ID, and
    - `snapshotValuesImmutable`: every retained snapshot's `slot_store.get(snap_slot)` equals the exact `ModelState` recorded at commit time (`snap_expected.get(sid).get(nid)`),
    is a **non-vacuous** proof that `clone_state` on both `get_state` and `set_state` prevents aliasing!
  - Track `last_op` (action tag + parameters + outcome status/error code + `prefill_used` + `landed_id` + `evicted_ids`) in the Quint state so every ITF trace step is directly replayable by `tests/test_quint_trace_replay.py` without guessing which action fired.
- **Alternative considered**: Storing the spec under `docs/design/specs/`. Rejected because `harness/specs/` co-locates the formal protocol spec with the Rust harness and keeps `docs/design/` purely human-readable documentation.

### Decision 2: Hermetic ITF Trace Replay with In-Place Mutating Multi-Slot Fake Model

- **Choice**: Implement `tests/test_quint_trace_replay.py` as a portable pytest module (no `mlx`/`torch`/`src.lsp` imports) containing:
  1. An `InPlaceMultiSlotFakeModel` implementing `ModelInterface`'s serving subset (`init_state`, `prefill`, `step`, `clone_state`) whose state is a dict of 6 **mutable NumPy arrays** (`ssm_state`, `kv_cache`, `engram_token_history`, `engram_conv_state`, `gdn_prev_v`, `gdn_pos_offset`). Its `step()` intentionally **mutates the passed state buffers in place** before returning them, and `clone_state()` deep-copies all 6 buffers — mirroring the exact failure mode of a CUDA/in-place backend if `SessionStore.get_state` or `set_state` ever forgot to clone.
  2. An ITF JSON decoder handling Quint's ITF encoding (`#meta`, `#bigint`, `#map`, `#set`, `#tup`, plain primitives/lists/records) and replaying each `last_op` step against both `StatefulModelService` and a live loopback HTTP/SSE server (`create_server`).
  3. Assertions at every step verifying: HTTP status & error code, `active_sessions` / `evicted_session_ids`, `prefill_used`, `retained_snapshots`, `depth`, exact equality of all 6 state slots with the Quint model's `ModelState`, and post-rewind deterministic continuation equality.
  4. An optional live-generation test that invokes `quint run --out-itf=...` when `shutil.which("quint")` is available (always active in the `formal-verification` CI job; gracefully skips in `portable` where `quint` is absent while the checked-in fixture tests always run).

### Decision 3: Bounded, Fast Kani Proof Harnesses (`monica-tools` & `monica-client`)

- **Choice**: Add `unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }` to `[workspace.lints.rust]` in `harness/Cargo.toml`, and place `#[cfg(kani)] mod kani_proofs` blocks directly inside the four target modules so they can verify both public APIs and private pure helpers without exposing unnecessary `pub` items:
  1. `harness/crates/monica-tools/src/path.rs`:
     - Extract a pure, filesystem-free helper `validate_lexical_tail_components(segments: &[&str]) -> bool` (or verify `normalize_verbatim_prefix` + `validate_raw_path` + pure lexical path-containment helper on bounded ASCII byte arrays of length `<= 12`).
     - Proofs (all `#[kani::unwind(16)]` or tighter):
       - `proof_normalize_verbatim_prefix_strips_prefix_without_panic`: bounded byte slice -> UTF-8 string -> `normalize_verbatim_prefix` never panics and strips `\\?\` / `\\?\UNC\` idempotently.
       - `proof_validate_raw_path_rejects_nul_unc_and_drive_prefixes`: bounded ASCII path bytes -> any NUL byte returns `Err(InvalidPath)`, any `\\` or `X:`/`X:\`/`X:/` prefix (on non-Windows) returns `Err(PathContainment)`.
       - `proof_lexical_containment_rejects_parent_escape`: bounded sequence of path component tokens (`Normal`, `CurDir`, `ParentDir`, `RootDir`) -> verifies lexical depth never goes negative (any escape above root is rejected) and accepted paths contain zero `..` segments.
  2. `harness/crates/monica-client/src/sse.rs`:
     - Proofs (`#[kani::unwind(20)]`):
       - `proof_sse_decoder_bounded_bytes_no_panic`: feeds 1–2 bounded symbolic byte chunks (`len <= 8`) with small `max_frame_bytes` (`<= 8`) into `SseDecoder::push` + `finish`; proves zero panics/overflows and that every emitted `SseFrame` satisfies `frame.data.len() <= max_frame_bytes`.
       - `proof_sse_decoder_rejects_oversized_line`: proves any unterminated non-EOL byte sequence of length `max_frame_bytes + 1` always returns `Err(ClientError::SseProtocol(_))` and clears `raw_buf`.
  3. `harness/crates/monica-client/src/rewind.rs`:
     - **Important CBMC performance note**: Rust's `std::collections::HashMap` uses SipHash (`RandomState`), which can blow up CBMC state space in Kani. To keep `cargo kani -p monica-client` fast (seconds, not minutes), either:
       - verify `RewindTree<u8>` with tiny bounds (`max_depth` in `1..=3`, `3..=4` symbolic operations) — if `HashMap` SipHash is slow in Kani, we can check `BTreeMap` vs `HashMap` in `RewindTree`! Notice `RewindTree::nodes` is private (`nodes: HashMap<u64, Node<T>>`) and `u64` is `Ord`, and `BTreeMap<u64, Node<T>>` has zero SipHash overhead, deterministic iteration, and tiny depth (`<= 32` nodes in production, `<= 3` in Kani). Switching `RewindTree::nodes` from `HashMap<u64, Node<T>>` to `BTreeMap<u64, Node<T>>` makes `RewindTree` both deterministic and dramatically faster for Kani/CBMC while preserving the exact public API and `O(log N)` (for `N <= 32`) performance!
     - Proofs (`#[kani::unwind(10)]`):
       - `proof_rewind_tree_rejects_zero_max_depth`: `RewindTree::<u8>::new(0)` always returns `Err(ClientError::InvalidRewind(_))`.
       - `proof_rewind_tree_bounded_transitions_preserve_invariants`: symbolic `max_depth` in `1..=3`, 4 symbolic operations (`commit`, `rewind`, `rewind_turns`), asserting after every step: `len() <= max_depth`, `current().is_some() == !is_empty()`, `current()` is always retained, `retained_ids().len() == len()`, parent-child bidirectionality, acyclicity, and rejected `rewind`/`rewind_turns` leaves `current()` unchanged.
  4. `harness/crates/monica-client/src/tool_call.rs`:
     - Proofs (`#[kani::unwind(24)]`):
       - `proof_partial_tag_suffix_len_in_bounds`: bounded ASCII string (`len <= 14`) -> `keep = partial_tag_suffix_len(s, OPEN_TAG)` satisfies `keep < OPEN_TAG.len()`, `keep <= s.len()`, `s.is_char_boundary(s.len() - keep)`, and `OPEN_TAG.starts_with(&s[s.len() - keep..])`.
       - `proof_find_close_tag_outside_json_string_in_bounds`: bounded ASCII string (`len <= 16`) containing quotes, backslashes, and `<`/`/`/`t` chars -> if `Some(idx)` is returned, `idx + CLOSE_TAG.len() <= s.len()` and `s[idx..].starts_with(CLOSE_TAG)` with zero panics.
       - `proof_incremental_parser_enforces_max_bytes_without_panic`: bounded symbolic payload after `<tool_call>` with small `max_tool_call_bytes` (`<= 8`) -> oversized unclosed payload always returns `Err(ClientError::ToolCallParse(_))` and resets `in_tool_call = false` + empties buffer.

### Decision 4: CI Workflow Integration (`formal-verification` Job)

- **Choice**: Add a single `formal-verification` job to `.github/workflows/ci.yml` on `ubuntu-latest` with `timeout-minutes: 20` and **zero `if:` guards**:
  1. Checkout + Node.js 20 + Java 17 (required by Apalache) + Python 3.12 + Rust stable.
  2. Install Quint (`npm install -g @informalsystems/quint`) — Quint automatically downloads/caches Apalache on first `quint verify` (cached via `actions/cache` on `~/.quint`).
  3. Run `quint typecheck harness/specs/stateful_serving.qnt`, `quint run --max-samples=200 --max-steps=20 --invariant=allInvariants harness/specs/stateful_serving.qnt`, `quint verify --max-steps=10 --invariant=allInvariants harness/specs/stateful_serving.qnt`, and generate a fresh live ITF trace into `$RUNNER_TEMP/live_trace.itf.json`.
  4. Install Python `[dev,data]` and run `pytest -q -rs tests/test_quint_trace_replay.py` (replaying both checked-in fixtures and the live-generated ITF trace via `GORGON_QUINT_LIVE_ITF="$RUNNER_TEMP/live_trace.itf.json"`).
  5. Install Kani (`cargo install --locked kani-verifier && cargo kani setup`, cached via `actions/cache` on `~/.kani` + cargo bin) and run:
     - `cargo kani -p monica-tools`
     - `cargo kani -p monica-client`
- **Workflow contract updates**:
  - Update `tests/test_workflow_triggers.py`: add `"formal-verification"` to `PR_PUSH_JOBS` and update `assert len(ALL_JOBS) == 13`.
  - Verify `tests/test_ci_macos_budget.py` remains untouched and green (`formal-verification` runs on `ubuntu-latest`).

## Risks / Trade-offs

- **[CBMC state-space explosion in Kani]** → Keep symbolic input arrays small (`<= 8–16` bytes), bound `RewindTree` to `max_depth <= 3` and `<= 4` transitions, replace `HashMap` with `BTreeMap` in `RewindTree` to eliminate SipHash symbolic overhead, and pin explicit `#[kani::unwind(...)]` on every harness.
- **[Apalache verification timeout in CI]** → Keep Quint domain constants tight (`3` session IDs, `MAX_CONCURRENT = 2`, `3` tokens, `--max-steps=10`), and avoid nested quantifier explosions; verify wall-clock time stays well under 2 minutes.
- **[Kani / Quint toolchain install time in CI]** → Cache `~/.kani`, `~/.cargo/bin`, and `~/.quint` with `actions/cache@v4`, and set `timeout-minutes: 20` on `formal-verification`.
- **[Spec-to-code drift between Quint and `src/serve/server.py`]** → Mitigated directly by `tests/test_quint_trace_replay.py` running in both `portable` (checked-in ITF fixtures) and `formal-verification` (live-generated ITF trace), so any behavioral divergence fails PR CI immediately.
