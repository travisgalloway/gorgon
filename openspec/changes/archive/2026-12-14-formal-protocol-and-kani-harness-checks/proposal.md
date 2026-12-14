# Proposal

## Why

With the stateful Python model server seam (`#465`, `src/serve/server.py`) and the cross-platform Rust harness (`#466`–`#468`, `harness/`) now shipped on `main`, two high-value formal verification boundaries identified in `docs/design/23-model-verification-strategy.md` (Section 2 & Section 4 Priority 3) remain empirically tested only by hand-written unit/randomized tests:
1. **Stateful serving protocol (`snapshot`/`rewind`)**: a single aliasing bug across mutable recurrent state slots (SSM state, KV cache, Engram `engram_token_history`/`engram_conv_state`, or GDN-2 `prev_v`/`pos_offset`) or an LRU eviction/reparenting edge case can silently corrupt turn-boundary backtracking.
2. **Rust agent harness guards (`harness/`)**: workspace path-containment normalization, incremental SSE framing, `RewindTree` state transitions, and `<tool_call>` tag framing are security- and protocol-critical boundaries where bounded model checking (`cargo kani`) proves absence of panics, integer overflows, and invariant violations across all bounded inputs.

## What Changes

- **Quint formal specification for the stateful serving seam (`#485`)**:
  - Add a compact, typed Quint state-machine specification at `harness/specs/stateful_serving.qnt` modeling the 5-endpoint + `DELETE` stateful HTTP/SSE contract (`GET /v1/model/info`, `POST /v1/sessions`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`, `POST /v1/sessions/{id}/rewind`).
  - Explicitly model per-session mutable state slots (`ssm_state`, `kv_cache`, `engram_token_history`, `engram_conv_state`, `gdn_prev_v`, `gdn_pos_offset`), session-store LRU eviction, `RewindTree` snapshot retention/eviction/reparenting, `rewind_depth = 0` guards, and fresh-session `prefill` vs. live/rewound `step`.
  - Define and model-check safety invariants with `quint run` (randomized simulation) and `quint verify` (Apalache bounded model checking): snapshot non-aliasing across all mutable state slots, exact turn-boundary restoration on `rewind`, LRU capacity bounds, current-node non-eviction, and tree acyclicity/parent-child bidirectionality.
- **Quint ITF trace replay against `src/serve/server.py`**:
  - Check in deterministic Quint ITF (Informal Trace Format) JSON trace fixtures under `harness/specs/traces/` generated from `harness/specs/stateful_serving.qnt`.
  - Add `tests/test_quint_trace_replay.py` to replay checked-in ITF traces (and live-generated traces when `quint` is on `PATH`) directly against `StatefulModelService` and the HTTP/SSE server in `src/serve/server.py` using a multi-slot mutable fake `ModelInterface` that mutates all 6 state buffers in place on `step` to prove snapshot non-aliasing end to end.
- **Kani bounded model checking for `harness/` (`#485`)**:
  - Configure `unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }` in `harness/Cargo.toml` (`[workspace.lints.rust]`) so `#[cfg(kani)]` modules pass `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings on Linux, macOS, and Windows.
  - Add fast, bounded (`#[kani::unwind(...)]`) `#[kani::proof]` harnesses across `monica-tools` (`path.rs`: verbatim prefix normalization, raw path NUL/UNC/drive-letter validation, and pure lexical containment helpers) and `monica-client` (`sse.rs`: byte-chunk framing bounds & `max_frame_bytes` enforcement; `rewind.rs`: `RewindTree` commit/rewind/LRU eviction/reparenting invariants; `tool_call.rs`: `partial_tag_suffix_len` and `find_close_tag_outside_json_string` framing bounds).
- **Standing CI gate & living documentation**:
  - Add a `formal-verification` job on `ubuntu-latest` (zero `if:` guards) to `.github/workflows/ci.yml` that runs `quint typecheck`, `quint run`, `quint verify` (Apalache), `pytest tests/test_quint_trace_replay.py`, and `cargo kani` on `monica-tools` and `monica-client`.
  - Update `tests/test_workflow_triggers.py` (`PR_PUSH_JOBS`, `ALL_JOBS`, and total job count `12 -> 13`), `docs/feature-matrix.md` (`CONF-9`), and `docs/test-plan.md` (`CONF-9`) in the same PR.

### Explicit Scope & Non-Goals

- **In Scope**:
  - Quint spec (`harness/specs/stateful_serving.qnt`), ITF trace fixtures (`harness/specs/traces/*.itf.json`), and Python trace-replay integration tests (`tests/test_quint_trace_replay.py`) against `src/serve/server.py`.
  - Pure, bounded `#[kani::proof]` harnesses in `harness/crates/monica-tools` and `harness/crates/monica-client` plus `harness/Cargo.toml` `check-cfg` lint configuration.
  - CI integration in `.github/workflows/ci.yml` (`formal-verification` job on `ubuntu-latest`) and contract updates in `tests/test_workflow_triggers.py`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
- **Non-Goals**:
  - Lean 4 / theorem-proving mirrors of neural network weights or PyTorch/MLX kernels (explicitly rejected in `docs/design/23-model-verification-strategy.md` Section 2).
  - Running `cargo kani` against filesystem syscalls (`std::fs::canonicalize`), Tokio async runtime, `reqwest`/`hyper` networking, or `wasmtime` JIT internals (Kani targets pure/deterministic state machines and guard functions).
  - Adding macOS/Windows runners to `formal-verification` (Quint/Apalache and Kani run on `ubuntu-latest`, while `rust-harness` continues to verify 3-OS compilation and clippy cleanliness with `cfg(kani)` disabled).
  - Modifying the runtime HTTP/SSE wire contract or adding live LSP functionality.

### Affected GitHub Issues

- Closes `#485` (`[Verification / P2] Formal protocol & Rust harness checks: Quint spec for stateful snapshot/rewind + Kani CI for harness/`)
- Builds on merged `#465` (`Stateful Python model server seam`) and `#466` (`Rust workspace foundation`)

## Capabilities

### New Capabilities

- `serving/stateful-protocol-formal-verification`: Formal Quint state-machine specification, Apalache bounded model checking, and ITF trace-replay verification of the 5-endpoint + `DELETE` stateful serving protocol (`snapshot` non-aliasing across SSM/KV/Engram/GDN-2 slots, LRU eviction, and exact turn-boundary `rewind`).
- `harness/kani-bounded-verification`: Bounded Kani (`#[kani::proof]`) formal verification harnesses for `harness/` security and protocol guards (workspace path normalization/validation, SSE framing, `RewindTree` state transitions, and `<tool_call>` framing) with zero `unexpected_cfgs` clippy warnings and standing `ubuntu-latest` CI enforcement.

### Modified Capabilities

<!-- None: existing runtime serving and harness API requirements do not change. -->

## Impact

- **New files**:
  - `harness/specs/stateful_serving.qnt`
  - `harness/specs/traces/*.itf.json`
  - `tests/test_quint_trace_replay.py`
- **Modified files**:
  - `harness/Cargo.toml` (`[workspace.lints.rust]` `unexpected_cfgs` `check-cfg`)
  - `harness/crates/monica-tools/src/path.rs` (`#[cfg(kani)]` proof module + any small pure-helper extraction for symbolic path-guard verification)
  - `harness/crates/monica-client/src/sse.rs` (`#[cfg(kani)]` proof module)
  - `harness/crates/monica-client/src/rewind.rs` (`#[cfg(kani)]` proof module)
  - `harness/crates/monica-client/src/tool_call.rs` (`#[cfg(kani)]` proof module)
  - `.github/workflows/ci.yml` (new `formal-verification` job on `ubuntu-latest`, zero `if:` guards)
  - `tests/test_workflow_triggers.py` (register `formal-verification` in `PR_PUSH_JOBS` / `ALL_JOBS`)
  - `docs/feature-matrix.md` and `docs/test-plan.md` (add `CONF-9` row)
- **Hard boundaries preserved**:
  - `tests/test_quint_trace_replay.py` stays strictly portable (no `mlx`/`torch`/`bitsandbytes` imports, no `src.lsp` imports).
  - `harness/` keeps `#![forbid(unsafe_code)]` (`unsafe_code = "forbid"`) and builds cleanly across Linux, macOS, and Windows under `cargo clippy --workspace --all-targets -- -D warnings`.
