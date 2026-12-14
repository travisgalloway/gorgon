# Stateful Protocol Formal Verification

## Purpose

Defines the formal Quint state-machine specification, bounded model checking (Apalache), and ITF trace-replay integration testing for Gorgon's 5-endpoint + `DELETE` stateful HTTP/SSE serving seam (`src/serve/server.py`, `src/serve/sessions.py`, `src/serve/rewind.py`), proving snapshot non-aliasing across all mutable recurrent/cache state slots and exact turn-boundary rewind restoration.

## ADDED Requirements

### Requirement: Quint State-Machine Specification of the Stateful Serving Seam

The repository SHALL maintain a typed Quint specification (`harness/specs/stateful_serving.qnt`) modeling the 5-endpoint + `DELETE` stateful HTTP/SSE seam with explicit per-session slots for SSM state, attention KV cache, Engram (`engram_token_history`, `engram_conv_state`), and Option C GDN-2 (`gdn_prev_v`, `gdn_pos_offset`).

#### Scenario: Typechecking and simulation succeed cleanly

- **GIVEN** `harness/specs/stateful_serving.qnt`
- **WHEN** `quint typecheck harness/specs/stateful_serving.qnt` and `quint run --invariant=allInvariants harness/specs/stateful_serving.qnt` are executed
- **THEN** both commands exit with status 0 and zero type errors or invariant violations.

#### Scenario: Fresh prefill versus live or rewound delta step transitions

- **GIVEN** a newly created session in the Quint state machine
- **WHEN** the session receives its first `stream` action
- **THEN** the model marks `prefill_used = true` and transitions `is_fresh` to `false`
- **AND** every subsequent `stream` action (including after any `rewind` action) uses incremental `step` with `prefill_used = false`.

### Requirement: Snapshot Non-Aliasing and Exact Turn-Boundary Rewind Invariants

The Quint specification SHALL verify that `snapshot` allocates an independent immutable copy of all six state slots, that later `stream` mutations never alias any retained snapshot, and that `rewind` (by `snapshot_id` or `turns`) restores exact turn-boundary state.

#### Scenario: Apalache bounded model checking proves all safety invariants

- **GIVEN** `harness/specs/stateful_serving.qnt` with bounded session, token, and rewind-depth parameters
- **WHEN** `quint verify --invariant=allInvariants harness/specs/stateful_serving.qnt` is executed
- **THEN** Apalache completes with exit status 0 and reports zero counterexamples for:
  - snapshot-to-live and snapshot-to-snapshot non-aliasing across all six state slots,
  - exact turn-boundary state and token-history restoration on `rewind_to` and `rewind_turns`,
  - `SessionStore` LRU capacity (`active_sessions <= max_concurrent`),
  - `RewindTree` capacity (`retained <= rewind_depth`), current-node non-eviction, parent-child bidirectionality, and acyclicity, and
  - rejection of `snapshot`/`rewind` when `rewind_depth = 0` and rejection of out-of-range `turns` without mutating session state.

#### Scenario: Rewind followed by branching preserves original snapshot immutability

- **GIVEN** a session that streams turn 1, commits snapshot `s0`, streams turn 2, commits snapshot `s1`, rewinds to `s0`, and streams a divergent turn 2b
- **WHEN** the session rewinds again to `s0` or `s1`
- **THEN** every state slot (`ssm_state`, `kv_cache`, `engram_token_history`, `engram_conv_state`, `gdn_prev_v`, `gdn_pos_offset`) and recorded token history matches the exact values captured when that snapshot was committed.

### Requirement: Quint ITF Trace Replay Against `src/serve/server.py`

The repository SHALL provide checked-in Quint ITF trace fixtures (`harness/specs/traces/*.itf.json`) and a portable pytest integration suite (`tests/test_quint_trace_replay.py`) that replays every trace action (`model_info`, `create_session`, `delete_session`, `stream`, `snapshot`, `rewind_to`, `rewind_turns`) against `StatefulModelService` and the HTTP/SSE server in `src/serve/server.py` using an in-place-mutating multi-slot `ModelInterface` test double.

#### Scenario: Checked-in ITF traces replay hermetically on every portable CI run

- **GIVEN** the checked-in ITF trace fixtures under `harness/specs/traces/` and no `quint` binary required on the host
- **WHEN** `pytest tests/test_quint_trace_replay.py` runs
- **THEN** every trace step replays against `src/serve/server.py` (both direct service and loopback HTTP/SSE) and asserts exact agreement on active session sets, LRU evictions, HTTP status codes / error codes, `prefill_used` flags, retained snapshot IDs, non-aliased multi-slot state buffers, and exact post-rewind continuation logits/tokens.

#### Scenario: Live Quint trace generation and replay when `quint` is installed

- **GIVEN** an environment with `quint` on `PATH` (such as the `formal-verification` CI job)
- **WHEN** `quint run --out-itf=<path> harness/specs/stateful_serving.qnt` generates a fresh ITF trace and `tests/test_quint_trace_replay.py` replays it
- **THEN** the live trace replays cleanly against `src/serve/server.py` with zero divergences
- **AND** `tests/test_quint_trace_replay.py` remains strictly portable above the hardware seam (zero imports of `mlx`, `torch`, `bitsandbytes`, or `src.lsp`).
