# Formal Protocol Verification & Kani Harness Checks — Developer & CI Workflows

[← Usage Guide](../usage.md) | [Stateful Model Server Runbook](stateful-model-server.md) | [Rust Harness Foundation Runbook](rust-harness-foundation.md) | [Design Spec 20](../design/20-cross-platform-harness.md) | [Design Spec 23](../design/23-model-verification-strategy.md) | [Feature Matrix](../feature-matrix.md) | [Test Plan](../test-plan.md)

This guide documents developer and CI workflows for Gorgon's formal verification layer (`CONF-9`, `#485`), which combines:

1. **Quint + Apalache** (`harness/specs/stateful_serving.qnt`) to formally model and bounded-model-check the 5-endpoint + `DELETE` stateful HTTP/SSE serving seam (`src/serve/server.py`, `src/serve/sessions.py`, `src/serve/rewind.py`) across all six mutable recurrent/cache state slots (`ssm_state`, `kv_cache`, `engram_token_history`, `engram_conv_state`, `gdn_prev_v`, `gdn_pos_offset`).
2. **Portable Python ITF trace replay** (`tests/test_quint_trace_replay.py`) to replay checked-in and live Quint Informal Trace Format (ITF) traces against both `StatefulModelService` and loopback HTTP/SSE (`create_server`) using an in-place-mutating 6-slot NumPy test double.
3. **Kani bounded model checking** (`cargo kani`) to prove panic-freedom, overflow-freedom, and containment/framing invariants on security- and protocol-critical pure Rust logic in `monica-tools` and `monica-client`.

```mermaid
flowchart LR
    Spec["Quint Spec\n(harness/specs/stateful_serving.qnt)"]
    Apalache["Apalache BMC\n(quint verify --max-steps=4)"]
    ITF["ITF Traces\n(checked-in + live --out-itf)"]
    Replay["Python Replay Suite\n(tests/test_quint_trace_replay.py)"]
    Server["Stateful Server Seam\n(src/serve/server.py)"]
    Kani["Kani CBMC Proofs\n(cargo kani -p monica-tools / monica-client)"]
    Rust["Rust Pure Logic\n(path.rs · sse.rs · rewind.rs · tool_call.rs)"]

    Spec --> Apalache
    Spec -->|"quint test / quint run"| ITF --> Replay -->|"service + HTTP/SSE"| Server
    Kani -->|"11 #[kani::proof] harnesses"| Rust
```

---

## Workflow 1: Running Quint & Apalache Locally (`harness/specs/stateful_serving.qnt`)

### Goal / When to use
Validate changes to the stateful serving protocol (`src/serve/server.py`, `src/serve/sessions.py`, `src/serve/rewind.py`) or the Quint state machine itself before regenerating ITF fixtures or pushing to CI.

### Prerequisites
- Node.js 20+ and Quint CLI:
  ```bash
  npm install -g @informalsystems/quint
  ```
- Java 21+ (Temurin/OpenJDK) on `PATH` — required only for `quint verify` (Apalache 0.62+ targets Java 21 / class file version 65 and downloads automatically into `~/.quint/` on first invocation).

### Step-by-step workflow

```bash
# 1. Static typecheck
quint typecheck harness/specs/stateful_serving.qnt

# 2. Run deterministic trace-generation unit runs
quint test harness/specs/stateful_serving.qnt

# 3. Randomized simulation + emit a fresh live ITF trace
quint run --max-samples=200 --max-steps=20 --invariant=allInvariants \
  --out-itf=/tmp/live_trace.itf.json \
  harness/specs/stateful_serving.qnt

# 4. Bounded model checking via Apalache (requires Java 21+)
quint verify --max-steps=4 --invariant=allInvariants \
  harness/specs/stateful_serving.qnt
```

### What `allInvariants` proves
Because Quint values are immutable, `stateful_serving.qnt` models a heap-style `slot_store: int -> ModelState` with `live_slot` and `snap_slot` pointers so `streamToken` mutates `live_slot` in place (mirroring an in-place recurrent backend), while `snapshotSession` and `rewindTo`/`rewindTurns` allocate fresh slots. `allInvariants` conjoins six safety invariants:

| Invariant | Property Verified |
|---|---|
| `sessionStoreBounded` | `sessions.keys().size() <= MAX_CONCURRENT` (`2`) and exact bijection with `session_lru` (no duplicates). |
| `allLiveAndSnapshotSlotsDisjoint` | Every live session slot and retained snapshot slot exists in `slot_store`, and no two live sessions, live-vs-snapshot, or snapshot-vs-snapshot share a slot ID. |
| `snapshotValuesImmutable` | Every retained snapshot's 6-slot `ModelState` in `slot_store` equals its exact committed `snap_expected` value. |
| `liveStateMatchesTokenHistory` | Replaying `rec.tokens` from `ZERO_STATE` yields `slot_store.get(rec.live_slot)`, and `is_fresh => tokens.length() == 0`. |
| `rewindTreeInvariants` | `nodes.size() <= rewind_depth`, `current_id` is never evicted, LRU bijection, parent-child bidirectionality, acyclicity via `ancestorDepth`, and emptiness when `rewind_depth == 0`. |
| `prefillProtocolContract` | Successful `stream` transitions clear `is_fresh`; non-stream or failed operations never report `prefill_used = true`. |

---

## Workflow 2: Replaying Checked-In & Live Quint ITF Traces Against `src/serve/server.py`

### Goal / When to use
Prove that the actual Python implementation (`StatefulModelService` and the loopback HTTP/SSE `create_server`) agrees step-by-step with the formally verified Quint model—including active session LRU order, HTTP status codes/error codes, `prefill_used`, `RewindTree` parent/child reparenting, and non-aliased 6-slot NumPy buffers.

### Prerequisites
- Portable Python environment (`pip install -e ".[dev,data]"`). **No `quint` binary, `torch`, or `mlx` is required** for the checked-in trace fixtures.

### Step-by-step workflow

#### 1. Hermetic checked-in fixture replay (runs on every `portable` CI job)

```bash
.venv/bin/python -m pytest -q -rs tests/test_quint_trace_replay.py
```

This replays all three checked-in ITF fixtures under `harness/specs/traces/` (from `CHECKED_IN_TRACES`):
- `linear_snapshot_rewind.itf.json` (`linearSnapshotRewindTest`)
- `branching_and_eviction.itf.json` (`branchingAndEvictionTest`)
- `multi_session_lru_and_errors.itf.json` (`multiSessionLruAndErrorsTest`)

Each fixture runs twice: directly against `StatefulModelService` (`replay_trace_on_service`) and over live loopback HTTP/SSE (`replay_trace_on_http_server`), using `InPlaceMultiSlotFakeModel` (which mutates all 6 NumPy arrays in place inside `step()`).

#### 2. Live Quint trace replay (`GORGON_QUINT_LIVE_ITF` or `quint` on `PATH`)

Point `GORGON_QUINT_LIVE_ITF` at a freshly generated trace (matching CI):

```bash
quint run --max-samples=200 --max-steps=20 --invariant=allInvariants \
  --out-itf=/tmp/live_trace.itf.json \
  harness/specs/stateful_serving.qnt

GORGON_QUINT_LIVE_ITF=/tmp/live_trace.itf.json \
  .venv/bin/python -m pytest -q -rs tests/test_quint_trace_replay.py -k test_live_quint_generated_trace_replays_cleanly
```

If `GORGON_QUINT_LIVE_ITF` is unset and `quint` is on `PATH`, `test_live_quint_generated_trace_replays_cleanly` automatically invokes `quint run --max-samples=20 --max-steps=20 --invariant=allInvariants --out-itf=...` into `tmp_path` and replays it. If neither is available, that single test skips while all checked-in fixture and anti-vacuity tests still execute.

#### 3. Built-in 6-slot aliasing anti-vacuity & anti-BLIND checks
`tests/test_quint_trace_replay.py` verifies its own detection power on every run:
- **Buffer pointer + value checks:** `_assert_service_matches_quint_state` checks `__array_interface__["data"][0]` uniqueness across all live and retained snapshot buffers for all 6 `EXPECTED_STATE_SLOTS` (`ssm_state`, `kv_cache`, `engram_token_history`, `engram_conv_state`, `gdn_prev_v`, `gdn_pos_offset`).
- **Shallow-clone rejection (`test_broken_shallow_clone_model_fails_aliasing_replay`):** `BrokenShallowCloneModel` must fail replay with an aliasing/mutation assertion.
- **Per-slot single-defect rejection (`test_single_slot_aliasing_or_mutation_caught_for_every_slot`):** Parametrized over all 6 slots; both `SingleSlotAliasedCloneModel` (aliases 1 slot, deep-copies 5) and `SingleSlotCorruptingCloneModel` (deep-copies all 6, mutates 1 slot's value) must fail replay.
- **Post-rewind continuation identity (`test_post_rewind_deterministic_continuation_identity`):** Rewinding across a divergent branch produces bit-identical greedy continuations.
- **Anti-BLIND trace guards:** `test_replay_fails_loudly_on_empty_or_zero_step_trace` and `test_replay_fails_loudly_on_unknown_op` ensure degenerate traces or unknown Quint `op` names fail loudly instead of silently passing.

---

## Workflow 3: Running Kani Bounded Verification on `harness/` (`cargo kani`)

### Goal / When to use
Run CBMC-backed symbolic model checking on security- and protocol-critical pure Rust functions in `monica-tools` (path containment and prefix validation) and `monica-client` (SSE framing, `RewindTree` transitions, and `<tool_call>` parsing).

### Prerequisites
- Stable Rust toolchain (`rustup`).
- Install Kani once (Linux x86_64/arm64 or macOS arm64/x86_64):
  ```bash
  cargo install --locked kani-verifier
  cargo kani setup
  ```

### Step-by-step workflow

Run from `harness/`:

```bash
cd harness

# 1. Verify all path-guard proofs in monica-tools (3 harnesses)
cargo kani -p monica-tools

# 2. Verify all SSE, RewindTree, and <tool_call> proofs in monica-client (8 harnesses)
cargo kani -p monica-client

# 3. Iterate on a single proof harness by name
cargo kani -p monica-tools --harness proof_lexical_containment_rejects_parent_escape
cargo kani -p monica-client --harness proof_rewind_tree_bounded_transitions_preserve_invariants
```

### Proof Harness Inventory (11 Harnesses)

| Crate / File | Harness Name | `#[kani::unwind]` | Property Proven |
|---|---|---:|---|
| `monica-tools/src/path.rs` | `proof_normalize_verbatim_prefix_strips_prefix_without_panic` | `16` | Symbolic ASCII paths (`<= 10` B): strips `\\?\UNC\` / `\\?\` without panic and preserves non-verbatim paths. |
| `monica-tools/src/path.rs` | `proof_validate_raw_path_rejects_nul_unc_and_drive_prefixes` | `14` | Symbolic ASCII paths (`<= 8` B): rejects NUL bytes (`InvalidPath`) and, on non-Windows, UNC `\\` and drive-letter prefixes (`PathContainment`). |
| `monica-tools/src/path.rs` | `proof_lexical_containment_rejects_parent_escape` | `16` | Symbolic 4-segment paths over `{a, ., .., /}`: `check_lexical_relative_containment` matches exact depth/root oracle. |
| `monica-client/src/sse.rs` | `proof_sse_decoder_bounded_bytes_no_panic` | `20` | Two symbolic byte chunks (`<= 4` B each) + `finish()` with `max_bytes in 1..=6`: panic-free and every emitted `frame.data.len() <= max_bytes`. |
| `monica-client/src/sse.rs` | `proof_sse_decoder_rejects_oversized_line` | `12` | Unterminated line of `max_bytes + 1` non-CR/LF bytes returns `Err(ClientError::SseProtocol(_))` and clears `raw_buf`. |
| `monica-client/src/rewind.rs` | `proof_rewind_tree_rejects_zero_max_depth` | `6` | `RewindTree::new(0)` returns `Err(ClientError::InvalidRewind(_))`. |
| `monica-client/src/rewind.rs` | `proof_rewind_tree_bounded_transitions_preserve_invariants` | `14` | 4-step symbolic sequence of `commit`/`rewind`/`rewind_turns` (`max_depth in 1..=2`): preserves capacity, LRU bijection, current-node presence, parent-child bidirectionality, and acyclicity. |
| `monica-client/src/rewind.rs` | `proof_rewind_tree_eviction_reparents_child_preserving_invariants` | `14` | Symbolic payloads with `max_depth = 3`: LRU eviction of `n1` reparents `n2 -> n0` and preserves all tree invariants. |
| `monica-client/src/tool_call.rs` | `proof_partial_tag_suffix_len_in_bounds` | `24` | Symbolic ASCII (`<= 14` B): `partial_tag_suffix_len` stays `< OPEN_TAG.len()`, `<= s.len()`, on a valid char boundary, and matches a prefix of `<tool_call>`. |
| `monica-client/src/tool_call.rs` | `proof_find_close_tag_outside_json_string_in_bounds` | `24` | Symbolic ASCII (`<= 16` B): any returned index is a char boundary with `idx + CLOSE_TAG.len() <= s.len()` and starts with `</tool_call>`. |
| `monica-client/src/tool_call.rs` | `proof_incremental_parser_enforces_max_bytes_without_panic` | `24` | Symbolic payload (`max_bytes + 1` bytes, `max_bytes in 1..=6`, no `<`) after `<tool_call>`: returns `Err(ClientError::ToolCallParse(_))`, clears `in_tool_call`, and drains `buffer`. |

### `#[cfg(kani)]` Lint Hygiene & `#[kani::unwind(...)]` Bounds
- **`unexpected_cfgs` configuration:** `harness/Cargo.toml` declares under `[workspace.lints.rust]`:
  ```toml
  unsafe_code = "forbid"
  unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }
  ```
  This whitelists `#[cfg(kani)]` across all crates so `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` compile cleanly on Linux, macOS, and Windows **without** Kani installed.
- **Unwind bounds (`#[kani::unwind(N)]`):** Every proof harness sets an explicit CBMC loop-unwinding bound slightly above the maximum symbolic loop/iterator depth (including internal `std` string/slice/collection loops). Always keep symbolic input arrays small (`<= 16` bytes or `<= 4` transitions) so verification stays fast and deterministic.

---

## Workflow 4: CI `formal-verification` Job & Contract Checks

### Standing CI Gate (`.github/workflows/ci.yml`)
The `formal-verification` job runs on **`ubuntu-latest`** (`timeout-minutes: 20`) with **zero `if:` guards** on every `pull_request`, `push` to `main`, `workflow_dispatch`, and monthly drift `schedule` (`43 9 3 * *`). It executes:

1. **Quint & Apalache:** `quint typecheck`, `quint test`, `quint run --max-samples=200 --max-steps=20 --invariant=allInvariants --out-itf="$RUNNER_TEMP/live_trace.itf.json"`, and `quint verify --max-steps=4 --invariant=allInvariants` on `harness/specs/stateful_serving.qnt` (Node 20 + Temurin Java 21; `~/.quint` cached).
2. **Python ITF Replay:** `GORGON_QUINT_LIVE_ITF="$RUNNER_TEMP/live_trace.itf.json" pytest -q -rs tests/test_quint_trace_replay.py` (Python 3.12, portable `[dev,data]` extras only).
3. **Kani Bounded Proofs:** `cargo kani -p monica-tools` and `cargo kani -p monica-client` from `harness/` (`~/.kani` and `~/.cargo/bin/{cargo-kani,kani}` cached).

### Verifying CI Trigger & Budget Contracts Locally
Whenever `.github/workflows/ci.yml` or `harness/Cargo.toml` is modified, run the portable workflow-contract and seam-guard checks:

```bash
.venv/bin/python -m pytest -q -rs \
  tests/test_workflow_triggers.py \
  tests/test_ci_macos_budget.py \
  tests/test_import_guard.py
```

`tests/test_workflow_triggers.py` pins `formal-verification` in both `PR_PUSH_JOBS` and `ALL_JOBS` and asserts that `ci.yml` has zero `if:` guards while `scheduled-parity.yml` stays isolated from `pull_request`/`push`.

---

## Common Failure Modes & Recovery

| Failure Mode | Symptom | Cause & Recovery |
|---|---|---|
| **Apalache non-constant `range` error** | `quint verify` fails during translation with an Apalache error on `range(0, n)` where `n` is a runtime variable/parameter. | Apalache requires compile-time constant bounds on `range(start, end)`. Use a constant upper bound (`range(0, MAX_REWIND_DEPTH)` or `range(0, MAX_REWIND_DEPTH + 1)`) and short-circuit inside `foldl` once `step_i >= hops` (see `walkParents` and `ancestorDepth` in `harness/specs/stateful_serving.qnt`). |
| **Apalache Java missing / version / timeout** | `quint verify` exits with `java: not found`, `UnsupportedClassVersionError` (class file version 65.0), or takes too long. | Install Java 21+ (`temurin` / OpenJDK) and verify `java -version`. Keep `quint verify --max-steps=4` (State 0–4 completes in ~25s; depth 5–6 grows exponentially in Z3 SMT) or lower bounded domain constants if expanding the state space. |
| **CBMC unwinding assertion failure** | `cargo kani` reports `VERIFICATION:- FAILED` with `unwinding assertion loop ...`. | A loop inside the harness or `std` exceeded `#[kani::unwind(N)]`. Either tighten `kani::assume(...)` input length bounds or raise `#[kani::unwind(N)]` on the failing harness and re-run `cargo kani -p <crate> --harness <name>`. |
| **Kani `unexpected_cfgs` warning in Clippy** | `cargo clippy --workspace --all-targets -- -D warnings` fails on `#[cfg(kani)]`. | Confirm `[workspace.lints.rust]` in `harness/Cargo.toml` retains `unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }` and the crate's `Cargo.toml` inherits `[lints] workspace = true`. |
| **Checked-in ITF trace drift** | `tests/test_quint_trace_replay.py` fails on a checked-in fixture after an intentional protocol change in `stateful_serving.qnt` and `src/serve/server.py`. | Regenerate the three deterministic fixtures from `harness/specs/stateful_serving.qnt` and re-run pytest: see the regeneration snippet below. |
| **Live ITF replay skipped locally** | `test_live_quint_generated_trace_replays_cleanly` shows `SKIPPED`. | Expected when `quint` is not installed locally and `GORGON_QUINT_LIVE_ITF` is unset; install `@informalsystems/quint` or set `GORGON_QUINT_LIVE_ITF=/path/to/trace.itf.json` to run it locally. |

### Regenerating Checked-In ITF Trace Fixtures
If you intentionally change `harness/specs/stateful_serving.qnt` and `src/serve/server.py` together, regenerate all three fixtures under `harness/specs/traces/` using `quint test --out-itf` (or `quint run --init=...` for each deterministic `run` definition) and verify them immediately:

```bash
quint test --match=linearSnapshotRewindTest \
  --out-itf=harness/specs/traces/linear_snapshot_rewind.itf.json \
  harness/specs/stateful_serving.qnt

quint test --match=branchingAndEvictionTest \
  --out-itf=harness/specs/traces/branching_and_eviction.itf.json \
  harness/specs/stateful_serving.qnt

quint test --match=multiSessionLruAndErrorsTest \
  --out-itf=harness/specs/traces/multi_session_lru_and_errors.itf.json \
  harness/specs/stateful_serving.qnt

.venv/bin/python -m pytest -q -rs tests/test_quint_trace_replay.py
```
