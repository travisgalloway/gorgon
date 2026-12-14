# Kani Bounded Verification for Rust Harness

## Purpose

Defines bounded formal verification (`#[kani::proof]` / `cargo kani`) for security- and protocol-critical pure logic in the cross-platform Rust harness (`harness/crates/monica-tools` and `harness/crates/monica-client`), along with workspace `check-cfg` hygiene and standing Linux CI enforcement.

## ADDED Requirements

### Requirement: Workspace `cfg(kani)` Lint Hygiene Across All Targets

`harness/Cargo.toml` SHALL declare `unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }` under `[workspace.lints.rust]` (preserving `unsafe_code = "forbid"`) so that `#[cfg(kani)]` proof modules compile cleanly with zero warnings across Linux, macOS, and Windows under `cargo clippy --workspace --all-targets -- -D warnings`.

#### Scenario: Standard workspace lint and test gates remain warning-free without Kani installed

- **GIVEN** the `harness/` workspace with `#[cfg(kani)]` proof harnesses in `monica-tools` and `monica-client`
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` run on Linux, macOS, or Windows without Kani installed
- **THEN** all commands succeed with exit status 0 and zero `unexpected_cfgs` or dead-code warnings.

### Requirement: Bounded Kani Proofs for Tool-Sandbox Path & Prefix Guards

`harness/crates/monica-tools/src/path.rs` SHALL include bounded `#[kani::proof]` harnesses verifying panic-freedom, overflow-freedom, and containment invariants on `normalize_verbatim_prefix`, `validate_raw_path` (NUL, UNC/verbatim, and drive-letter guards), and lexical `..` escape checks.

#### Scenario: Symbolic bounded inputs satisfy path-guard invariants under `cargo kani`

- **GIVEN** bounded symbolic byte/path inputs constrained by explicit `#[kani::unwind(...)]` bounds
- **WHEN** `cargo kani -p monica-tools` executes all path-guard proof harnesses
- **THEN** every harness completes with `VERIFICATION:- SUCCESSFUL` and zero panics, out-of-bounds accesses, or containment violations.

### Requirement: Bounded Kani Proofs for SSE Framing, Tool-Call Framing, and RewindTree State Transitions

`harness/crates/monica-client` SHALL include bounded `#[kani::proof]` harnesses proving panic-freedom, overflow-freedom, and core protocol invariants for `SseDecoder` framing (`src/sse.rs`), `RewindTree` transitions (`src/rewind.rs`), and `<tool_call>` framing (`src/tool_call.rs`).

#### Scenario: Symbolic bounded inputs satisfy client framing and rewind invariants under `cargo kani`

- **GIVEN** bounded symbolic inputs and transition sequences with explicit `#[kani::unwind(...)]` bounds
- **WHEN** `cargo kani -p monica-client` executes all SSE, `RewindTree`, and `<tool_call>` proof harnesses
- **THEN** every harness completes with `VERIFICATION:- SUCCESSFUL` with zero panics, overflows, or assertion failures.

### Requirement: Standing `formal-verification` CI Gate Without `if:` Guards

`.github/workflows/ci.yml` SHALL define a `formal-verification` job running on `ubuntu-latest` with zero `if:` guards that executes Quint (`typecheck`, `run`, `verify`), Python Quint ITF trace replay (`pytest tests/test_quint_trace_replay.py`), and `cargo kani` across `monica-tools` and `monica-client`, and `tests/test_workflow_triggers.py` SHALL pin `formal-verification` in `PR_PUSH_JOBS` and `ALL_JOBS`.

#### Scenario: Workflow trigger contract enforces `formal-verification` on PR, push, manual dispatch, and monthly schedule

- **GIVEN** `.github/workflows/ci.yml` and `tests/test_workflow_triggers.py`
- **WHEN** `pytest tests/test_workflow_triggers.py tests/test_ci_macos_budget.py` runs
- **THEN** all workflow-trigger and macOS-budget contract assertions pass, confirming `formal-verification` runs on `ubuntu-latest` with no `if:` guard and does not alter `scheduled-parity.yml` or macOS PR budgets.
