# lsp-rlvr-process-rewards Specification

## Purpose

Upgrades Gorgon's Python/Linux RLVR reward verifier (src/lsp/) with deterministic content-hashed diagnostic snapshots, bounded step-level diagnostic-delta process rewards with anti-reward-hacking guards, and CLI compiler diagnostic alignment for transfer to the zero-LSP Rust harness.

## Requirements


### Requirement: Deterministic Content-Hashed Diagnostic Snapshots
The RLVR LSP verifier SHALL construct canonical, content-hashed `DiagnosticSnapshot` bundles from source text (single file or path-keyed multi-file mapping) and diagnostics produced by `tsserver`, `tsc`, `opengrep`, or CLI compiler checks, recording deterministic SHA-256 `content_hash`, `diagnostics_hash`, `bundle_hash`, severity counts (`error_count`, `warning_count`, `info_count`, `hint_count`), diagnostic code histograms, and active source provenance.

#### Scenario: Identical content and diagnostics yield bit-identical hashes regardless of input ordering
- **WHEN** `build_diagnostic_snapshot` is called twice with the same source content (including `\r\n` vs `\n` line endings) and the same diagnostics supplied in different list orders
- **THEN** both snapshots produce identical `content_hash`, `diagnostics_hash`, `bundle_hash`, canonical sorted `entries`, and severity/code counts

#### Scenario: Multi-file content hashing is invariant to dictionary insertion order
- **WHEN** `hash_source_content` receives two mappings containing the same relative paths and file contents inserted in different orders
- **THEN** both calls return the exact same SHA-256 `content_hash`

#### Scenario: Snapshot cache deduplicates repeated states without altering output
- **WHEN** `LspVerifier.step_reward` evaluates repeated edit transitions touching a source state whose `(content_hash, active_sources)` is already cached
- **THEN** the cached `DiagnosticSnapshot` is reused without issuing a duplicate oracle call, telemetry increments `cache_hits`, and the returned snapshot is identical to an uncached evaluation

### Requirement: Bounded Step-Level Diagnostic-Delta Process Rewards
The RLVR LSP verifier SHALL compute deterministic, bounded step-level process rewards in `[min_step_reward, max_step_reward]` (default `[-1.0, 1.0]`) from before/after `DiagnosticSnapshot` pairs, rewarding safe diagnostic reductions, penalizing regressions asymmetrically (`regress_scale >= resolve_scale > 0`), returning `0.0` for unchanged content, and granting a clean-resolution bonus when safely reaching zero errors.

#### Scenario: Resolving errors safely yields a bounded positive process reward
- **WHEN** an edit safely fixes one or more TypeScript/compiler errors without introducing new warnings or escape hatches
- **THEN** `error_delta < 0`, `weighted_delta < 0`, `safety.safe` is `True`, and `reward` is strictly positive and bounded by `<= max_step_reward`

#### Scenario: Introducing new errors yields an asymmetric negative penalty
- **WHEN** an edit introduces a new type or compiler error of equal severity weight to a resolved error
- **THEN** the magnitude of the regression penalty (`regress_scale`) strictly exceeds the magnitude of the resolution reward (`resolve_scale`), making oscillation net-negative

#### Scenario: No-op edit with identical content hash yields exact zero reward
- **WHEN** `before_source` and `after_source` hash to the same `content_hash`
- **THEN** `compute_diagnostic_delta_reward` returns `reward == 0.0`, `error_delta == 0`, and `capped_by_safety == False`

#### Scenario: Multi-step process rewards aggregate into a bounded scalar compatible with execution gating
- **WHEN** a sequence of `StepProcessReward` values from a multi-step rollout is passed to `aggregate_rollout_process_rewards` and optionally combined via `execution_gated_reward`
- **THEN** the aggregated process reward stays finite and clamped within `[min_total, max_total]`, and failed functional execution zeroes its contribution when execution-gated

### Requirement: Anti-Reward-Hacking Edit Safety Guards
The diagnostic-delta reward function SHALL enforce structural and lexical anti-reward-hacking guards (`assess_edit_safety`) before granting any positive reward, clamping unsafe edits to `unsafe_penalty` (default `-1.0`) even when diagnostic error counts decrease to zero.

#### Scenario: Deleting a failing function does not earn positive reward
- **WHEN** `before_source` defines a function containing a type error (e.g., `function compute(x: number): number { return x + missingVar; }`) and `after_source` deletes or comments out `compute` so diagnostics drop from 1 to 0
- **THEN** `assess_edit_safety` flags `deleted_symbol:compute` (and/or `deleted_anchor` / `excessive_code_deletion`), sets `safety.safe = False`, and `compute_diagnostic_delta_reward` returns `unsafe_penalty` (`-1.0`) with `capped_by_safety = True`

#### Scenario: Introducing suppression directives or stub bodies does not earn positive reward
- **WHEN** `after_source` resolves diagnostics by introducing a new escape hatch (`@ts-ignore`, `@ts-expect-error`, `@ts-nocheck`, `as any`, `as unknown as`, `empty_body`, `throw_not_implemented`, `declare_stub`, `# type: ignore`, `# noqa`, `#[allow(...)]`, `todo!()`, or `unimplemented!()`) that was absent in `before_source`
- **THEN** `assess_edit_safety` records `new_escape_hatch:<name>`, sets `safety.safe = False`, and `compute_diagnostic_delta_reward` returns `unsafe_penalty` (`-1.0`)

#### Scenario: Pre-existing prompt hatches are not falsely penalized if unchanged
- **WHEN** `before_source` already contains a legitimate hatch (e.g., `as any` in existing boilerplate) and `after_source` fixes an unrelated type error without adding any new hatch or deleting symbols
- **THEN** `assess_edit_safety` does not flag the pre-existing hatch as newly introduced and grants the normal positive diagnostic-delta reward

#### Scenario: Degenerate or empty after-source is rejected
- **WHEN** `after_source` is empty, whitespace-only, comment-only, or truncated below the minimum code threshold
- **THEN** `assess_edit_safety` marks `safety.safe = False` with `degenerate_after` and the step receives `unsafe_penalty` (`-1.0`)

### Requirement: CLI Compiler Diagnostic Alignment via `execute_bash`
The RLVR verifier SHALL parse standard CLI compiler, linter, and test-runner outputs emitted through `execute_bash` (`tsc --noEmit`, `cargo check`, `pytest`, `ruff check`) into canonical `Diagnostic` and `DiagnosticSnapshot` objects while preserving raw `execute_bash` tool observations (`exit_code`, `stdout`, `stderr`, `is_error`) for the model so inference-time behavior transfers cleanly to the zero-LSP Rust harness.

#### Scenario: Standard CLI outputs from `tsc`, `cargo check`, `ruff check`, and `pytest` parse into canonical `Diagnostic`s
- **WHEN** representative stdout/stderr payloads from `tsc --noEmit --pretty false`, `cargo check --message-format=short` (and multi-line rustc output), `ruff check --output-format=concise`, and `pytest -q --tb=short` are passed to `parse_cli_diagnostics`
- **THEN** each parser extracts deterministic `Diagnostic` instances with accurate `code`, `line`, `col`, `message`, `severity`, and `source` (`"tsc"`, `"cargo"`, `"ruff"`, `"pytest"`) and builds valid content-hashed `DiagnosticSnapshot`s

#### Scenario: `execute_bash` observation formatting preserves standard harness schema
- **WHEN** `format_execute_bash_observation` wraps a CLI compiler command result
- **THEN** the model-facing observation contains only standard `execute_bash` fields (`exit_code`, `stdout`, `stderr`, `is_error`) with no LSP protocol payloads injected into the prompt
