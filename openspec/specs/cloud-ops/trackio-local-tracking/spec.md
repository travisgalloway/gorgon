# trackio-local-tracking Specification

## Purpose

Defines Gorgon's local-first Trackio and SQLite WAL experiment tracking backend, preemption-safe rank-0 online backup and Parquet snapshot export before R2 checkpoint sync, and resume/append history continuity across spot restarts.

## Requirements

### Requirement: Local-first Trackio and SQLite experiment tracking
The training logger MUST support a local-first experiment tracking backend (`trackio`) alongside the existing JSONL logger without requiring SaaS credentials or hardware backend imports. When the optional `trackio` package is installed, logged metrics MUST be forwarded to it lazily; regardless of whether `trackio` is installed, metrics MUST be persisted locally into a WAL-mode SQLite database so local tracking and unit verification remain hermetic.

#### Scenario: Logging training steps locally with Trackio backend
- **WHEN** a training logger is initialized with the `trackio` backend on rank 0 and receives step metric payloads containing scalar floats, integers, booleans, and string event tags
- **THEN** each logged step is persisted into the local SQLite database and mirrored to the optional `trackio` adapter when available
- **AND** importing the logging module does not import `torch`, `mlx`, or `bitsandbytes`

#### Scenario: Non-primary ranks are silent no-ops
- **WHEN** a `trackio` logger is constructed with a non-zero rank (`rank > 0`)
- **THEN** it MUST NOT create or open the SQLite database, MUST NOT initialize the `trackio` client, and MUST treat metric log and snapshot calls as no-ops

### Requirement: Preemption-safe rank-0 SQLite online backup and Parquet snapshot export
Before checkpoint directories are synchronized to remote object storage (Cloudflare R2), the rank-0 tracker MUST be able to freeze a consistent, self-contained metrics snapshot using SQLite's online backup API (`sqlite3.Connection.backup()`) written atomically via temporary swap file and rename — never by copying a live WAL-mode database file directly — and export a frozen Parquet snapshot (when `pyarrow` is installed, or a structured JSONL fallback manifest when `pyarrow` is absent).

#### Scenario: Online SQLite backup succeeds while live WAL connection is open
- **WHEN** the logger has active uncommitted or WAL-journaled writes on its live SQLite connection and snapshot export is invoked into a target directory
- **THEN** the exported SQLite snapshot opens cleanly in read-only mode with zero WAL/SHM sidecars required, passes `PRAGMA integrity_check`, and contains all logged rows up to the snapshot call
- **AND** no temporary `.tmp-*` swap files remain in the target directory after export completes

#### Scenario: Parquet snapshot export produces readable columnar metrics
- **WHEN** snapshot export runs in an environment with `pyarrow` available after logging multiple training steps
- **THEN** a frozen `.parquet` file is atomically written into the snapshot directory containing all logged step columns and row count matching the SQLite ledger

#### Scenario: Graceful snapshot behavior without optional dependencies
- **WHEN** snapshot export runs in an environment without `trackio` or `pyarrow` installed
- **THEN** the online SQLite backup still completes cleanly and atomically, and the snapshot metadata explicitly reports whether Parquet export was written or skipped without raising an unhandled `ImportError`

### Requirement: Resuming a local Trackio run preserves prior history
When a training run resumes from an existing output directory or checkpoint, the local tracker MUST append new steps to the existing SQLite database (and re-open the run without truncating historical rows) while keeping `metrics.jsonl` continuity intact.

#### Scenario: Appending metrics across a simulated spot restart
- **WHEN** a run logs steps 1–5, closes the tracker, and a second tracker opens the same database path in resume/append mode and logs steps 6–10
- **THEN** the SQLite ledger and subsequent snapshot exports contain all 10 steps in order with no truncation or duplicate corruption
