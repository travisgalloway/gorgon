# Design: Rename Project Identifiers from `monica` to `gorgon`

## Context

See `proposal.md` for motivation and scope. The repository spans five coupled subsystems — Rust (`harness/`), Swift/MLX (`swift/engine/`), Python (`src/`, `scripts/`, `tests/`, `pyproject.toml`, `config/`), CI/build tooling (`.github/workflows/`, `Makefile`, `Taskfile.yml`), and active documentation/specs (`README.md`, `AGENTS.md`, `docs/`, `eval_sets/`, `openspec/specs/`) — with cross-language contracts connecting them (e.g., Python scripts and Swift `gorgon-generate` invoke Rust `gorgon-tokenize`; CI workflows invoke both Rust `cargo` crates and Swift `xcodebuild` schemes; Python CI contract tests assert exact env var names in `.github/workflows/`).

## Goals / Non-Goals

**Goals:**
- Execute a clean, deterministic, git-history-preserving (`git mv`) cutover of all active `monica` / `Monica` / `MONICA` identifiers to `gorgon` / `Gorgon` / `GORGON`.
- Keep all cross-language seams (Rust ↔ Python ↔ Swift ↔ CI) synchronized in lockstep so every verification gate passes on Linux, macOS, and Windows.
- Preserve frozen pre-retirement golden fixtures and historical records byte-for-byte.

**Non-Goals:**
- Supporting dual/fallback `MONICA_*` environment variable aliases or compatibility shims (clean cutover; no deprecated dead code).
- Re-recording `swift/engine/Fixtures/` or `harness/crates/gorgon-tok/fixtures/golden-checksums.json`.
- Editing historical `openspec/changes/archive/`, dated `docs/reviews/2026-09-23-*.md`, or historical `results/*.json`.

## Cross-Subsystem Dependency Map

```mermaid
flowchart TD
    Rust["Rust harness/ (gorgon-tools, gorgon-client, gorgon-agent, gorgon-cli, gorgon-tok)"]
    Swift["Swift swift/engine/ (GorgonEngine, GorgonModel, gorgon-parity/generate/bench/train)"]
    Python["Python (pyproject.toml=gorgon, src/, scripts/, tests/, GORGON_* env vars)"]
    CI["CI & Build (.github/workflows/, Makefile, Taskfile.yml)"]
    Docs["Active Docs & Specs (README.md, AGENTS.md, docs/, openspec/specs/)"]
    Frozen["Preserved Untouched (parity-corpus.jsonl + golden-checksums.json, archive/, reviews/, results/)"]

    Swift -->|"invokes gorgon-tokenize & reads GORGON_TOKENIZE"| Rust
    Python -->|"invokes gorgon-tokenize & checks parity fixtures"| Rust
    Python -->|"exports fixtures & validates GorgonEngine checkpoints"| Swift
    CI -->|"runs cargo, xcodebuild GorgonEngine-Package, pytest"| Rust
    CI --> Swift
    CI --> Python
    Docs -->|"documents canonical commands & env vars"| CI
    Rust -.->|"hashes unchanged golden input"| Frozen
```

## Decisions

### Decision 1: Clean Cutover Without Dual `MONICA_*` Compatibility Shims
- **Choice:** Rename all 11 environment variables/prefixes directly (`MONICA_*` → `GORGON_*`) without keeping fallback reads of `MONICA_*`.
- **Rationale:** Gorgon has no external released binary or third-party consumers depending on `MONICA_*` env vars. Keeping dual env-var branches adds dead code, complicates tests, and leaves `MONICA_*` references scattered across active code.
- **Alternatives Considered:** Reading `GORGON_*` with fallback to `MONICA_*` — rejected to keep the codebase clean and satisfy a strict zero-legacy-identifier grep check.

### Decision 2: Preserve `parity-corpus.jsonl` Line 16 and `golden-checksums.json` Byte-for-Byte
- **Choice:** Do NOT edit `harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl` (line 16: `{"text": "{\"name\": \"monica\", \"version\": \"1.0.0\", \"private\": true}"}`) or `harness/crates/gorgon-tok/fixtures/golden-checksums.json`.
- **Rationale:** `golden-checksums.json` stores the frozen SHA-256 digests captured from the now-retired Swift `MonicaTokenizer` before deletion. Neither `tokenizer.json` nor `manifest.json` emitted by `gorgon-tokenize` embeds the binary/crate name, so `gorgon-tok` continues to match the frozen digests bit-for-bit only if `parity-corpus.jsonl` stays untouched. Regenerating `golden-checksums.json` from Rust would turn a cross-implementation pre-retirement oracle into a self-referential tautology.
- **Alternatives Considered:** Editing `parity-corpus.jsonl` line 16 to `"gorgon"` and regenerating `golden-checksums.json` — rejected because the Swift oracle was retired in `#468` and cannot be re-run.

### Decision 3: Rename Mapping Table (Exact Paths & Identifiers)

| Subsystem | Legacy Identifier / Path | New Identifier / Path |
|---|---|---|
| Rust crates | `harness/crates/monica-{tools,client,agent,cli,tok}` | `harness/crates/gorgon-{tools,client,agent,cli,tok}` |
| Rust binaries | `monica`, `monica-tokenize` (`src/bin/monica-tokenize.rs`) | `gorgon`, `gorgon-tokenize` (`src/bin/gorgon-tokenize.rs`) |
| Rust defaults | `monica-local`, `"You are Monica..."`, `"Monica interactive REPL..."` | `gorgon-local`, `"You are Gorgon..."`, `"Gorgon interactive REPL..."` |
| Swift package/lib | `MonicaEngine`, `Sources/MonicaEngine/MonicaModel.swift`, `MonicaModel` | `GorgonEngine`, `Sources/GorgonEngine/GorgonModel.swift`, `GorgonModel` |
| Swift executables | `monica-parity`, `monica-generate`, `monica-bench`, `monica-train` | `gorgon-parity`, `gorgon-generate`, `gorgon-bench`, `gorgon-train` |
| Swift Xcode scheme | `MonicaEngine-Package` | `GorgonEngine-Package` |
| Python package | `pyproject.toml`: `name = "monica-mamba-poc"` | `name = "gorgon"` |
| Env vars (Python/Swift/CI) | `MONICA_REQUIRE_BOTH_BACKENDS`, `MONICA_DISABLE_METAL_FAST`, `MONICA_ENABLE_FLA`, `MONICA_TOKENIZE`, `MONICA_PARITY_TOLERANCES`, `MONICA_SANDBOX_BACKEND`, `MONICA_EXTERNAL_LIVE`, `MONICA_NEEDLE_`, `MONICA_ENGINE_CPU`, `MONICA_ENGINE_FIXTURES`, `MONICA_TRAIN_BIN`, `MONICA_GENERATE_BIN`, `MONICA_BENCH_BIN` | `GORGON_REQUIRE_BOTH_BACKENDS`, `GORGON_DISABLE_METAL_FAST`, `GORGON_ENABLE_FLA`, `GORGON_TOKENIZE`, `GORGON_PARITY_TOLERANCES`, `GORGON_SANDBOX_BACKEND`, `GORGON_EXTERNAL_LIVE`, `GORGON_NEEDLE_`, `GORGON_ENGINE_CPU`, `GORGON_ENGINE_FIXTURES`, `GORGON_TRAIN_BIN`, `GORGON_GENERATE_BIN`, `GORGON_BENCH_BIN` |
| Python helpers/defaults | `find_monica_tokenize`, `_MonicaLM`, `monica-ts-server-direct`, `monica_sb_`, `monica-cloud-pod/1.0`, `monica-cuda-poc`, `monica-training`, `~/monica-data`, `AWS_PROFILE=monica-swh` | `find_gorgon_tokenize`, `_GorgonLM`, `gorgon-ts-server-direct`, `gorgon_sb_`, `gorgon-cloud-pod/1.0`, `gorgon-cuda-poc`, `gorgon-training`, `~/gorgon-data`, `AWS_PROFILE=gorgon-swh` |
| Repo URLs (active docs) | `https://github.com/travisgalloway/monica` | `https://github.com/travisgalloway/gorgon` |

### Decision 4: Historical Records Boundary
- **Choice:** Leave `openspec/changes/archive/`, `docs/reviews/2026-09-23-*.md`, and `results/*.json` untouched. Update all active `docs/` (including `docs/design/`, `docs/runbooks/`, `docs/reserve/`, `docs/upstream/mlx-buffer-reuse-report.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/benchmarks.md`, `docs/usage.md`, `docs/roadmap.md`, `docs/infrastructure.md`, `docs/local-development.md`, `docs/parked-findings.md`), `eval_sets/*/README.md`, `README.md`, `AGENTS.md`, and active `openspec/specs/`.
- **Rationale:** Archived changes, dated review snapshots, and past benchmark JSON logs are immutable historical evidence; active docs and specs are living contracts.

## Risks / Trade-offs

- **[Risk] Stale `harness/Cargo.lock` or `CARGO_BIN_EXE_*` env vars after crate rename** → **Mitigation:** Run `cargo test --workspace` (which refreshes `Cargo.lock`) and verify `git diff harness/Cargo.lock` contains zero `monica-*` entries.
- **[Risk] CI workflow contract tests (`test_workflow_triggers.py`, `test_ci_backend_matrix.py`, `test_ci_macos_budget.py`) break if workflow env vars and test constants drift** → **Mitigation:** Update `.github/workflows/*.yml` and CI contract tests in the same slice and run all three pytest files immediately.
- **[Risk] Case-insensitive or substring false replacements corrupting unrelated tokens** → **Mitigation:** Apply targeted per-subsystem edits (no blind global `sed`) and verify with `git grep -in "monica"` against the explicit allowlist at the end.
- **[Risk] Cross-platform Rust binary resolution on Windows (`gorgon-tokenize.exe`)** → **Mitigation:** Preserve `.exe` suffix logic on `os.name == "nt"` in Python callers (`scripts/build_corpus.py`, `scripts/vocab_sweep.py`, `tests/test_swift_parquet.py`, `tests/test_swift_fim.py`, `tests/test_repo_packing.py`) and verify Rust workspace builds/tests on all 3 OSes in `.github/workflows/ci.yml`.
