# Design

## Context

See `proposal.md` for motivation and scope (`#572`, building on `#569`, `#488`, `#498`, `#571`).

Current state in the repository:
- `src/data/rlvr_sources.py` already implements clean-license Docker-only loaders (`load_swe_rebench_v2_tasks`, `load_multi_swe_rl_tasks`, `load_swe_gym_tasks`, `load_swe_smith_tasks`, `load_commit0_tasks`, `load_ultraterminal_tasks`) with `assert_dataset_allowed()`, `is_permissive_spdx()`, `strict_reject_trajectories`, and `procedural_only`.
- `src/data/dedup.py` provides `Decontaminator` (13-gram + 7-gram + `DEFAULT_CANARY_STRINGS` for `skills-bench-canary`, `scaleai/mcp-atlas`, `mcp-universe`, `firecrawl/scrape-content-dataset-v1`).
- `src/data/posttrain_delta.py` establishes the canonical pattern for atomic payload-before-manifest R2/local publication (`_publish_staged_tree`, `r2_sync.upload_dir`, `r2_sync.sha256_file`), manifest validation, and `--verify` / `--verify-only` CLI flows.
- `src/runtime/sandbox.py` provides `ContainerSandbox`, `SandboxConfig`, disjoint `:ro` `/tests` mount validation (`#488`), and `create_sandbox`.
- `scripts/cloud_pod.py` provides `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)` and `build_sft_dpo_delta_569_offload_command`.
- All modules above `src/model/interface.py` must remain strictly free of `mlx`, `torch`, `bitsandbytes`, `fla`, and `triton` (and `src/runtime/*` must also remain free of `src.lsp`), enforced by `tests/test_import_guard.py`.

## Goals / Non-Goals

**Goals:**
- Deliver an end-to-end portable builder (`src/data/rlvr_569.py`) that materializes normalized RLVR prompt sets for `0.1.0-569`, enforces strict SPDX/procedural/zero-trajectory hygiene, decontaminates against all five Stage 6 held-out eval benchmark families, integrates sandbox pre-flight quarantine filtering, and publishes atomically to `s3://gorgon-training/data/rlvr/0.1.0-569/` (or local/`memory://` URIs).
- Deliver a portable stratified sandbox verifier pre-flight & quarantine engine (`src/runtime/sandbox_preflight.py`) layered directly on `ContainerSandbox` (`src/runtime/sandbox.py`) that checks Docker/Podman image availability, verifies `#488` `:ro` `/tests` tamper resistance, detects brittle/flaky test harnesses across repeated runs, and emits `quarantine.jsonl` + `preflight_report.json`.
- Provide a post-publish verifier (`verify_rlvr_569_uri`) and RunPod self-terminating offload command (`scripts/cloud_pod.py::build_rlvr_569_offload_command`).
- Keep all unit and integration tests 100% hermetic and offline using injectable container runners and `memory://` fsspec storage, while supporting real Docker/Podman and R2 execution via CLI flags.

**Non-Goals:**
- Changing GSPO RLVR training loops (`scripts/rlvr.py`, `src/train/grpo.py`) or adding new hardware backend code.
- Requiring a live Docker daemon or live R2/HF credentials in CI tests.

## Architecture & Data Flow

```mermaid
flowchart TD
    A["RLVR Loaders (src/data/rlvr_sources.py)"] -->|"strict_reject_trajectories=True, procedural_only=True, is_permissive_spdx()"| B["Normalize & Deduplicate (src/data/rlvr_569.py)"]
    B --> C["Stage 6 Eval Decontaminator (instance ID + owner/repo + canary/n-gram)"]
    C --> D["Stratified Sampler by (source, language) (src/runtime/sandbox_preflight.py)"]
    D --> E["Image Inspect Probe (docker/podman image inspect)"]
    E --> F["Read-Only /tests Probe (#488 ContainerSandbox :ro check)"]
    F --> G["Repeated Verifier Health Runs (repeat_runs >= 2, --network none)"]
    G --> H["Quarantine Classifier (healthy | image_missing | ro_mount_violation | harness_timeout | harness_crash | flaky_nondeterministic)"]
    H -->|"Quarantined IDs"| Q["quarantine.jsonl + preflight_report.json"]
    C -->|"Filter out quarantined IDs"| S["sources/<source>.jsonl"]
    S --> P["Atomic Publisher (payloads first, manifest.json strictly last)"]
    Q --> P
    P --> R["s3://gorgon-training/data/rlvr/0.1.0-569/ (or local / memory://)"]
    R --> V["verify_rlvr_569_uri() (SHA-256, schema, SPDX, zero-overlap, zero-quarantine)"]
```

## Decisions

### 1. Module Split: `src/data/rlvr_569.py` + `src/runtime/sandbox_preflight.py`
- **Choice**: Split data materialization/decontamination/publication (`src/data/rlvr_569.py`) from container pre-flight execution (`src/runtime/sandbox_preflight.py`).
- **Rationale**: Mirrors the repo's existing separation between `src/data/posttrain_delta.py` (data materialization + atomic R2 publishing) and `src/runtime/sandbox.py` (Docker/Podman container lifecycle). Keeping pre-flight inside `src/runtime/` automatically subjects it to `tests/test_import_guard.py::LSP_ISOLATED_MODULES` in addition to `PORTABLE_MODULES`.
- **Alternative considered**: Putting everything inside `scripts/build_rlvr_prompts.py`. Rejected because `scripts/build_rlvr_prompts.py` is specifically for `#230`'s checked-in TS error-injection train/val split and is not import-guarded under `src/`.

### 2. Artifact Layout Under `s3://gorgon-training/data/rlvr/0.1.0-569/`
```text
s3://gorgon-training/data/rlvr/0.1.0-569/
├── sources/
│   ├── swe_rebench_v2.jsonl
│   ├── multi_swe_rl.jsonl
│   ├── swe_gym_env.jsonl
│   ├── swe_smith_env.jsonl
│   ├── commit0.jsonl
│   └── ultraterminal.jsonl
├── quarantine.jsonl
├── preflight_report.json
└── manifest.json          # uploaded strictly last (atomic commit marker)
```
- **Choice**: Per-source JSONLs under `sources/<source>.jsonl`, plus `quarantine.jsonl`, `preflight_report.json`, and root `manifest.json`.
- **Rationale**: Allows Stage 4 RLVR (`scripts/rlvr.py`) to mix/weight individual sources independently while keeping one atomic `manifest.json` with SHA-256 digests and counts by source, language, and SPDX license. `r2_sync.upload_dir` already uploads `manifest.json` strictly last via `_POINTER_FILENAMES`.
- **Language normalization**: Each emitted record carries a normalized lowercase `language` field (`typescript`, `rust`, `python`, `bash`, `go`, `java`, `c`, `cpp`, etc.). Sources without explicit upstream `language` default canonically (`swe_gym_env` → `"python"`, `commit0` → `"python"`, `ultraterminal` → `"bash"`, `swe_smith_env` → configured `lang` suffix or `"python"`).

### 3. Multi-Layer Cross-Benchmark Decontamination (`EvalDecontaminationIndex`)
- **Choice**: Support all five Stage 6 held-out benchmark families explicitly as named entries in `STAGE6_EVAL_BENCHMARKS`:
  - `multi_swe_bench` (`ByteDance-Seed/Multi-SWE-bench`)
  - `swe_bench_verified_lite` (`SWE-bench Verified/Lite`)
  - `skillsbench` (`benchflow/skillsbench`)
  - `mcp_atlas` (`ScaleAI/MCP-Atlas`)
  - `mcp_universe` (`Salesforce/MCP-Universe`)
- **Matching layers**:
  1. Normalized instance/task ID set (`re.sub(r"[\s_]+", "-", raw.strip().lower())`)
  2. Normalized repository set (`owner/repo` lowercased, stripping `.git` suffix)
  3. Text canary & n-gram `Decontaminator` (`DEFAULT_CANARY_STRINGS` plus benchmark-specific markers `"multi-swe-bench"`, `"swe-bench-verified"`, `"swe-bench-lite"`, `"skills-bench-canary"`, `"scaleai/mcp-atlas"`, `"mcp-universe"`, and optional held-out prompt n-grams loaded from `--eval-blocklist <json|jsonl>`).
- **Rationale**: Repo-only blocking would over-drop clean instances in shared permissive repos unless explicitly listed in a benchmark's repo blocklist, while instance-ID + repo-blocklist + canary/n-gram matching guarantees zero overlap across all five benchmarks and works both offline (built-in markers + fixture/blocklist JSON) and on RunPod (with full held-out benchmark blocklist files).

### 4. Stratified Pre-Flight Sampling, `:ro` Probe, and Quarantine Policy
- **Choice**:
  - **Stratified sampling**: Group tasks by `(source, language)` (explicitly prioritizing strata across `typescript`, `rust`, `python`, `bash` and all other present languages), rank deterministically via `sha256(f"{seed}:{task_id}")`, and take up to `sample_per_stratum` tasks per bucket.
  - **Image availability**: Run `[engine, "image", "inspect", image]` (optional `pull_missing=True` attempts `[engine, "pull", image]` once before classifying `image_missing`). Cache per-image inspection results within a pre-flight run to avoid redundant engine calls.
  - **Read-only `/tests` mount probe (`#488`)**: Using `ContainerSandbox(image=..., engine=..., workspace_dir=tmp_ws, test_harness_dir=tmp_tests, container_workdir="/workspace", container_test_dir="/tests", network="none", cap_drop=["ALL"])`, execute a single shell probe that:
    1. Confirms `/tests/.gorgon_ro_sentinel` is readable,
    2. Confirms writing `/tests/.gorgon_write_probe` fails (non-zero exit), and
    3. Confirms writing `/workspace/.gorgon_ws_probe` succeeds.
    Cache per-image `:ro` probe results; failure quarantines tasks on that image as `ro_mount_violation`.
  - **Baseline verifier health & flake check**: Run `test_cmd` (or a safe baseline probe when `test_cmd` is provided; missing `docker_image` or `test_cmd` classifies as `missing_spec`) `repeat_runs` times (default `2`) inside `ContainerSandbox` with `timeout_s`, `cpu_limit`, `memory_limit`, `pids_limit`, `network="none"`, `cap_drop=["ALL"]`.
    - Any timeout → `harness_timeout`
    - Transport/container runtime error (`exit_code < 0` or container startup error) → `harness_crash`
    - Divergent exit codes across `repeat_runs` (e.g. run 1 passes/fails differently from run 2) → `flaky_nondeterministic`
    - Deterministic exit across `repeat_runs` (consistent baseline result, whether clean pass or expected pre-patch fail-to-pass failure without infrastructure crash) → `healthy` (configurable `require_zero_exit: bool = False` because unpatched SWE tasks legitimately exit non-zero on fail-to-pass tests, whereas infrastructure crashes/timeouts/flakiness indicate broken harnesses).
- **Injectable runner seam**: `SandboxPreflightRunner` accepts optional `image_inspector` and `sandbox_factory` callables so unit/integration tests remain 100% hermetic without calling real `docker`/`podman`.

### 5. CLI Flags & RunPod Offload Integration
- `python -m src.data.rlvr_569`:
  - `--sources` (default: `swe_rebench_v2 multi_swe_rl swe_gym_env swe_smith_env commit0 ultraterminal`)
  - `--swe-smith-langs` (default: `python typescript rust`)
  - `--out` (default: `s3://gorgon-training/data/rlvr/0.1.0-569`)
  - `--max-per-source` (optional int cap)
  - `--eval-blocklist` (optional path to JSON/JSONL held-out Stage 6 eval IDs/repos/texts)
  - `--preflight-engine` (`docker` | `podman` | `auto`, default `auto`)
  - `--preflight-sample-per-stratum` (default `5`)
  - `--preflight-repeats` (default `2`)
  - `--preflight-timeout-s` (default `60.0`)
  - `--pull-missing-images` (flag, default `False`)
  - `--skip-preflight` (flag for offline prompt-only materialization; recorded explicitly in `manifest.json` as `preflight.executed = False`)
  - `--verify` / `--verify-only`
- `scripts/cloud_pod.py::build_rlvr_569_offload_command(...)`:
  - Composes `python3 -m src.data.rlvr_569` with `--out`, `--sources`, `--swe-smith-langs`, `--preflight-engine`, `--preflight-sample-per-stratum`, `--preflight-repeats`, and `--verify`, wrapped via `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)`.

## Risks / Trade-offs

- **[Risk] Unpatched SWE tasks naturally fail their baseline `test_cmd` (non-zero exit code) before a model patch is applied** → Mitigation: Classify baseline runs as `healthy` when the harness executes deterministically without timeout, container crash, or exit-code divergence across `repeat_runs`; reserve `harness_timeout`, `harness_crash` (exit code `< 0` or engine error), and `flaky_nondeterministic` (inconsistent exit codes across repeats) for quarantine, with an opt-in `require_zero_exit` flag for greenfield/baseline-pass suites.
- **[Risk] Real Docker/Podman images for all 6 sources are multi-GB and unavailable on macOS/CPU CI runners** → Mitigation: Keep unit/integration tests strictly hermetic via injectable `image_inspector` / `sandbox_factory` fakes and `memory://` fsspec; real Docker/Podman pre-flight runs on the Linux/RunPod host via `build_rlvr_569_offload_command`.
- **[Risk] `SWE-smith` multilingual splits (`SWE-smith-{lang}`) could accidentally load `SWE-smith-trajectories` or LLM-synthesized bugs** → Mitigation: Always invoke `load_swe_smith_tasks(..., lang=lang, procedural_only=True, strict_reject_trajectories=True)`, which enforces `assert_dataset_allowed()` and rejects trajectory suffixes/keys.
- **[Risk] Partial R2 upload leaves inconsistent `manifest.json`** → Mitigation: Stage all files in a `TemporaryDirectory` and publish via `r2_sync.upload_dir` (payloads first, `manifest.json` strictly last) or atomic `os.replace` for local paths.
