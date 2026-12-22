# Proposal

## Why

A 2025–2026 literature audit and end-to-end codebase validation against Gorgon `0.1.0`'s design and open backlog surfaced four high-impact misalignments that must be corrected before spending cloud GPU budget:
1. Stage 4 post-training currently schedules offline DPO *after* RLVR (`SFT → RLVR → DPO`), which 2025–2026 reasoning/coding literature shows degrades coding `pass@1`.
2. Four pre-cloud operational/technical gaps lack a dedicated Wave 0 pre-flight issue: in-pod self-termination (`scripts/cloud_pod.py`), incremental `--only-sources` + R2 delta manifest merging (`#570`), explicit `0.1.0` config flag freeze (avoiding stacking four unablated `v2+` flags simultaneously on a `65B`-token run), and a $0 synthetic `train → quantize → gorgon-serve → gorgon` E2E seam smoke test.
3. Stage 6 quantization (`#438`) lacks a `W8A16` trunk / `W4A16` routed-experts fallback for sub-3B Mamba-2 4-bit sensitivity, and `#437` / `docs/design/26` carry an aggressive `>= 250 tok/s` Candle Metal baseline target.
4. Remaining `"Gorgon v2"` / legacy `swift/engine/` wording in design docs needs alignment to SemVer **`0.1.0`** and the **Rust/Candle** harness (`gorgon-serve` + `gorgon`).

## What Changes

- **Design Docs & Roadmap (`docs/roadmap.md`, `docs/design/11-post-training.md`, `docs/design/26-local-candle-serving-harness.md`, `docs/design/27-capacity-and-small-model-scaling.md`, `docs/design/README.md`, `CHANGELOG.md`, `AGENTS.md`, `openspec/config.yaml`):**
  - Reverse Stage 4 post-training sequence to **`SFT → lightweight DPO (tone/abstention) → 3-tier staged GSPO + R3 + AZR/SDPO RLVR`** (forbidding offline DPO after RLVR).
  - Document the 3-tier RLVR difficulty curriculum (`unit-test/AZR` → `procedural SWE-smith/UltraTerminal` → `multi-file Docker repos`), the `0.1.0` flag-freeze discipline (proven baseline + at most 1–2 empirically verified low-risk flags), the `W8A16` trunk / `W4A16` routed-experts quantization fallback, and realistic `0.1.0` Candle Metal throughput targets (`>= 80–120 tok/s` baseline, `>= 250 tok/s` stretch).
  - Align all remaining `"Gorgon v2"` / `1.0.0` / `swift/engine/` references to SemVer `0.1.0` and the Rust/Candle harness (`gorgon-serve` + `gorgon`).
- **GitHub Backlog Issues:**
  - **Create Wave 0 Pre-Flight issue** covering in-pod self-termination, `--only-sources` + R2 delta manifest merge, `0.1.0` config flag freeze, and synthetic `train → quantize → gorgon-serve → gorgon` E2E smoke test.
  - **Update `#570`, `#573`, `#574`, `#438`, and `#437`** to reflect Wave 0 dependencies, WSD early-mixing guidance (`CommitPackFT` in Stage 2+3), reversed Stage 4 order + 3-tier RLVR curriculum, `W8A16`-trunk/`W4A16`-experts quantization fallback, and calibrated Candle Metal throughput targets.

### Explicit Scope, Non-Goals, and Issues

- **Scope:** Design documentation, roadmap, versioning policy docs, and GitHub backlog issue creation/updates (`skip_specs: true` — zero source code or spec-level behavioral changes).
- **Non-Goals:** No Python or Rust source code edits in this change (Wave 0 code implementation will be tracked by the newly created Wave 0 GitHub issue).
- **Affected Issues:** New Wave 0 issue + updates to `#570`, `#573`, `#574`, `#438`, `#437`.

## Capabilities

### New Capabilities
<!-- None (docs and backlog alignment only; skip_specs: true). -->

### Modified Capabilities
<!-- None (docs and backlog alignment only; skip_specs: true). -->

## Impact

- **Docs:** `docs/roadmap.md`, `docs/design/11-post-training.md`, `docs/design/26-local-candle-serving-harness.md`, `docs/design/27-capacity-and-small-model-scaling.md`, `docs/design/README.md`, `CHANGELOG.md`, `AGENTS.md`, `openspec/config.yaml`.
- **GitHub Backlog:** 1 new Wave 0 issue, 5 updated issues (`#570`, `#573`, `#574`, `#438`, `#437`), 0 issues deleted (all 14 existing open issues remain active and non-overlapping).
