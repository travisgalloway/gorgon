# Design

## Context

See `proposal.md` for motivation and scope. This is a docs-only and GitHub backlog alignment change (`skip_specs: true`) translating findings from the 2025–2026 literature audit into Gorgon `0.1.0`'s design documents and open issue sequence.

```mermaid
flowchart LR
    W0["Wave 0 (Local Pre-Flight)<br/>In-pod self-terminate<br/>--only-sources R2 delta<br/>0.1.0 config freeze<br/>Synthetic E2E seam test"]
    W1["Wave 1 (Data Delta)<br/>#570, #571, #572"]
    W2["Wave 2 (CUDA Gate)<br/>#532"]
    W3["Wave 3 (Async RunPod)<br/>#573 Base -> #426/#446<br/>-> #574 SFT -> DPO -> 3-Tier RLVR"]
    W4["Wave 4 (Eval & Release 0.1.0)<br/>#426/#428/#446/#436<br/>-> #438/#437/#575 Candle gorgon-serve"]

    W0 --> W1 --> W2 --> W3 --> W4
```

## Goals / Non-Goals

**Goals:**
- Ensure every design doc (`docs/roadmap.md`, `docs/design/11`, `26`, `27`, `README.md`, `CHANGELOG.md`, `AGENTS.md`, `openspec/config.yaml`) and open GitHub issue agrees on SemVer `0.1.0`, the Rust/Candle harness (`gorgon-serve` + `gorgon`), Stage 4 `SFT → DPO → 3-tier RLVR` ordering, `0.1.0` config flag freeze, and Wave 0 pre-flight prerequisites.

**Non-Goals:**
- Implementing Wave 0 code changes (tracked cleanly by the new Wave 0 issue).

## Decisions

1. **Reverse Stage 4 Ordering (`SFT → lightweight DPO → 3-tier GSPO/R3/AZR/SDPO RLVR`):** Eliminates `pass@1` degradation from running offline Bradley-Terry DPO after verifiable-reward RLVR.
2. **Wave 0 Pre-Flight Issue:** Captures the 4 zero-GPU-cost prerequisites (in-pod self-termination, `--only-sources` + R2 delta manifest merge, `0.1.0` config flag freeze, synthetic `train → quantize → gorgon-serve → gorgon` E2E test) as a single P0 gate before `#570`/`#573`.
3. **Mixed-Precision Fallback & Calibrated Candle Metal Target:** Adds `W8A16` trunk / `W4A16` routed-experts fallback to `#438` and sets `#437`'s M1 Pro baseline target to `>= 80–120 tok/s` (stretch `>= 250 tok/s`).

## Risks / Trade-offs

- **[Risk] Staging `CommitPackFT` into both Stage 2 (`32k`) and Stage 3 (`64k`) adds a small delta pack step.** → **Mitigation:** Handled incrementally via Wave 0's `--only-sources` delta packer without re-packing prior `62.93B` shards.
