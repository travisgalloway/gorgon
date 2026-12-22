# Tasks

## 1. Design Docs & Roadmap Alignment

- [x] 1.1 Update `docs/roadmap.md` to add Wave 0 pre-flight gate, reverse Stage 4 order (`SFT -> lightweight DPO -> 3-tier staged GSPO/R3/AZR/SDPO RLVR`), add the `W8A16` trunk / `W4A16` experts quantization fallback, and calibrate the `0.1.0` Candle Metal throughput target (`>= 80-120 tok/s` baseline, `>= 250 tok/s` stretch); verify via `git diff docs/roadmap.md`.
- [x] 1.2 Update `docs/design/11-post-training.md`, `docs/design/26-local-candle-serving-harness.md`, and `docs/design/27-capacity-and-small-model-scaling.md` to align with SemVer `0.1.0`, the Candle-only harness, reversed Stage 4 order + 3-tier RLVR curriculum, `0.1.0` config flag freeze, `W8A16` trunk / `W4A16` experts fallback, and calibrated Candle Metal throughput targets; verify via `git diff docs/design/`.

## 2. GitHub Backlog Issue Alignment

- [x] 2.1 Create the Wave 0 P0 pre-flight GitHub issue (in-pod self-termination, `--only-sources` + R2 delta manifest merge, `0.1.0` config flag freeze, synthetic `train -> quantize -> gorgon-serve -> gorgon` E2E seam smoke test) and verify via `gh issue view`.
- [x] 2.2 Update `#570`, `#573`, `#574`, `#438`, and `#437` to align dependencies, early-mix WSD guidance, reversed Stage 4 order + 3-tier RLVR curriculum, `W8A16`-trunk/`W4A16`-experts fallback, and calibrated Candle Metal throughput targets; verify via `gh issue list --state open`.
