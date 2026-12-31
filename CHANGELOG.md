# Changelog

All notable changes to Gorgon are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
- **`0.1.0`** marks the first hardware-verified, end-to-end trained and post-trained (SFT + RLVR + DPO) Gorgon release served through the Rust/Candle harness (`gorgon-serve` + `gorgon`).
- Subsequent pre-1.0 releases follow **`0.y.z`**: increment `MINOR` (`0.2.0`, `0.3.0`, ...) for milestone/architecture/API changes, and `PATCH` (`0.1.1`, ...) for bug fixes and doc/tooling updates.

Python (`pyproject.toml`, `src/__init__.py`) and Rust (`harness/Cargo.toml`) versions are kept in lockstep.

## [0.1.0] - 2026-12-30

### Added
- **End-to-end trained, post-trained, and quantized Gorgon `0.1.0` (`5.11B` total / `1.14B` active):**
  - Pretrained `0.1.0-base` (`30B` WSD tokens, `8k → 32k → 64k`) achieving `0.5272` 12-domain val BPB (`PPL 3.54`) and `100%` (`15/15`) exact `code_needle` retrieval across `8k–64k`.
  - Stage 4 post-training (`4.1 SFT → 4.2 pre-RLVR DPO → 4.3 3-tier RLVR`, zero post-RLVR DPO): `val_ppl 3.472 → 2.583`, DPO reward margin `+0.019 → +0.174`, `recall MRR = 0.9375`, `fim tok_acc = 80.30%`, `BFCL` `100%` schema-valid & abstention, `HumanEval-TS` `25.0%` (`5/20`) `pass@1`.
  - Stage 6 W4A16 + KV8 (`MambaQuant smooth_klt`) + INT8 Engram release bundle (`s3://gorgon-training/releases/0.1.0/`, **`3.137 GiB`**, `6.07×` compression, `0` sensitive-parameter violations, **`+1.21%` val BPB degradation** passing the `<= 2.0%` gate, `100%` `32k` `code_needle` parity, `91.67%` `64k` tok acc, `72.55%` external suite tok acc across RepoBench / CrossCodeEval / Real-FIM / SAFIM / McEval / LiveCodeBench).
- Pure-Rust Candle local inference server (`harness/crates/gorgon-serve`, `#552`) implementing the Gorgon `0.1.0` architecture (Mamba-2, optional GDN-2, Gated GQA with RoPE/QK-Norm/output gate, SwiGLU/Latent MoE, Engram with SplitMix64 + safe per-row INT8 tables, optional Block AttnRes, W4A16 group-affine linears, and Soft-MTP heads), turn-boundary LRU prefix state cache (`1.65×–1.83×` measured multi-turn speedup), ReplaySSM speculative decoding (`SuffixDecoding` → `Soft-MTP` + `MoE-Spec` + dynamic `K` backoff), Tier 1 token-quantum multi-session interleaving, and multi-protocol `axum` HTTP/SSE adapters (Google GenAI `v1beta`, Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, `/v1/models`, `/healthz`) verified on Apple Silicon Metal (`2.98 GiB` peak RSS) and Linux CUDA (`1.78 GiB` peak VRAM) with zero `unsafe` code, zero Python runtime dependency, and Python↔Rust fp32 `<= 1e-4` rel parity (`tests/test_gorgon_serve_parity.py`).
- Design specification for the headless Candle local model server (`gorgon-serve`, `docs/design/26-local-candle-serving-harness.md`) supporting Google GenAI (Antigravity/Gemini CLI first), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching.
- Capacity & low-parameter scaling plan (`docs/design/27-capacity-and-small-model-scaling.md`) integrating Stage 2 ablation gates (`Block AttnRes`, `Engram 6% → ~20%` INT8/host-RAM prefetch, `Stable LatentMoE`, `Rho-1`/`ESLM`) and Stage 4/6 multipliers (`AZR`/`SDPO` clean-license self-play, `S*` execution-grounded selection, aligned 2-bit cold experts, `REAP` pruning).
- Unified Semantic Versioning baseline (`0.1.0`) in lockstep across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.
