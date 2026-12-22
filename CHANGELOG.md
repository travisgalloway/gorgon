# Changelog

All notable changes to Gorgon are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
- **`0.1.0`** marks the first hardware-verified, end-to-end trained and post-trained (SFT + RLVR + DPO) Gorgon release served through the Rust/Candle harness (`gorgon-serve` + `gorgon`).
- Subsequent pre-1.0 releases follow **`0.y.z`**: increment `MINOR` (`0.2.0`, `0.3.0`, ...) for milestone/architecture/API changes, and `PATCH` (`0.1.1`, ...) for bug fixes and doc/tooling updates.

Python (`pyproject.toml`, `src/__init__.py`) and Rust (`harness/Cargo.toml`) versions are kept in lockstep.

## [0.1.0] - Unreleased

### Added
- Pure-Rust Candle local inference server (`harness/crates/gorgon-serve`, `#552`) implementing the Gorgon `0.1.0` architecture (Mamba-2, optional GDN-2, Gated GQA with RoPE/QK-Norm/output gate, SwiGLU/Latent MoE, Engram with SplitMix64 + safe per-row INT8 tables, optional Block AttnRes, W4A16 group-affine linears, and Soft-MTP heads), turn-boundary LRU prefix state cache, ReplaySSM speculative decoding (`SuffixDecoding` → `Soft-MTP` + `MoE-Spec` + dynamic `K` backoff), Tier 1 token-quantum multi-session interleaving, and multi-protocol `axum` HTTP/SSE adapters (Google GenAI `v1beta`, Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, `/v1/models`, `/healthz`) with zero `unsafe` code and Python↔Rust fp32 `<= 1e-4` rel parity (`tests/test_gorgon_serve_parity.py`).
- Design specification for the headless Candle local model server (`gorgon-serve`, `docs/design/26-local-candle-serving-harness.md`) supporting Google GenAI (Antigravity/Gemini CLI first), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching.
- Capacity & low-parameter scaling plan (`docs/design/27-capacity-and-small-model-scaling.md`) integrating Stage 2 ablation gates (`Block AttnRes`, `Engram 6% → ~20%` INT8/host-RAM prefetch, `Stable LatentMoE`, `Rho-1`/`ESLM`) and Stage 4/6 multipliers (`AZR`/`SDPO` clean-license self-play, `S*` execution-grounded selection, aligned 2-bit cold experts, `REAP` pruning).
- Unified Semantic Versioning baseline (`0.1.0`) across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.
