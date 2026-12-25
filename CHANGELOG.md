# Changelog

All notable changes to Gorgon are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
- **`0.1.0`** marks the first hardware-verified, end-to-end trained and post-trained (SFT + RLVR + DPO) Gorgon release served through the Rust/Candle harness (`gorgon-serve` + `gorgon`).
- Subsequent pre-1.0 releases follow **`0.y.z`**: increment `MINOR` (`0.2.0`, `0.3.0`, ...) for milestone/architecture/API changes, and `PATCH` (`0.1.1`, ...) for post-training/data refinements branched from the same frozen base (`0.1.0-base`), bug fixes, and doc/tooling updates.

Python (`pyproject.toml`, `src/__init__.py`) and Rust (`harness/Cargo.toml`) versions are kept in lockstep.

## [0.1.0] - Unreleased

### Added
- Frozen `0.1.0` lean `30B` WSD production config (`config/gorgon-0.1.0.yaml`, `use_block_attn_res: true`, `seq_len: 8192`, `fused_cross_entropy: true`, `torch_compile_regional: true`, `pre_decay_snapshot_tag: "0.1.0-stable-27B"`) and Wave 0 pre-cloud spot readiness (`#576`: `SIGTERM` flush, elastic shard cursor, ephemeral NVMe R2 streaming, `--only-sources` R2 delta merge, synthetic E2E Candle smoke test).
- Frozen `49,152`-vocab HF tokenizer (`#543`, `#545`), `62.93B`-token AST-FIM WSD corpus + `#570`–`#572` pretrain/SFT/DPO/RLVR clean-license deltas published to R2.
- Config-gated `0.1.0+` capacity/post-training foundations (`#547` `Block AttnRes`, `#548` `Stable LatentMoE`, `#549` `Rho-1`/`ESLM`, `#550` `Engram INT8`, `#551` clean-license `AZR`/`SDPO`, `#553` `S*` execution-grounded TTS + `MODEL-11` critic) and CUDA throughput Waves 1–4 (`_Fused3DExperts`, persistent Triton grouped-GEMM, Hopper FP8 `torch._scaled_grouped_mm`, op-level SAC).
- Pure-Rust Candle local inference server (`harness/crates/gorgon-serve`, `#552`) implementing the Gorgon `0.1.0` architecture (Mamba-2, optional GDN-2, Gated GQA with RoPE/QK-Norm/output gate, SwiGLU/Latent MoE, Engram with SplitMix64 + safe per-row INT8 tables, optional Block AttnRes, W4A16 group-affine linears, and Soft-MTP heads), turn-boundary LRU prefix state cache, ReplaySSM speculative decoding (`SuffixDecoding` → `Soft-MTP` + `MoE-Spec` + dynamic `K` backoff), Tier 1 token-quantum multi-session interleaving, and multi-protocol `axum` HTTP/SSE adapters (Google GenAI `v1beta`, Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, `/v1/models`, `/healthz`) with zero `unsafe` code and Python↔Rust fp32 `<= 1e-4` rel parity (`tests/test_gorgon_serve_parity.py`).
- Design specification for the headless Candle local model server (`gorgon-serve`, `docs/design/26-local-candle-serving-harness.md`) supporting Google GenAI (Antigravity/Gemini CLI first), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching.
- Capacity & low-parameter scaling plan (`docs/design/27-capacity-and-small-model-scaling.md`) integrating Stage 2 ablation gates (`Block AttnRes`, `Engram 6% → ~20%` INT8/host-RAM prefetch, `Stable LatentMoE`, `Rho-1`/`ESLM`) and Stage 4/6 multipliers (`AZR`/`SDPO` clean-license self-play, `S*` execution-grounded selection, aligned 2-bit cold experts, `REAP` pruning).
- Unified Semantic Versioning baseline (`0.1.0`) across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.
