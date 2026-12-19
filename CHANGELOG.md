# Changelog

All notable changes to Gorgon are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
- **`0.y.z`** during pre-1.0 development: increment `MINOR` (`0.2.0`, `0.3.0`, ...) for milestone/architecture/API changes, and `PATCH` (`0.1.1`, ...) for bug fixes and doc/tooling updates.
- **`1.0.0`** marks the first hardware-verified, end-to-end trained Gorgon v2 release.

Python (`pyproject.toml`, `src/__init__.py`) and Rust (`harness/Cargo.toml`) versions are kept in lockstep.

## [0.1.0] - Unreleased

### Added
- Design specification for the headless Candle local model server (`gorgon-serve`, `docs/design/26-local-candle-serving-harness.md`) supporting Google GenAI (Antigravity/Gemini CLI first), Anthropic Messages (Claude Code), and OpenAI Chat Completions with turn-boundary SSM/KV prefix caching.
- Capacity & low-parameter scaling plan (`docs/design/27-capacity-and-small-model-scaling.md`) integrating Stage 2 ablation gates (`Block AttnRes`, `Engram 6% → ~20%` INT8/host-RAM prefetch, `Stable LatentMoE`, `Rho-1`/`ESLM`) and Stage 4/6 multipliers (`AZR`/`SDPO` clean-license self-play, `S*` execution-grounded selection, aligned 2-bit cold experts, `REAP` pruning).
- Unified Semantic Versioning baseline (`0.1.0`) across `pyproject.toml`, `src/__init__.py`, and `harness/Cargo.toml`.
