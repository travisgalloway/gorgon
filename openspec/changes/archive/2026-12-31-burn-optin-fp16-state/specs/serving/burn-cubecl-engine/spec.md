## ADDED Requirements

### Requirement: Opt-In FP16 GPU Recurrent and KV Cache State
`BurnGorgonEngine` on Metal or CUDA SHALL accept `WeightPrecision` (`--dtype f16|f32`) and store GPU-resident Mamba-2 `ssm_state` and GQA KV caches in `half::f16` when `dtype == F16` (while executing recurrence and online-softmax math in `f32` and keeping portable `StateSnapshot` values in `f32`) and in `f32` when `dtype == F32`.

#### Scenario: FP16 GPU state preserves greedy token equivalence and ReplaySSM rollback
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `WeightPrecision::F16`, runs prefill, incremental greedy decode, `verify_block` + partial `commit_verify_block`, and `snapshot`/`restore`
- **THEN** all outputs remain finite, ReplaySSM rollback and snapshot restore preserve state integrity, and greedy decoded tokens match `WeightPrecision::F32` on well-conditioned prompts

#### Scenario: FP32 mode retains strict 1e-4 parity
- **WHEN** `BurnGorgonEngine` runs with `WeightPrecision::F32` (including `--parity-fixture` and `tests/test_gorgon_serve_parity.py`)
- **THEN** `ssm_state` and KV caches remain in `f32` and match Candle and Python `fp32` references within `1e-4` relative tolerance
