# Proposal

## Why

Empirical Stage 4.3 RLVR profiling on `1× NVIDIA H100 NVL (94GB)` (`#574`, `#645`) showed `~132–146s/step` at `group_size=4, max_new_tokens=512` even though decoupled CPU verifiers took only `0.8%` of wall time. Alongside `gorgon-serve`'s MoE/precision speedup (completed in `gorgon-serve-fast-moe-quant`), each RLVR step still paid a full `20.4 GB` FP32 `safetensors` write + `/v1/admin/sleep` + `/v1/admin/wake` reload cycle per prompt, with no per-phase wall-time breakdown telemetry to quantify decode vs. export vs. reload vs. policy-update cost.

## What Changes

- **Amortized `M`-prompt rollouts per weight sync (`scripts/rlvr.py`):** Add `--rollout-prompts-per-sync M` (default `1`) so the trainer generates `M` prompt groups from `gorgon-serve` before sleeping (when `--rollout-colocated-sleep` is active), verifies all `M` groups in parallel across `--verifier-workers`, applies `M` GSPO/TIS policy updates, and performs a single weight export/reload at wave completion (`8–16×` reduction in weight-sync overhead).
- **Half-precision weight sync & reload cadence (`src/train/rollout_client.py`, `scripts/rlvr.py`):**
  - Add `--rollout-sync-dtype <fp32|bf16|fp16>` (default `fp32`) using pure-portable NumPy + `safetensors` serialization (zero `torch`/`mlx` imports, cutting sync payload from `20.4 GB` to `10.2 GB`).
  - Add `--reload-every N` (default `1`) to amortize weight reloads across `N` policy updates (paired with TIS off-policy weighting).
- **Per-phase wall-time breakdown telemetry (`src/train/rollout_client.py`, `scripts/rlvr.py`):** Record `rollout_decode_s`, `sleep_s`, `verifier_wait_s`, `policy_update_s`, `weight_export_s`, and `weight_reload_s` per step and aggregate totals in `telemetry.json`.

## Scope & Non-Goals

- **Issues addressed:** `#645` (items 1, 2, 4, 6 and wall-time breakdown telemetry acceptance criterion; items 3 & 5 were delivered in `gorgon-serve-fast-moe-quant`).
- **Non-goals:** Multi-node RDMA weight broadcast; building/publishing custom PyPI `mamba-ssm`/`causal-conv1d` binary wheels (documented in cloud runbook).

## Capabilities

### New Capabilities
- None.

### Modified Capabilities
- `serving/rlvr-rollout-offload`: Add amortized `M`-prompt rollout waves, `--reload-every N` sync cadence, portable `fp32`/`bf16`/`fp16` weight sync export, and per-phase wall-time breakdown telemetry.

## Impact

- Affected Python modules: `src/train/rollout_client.py`, `scripts/rlvr.py`, `tests/test_rlvr_rollout_offload.py` (or existing rollout client tests).
- Preserves strict portable seam (`tests/test_import_guard.py`).
