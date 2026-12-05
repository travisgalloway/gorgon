# engram-conditional-memory Specification

## Purpose

Provides an optional, config-gated conditional $N$-gram memory mechanism (`use_engram`) for Gorgon's hybrid SSM / Transformer MoE architecture, offloading static local code pattern lookup to deterministic hashed embedding tables while preserving the single hardware seam, `ModelInterface` recurrent state contracts, fp32 cross-backend numerical parity, and byte-identical behavior when disabled.

## Requirements

### Requirement: Config-gated Engram schema and zero-risk disabled default
The model configuration MUST expose `use_engram` (default `false`) along with `engram_layers`, `engram_orders`, `engram_n_heads`, `engram_head_dim`, `engram_table_size`, `engram_conv_width`, and `engram_lr_scale`. When `use_engram` is `false`, all `engram_*` fields MUST be ignored, zero Engram parameters MUST be allocated, parameter keys and counts MUST remain unchanged, and model outputs MUST be byte-identical to pre-Engram models. When `use_engram` is `true`, configuration validation MUST reject empty, unsorted, duplicate, or out-of-range `engram_layers`; empty or `< 2` `engram_orders`; non-positive `engram_n_heads`, `engram_head_dim`, `engram_table_size`, or `engram_lr_scale`; and `engram_conv_width` equal to `1` or negative.

#### Scenario: Disabled Engram leaves models byte-identical
- **WHEN** a model is instantiated with `use_engram: false` (the default)
- **THEN** no Engram parameters or state leaves exist, `parameter_breakdown()` omits `"engram"`, and `forward`, `prefill`, and `step` produce byte-identical outputs to a model without Engram fields

#### Scenario: Invalid enabled Engram configuration is rejected
- **WHEN** `use_engram: true` is configured with unsorted `engram_layers`, an out-of-range layer index, `engram_orders` containing `1`, or `engram_conv_width: 1`
- **THEN** configuration validation raises `ValueError` describing the invalid constraint

### Requirement: Deterministic uint64 multi-head prime hashing and boundary-safe N-gram extraction
Engram lookup MUST extract raw token-ID $N$-gram suffixes (without case-folding) for every configured order $n \in \text{engram\_orders}$ and compute table indices strictly in deterministic `uint64` arithmetic using fixed odd multipliers and modulo `engram_table_size`. Positions strictly prior to sequence start or strictly prior to the most recent document boundary (`seg_ids` transition or `reset_mask`) MUST be replaced with sentinel `0` before hashing.

#### Scenario: Identical uint64 hash indices across portable reference, MLX, and CUDA
- **WHEN** the same token sequence and document boundaries are hashed by the portable NumPy reference, MLX backend, and CUDA backend
- **THEN** all three produce bit-identical table indices for every `(batch, position, order, head)`

#### Scenario: Packed document boundaries prevent cross-document N-gram and conv leakage
- **WHEN** multiple documents are packed into one sequence with `seg_ids` (or reset boundaries) and evaluated with `forward(packed, seg_ids)`
- **THEN** each document's output logits match its standalone `forward(doc)` within fp32 tolerance (`rtol=1e-4, atol=1e-5`), with zero cross-document $N$-gram or conv leakage

### Requirement: Pre-block context-aware gating, causal conv fusion, and recurrent state parity
At every layer index in `engram_layers`, Engram MUST run prior to the layer's Mamba, Attention, or MoE block, computing context-aware RMSNorm dot-product gating $\alpha_t$, gated values $u_t = \alpha_t \odot v_t$, optional boundary-safe causal depthwise Conv1D + SiLU fusion when `engram_conv_width > 0`, and adding the residual to the incoming hidden state. Weights MUST initialize so Engram is an exact identity at step 0 (`w_v = 0` and `conv.bias = 0`). Recurrent inference state MUST carry model-level `engram_token_history` of shape `(B, max(engram_orders) - 1)` and per-Engram-layer `engram_conv_state`, preserving `forward == step`, `prefill == decode`, and `MLX == CUDA` fp32 parity (`rtol=1e-4, atol=1e-5`).

#### Scenario: Forward-step and prefill-decode fp32 parity with Engram enabled
- **WHEN** a model with `use_engram: true` (covering both `engram_conv_width > 0` and `engram_conv_width == 0`) runs `forward`, `prefill`, and token-by-token `step` in fp32
- **THEN** `forward` matches `step` logits, `prefill` matches `forward` logits, `prefill` state matches stepped state element-wise, and prefill-then-decode matches pure stepping within `rtol=1e-4, atol=1e-5`

#### Scenario: MLX-vs-CUDA fp32 parity and portable checkpoint round-trip
- **WHEN** identical portable weights (`safetensors`) for a `use_engram: true` model are loaded into both MLX and CUDA backends
- **THEN** `forward`, `forward(..., seg_ids)`, `prefill`, and `step` agree within fp32 tolerance (`rtol=1e-4, atol=1e-5`) and weights round-trip identically in both directions

### Requirement: Optimizer routing and FSDP2 sharding for Engram parameters
Sparse `engram_tables` MUST be excluded from Muon (`is_muon_param` returns `False`) and routed to AdamW with `weight_decay = 0.0` and learning rate scaled by `engram_lr_scale` (default `4.0`, within `3x–5x` base AdamW LR), while 2D Engram projections `w_k` and `w_v` MUST route to Muon (`is_muon_param` returns `True`). Distributed CUDA wrapping MUST shard `engram_blocks` cleanly under FSDP2.

#### Scenario: Hybrid Muon/AdamW parameter partition with Engram
- **WHEN** an optimizer is constructed for a `use_engram: true` model under `optimizer: muon` or `optimizer: adamw`
- **THEN** all `engram_tables` parameters are placed in an AdamW parameter group with `weight_decay == 0.0` and effective learning rate `lr * engram_lr_scale`, while `w_k.weight` and `w_v.weight` are routed to Muon when `optimizer == "muon"`

### Requirement: Small-rung code-small-dense ablation verification
A reproducible ablation harness MUST support matched-budget A/B comparison on `config/code-small-dense.yaml` (`use_engram: false` vs `use_engram: true`), reporting held-out code validation BPB, `src/eval/code_recall.py` recall metrics, and Apple Silicon batch-1 decode throughput regression (target `< 2%`).

#### Scenario: Matched-budget ablation reports BPB, code recall, and decode overhead
- **WHEN** the Engram ablation harness is executed comparing baseline vs `use_engram: true`
- **THEN** it reports structured JSON/table metrics for held-out BPB, `code_recall.py` discriminative rank/accuracy, and batch-1 decode tok/s delta
