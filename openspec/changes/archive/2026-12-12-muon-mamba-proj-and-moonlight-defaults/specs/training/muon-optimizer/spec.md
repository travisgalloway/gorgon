# muon-optimizer Delta Specification

## ADDED Requirements

### Requirement: Mamba-2 input-projection exclusion in Muon parameter taxonomy
The hybrid Muon/AdamW parameter partition MUST exclude Mamba-2 `in_proj` and `x_proj` weight matrices from Muon (routing them to AdamW alongside embeddings, LM head, routers, `dt_proj`, sparse Engram tables, and all non-2D parameters), while routing Mamba-2 `out_proj`, hybrid attention projections, MoE routed and shared expert linear weights, and Engram `w_k`/`w_v` projections to Muon.

#### Scenario: Mamba-2 in_proj and x_proj route to AdamW while out_proj routes to Muon
- **WHEN** a hybrid Mamba-2 model's named parameters are partitioned between Muon and AdamW
- **THEN** 2D Mamba-2 `in_proj.weight` and `x_proj.weight` parameters (whether nested under `ssm.` or directly under the layer) are assigned to AdamW, while 2D `out_proj.weight` parameters are assigned to Muon

#### Scenario: Attention, MoE expert, and Engram projection matrices route to Muon
- **WHEN** a hybrid model containing attention, MoE, and Engram blocks is partitioned between Muon and AdamW
- **THEN** 2D attention projections (`qkv_proj`, `o_proj`, and MLA projections), routed and shared MoE expert weights (`gate`, `up`, `down`), and Engram `w_k`/`w_v` projections are assigned to Muon, while MoE `router.weight` and sparse `engram_tables` remain on AdamW

#### Scenario: Small-rung A/B validation confirms non-degradation of validation BPB
- **WHEN** a deterministic small-rung hybrid Mamba-2 training comparison is run under Muon with Moonlight RMS scaling
- **THEN** excluding Mamba-2 `in_proj` and `x_proj` from Muon achieves equal or lower validation BPB than routing `in_proj` and `x_proj` to Muon

### Requirement: Moonlight RMS scaling, decoupled weight decay, and QK-clip pretraining defaults
Production pretraining model configurations (`code-small-dense`, `code-small-moe`, and `code-large-a`) MUST explicitly enable Moonlight RMS update-norm scaling (`muon_rms_scale: true`), decoupled Muon weight decay (`muon_weight_decay: 0.1`), and MuonClip QK-clip stabilization (`qk_clip_threshold: 100.0`) so Muon runs share the base AdamW learning rate cleanly while preserving backward-compatible `MambaConfig` defaults and upcycle compatibility invariants.

#### Scenario: Pretraining configs load with Moonlight and QK-clip defaults enabled
- **WHEN** `code-small-dense`, `code-small-moe`, or `code-large-a` model configurations are loaded and validated
- **THEN** each configuration reports `muon_rms_scale == True`, `muon_weight_decay == 0.1`, and `qk_clip_threshold == 100.0`, and retains full upcycle compatibility across the configuration family

#### Scenario: Unspecified configs preserve backward-compatible defaults
- **WHEN** a model configuration omits `muon_rms_scale`, `muon_weight_decay`, and `qk_clip_threshold`
- **THEN** the configuration defaults remain `muon_rms_scale == False`, `muon_weight_decay == 0.0`, and `qk_clip_threshold is None`
