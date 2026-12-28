"""Portable architecture description for the Mamba POC.

This module is the single source of truth for model dimensions. It contains NO
backend imports (no MLX, no CUDA/torch) so it can be loaded anywhere and shared
unchanged across backends.

The Mamba block (described here textually; implemented in a backend):

    input projection
      -> split into `main` and `gate`
      -> short causal depthwise conv on `main` (width `d_conv`)
      -> SiLU
      -> selective SSM (Mamba-2 / SSD: scalar A per head; input-dependent B, C,
         delta; chunked-matmul parallel scan)
      -> multiply by SiLU(gate)
      -> output projection

Each block is wrapped pre-norm (RMSNorm) with a residual connection. The full
model is: token embedding -> N residual blocks -> final RMSNorm -> tied LM head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Optional, Union

import yaml

from .critic import CriticConfig


@dataclass
class MambaConfig:
    """Architecture + run parameters. Loaded from `config/*.yaml`.

    The tied token embedding (vocab_size x d_model) is a large fraction of the
    parameter budget at POC scale (~38M of ~100M at d_model=768, vocab~50k), so
    `tie_embeddings` is mandatory there, not optional.
    """

    # --- core dimensions ---
    d_model: int
    n_layers: int
    d_state: int = 16          # SSM state width N (per head, shared B/C group)
    expand: int = 2
    d_conv: int = 4
    # Mamba-2 / SSD head dimension P. d_inner is split into n_heads = d_inner//head_dim
    # heads, each with a SCALAR decay A (the SSD restriction that makes the scan a
    # matmul). Must divide d_inner. The configs override this: poc.yaml uses 64
    # (d_inner 1536 -> 24 heads); toy.yaml uses 16 (d_inner 128 -> 8 heads).
    head_dim: int = 64
    # dt projection rank; "auto" -> ceil(d_model / 16)
    dt_rank: Union[int, str] = "auto"

    # --- vocab / sequence ---
    # Tokenizer vocab. Determines the packed token dtype (see `packing_dtype`): < 65536
    # packs as uint16 (POC: OLMo 50280), otherwise uint32 (Qwen3 151669, #90). Bounded
    # by the uint32 ceiling (2**32).
    vocab_size: int = 50280
    seq_len: int = 1024
    tie_embeddings: bool = True

    # --- precision / numerics ---
    # fp32 | fp16 | bf16. Default fp32 for toy/smoke (correctness + exact resume).
    # For poc.yaml the choice is CONFIRMED ON MLX in milestone 1 (do not assume bf16;
    # fp16 + loss scaling is the likely Metal-friendly choice).
    precision: str = "fp32"

    # --- optimizer (#237) ---
    # "adamw" (default) or "muon". Muon (MomentUm Orthogonalized by Newton-schulz) applies
    # Newton-Schulz orthogonalization to 2D hidden weight matrices (see `is_muon_param`
    # below); everything else (embeddings, norms, biases, 1D/3D params) stays on AdamW in
    # a hybrid optimizer. CUDA-only for now (see `backend.py`); MLX raises NotImplementedError.
    optimizer: str = "adamw"
    # Matrix-group LR for Muon params. None => derived at optimizer-build time as `base_lr`
    # (lr_scale 1.0) — a conservative starting point, NOT a tuned value. Published Muon runs
    # typically use 10-50x the Adam LR; tune `muon_lr` explicitly for a real run.
    muon_lr: Optional[float] = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    # Decoupled weight decay for Muon 2D params (#457, Moonlight arXiv:2502.16982).
    # 0.0 (default) preserves pre-#457 behavior.
    muon_weight_decay: float = 0.0
    # Moonlight RMS update-norm scaling: 0.2 * sqrt(max(m, n)) across 2D weight shapes
    # (#457, arXiv:2502.16982). False (default) keeps standard sqrt(max(1, m/n)) scaling.
    muon_rms_scale: bool = False
    # MuonClip QK-clip threshold (#457, arXiv:2507.20534). When set (> 0), hybrid
    # attention layers track per-head max pre-softmax logits during training and rescale
    # W_Q / W_K head projections after optimizer.step() whenever a head exceeds threshold.
    # None (default) = OFF (zero tracking overhead).
    qk_clip_threshold: Optional[float] = None
    # 8-bit Adam moments (#214), an ORTHOGONAL axis to `optimizer` (not a third enum
    # value) so it composes with the Muon hybrid: Muon already owns the 2D hidden
    # matrices, and `optimizer_8bit` only changes how the AdamW-routed remainder
    # (embeddings/norms/biases/router/dt_proj, or everything under plain "adamw")
    # stores its moments. CUDA-only; MLX raises NotImplementedError, mirroring Muon.
    # See `optimizer_sizing_key` below for the sizing-table consequence.
    optimizer_8bit: bool = False

    # SSD chunk length Q. None => the backend default (64). The chunked-matmul scan
    # processes the sequence in chunks of Q; the sequence is padded up to a multiple
    # of Q (padded steps carry zero input, trimmed from the output).
    chunk_size: Optional[int] = None

    # Recompute each layer's forward in the backward pass instead of retaining its
    # activations (mlx.nn.utils.checkpoint). Trades ~one extra forward for a large
    # memory cut — required at poc scale (without it the 24-layer backward exceeds
    # 32GB and swaps). Off for toy/smoke (tiny; keep exact-resume cheap).
    grad_checkpoint: bool = False
    # Selective Activation Checkpointing (SAC) policy when `grad_checkpoint=True`:
    #   "full"     (default, byte-identical): checkpoint every layer.
    #   "every_2"  checkpoint even-indexed layers only (~50% lower recompute tax).
    #   "moe_only" checkpoint MoE sublayers only (keep Mamba-2/GQA mixer activations).
    #   "none"     disable checkpointing regardless of `grad_checkpoint`.
    grad_checkpoint_mode: str = "full"
    # Optional partial layer checkpointing (0..n_layers): when set (and grad_checkpoint=True
    # with mode != "none"), checkpoints only the first `grad_checkpoint_layers` layers so spare
    # VRAM headroom (e.g. ~12.6 GiB on A100 80GB or ~70 GiB on H200 141GB) converts directly
    # into higher training throughput.
    grad_checkpoint_layers: Optional[int] = None

    # CUDA-only (#145, #239): compile the student forward with torch.compile (inductor) to
    # fuse the SSD scan + hybrid forward's many small ops (~1.3-2x on GPU). Tri-state:
    #   None  (default) = AUTO — the CUDA backend compiles iff it is built on a real CUDA
    #     device and torch >= 2.1; eager everywhere else (CPU parity, MLX). This makes
    #     compile the default for real (CUDA) runs without touching the CPU parity surface.
    #   True  = force compile on whatever device the model is built on (used by the parity
    #     tests below, which build on CPU).
    #   False = force eager.
    # A no-op on MLX (the MLX backend never reads it). The optional mamba-ssm/causal-conv1d
    # kernels (#40) graph-break inductor around them (safe).
    torch_compile: Optional[bool] = None
    # CUDA-only (#576): compile repeated layer blocks individually instead of the full
    # unrolled forward graph so spot-instance JIT restarts reuse compiled layer kernels
    # (~10x faster cold start). Default False preserves existing configs byte-identically.
    torch_compile_regional: bool = False
    # CUDA-only (#573): torch.compile mode ("default" | "reduce-overhead" |
    # "max-autotune" | "max-autotune-no-cudagraphs"). Default preserves existing behavior.
    torch_compile_mode: str = "default"
    # CUDA-only (#576): optional Fused Linear Cross-Entropy (Liger-Kernel or Cut Cross-Entropy)
    # computing loss/gradients directly from post-norm hidden states without materializing full
    # (B, L, V) logits; falls back gracefully to PyTorch reference CE when absent.
    fused_cross_entropy: bool = False

    # --- hybrid attention (#67, #489) ---
    # Make the model a Mamba-2 HYBRID: every Nth block is a causal multi-head
    # attention block INSTEAD OF a Mamba block (n_layers unchanged). Pure SSMs lag on
    # exact copying / in-context retrieval; a few attention layers (Jamba pattern ~1
    # attn per 7 Mamba => attn_every 8) recover it. None = pure Mamba (current default).
    # Layer i is attention iff `attn_every and (i+1) % attn_every == 0` (or if `attn_layers`
    # is set, iff `i in attn_layers`).
    attn_every: Optional[int] = None
    # Arbitrary attention layer indices (#219). List of 0-indexed layer positions.
    # Mutually exclusive with `attn_every`.
    attn_layers: Optional[list[int]] = None
    # Heads for the attention blocks. None => d_model // 64 (so attn_head_dim ~= 64).
    # Must divide d_model. Unused when attn_every is None and attn_layers is None.
    n_attn_heads: Optional[int] = None
    # Grouped-Query Attention (GQA) KV head count (#489). None => n_attn_heads_resolved
    # (standard MHA, backward-compatible default). When < n_attn_heads_resolved, must
    # divide n_attn_heads_resolved cleanly.
    n_kv_heads: Optional[int] = None
    # Per-head RMSNorm on Q and K before RoPE (#489). False = OFF (default).
    attn_qk_norm: bool = False
    # Query-dependent SDPA Output Gating (#489, NeurIPS 2025 arXiv:2505.06708):
    # multiplies post-SDPA output by sigmoid(g_proj(x_n)) in fp32 before o_proj.
    # False = OFF (default).
    attn_output_gate: bool = False
    # Optional KV-cache quantization bit-width (#462, W4+KV8). None = OFF (byte-identical
    # fp32/compute-dtype attention); 8 = per-token per-head symmetric INT8 KV quantization
    # across forward, prefill, and step (including MLA latent c_kv when use_mla=True).
    kv_cache_bits: Optional[int] = None
    # Attention RoPE frequency base theta (#490). 10000.0 (default) is byte-identical
    # to prior configs; Stage 2/3 long-context mid-training transitions to 1000000.0.
    rope_base: float = 10000.0
    # Optional declarative 3-stage WSD pretraining curriculum (#490), validated by
    # `src.train.curriculum.parse_wsd_curriculum`. None = OFF (existing configs untouched).
    wsd_curriculum: Optional[dict] = None

    # --- block composition mode (#489) ---
    # "sequential" (default, byte-identical): each layer i is a single sublayer
    #   (AttentionBlock, MoEBlock, GDN2Block, or MambaBlock).
    # "paired": each layer i is a PairedBlock(mixer, moe) with a 1:1 mixer:FFN ratio
    #   (including a trailing MoE sublayer after every attention layer).
    block_mode: str = "sequential"

    # --- Block Attention Residuals (#547, Moonshot Block AttnRes) ---
    # Default False: zero parameters allocated, byte-identical to standard PreNorm.
    # When True, partitions layers into N = ceil(n_layers / attn_res_block_size) blocks,
    # snapshots completed block outputs into an O(N * d) residual bank, and computes
    # fp32 depth-wise softmax attention over RMSNormed bank keys + intra-block partial
    # sum using 1 zero-initialized pseudo-query vector w_l ∈ R^d per layer ("layer")
    # or per Mixer/MoE sublayer ("sublayer", paired mode only).
    use_block_attn_res: bool = False
    attn_res_block_size: int = 4
    attn_res_granularity: str = "layer"

    # --- Multi-Head Latent Attention (#355) ---
    # Low-rank key-value latent compression (DeepSeek-style) for hybrid attention layers.
    # When enabled, attention layers project keys and values into a compressed latent
    # vector c^{KV} of dimension `mla_latent_dim` and use a decoupled rotary key of
    # dimension `mla_rope_dim`.
    use_mla: bool = False
    mla_latent_dim: Optional[int] = None
    mla_rope_dim: Optional[int] = None

    # --- sparse Mixture-of-Experts (#53) ---
    # Make every Mth block a sparse-MoE FFN block INSTEAD OF a Mamba block (the same
    # interleave the hybrid uses for attention). MoE-Mamba/ME-Mamba: route each token to
    # `top_k` of `n_experts` SwiGLU experts, adding capacity (params) at ~constant active
    # compute. None = OFF (pure Mamba / hybrid; dense path byte-identical). Layer i is MoE
    # iff `moe_every and (i+1) % moe_every == 0` AND it is not already an attention layer
    # (attention takes precedence on a collision).
    moe_every: Optional[int] = None
    n_experts: int = 0          # experts per MoE block (>= 2 when MoE is on)
    top_k: int = 2              # experts routed per token (1 <= top_k <= n_experts)
    # Expert FFN hidden width. None => d_inner (the Mamba inner width), a natural scale.
    moe_d_ff: Optional[int] = None
    # Stable LatentMoE (#548): optional latent bottleneck width l < d_model for routed
    # experts. None (default) = full-width d_model routed experts (byte-identical).
    # When set, routed inputs project d_model -> l, routed experts run in width l,
    # aggregated routed outputs pass through RMSNorm(l) before l -> d_model up-projection,
    # while the router and shared_experts stay at full width d_model.
    moe_latent_dim: Optional[int] = None
    # Loss-Free-Balancing (#213, DeepSeek-V3 style) bias-update rate, in LOGIT units.
    # None = balancing OFF and the router is byte-identical to pre-#213 behavior (every
    # config in the tree today, including the smoke gate's dense toy.yaml). When set, a
    # per-expert bias — updated OUTSIDE the gradient from per-expert load counts, never
    # an aux loss on the objective — steers the router's top-k SELECTION only; the gate
    # weights stay the unbiased softmax. See `src/train/moe_balance.py` (the portable
    # policy) and `MoEBlock._moe` (src/model/mlx_backend.py) for the mechanism.
    moe_balance_rate: Optional[float] = None
    # Load-balancing update mode (#458, #491): "sign" (default, byte-identical to #213),
    # "quantile" (exact global-batch quantile margin, arXiv:2609.28053),
    # "pid" (proportional-integral-derivative damping), or
    # "id" (ID Balancing: magnitude-aware integral + conditional derivative without
    # oscillatory proportional jump, arXiv:2609.39137).
    moe_balance_mode: str = "sign"
    moe_balance_ki: float = 0.1
    moe_balance_kd: float = 0.05
    # Late-stage gamma -> 0.0 bias-rate annealing fraction (#491): linearly decays the
    # effective bias update rate to 0.0 over the final `moe_balance_anneal_frac` fraction
    # of training tokens. 0.0 (default) = OFF; recommended 0.04 (3.5-5% window).
    moe_balance_anneal_frac: float = 0.0
    # Optional DeepSeek-V3 sequence-wise complementary balance loss weight (#491,
    # arXiv:2412.19437). 0.0 (default) = OFF (pure Loss-Free Balancing); recommended 1e-4.
    moe_seq_aux_loss_alpha: float = 0.0
    # Extra experts run on EVERY token (DeepSeek-V2/V3 form), additive to the routed
    # top_k combination: output = shared(x) + sum_{i in top_k}(gate_i * expert_i(x)),
    # OUTSIDE the router softmax/renormalization so the routed gates still sum to 1.
    # 0 (default) = OFF, byte-identical to pre-#214 (no shared_experts params exist).
    n_shared_experts: int = 0
    # Expert-compute strategy: "auto" (default) picks dense when top_k >= n_experts or
    # n_experts == 1, else a grouped-gather kernel (CUDA #214, MLX/Swift #328); "dense"
    # forces the evaluate-every-expert-then-mask path (all backends; stays available as
    # the reference oracle gather is checked against); "gather" forces the grouped-gather
    # kernel explicitly.
    moe_impl: str = "auto"
    # Fused 3D routed expert parameter layout `(E, D, 2*d_ff)` + `(E, d_ff, D)` for
    # zero-copy `torch._grouped_mm` and zero-comm FSDP2 Shard(0) Muon updates.
    # Default False keeps existing ModuleDict parameter layout byte-identical; portable
    # safetensors checkpoints emit/load identical `experts.{e}.{gate,up,down}.weight` keys.
    moe_fused_3d: bool = False
    # fp8 expert GEMMs via NVIDIA Transformer Engine (#240), CUDA/Hopper-only. A separate
    # bool rather than a `precision` value: fp8 applies ONLY to the three expert linears
    # (gate/up/down), not the whole model — everything else stays at `precision`. A no-op
    # on MLX and on non-Hopper CUDA (the `cuda_backend._te_linear_cls()` probe falls back
    # to a plain bf16/fp16 `nn.Linear` when TE is absent or the device is pre-sm_90).
    # WIRED but HARDWARE-UNVERIFIED (#214 landed the CUDA experts this attaches to):
    # `cuda_backend._expert_linear` builds the TE linears, `MoEBlock._fp8_ctx` wraps the
    # expert-compute region in `fp8_autocast`, and `_layer_forward` routes MoE layers
    # through `transformer_engine.pytorch.checkpoint` (plain checkpoint double-updates the
    # fp8 amax history). The acceptance tests — `test_fp8_expert_forward_matches_bf16` and
    # `test_fp8_expert_checkpoint_backward_finite_grads` in `tests/test_cuda_fp8.py` — are
    # un-skipped but gated on the `_hopper` fixture (sm_90+), so they have never executed —
    # #240 stays open until they run green on a Hopper pod.
    fp8_experts: bool = False
    # Opt-in Hopper SM 9.0+ FP8 training (`torchao` Float8Linear + `torch._scaled_grouped_mm`).
    # Requires `precision == "bf16"`; excludes MambaBlock SSM, MoE router, norms, and embeddings.
    fp8_training: bool = False

    # --- training-free long-context extension (#54) ---
    # INFERENCE-TIME receptive-field enlargement (LongMamba). Divides the SSM
    # discretization step `delta` by this factor, pushing the per-step decay
    # exp(delta*A) toward 1 so state persists over a longer horizon — the SSM analogue
    # of RoPE position interpolation. 1.0 = OFF and byte-identical (training + smoke gate
    # untouched); set > 1.0 only at eval to read a model trained at `seq_len` over
    # longer sequences. Applied in `SelectiveSSM._project`, so the chunked-scan
    # (forward) and one-step recurrence (step) stay parity-exact.
    long_ctx_factor: float = 1.0

    # --- sequential multi-token prediction (#356, Soft-MTP #463) ---
    # Gloeckle et al. (Meta FAIR, 2024) and DeepSeek-V3 sequential MTP.
    # mtp_depth K: number of sequential auxiliary prediction heads (0 = off).
    # mtp_loss_weight: compound loss weight lambda_MTP for auxiliary MTP heads.
    # mtp_soft_kl_weight: Soft-MTP KL gradient-recovery weight alpha in [0, 1]
    #   (0.0 = standard hard-target CE; 1.0 = exact KL(sg(q) || p_k) gradient recovery).
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.3
    mtp_soft_kl_weight: float = 0.0

    # --- auxiliary decision critic heads (#386) ---
    critic_heads: Optional[Dict[str, CriticConfig]] = None

    # --- Engram conditional N-gram memory (#461, arXiv:2601.07372) ---
    # Default False: zero Engram parameters allocated, byte-identical to pre-Engram models.
    use_engram: bool = False
    engram_layers: Optional[list[int]] = None   # 0-indexed layer positions where Engram is attached
    engram_orders: list[int] = field(default_factory=lambda: [2, 3])
    engram_n_heads: int = 8                     # independent hash heads per N-gram order
    engram_head_dim: int = 32                   # embedding dim per head
    engram_table_size: int = 262139             # prime rows per (order, head) table
    engram_conv_width: int = 4                  # causal depthwise conv kernel width (0 disables)
    engram_lr_scale: float = 4.0                # 3x-5x base AdamW LR for sparse engram_tables

    # --- Phase-Rotated Trapezoidal GDN-2 recurrent mixer (#464, Option C) ---
    # "mamba2" (default, byte-identical to pre-#464) | "gdn2" (Gated DeltaNet-2).
    recurrent_mixer: str = "mamba2"
    gdn_n_heads: Optional[int] = None           # None -> max(1, d_model // gdn_head_dim)
    gdn_head_dim: int = 64                      # per-head d_k = d_v = D (state is D x D)
    gdn_use_rope_phase: bool = True             # RoPE phase rotation on L2-normed q, k
    gdn_use_trapezoidal: bool = True            # 2-tap trapezoidal write blend on v
    gdn_conv_width: int = 4                     # short causal depthwise conv on (q, k, v)

    def __post_init__(self):
        if self.grad_checkpoint_mode not in ("full", "every_2", "moe_only", "sac", "none"):
            raise ValueError(
                f"grad_checkpoint_mode={self.grad_checkpoint_mode!r} must be one of "
                "'full', 'every_2', 'moe_only', 'sac', 'none'"
            )
        if self.grad_checkpoint_layers is not None:
            if (
                not isinstance(self.grad_checkpoint_layers, int)
                or isinstance(self.grad_checkpoint_layers, bool)
                or not (0 <= self.grad_checkpoint_layers <= self.n_layers)
            ):
                raise ValueError(
                    f"grad_checkpoint_layers={self.grad_checkpoint_layers!r} must be an int "
                    f"in [0, {self.n_layers}]"
                )
        if self.torch_compile_mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
            raise ValueError(
                f"torch_compile_mode={self.torch_compile_mode!r} must be one of "
                "'default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'"
            )
        if self.fp8_training and self.precision != "bf16":
            raise ValueError(
                f"fp8_training=True requires precision='bf16'; got precision={self.precision!r}"
            )
        if not isinstance(self.mtp_depth, int) or isinstance(self.mtp_depth, bool) or self.mtp_depth < 0:
            raise ValueError(f"mtp_depth={self.mtp_depth} must be a non-negative integer")
        if not isinstance(self.mtp_loss_weight, (int, float)) or isinstance(self.mtp_loss_weight, bool) or self.mtp_loss_weight < 0.0:
            raise ValueError(f"mtp_loss_weight={self.mtp_loss_weight} must be a non-negative float")
        if (
            not isinstance(self.mtp_soft_kl_weight, (int, float))
            or isinstance(self.mtp_soft_kl_weight, bool)
            or not math.isfinite(self.mtp_soft_kl_weight)
            or not (0.0 <= self.mtp_soft_kl_weight <= 1.0)
        ):
            raise ValueError(
                f"mtp_soft_kl_weight={self.mtp_soft_kl_weight} must be a finite float in [0.0, 1.0]"
            )
        if self.critic_heads is not None:
            converted = {}
            for name, head in self.critic_heads.items():
                if isinstance(head, dict):
                    h_dict = dict(head)
                    if 'd_model' not in h_dict:
                        h_dict['d_model'] = self.d_model
                    converted[name] = CriticConfig(**h_dict)
                elif isinstance(head, CriticConfig):
                    converted[name] = head
                else:
                    raise TypeError(
                        f'critic_heads values must be CriticConfig or dict, got {type(head).__name__}'
                    )
            self.critic_heads = converted

    # --- dt-projection bias init (LOAD-BEARING) ---
    # Inverse-softplus of a sample in [dt_min, dt_max] initializes the dt bias.
    # Without this the model fails to learn recall. Carry these into every backend.
    dt_min: float = 1e-3
    dt_max: float = 1e-1
    dt_init_floor: float = 1e-4

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def n_heads(self) -> int:
        return self.d_inner // self.head_dim

    @property
    def dt_rank_resolved(self) -> int:
        if self.dt_rank == "auto":
            return math.ceil(self.d_model / 16)
        return int(self.dt_rank)

    # --- hybrid attention derived params ---
    @property
    def n_attn_heads_resolved(self) -> int:
        if self.n_attn_heads is not None:
            return int(self.n_attn_heads)
        return max(1, self.d_model // 64)

    @property
    def n_kv_heads_resolved(self) -> int:
        """Key/value head count for GQA (#489). Defaults to `n_attn_heads_resolved` (MHA)."""
        if self.n_kv_heads is not None:
            return int(self.n_kv_heads)
        return self.n_attn_heads_resolved

    @property
    def attn_head_dim(self) -> int:
        """Attention head width. qkv project d_model -> n_attn_heads * attn_head_dim,
        with attn_head_dim = d_model // n_attn_heads (so d_attn == d_model)."""
        return self.d_model // self.n_attn_heads_resolved

    @property
    def mla_latent_dim_resolved(self) -> int:
        if self.mla_latent_dim is not None:
            return int(self.mla_latent_dim)
        return min(256, self.d_model // 2) if self.d_model >= 32 else 16

    @property
    def mla_rope_dim_resolved(self) -> int:
        if self.mla_rope_dim is not None:
            return int(self.mla_rope_dim)
        return min(64, self.attn_head_dim) if self.attn_head_dim >= 16 else 8

    def is_attention_layer(self, i: int) -> bool:
        """True if block `i` (0-indexed) is a causal-attention block, not a Mamba block."""
        if self.attn_layers is not None:
            return i in self.attn_layers
        return bool(self.attn_every) and (i + 1) % self.attn_every == 0

    @property
    def n_attention_layers(self) -> int:
        if self.attn_layers is not None:
            return len(self.attn_layers)
        if not self.attn_every:
            return 0
        return self.n_layers // self.attn_every

    # --- MoE derived params (#53, #548) ---
    @property
    def moe_d_ff_resolved(self) -> int:
        return int(self.moe_d_ff) if self.moe_d_ff is not None else self.d_inner

    @property
    def moe_expert_dim(self) -> int:
        """Input/output width of routed experts (`moe_latent_dim` if set, else `d_model`)."""
        return int(self.moe_latent_dim) if self.moe_latent_dim is not None else self.d_model

    # --- Block Attention Residuals derived params (#547) ---
    @property
    def attn_res_n_blocks(self) -> int:
        return math.ceil(self.n_layers / self.attn_res_block_size)

    @property
    def attn_res_n_reads(self) -> int:
        if not self.use_block_attn_res:
            return 0
        if self.attn_res_granularity == "sublayer":
            return 2 * self.n_layers + 1
        return self.n_layers + 1

    def is_moe_layer(self, i: int) -> bool:
        """True if block `i` has a sparse-MoE FFN sublayer.

        In paired mode (`block_mode == "paired"`), every layer pairs its mixer with a
        trailing MoE sublayer (1:1 mixer:FFN). In sequential mode, attention takes
        precedence, so a layer the hybrid claims is never also MoE."""
        if self.block_mode == "paired":
            return 0 <= i < self.n_layers
        return (bool(self.moe_every) and (i + 1) % self.moe_every == 0
                and not self.is_attention_layer(i))

    @property
    def n_moe_layers(self) -> int:
        if self.block_mode == "paired":
            return self.n_layers
        if not self.moe_every:
            return 0
        return sum(self.is_moe_layer(i) for i in range(self.n_layers))

    # --- Engram derived params (#461) ---
    @property
    def engram_d_engram(self) -> int:
        return len(self.engram_orders) * self.engram_n_heads * self.engram_head_dim

    @property
    def engram_max_order(self) -> int:
        return max(self.engram_orders) if self.engram_orders else 0

    def is_engram_layer(self, i: int) -> bool:
        return bool(self.use_engram and self.engram_layers and i in self.engram_layers)

    def _engram_layer_params(self, *, active_only: bool = False) -> int:
        d_engram = self.engram_d_engram
        d_model = self.d_model
        if active_only:
            tables = d_engram
        else:
            tables = len(self.engram_orders) * self.engram_n_heads * self.engram_table_size * self.engram_head_dim
        proj = 2 * d_model * d_engram            # w_k, w_v (bias-free)
        norms = 2 * d_model                      # norm_h, norm_k
        conv = (d_model + d_model * (self.engram_conv_width + 1)) if self.engram_conv_width > 0 else 0
        return tables + proj + norms + conv

    # --- GDN-2 derived params (#464) ---
    @property
    def gdn_n_heads_resolved(self) -> int:
        if self.gdn_n_heads is not None:
            return int(self.gdn_n_heads)
        return max(1, self.d_model // self.gdn_head_dim)

    @property
    def gdn_d_inner(self) -> int:
        return self.gdn_n_heads_resolved * self.gdn_head_dim

    def _gdn2_layer_params(self) -> int:
        d_model = self.d_model
        H = self.gdn_n_heads_resolved
        D = self.gdn_head_dim
        d_gdn = H * D
        n_scalar_gates = 4 if self.gdn_use_trapezoidal else 3   # alpha, b, w (+ gamma)
        return (
            d_model                                             # pre-block RMSNorm
            + 3 * d_gdn * d_model                               # qkv_proj (bias-free)
            + d_gdn * d_model                                   # g_proj (bias-free)
            + n_scalar_gates * (H * d_model + H)                # alpha/b/w/(gamma) proj + bias
            + 3 * d_gdn * (self.gdn_conv_width + 1)             # depthwise conv weight + bias
            + D                                                 # per-head out_norm (RMSNorm)
            + d_gdn * d_model                                   # out_proj (bias-free)
        )

    def parameter_breakdown(self) -> dict:
        """Closed-form trainable-parameter count, broken out by named term.

        Returned as an ordered dict {term: count} so callers can inspect where the
        budget goes and so the hybrid-attention work (#67) can add an "attention"
        term without disturbing the existing keys. Verified exactly against the
        built model's `_portable_state_dict()` (tests/test_sizing.py MLX safety-net):
        every weight/bias/buffer registered as a parameter is accounted for here,
        including the per-head SSM `A_log` and `D` (the `ssm_A_D` term).

        Mirrors the layer construction in the backends:
          in_proj  (d_model -> 2*d_inner)      conv (depthwise, width d_conv, + bias)
          x_proj   (d_inner -> dt_rank+2*N)     dt_proj (dt_rank -> n_heads, + bias)
          A_log,D  (n_heads each)               out_proj (d_inner -> d_model)
        plus a pre-block RMSNorm per layer, a final RMSNorm, and the (tied) embedding.
        """
        d_model = self.d_model
        d_inner = self.d_inner
        n_heads = self.n_heads
        dt_rank = self.dt_rank_resolved
        N = self.d_state

        mamba_per_layer = (
            d_model                                  # pre-block RMSNorm weight
            + 2 * d_inner * d_model                  # in_proj
            + d_inner * (self.d_conv + 1)            # depthwise conv weight + bias
            + d_inner * (dt_rank + 2 * N)            # x_proj (delta, B, C)
            + dt_rank * n_heads + n_heads            # dt_proj weight + bias
            + 2 * n_heads                            # A_log + D (scalar per head)
            + d_inner * d_model                      # out_proj
        )
        per_layer = self._gdn2_layer_params() if self.recurrent_mixer == "gdn2" else mamba_per_layer

        n_attn = self.n_attention_layers
        n_moe = self.n_moe_layers
        if self.block_mode == "paired":
            # Paired mode (#489): every layer has a mixer (recurrent or attention) AND a
            # trailing MoE sublayer (1:1 mixer:FFN).
            n_mamba = self.n_layers - n_attn
        else:
            n_mamba = self.n_layers - n_attn - n_moe

        bd = {
            "embedding": self.vocab_size * d_model,
            "layers": n_mamba * per_layer,
            "final_norm": d_model,
        }
        # Hybrid (#67, #489): attention blocks REPLACE that many Mamba mixers. Each is a
        # pre-norm + bias-free qkv (d_model -> (d_attn + 2*d_kv)) + optional per-head
        # QK-Norm (2 * Dh) + optional SDPA output gate g_proj (d_model -> d_attn) +
        # bias-free o_proj (d_attn -> d_model); d_attn = n_attn_heads * attn_head_dim.
        if n_attn:
            d_attn = self.n_attn_heads_resolved * self.attn_head_dim
            if self.use_mla:
                dc = self.mla_latent_dim_resolved
                dr = self.mla_rope_dim_resolved
                H = self.n_attn_heads_resolved
                attn_per_layer = (
                    d_model
                    + d_model * dc
                    + dc * d_attn
                    + dc * d_attn
                    + d_model * dr
                    + d_model * d_attn
                    + d_model * (H * dr)
                    + d_attn * d_model
                    + (d_model * d_attn if self.attn_output_gate else 0)
                )
            else:
                d_kv = self.n_kv_heads_resolved * self.attn_head_dim
                attn_per_layer = (
                    d_model
                    + (d_attn + 2 * d_kv) * d_model
                    + d_attn * d_model
                    + (2 * self.attn_head_dim if self.attn_qk_norm else 0)
                    + (d_model * d_attn if self.attn_output_gate else 0)
                )
            bd["attention"] = n_attn * attn_per_layer
        # MoE (#53): sparse-FFN blocks REPLACE that many Mamba blocks. Each is a pre-norm
        # + a bias-free router (d_model -> n_experts) + n_experts SwiGLU experts (gate, up:
        # d_model -> d_ff; down: d_ff -> d_model; all bias-free). ALL expert params count
        # toward capacity here; `active_parameter_breakdown` counts only the top_k routed.
        if n_moe:
            bd["moe"] = n_moe * self._moe_layer_params(self.n_experts)
        # Auxiliary critic heads (#386)
        if self.critic_heads:
            critic_total = 0
            for head in self.critic_heads.values():
                d = self.d_model
                h = head.hidden_dim
                out_dim = head.n_classes
                critic_total += (d * h + h + h * out_dim + out_dim)
            bd["critic_heads"] = critic_total

        # Sequential Multi-Token Prediction heads (#356)
        if self.mtp_depth > 0:
            mtp_block_params = (
                self.d_model                      # norm_h
                + self.d_model                    # norm_e
                + 2 * self.d_model * self.d_model # proj
                + mamba_per_layer                 # lightweight hybrid layer (Mamba)
                + self.d_model                    # norm_f
            )
            bd["mtp"] = self.mtp_depth * mtp_block_params

        # Engram conditional N-gram memory (#461)
        if self.use_engram and self.engram_layers:
            bd["engram"] = len(self.engram_layers) * self._engram_layer_params(active_only=False)

        # Block Attention Residuals (#547): 1 shared key_norm (d_model) + n_reads pseudo-queries (d_model each)
        if self.use_block_attn_res:
            bd["attn_res"] = (1 + self.attn_res_n_reads) * d_model

        # Tied embedding reuses the input matrix as the LM head -> no extra params.
        if not self.tie_embeddings:
            bd["lm_head"] = self.vocab_size * d_model
        return bd

    def _moe_layer_params(self, n_active_experts: int) -> int:
        """Params of one MoE block counting `n_active_experts` routed experts plus every
        shared expert (SwiGLU gate+up+down, bias-free — shared experts run on EVERY
        token, so they count in full regardless of whether this call is for total
        capacity (n_active_experts = n_experts) or active compute (= top_k)), plus the
        pre-norm + router (and latent_down / latent_norm / latent_up when `moe_latent_dim`
        is set, #548). Default `n_shared_experts=0` and `moe_latent_dim=None` leave this
        arithmetic unchanged from pre-#214."""
        d_model, d_ff = self.d_model, self.moe_d_ff_resolved
        d_routed = self.moe_expert_dim
        routed_expert = 3 * d_routed * d_ff
        shared_expert = 3 * d_model * d_ff
        latent_proj = (2 * d_model * d_routed + d_routed) if self.moe_latent_dim is not None else 0
        return (
            d_model
            + self.n_experts * d_model
            + latent_proj
            + n_active_experts * routed_expert
            + self.n_shared_experts * shared_expert
        )

    def num_parameters(self) -> int:
        """Total trainable parameters (sum of `parameter_breakdown()`)."""
        return sum(self.parameter_breakdown().values())

    def active_parameter_breakdown(self) -> dict:
        """Per-token ACTIVE parameters — a FLOP proxy for the MoE capacity experiment
        (#53). Identical to `parameter_breakdown()` except MoE blocks count only the
        `top_k` routed experts (the conditional compute), not all `n_experts`. With MoE
        off this equals `parameter_breakdown()`."""
        bd = dict(self.parameter_breakdown())
        if self.n_moe_layers:
            bd["moe"] = self.n_moe_layers * self._moe_layer_params(self.top_k)
        if self.use_engram and self.engram_layers:
            bd["engram"] = len(self.engram_layers) * self._engram_layer_params(active_only=True)
        return bd

    def active_num_parameters(self) -> int:
        """Per-token active parameter count (sum of `active_parameter_breakdown()`)."""
        return sum(self.active_parameter_breakdown().values())

    @property
    def packing_dtype(self) -> str:
        """The token packing dtype implied by the vocab: 'uint16' (< 65536) or 'uint32'."""
        return "uint16" if self.vocab_size < 65536 else "uint32"

    @property
    def optimizer_sizing_key(self) -> str:
        """Which `sizing.OPTIMIZER_BYTES_PER_PARAM` key models THIS config's real
        training memory. This repo trains with fp32 master weights, cast to the
        compute dtype at the matmul site (see `cuda_backend.py`'s `_f32`/`_cast`), never
        the lean all-bf16 regime `sizing.py`'s plain "adamw"/"adam8bit" keys model — so
        the fp32-master variant is always the honest pick here, selected by whether
        `optimizer_8bit` (#214's orthogonal 8-bit-moments axis) is set."""
        return "adam8bit_fp32" if self.optimizer_8bit else "adamw_fp32"

    def validate(self) -> None:
        def _is_int(v) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _is_finite_real(v) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

        if not _is_int(self.n_layers) or self.n_layers <= 0:
            raise ValueError(f"n_layers={self.n_layers!r} must be a positive integer (>= 1)")
        if not _is_int(self.d_model) or self.d_model <= 0:
            raise ValueError(f"d_model={self.d_model!r} must be a positive integer (>= 1)")
        if not _is_int(self.expand) or self.expand <= 0:
            raise ValueError(f"expand={self.expand!r} must be a positive integer (>= 1)")
        if not _is_int(self.vocab_size) or self.vocab_size <= 0:
            raise ValueError(f"vocab_size={self.vocab_size!r} must be a positive integer (>= 1)")
        if self.vocab_size > (1 << 32):     # max id = vocab_size-1 must fit uint32 (2**32-1)
            raise ValueError(
                f"vocab_size={self.vocab_size} exceeds the uint32 packing capacity "
                "(max 2**32 token ids). Token ids would not fit the packed token files."
            )
        if not _is_int(self.seq_len) or self.seq_len <= 0:
            raise ValueError(f"seq_len={self.seq_len!r} must be a positive integer (>= 1)")
        if self.dt_rank != "auto":
            if not _is_int(self.dt_rank) or self.dt_rank <= 0:
                raise ValueError(
                    f"dt_rank={self.dt_rank!r} must be 'auto' or a positive integer"
                )
        for _dt_name, _dt_val in (
            ("dt_init_floor", self.dt_init_floor),
            ("dt_min", self.dt_min),
            ("dt_max", self.dt_max),
        ):
            if not _is_finite_real(_dt_val) or _dt_val <= 0.0:
                raise ValueError(f"{_dt_name}={_dt_val!r} must be a finite float > 0")
        if not (self.dt_init_floor <= self.dt_min <= self.dt_max):
            raise ValueError(
                f"dt bounds must satisfy 0 < dt_init_floor ({self.dt_init_floor}) "
                f"<= dt_min ({self.dt_min}) <= dt_max ({self.dt_max})"
            )
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unknown precision {self.precision!r}")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(f"unknown optimizer {self.optimizer!r}")
        if self.torch_compile not in (None, True, False):
            raise ValueError("torch_compile must be None (auto), True, or False")
        if not (0.0 <= self.muon_momentum < 1.0):
            raise ValueError(f"muon_momentum={self.muon_momentum} must be in [0, 1)")
        if self.muon_ns_steps < 1:
            raise ValueError("muon_ns_steps must be >= 1")
        if self.muon_lr is not None and self.muon_lr <= 0:
            raise ValueError("muon_lr must be positive or None")
        if self.muon_weight_decay < 0:
            raise ValueError(f"muon_weight_decay={self.muon_weight_decay} must be >= 0")
        if not isinstance(self.muon_rms_scale, bool):
            raise ValueError(f"muon_rms_scale must be a bool, got {type(self.muon_rms_scale).__name__}")
        if self.qk_clip_threshold is not None and self.qk_clip_threshold <= 0:
            raise ValueError(f"qk_clip_threshold={self.qk_clip_threshold} must be > 0 or None")
        if self.chunk_size is not None and (not _is_int(self.chunk_size) or self.chunk_size <= 0):
            raise ValueError("chunk_size must be a positive integer or None")
        if not _is_finite_real(self.long_ctx_factor) or self.long_ctx_factor < 1.0:
            raise ValueError("long_ctx_factor must be a finite float >= 1.0 (1.0 = off)")
        if not _is_finite_real(self.rope_base) or self.rope_base <= 0.0:
            raise ValueError(f"rope_base={self.rope_base!r} must be a finite float > 0")
        if self.wsd_curriculum is not None:
            from src.train.curriculum import parse_wsd_curriculum

            parse_wsd_curriculum(self.wsd_curriculum)
        if not _is_int(self.d_state) or self.d_state <= 0:
            raise ValueError(f"d_state={self.d_state} must be a positive integer")
        if self.d_state > 256:
            raise ValueError(
                f"d_state={self.d_state} exceeds maximum supported bound of 256 "
                "(note memory/state sizing bounds; see docs/design/02-model-ssm.md)"
            )
        if self.d_state % 8 != 0 and (self.d_state & (self.d_state - 1)) != 0:
            raise ValueError(
                f"d_state={self.d_state} must be aligned (multiple of 8 or power of 2 <= 256)"
            )
        if not _is_int(self.d_conv) or self.d_conv < 1:
            raise ValueError("d_conv must be an integer >= 1")
        if not _is_int(self.head_dim) or self.head_dim <= 0 or self.d_inner % self.head_dim != 0:
            raise ValueError(
                f"head_dim={self.head_dim} must divide d_inner={self.d_inner} "
                "(d_inner = expand*d_model)."
            )
        if self.use_mla:
            dc = self.mla_latent_dim_resolved
            dr = self.mla_rope_dim_resolved
            if not isinstance(dc, int) or isinstance(dc, bool) or dc <= 0:
                raise ValueError(f"mla_latent_dim={dc} must be a positive integer")
            if not isinstance(dr, int) or isinstance(dr, bool) or dr <= 0:
                raise ValueError(f"mla_rope_dim={dr} must be a positive integer")
            if dc % 8 != 0:
                raise ValueError(
                    f"mla_latent_dim={dc} must divide hardware alignment boundaries (multiple of 8)"
                )
            if dr % 8 != 0:
                raise ValueError(
                    f"mla_rope_dim={dr} must divide hardware alignment boundaries (multiple of 8)"
                )
            if dr > self.d_model:
                raise ValueError(f"mla_rope_dim={dr} cannot exceed d_model={self.d_model}")
        if self.attn_every is not None and self.attn_layers is not None:
            raise ValueError("cannot specify both attn_every and attn_layers")
        if self.attn_every is not None:
            if self.attn_every <= 0:
                raise ValueError("attn_every must be a positive int or None")
            nah = self.n_attn_heads_resolved
            if nah <= 0 or self.d_model % nah != 0:
                raise ValueError(
                    f"n_attn_heads={nah} must divide d_model={self.d_model} "
                    "(attn_head_dim = d_model // n_attn_heads)."
                )
        if self.attn_layers is not None:
            if not isinstance(self.attn_layers, (list, tuple)):
                raise ValueError(
                    f"attn_layers must be a list or tuple of ints, got {type(self.attn_layers).__name__}"
                )
            for idx in self.attn_layers:
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError(f"attn_layers elements must be ints, got {idx!r}")
                if not (0 <= idx < self.n_layers):
                    raise ValueError(
                        f"attn_layers index {idx} out of range [0, {self.n_layers})"
                    )
            if len(self.attn_layers) != len(set(self.attn_layers)):
                raise ValueError(f"attn_layers contains duplicate indices: {self.attn_layers}")
            if self.attn_layers:
                nah = self.n_attn_heads_resolved
                if nah <= 0 or self.d_model % nah != 0:
                    raise ValueError(
                        f"n_attn_heads={nah} must divide d_model={self.d_model} "
                        "(attn_head_dim = d_model // n_attn_heads)."
                    )
        if self.block_mode not in ("sequential", "paired"):
            raise ValueError(
                f"unknown block_mode {self.block_mode!r} (expected 'sequential' or 'paired')"
            )
        if not isinstance(self.use_block_attn_res, bool):
            raise ValueError(
                f"use_block_attn_res must be a bool, got {type(self.use_block_attn_res).__name__}"
            )
        if not _is_int(self.attn_res_block_size) or self.attn_res_block_size <= 0:
            raise ValueError(
                f"attn_res_block_size={self.attn_res_block_size!r} must be a positive integer (>= 1)"
            )
        if self.attn_res_granularity not in ("layer", "sublayer"):
            raise ValueError(
                f"unknown attn_res_granularity {self.attn_res_granularity!r} "
                "(expected 'layer' or 'sublayer')"
            )
        if self.use_block_attn_res and self.attn_res_granularity == "sublayer" and self.block_mode != "paired":
            raise ValueError(
                "attn_res_granularity='sublayer' requires block_mode='paired' "
                f"(got block_mode={self.block_mode!r})"
            )
        if not isinstance(self.attn_qk_norm, bool):
            raise ValueError(
                f"attn_qk_norm must be a bool, got {type(self.attn_qk_norm).__name__}"
            )
        if self.use_mla and self.attn_qk_norm:
            raise ValueError("attn_qk_norm=True is not supported with use_mla=True")
        if not isinstance(self.attn_output_gate, bool):
            raise ValueError(
                f"attn_output_gate must be a bool, got {type(self.attn_output_gate).__name__}"
            )
        if self.kv_cache_bits is not None:
            if not _is_int(self.kv_cache_bits) or self.kv_cache_bits != 8:
                raise ValueError(
                    f"kv_cache_bits={self.kv_cache_bits!r} must be None (disabled) or 8 (KV8)"
                )
        if self.n_kv_heads is not None:
            if not isinstance(self.n_kv_heads, int) or isinstance(self.n_kv_heads, bool) or self.n_kv_heads <= 0:
                raise ValueError(f"n_kv_heads={self.n_kv_heads} must be a positive integer or None")
            nah = self.n_attn_heads_resolved
            if self.n_kv_heads > nah:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} cannot exceed n_attn_heads={nah}"
                )
            if nah % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} must divide n_attn_heads={nah}"
                )
            if self.use_mla and self.n_kv_heads != nah:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} != n_attn_heads={nah} is incompatible "
                    "with use_mla=True (MLA already compresses KV via w_dkv)"
                )
        if self.moe_impl not in ("auto", "dense", "gather"):
            raise ValueError(
                f"unknown moe_impl {self.moe_impl!r} (expected one of auto, dense, gather)"
            )
        if self.n_shared_experts < 0:
            raise ValueError(f"n_shared_experts={self.n_shared_experts} must be >= 0")
        if self.n_shared_experts > 0 and self.n_moe_layers == 0:
            raise ValueError(
                f"n_shared_experts={self.n_shared_experts} requires an MoE model "
                "(set moe_every or block_mode='paired' so at least one layer is MoE); "
                "a shared expert with no routed MoE block to attach it to is meaningless."
            )
        if self.moe_latent_dim is not None:
            if not _is_int(self.moe_latent_dim) or self.moe_latent_dim <= 0:
                raise ValueError(
                    f"moe_latent_dim={self.moe_latent_dim!r} must be a positive integer (< d_model) or None"
                )
            if self.moe_latent_dim >= self.d_model:
                raise ValueError(
                    f"moe_latent_dim={self.moe_latent_dim} must be strictly less than d_model={self.d_model}"
                )
            if self.n_moe_layers == 0:
                raise ValueError(
                    f"moe_latent_dim={self.moe_latent_dim} requires an MoE model "
                    "(set moe_every or block_mode='paired' so at least one layer is MoE)"
                )
        if self.block_mode == "paired" and self.moe_every is not None and self.moe_every != 1:
            raise ValueError(
                f"moe_every={self.moe_every} is incompatible with block_mode='paired' "
                "(every paired layer has a trailing MoE sublayer; omit moe_every or set it to 1)."
            )
        if self.moe_every is not None or self.block_mode == "paired":
            if self.moe_every is not None and self.moe_every <= 0:
                raise ValueError("moe_every must be a positive int or None")
            if self.n_experts < 1:
                raise ValueError(
                    f"n_experts={self.n_experts} must be >= 1 when MoE is enabled "
                    "(moe_every set or block_mode='paired')."
                )
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(
                    f"top_k={self.top_k} must be in [1, n_experts={self.n_experts}]."
                )
            if self.n_experts == 1:
                # The degenerate E=1 block IS a plain SwiGLU FFN (softmax over one logit
                # is exactly 1.0, `_moe` takes the k==E branch) — the dense-upcycle source
                # (#214). top_k must be 1 (already implied by the range check above, but
                # spelled out here) and balancing one expert is a provable no-op
                # (sign(mean - load) == sign(0) == 0 forever), so reject it rather than
                # silently accepting a rate that can never do anything.
                if self.top_k != 1:
                    raise ValueError(
                        f"n_experts=1 requires top_k=1 (got top_k={self.top_k})."
                    )
                if self.moe_balance_rate is not None:
                    raise ValueError(
                        "moe_balance_rate must be None when n_experts=1 (balancing a "
                        "single expert is a no-op: there is nothing to route between)."
                    )
            if self.moe_d_ff_resolved <= 0:
                raise ValueError("moe_d_ff must be positive or None")
            if self.n_moe_layers == 0:
                raise ValueError(
                    f"moe_every={self.moe_every} selects no layer at n_layers="
                    f"{self.n_layers} (after attention precedence)."
                )
            if self.moe_balance_rate is not None and self.moe_balance_rate <= 0:
                raise ValueError(
                    f"moe_balance_rate={self.moe_balance_rate} must be > 0, or None (off)."
                )
        if self.moe_balance_mode not in ("sign", "quantile", "pid", "id"):
            raise ValueError(
                f"unknown moe_balance_mode {self.moe_balance_mode!r} "
                "(expected one of 'sign', 'quantile', 'pid', 'id')"
            )
        if self.moe_balance_ki < 0.0:
            raise ValueError(f"moe_balance_ki={self.moe_balance_ki} must be >= 0.0")
        if self.moe_balance_kd < 0.0:
            raise ValueError(f"moe_balance_kd={self.moe_balance_kd} must be >= 0.0")
        if not _is_finite_real(self.moe_balance_anneal_frac) or not (0.0 <= self.moe_balance_anneal_frac <= 1.0):
            raise ValueError(
                f"moe_balance_anneal_frac={self.moe_balance_anneal_frac!r} "
                "must be a finite float in [0.0, 1.0]"
            )
        if not _is_finite_real(self.moe_seq_aux_loss_alpha) or self.moe_seq_aux_loss_alpha < 0.0:
            raise ValueError(
                f"moe_seq_aux_loss_alpha={self.moe_seq_aux_loss_alpha!r} "
                "must be a finite float >= 0.0"
            )
        if self.fp8_experts:
            # n_moe_layers==0 also catches moe_every=None (fp8 applies to expert GEMMs
            # only, so it needs an actual MoE model, not just moe_every set).
            if self.n_moe_layers == 0:
                raise ValueError(
                    "fp8_experts requires an MoE model (set moe_every); fp8 applies "
                    "only to the expert GEMMs."
                )
            if self.precision not in ("bf16", "fp16"):
                raise ValueError(
                    f"fp8_experts requires precision in (bf16, fp16), got "
                    f"{self.precision!r} (bf16 recommended: no loss-scaler conflict "
                    "with Transformer Engine's DelayedScaling)."
                )
        if self.grad_checkpoint_mode not in ("full", "every_2", "moe_only", "sac", "none"):
            raise ValueError(
                f"grad_checkpoint_mode={self.grad_checkpoint_mode!r} must be one of "
                "'full', 'every_2', 'moe_only', 'sac', 'none'"
            )
        if self.grad_checkpoint_layers is not None:
            if (
                not isinstance(self.grad_checkpoint_layers, int)
                or isinstance(self.grad_checkpoint_layers, bool)
                or not (0 <= self.grad_checkpoint_layers <= self.n_layers)
            ):
                raise ValueError(
                    f"grad_checkpoint_layers={self.grad_checkpoint_layers!r} must be an int "
                    f"in [0, {self.n_layers}]"
                )
        if self.torch_compile_mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
            raise ValueError(
                f"torch_compile_mode={self.torch_compile_mode!r} must be one of "
                "'default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'"
            )
        if self.fp8_training and self.precision != "bf16":
            raise ValueError(
                f"fp8_training=True requires precision='bf16'; got precision={self.precision!r}"
            )
        if not isinstance(self.mtp_depth, int) or isinstance(self.mtp_depth, bool) or self.mtp_depth < 0:
            raise ValueError(f"mtp_depth={self.mtp_depth} must be a non-negative integer")
        if not isinstance(self.mtp_loss_weight, (int, float)) or isinstance(self.mtp_loss_weight, bool) or self.mtp_loss_weight < 0.0:
            raise ValueError(f"mtp_loss_weight={self.mtp_loss_weight} must be a non-negative float")
        if (
            not isinstance(self.mtp_soft_kl_weight, (int, float))
            or isinstance(self.mtp_soft_kl_weight, bool)
            or not math.isfinite(self.mtp_soft_kl_weight)
            or not (0.0 <= self.mtp_soft_kl_weight <= 1.0)
        ):
            raise ValueError(
                f"mtp_soft_kl_weight={self.mtp_soft_kl_weight} must be a finite float in [0.0, 1.0]"
            )
        if self.critic_heads is not None:
            if not isinstance(self.critic_heads, dict):
                raise ValueError("critic_heads must be a dict or None")
            for name, head in self.critic_heads.items():
                if not isinstance(head, CriticConfig):
                    raise ValueError(
                        f"critic head {name!r} must be an instance of CriticConfig, got {type(head).__name__}"
                    )
                if head.primitive not in ("noul", "score", "choice"):
                    raise ValueError(
                        f"critic head {name!r} primitive {head.primitive!r} must be one of ('noul', 'score', 'choice')"
                    )
                if head.d_model != self.d_model:
                    raise ValueError(
                        f"critic head {name!r} d_model={head.d_model} must match model d_model={self.d_model}"
                    )
                if head.hidden_dim is None or head.hidden_dim <= 0 or self.d_model % head.hidden_dim != 0:
                    raise ValueError(
                        f"critic head {name!r} hidden_dim={head.hidden_dim} must divide d_model={self.d_model} cleanly"
                    )
        if not isinstance(self.torch_compile_regional, bool):
            raise ValueError(
                f"torch_compile_regional must be a bool, got {type(self.torch_compile_regional).__name__}"
            )
        if not isinstance(self.fused_cross_entropy, bool):
            raise ValueError(
                f"fused_cross_entropy must be a bool, got {type(self.fused_cross_entropy).__name__}"
            )
        if not isinstance(self.use_engram, bool):
            raise ValueError(f"use_engram must be a bool, got {type(self.use_engram).__name__}")
        if self.use_engram:
            if not isinstance(self.engram_layers, (list, tuple)) or len(self.engram_layers) == 0:
                raise ValueError("engram_layers must be a non-empty list of layer indices when use_engram=True")
            for idx in self.engram_layers:
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError(f"engram_layers elements must be ints, got {idx!r}")
                if not (0 <= idx < self.n_layers):
                    raise ValueError(
                        f"engram_layers index {idx} out of range [0, {self.n_layers})"
                    )
            if list(self.engram_layers) != sorted(set(self.engram_layers)):
                raise ValueError(
                    f"engram_layers must be strictly sorted and unique, got {self.engram_layers!r}"
                )
            if not isinstance(self.engram_orders, (list, tuple)) or len(self.engram_orders) == 0:
                raise ValueError("engram_orders must be a non-empty list of ints >= 2 when use_engram=True")
            for order in self.engram_orders:
                if not isinstance(order, int) or isinstance(order, bool) or order < 2:
                    raise ValueError(f"engram_orders elements must be ints >= 2, got {order!r}")
            if len(self.engram_orders) != len(set(self.engram_orders)):
                raise ValueError(f"engram_orders contains duplicate orders: {self.engram_orders!r}")
            if not isinstance(self.engram_n_heads, int) or isinstance(self.engram_n_heads, bool) or self.engram_n_heads < 1:
                raise ValueError(f"engram_n_heads={self.engram_n_heads} must be an int >= 1")
            if not isinstance(self.engram_head_dim, int) or isinstance(self.engram_head_dim, bool) or self.engram_head_dim < 1:
                raise ValueError(f"engram_head_dim={self.engram_head_dim} must be an int >= 1")
            if (not isinstance(self.engram_table_size, int) or isinstance(self.engram_table_size, bool)
                    or not (1 <= self.engram_table_size < (1 << 31))):
                raise ValueError(
                    f"engram_table_size={self.engram_table_size} must be an int in [1, 2**31 - 1]"
                )
            if (not isinstance(self.engram_conv_width, int) or isinstance(self.engram_conv_width, bool)
                    or (self.engram_conv_width != 0 and self.engram_conv_width < 2)):
                raise ValueError(
                    f"engram_conv_width={self.engram_conv_width} must be 0 (disabled) or an int >= 2"
                )
            if (not isinstance(self.engram_lr_scale, (int, float)) or isinstance(self.engram_lr_scale, bool)
                    or not math.isfinite(self.engram_lr_scale) or self.engram_lr_scale <= 0.0):
                raise ValueError(f"engram_lr_scale={self.engram_lr_scale} must be a finite float > 0.0")
        if self.recurrent_mixer not in ("mamba2", "gdn2"):
            raise ValueError(
                f"unknown recurrent_mixer {self.recurrent_mixer!r} (expected 'mamba2' or 'gdn2')"
            )
        if self.recurrent_mixer == "gdn2":
            if not isinstance(self.gdn_use_rope_phase, bool):
                raise ValueError(
                    f"gdn_use_rope_phase must be a bool, got {type(self.gdn_use_rope_phase).__name__}"
                )
            if not isinstance(self.gdn_use_trapezoidal, bool):
                raise ValueError(
                    f"gdn_use_trapezoidal must be a bool, got {type(self.gdn_use_trapezoidal).__name__}"
                )
            if (not isinstance(self.gdn_head_dim, int) or isinstance(self.gdn_head_dim, bool)
                    or self.gdn_head_dim <= 0):
                raise ValueError(f"gdn_head_dim={self.gdn_head_dim} must be a positive integer")
            if self.gdn_use_rope_phase and self.gdn_head_dim % 2 != 0:
                raise ValueError(
                    f"gdn_head_dim={self.gdn_head_dim} must be even when gdn_use_rope_phase=True"
                )
            if self.gdn_n_heads is not None:
                if (not isinstance(self.gdn_n_heads, int) or isinstance(self.gdn_n_heads, bool)
                        or self.gdn_n_heads <= 0):
                    raise ValueError(f"gdn_n_heads={self.gdn_n_heads} must be a positive integer or None")
            if (not isinstance(self.gdn_conv_width, int) or isinstance(self.gdn_conv_width, bool)
                    or self.gdn_conv_width < 1):
                raise ValueError(f"gdn_conv_width={self.gdn_conv_width} must be an integer >= 1")

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Union[str, Path]) -> MambaConfig:
    """Load a `MambaConfig` from a YAML file and validate it."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    cfg = MambaConfig(**raw)
    cfg.validate()
    return cfg


# --- Muon optimizer parameter taxonomy (#237) ---
# Which named params route to Muon vs AdamW in the hybrid optimizer (`cuda_muon.py`).
# Pure str/int logic, no backend import, so it lives above the seam and is shared by
# the (below-seam) CUDA optimizer construction and the portable taxonomy test.
_MUON_EXCLUDE_EXACT = {"embedding.weight", "lm_head.weight"}
_MUON_EXCLUDE_SUFFIX = (".router.weight", ".dt_proj.weight", ".in_proj.weight", ".x_proj.weight")


def is_engram_table_param(name: str) -> bool:
    """True if `name` is a sparse Engram N-gram embedding table parameter (#461).

    Engram tables must always route to AdamW (never Muon) with weight_decay=0.0 and
    a higher learning rate (`engram_lr_scale`) to compensate for sparse row gradients.
    """
    return ".engram_tables." in name


def is_muon_param(name: str, ndim: int) -> bool:
    """True if the named parameter (given its `named_parameters()` dotted name and
    `.ndim`) is a Muon candidate: 2D hidden weight matrices (Mamba `out_proj`,
    attention `qkv`/`o_proj` and MLA projections, MoE routed/shared expert
    `gate`/`up`/`down`, Engram `w_k`/`w_v`), EXCLUDING Mamba `in_proj` and `x_proj`
    (per *Muon Meets Mamba*, arXiv:2608.03941, #487 — fused heterogeneous SSM input
    channels degrade under Muon orthogonalization), the embedding, LM head, router,
    `dt_proj` (the dt-bias init is load-bearing — see `dt_min`/`dt_max` above), and
    sparse Engram tables (`engram_tables`). Everything else (1D norms/biases/A_log/D,
    3D conv weights, and the excluded 2D matrices) stays on AdamW.
    """
    if ndim == 3 and (name.endswith(".experts.w_gate_up") or name.endswith(".experts.w_down")):
        return True
    if ndim != 2:
        return False
    if name.startswith("attn_res.") or ".attn_res." in name:
        return False
    if name in _MUON_EXCLUDE_EXACT:
        return False
    if name.endswith(_MUON_EXCLUDE_SUFFIX):
        return False
    if is_engram_table_param(name):
        return False
    return True


class MTPBlock:
    """Portable architecture specification for Sequential Multi-Token Prediction (MTP) (#356).

    Each layer combines the trunk hidden state h_t and ground-truth token embedding
    e(x_{t+k-1}) through a linear projection, applies a lightweight hybrid layer,
    and projects to logits using the shared trunk embedding matrix.
    """

    def __init__(self, config: MambaConfig, depth: int = 1):
        if not isinstance(depth, int) or depth < 1:
            raise ValueError(f"depth={depth} must be an integer >= 1")
        self.config = config
        self.depth = depth

    @property
    def num_parameters(self) -> int:
        """Trainable parameter count for this MTP module (excluding tied LM head)."""
        d_model = self.config.d_model
        d_inner = self.config.d_inner
        n_heads = self.config.n_heads
        dt_rank = self.config.dt_rank_resolved
        N = self.config.d_state
        per_layer = (
            d_model
            + 2 * d_inner * d_model
            + d_inner * (self.config.d_conv + 1)
            + d_inner * (dt_rank + 2 * N)
            + dt_rank * n_heads + n_heads
            + 2 * n_heads
            + d_inner * d_model
        )
        return d_model + d_model + 2 * d_model * d_model + per_layer + d_model

    def __call__(
        self,
        h: np.ndarray,
        embed: np.ndarray,
        shared_embedding_weight: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reference numpy evaluation for verification and portable testing."""
        import numpy as _np
        h_arr = _np.asarray(h, dtype=_np.float32)
        e_arr = _np.asarray(embed, dtype=_np.float32)

        def _rmsnorm(x):
            rms = _np.sqrt(_np.mean(_np.square(x), axis=-1, keepdims=True) + 1e-5)
            return x / rms

        hn = _rmsnorm(h_arr)
        en = _rmsnorm(e_arr)
        cat = _np.concatenate([hn, en], axis=-1)
        d_model = self.config.d_model
        proj_out = cat[..., :d_model] + cat[..., d_model:]
        out = _rmsnorm(proj_out)
        if shared_embedding_weight is not None:
            w = _np.asarray(shared_embedding_weight, dtype=_np.float32)
            return out @ w.T
        return out
