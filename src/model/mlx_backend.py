"""MLX backend for the Mamba POC (Apple Silicon).

Implements `ModelInterface` with a Mamba-2 / SSD block: a SCALAR-A selective SSM
(Dao & Gu, State Space Duality), multi-head with one shared B/C group. Scalar A is
what lets the scan become a sequence of matmuls. Two code paths must agree
(forward_step_parity, fp32 ~1e-4 rel):

  * `parallel(x)`     : the SSD chunked-matmul scan over the full sequence (training
                        path). Intra-chunk via matmul, a short recurrence across
                        chunk-states. All decays are exp of non-positive sums, so it
                        is overflow-safe; chunk length Q comes from `chunk_size`.
  * `recurrence(x, h)`: one-step state update (inference path).

Memory at depth is controlled with gradient checkpointing (recompute each layer's
forward in backward); see `MLXMambaModel.__init__`.

This file imports `mlx`, so it does NOT import on Linux/CUDA hosts — intentional
and allowed: it lives below the seam and nothing portable imports it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as _checkpoint
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from .blocks import MambaConfig
from .critic import CriticConfig
from .engram import engram_hash_multipliers
from .interface import ModelInterface, State, Array
from .metal_kernels import (
    is_metal_fast_available,
    is_switch_glu_available,
    fused_chunked_ssd_scan,
    fused_conv_step,
    fused_ssm_recurrence,
    fused_gdn2_recurrence,
)


def _silu(x: Array) -> Array:
    return x * mx.sigmoid(x)


def _softplus(x: Array) -> Array:
    # log(1 + exp(x)), numerically stable via logaddexp(x, 0).
    return mx.logaddexp(x, mx.zeros_like(x))


# --------------------------------------------------------------------------- #
# Mixed precision (issue #27): fp32 master weights + fp16/bf16 compute.
#
# Params stay fp32; we cast to `compute_dtype` (cd) AT THE MATMUL SITE. MLX
# autodiff returns fp32 grads through the `astype` cast, so AdamW keeps updating
# the fp32 masters with no optimizer change, and the fp16 loss scaler (#3) finally
# does meaningful work. For fp32 every cast is guarded to the original op verbatim,
# so the fp32 path stays bit-identical (smoke gate + conformance untouched).
# --------------------------------------------------------------------------- #
_DTYPES = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}


def _f32(t: Array) -> Array:
    """Upcast to fp32, but return `t` unchanged when already fp32 (no identity node)."""
    return t if t.dtype == mx.float32 else t.astype(mx.float32)


def _cast(t: Array, cd) -> Array:
    """Cast to compute dtype `cd`, returning `t` unchanged when already `cd` (no
    identity node) — so the fp32 path stays verbatim, like `_f32`."""
    return t if t.dtype == cd else t.astype(cd)


def _linear(layer: nn.Linear, x: Array, cd) -> Array:
    """nn.Linear with operands cast to `cd`. fp32 routes to the original call verbatim
    (fp16 @ fp32 would promote back to fp32, so BOTH operands must be cast)."""
    if cd == mx.float32:
        return layer(x)
    y = x.astype(cd) @ layer.weight.astype(cd).T
    if "bias" in layer:                              # in/x/out_proj are bias-free; dt_proj has bias
        y = y + layer.bias.astype(cd)
    return y


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((d_model,))

    def __call__(self, x: Array) -> Array:
        if x.dtype == mx.float32:                    # fp32 path: original op, bit-identical
            norm = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
            return self.weight * (x * norm)
        # Mixed precision: do the reduction in fp32 (weight is fp32), return in x's dtype.
        xf = x.astype(mx.float32)
        norm = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (self.weight * (xf * norm)).astype(x.dtype)


def _segsum(x: Array) -> Array:
    """Lower-triangular segment-sum. out[..., i, j] = sum_{j < k <= i} x_k for i >= j,
    and -inf above the diagonal. `exp(_segsum(g))` is the within-window decay matrix
    of a scalar SSM (a 1-semiseparable matrix); the -inf upper triangle exp's to 0,
    enforcing causality."""
    T = x.shape[-1]
    xc = mx.cumsum(x, axis=-1)
    seg = xc[..., :, None] - xc[..., None, :]
    mask = mx.tril(mx.ones((T, T), dtype=mx.bool_))
    return mx.where(mask, seg, mx.array(float("-inf"), dtype=seg.dtype))


def _pad_seg_chunks(seg_ids: Array, B: int, Q: int, nc: int, pad: int) -> Array:
    """Pad `seg_ids` (B, L) to Lp = nc * Q with trailing doc id and reshape to (B, nc, Q)."""
    seg = mx.array(seg_ids)
    if pad:
        seg = mx.concatenate([seg, mx.broadcast_to(seg[:, -1:], (B, pad))], axis=1)
    return seg.reshape(B, nc, Q)


def _chunk_seg_mask(seg_ids: Array, B: int, Q: int, nc: int, pad: int) -> Array:
    """Boundary mask for the SSD inter-chunk decay matrix (#68, #482).

    Supports both chunk-aligned and arbitrary mid-chunk unaligned document boundaries:
    state c (chunk m = c - 1's final state; c = 0 is the zero initial state) carries
    into entering chunk z (0 <= z < nc) iff m < z, every chunk boundary in [m, z - 1]
    preserves the document id (`seg_last[t] == seg_first[t + 1]`), and every strictly
    intermediate chunk k in (m, z) is single-document (monolithic).

    `seg_ids` (B, L) document ids -> (B, nc+1, nc+1) bool.
    """
    seg_c = _pad_seg_chunks(seg_ids, B, Q, nc, pad)             # (B, nc, Q)
    seg_first = seg_c[:, :, 0]                                  # (B, nc)
    seg_last = seg_c[:, :, -1]                                  # (B, nc)
    mono = mx.all(seg_c == seg_c[:, :, :1], axis=-1)            # (B, nc) bool

    if nc > 1:
        edge_break = (seg_last[:, :-1] != seg_first[:, 1:]).astype(mx.int32)
        edge_csum = mx.concatenate(
            [mx.zeros((B, 1), dtype=mx.int32), mx.cumsum(edge_break, axis=1)],
            axis=1,
        )                                                       # (B, nc)
    else:
        edge_csum = mx.zeros((B, 1), dtype=mx.int32)

    chunk_break = mx.logical_not(mono).astype(mx.int32)         # (B, nc)
    mono_csum = mx.concatenate(
        [mx.zeros((B, 1), dtype=mx.int32), mx.cumsum(chunk_break, axis=1)],
        axis=1,
    )                                                           # (B, nc+1)

    same_edge = edge_csum[:, :, None] == edge_csum[:, None, :]          # (B, nc, nc)
    same_mono = mono_csum[:, :nc, None] == mono_csum[:, None, 1:]       # (B, nc, nc)
    idx = mx.arange(nc)
    lower = idx[:, None] > idx[None, :]                                 # (nc, nc): z > m
    inner = same_edge & same_mono & lower[None, :, :]                   # (B, nc, nc)

    return mx.pad(inner, [(0, 0), (0, 1), (1, 0)])                      # (B, nc+1, nc+1) bool


class SelectiveSSM(nn.Module):
    """Scalar-A Mamba-2 / SSD selective state space.

    d_inner is split into `n_heads` heads of width `head_dim` (P); each head has a
    SCALAR decay A (the SSD restriction that turns the scan into matmuls). B and C
    are a single group of width `d_state` (N), shared across heads. The training
    path (`parallel`) is the SSD chunked-matmul scan; the inference path
    (`recurrence`) is the matching one-step recurrence. Both compute the same
    function (forward_step_parity, fp32 ~1e-4)."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_inner, d_state = config.d_inner, config.d_state
        dt_rank, H = config.dt_rank_resolved, config.n_heads

        # x_proj produces (dt_pre, B, C); B and C are one group, shared across heads.
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        # dt is PER-HEAD in Mamba-2: dt_proj maps dt_rank -> n_heads.
        self.dt_proj = nn.Linear(dt_rank, H, bias=True)

        # Scalar decay A per head, stored as log: A = -exp(A_log). S4D-real init.
        self.A_log = mx.log(mx.arange(1, H + 1, dtype=mx.float32))   # (H,)
        self.D = mx.ones((H,))                                       # (H,) skip per head

        self._init_dt_bias()

    def _init_dt_bias(self) -> None:
        """LOAD-BEARING dt-projection bias init (inverse-softplus into a small
        positive range). Without this the model fails to learn recall. Now PER-HEAD
        (shape n_heads), since Mamba-2 has one dt per head.

            dt   = uniform(log(dt_min), log(dt_max)).exp().clamp(min=dt_init_floor)
            bias = dt + log(-expm1(-dt))          # inverse softplus
        """
        c = self.config
        dt = mx.exp(mx.random.uniform(
            low=math.log(c.dt_min), high=math.log(c.dt_max),
            shape=(c.n_heads,)))
        dt = mx.maximum(dt, c.dt_init_floor)
        self.dt_proj.bias = dt + mx.log(-mx.expm1(-dt))             # (H,)

    # --- shared projections --------------------------------------------------
    def _project(self, x: Array):
        """x: (..., d_inner) -> delta (..., H), a (H,), B (..., N), C (..., N).

        `x_proj` is the heavy SSM GEMM and runs in `compute_dtype`; its outputs
        (dt_pre, B, C) upcast to fp32 so the rest of the scan — dt_proj, softplus,
        the decays, cumsum/_segsum, and all state einsums — runs in fp32."""
        cd = _DTYPES[self.config.precision]
        dt_rank, d_state = self.config.dt_rank_resolved, self.config.d_state
        proj = _linear(self.x_proj, x, cd)
        dt_pre = _f32(proj[..., :dt_rank])
        B = _f32(proj[..., dt_rank:dt_rank + d_state])
        C = _f32(proj[..., dt_rank + d_state:])
        delta = _softplus(self.dt_proj(dt_pre))   # (..., H) per head, fp32
        # Long-context extension (#54): divide the discretization step so per-step decay
        # exp(delta*a) moves toward 1, enlarging the receptive field at inference. Guarded
        # so factor 1.0 (the default) leaves delta byte-identical — training/smoke untouched.
        if self.config.long_ctx_factor != 1.0:
            delta = delta / self.config.long_ctx_factor
        a = -mx.exp(self.A_log)                    # (H,) scalar decay, fp32
        return delta, a, B, C

    def parallel(self, x: Array, seg_ids: Array = None, *,
                 return_state: bool = False,
                 initial_state: Optional[Array] = None,
                 fused: bool | None = None) -> Array | Tuple[Array, Array]:
        """SSD chunked-matmul scan. x: (B, L, d_inner) -> (B, L, d_inner).

        Pads L up to a multiple of the chunk length Q (padded steps carry zero
        input and are trimmed). All decays are exp of non-positive sums, so the
        scan is overflow-safe by construction.

        `seg_ids` (B, L) document ids (chunk-aligned boundaries) makes the scan
        packing-aware (#68): the inter-chunk state carry is masked so recurrent state can't
        bleed across documents. `None` is the original single-segment scan.

        `return_state` (keyword-only, prefill #165) additionally returns the END-OF-SEQUENCE
        SSM state (B, H, P, N) — `new_states[:, -1]`, the entry this scan normally discards
        when it slices `S_enter = new_states[:, :-1]`. It is EXACT even when L is padded up
        to a chunk multiple: a padded step has `delta = 0`, so its log-decay `g = delta * a`
        is 0 (decay `exp(0) = 1`, identity) and its input `Xin = delta * X` is 0 — padded
        tail steps neither contribute nor decay. No `[:L]` trim applies to a state.

        `initial_state` (optional `(B, H, P, N)` fp32, #555) seeds the scan from an
        existing SSM state for stateful suffix prefill."""
        B_, L, d_inner = x.shape
        if (return_state or initial_state is not None) and seg_ids is not None:
            raise NotImplementedError(
                "parallel(..., return_state=True / initial_state!=None) does not support seg_ids: "
                "_chunk_seg_mask leaves row nc (the carry-out row) of decay_chunk "
                "masked to all zeros — precisely because S_enter drops it — so the "
                "carry-out would silently read as zeros. See ModelInterface.prefill.")
        H, P, N = self.config.n_heads, self.config.head_dim, self.config.d_state
        Q = self.config.chunk_size or 64
        cd = _DTYPES[self.config.precision]
        delta, a, Bm, Cm = self._project(x)        # delta (B,L,H); Bm,Cm (B,L,N) — fp32
        # Upcast the head inputs to fp32 so the whole scan (and the pad zeros, which
        # inherit t.dtype) runs in fp32; the output casts back to cd for out_proj.
        X = _f32(x).reshape(B_, L, H, P)

        pad = (-L) % Q
        if pad:
            zc = lambda t, shp: mx.concatenate([t, mx.zeros(shp, dtype=t.dtype)], axis=1)
            X, delta = zc(X, (B_, pad, H, P)), zc(delta, (B_, pad, H))
            Bm, Cm = zc(Bm, (B_, pad, N)), zc(Cm, (B_, pad, N))
        Lp, nc = L + pad, (L + pad) // Q
        g = delta * a                              # (B,Lp,H) log-decay (<= 0)
        Xin = delta[..., None] * X                 # (B,Lp,H,P) input = dt * X

        gc = g.reshape(B_, nc, Q, H).transpose(0, 3, 1, 2)   # (B,H,nc,Q)
        Xc = Xin.reshape(B_, nc, Q, H, P)
        Bc = Bm.reshape(B_, nc, Q, N)
        Cc = Cm.reshape(B_, nc, Q, N)
        Acum = mx.cumsum(gc, axis=-1)                        # (B,H,nc,Q)

        # Fused Metal fast path (#171)
        if fused is None:
            # return_state=True is the prefill inference path (#165, no backward).
            # Training forward_seq uses generic ops unless fused=True is requested
            # because mx.fast.metal_kernel has no autodiff VJP.
            use_fused = return_state and is_metal_fast_available()
        else:
            use_fused = fused and is_metal_fast_available()
        if use_fused and seg_ids is None:
            return fused_chunked_ssd_scan(
                Xc=Xc, Bc=Bc, Cc=Cc, gc=gc, Acum=Acum, X=X, D=self.D,
                B=B_, L=L, Lp=Lp, nc=nc, H=H, P=P, Q=Q, N=N, d_inner=d_inner,
                cd=cd, seg_mask=None, return_state=return_state, segsum_fn=_segsum,
                initial_state=initial_state,
            )

        seg_c = _pad_seg_chunks(seg_ids, B_, Q, nc, pad) if seg_ids is not None else None

        # 1) intra-chunk diagonal block (attention-like, within each chunk)
        Lmask = mx.exp(_segsum(gc))                          # (B,H,nc,Q,Q)
        CB = mx.einsum("bcin,bcjn->bcij", Cc, Bc)            # (B,nc,Q,Q)
        if seg_c is not None:
            intra_mask = (seg_c[:, :, :, None] == seg_c[:, :, None, :]).astype(CB.dtype)
            CB = CB * intra_mask
        Ydiag = mx.einsum("bhcij,bcij,bcjhp->bcihp", Lmask, CB, Xc)
        # 2) each chunk's final state, from that chunk's inputs only
        decay_end = mx.exp(Acum[..., -1:] - Acum)            # (B,H,nc,Q)
        if seg_c is not None:
            end_mask = (seg_c == seg_c[:, :, -1:])[:, None, :, :].astype(decay_end.dtype)
            decay_end = decay_end * end_mask
        states = mx.einsum("bhcj,bcjhp,bcjn->bchpn", decay_end, Xc, Bc)
        # 3) inter-chunk recurrence over the nc chunk-states. The canonical SSD form
        # (Dao & Gu) does this as a matmul against an (nc+1, nc+1) decay matrix rather
        # than a sequential scan: parallel/tensor-core-friendly, at the cost of O(nc^2).
        # nc = ceil(L/Q) is small (16 at poc seq 1024 / Q 64), so the matrix is tiny vs
        # the per-position activations; for very long contexts raise `chunk_size` (Q) to
        # keep nc bounded. (A true O(nc) scan would be slower at these scales.)
        init_s = (
            _f32(initial_state)[:, None]
            if initial_state is not None
            else mx.zeros((B_, 1, H, P, N), dtype=states.dtype)
        )
        states = mx.concatenate([init_s, states], axis=1)
        chunk_tot = mx.pad(Acum[..., -1], [(0, 0), (0, 0), (1, 0)])   # (B,H,nc+1)
        decay_chunk = mx.exp(_segsum(chunk_tot))                      # (B,H,nc+1,nc+1)
        if seg_ids is not None:                                       # #68/#482: cross-doc reset
            seg_mask = _chunk_seg_mask(seg_ids, B_, Q, nc, pad)       # (B,nc+1,nc+1) bool
            decay_chunk = decay_chunk * seg_mask[:, None].astype(decay_chunk.dtype)
        new_states = mx.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
        S_enter = new_states[:, :-1]                                  # (B,nc,H,P,N)
        # 4) off-diagonal output: entering state decayed to each position
        out_decay = mx.exp(Acum)                                      # (B,H,nc,Q)
        if seg_c is not None:
            enter_mask = (seg_c == seg_c[:, :, :1])[:, None, :, :].astype(out_decay.dtype)
            out_decay = out_decay * enter_mask
        Yoff = mx.einsum("bcin,bchpn,bhci->bcihp", Cc, S_enter, out_decay)

        Y = (Ydiag + Yoff).reshape(B_, Lp, H, P)[:, :L]             # (B,L,H,P)
        Y = Y + X[:, :L] * self.D[None, None, :, None]             # skip
        Y = _cast(Y.reshape(B_, L, d_inner), cd)                   # back to compute dtype
        if return_state:
            return Y, new_states[:, -1]                            # (B,H,P,N) fp32 carry-out
        return Y

    def mixing_matrix(self, x: Array) -> Array:
        """Materialize the dense (B, H, L, L) 1-semiseparable mixing matrix M such that
        `einsum('bhij,bjhp->bihp', M, X) == parallel(x)` (X = the head-split input) **in the
        single-segment case** (`seg_ids=None`). This is the matrix the SSD scan applies; the
        distillation `mixing-match` stage (#100) matches it against the teacher's attention
        matrix. Folds in the per-step `delta` scaling and the per-head `D` skip, so it maps the
        RAW (unscaled) input. It does NOT model the packing-aware `seg_ids` path (#68), whose
        masked inter-chunk carry changes the scan; the equality holds only without `seg_ids`.
        Dense O(L^2) — a training-time auxiliary at modest L, not the chunked training path."""
        B_, L, _ = x.shape
        H, N = self.config.n_heads, self.config.d_state
        delta, a, Bm, Cm = self._project(x)        # delta (B,L,H); Bm,Cm (B,L,N) — fp32
        gh = (delta * a).transpose(0, 2, 1)        # (B,H,L) log-decay (<= 0)
        decay = mx.exp(_segsum(gh))                # (B,H,L,L): exp(cumA_i-cumA_j), causal
        CB = mx.einsum("bin,bjn->bij", Cm, Bm)     # (B,L,L) shared B/C group
        delta_col = delta.transpose(0, 2, 1)[:, :, None, :]          # (B,H,1,L) delta_j
        M = decay * CB[:, None] * delta_col                          # (B,H,L,L)
        eye = mx.eye(L, dtype=M.dtype)
        return M + self.D[None, :, None, None] * eye[None, None]     # + D skip on the diagonal

    def recurrence(self, x: Array, state: State, *,
                   fused: bool | None = None) -> Tuple[Array, State]:
        """One timestep. x: (B, d_inner), state h: (B, H, P, N) -> y: (B, d_inner)."""
        B_ = x.shape[0]
        H, P, N = self.config.n_heads, self.config.head_dim, self.config.d_state
        cd = _DTYPES[self.config.precision]
        delta, a, Bm, Cm = self._project(x)        # delta (B,H); Bm,Cm (B,N) — fp32
        Xh = _f32(x).reshape(B_, H, P)             # scan + state stay fp32

        use_fused = (fused if fused is not None else is_metal_fast_available())
        if use_fused:
            return fused_ssm_recurrence(state, delta, a, Xh, Bm, Cm, self.D, B_, H, P, N, cd)

        dA = mx.exp(delta * a)                      # (B,H)
        dBx = (delta[..., None] * Xh)[..., None] * Bm[:, None, None, :]  # (B,H,P,N)
        h = dA[:, :, None, None] * state + dBx      # (B,H,P,N) — fp32 state
        y = mx.sum(h * Cm[:, None, None, :], axis=-1) + Xh * self.D[None, :, None]
        return _cast(y.reshape(B_, -1), cd), h


def _conv_window(x_main: Array, k: int) -> Array:
    """The conv state after consuming `x_main` (B, L, d_inner) — prefill's mirror of what
    `MambaBlock.step` leaves behind (#165).

    `step` keeps `window[:, 1:]` where `window = concat([conv_state, x_main[:, None]])`, so
    after L tokens the state is the LAST `k-1` rows of `x_main` — post-`in_proj`, PRE-conv,
    pre-SiLU. Two edge cases, both live footguns:
      * `L < k-1`: LEFT-zero-pad to (B, k-1, d_inner) — exactly what an initially zeroed
        window plus L pushes leaves behind.
      * `k == 1`: `k-1 == 0` and `x_main[:, -0:]` is the WHOLE array in Python, so the
        empty window must be built explicitly.
    Emitted in fp32 so it is dtype-identical to a stepped window (`init_state` allocates
    fp32 and `concat([fp32, cd])` promotes)."""
    B_, L, di = x_main.shape
    w = k - 1
    if w <= 0:
        return mx.zeros((B_, 0, di), dtype=mx.float32)
    tail = _f32(x_main[:, max(0, L - w):])                   # (B, min(L,w), di)
    missing = w - tail.shape[1]
    if missing:
        tail = mx.concatenate(
            [mx.zeros((B_, missing, di), dtype=tail.dtype), tail], axis=1)
    return tail


class MambaBlock(nn.Module):
    """pre-norm -> input proj -> split main+gate -> causal depthwise conv -> SiLU
    -> selective SSM -> * SiLU(gate) -> output proj, with a residual."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_inner = config.d_inner
        self.norm = RMSNorm(config.d_model)
        self.in_proj = nn.Linear(config.d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(d_inner, d_inner, config.d_conv,
                              groups=d_inner, padding=config.d_conv - 1)
        self.ssm = SelectiveSSM(config)
        self.out_proj = nn.Linear(d_inner, config.d_model, bias=False)

    def _conv_seq(self, x_main: Array, cd) -> Array:
        """Causal depthwise conv in `cd`. fp32 routes to nn.Conv1d verbatim; the
        functional path mirrors the layer's own call (stride/padding/dilation/groups
        pulled from the layer so the two paths can't drift) and adds the bias."""
        if cd == mx.float32:
            return self.conv(x_main)
        c = self.conv
        y = mx.conv1d(x_main.astype(cd), c.weight.astype(cd),
                      c.stride, c.padding, c.dilation, c.groups)
        return y + c.bias.astype(cd)

    def _conv_seq_seg(self, x_main: Array, cd, seg: Array) -> Array:
        """Boundary-aware causal depthwise conv (#68): taps reaching into a previous
        document are zeroed, so the conv window can't bleed across a packed boundary (the
        conv is part of the per-doc recurrent state). `seg` is (B, L). Returns length L,
        matching the full conv exactly within a single document."""
        c = self.conv
        K = self.config.d_conv
        B_, L, _ = x_main.shape
        x = x_main.astype(cd)
        w = c.weight.astype(cd)                     # (d_inner, K, 1) MLX Conv1d layout
        acc = None
        for k in range(K):
            shift = K - 1 - k                       # how far this tap reaches into the past
            wk = w[:, k, 0]                          # (d_inner,)
            if shift == 0:
                xs = x
            elif shift >= L:
                continue                            # tap reaches entirely before the start
            else:
                xs = mx.pad(x[:, :L - shift], [(0, 0), (shift, 0), (0, 0)])   # x[t-shift]
                same = seg[:, shift:] == seg[:, :-shift]                       # (B, L-shift)
                valid = mx.pad(same, [(0, 0), (shift, 0)]).astype(cd)         # 0 across boundary
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:                             # K > L: all taps reach before the start
            acc = mx.zeros((B_, L, x.shape[-1]), dtype=cd)
        return acc + c.bias.astype(cd)

    def forward_seq(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = mx.split(_linear(self.in_proj, xn, cd), 2, axis=-1)   # (B,L,di) each
        # Causal depthwise conv: pad both sides (d_conv-1), keep the first L outputs. With
        # seg_ids the conv is boundary-aware so its window can't cross a packed doc boundary.
        if seg_ids is None:
            xc = self._conv_seq(x_main, cd)[:, :L]
        else:
            xc = self._conv_seq_seg(x_main, cd, mx.array(seg_ids))
        xc = _silu(xc)
        y = self.ssm.parallel(xc, seg_ids)
        y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        return delta if return_delta else (x + delta)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward_seq(x, seg_ids, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        """`forward_seq` plus the (conv_state, ssm_state) pair `step` would have left (#165, #555).

        Same math as `forward_seq` — the only additions are the SSD carry-out state and the
        conv window read off `x_main` (pre-conv), which together are exactly this block's
        `step` state after L tokens."""
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = mx.split(_linear(self.in_proj, xn, cd), 2, axis=-1)   # (B,L,di) each
        if state is not None:
            conv_state, ssm_state = state
            k = self.config.d_conv
            if k > 1:
                x_ext = mx.concatenate([conv_state.astype(cd), x_main.astype(cd)], axis=1)
                c = self.conv
                xc_raw = (
                    mx.conv1d(x_ext, c.weight.astype(cd), c.stride, 0, c.dilation, c.groups)
                    + c.bias.astype(cd)
                )
                new_conv = _f32(x_ext[:, -(k - 1):])
            else:
                xc_raw = self._conv_seq(x_main, cd)[:, :L]
                new_conv = _conv_window(x_main, k)
            xc = _silu(xc_raw)
            y, new_ssm = self.ssm.parallel(
                xc, seg_ids, return_state=True, initial_state=ssm_state, fused=True
            )
        else:
            xc = _silu(self._conv_seq(x_main, cd)[:, :L])
            y, new_ssm = self.ssm.parallel(xc, seg_ids, return_state=True, fused=True)
            new_conv = _conv_window(x_main, self.config.d_conv)
        y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (new_conv, new_ssm)

    def mixing_matrix(self, x: Array) -> Array:
        """This block's head-split SSM mixing matrix (B, H, L, L), for distillation
        `mixing-match` (#100). Runs the block front-end (norm -> in_proj main -> causal conv
        -> SiLU) then materializes the SSM matrix on that input."""
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, _ = mx.split(_linear(self.in_proj, xn, cd), 2, axis=-1)
        xc = _silu(self._conv_seq(x_main, cd)[:, :L])
        return self.ssm.mixing_matrix(xc)

    def step(self, x: Array, state: State, *,
             fused: bool | None = None, return_delta: bool = False) -> Tuple[Array, State]:
        conv_state, ssm_state = state                        # (B,k-1,di), (B,di,ds)
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = mx.split(_linear(self.in_proj, xn, cd), 2, axis=-1)    # (B,di) each

        use_fused = (fused if fused is not None else is_metal_fast_available())
        if use_fused:
            B_ = x.shape[0]
            wk = self.conv.weight[:, :, 0].T
            bias = self.conv.bias
            xc, new_conv = fused_conv_step(
                conv_state, x_main, wk, bias, B_, self.config.d_inner, self.config.d_conv
            )
            y, new_ssm = self.ssm.recurrence(xc, ssm_state, fused=True)
            y = y * _silu(z)
            delta = _linear(self.out_proj, y, cd)
            out = delta if return_delta else (x + delta)
            return out, (new_conv, new_ssm)

        window = mx.concatenate([conv_state, x_main[:, None, :]], axis=1)  # (B,k,di)
        # depthwise conv at this timestep: sum over kernel positions (in cd to match
        # the conv in forward_seq; cast no-ops for fp32).
        wk = self.conv.weight[:, :, 0].T                      # (k, di)
        conv_out = (mx.sum(window.astype(cd) * wk.astype(cd)[None], axis=1)
                    + self.conv.bias.astype(cd))              # (B, di)
        xc = _silu(conv_out)
        y, new_ssm = self.ssm.recurrence(xc, ssm_state, fused=False)
        y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (window[:, 1:], new_ssm)


# --------------------------------------------------------------------------- #
# Hybrid attention (#67): causal MHA with RoPE, parity-exact forward/step.
# --------------------------------------------------------------------------- #
def _rope_cos_sin(positions: Array, head_dim: int, base: float = 10000.0) -> Tuple[Array, Array]:
    """RoPE cos/sin for absolute `positions` (fp32). Computed on the fly (no stored
    buffer) so nothing extra lands in the parameter tree. Returns (T, head_dim) each."""
    half = head_dim // 2
    inv_freq = mx.exp(-math.log(float(base)) * mx.arange(0, half, dtype=mx.float32) / half)
    ang = positions.astype(mx.float32)[:, None] * inv_freq[None, :]   # (T, half)
    cos = mx.concatenate([mx.cos(ang), mx.cos(ang)], axis=-1)         # (T, head_dim)
    sin = mx.concatenate([mx.sin(ang), mx.sin(ang)], axis=-1)
    return cos, sin


def _rotate_half(x: Array) -> Array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(x: Array, cos: Array, sin: Array) -> Array:
    # x: (B, H, T, Dh); cos/sin: (T, Dh) -> broadcast over (B, H).
    cos = cos[None, None]
    sin = sin[None, None]
    return x * cos + _rotate_half(x) * sin


# --------------------------------------------------------------------------- #
# Phase-Rotated Trapezoidal GDN-2 (#464, Option C): decoupled erase/write
# delta-rule recurrent mixer with chunkwise WY parallel scan.
# --------------------------------------------------------------------------- #
def _invert_unit_lower_tri(M: Array) -> Array:
    """Exact inverse of (I + M) for strictly lower-triangular M (..., Q, Q) in fp32.

    Uses block-recursive Schur complement in O(log Q) batched matmuls. Every
    intermediate matrix is a sub-block of (I + M)^{-1} itself, staying O(1)-bounded
    (avoiding Neumann-series M^k overflow when keys align and b -> 2).
    """
    Q = M.shape[-1]
    if Q == 1:
        return mx.ones_like(M)
    P = 1 << (Q - 1).bit_length()
    if P != Q:
        pad = [(0, 0)] * (M.ndim - 2) + [(0, P - Q), (0, P - Q)]
        M_pad = mx.pad(M, pad)
    else:
        M_pad = M
    batch_shape = M_pad.shape[:-2]
    T_blk = mx.ones(batch_shape + (P, 1, 1), dtype=M.dtype)
    s = 1
    while s < P:
        nb = P // (2 * s)
        T_pairs = T_blk.reshape(batch_shape + (nb, 2, s, s))
        T11 = T_pairs[..., 0, :, :]
        T22 = T_pairs[..., 1, :, :]
        M21 = mx.stack(
            [M_pad[..., (2 * i + 1) * s : (2 * i + 2) * s, (2 * i) * s : (2 * i + 1) * s]
             for i in range(nb)],
            axis=-3,
        )
        T21 = -mx.matmul(mx.matmul(T22, M21), T11)
        zeros = mx.zeros_like(T11)
        top = mx.concatenate([T11, zeros], axis=-1)
        bot = mx.concatenate([T21, T22], axis=-1)
        T_blk = mx.concatenate([top, bot], axis=-2)
        s *= 2
    return T_blk[..., 0, :Q, :Q]


def _gdn2_rope_cos_sin_batched(positions: Array, head_dim: int) -> Tuple[Array, Array]:
    """RoPE cos/sin for batched positions `(B, L)` or `(B,)` in fp32."""
    half = head_dim // 2
    inv_freq = mx.exp(-math.log(10000.0) * mx.arange(0, half, dtype=mx.float32) / half)
    ang = positions.astype(mx.float32)[..., None] * inv_freq
    cos = mx.concatenate([mx.cos(ang), mx.cos(ang)], axis=-1)
    sin = mx.concatenate([mx.sin(ang), mx.sin(ang)], axis=-1)
    return cos, sin


def _safe_l2_norm(x: Array, eps: float = 1e-6) -> Array:
    """Overflow-safe L2 normalization along the last dimension (#484).

    Rescales by a stop-gradient `scale = max(max(|x|), 1.0)` so normal-range
    inputs (`max(|x|) <= 1.0`) remain bit-identical to `x / sqrt(sum(x^2) + eps)`
    while extreme magnitudes (`|x| > 1.84e19`) avoid fp32 `x * x` overflow and
    keep exact finite gradients.
    """
    scale = mx.stop_gradient(mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1.0))
    xs = x / scale
    eps_scaled = (eps / scale) / scale
    return xs / mx.sqrt(mx.sum(xs * xs, axis=-1, keepdims=True) + eps_scaled)


class GDN2Block(nn.Module):
    """Phase-Rotated Trapezoidal Gated DeltaNet-2 recurrent block (#464, Option C).

    Drop-in for `MambaBlock`: same `forward_seq`, `forward_prefill`, and `step`
    interface, plus per-batch `reset_mask` support on `step`.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.gdn_n_heads_resolved
        self.head_dim = config.gdn_head_dim
        self.d_gdn = config.gdn_d_inner
        self.conv_width = config.gdn_conv_width
        self.use_rope = config.gdn_use_rope_phase
        self.use_trapezoidal = config.gdn_use_trapezoidal

        self.norm = RMSNorm(config.d_model)
        self.qkv_proj = nn.Linear(config.d_model, 3 * self.d_gdn, bias=False)
        self.g_proj = nn.Linear(config.d_model, self.d_gdn, bias=False)
        self.alpha_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        self.b_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        self.w_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        # Positive decay bias (~0.88 retention), unit erase/write bias (b0=w0=1.0).
        self.alpha_proj.bias = mx.full((self.n_heads,), 2.0)
        self.b_proj.bias = mx.zeros((self.n_heads,))
        self.w_proj.bias = mx.zeros((self.n_heads,))
        if self.use_trapezoidal:
            self.gamma_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
            self.gamma_proj.bias = mx.full((self.n_heads,), -2.0)

        self.conv = nn.Conv1d(
            3 * self.d_gdn,
            3 * self.d_gdn,
            self.conv_width,
            groups=3 * self.d_gdn,
            padding=self.conv_width - 1,
        )
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_gdn, config.d_model, bias=False)

    def _conv_seq(self, qkv: Array, cd) -> Array:
        if cd == mx.float32:
            return self.conv(qkv)
        c = self.conv
        y = mx.conv1d(qkv.astype(cd), c.weight.astype(cd),
                      c.stride, c.padding, c.dilation, c.groups)
        return y + c.bias.astype(cd)

    def _conv_seq_seg(self, qkv: Array, cd, seg: Array) -> Array:
        c = self.conv
        K = self.conv_width
        B_, L, _ = qkv.shape
        x = qkv.astype(cd)
        w = c.weight.astype(cd)
        acc = None
        for k in range(K):
            shift = K - 1 - k
            wk = w[:, k, 0]
            if shift == 0:
                xs = x
            elif shift >= L:
                continue
            else:
                xs = mx.pad(x[:, : L - shift], [(0, 0), (shift, 0), (0, 0)])
                same = seg[:, shift:] == seg[:, :-shift]
                valid = mx.pad(same, [(0, 0), (shift, 0)]).astype(cd)
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:
            acc = mx.zeros((B_, L, x.shape[-1]), dtype=cd)
        return acc + c.bias.astype(cd)

    def _chunkwise_scan(
        self,
        q: Array,
        k: Array,
        v_bar: Array,
        alpha: Array,
        b: Array,
        w: Array,
        seg: Array = None,
        *,
        initial_state: Optional[Array] = None,
    ) -> Tuple[Array, Array]:
        """Chunkwise WY parallel GDN-2 scan in fp32.

        Inputs:
          q, k, v_bar: (B, L, H, D) fp32
          alpha, b, w: (B, L, H) fp32
          seg: optional (B, L) int
        Returns:
          y: (B, L, H, D) fp32
          S: (B, H, D, D) fp32 carry-out state at position L-1
        """
        B_, L, H, D = q.shape
        Q = self.config.chunk_size or 64
        if L < Q:
            Q = 1 << (L - 1).bit_length()
        rem = L % Q
        pad_len = (Q - rem) if rem else 0
        if pad_len:
            q = mx.pad(q, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            v_bar = mx.pad(v_bar, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            # Identity on padded steps: alpha=1, b=0, w=0 -> S unchanged.
            alpha = mx.concatenate([alpha, mx.ones((B_, pad_len, H), dtype=mx.float32)], axis=1)
            b = mx.pad(b, [(0, 0), (0, pad_len), (0, 0)])
            w = mx.pad(w, [(0, 0), (0, pad_len), (0, 0)])
            if seg is not None:
                seg = mx.concatenate([seg, mx.full((B_, pad_len), -1, dtype=seg.dtype)], axis=1)

        L_pad = L + pad_len
        n_chunks = L_pad // Q
        # Transpose to (B, H, n_chunks, Q, ...)
        q_c = q.reshape(B_, n_chunks, Q, H, D).transpose(0, 3, 1, 2, 4)
        k_c = k.reshape(B_, n_chunks, Q, H, D).transpose(0, 3, 1, 2, 4)
        v_c = v_bar.reshape(B_, n_chunks, Q, H, D).transpose(0, 3, 1, 2, 4)
        g_c = mx.log(mx.clip(alpha, 1e-6, 1.0)).reshape(B_, n_chunks, Q, H).transpose(0, 3, 1, 2)
        b_c = b.reshape(B_, n_chunks, Q, H).transpose(0, 3, 1, 2)
        w_c = w.reshape(B_, n_chunks, Q, H).transpose(0, 3, 1, 2)

        idx_q = mx.arange(Q)
        tril_strict = idx_q[:, None] > idx_q[None, :]        # (Q, Q)
        tril_inc = idx_q[:, None] >= idx_q[None, :]          # (Q, Q)

        if seg is None:
            Gamma = mx.cumsum(g_c, axis=-1)                  # (B, H, C, Q)
            decay_diff = Gamma[..., :, None] - Gamma[..., None, :]
            exp_diff_strict = mx.where(tril_strict, mx.exp(mx.clip(decay_diff, -60.0, 0.0)), 0.0)
            exp_diff_inc = mx.where(tril_inc, mx.exp(mx.clip(decay_diff, -60.0, 0.0)), 0.0)
            kk = mx.matmul(k_c, k_c.transpose(0, 1, 2, 4, 3))    # (B, H, C, Q, Q)
            M = (b_c[..., :, None] * exp_diff_strict) * kk
            T = _invert_unit_lower_tri(M)                        # (B, H, C, Q, Q)
            exp_Gamma = mx.exp(Gamma)                            # (B, H, C, Q)
            Uv_all = mx.matmul(T, w_c[..., :, None] * v_c)       # (B, H, C, Q, D)
            Wk_all = mx.matmul(T, (b_c * exp_Gamma)[..., :, None] * k_c)
            qk = mx.matmul(q_c, k_c.transpose(0, 1, 2, 4, 3))
            A_all = qk * exp_diff_inc                            # (B, H, C, Q, Q)
            end_decay = mx.exp(mx.clip(Gamma[..., -1:] - Gamma, -60.0, 0.0))
            k_end = k_c * end_decay[..., :, None]                # (B, H, C, Q, D)
            q_scaled = q_c * exp_Gamma[..., :, None]             # (B, H, C, Q, D)
            chunk_decay = mx.exp(Gamma[..., -1])                 # (B, H, C)

            S = (
                _f32(initial_state)
                if initial_state is not None
                else mx.zeros((B_, H, D, D), dtype=mx.float32)
            )
            ys = []
            for c_idx in range(n_chunks):
                U = Uv_all[:, :, c_idx] - mx.matmul(Wk_all[:, :, c_idx], S)
                y_c = mx.matmul(q_scaled[:, :, c_idx], S) + mx.matmul(A_all[:, :, c_idx], U)
                ys.append(y_c)
                S = (
                    chunk_decay[:, :, c_idx][..., None, None] * S
                    + mx.matmul(k_end[:, :, c_idx].transpose(0, 1, 3, 2), U)
                )
            y_out = mx.stack(ys, axis=2)                         # (B, H, C, Q, D)
        else:
            seg_c = seg.reshape(B_, n_chunks, Q)                 # (B, C, Q)
            same_seg = seg_c[:, :, :, None] == seg_c[:, :, None, :]  # (B, C, Q, Q)
            mask_strict = (same_seg & tril_strict)[:, None]      # (B, 1, C, Q, Q)
            mask_inc = (same_seg & tril_inc)[:, None]            # (B, 1, C, Q, Q)
            Gamma = mx.matmul(mask_inc.astype(mx.float32), g_c[..., :, None])[..., 0]
            decay_diff = Gamma[..., :, None] - Gamma[..., None, :]
            exp_diff_strict = mx.where(mask_strict, mx.exp(mx.clip(decay_diff, -60.0, 0.0)), 0.0)
            exp_diff_inc = mx.where(mask_inc, mx.exp(mx.clip(decay_diff, -60.0, 0.0)), 0.0)
            kk = mx.matmul(k_c, k_c.transpose(0, 1, 2, 4, 3))
            M = (b_c[..., :, None] * exp_diff_strict) * kk
            T = _invert_unit_lower_tri(M)
            Uv_all = mx.matmul(T, w_c[..., :, None] * v_c)
            qk = mx.matmul(q_c, k_c.transpose(0, 1, 2, 4, 3))
            A_all = qk * exp_diff_inc
            end_same = (seg_c == seg_c[:, :, -1:])[:, None].astype(mx.float32)
            end_decay = mx.exp(mx.clip(Gamma[..., -1:] - Gamma, -60.0, 0.0)) * end_same
            k_end = k_c * end_decay[..., :, None]

            S = mx.zeros((B_, H, D, D), dtype=mx.float32)
            prev_last_seg = mx.full((B_,), -2, dtype=seg.dtype)
            ys = []
            for c_idx in range(n_chunks):
                sc = seg_c[:, c_idx]                             # (B, Q)
                cont = (sc == prev_last_seg[:, None])[:, None, :].astype(mx.float32)  # (B, 1, Q)
                exp_Gamma_in = mx.exp(Gamma[:, :, c_idx]) * cont
                Wk = mx.matmul(T[:, :, c_idx], (b_c[:, :, c_idx] * exp_Gamma_in)[..., :, None] * k_c[:, :, c_idx])
                U = Uv_all[:, :, c_idx] - mx.matmul(Wk, S)
                y_c = mx.matmul(q_c[:, :, c_idx] * exp_Gamma_in[..., :, None], S) + mx.matmul(A_all[:, :, c_idx], U)
                ys.append(y_c)
                S = (
                    exp_Gamma_in[..., -1][..., None, None] * S
                    + mx.matmul(k_end[:, :, c_idx].transpose(0, 1, 3, 2), U)
                )
                prev_last_seg = sc[:, -1]
            y_out = mx.stack(ys, axis=2)

        y_out = y_out.transpose(0, 2, 3, 1, 4).reshape(B_, L_pad, H, D)[:, :L]
        return y_out, S

    def _run_seq(self, x: Array, seg_ids: Array = None, *, return_state: bool = False,
                 state: Optional[State] = None, return_delta: bool = False):
        if (return_state or state is not None) and seg_ids is not None:
            raise NotImplementedError("GDN2Block.forward_prefill does not support seg_ids")
        B_, L, _ = x.shape
        H, D = self.n_heads, self.head_dim
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)

        qkv_pre = _linear(self.qkv_proj, xn, cd)                 # (B, L, 3*d_gdn)
        g_gate = _linear(self.g_proj, xn, cd)                    # (B, L, d_gdn)
        alpha = mx.sigmoid(_f32(_linear(self.alpha_proj, xn, cd)))
        b = 2.0 * mx.sigmoid(_f32(_linear(self.b_proj, xn, cd)))
        w = 2.0 * mx.sigmoid(_f32(_linear(self.w_proj, xn, cd)))
        gamma = mx.sigmoid(_f32(_linear(self.gamma_proj, xn, cd))) if self.use_trapezoidal else None

        seg = mx.array(seg_ids) if seg_ids is not None else None
        if state is not None:
            conv_state_in, S_in, prev_v_in, pos_offset_in = state
            if self.conv_width > 1:
                qkv_ext = mx.concatenate([conv_state_in.astype(cd), qkv_pre.astype(cd)], axis=1)
                c = self.conv
                qkv_conv = (
                    mx.conv1d(qkv_ext, c.weight.astype(cd), c.stride, 0, c.dilation, c.groups)
                    + c.bias.astype(cd)
                )
                new_conv_state = _f32(qkv_ext[:, -(self.conv_width - 1):])
            else:
                qkv_conv = self._conv_seq(qkv_pre, cd)[:, :L]
                new_conv_state = _conv_window(qkv_pre, self.conv_width)
        else:
            S_in = None
            prev_v_in = None
            pos_offset_in = None
            if seg is None:
                qkv_conv = self._conv_seq(qkv_pre, cd)[:, :L]
            else:
                qkv_conv = self._conv_seq_seg(qkv_pre, cd, seg)
            new_conv_state = _conv_window(qkv_pre, self.conv_width) if return_state else None
        qkv = _f32(_silu(qkv_conv))
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B_, L, H, D)
        k = k.reshape(B_, L, H, D)
        v = v.reshape(B_, L, H, D)

        # Per-head L2 normalization on q, k (spectral stability of delta-rule).
        q = _safe_l2_norm(q, eps=1e-6)
        k = _safe_l2_norm(k, eps=1e-6)

        if self.use_rope:
            idx = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :], (B_, L))
            if pos_offset_in is not None:
                pos = pos_offset_in.astype(mx.int32)[:, None] + idx
            elif seg is None:
                pos = idx
            else:
                is_start = mx.concatenate(
                    [mx.ones((B_, 1), dtype=mx.bool_), seg[:, 1:] != seg[:, :-1]], axis=1
                )
                doc_start = mx.cummax(mx.where(is_start, idx, 0), axis=1)
                pos = idx - doc_start
            cos, sin = _gdn2_rope_cos_sin_batched(pos, D)        # (B, L, D)
            cos = cos[:, :, None, :]
            sin = sin[:, :, None, :]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin

        if self.use_trapezoidal:
            if prev_v_in is not None:
                v_prev = mx.concatenate([_f32(prev_v_in)[:, None], v[:, :-1]], axis=1)
            else:
                v_prev = mx.pad(v[:, :-1], [(0, 0), (1, 0), (0, 0), (0, 0)])
                if seg is not None:
                    same_prev = mx.concatenate(
                        [mx.zeros((B_, 1), dtype=mx.bool_), seg[:, 1:] == seg[:, :-1]], axis=1
                    )
                    v_prev = v_prev * same_prev[:, :, None, None].astype(mx.float32)
            v_bar = (1.0 - gamma[..., None]) * v + gamma[..., None] * v_prev
        else:
            v_bar = v

        y, S_last = self._chunkwise_scan(q, k, v_bar, alpha, b, w, seg=seg, initial_state=S_in)
        y = self.out_norm(y).reshape(B_, L, self.d_gdn)
        y = _cast(y, cd) * _silu(g_gate)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        if not return_state:
            return out
        prev_v_state = v[:, -1] if self.use_trapezoidal else mx.zeros((B_, 0), dtype=mx.float32)
        pos_state = (
            pos_offset_in.astype(mx.int32) + L
            if pos_offset_in is not None
            else mx.full((B_,), L, dtype=mx.int32)
        )
        return out, (new_conv_state, S_last, prev_v_state, pos_state)

    def forward_seq(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        return self._run_seq(x, seg_ids, return_state=False, return_delta=return_delta)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self._run_seq(x, seg_ids, return_state=False, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        return self._run_seq(x, seg_ids, return_state=True, state=state, return_delta=return_delta)

    def step(
        self,
        x: Array,
        state: State,
        *,
        reset_mask: Array = None,
        fused: bool | None = None,
        return_delta: bool = False,
    ) -> Tuple[Array, State]:
        conv_state, S_state, prev_v, pos_offset = state
        B_ = x.shape[0]
        H, D = self.n_heads, self.head_dim
        cd = _DTYPES[self.config.precision]

        if reset_mask is not None:
            rm = mx.array(reset_mask, dtype=mx.bool_).reshape(B_)
            conv_state = mx.where(rm[:, None, None], mx.zeros_like(conv_state), conv_state)
            S_state = mx.where(rm[:, None, None, None], mx.zeros_like(S_state), S_state)
            if self.use_trapezoidal:
                prev_v = mx.where(rm[:, None, None], mx.zeros_like(prev_v), prev_v)
            pos_offset = mx.where(rm, mx.zeros_like(pos_offset), pos_offset)

        xn = self.norm(x)
        qkv_pre = _linear(self.qkv_proj, xn, cd)                 # (B, 3*d_gdn)
        g_gate = _linear(self.g_proj, xn, cd)                    # (B, d_gdn)
        alpha = mx.sigmoid(_f32(_linear(self.alpha_proj, xn, cd)))   # (B, H)
        b = 2.0 * mx.sigmoid(_f32(_linear(self.b_proj, xn, cd)))     # (B, H)
        w = 2.0 * mx.sigmoid(_f32(_linear(self.w_proj, xn, cd)))     # (B, H)
        gamma = mx.sigmoid(_f32(_linear(self.gamma_proj, xn, cd))) if self.use_trapezoidal else None

        use_fused = (fused if fused is not None else is_metal_fast_available()) and D <= 256
        wk = self.conv.weight[:, :, 0].T                         # (K, 3*d_gdn)
        if use_fused:
            qkv, new_conv_state = fused_conv_step(
                conv_state, qkv_pre, wk, self.conv.bias, B_, 3 * self.d_gdn, self.conv_width
            )
        else:
            window = mx.concatenate([conv_state, qkv_pre[:, None, :]], axis=1)  # (B, K, 3*d_gdn)
            conv_out = (mx.sum(window.astype(cd) * wk.astype(cd)[None], axis=1)
                        + self.conv.bias.astype(cd))
            qkv = _f32(_silu(conv_out))
            new_conv_state = window[:, 1:]

        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B_, H, D)
        k = k.reshape(B_, H, D)
        v = v.reshape(B_, H, D)

        q = _safe_l2_norm(q, eps=1e-6)
        k = _safe_l2_norm(k, eps=1e-6)

        if self.use_rope:
            cos, sin = _gdn2_rope_cos_sin_batched(pos_offset, D)  # (B, D)
            cos = cos[:, None, :]
            sin = sin[:, None, :]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin

        if self.use_trapezoidal:
            v_bar = (1.0 - gamma[..., None]) * v + gamma[..., None] * prev_v
            new_prev_v = v
        else:
            v_bar = v
            new_prev_v = prev_v

        if use_fused:
            y, S_new = fused_gdn2_recurrence(S_state, q, k, v_bar, alpha, b, w, B_, H, D)
        else:
            S_hat = alpha[..., None, None] * _f32(S_state)            # (B, H, D, D)
            # S_hat^T @ k -> (B, H, D)
            Sk = mx.sum(S_hat * k[..., :, None], axis=-2)
            u = w[..., None] * v_bar - b[..., None] * Sk              # (B, H, D)
            S_new = S_hat + k[..., :, None] * u[..., None, :]         # (B, H, D, D)
            y = mx.sum(S_new * q[..., :, None], axis=-2)              # (B, H, D)

        y = self.out_norm(y).reshape(B_, self.d_gdn)
        y = _cast(y, cd) * _silu(g_gate)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (new_conv_state, S_new, new_prev_v, pos_offset + 1)


def _softmax_lastdim(scores: Array) -> Array:
    scores = scores - mx.max(scores, axis=-1, keepdims=True)
    w = mx.exp(scores)
    return w / mx.sum(w, axis=-1, keepdims=True)


def _quantize_kv8(x: Array) -> Array:
    """Per-token per-head symmetric INT8 fake-quantization for KV8 cache (#462)."""
    x32 = _f32(x)
    absmax = mx.max(mx.abs(x32), axis=-1, keepdims=True)
    scale = mx.maximum(absmax, 1e-7) / 127.0
    q = mx.clip(mx.round(x32 / scale), -127.0, 127.0)
    return q * scale


class AttentionBlock(nn.Module):
    """Pre-norm causal multi-head attention with RoPE (the hybrid's attention layer).

    Drop-in for MambaBlock: same `forward_seq(x)->x` (training) and
    `step(x, state)->(x, state)` (inference) contract. State is a (k_cache, v_cache)
    pair, each (B, H, T, Dh), grown one token per `step` — a 2-tuple of arrays, so the
    model's state plumbing (init/clone) treats it exactly like the Mamba (conv, ssm)
    pair. Scores/softmax run in fp32 (qkv/o_proj GEMMs in compute dtype) so forward and
    step agree at the fp32 ~1e-4 parity tolerance."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.use_mla = bool(config.use_mla)
        self.H = config.n_attn_heads_resolved
        self.H_kv = config.n_kv_heads_resolved
        self.Dh = config.attn_head_dim
        self.n_rep = self.H // self.H_kv
        self.use_qk_norm = bool(config.attn_qk_norm)
        self.use_output_gate = bool(config.attn_output_gate)
        self.kv_cache_bits = config.kv_cache_bits
        d_attn = self.H * self.Dh
        d_kv = self.H_kv * self.Dh
        self.norm = RMSNorm(config.d_model)
        if self.use_mla:
            self.dc = config.mla_latent_dim_resolved
            self.dr = config.mla_rope_dim_resolved
            self.w_dkv = nn.Linear(config.d_model, self.dc, bias=False)
            self.w_uk = nn.Linear(self.dc, d_attn, bias=False)
            self.w_uv = nn.Linear(self.dc, d_attn, bias=False)
            self.w_kr = nn.Linear(config.d_model, self.dr, bias=False)
            self.q_proj = nn.Linear(config.d_model, d_attn, bias=False)
            self.q_rope_proj = nn.Linear(config.d_model, self.H * self.dr, bias=False)
        else:
            self.qkv_proj = nn.Linear(config.d_model, d_attn + 2 * d_kv, bias=False)
            if self.use_qk_norm:
                self.q_norm = RMSNorm(self.Dh)
                self.k_norm = RMSNorm(self.Dh)
        if self.use_output_gate:
            self.g_proj = nn.Linear(config.d_model, d_attn, bias=False)
        self.o_proj = nn.Linear(d_attn, config.d_model, bias=False)
        self.rope_base = float(config.rope_base)
        # Opt-in MuonClip / telemetry QK-clip max pre-softmax logit tracking (#483,
        # mirrors cuda_backend.AttentionBlock). Strictly opt-in via
        # `set_qk_clip_tracking(True)` so lazy MLX graphs never accumulate unboundedly
        # when `config.qk_clip_threshold is not None`. Leading underscore keeps
        # `_qk_max_logits` excluded from `parameters()` via `nn.Module.valid_parameter_filter`.
        self._track_qk_max: bool = False
        self._qk_max_logits: Optional[Array] = None

    def set_qk_clip_tracking(self, flag: bool) -> None:
        self._track_qk_max = bool(flag)
        if not self._track_qk_max:
            self._qk_max_logits = None

    def pop_qk_max_logits(self) -> Optional[Array]:
        out = self._qk_max_logits
        self._qk_max_logits = None
        return out

    def _record_qk_max_scores(self, scores: Array) -> None:
        """Record per-head max pre-softmax causal attention logit from masked `scores`."""
        head_max = mx.max(mx.stop_gradient(scores), axis=(0, 2, 3))
        if self._qk_max_logits is None:
            self._qk_max_logits = head_max
        else:
            self._qk_max_logits = mx.maximum(self._qk_max_logits, head_max)

    @property
    def W_DKV(self):
        return self.w_dkv

    @property
    def W_UK(self):
        return self.w_uk

    @property
    def W_UV(self):
        return self.w_uv

    @property
    def W_KR(self):
        return self.w_kr

    @property
    def w_q(self):
        return self.q_proj

    @property
    def W_Q(self):
        return self.q_proj

    @property
    def w_qr(self):
        return self.q_rope_proj

    @property
    def W_QR(self):
        return self.q_rope_proj

    def _qkv(self, xn: Array, cd):
        B = xn.shape[0]
        T = xn.shape[1] if xn.ndim == 3 else 1
        qkv = _linear(self.qkv_proj, xn, cd)                 # (B,[T,]d_attn + 2*d_kv)
        d_attn = self.H * self.Dh
        d_kv = self.H_kv * self.Dh
        q = qkv[..., :d_attn]
        k = qkv[..., d_attn:d_attn + d_kv]
        v = qkv[..., d_attn + d_kv:]
        q = _f32(q).reshape(B, T, self.H, self.Dh).transpose(0, 2, 1, 3)
        k = _f32(k).reshape(B, T, self.H_kv, self.Dh).transpose(0, 2, 1, 3)
        v = _f32(v).reshape(B, T, self.H_kv, self.Dh).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q = _f32(self.q_norm(q))
            k = _f32(self.k_norm(k))
        return q, k, v

    def _apply_output_gate(self, out: Array, xn: Array, cd) -> Array:
        if not self.use_output_gate:
            return out
        gate = _f32(_linear(self.g_proj, xn, cd))
        return _f32(out) * mx.sigmoid(gate)

    def _forward_seq_mla(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        cd = _DTYPES[self.config.precision]
        B, L = x.shape[0], x.shape[1]
        xn = self.norm(x)
        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, L, self.H, self.Dh).transpose(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, L, self.H, self.dr).transpose(0, 2, 1, 3)
        cos, sin = _rope_cos_sin(mx.arange(L), self.dr, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_kv = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_kv = _cast(_quantize_kv8(c_kv), cd)
        kc = _linear(self.w_uk, c_kv, cd)
        kc = _f32(kc).reshape(B, L, self.H, self.Dh).transpose(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv, cd)
        v = _f32(v).reshape(B, L, self.H, self.Dh).transpose(0, 2, 1, 3)

        kr = _linear(self.w_kr, xn, cd)
        kr = _f32(kr).reshape(B, 1, L, self.dr)
        kr = _apply_rope(kr, cos, sin)
        if self.kv_cache_bits == 8:
            kr = _quantize_kv8(kr)

        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        scores_c = qc @ kc.transpose(0, 1, 3, 2)
        scores_r = qr @ kr.transpose(0, 1, 3, 2)
        scores = (scores_c + scores_r) * scale

        causal = mx.tril(mx.ones((L, L), dtype=mx.bool_))
        if seg_ids is None:
            scores = mx.where(causal, scores, mx.array(float("-inf"), dtype=scores.dtype))
        else:
            seg = mx.array(seg_ids)
            same = seg[:, :, None] == seg[:, None, :]
            allow = causal[None] & same
            scores = mx.where(allow[:, None], scores, mx.array(float("-inf"), dtype=scores.dtype))

        if self._track_qk_max:
            self._record_qk_max_scores(scores)
        out = _softmax_lastdim(scores) @ v
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return delta if return_delta else (x + delta)

    def _forward_prefill_mla(self, x: Array, seg_ids: Array = None, *,
                             state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        cd = _DTYPES[self.config.precision]
        B, L = x.shape[0], x.shape[1]
        t0 = 0
        c_kv_prev = k_r_prev = None
        if state is not None:
            c_kv_prev, k_r_prev = state
            t0 = int(c_kv_prev.shape[2])
        xn = self.norm(x)
        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, L, self.H, self.Dh).transpose(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, L, self.H, self.dr).transpose(0, 2, 1, 3)
        cos, sin = _rope_cos_sin(mx.arange(t0, t0 + L), self.dr, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_kv = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_kv = _cast(_quantize_kv8(c_kv), cd)
        c_kv_f32 = _f32(c_kv).reshape(B, 1, L, self.dc)

        kr = _linear(self.w_kr, xn, cd)
        kr = _f32(kr).reshape(B, 1, L, self.dr)
        kr = _apply_rope(kr, cos, sin)
        if self.kv_cache_bits == 8:
            kr = _quantize_kv8(kr)

        if c_kv_prev is not None:
            c_kv_cache = mx.concatenate([c_kv_prev, c_kv_f32], axis=2)
            k_r_cache = mx.concatenate([k_r_prev, kr], axis=2)
        else:
            c_kv_cache = c_kv_f32
            k_r_cache = kr

        total_len = t0 + L
        c_kv_flat = c_kv_cache.reshape(B, total_len, self.dc)
        kc = _linear(self.w_uk, c_kv_flat, cd)
        kc = _f32(kc).reshape(B, total_len, self.H, self.Dh).transpose(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv_flat, cd)
        v = _f32(v).reshape(B, total_len, self.H, self.Dh).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        scores_c = qc @ kc.transpose(0, 1, 3, 2)
        scores_r = qr @ k_r_cache.transpose(0, 1, 3, 2)
        scores = (scores_c + scores_r) * scale

        if t0 == 0:
            causal = mx.tril(mx.ones((L, L), dtype=mx.bool_))
        else:
            qi = mx.arange(L)[:, None]
            kj = mx.arange(total_len)[None, :]
            causal = kj <= (t0 + qi)
        scores = mx.where(causal, scores, mx.array(float("-inf"), dtype=scores.dtype))
        out = _softmax_lastdim(scores) @ v
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (c_kv_cache, k_r_cache)

    def _step_mla(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        cd = _DTYPES[self.config.precision]
        c_kv_cache, k_r_cache = state
        t = c_kv_cache.shape[2]
        B = x.shape[0]
        xn = self.norm(x)

        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, 1, self.H, self.Dh).transpose(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, 1, self.H, self.dr).transpose(0, 2, 1, 3)
        cos, sin = _rope_cos_sin(mx.arange(t, t + 1), self.dr, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_t = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_t = _cast(_quantize_kv8(c_t), cd)
        c_t_f32 = _f32(c_t).reshape(B, 1, 1, self.dc)
        kr_t = _linear(self.w_kr, xn, cd)
        kr_t_f32 = _f32(kr_t).reshape(B, 1, 1, self.dr)
        kr_t_f32 = _apply_rope(kr_t_f32, cos, sin)
        if self.kv_cache_bits == 8:
            kr_t_f32 = _quantize_kv8(kr_t_f32)

        c_kv_cache = mx.concatenate([c_kv_cache, c_t_f32], axis=2)
        k_r_cache = mx.concatenate([k_r_cache, kr_t_f32], axis=2)

        c_kv_flat = c_kv_cache.reshape(B, t + 1, self.dc)
        kc = _linear(self.w_uk, c_kv_flat, cd)
        kc = _f32(kc).reshape(B, t + 1, self.H, self.Dh).transpose(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv_flat, cd)
        v = _f32(v).reshape(B, t + 1, self.H, self.Dh).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        scores_c = qc @ kc.transpose(0, 1, 3, 2)
        scores_r = qr @ k_r_cache.transpose(0, 1, 3, 2)
        scores = (scores_c + scores_r) * scale

        out = _softmax_lastdim(scores) @ v
        out = out.transpose(0, 2, 1, 3).reshape(B, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (c_kv_cache, k_r_cache)

    def forward_seq(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        if self.use_mla:
            return self._forward_seq_mla(x, seg_ids, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        L = x.shape[1]
        xn = self.norm(x)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,L,Dh), k/v:(B,H_kv,L,Dh) fp32
        cos, sin = _rope_cos_sin(mx.arange(L), self.Dh, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        k_attn = mx.repeat(k, self.n_rep, axis=1) if self.n_rep > 1 else k
        v_attn = mx.repeat(v, self.n_rep, axis=1) if self.n_rep > 1 else v
        scores = (q @ k_attn.transpose(0, 1, 3, 2)) / math.sqrt(self.Dh)   # (B,H,L,L)
        causal = mx.tril(mx.ones((L, L), dtype=mx.bool_))
        if seg_ids is None:
            scores = mx.where(causal, scores, mx.array(float("-inf"), dtype=scores.dtype))
        else:
            # Block-diagonal: a token only attends within its own document (#68). Exact for
            # arbitrary boundaries (attention needs no chunk-alignment, unlike the SSM scan).
            seg = mx.array(seg_ids)
            same = seg[:, :, None] == seg[:, None, :]        # (B,L,L)
            allow = causal[None] & same                      # (B,L,L)
            scores = mx.where(allow[:, None], scores,
                              mx.array(float("-inf"), dtype=scores.dtype))
        if self._track_qk_max:
            self._record_qk_max_scores(scores)
        out = _softmax_lastdim(scores) @ v_attn              # (B,H,L,Dh)
        out = out.transpose(0, 2, 1, 3).reshape(x.shape[0], L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return delta if return_delta else (x + delta)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward_seq(x, seg_ids, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        """`forward_seq` plus the (k_cache, v_cache) pair `step` would have built (#165, #555).

        The emitted `k` is POST-QK-Norm and POST-RoPE — the same tensor that built `scores`
        here — and `v` is unchanged; both fp32 (B, H_kv, L, Dh), matching what `step`
        accumulates. When `state` is provided, RoPE positions start at `t0 = k_cache.shape[2]`
        and new K/V are concatenated onto the prior cache with an explicit `(L, t0 + L)`
        causal offset mask."""
        if self.use_mla:
            return self._forward_prefill_mla(x, seg_ids, state=state, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        L = x.shape[1]
        t0 = 0
        k_prev = v_prev = None
        if state is not None:
            k_prev, v_prev = state
            t0 = int(k_prev.shape[2])
        xn = self.norm(x)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,L,Dh), k/v:(B,H_kv,L,Dh) fp32
        cos, sin = _rope_cos_sin(mx.arange(t0, t0 + L), self.Dh, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        if k_prev is not None:
            k_cache = mx.concatenate([k_prev, k], axis=2)
            v_cache = mx.concatenate([v_prev, v], axis=2)
        else:
            k_cache, v_cache = k, v
        k_attn = mx.repeat(k_cache, self.n_rep, axis=1) if self.n_rep > 1 else k_cache
        v_attn = mx.repeat(v_cache, self.n_rep, axis=1) if self.n_rep > 1 else v_cache
        scores = (q @ k_attn.transpose(0, 1, 3, 2)) / math.sqrt(self.Dh)   # (B,H,L,t0+L)
        if t0 == 0:
            causal = mx.tril(mx.ones((L, L), dtype=mx.bool_))
        else:
            qi = mx.arange(L)[:, None]
            kj = mx.arange(t0 + L)[None, :]
            causal = kj <= (t0 + qi)
        scores = mx.where(causal, scores, mx.array(float("-inf"), dtype=scores.dtype))
        out = _softmax_lastdim(scores) @ v_attn              # (B,H,L,Dh)
        out = out.transpose(0, 2, 1, 3).reshape(x.shape[0], L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (k_cache, v_cache)

    def step(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        if self.use_mla:
            return self._step_mla(x, state, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        k_cache, v_cache = state                             # (B,H_kv,T,Dh) each, fp32
        t = k_cache.shape[2]                                 # absolute position
        xn = self.norm(x)                                    # x: (B, d_model)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,1,Dh), k/v:(B,H_kv,1,Dh) fp32
        cos, sin = _rope_cos_sin(mx.arange(t, t + 1), self.Dh, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        k_cache = mx.concatenate([k_cache, k], axis=2)       # (B,H_kv,t+1,Dh)
        v_cache = mx.concatenate([v_cache, v], axis=2)
        k_attn = mx.repeat(k_cache, self.n_rep, axis=1) if self.n_rep > 1 else k_cache
        v_attn = mx.repeat(v_cache, self.n_rep, axis=1) if self.n_rep > 1 else v_cache
        scores = (q @ k_attn.transpose(0, 1, 3, 2)) / math.sqrt(self.Dh)  # (B,H,1,t+1)
        out = _softmax_lastdim(scores) @ v_attn              # (B,H,1,Dh)
        out = out.transpose(0, 2, 1, 3).reshape(x.shape[0], self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (k_cache, v_cache)


# --------------------------------------------------------------------------- #
# Sparse Mixture-of-Experts FFN block (#53)
# --------------------------------------------------------------------------- #
_ROUTE_EPS = 1e-9      # #217: log-guard for the router-entropy diagnostic. Must be
                       # IDENTICAL in cuda_backend.py — the two backends' entropies are
                       # compared at fp32 ~1e-4 by the parity test.


class _Expert(nn.Module):
    """A SwiGLU FFN expert: down(silu(gate(x)) * up(x)). Bias-free, matmuls in `cd`."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, xn: Array, cd) -> Array:
        return _linear(self.down, _silu(_linear(self.gate, xn, cd)) * _linear(self.up, xn, cd), cd)


class MoEBlock(nn.Module):
    """Sparse Mixture-of-Experts FFN block (#53), interleaved like `AttentionBlock`.

    pre-norm -> router (softmax over n_experts) -> keep the top_k experts per token,
    renormalize their gates -> weighted sum of those experts' SwiGLU outputs, with a
    residual. Same `forward_seq(x)->x` / `step(x, state)->(x, state)` contract as the
    other blocks; because it is POINTWISE over the sequence (no temporal mixing), forward
    and step compute the same function by construction (parity is trivial), and it carries
    no recurrent state (a placeholder state passes through `step` unchanged).

    Toy-scale routing: all experts are evaluated and the top_k gates select the
    combination (a dense compute, sparse *combination*). This is exact and FLOP-accountable
    (the active-FLOP count is top_k via `MambaConfig.active_num_parameters`) but does not
    yet realize the wall-clock saving of a true gathered/grouped matmul — fine for a
    capacity experiment measuring loss vs active-FLOPs, called out so it is not mistaken
    for a production MoE kernel."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        E = config.n_experts
        if config.moe_impl == "dense":
            self._use_gather = False
        elif config.moe_impl == "gather":
            self._use_gather = True
        else:  # "auto"
            self._use_gather = not (config.top_k >= E or E <= 1)
        self.norm = RMSNorm(config.d_model)
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        d_ff = config.moe_d_ff_resolved
        self._latent_dim = config.moe_latent_dim
        d_expert = config.moe_expert_dim
        if self._latent_dim is not None:
            self.latent_down = nn.Linear(config.d_model, d_expert, bias=False)
            self.latent_norm = RMSNorm(d_expert)
            self.latent_up = nn.Linear(d_expert, config.d_model, bias=False)
        self.experts = [_Expert(d_expert, d_ff) for _ in range(config.n_experts)]
        # Shared experts (#214, DeepSeek-V2/V3 form): plain Python list exactly like
        # `self.experts`, so `tree_flatten` gives `layers.{i}.shared_experts.{j}.*` for
        # free. Combined ADDITIVELY in `_moe`, outside the router softmax/top-k
        # renormalization — every token goes through every shared expert, unconditionally.
        self.shared_experts = [_Expert(config.d_model, d_ff)
                                for _ in range(config.n_shared_experts)]
        # Loss-Free-Balancing (#213 D1): a per-expert route BIAS and a per-expert LOAD-COUNT
        # accumulator. Both names start with an underscore ON PURPOSE — DO NOT "clean this
        # up". `nn.Module.valid_parameter_filter` is
        #     isinstance(value, (dict, list, mx.array)) and not key.startswith("_")
        # so a leading-underscore attribute holding an mx.array is EXCLUDED from
        # `parameters()`/`trainable_parameters()`. That is the whole method: the bias must
        # live outside the gradient, so `nn.value_and_grad` never differentiates it and
        # `optimizer.update` never steps it. Renaming these without the underscore would
        # silently turn the bias into a trained parameter and void Loss-Free-Balancing.
        # (Asserted in tests/test_moe_balance_mlx.py, not merely assumed.)
        #
        # `_bias_active` starts False: until `set_route_bias` is called at least once,
        # `_moe` takes the ORIGINAL pre-#213 ranking path verbatim — byte-identical when
        # balancing is off, which is every config in the tree today.
        self._route_bias = mx.zeros((config.n_experts,))
        self._bias_active = False
        # `_count_loads` gates the accumulation (#213 D4): without the gate the lazy MLX
        # graph behind `_load_counts` would grow for an entire un-balanced MoE run (nothing
        # ever pops it), pinning every step's routing mask alive — a slow memory leak. The
        # training wiring flips this on exactly when a balancer exists.
        self._count_loads = False
        self._load_counts = mx.zeros((config.n_experts,))
        # #217 routing diagnostics. Same leading-underscore rule as `_load_counts`: an
        # mx.array under a `_`-prefixed attribute is excluded from `parameters()` by
        # `nn.Module.valid_parameter_filter`, so it can never be differentiated or
        # stepped. Gated by the SAME `_count_loads` flag, for the same lazy-graph reason.
        self._entropy_sum = mx.zeros(())
        self._n_routed = 0            # plain int: a static shape count, no graph
        # #488 Rollout Routing Replay (R3): leading underscore keeps `_replay_topk_ids`
        # excluded from `parameters()`/`trainable_parameters()` via `valid_parameter_filter`.
        self._record_routing: bool = False
        self._recorded_routing: List[np.ndarray] = []
        self._replay_topk_ids: Optional[Array] = None
        # #535 SwitchGLU (`mx.gather_mm`) inference weight cache: leading-underscore
        # attributes are excluded from `parameters()`, `trainable_parameters()`, and
        # `_portable_state_dict()`, and invalidate automatically via object identity
        # whenever `load()` or `update()` replaces expert weights.
        self._switch_gate_w: Optional[Array] = None
        self._switch_up_w: Optional[Array] = None
        self._switch_down_w: Optional[Array] = None
        self._switch_weight_refs: Optional[Tuple[Array, ...]] = None
        self._switch_cache_dtype = None

    def set_route_bias(self, vec) -> None:
        """Set the per-expert selection bias (Loss-Free-Balancing, #213) — `vec` a
        `list[float]` of length `n_experts` (one `MoEBalancer.biases()` layer entry).
        Switches `_moe` onto the biased-ranking path.

        A wrong-length `vec` raises here rather than broadcasting into a silently wrong
        ranking downstream (`logits + bias` would broadcast a length-1 vector happily)."""
        if len(vec) != self.config.n_experts:
            raise ValueError(
                f"route bias has {len(vec)} entries, expected "
                f"n_experts={self.config.n_experts}."
            )
        self._route_bias = mx.array(vec, dtype=mx.float32)
        self._bias_active = True

    def route_bias(self) -> list:
        """This block's current bias as host floats (`[]` when it was never activated) —
        the read-back the portable state dict and the drivers' resume seeding use.

        The router holds the bias in fp32, so a policy -> model -> policy round-trip
        (what a resume does, D3) quantizes it to fp32. Immaterial: the bias is a coarse
        steering signal accumulated in units of `rate`, and fp32 resolves that ~7 decimal
        digits deep."""
        return [float(b) for b in self._route_bias.tolist()] if self._bias_active else []

    def set_load_counting(self, flag: bool) -> None:
        """Enable/disable per-expert load counting in `_moe` (see `_count_loads`)."""
        self._count_loads = bool(flag)

    def pop_load(self) -> list:
        """Return this block's accumulated per-expert token counts since the last pop
        (host `list[float]` — the portable `MoEBalancer` never touches MLX arrays), then
        reset the accumulator. Reading forces the eval, so the lazy graph never outlives
        one step."""
        counts = self._load_counts
        self._load_counts = mx.zeros_like(counts)
        return [float(c) for c in counts.tolist()]

    def pop_routing_stats(self) -> dict:
        """This block's routing diagnostics since the last pop, then reset.

        Returns `{"load": list[float], "entropy": float | None, "n_tokens": int}`.
        `entropy` is the MEAN per-token entropy (nats) of the UNBIASED router
        distribution — `None` when nothing was observed (counting off), never `0.0`,
        which would read as "perfectly one-hot / fully specialized".

        This DRAINS the load accumulator too (it calls `pop_load()`), so a caller must
        use either this or `pop_load()` for a given step, never both — the train step
        pops here exactly once and shares the result (#217).
        """
        load = self.pop_load()
        n = self._n_routed
        total = float(self._entropy_sum.item()) if n else 0.0
        self._entropy_sum = mx.zeros(())
        self._n_routed = 0
        return {"load": load, "entropy": (total / n) if n else None, "n_tokens": int(n)}

    def set_routing_record(self, flag: bool) -> None:
        """Enable/disable recording of top_k expert indices during rollout (#488 R3)."""
        self._record_routing = bool(flag)

    def pop_recorded_routing(self) -> List[np.ndarray]:
        """Return and clear recorded rollout top_k expert indices (`int32` numpy arrays)."""
        recorded = self._recorded_routing
        self._recorded_routing = []
        if not recorded:
            return []
        mx_items = [x for x in recorded if isinstance(x, mx.array)]
        if mx_items:
            mx.eval(*mx_items)
        return [np.array(x, dtype=np.int32) for x in recorded]

    def set_replay_routing(self, topk_ids: Optional[np.ndarray]) -> None:
        """Set or clear replayed top_k expert indices for training forward (#488 R3)."""
        if topk_ids is None:
            self._replay_topk_ids = None
            return
        arr = np.asarray(topk_ids, dtype=np.int32)
        if arr.ndim < 1 or arr.shape[-1] != self.config.top_k:
            raise ValueError(
                f"replay topk_ids must end with top_k={self.config.top_k}; got shape {arr.shape}"
            )
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.config.n_experts):
            raise ValueError(
                f"replay topk_ids values must lie in [0, {self.config.n_experts}); "
                f"got range [{int(arr.min())}, {int(arr.max())}]"
            )
        if arr.size > 0 and self.config.top_k > 1:
            sorted_ids = np.sort(arr, axis=-1)
            if np.any(sorted_ids[..., 1:] == sorted_ids[..., :-1]):
                raise ValueError(
                    "replay topk_ids must contain unique expert IDs per token"
                )
        self._replay_topk_ids = mx.array(arr, dtype=mx.int32)

    def _moe_dense(self, xn: Array, cd, gate: Array) -> Array:
        outs = mx.stack([e(xn, cd) for e in self.experts], axis=-2)   # (..., E, d_model)
        return mx.sum(gate[..., None] * _f32(outs), axis=-2)    # combine in fp32

    def _moe_gather(self, xn: Array, cd, topk_ids: Array, gate_kept: Array) -> Array:
        """Grouped-gather routing (#328): dispatch each token only to its top_k chosen
        experts, instead of `_moe_dense`'s evaluate-every-expert-then-mask.

        Two-step gather — `broadcast_to` then index permutation (`dispatch[perm]`) —
        mirrors `cuda_backend.py:919-969`. Deterministic backward sums over the k repeats.
        Loops over ALL E experts without skipping zero-count ones to guarantee finite,
        well-defined gradients matching the dense path.
        """
        E, k = self.config.n_experts, self.config.top_k
        D = xn.shape[-1]
        lead_shape = xn.shape[:-1]
        flat_x = xn.reshape(-1, D)
        N = flat_x.shape[0]
        flat_ids = topk_ids.reshape(N, k)
        flat_gate = gate_kept.reshape(N, k)

        dispatch = mx.broadcast_to(flat_x[:, None, :], (N, k, D)).reshape(N * k, D)
        dispatch_expert = flat_ids.reshape(-1)

        perm = mx.argsort(dispatch_expert)
        sorted_x = dispatch[perm]

        counts = np.bincount(np.array(dispatch_expert), minlength=E).tolist()
        chunks = []
        offset = 0
        for e in range(E):
            c = counts[e]
            chunks.append(self.experts[e](sorted_x[offset:offset + c], cd))
            offset += c
        out_sorted = mx.concatenate(chunks, axis=0)

        inv_perm = mx.argsort(perm)
        out_dispatch = out_sorted[inv_perm].reshape(N, k, D)
        combined = mx.sum(_f32(out_dispatch) * flat_gate[..., None], axis=1)
        return combined.reshape(*lead_shape, D)

    def _experts_are_dense_linear(self) -> bool:
        """True when all routed expert projections are unquantized `nn.Linear` layers."""
        return all(
            isinstance(proj, nn.Linear)
            for e in self.experts
            for proj in (e.gate, e.up, e.down)
        )

    def _clear_switch_cache(self) -> None:
        """Release cached stacked SwitchGLU expert tensors."""
        self._switch_gate_w = None
        self._switch_up_w = None
        self._switch_down_w = None
        self._switch_weight_refs = None
        self._switch_cache_dtype = None

    def _get_switch_weights(self, cd) -> Tuple[Array, Array, Array]:
        """Return cached stacked transposed expert weights `(W_gate_T, W_up_T, W_down_T)`
        in compute dtype `cd`, rebuilding automatically if any expert weight object
        changed (e.g. after `load()` or `update()`).

        When every expert weight already matches `cd` (the common `fp32` inference case),
        stacks weights once without copying a separate transpose and rebinds each
        `e.{gate,up,down}.weight` to its zero-copy slice `W[i]`, exposing
        `W.swapaxes(-1, -2)` to `mx.gather_mm`. This eliminates the ~1.7 GB duplicate
        expert-weight footprint on `code-small-moe` while preserving portable
        `safetensors` keys, parameter counts, and autodiff parity.
        """
        refs = tuple(
            w
            for e in self.experts
            for w in (e.gate.weight, e.up.weight, e.down.weight)
        )
        if (
            self._switch_weight_refs is None
            or self._switch_cache_dtype != cd
            or len(refs) != len(self._switch_weight_refs)
            or any(a is not b for a, b in zip(refs, self._switch_weight_refs))
        ):
            if all(w.dtype == cd for w in refs):
                Wg = mx.stack([e.gate.weight for e in self.experts], axis=0)
                Wu = mx.stack([e.up.weight for e in self.experts], axis=0)
                Wd = mx.stack([e.down.weight for e in self.experts], axis=0)
                try:
                    mx.eval(Wg, Wu, Wd)
                except Exception:
                    # Inside `mx.compile` tracing, skip eager eval; views still alias W*.
                    pass
                for i, e in enumerate(self.experts):
                    e.gate.weight = Wg[i]
                    e.up.weight = Wu[i]
                    e.down.weight = Wd[i]
                self._switch_gate_w = Wg.swapaxes(-1, -2)
                self._switch_up_w = Wu.swapaxes(-1, -2)
                self._switch_down_w = Wd.swapaxes(-1, -2)
                refs = tuple(
                    w
                    for e in self.experts
                    for w in (e.gate.weight, e.up.weight, e.down.weight)
                )
            else:
                self._switch_gate_w = mx.stack(
                    [_cast(e.gate.weight, cd) for e in self.experts], axis=0
                ).swapaxes(-1, -2)
                self._switch_up_w = mx.stack(
                    [_cast(e.up.weight, cd) for e in self.experts], axis=0
                ).swapaxes(-1, -2)
                self._switch_down_w = mx.stack(
                    [_cast(e.down.weight, cd) for e in self.experts], axis=0
                ).swapaxes(-1, -2)
            self._switch_weight_refs = refs
            self._switch_cache_dtype = cd
        return self._switch_gate_w, self._switch_up_w, self._switch_down_w

    def _moe_switch_glu(self, xn: Array, cd, topk_ids: Array, gate_kept: Array) -> Array:
        """Zero-host-sync grouped SwiGLU MoE inference via `mx.gather_mm` (#535).

        Mirrors `mlx-lm`'s `SwitchGLU` dispatch: sorts token-expert pairs for coalesced
        access when `N * k >= 64` (prefill / larger batches) and dispatches unsorted for
        small decode batches (`N * k < 64`), avoiding all GPU-to-CPU syncs and per-expert
        Python loops while keeping `self.experts` as the sole parameter tree.
        """
        k = self.config.top_k
        D = xn.shape[-1]
        lead_shape = xn.shape[:-1]
        flat_x = _cast(xn.reshape(-1, D), cd)
        N = flat_x.shape[0]
        if N == 0:
            return mx.zeros((*lead_shape, D), dtype=mx.float32)

        flat_ids = topk_ids.reshape(N, k).astype(mx.uint32)
        flat_gate = gate_kept.reshape(N, k)
        W_gate_T, W_up_T, W_down_T = self._get_switch_weights(cd)

        if N * k >= 64:
            flat_ids_1d = flat_ids.reshape(-1)
            order = mx.argsort(flat_ids_1d)
            inv_order = mx.argsort(order)
            sorted_ids = flat_ids_1d[order]
            x_sorted = flat_x[order // k][:, None, :]
            g = mx.gather_mm(x_sorted, W_gate_T, rhs_indices=sorted_ids, sorted_indices=True)
            u = mx.gather_mm(x_sorted, W_up_T, rhs_indices=sorted_ids, sorted_indices=True)
            h = _silu(g) * u
            out_sorted = mx.gather_mm(h, W_down_T, rhs_indices=sorted_ids, sorted_indices=True)
            out_dispatch = out_sorted[inv_order].reshape(N, k, D)
        else:
            x_in = flat_x[:, None, None, :]
            g = mx.gather_mm(x_in, W_gate_T, rhs_indices=flat_ids, sorted_indices=False)
            u = mx.gather_mm(x_in, W_up_T, rhs_indices=flat_ids, sorted_indices=False)
            h = _silu(g) * u
            out_dispatch = mx.gather_mm(
                h, W_down_T, rhs_indices=flat_ids, sorted_indices=False
            ).squeeze(-2)

        combined = mx.sum(_f32(out_dispatch) * flat_gate[..., None], axis=1)
        return combined.reshape(*lead_shape, D)

    def _moe(self, xn: Array, *, return_aux: bool = False, use_switch: bool = False):
        cd = _DTYPES[self.config.precision]
        E, k = self.config.n_experts, self.config.top_k
        # #488 FP32 router projection guard: promote both activations and router weights
        # to fp32 BEFORE the linear matmul regardless of `config.precision` (bf16/fp16).
        logits = _f32(xn) @ _f32(self.router.weight).T       # (..., E) — strictly fp32
        probs = mx.softmax(logits, axis=-1)                  # UNBIASED — always the gate weight
        seq_aux: Optional[Array] = None
        if self._count_loads:
            # #217: mean per-token entropy of the UNBIASED gate distribution, the
            # specialization signal. Deliberately OUTSIDE the `k < E` guard below:
            # loads are meaningless at k == E (no mask exists, balancing is vacuous),
            # but the gate distribution is still real, and an entropy that silently
            # reported 0.0 there would read as "fully specialized" — the BLIND failure
            # this repo forbids. Detached (`stop_gradient`): a diagnostic must never
            # become a training signal. Gated by `_count_loads` for the same
            # lazy-graph reason as the load counter (:646-649) — nothing would ever
            # pop it on an un-instrumented run.
            #
            # With `grad_checkpoint: true` the layer's forward is RECOMPUTED in
            # backward, so `_entropy_sum` AND `_n_routed` both double (#213 D5). The
            # reported value is their RATIO, so it is exact — the same argument that
            # makes the doubled load counts harmless.
            ent = -mx.sum(probs * mx.log(probs + _ROUTE_EPS), axis=-1)   # (...,) nats
            self._entropy_sum = self._entropy_sum + mx.stop_gradient(mx.sum(ent))
            self._n_routed += int(probs.size // E)
        if k < E:                                            # keep EXACTLY top_k per token
            replaying = self._replay_topk_ids is not None
            if replaying:
                expected_shape = (*xn.shape[:-1], k)
                if tuple(self._replay_topk_ids.shape) != expected_shape:
                    raise ValueError(
                        f"replay topk_ids shape {tuple(self._replay_topk_ids.shape)} "
                        f"does not match expected {expected_shape}"
                    )
                topk_ids = mx.stop_gradient(self._replay_topk_ids)
                if self._count_loads or not self._use_gather or return_aux:
                    mask = mx.any(
                        topk_ids[..., None] == mx.arange(E, dtype=topk_ids.dtype), axis=-2
                    )
                if self._record_routing:
                    # #533: capture the live training router's top-k selection (stop_gradient,
                    # tracer-safe inside nn.value_and_grad) even while R3 replay overrides
                    # expert dispatch, so rollout-vs-train agreement is never vacuously 100%.
                    sel = (logits + self._route_bias) if self._bias_active else probs
                    live_order = mx.stop_gradient(mx.argsort(-sel, axis=-1))
                    live_topk_ids = mx.stop_gradient(mx.sort(live_order[..., :k], axis=-1))
                    self._recorded_routing.append(live_topk_ids.astype(mx.int32))
            else:
                # Loss-Free-Balancing (#213 D2): when active, rank by the BIASED selection
                # score `logits + route_bias`; the gate weight below stays `probs` (unbiased).
                # The bias steers ROUTING only, never the combination weight — biasing the gate
                # would be a different (and wrong) algorithm. Bias is added in LOGIT space, and
                # ranking by logits is order-identical to ranking by probs (softmax is monotone
                # per row and preserves ties), so a zero bias does not perturb routing.
                if self._bias_active:
                    sel = logits + self._route_bias
                else:
                    sel = probs
                order = mx.stop_gradient(mx.argsort(-sel, axis=-1))
                ranks = mx.stop_gradient(mx.argsort(order, axis=-1))
                mask = ranks < k
                if self._use_gather or self._record_routing:
                    topk_ids = mx.stop_gradient(mx.sort(order[..., :k], axis=-1))
                if self._record_routing:
                    self._recorded_routing.append(topk_ids.astype(mx.int32))
            if self._count_loads:
                # Per-expert load bookkeeping for the balancer: how many tokens (summed
                # over every non-expert axis) this forward routed to each expert, detached
                # from the graph (`stop_gradient` — the count must never become a training
                # signal) and accumulated; `pop_load()` reads + resets it after the step.
                # Counted only here, in the `k < E` branch: with `k == E` every expert takes
                # every token and balancing is vacuous (no mask exists).
                axes = tuple(range(mask.ndim - 1))
                self._load_counts = self._load_counts + mx.stop_gradient(
                    mx.sum(mask.astype(mx.float32), axis=axes))
            if return_aux:
                alpha = float(getattr(self.config, "moe_seq_aux_loss_alpha", 0.0))
                if alpha > 0.0:
                    p_3d = probs[None, :, :] if probs.ndim == 2 else probs
                    m_3d = mx.stop_gradient(mask.astype(mx.float32))
                    if m_3d.ndim == 2:
                        m_3d = m_3d[None, :, :]
                    T = p_3d.shape[1]
                    if p_3d.shape[0] > 0 and T > 0:
                        f_i = (E / float(k * T)) * mx.sum(m_3d, axis=1)
                        p_i = mx.mean(p_3d, axis=1)
                        seq_aux = alpha * mx.mean(mx.sum(f_i * p_i, axis=-1))
                    else:
                        seq_aux = mx.zeros((), dtype=mx.float32)
                else:
                    seq_aux = mx.zeros((), dtype=mx.float32)
            x_routed = _linear(self.latent_down, _cast(xn, cd), cd) if self._latent_dim is not None else xn
            if self._use_gather:
                flat_probs = probs.reshape(-1, E)
                flat_ids = topk_ids.reshape(-1, k)
                flat_gate = mx.take_along_axis(flat_probs, flat_ids, axis=-1)
                denom = mx.sum(flat_gate, axis=-1, keepdims=True)
                if replaying:
                    denom = mx.maximum(denom, 1e-12)
                flat_gate = flat_gate / denom
                if use_switch and is_switch_glu_available() and self._experts_are_dense_linear():
                    y = self._moe_switch_glu(x_routed, cd, topk_ids, flat_gate)
                else:
                    if self._switch_weight_refs is not None and not self._experts_are_dense_linear():
                        self._clear_switch_cache()
                    y = self._moe_gather(x_routed, cd, topk_ids, flat_gate)
            else:
                gate = mx.where(mask, probs, mx.zeros_like(probs))
                denom = mx.sum(gate, axis=-1, keepdims=True)
                if replaying:
                    denom = mx.maximum(denom, 1e-12)
                gate = gate / denom   # renormalize the kept gates
                y = self._moe_dense(x_routed, cd, gate)
        else:
            if return_aux:
                seq_aux = mx.zeros((), dtype=mx.float32)
            x_routed = _linear(self.latent_down, _cast(xn, cd), cd) if self._latent_dim is not None else xn
            y = self._moe_dense(x_routed, cd, probs)            # softmax already sums to 1
        if self._latent_dim is not None:
            y = _f32(_linear(self.latent_up, _cast(self.latent_norm(y), cd), cd))
        if self.shared_experts:
            # Additive, OUTSIDE the router softmax/top-k renormalization (DeepSeek-V2/V3
            # form): shared experts see every token and are never gated. Guarded by the
            # `if` (never `sum()` an empty generator) so `n_shared_experts=0` takes the
            # exact same path as before #214 — byte-identical.
            y = y + sum(_f32(se(xn, cd)) for se in self.shared_experts)
        out = _cast(y, cd)
        if return_aux:
            return out, seq_aux
        return out

    def forward_seq(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        delta = self._moe(self.norm(x))                      # pointwise: seg_ids irrelevant
        return delta if return_delta else (x + delta)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self._moe(self.norm(x))

    def forward_with_aux(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Tuple[Array, Array]:
        y, aux = self._moe(self.norm(x), return_aux=True)
        return (y if return_delta else (x + y)), aux

    def forward_delta_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self._moe(self.norm(x), return_aux=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        # Stateless: emit the SAME placeholder pair `init_state` builds for a MoE layer,
        # so a prefilled state and a stepped state agree element-wise (and clone_state's
        # 2-tuple unpack stays valid).
        B_ = x.shape[0]
        z = mx.zeros((B_, 0))
        delta = self._moe(self.norm(x), use_switch=True)
        return (delta if return_delta else (x + delta)), (z, z)

    def step(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        delta = self._moe(self.norm(x), use_switch=True)
        return (delta if return_delta else (x + delta)), state  # stateless: pass state through


class PairedBlock(nn.Module):
    """Paired [Mixer + MoE] block (#489): runs a sequence mixer (MambaBlock, GDN2Block,
    or AttentionBlock) followed by a trailing MoEBlock on every layer (1:1 mixer:FFN).

    State is simply the mixer's state (MoEBlock is stateless). Portable weight keys are
    `layers.{i}.mixer.*` and `layers.{i}.moe.*`.
    """

    def __init__(self, mixer: nn.Module, moe: MoEBlock):
        super().__init__()
        self.mixer = mixer
        self.moe = moe

    def forward_seq(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        if return_delta:
            d_mix = self.mixer.forward_seq(x, seg_ids, return_delta=True)
            d_moe = self.moe.forward_seq(x + d_mix, seg_ids, return_delta=True)
            return d_mix + d_moe
        h = self.mixer.forward_seq(x, seg_ids) if seg_ids is not None else self.mixer.forward_seq(x)
        return self.moe.forward_seq(h, seg_ids) if seg_ids is not None else self.moe.forward_seq(h)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward_seq(x, seg_ids, return_delta=True)

    def forward_with_aux(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Tuple[Array, Array]:
        if return_delta:
            d_mix = self.mixer.forward_seq(x, seg_ids, return_delta=True)
            d_moe, aux = self.moe.forward_with_aux(x + d_mix, seg_ids, return_delta=True)
            return d_mix + d_moe, aux
        h = self.mixer.forward_seq(x, seg_ids) if seg_ids is not None else self.mixer.forward_seq(x)
        return self.moe.forward_with_aux(h, seg_ids) if seg_ids is not None else self.moe.forward_with_aux(h)

    def forward_delta_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self.forward_with_aux(x, seg_ids, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        if return_delta:
            d_mix, mixer_state = self.mixer.forward_prefill(x, seg_ids, state=state, return_delta=True)
            d_moe, _ = self.moe.forward_prefill(x + d_mix, seg_ids, return_delta=True)
            return d_mix + d_moe, mixer_state
        h, mixer_state = self.mixer.forward_prefill(x, seg_ids, state=state)
        h, _ = self.moe.forward_prefill(h, seg_ids)
        return h, mixer_state

    def step(self, x: Array, state: State, *, reset_mask: Array = None, return_delta: bool = False) -> Tuple[Array, State]:
        if return_delta:
            if isinstance(self.mixer, GDN2Block):
                d_mix, mixer_state = self.mixer.step(x, state, reset_mask=reset_mask, return_delta=True)
            else:
                d_mix, mixer_state = self.mixer.step(x, state, return_delta=True)
            d_moe, _ = self.moe.step(x + d_mix, None, return_delta=True)
            return d_mix + d_moe, mixer_state
        if isinstance(self.mixer, GDN2Block):
            h, mixer_state = self.mixer.step(x, state, reset_mask=reset_mask)
        else:
            h, mixer_state = self.mixer.step(x, state)
        h, _ = self.moe.step(h, None)
        return h, mixer_state


# --------------------------------------------------------------------------- #
# Auxiliary Decision Critic Head (#386)
# --------------------------------------------------------------------------- #
class DecisionCriticHead(nn.Module):
    """Auxiliary Decision Critic Head in MLX.

    Architecture:
      h (..., d_model)
        -> RMSNorm (unweighted, eps=1e-6)
        -> Linear(d_model, hidden_dim) + Bias
        -> GELU (approximate)
        -> Linear(hidden_dim, n_classes) + Bias
        -> Raw Logits
    """

    def __init__(self, config: CriticConfig):
        super().__init__()
        self.config = config
        self.eps = 1e-6
        self.l1 = nn.Linear(config.d_model, config.hidden_dim)
        self.l2 = nn.Linear(config.hidden_dim, config.n_classes)
        self.temperature = float(config.temperature)

        bound1 = 1.0 / math.sqrt(config.d_model)
        bound2 = 1.0 / math.sqrt(config.hidden_dim)
        self.l1.weight = mx.random.uniform(-bound1, bound1, shape=(config.hidden_dim, config.d_model))
        self.l1.bias = mx.zeros((config.hidden_dim,))
        self.l2.weight = mx.random.uniform(-bound2, bound2, shape=(config.n_classes, config.hidden_dim))
        self.l2.bias = mx.zeros((config.n_classes,))

    @property
    def param_count(self) -> int:
        return (
            self.config.d_model * self.config.hidden_dim
            + self.config.hidden_dim
            + self.config.hidden_dim * self.config.n_classes
            + self.config.n_classes
            + 1  # temperature
        )

    def _rmsnorm(self, x: Array) -> Array:
        rms = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return x * rms

    def __call__(self, h: Array) -> Array:
        return self.forward_logits(h)

    def forward_logits(self, h: Array) -> Array:
        if not isinstance(h, mx.array):
            h = mx.array(h)
        normed = self._rmsnorm(h)
        hidden = nn.gelu_approx(self.l1(normed))
        return self.l2(hidden)

    def copy_from_reference(self, ref: Any) -> None:
        """Copy weights from a portable critic.DecisionCriticHead instance."""
        self.l1.weight = mx.array(ref.w1.T)
        self.l1.bias = mx.array(ref.b1)
        self.l2.weight = mx.array(ref.w2.T)
        self.l2.bias = mx.array(ref.b2)
        self.temperature = float(ref.temperature)

    def predict_noul(self, h: Array) -> Dict[str, Any]:
        if self.config.primitive != "noul":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'noul'")
        if not isinstance(h, mx.array):
            h = mx.array(h)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits[..., 0] / max(self.temperature, 1e-6)
        sig = mx.sigmoid(scaled)
        prob_arr = np.array(sig)
        prob_sq = np.squeeze(prob_arr)
        if prob_sq.ndim == 0:
            prob = float(prob_sq)
            decision = bool(prob >= 0.5)
            confidence = prob if decision else (1.0 - prob)
        else:
            prob = prob_sq.tolist()
            decision = (prob_sq >= 0.5).tolist()
            conf_arr = np.where(prob_sq >= 0.5, prob_sq, 1.0 - prob_sq)
            confidence = conf_arr.tolist()
        out = {
            "prob": prob,
            "decision": decision,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict_score(self, h: Array, rubric_values: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        if self.config.primitive != "score":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'score'")
        if not isinstance(h, mx.array):
            h = mx.array(h)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits / max(self.temperature, 1e-6)
        probs_mx = mx.softmax(scaled, axis=-1)
        probs_np = np.squeeze(np.array(probs_mx))

        K = self.config.n_classes
        if rubric_values is None:
            values = np.arange(K, dtype=np.float32)
        else:
            values = np.asarray(rubric_values, dtype=np.float32)

        if probs_np.ndim == 1:
            expected_score = float(np.sum(probs_np * values))
            best_level = int(np.argmax(probs_np))
            confidence = float(probs_np[best_level])
            probs_out = probs_np.tolist()
        else:
            expected_score = np.sum(probs_np * values, axis=-1).tolist()
            best_level = np.argmax(probs_np, axis=-1).tolist()
            confidence = np.max(probs_np, axis=-1).tolist()
            probs_out = probs_np.tolist()

        out = {
            "score": expected_score,
            "best_level": best_level,
            "probs": probs_out,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict_choice(self, h: Array) -> Dict[str, Any]:
        if self.config.primitive != "choice":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'choice'")
        if not isinstance(h, mx.array):
            h = mx.array(h)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits / max(self.temperature, 1e-6)
        probs_mx = mx.softmax(scaled, axis=-1)
        probs_np = np.squeeze(np.array(probs_mx))

        if probs_np.ndim == 1:
            best_idx = int(np.argmax(probs_np))
            confidence = float(probs_np[best_idx])
            choice_name = (
                self.config.choice_names[best_idx]
                if self.config.choice_names and best_idx < len(self.config.choice_names)
                else best_idx
            )
            probs_out = probs_np.tolist()
        else:
            best_idx = np.argmax(probs_np, axis=-1).tolist()
            confidence = np.max(probs_np, axis=-1).tolist()
            if self.config.choice_names:
                choice_name = [
                    self.config.choice_names[i] if i < len(self.config.choice_names) else i
                    for i in best_idx
                ]
            else:
                choice_name = best_idx
            probs_out = probs_np.tolist()

        out = {
            "choice": choice_name,
            "choice_idx": best_idx,
            "probs": probs_out,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict(self, h: Array, **kwargs) -> Dict[str, Any]:
        if self.config.primitive == "noul":
            return self.predict_noul(h)
        elif self.config.primitive == "score":
            return self.predict_score(h, **kwargs)
        elif self.config.primitive == "choice":
            return self.predict_choice(h)
        else:
            raise ValueError(f"Unknown primitive: {self.config.primitive}")


# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Sequential Multi-Token Prediction (MTP) layer (#356)
# --------------------------------------------------------------------------- #
class MTPBlock(nn.Module):
    """Sequential Multi-Token Prediction (MTP) layer in MLX (#356).

    Combines trunk hidden state h_t and token embedding through a linear projection,
    applies a lightweight hybrid layer (MambaBlock), and projects to logits using
    the shared trunk embedding matrix.
    """

    def __init__(self, config: MambaConfig, depth: int = 1):
        super().__init__()
        self.config = config
        self.depth = depth
        self.norm_h = RMSNorm(config.d_model)
        self.norm_e = RMSNorm(config.d_model)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.layer = MambaBlock(config)
        self.norm_f = RMSNorm(config.d_model)

    def __call__(
        self,
        h: Array,
        embed: Array,
        shared_embedding_weight: Optional[Array] = None,
        seg_ids: Optional[Array] = None,
        *,
        return_hidden: bool = False,
    ) -> Union[Array, Tuple[Array, Array]]:
        return self.forward_seq(
            h, embed, shared_embedding_weight=shared_embedding_weight, seg_ids=seg_ids, return_hidden=return_hidden
        )

    def forward_seq(
        self,
        h: Array,
        embed: Array,
        shared_embedding_weight: Optional[Array] = None,
        seg_ids: Optional[Array] = None,
        *,
        return_hidden: bool = False,
    ) -> Union[Array, Tuple[Array, Array]]:
        cd = _DTYPES[self.config.precision]
        h_n = self.norm_h(h)
        e_n = self.norm_e(embed)
        he = mx.concatenate([h_n, e_n], axis=-1)
        x = self.proj(_cast(he, cd))
        out = self.layer.forward_seq(x, seg_ids=seg_ids)
        h_out = self.norm_f(out)
        logits = None
        if shared_embedding_weight is not None:
            h_f32 = _f32(h_out)
            logits = h_f32 @ shared_embedding_weight.T
        if return_hidden:
            return logits, h_out
        return logits if logits is not None else h_out

    def step(
        self,
        h: Array,
        embed: Array,
        state: State,
        shared_embedding_weight: Optional[Array] = None,
        *,
        return_hidden: bool = False,
    ) -> Union[Tuple[Array, State], Tuple[Array, State, Array]]:
        cd = _DTYPES[self.config.precision]
        if h.ndim == 1:
            h = h[None, :]
        if embed.ndim == 1:
            embed = embed[None, :]
        h_n = self.norm_h(h)
        e_n = self.norm_e(embed)
        he = mx.concatenate([h_n, e_n], axis=-1)
        x = self.proj(_cast(he, cd))
        out, new_state = self.layer.step(x, state)
        h_out = self.norm_f(out)
        logits = None
        if shared_embedding_weight is not None:
            h_f32 = _f32(h_out)
            logits = h_f32 @ shared_embedding_weight.T
        if return_hidden:
            return (logits if logits is not None else h_out), new_state, h_out
        return (logits if logits is not None else h_out), new_state

# Top-level model implementing the seam
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Engram conditional N-gram memory (#461, arXiv:2601.07372)
# --------------------------------------------------------------------------- #
class EngramBlock(nn.Module):
    """Pre-block Engram conditional N-gram memory module (MLX).

    Given precomputed deterministic uint64 table indices `(n_tables, B, L)` (or
    `(n_tables, B)` in `step`), gathers sparse N-gram embeddings, projects to key/value,
    applies context-aware RMSNorm dot-product gating, optionally fuses via a boundary-safe
    causal depthwise Conv1D + SiLU, and adds the residual to incoming hidden state `h`.
    Initialized with zero `w_v` and zero `conv.bias` so attaching Engram is an exact
    identity at step 0.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.n_tables = len(config.engram_orders) * config.engram_n_heads
        self.d_engram = config.engram_d_engram
        self.conv_width = config.engram_conv_width
        self._inv_sqrt_d = 1.0 / math.sqrt(config.d_model)

        self.engram_tables = [
            nn.Embedding(config.engram_table_size, config.engram_head_dim)
            for _ in range(self.n_tables)
        ]
        for tbl in self.engram_tables:
            tbl.weight = mx.random.normal(tbl.weight.shape) * 0.02

        self.w_k = nn.Linear(self.d_engram, config.d_model, bias=False)
        self.w_v = nn.Linear(self.d_engram, config.d_model, bias=False)
        self.w_v.weight = mx.zeros_like(self.w_v.weight)

        self.norm_h = RMSNorm(config.d_model)
        self.norm_k = RMSNorm(config.d_model)
        if self.conv_width > 0:
            self.norm_u = RMSNorm(config.d_model)
            self.conv = nn.Conv1d(
                config.d_model,
                config.d_model,
                self.conv_width,
                groups=config.d_model,
                padding=self.conv_width - 1,
            )
            self.conv.bias = mx.zeros_like(self.conv.bias)
        self._use_int8_tables: bool = False
        self._int8_weights: Optional[List[Array]] = None
        self._int8_scales: Optional[List[Array]] = None

    def load_int8_tables(self, int8_weights: Sequence[Any], scales: Sequence[Any]) -> None:
        """Load per-row symmetric INT8 Engram tables + per-row scales for serving (#550)."""
        if len(int8_weights) != self.n_tables or len(scales) != self.n_tables:
            raise ValueError(
                f"expected {self.n_tables} INT8 tables and scales, "
                f"got {len(int8_weights)} and {len(scales)}"
            )
        self._int8_weights = [mx.array(np.asarray(w, dtype=np.int8)) for w in int8_weights]
        self._int8_scales = [mx.array(np.asarray(s)) for s in scales]
        self._use_int8_tables = True
        mx.eval(*self._int8_weights, *self._int8_scales)

    def clear_int8_tables(self) -> None:
        """Disable INT8 table serving and revert to float `engram_tables`."""
        self._use_int8_tables = False
        self._int8_weights = None
        self._int8_scales = None

    def _gather(self, indices: Array, cd) -> Array:
        if self._use_int8_tables and self._int8_weights is not None and self._int8_scales is not None:
            parts = []
            for t in range(self.n_tables):
                idx_t = mx.stop_gradient(indices[t])
                q = self._int8_weights[t][idx_t].astype(mx.float32)
                s = self._int8_scales[t][idx_t].astype(mx.float32)[..., None]
                parts.append(q * s)
            return _cast(mx.concatenate(parts, axis=-1), cd)
        if isinstance(indices, list):
            parts = [tbl(mx.stop_gradient(idx)) for tbl, idx in zip(self.engram_tables, indices)]
        else:
            idx_sg = mx.stop_gradient(indices)
            parts = [tbl(idx_sg[t]) for t, tbl in enumerate(self.engram_tables)]
        return _cast(mx.concatenate(parts, axis=-1), cd)

    def _gate_and_mul(self, h: Array, e: Array, cd) -> Array:
        k = _linear(self.w_k, e, cd)
        v = _linear(self.w_v, e, cd)
        nh = mx.fast.rms_norm(h, self.norm_h.weight.astype(h.dtype), self.norm_h.eps)
        nk = mx.fast.rms_norm(k, self.norm_k.weight.astype(k.dtype), self.norm_k.eps)
        dot = mx.sum(_f32(nh) * _f32(nk), axis=-1, keepdims=True) * self._inv_sqrt_d
        alpha = _cast(mx.sigmoid(dot), cd)
        return alpha * v

    def _conv_seq(self, x_in: Array, cd) -> Array:
        if cd == mx.float32:
            return self.conv(x_in)
        c = self.conv
        y = mx.conv1d(x_in.astype(cd), c.weight.astype(cd),
                      c.stride, c.padding, c.dilation, c.groups)
        return y + c.bias.astype(cd)

    def _conv_seq_seg(self, x_in: Array, cd, seg: Array) -> Array:
        c = self.conv
        K = self.conv_width
        B_, L, _ = x_in.shape
        x = x_in.astype(cd)
        w = c.weight.astype(cd)
        acc = None
        for k in range(K):
            shift = K - 1 - k
            wk = w[:, k, 0]
            if shift == 0:
                xs = x
            elif shift >= L:
                continue
            else:
                xs = mx.pad(x[:, :L - shift], [(0, 0), (shift, 0), (0, 0)])
                same = seg[:, shift:] == seg[:, :-shift]
                valid = mx.pad(same, [(0, 0), (shift, 0)]).astype(cd)
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:
            acc = mx.zeros((B_, L, x.shape[-1]), dtype=cd)
        return acc + c.bias.astype(cd)

    def forward_seq(self, h: Array, indices: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return u if return_delta else (h + u)
        L = h.shape[1]
        un = self.norm_u(u)
        if seg_ids is None:
            uc = self._conv_seq(un, cd)[:, :L]
        else:
            uc = self._conv_seq_seg(un, cd, seg_ids)
        delta = u + _silu(uc)
        return delta if return_delta else (h + delta)

    def forward_delta(self, h: Array, indices: Array, seg_ids: Array = None) -> Array:
        return self.forward_seq(h, indices, seg_ids, return_delta=True)

    def forward_prefill(self, h: Array, indices: Array, *,
                        conv_state: Optional[Array] = None, return_delta: bool = False) -> Tuple[Array, Array]:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return (u if return_delta else (h + u)), mx.zeros((h.shape[0], 0), dtype=mx.float32)
        L = h.shape[1]
        un = self.norm_u(u)
        if conv_state is not None and self.conv_width > 1:
            un_ext = mx.concatenate([conv_state.astype(cd), un.astype(cd)], axis=1)
            c = self.conv
            uc = (
                mx.conv1d(un_ext, c.weight.astype(cd), c.stride, 0, c.dilation, c.groups)
                + c.bias.astype(cd)
            )
            new_conv = _f32(un_ext[:, -(self.conv_width - 1):])
        else:
            uc = self._conv_seq(un, cd)[:, :L]
            new_conv = _conv_window(un, self.conv_width)
        delta = u + _silu(uc)
        return (delta if return_delta else (h + delta)), new_conv

    def step(
        self,
        h: Array,
        indices: Array,
        conv_state: Array,
        *,
        reset_mask: Array = None,
        fused: bool | None = None,
        return_delta: bool = False,
    ) -> Tuple[Array, Array]:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return (u if return_delta else (h + u)), conv_state
        if reset_mask is not None:
            rm = mx.array(reset_mask).astype(mx.bool_).reshape(-1, 1, 1)
            conv_state = mx.where(rm, mx.zeros_like(conv_state), conv_state)
        un = self.norm_u(u)
        use_fused = fused if fused is not None else is_metal_fast_available()
        if use_fused:
            wk = self.conv.weight[:, :, 0].T
            xc, new_conv = fused_conv_step(
                conv_state, un, wk, self.conv.bias, h.shape[0], self.config.d_model, self.conv_width
            )
            delta = u + _cast(xc, cd)
            return (delta if return_delta else (h + delta)), new_conv
        window = mx.concatenate([conv_state, _f32(un)[:, None, :]], axis=1)
        wk = self.conv.weight[:, :, 0].T
        conv_out = (
            mx.sum(window.astype(cd) * wk.astype(cd)[None], axis=1)
            + self.conv.bias.astype(cd)
        )
        delta = u + _silu(conv_out)
        return (delta if return_delta else (h + delta)), window[:, 1:]


# --------------------------------------------------------------------------- #
# Block Attention Residuals (#547, Moonshot Block AttnRes)
# --------------------------------------------------------------------------- #
class _AttnResQuery(nn.Module):
    """Single 1D zero-initialized pseudo-query vector w_l ∈ R^d for Block AttnRes (#547).

    Stored as a 1D parameter (`weight: (d_model,)`) so `is_muon_param(name, ndim)` routes
    every pseudo-query to AdamW and portable `safetensors` keys match across MLX/CUDA.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.weight = mx.zeros((d_model,), dtype=mx.float32)


class BlockAttnRes(nn.Module):
    """Block Attention Residuals (#547): fp32 depth-wise softmax attention over an O(N * d)
    residual bank of completed block summaries plus the intra-block partial sum."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.key_norm = RMSNorm(config.d_model)
        self.queries = [_AttnResQuery(config.d_model) for _ in range(config.attn_res_n_reads)]

    def read(self, read_idx: int, bank: List[Array], partial: Optional[Array], cd) -> Array:
        entries = bank if partial is None else [*bank, partial]
        V = mx.stack([_f32(e) for e in entries], axis=0)            # (M, ..., d_model) fp32
        K = _f32(self.key_norm(V))                                  # (M, ..., d_model) fp32
        w = _f32(self.queries[read_idx].weight)                     # (d_model,) fp32
        logits = mx.sum(K * w, axis=-1)                             # (M, ...) fp32
        alpha = mx.softmax(logits, axis=0)                          # (M, ...) fp32
        out = mx.sum(alpha[..., None] * V, axis=0)                  # (..., d_model) fp32
        return _cast(out, cd)


class MLXMambaModel(ModelInterface, nn.Module):
    def __init__(self, config: MambaConfig):
        nn.Module.__init__(self)
        config.validate()
        self.config = config
        self._cd = _DTYPES[config.precision]         # compute dtype for the heavy GEMMs
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        # Hybrid (#67): attention blocks replace Mamba blocks at the gated positions;
        # MoE (#53): sparse-FFN blocks replace Mamba blocks at their gated positions
        # (attention takes precedence on a collision, matching `is_moe_layer`).
        self.layers = [self._make_layer(config, i) for i in range(config.n_layers)]
        self.norm_f = RMSNorm(config.d_model)
        self._tie_embeddings = config.tie_embeddings
        if not config.tie_embeddings:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.critic_heads = {}
        if config.critic_heads:
            for name, head_cfg in config.critic_heads.items():
                self.critic_heads[name] = DecisionCriticHead(head_cfg)
        self.mtp_blocks = []
        if getattr(config, "mtp_depth", 0) > 0:
            self.mtp_blocks = [MTPBlock(config, depth=k) for k in range(1, config.mtp_depth + 1)]
        self._use_engram = bool(config.use_engram)
        if self._use_engram:
            self.engram_blocks = [EngramBlock(config) for _ in config.engram_layers]
            self._engram_mult = mx.array(
                engram_hash_multipliers(config.engram_n_heads, config.engram_max_order)
            )
            self._engram_prime = mx.array(np.uint64(config.engram_table_size))
            self._engram_layer_map = {
                layer_idx: e_idx for e_idx, layer_idx in enumerate(config.engram_layers)
            }
        self._use_block_attn_res = bool(config.use_block_attn_res)
        if self._use_block_attn_res:
            self.attn_res = BlockAttnRes(config)
        self._state = None
        self._last_seq_aux_loss: Optional[Array] = None
        self._use_seq_aux = float(getattr(config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0
        self._layer_has_aux = [
            self._use_seq_aux and isinstance(l, (MoEBlock, PairedBlock))
            for l in self.layers
        ]
        # Gradient checkpointing: recompute each layer's forward in the backward pass
        # instead of retaining its activations. Essential at poc scale — without it the
        # 24-layer backward exceeds 32GB and swaps. `step` (inference) is unaffected.
        if config.grad_checkpoint:
            self._layer_fns = [_checkpoint(l, l.forward_seq) for l in self.layers]
            self._layer_aux_fns = (
                [
                    _checkpoint(l, l.forward_with_aux) if has_aux else fn
                    for l, has_aux, fn in zip(self.layers, self._layer_has_aux, self._layer_fns)
                ]
                if self._use_seq_aux
                else None
            )
            if self._use_engram:
                self._engram_fns = [_checkpoint(b, b.forward_seq) for b in self.engram_blocks]
                if self._use_block_attn_res:
                    self._engram_delta_fns = [_checkpoint(b, b.forward_delta) for b in self.engram_blocks]
            if self._use_block_attn_res:
                if config.attn_res_granularity == "sublayer":
                    self._mixer_delta_fns = [_checkpoint(l.mixer, l.mixer.forward_delta) for l in self.layers]
                    self._moe_delta_fns = [_checkpoint(l.moe, l.moe.forward_delta) for l in self.layers]
                    self._moe_delta_aux_fns = (
                        [_checkpoint(l.moe, l.moe.forward_delta_with_aux) for l in self.layers]
                        if self._use_seq_aux
                        else None
                    )
                else:
                    self._layer_delta_fns = [_checkpoint(l, l.forward_delta) for l in self.layers]
                    self._layer_delta_aux_fns = (
                        [
                            _checkpoint(l, l.forward_delta_with_aux) if has_aux else fn
                            for l, has_aux, fn in zip(self.layers, self._layer_has_aux, self._layer_delta_fns)
                        ]
                        if self._use_seq_aux
                        else None
                    )
        else:
            self._layer_fns = [l.forward_seq for l in self.layers]
            self._layer_aux_fns = (
                [
                    l.forward_with_aux if has_aux else fn
                    for l, has_aux, fn in zip(self.layers, self._layer_has_aux, self._layer_fns)
                ]
                if self._use_seq_aux
                else None
            )
            if self._use_engram:
                self._engram_fns = [b.forward_seq for b in self.engram_blocks]
                if self._use_block_attn_res:
                    self._engram_delta_fns = [b.forward_delta for b in self.engram_blocks]
            if self._use_block_attn_res:
                if config.attn_res_granularity == "sublayer":
                    self._mixer_delta_fns = [l.mixer.forward_delta for l in self.layers]
                    self._moe_delta_fns = [l.moe.forward_delta for l in self.layers]
                    self._moe_delta_aux_fns = (
                        [l.moe.forward_delta_with_aux for l in self.layers]
                        if self._use_seq_aux
                        else None
                    )
                else:
                    self._layer_delta_fns = [l.forward_delta for l in self.layers]
                    self._layer_delta_aux_fns = (
                        [
                            l.forward_delta_with_aux if has_aux else fn
                            for l, has_aux, fn in zip(self.layers, self._layer_has_aux, self._layer_delta_fns)
                        ]
                        if self._use_seq_aux
                        else None
                    )
        # Materialize initial parameters on the constructing thread's stream so the model
        # can be safely handed to a dedicated serving worker thread (`_ModelAffinityExecutor`).
        mx.eval(self.parameters())
        if self._use_engram:
            mx.eval(self._engram_mult, self._engram_prime)

    def _engram_indices_seq(self, ids: Array, seg: Array = None, *, history: Optional[Array] = None) -> Array:
        """Compute boundary-safe uint64 multi-head hash indices of shape `(n_tables, B, L)`."""
        B_, L = ids.shape
        toks = ids.astype(mx.uint64)
        max_order = self.config.engram_max_order
        if history is not None:
            hist = history.astype(mx.uint64)
            full_toks = mx.concatenate([hist, toks], axis=1)             # (B, M - 1 + L)
            lags = [
                full_toks[:, (max_order - 1 - m):(max_order - 1 - m + L)]
                for m in range(max_order)
            ]
        else:
            lags = [toks]
            zero_u64 = mx.zeros((), dtype=mx.uint64)
            for m in range(1, max_order):
                if m >= L:
                    lags.append(mx.zeros((B_, L), dtype=mx.uint64))
                else:
                    shifted = mx.pad(toks[:, :L - m], [(0, 0), (m, 0)])
                    if seg is not None:
                        same = seg[:, m:] == seg[:, :-m]
                        valid = mx.pad(same, [(0, 0), (m, 0)])
                        shifted = mx.where(valid, shifted, zero_u64)
                    lags.append(shifted)
        # Vectorized across all K heads: lags_arr (max_order, B, L), mult (K, max_order)
        # -> prod (K, max_order, B, L) in one multiply.
        lags_arr = mx.stack(lags, axis=0)                                # (M, B, L)
        prod = lags_arr[None, :, :, :] * self._engram_mult[:, :, None, None]  # (K, M, B, L)
        order_hashes = []
        for order in self.config.engram_orders:
            acc = prod[:, 0]
            for m in range(1, order):
                acc = mx.bitwise_xor(acc, prod[:, m])
            order_hashes.append(acc)                                     # (K, B, L)
        stacked = mx.concatenate(order_hashes, axis=0)                   # (n_tables, B, L)
        return mx.stop_gradient((stacked % self._engram_prime).astype(mx.int32))

    def _engram_indices_step(
        self, token: Array, history: Array, *, reset_mask: Array = None
    ) -> Tuple[Array, Array]:
        """Compute single-step uint64 hash indices `(n_tables, B)` and updated history."""
        tok = token.reshape(-1).astype(mx.int64)
        if reset_mask is not None:
            rm = mx.array(reset_mask).astype(mx.bool_).reshape(-1, 1)
            history = mx.where(rm, mx.zeros_like(history), history)
        window = mx.concatenate([history, tok[:, None]], axis=1)         # (B, M)
        # Reverse so lag m is at index m: lag_toks[:, m] = x_{t-m}.
        lag_toks = window[:, ::-1].astype(mx.uint64)                     # (B, M)
        # Vectorized across all K heads & M lags in one multiply: (K, M, B)
        prod = lag_toks.T[None, :, :] * self._engram_mult[:, :, None]    # (K, M, B)
        order_hashes = []
        for order in self.config.engram_orders:
            acc = prod[:, 0]
            for m in range(1, order):
                acc = mx.bitwise_xor(acc, prod[:, m])
            order_hashes.append(acc)                                     # (K, B)
        stacked = mx.concatenate(order_hashes, axis=0)                   # (n_tables, B)
        return (stacked % self._engram_prime).astype(mx.int32), window[:, 1:]

    def _run_layers_attn_res(self, ids: Array, h: Array, seg: Array = None) -> Array:
        bank: List[Array] = [h]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        engram_indices = self._engram_indices_seq(ids, seg) if self._use_engram else None
        aux_losses: list[Array] = []
        n_layers = len(self.layers)

        if self.config.attn_res_granularity == "sublayer":
            for i in range(n_layers):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        efn = self._engram_delta_fns[e_idx]
                        e_delta = efn(h_mix, engram_indices) if seg is None else efn(h_mix, engram_indices, seg)
                        h_mix = h_mix + e_delta
                mfn = self._mixer_delta_fns[i]
                d_mix = mfn(h_mix) if seg is None else mfn(h_mix, seg)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd)
                if self._use_seq_aux:
                    d_moe, aux = (
                        self._moe_delta_aux_fns[i](h_moe)
                        if seg is None
                        else self._moe_delta_aux_fns[i](h_moe, seg)
                    )
                    aux_losses.append(aux)
                else:
                    d_moe = (
                        self._moe_delta_fns[i](h_moe)
                        if seg is None
                        else self._moe_delta_fns[i](h_moe, seg)
                    )
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None

            self._last_seq_aux_loss = mx.mean(mx.stack(aux_losses)) if aux_losses else None
            return self.attn_res.read(2 * n_layers, bank, partial, self._cd)

        for i in range(n_layers):
            h_in = self.attn_res.read(i, bank, partial, self._cd)
            e_delta = None
            if engram_indices is not None:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    efn = self._engram_delta_fns[e_idx]
                    e_delta = efn(h_in, engram_indices) if seg is None else efn(h_in, engram_indices, seg)
                    h_in = h_in + e_delta
            if self._use_seq_aux and self._layer_has_aux[i]:
                lfn = self._layer_delta_aux_fns[i]
                delta, aux = lfn(h_in) if seg is None else lfn(h_in, seg)
                aux_losses.append(aux)
            else:
                lfn = self._layer_delta_fns[i]
                delta = lfn(h_in) if seg is None else lfn(h_in, seg)
            if e_delta is not None:
                delta = e_delta + delta
            partial = delta if partial is None else (partial + delta)
            if (i + 1) % block_size == 0:
                bank.append(partial)
                partial = None

        self._last_seq_aux_loss = mx.mean(mx.stack(aux_losses)) if aux_losses else None
        return self.attn_res.read(n_layers, bank, partial, self._cd)

    def _run_layers(self, ids: Array, h: Array, seg: Array = None) -> Array:
        if self._use_block_attn_res:
            return self._run_layers_attn_res(ids, h, seg)
        if not self._use_seq_aux:
            self._last_seq_aux_loss = None
            if not self._use_engram:
                if seg is None:
                    for layer_fn in self._layer_fns:
                        h = layer_fn(h)
                else:
                    for layer_fn in self._layer_fns:
                        h = layer_fn(h, seg)
                return h
            engram_indices = self._engram_indices_seq(ids, seg)
            for i, layer_fn in enumerate(self._layer_fns):
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    efn = self._engram_fns[e_idx]
                    h = efn(h, engram_indices) if seg is None else efn(h, engram_indices, seg)
                h = layer_fn(h) if seg is None else layer_fn(h, seg)
            return h

        aux_losses: list[Array] = []
        engram_indices = self._engram_indices_seq(ids, seg) if self._use_engram else None
        for i, (layer_fn, has_aux) in enumerate(zip(self._layer_aux_fns, self._layer_has_aux)):
            if engram_indices is not None:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    efn = self._engram_fns[e_idx]
                    h = efn(h, engram_indices) if seg is None else efn(h, engram_indices, seg)
            if has_aux:
                h, aux = layer_fn(h) if seg is None else layer_fn(h, seg)
                aux_losses.append(aux)
            else:
                h = layer_fn(h) if seg is None else layer_fn(h, seg)
        self._last_seq_aux_loss = mx.mean(mx.stack(aux_losses)) if aux_losses else None
        return h

    @staticmethod
    def _make_layer(config: MambaConfig, i: int):
        if config.block_mode == "paired":
            if config.is_attention_layer(i):
                mixer = AttentionBlock(config)
            elif config.recurrent_mixer == "gdn2":
                mixer = GDN2Block(config)
            else:
                mixer = MambaBlock(config)
            return PairedBlock(mixer, MoEBlock(config))
        if config.is_attention_layer(i):
            return AttentionBlock(config)
        if config.is_moe_layer(i):
            return MoEBlock(config)
        if config.recurrent_mixer == "gdn2":
            return GDN2Block(config)
        return MambaBlock(config)

    def _head(self, h: Array) -> Array:
        # Logits + cross-entropy run in fp32 (wide-vocab softmax stability); h is
        # upcast so the head matmul is fp32 regardless of compute dtype.
        h = _f32(h)
        if self._tie_embeddings:
            return h @ self.embedding.weight.T
        return self.lm_head(h)

    # --- ModelInterface ---
    def forward(self, token_batch: Array, seg_ids: Array = None, *, return_mtp: bool = False) -> Union[Array, Tuple[Array, list[Array]]]:
        if return_mtp:
            return self.forward_with_mtp(token_batch, seg_ids)
        ids = mx.array(token_batch)
        h = _cast(self.embedding(ids), self._cd)   # activation stream in cd
        seg = mx.array(seg_ids) if seg_ids is not None else None
        h = self._run_layers(ids, h, seg)
        return self._head(self.norm_f(h))

    def forward_mtp(self, token_batch: Array, seg_ids: Array = None) -> list[Array]:
        """Full-sequence forward pass returning auxiliary MTP logits for each depth k (#356)."""
        _, aux_logits = self.forward_with_mtp(token_batch, seg_ids)
        return aux_logits

    def forward_with_mtp(
        self,
        token_batch: Array,
        seg_ids: Array = None,
        *,
        soft_kl_scales: Optional[Sequence[float]] = None,
        detach_trunk: bool = False,
    ) -> Tuple[Array, list[Array]]:
        """Full-sequence forward pass returning (logits, aux_mtp_logits) (#356, #463, #595)."""
        ids = mx.array(token_batch)
        embed = _cast(self.embedding(ids), self._cd)
        seg = mx.array(seg_ids) if seg_ids is not None else None
        h = self._run_layers(ids, embed, seg)
        h_trunk = self.norm_f(h)
        if detach_trunk:
            embed = mx.stop_gradient(embed)
            h_trunk = mx.stop_gradient(h_trunk)

        aux_logits = []
        h_ntp = h_trunk
        if getattr(self.config, "mtp_depth", 0) > 0 and len(self.mtp_blocks) > 0:
            curr_h = h_trunk
            L = ids.shape[1]
            shared_weight = self.embedding.weight if self._tie_embeddings else self.lm_head.weight
            if detach_trunk:
                shared_weight = mx.stop_gradient(shared_weight)
            alpha = float(getattr(self.config, "mtp_soft_kl_weight", 0.0))
            lam = float(getattr(self.config, "mtp_loss_weight", 0.3))
            use_soft_kl = soft_kl_scales is not None or alpha > 0.0
            kl_shift = None
            for k, mtp_block in enumerate(self.mtp_blocks, start=1):
                if L <= k:
                    break
                h_in = curr_h[:, : L - k, :]
                e_in = embed[:, k:, :]
                seg_in = seg[:, : L - k] if seg is not None else None
                mtp_logit, next_h = mtp_block(
                    h_in, e_in, shared_embedding_weight=shared_weight, seg_ids=seg_in, return_hidden=True
                )
                aux_logits.append(mtp_logit)
                if use_soft_kl:
                    if soft_kl_scales is not None:
                        c_k = float(soft_kl_scales[k - 1]) if (k - 1) < len(soft_kl_scales) else 0.0
                    else:
                        c_k = alpha * lam * (L / (L - k))
                    if c_k != 0.0:
                        next_h_f32 = _f32(next_h)
                        delta = c_k * (mx.stop_gradient(next_h_f32) - next_h_f32)
                        padded = mx.pad(delta, [(0, 0), (k, 0), (0, 0)])
                        kl_shift = padded if kl_shift is None else (kl_shift + padded)
                curr_h = next_h
            if kl_shift is not None:
                h_ntp = _f32(h_trunk) + kl_shift
        if detach_trunk:
            head_w = mx.stop_gradient(
                self.embedding.weight if self._tie_embeddings else self.lm_head.weight
            )
            logits = _f32(h_ntp) @ _f32(head_w).T
        else:
            logits = self._head(h_ntp)
        return logits, aux_logits

    def forward_hidden(self, token_batch: Array, seg_ids: Array = None) -> Array:
        """Full-sequence forward pass returning post-norm hidden states (batch, seq_len, d_model) (#387)."""
        ids = mx.array(token_batch)
        h = _cast(self.embedding(ids), self._cd)
        seg = mx.array(seg_ids) if seg_ids is not None else None
        h = self._run_layers(ids, h, seg)
        return self.norm_f(h)

    def forward_with_critics(
        self,
        token_batch: Array = None,
        critic_names: Optional[Sequence[str]] = None,
        seg_ids: Array = None,
        **kwargs,
    ) -> Tuple[Array, Dict[str, Any]]:
        if token_batch is None and "input_ids" in kwargs:
            token_batch = kwargs.pop("input_ids")
        ids = mx.array(token_batch)
        h = _cast(self.embedding(ids), self._cd)
        seg = mx.array(seg_ids) if seg_ids is not None else None
        h = self._run_layers(ids, h, seg)
        h_post_norm = self.norm_f(h)
        logits = self._head(h_post_norm)

        critic_outputs = {}
        if self.critic_heads:
            names = critic_names if critic_names is not None else list(self.critic_heads.keys())
            for name in names:
                if name not in self.critic_heads:
                    raise KeyError(f"Critic head {name!r} not found in model critic_heads")
                head = self.critic_heads[name]
                critic_outputs[name] = head.predict(h_post_norm)
        return logits, critic_outputs

    def prefill(self, token_batch: Array, seg_ids: Array = None, *,
                last_only: bool = False) -> Tuple[Array, State]:
        """One parallel scan over the whole prompt -> (logits, state). See
        `ModelInterface.prefill` for the contract (fresh-session only, no seg_ids)."""
        if seg_ids is not None:
            raise NotImplementedError(
                "prefill does not support seg_ids (#165): the SSD carry-out row is masked "
                "to zeros under the packing-aware scan, the conv window can straddle a "
                "document boundary, and AttentionBlock.step has no per-document masking. "
                "Use forward(token_batch, seg_ids) for packed training sequences.")
        return self._prefill_impl(token_batch, state=None, last_only=last_only)

    def prefill_with_state(
        self,
        token_batch: Array,
        state: State,
        *,
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        """Consume a multi-token suffix in one parallel scan starting from `state` (#555)."""
        return self._prefill_impl(token_batch, state=state, last_only=last_only)

    def _prefill_impl(
        self,
        token_batch: Array,
        *,
        state: Optional[State],
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        ids = mx.array(token_batch)
        if ids.shape[1] < 1:
            raise ValueError("prefill requires seq_len >= 1 (got 0)")
        h = _cast(self.embedding(ids), self._cd)
        if self._use_block_attn_res:
            return self._prefill_attn_res(ids, h, state=state, last_only=last_only)
        new_state = []
        if not self._use_engram:
            # Raw layers, NOT self._layer_fns: grad checkpointing is a training concern
            # (prefill is inference) and those closures thread no state.
            layer_states = state if state is not None else [None] * len(self.layers)
            for layer, st_in in zip(self.layers, layer_states):
                h, st = layer.forward_prefill(h, state=st_in)
                new_state.append(st)
            h = self.norm_f(h)
            if last_only:
                h = h[:, -1]                                 # (B, d_model) -> logits (B, V)
            return self._head(h), new_state

        if state is not None:
            layer_states, engram_hist_in, engram_convs_in = state
        else:
            layer_states = [None] * len(self.layers)
            engram_hist_in = None
            engram_convs_in = None
        engram_indices = self._engram_indices_seq(ids, None, history=engram_hist_in)
        engram_conv_states = []
        for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
            e_idx = self._engram_layer_map.get(i)
            if e_idx is not None:
                est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                h, est = self.engram_blocks[e_idx].forward_prefill(
                    h, engram_indices, conv_state=est_in
                )
                engram_conv_states.append(est)
            h, st = layer.forward_prefill(h, state=st_in)
            new_state.append(st)
        B_, L = ids.shape
        hist_len = self.config.engram_max_order - 1
        if engram_hist_in is not None:
            if hist_len > 0:
                engram_hist = mx.concatenate(
                    [engram_hist_in.astype(mx.int64), ids.astype(mx.int64)], axis=1
                )[:, -hist_len:]
            else:
                engram_hist = mx.zeros((B_, 0), dtype=mx.int64)
        elif L >= hist_len:
            engram_hist = ids[:, -hist_len:].astype(mx.int64)
        else:
            engram_hist = mx.pad(ids.astype(mx.int64), [(0, 0), (hist_len - L, 0)])
        h = self.norm_f(h)
        if last_only:
            h = h[:, -1]
        return self._head(h), (new_state, engram_hist, engram_conv_states)

    def _prefill_attn_res(
        self,
        ids: Array,
        h0: Array,
        *,
        state: Optional[State] = None,
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        bank: List[Array] = [h0]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        n_layers = len(self.layers)
        new_state = []
        if self._use_engram:
            if state is not None:
                layer_states, engram_hist_in, engram_convs_in = state
            else:
                layer_states = [None] * n_layers
                engram_hist_in = None
                engram_convs_in = None
            engram_indices = self._engram_indices_seq(ids, None, history=engram_hist_in)
        else:
            layer_states = state if state is not None else [None] * n_layers
            engram_hist_in = None
            engram_convs_in = None
            engram_indices = None
        engram_conv_states = []

        if self.config.attn_res_granularity == "sublayer":
            for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                        e_delta, est = self.engram_blocks[e_idx].forward_prefill(
                            h_mix, engram_indices, conv_state=est_in, return_delta=True
                        )
                        engram_conv_states.append(est)
                        h_mix = h_mix + e_delta
                d_mix, st = layer.mixer.forward_prefill(h_mix, state=st_in, return_delta=True)
                new_state.append(st)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd)
                d_moe, _ = layer.moe.forward_prefill(h_moe, return_delta=True)
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(2 * n_layers, bank, partial, self._cd)
        else:
            for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
                h_in = self.attn_res.read(i, bank, partial, self._cd)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                        e_delta, est = self.engram_blocks[e_idx].forward_prefill(
                            h_in, engram_indices, conv_state=est_in, return_delta=True
                        )
                        engram_conv_states.append(est)
                        h_in = h_in + e_delta
                delta, st = layer.forward_prefill(h_in, state=st_in, return_delta=True)
                new_state.append(st)
                if e_delta is not None:
                    delta = e_delta + delta
                partial = delta if partial is None else (partial + delta)
                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(n_layers, bank, partial, self._cd)

        h_out = self.norm_f(h_out)
        if last_only:
            h_out = h_out[:, -1]
        if not self._use_engram:
            return self._head(h_out), new_state
        B_, L = ids.shape
        hist_len = self.config.engram_max_order - 1
        if engram_hist_in is not None:
            if hist_len > 0:
                engram_hist = mx.concatenate(
                    [engram_hist_in.astype(mx.int64), ids.astype(mx.int64)], axis=1
                )[:, -hist_len:]
            else:
                engram_hist = mx.zeros((B_, 0), dtype=mx.int64)
        elif L >= hist_len:
            engram_hist = ids[:, -hist_len:].astype(mx.int64)
        else:
            engram_hist = mx.pad(ids.astype(mx.int64), [(0, 0), (hist_len - L, 0)])
        return self._head(h_out), (new_state, engram_hist, engram_conv_states)

    def _step_attn_res(
        self, ids: Array, h0: Array, state: State, *, return_hidden: bool = False, reset_mask: Array = None
    ) -> Union[Tuple[Array, State], Tuple[Array, State, Array]]:
        bank: List[Array] = [h0]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        n_layers = len(self.layers)

        if self._use_engram:
            layer_states, engram_hist, engram_convs = state
            engram_indices, new_hist = self._engram_indices_step(ids, engram_hist, reset_mask=reset_mask)
            engram_idx_list = [engram_indices[t] for t in range(engram_indices.shape[0])]
            new_engram_convs = []
        else:
            layer_states = state
            engram_idx_list = None
            new_hist = None
            new_engram_convs = None
        new_layer_states = []

        if self.config.attn_res_granularity == "sublayer":
            for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd)
                e_delta = None
                if self._use_engram:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        e_delta, est = self.engram_blocks[e_idx].step(
                            h_mix, engram_idx_list, engram_convs[e_idx],
                            reset_mask=reset_mask, return_delta=True
                        )
                        new_engram_convs.append(est)
                        h_mix = h_mix + e_delta
                if isinstance(layer.mixer, GDN2Block):
                    d_mix, st2 = layer.mixer.step(h_mix, st, reset_mask=reset_mask, return_delta=True)
                else:
                    d_mix, st2 = layer.mixer.step(h_mix, st, return_delta=True)
                new_layer_states.append(st2)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd)
                d_moe, _ = layer.moe.step(h_moe, None, return_delta=True)
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(2 * n_layers, bank, partial, self._cd)
        else:
            for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
                h_in = self.attn_res.read(i, bank, partial, self._cd)
                e_delta = None
                if self._use_engram:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        e_delta, est = self.engram_blocks[e_idx].step(
                            h_in, engram_idx_list, engram_convs[e_idx],
                            reset_mask=reset_mask, return_delta=True
                        )
                        new_engram_convs.append(est)
                        h_in = h_in + e_delta
                if isinstance(layer, (GDN2Block, PairedBlock)):
                    delta, st2 = layer.step(h_in, st, reset_mask=reset_mask, return_delta=True)
                else:
                    delta, st2 = layer.step(h_in, st, return_delta=True)
                new_layer_states.append(st2)
                if e_delta is not None:
                    delta = e_delta + delta
                partial = delta if partial is None else (partial + delta)
                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(n_layers, bank, partial, self._cd)

        h_norm = self.norm_f(h_out)
        logits = self._head(h_norm)
        new_state = (new_layer_states, new_hist, new_engram_convs) if self._use_engram else new_layer_states
        if return_hidden:
            return logits, new_state, h_norm
        return logits, new_state

    def step(self, token: Array, state: State, *, return_hidden: bool = False,
             reset_mask: Array = None) -> Union[Tuple[Array, State], Tuple[Array, State, Array]]:
        ids = mx.array(token)
        h = _cast(self.embedding(ids), self._cd)
        if self._use_block_attn_res:
            return self._step_attn_res(ids, h, state, return_hidden=return_hidden, reset_mask=reset_mask)
        if not self._use_engram:
            new_state = []
            for layer, st in zip(self.layers, state):
                if isinstance(layer, (GDN2Block, PairedBlock)):
                    h, st2 = layer.step(h, st, reset_mask=reset_mask)
                else:
                    h, st2 = layer.step(h, st)
                new_state.append(st2)
            h_norm = self.norm_f(h)
            logits = self._head(h_norm)
            if return_hidden:
                return logits, new_state, h_norm
            return logits, new_state

        layer_states, engram_hist, engram_convs = state
        engram_indices, new_hist = self._engram_indices_step(ids, engram_hist, reset_mask=reset_mask)
        engram_idx_list = [engram_indices[t] for t in range(engram_indices.shape[0])]
        new_layer_states = []
        new_engram_convs = []
        for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
            e_idx = self._engram_layer_map.get(i)
            if e_idx is not None:
                h, est = self.engram_blocks[e_idx].step(
                    h, engram_idx_list, engram_convs[e_idx], reset_mask=reset_mask
                )
                new_engram_convs.append(est)
            if isinstance(layer, (GDN2Block, PairedBlock)):
                h, st2 = layer.step(h, st, reset_mask=reset_mask)
            else:
                h, st2 = layer.step(h, st)
            new_layer_states.append(st2)
        h_norm = self.norm_f(h)
        logits = self._head(h_norm)
        new_state = (new_layer_states, new_hist, new_engram_convs)
        if return_hidden:
            return logits, new_state, h_norm
        return logits, new_state

    def step_mtp(
        self, h_last: Array, token_pred: Array, state: Optional[State] = None, depth: int = 1
    ) -> Tuple[Array, State]:
        if not (1 <= depth <= len(self.mtp_blocks)):
            raise ValueError(f"depth={depth} invalid for mtp_blocks of length {len(self.mtp_blocks)}")
        if state is None:
            state = self.init_mtp_state(h_last.shape[0], depth=depth)
        embed = _cast(self.embedding(mx.array(token_pred)), self._cd)
        shared_weight = self.embedding.weight if self._tie_embeddings else self.lm_head.weight
        return self.mtp_blocks[depth - 1].step(h_last, embed, state, shared_embedding_weight=shared_weight)

    def init_mtp_state(self, batch_size: int, depth: int = 1) -> State:
        """Fresh recurrent state for the MTP block at specified depth."""
        c = self.config
        di, k = c.d_inner, c.d_conv
        H, P, N = c.n_heads, c.head_dim, c.d_state
        return (mx.zeros((batch_size, k - 1, di)), mx.zeros((batch_size, H, P, N)))

    def eval_batch_ce(self, inputs: Array, targets: Array) -> float:
        """Fast on-device cross-entropy evaluation: avoids transferring full (B, L, V) logits to host."""
        logits = self.forward(inputs)
        V = logits.shape[-1]
        t = mx.array(targets).reshape(-1).astype(mx.int32)
        ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="mean")
        return float(ce.item())

    def eval_token_ce(
        self, token_batch: Array, targets: Array, seg_ids: Array = None
    ) -> np.ndarray:
        """No-grad per-token fp32 cross-entropy returning `(B, L)` `float32` NumPy (#549)."""
        logits = mx.stop_gradient(self.forward(token_batch, seg_ids))
        # Drain transient forward-pass stats so scoring never pollutes a subsequent train step.
        self.pop_moe_routing_stats()
        self.pop_moe_seq_aux_loss()
        self.pop_attention_max_logits()
        B, L, V = logits.shape
        t = mx.array(targets).reshape(-1).astype(mx.int32)
        ce = nn.losses.cross_entropy(
            logits.reshape(-1, V).astype(mx.float32), t, reduction="none"
        ).reshape(B, L)
        mx.eval(ce)
        return np.array(ce, dtype=np.float32)

    def eval_masked_batch_ce(self, inputs: Array, targets: Array, mask: Array) -> Tuple[float, float]:
        """Fast on-device masked cross-entropy evaluation: returns (total_weighted_ce, total_mask_weight)."""
        logits = self.forward(inputs)
        V = logits.shape[-1]
        t = mx.array(targets).reshape(-1).astype(mx.int32)
        ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        m = mx.array(mask).reshape(-1).astype(mx.float32)
        wsum = float(m.sum().item())
        if wsum == 0.0:
            return 0.0, 0.0
        tot = float((ce * m).sum().item())
        return tot, wsum


    def verify_block(self, tokens: Sequence[int], state: State):
        """Speculative-decoding verify pass (#52): consume `tokens` (a HOST-side sequence
        of int ids) through the `step` recurrence from `state`, returning the per-token
        next-token logits and the per-token states in a SINGLE graph eval.

        Identical in value to calling `step` token-by-token — but evaluating the whole
        block at once amortizes the per-token kernel-launch/sync that dominates batch-1
        decode, which is where speculative decoding's wall-clock win comes from. Returns
        `(logits_list, state_list)` of length len(tokens); `state_list[i]` is the state
        after consuming `tokens[:i+1]`, so the caller can roll back to the accepted prefix
        without recomputing. `tokens` is normalized to host ints ONCE up front so a stray
        MLX-array argument can't force a per-token host sync inside the loop."""
        toks = [int(t) for t in tokens]
        logits_list, state_list = [], []
        h_state = state
        for tok in toks:
            logit, h_state = self.step(mx.array([tok]), h_state)
            logits_list.append(logit)
            state_list.append(h_state)
        # One eval realizes the whole block (logits + every intermediate state) together.
        leaves = list(logits_list)
        for st in state_list:
            leaves.extend(v for _, v in tree_flatten(st))
        mx.eval(leaves)
        return logits_list, state_list

    # --- distillation matching accessors (#100) ------------------------------
    def hidden_states(self, token_batch: Array) -> Tuple[Array, ...]:
        """Per-layer hidden states: the embedding output followed by each layer's output
        (length n_layers + 1) — the HF hidden-states convention. (Was the `hidden-align`
        distillation accessor #100; the M10 distillation consumers were removed in #189.)"""
        ids = mx.array(token_batch)
        h = _cast(self.embedding(ids), self._cd)
        hs = [h]
        engram_indices = self._engram_indices_seq(ids, None) if self._use_engram else None
        # Use the checkpointed layer closures (not raw forward_seq) so the hidden-align
        # distill stage respects grad_checkpoint — otherwise every layer's activations
        # are retained in backward at student depth and the run swaps.
        for i, layer_fn in enumerate(self._layer_fns):
            if self._use_engram:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_fns[e_idx](h, engram_indices)
            h = layer_fn(h)
            hs.append(h)
        return tuple(hs)

    def mixing_matrices(self, token_batch: Array) -> List[Tuple[int, Array]]:
        """For the `mixing-match` stage: each Mamba layer's head-averaged mixing matrix
        `(B, L, L)` paired with its layer index. Attention AND MoE layers are skipped
        (`MoEBlock` has no `mixing_matrix` — it is pointwise, not a mixer; matches
        `cuda_backend.CUDAMambaModel.mixing_matrices`)."""
        ids = mx.array(token_batch)
        h = _cast(self.embedding(ids), self._cd)
        engram_indices = self._engram_indices_seq(ids, None) if self._use_engram else None
        out: List[Tuple[int, Array]] = []
        # Advance through the checkpointed closures (grad_checkpoint-aware); the mixing
        # matrix itself is read off the layer input separately.
        for i, (layer, layer_fn) in enumerate(zip(self.layers, self._layer_fns)):
            if self._use_engram:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_fns[e_idx](h, engram_indices)
            # Materialize `h` before forking it into two independent consumers
            # (`layer.mixing_matrix(h)` below and `layer_fn(h)`'s own advance). Without
            # this barrier, MLX has been observed to silently corrupt a LATER, unrelated
            # call — `prefill(..., last_only=True)` on this same model — even though every
            # value read back from THIS function is itself correct. Not a tolerance issue,
            # so it is mitigated here rather than loosened at any gate.
            #
            # #298 CORRECTION: this barrier REDUCES but does NOT eliminate the corruption.
            # Measured 2026-08-19 by `scripts/probe_mlx_buffer_reuse.py --pattern mixing
            # --barrier --trials 40`: still 18/40 corrupt trials on toy.yaml and 20/40 on
            # toy-moe.yaml (0/40 on toy-hybrid.yaml). The mitigation that actually holds is
            # `set_cache_limit(0)` ON TOP of this barrier — 0/40 on all three configs, and
            # on mlx 0.31.2/0.32.0/0.32.1 alike. Every path that writes a checked-in oracle
            # runs under both (see `scripts/export_parity_fixture.py`'s
            # `disable_buffer_cache`), but a caller invoking `mixing_matrices` outside the
            # exporter and its four test modules is NOT protected by this barrier alone.
            # The defect is upstream and unfixed; see
            # `docs/design/14-inference-engine.md` §"MLX 0.32.0 buffer reuse (#298)".
            mx.eval(h)
            mixer = layer.mixer if isinstance(layer, PairedBlock) else layer
            if isinstance(mixer, MambaBlock):
                m = mixer.mixing_matrix(h).mean(axis=1)    # head-average -> (B,L,L)
                out.append((i, m))
            h = layer_fn(h)
        return out

    # --- Loss-Free-Balancing accessors (#213) ---------------------------------
    def moe_blocks(self) -> List["MoEBlock"]:
        """This model's MoE layers, in layer order — the accessor the balancer wiring
        (`src/model/mlx_train_step.py`, the training drivers) uses."""
        return [
            l.moe if isinstance(l, PairedBlock) else l
            for l in self.layers
            if isinstance(l, (MoEBlock, PairedBlock))
        ]

    def set_moe_biases(self, biases: List[List[float]]) -> None:
        """Push per-layer route-bias vectors (`MoEBalancer.biases()`) into each MoE
        block, in layer order.

        A layer-count mismatch raises rather than `zip`-truncating: leaving some routers
        on the old bias while others take the new one is a partially-activated routing
        state that would be very hard to notice mid-run. Per-vector length is checked by
        `MoEBlock.set_route_bias`."""
        blocks = self.moe_blocks()
        if len(biases) != len(blocks):
            raise ValueError(
                f"got {len(biases)} bias vectors for {len(blocks)} MoE layers."
            )
        for block, vec in zip(blocks, biases):
            block.set_route_bias(vec)

    def moe_biases(self) -> List[List[float]]:
        """Per-MoE-layer route biases as host floats, in layer order (an inactive block
        reports `[]`). The read-back the drivers use to re-seed the portable `MoEBalancer`
        from just-loaded weights after a resume (#213 D3) — one copy of the numbers, in
        the model, with no second checkpoint field to drift from it."""
        return [block.route_bias() for block in self.moe_blocks()]

    def set_moe_load_counting(self, flag: bool) -> None:
        """Enable/disable per-expert load counting on every MoE block (#213 D4). Off by
        default; the training wiring turns it on exactly when a balancer is present."""
        for block in self.moe_blocks():
            block.set_load_counting(flag)

    def pop_moe_load(self) -> List[List[float]]:
        """Per-MoE-layer accumulated expert-load counts since the last pop (in layer
        order), resetting each block's accumulator. `[]` when the model has no MoE
        layers (dense / hybrid-only models)."""
        return [block.pop_load() for block in self.moe_blocks()]

    def pop_moe_routing_stats(self) -> List[dict]:
        """Per-MoE-layer routing diagnostics since the last pop, in layer order (#217).

        Each entry is `MoEBlock.pop_routing_stats()`'s dict. `[]` for a model with no MoE
        layers. This is the ONLY pop the train step performs — it drains the load counters
        as well, so `pop_moe_load()` must not also be called for the same step.
        """
        return [block.pop_routing_stats() for block in self.moe_blocks()]

    def pop_moe_seq_aux_loss(self) -> Optional[Array]:
        """Return and clear the differentiable sequence-wise MoE balance loss from the
        most recent forward pass (#491), or `None` when inactive."""
        aux = self._last_seq_aux_loss
        self._last_seq_aux_loss = None
        return aux

    def set_moe_routing_record(self, flag: bool) -> None:
        """Enable/disable rollout top_k routing recording on every MoE block (#488 R3)."""
        for block in self.moe_blocks():
            block.set_routing_record(flag)

    def pop_moe_recorded_routing(self) -> List[List[np.ndarray]]:
        """Return and clear recorded rollout top_k routing per MoE layer (#488 R3)."""
        return [block.pop_recorded_routing() for block in self.moe_blocks()]

    def set_moe_replay_routing(
        self, routing: Optional[Sequence[Optional[np.ndarray]]]
    ) -> None:
        """Set or clear per-layer replay top_k routing on every MoE block (#488 R3)."""
        blocks = self.moe_blocks()
        if routing is None:
            for block in blocks:
                block.set_replay_routing(None)
            return
        if len(routing) != len(blocks):
            raise ValueError(
                f"got {len(routing)} replay routing arrays for {len(blocks)} MoE layers."
            )
        for block, layer_ids in zip(blocks, routing):
            block.set_replay_routing(layer_ids)

    def attention_blocks(self) -> List[AttentionBlock]:
        """Hybrid attention blocks in layer order (mirrors CUDAMambaModel, #483)."""
        out: List[AttentionBlock] = []
        for layer in self.layers:
            mixer = layer.mixer if isinstance(layer, PairedBlock) else layer
            if isinstance(mixer, AttentionBlock):
                out.append(mixer)
        return out

    def set_qk_clip_tracking(self, flag: bool) -> None:
        for block in self.attention_blocks():
            block.set_qk_clip_tracking(flag)

    def pop_attention_max_logits(self) -> List[Optional[Array]]:
        return [block.pop_qk_max_logits() for block in self.attention_blocks()]

    def init_state(self, batch_size: int) -> State:
        c = self.config
        di, k = c.d_inner, c.d_conv
        H, P, N = c.n_heads, c.head_dim, c.d_state
        Ha_kv, Dh = c.n_kv_heads_resolved, c.attn_head_dim
        # Per Mamba layer: (conv window (B,k-1,di), SSM state (B,H,P,N)).
        # Per attention layer: a zero-length KV cache (k,v), each (B,Ha_kv,0,Dh), grown by step.
        def layer_state(i):
            if c.is_attention_layer(i):
                if c.use_mla:
                    dc = c.mla_latent_dim_resolved
                    dr = c.mla_rope_dim_resolved
                    return (mx.zeros((batch_size, 1, 0, dc)), mx.zeros((batch_size, 1, 0, dr)))
                z = mx.zeros((batch_size, Ha_kv, 0, Dh))
                return (z, z)
            if c.block_mode != "paired" and c.is_moe_layer(i):
                z = mx.zeros((batch_size, 0))     # MoE FFN is stateless; placeholder pair
                return (z, z)                     # (keeps tuple structure valid)
            if c.recurrent_mixer == "gdn2":
                Hg, Dg, dg = c.gdn_n_heads_resolved, c.gdn_head_dim, c.gdn_d_inner
                conv_s = mx.zeros((batch_size, c.gdn_conv_width - 1, 3 * dg), dtype=mx.float32)
                S_s = mx.zeros((batch_size, Hg, Dg, Dg), dtype=mx.float32)
                prev_v = (
                    mx.zeros((batch_size, Hg, Dg), dtype=mx.float32)
                    if c.gdn_use_trapezoidal
                    else mx.zeros((batch_size, 0), dtype=mx.float32)
                )
                pos_s = mx.zeros((batch_size,), dtype=mx.int32)
                return (conv_s, S_s, prev_v, pos_s)
            return (mx.zeros((batch_size, k - 1, di)), mx.zeros((batch_size, H, P, N)))
        layer_states = [layer_state(i) for i in range(self.config.n_layers)]
        if not self._use_engram:
            return layer_states
        engram_hist = mx.zeros((batch_size, c.engram_max_order - 1), dtype=mx.int64)
        engram_convs = [
            mx.zeros((batch_size, c.engram_conv_width - 1, c.d_model), dtype=mx.float32)
            if c.engram_conv_width > 0
            else mx.zeros((batch_size, 0), dtype=mx.float32)
            for _ in c.engram_layers
        ]
        return (layer_states, engram_hist, engram_convs)

    def get_state(self) -> State:
        return self._state

    def set_state(self, state: State) -> None:
        self._state = state

    def clone_state(self, state: State) -> State:
        # MLX arrays are immutable, so rebuilding the list/tuples (arrays shared) yields
        # an independent snapshot: later `step`s allocate new arrays rather than mutate.
        if self._use_engram:
            layer_states, engram_hist, engram_convs = state
            return ([tuple(st) for st in layer_states], engram_hist, list(engram_convs))
        return [tuple(st) for st in state]

    def save(self, path: str) -> None:
        from ..train.checkpoint import save_weights
        save_weights(self._portable_state_dict(), path, config=self.config)

    def load(self, path: str) -> None:
        from ..train.checkpoint import load_weights
        load_weights(self, path)

    # `moe_route_bias.{layer_index}` — the MoE route bias's key prefix in the portable
    # weights (#213 D3). Not a parameter (see MoEBlock.__init__), so it is added/popped
    # explicitly around the `tree_flatten(self.parameters())` path rather than riding it.
    _MOE_BIAS_PREFIX = "moe_route_bias."

    def _portable_state_dict(self) -> dict:
        # Flatten MLX params to {name: numpy array} for safetensors. With tied
        # embeddings there is no separate head param, so nothing to drop.
        out = {k: np.array(v) for k, v in tree_flatten(self.parameters())}
        # Loss-Free-Balancing bias (#213 D3): it rides in the PORTABLE weights, not the
        # resume bundle. It is routing state that changes the model's function at
        # inference — a model served or evaluated from weights.safetensors must route the
        # way it was trained, and #214 must be able to load an MLX-trained MoE checkpoint
        # into CUDA and route identically. `src/train/checkpoint.py`'s split is explicit:
        # weights port across backends, optimizer state does not need to.
        # The key is emitted ONLY for a block whose bias is active — an unconditional key
        # would break `sum(v.size) == cfg.num_parameters()` (tests/test_moe.py,
        # tests/test_sizing_mlx.py), and the bias genuinely is not a parameter, so it does
        # not belong in num_parameters() either way.
        for i, layer in enumerate(self.layers):
            moe_blk = layer.moe if isinstance(layer, PairedBlock) else layer
            if isinstance(moe_blk, MoEBlock) and moe_blk._bias_active:
                out[f"{self._MOE_BIAS_PREFIX}{i}"] = np.array(moe_blk._route_bias)
        return out

    def _load_portable(
        self,
        weights: dict,
        *,
        skip_keys: Optional[set] = None,
        allow_missing_mtp: bool = False,
    ) -> None:
        # Pop the non-parameter route-bias keys first — they must never reach
        # `Module.update`, which only knows about the parameter tree. Absent keys (an old
        # checkpoint, balancing off, a dense model) simply leave every block inactive.
        if not skip_keys and getattr(self, "engram_blocks", None):
            for blk in self.engram_blocks:
                blk.clear_int8_tables()
        biases, params = {}, []
        for k, v in weights.items():
            if skip_keys and k in skip_keys:
                continue
            if k.startswith(self._MOE_BIAS_PREFIX):
                biases[int(k[len(self._MOE_BIAS_PREFIX):])] = v
            else:
                params.append((k, mx.array(v)))
        if allow_missing_mtp:
            expected_keys = {k for k, _ in tree_flatten(self.parameters())}
            provided_keys = {k for k, _ in params}
            allowed_skip = set(skip_keys) if skip_keys else set()
            unexpected = sorted(provided_keys - expected_keys)
            missing = sorted(
                k for k in (expected_keys - provided_keys - allowed_skip)
                if not k.startswith("mtp_blocks.")
            )
            if unexpected or missing:
                raise RuntimeError(
                    f"load_portable mismatch (allow_missing_mtp=True): "
                    f"missing={missing}, unexpected={unexpected}"
                )
        self.update(tree_unflatten(params))
        for i, vec in biases.items():
            # Check the key names a real MoE layer before indexing: a balanced checkpoint
            # loaded into a dense or differently-interleaved config would otherwise die on
            # an IndexError / AttributeError deep in the load, with nothing pointing at the
            # actual mismatch. (Per-vector length is checked by `set_route_bias`.)
            moe_blk = None
            if 0 <= i < len(self.layers):
                moe_blk = self.layers[i].moe if isinstance(self.layers[i], PairedBlock) else self.layers[i]
            if not isinstance(moe_blk, MoEBlock):
                raise ValueError(
                    f"checkpoint has {self._MOE_BIAS_PREFIX}{i}, but layer {i} of this "
                    "config is not an MoE layer — the weights and the config disagree "
                    "about the MoE interleave."
                )
            moe_blk.set_route_bias(np.asarray(vec).reshape(-1).tolist())
        mx.eval(self.parameters())

    def _load_engram_int8_tables(self, engram_int8_map: dict) -> None:
        """Install per-row symmetric INT8 Engram tables on each `EngramBlock` (#550)."""
        engram_blocks = getattr(self, "engram_blocks", None) or []
        for e_idx, blk in enumerate(engram_blocks):
            q_list, s_list = [], []
            for t in range(blk.n_tables):
                key = f"engram_blocks.{e_idx}.engram_tables.{t}"
                if key not in engram_int8_map:
                    raise ValueError(f"missing INT8 Engram table key {key!r}")
                q, s = engram_int8_map[key]
                q_list.append(q)
                s_list.append(s)
            blk.load_int8_tables(q_list, s_list)


def _apply_cache_disable() -> int:
    """Drop MLX's buffer cache and pin its limit to 0; return the previous limit (#298)."""
    prev = mx.set_cache_limit(0)
    confirm = mx.set_cache_limit(0)
    mx.clear_cache()
    held = mx.get_cache_memory()
    if confirm != 0 or held != 0:
        mx.set_cache_limit(prev)
        raise RuntimeError(
            f"mx.set_cache_limit(0) did not take effect on mlx {mx.__version__}: a second "
            f"set_cache_limit(0) reported a prior limit of {confirm!r} and the buffer pool "
            f"still holds {held!r} bytes."
        )
    return prev


from contextlib import contextmanager


@contextmanager
def disable_buffer_cache():
    """Scoped form: disable MLX's buffer cache, restoring the previous limit on exit."""
    prev = _apply_cache_disable()
    try:
        yield
    finally:
        mx.set_cache_limit(prev)


def disable_buffer_cache_for_process() -> None:
    """Unscoped form: disable MLX's buffer cache for the rest of this interpreter."""
    _apply_cache_disable()
