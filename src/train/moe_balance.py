"""Loss-Free-Balancing policy for MoE routers (portable — never imports a backend).

DeepSeek-V3-style Loss-Free-Balancing (Wang et al., 2024): instead of an auxiliary
load-balancing loss added to the training objective (which fights the primary loss and
needs a hand-tuned weight), a per-expert BIAS is added to the router's *selection*
score only — the gate weight used to combine expert outputs stays the UNBIASED softmax
probability. The bias is nudged after every optimizer step from that step's per-expert
token counts, entirely OUTSIDE the gradient:

    s_i = logit_i + b_i            # selection score (ranks the top-k)
    gate_i = softmax(logit)_i      # UNBIASED — bias never touches the combination weight
    b_i += rate * sign(mean(load) - load_i)     # after the step, from routed-token counts

Under-used experts (load below the layer mean) gain bias and route more; over-used
experts lose bias and route less. No aux loss touches the objective.

One policy object manages ALL MoE layers (`bias` is `[n_layers][n_experts]`), mirroring
the single-object `DynamicLossScaler` precedent (`src/train/loss_scale.py`) and giving a
single place for the numbers to live. This module holds ONLY the number policy — the
backend computes hardware-dependent per-expert load counts (from its own router forward)
and calls `update(loads)` here; keeping the policy above the seam makes it unit-testable
without MLX and ready for a future CUDA MoE router (#214) to reuse unchanged.

Persistence note (#213 D3): the bias itself is NOT checkpointed here. It rides in the
PORTABLE weights (`MLXMambaModel._portable_state_dict`'s `moe_route_bias.*` keys) because
it is routing state that changes the model's function at inference — a model served or
evaluated from `weights.safetensors` must route the way it was trained. The drivers
re-seed this object from the model after a resume (`load_state_dict({"bias":
model.moe_biases()})`), so there is exactly one copy of the numbers. `rate` is a
hyperparameter read from config, not state, so the bias vector is this policy's entire
state.
"""

from __future__ import annotations


import math


_VALID_MODES = ("sign", "quantile", "pid", "id")
_PID_INTEGRAL_CLAMP = 10.0


def annealed_balance_rate(
    base_rate: float, progress: float, anneal_frac: float = 0.04
) -> float:
    """Linearly decay the effective MoE bias-update rate `gamma` to 0.0 over the final
    `anneal_frac` fraction of training tokens (#491, DeepSeek-V3 3.5-5% window).

    - `anneal_frac == 0.0`: disabled, always returns `base_rate`.
    - `progress <= 1.0 - anneal_frac`: returns `base_rate`.
    - `1.0 - anneal_frac < progress < 1.0`: linear decay to 0.0.
    - `progress >= 1.0`: returns `0.0`.
    """
    if (
        isinstance(progress, bool)
        or not isinstance(progress, (int, float))
        or not math.isfinite(progress)
    ):
        raise ValueError(f"progress={progress!r} must be a finite float")
    if (
        isinstance(anneal_frac, bool)
        or not isinstance(anneal_frac, (int, float))
        or not math.isfinite(anneal_frac)
        or not (0.0 <= anneal_frac <= 1.0)
    ):
        raise ValueError(
            f"anneal_frac={anneal_frac!r} must be a finite float in [0.0, 1.0]"
        )
    base = float(base_rate)
    if anneal_frac <= 0.0:
        return base
    prog = float(progress)
    start = 1.0 - float(anneal_frac)
    if prog <= start:
        return base
    if prog >= 1.0:
        return 0.0
    return base * ((1.0 - prog) / float(anneal_frac))


def sequence_aux_loss(probs, topk_mask, alpha: float = 1e-4) -> float:
    """Portable reference DeepSeek-V3 sequence-wise complementary balance loss (#491,
    arXiv:2412.19437, §2.1.2). Pure Python (no numpy/torch/mlx imports).

    Accepts `probs` and binary `topk_mask` of shape `(B, T, E)` (or `(T, E)` for a
    single sequence):
        f_{b,i} = (E / (k * T)) * sum_t m_{b,t,i}
        P_{b,i} = (1 / T) * sum_t p_{b,t,i}
        L_Bal   = alpha * (1 / B) * sum_b sum_i f_{b,i} * P_{b,i}

    At uniform expert selection (`f_i == 1.0` for all i), `sum_i f_i * P_i == 1.0`,
    so `L_Bal == alpha`. When `alpha == 0.0`, returns `0.0`.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha < 0.0
    ):
        raise ValueError(f"alpha={alpha!r} must be a finite float >= 0.0")
    alpha_f = float(alpha)
    if alpha_f == 0.0:
        return 0.0
    if len(probs) == 0:
        return 0.0
    # Normalize 2D (T, E) -> 3D (1, T, E)
    first = probs[0]
    if len(first) > 0 and not hasattr(first[0], "__len__"):
        probs_batch = [probs]
        mask_batch = [topk_mask]
    else:
        probs_batch = probs
        mask_batch = topk_mask

    if len(probs_batch) != len(mask_batch):
        raise ValueError(
            f"batch size mismatch: probs has {len(probs_batch)}, topk_mask has {len(mask_batch)}"
        )

    batch_losses = []
    for seq_p, seq_m in zip(probs_batch, mask_batch):
        T = len(seq_p)
        if T == 0:
            batch_losses.append(0.0)
            continue
        if len(seq_m) != T:
            raise ValueError(f"seq_len mismatch: probs has {T}, topk_mask has {len(seq_m)}")
        E = len(seq_p[0])
        if E == 0:
            batch_losses.append(0.0)
            continue
        p_sum = [0.0] * E
        m_sum = [0.0] * E
        for t in range(T):
            row_p = seq_p[t]
            row_m = seq_m[t]
            if len(row_p) != E or len(row_m) != E:
                raise ValueError(
                    f"expert dim mismatch at t={t}: expected {E}, got probs={len(row_p)}, mask={len(row_m)}"
                )
            for i in range(E):
                p_sum[i] += float(row_p[i])
                m_sum[i] += float(row_m[i])
        total_sel = sum(m_sum)
        if total_sel <= 0.0:
            batch_losses.append(0.0)
            continue
        seq_dot = 0.0
        for i in range(E):
            f_i = (E * m_sum[i]) / total_sel
            p_i = p_sum[i] / T
            seq_dot += f_i * p_i
        batch_losses.append(alpha_f * seq_dot)

    return sum(batch_losses) / len(batch_losses) if batch_losses else 0.0


class MoEBalancer:
    def __init__(self, n_layers: int, n_experts: int, rate: float = 1e-3,
                 mode: str = "sign", ki: float = 0.1, kd: float = 0.05,
                 anneal_frac: float = 0.0):
        if mode not in _VALID_MODES:
            raise ValueError(
                f"unknown moe_balance_mode {mode!r} (expected one of {_VALID_MODES})"
            )
        if ki < 0.0 or kd < 0.0:
            raise ValueError(f"PID gains must be >= 0.0, got ki={ki}, kd={kd}")
        if (
            isinstance(anneal_frac, bool)
            or not isinstance(anneal_frac, (int, float))
            or not math.isfinite(anneal_frac)
            or not (0.0 <= anneal_frac <= 1.0)
        ):
            raise ValueError(
                f"anneal_frac={anneal_frac!r} must be a finite float in [0.0, 1.0]"
            )
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.base_rate = float(rate)
        self.rate = float(rate)
        self.anneal_frac = float(anneal_frac)
        self.mode = mode
        self.ki = float(ki)
        self.kd = float(kd)
        self.bias: list = [[0.0] * self.n_experts for _ in range(self.n_layers)]
        self._integral: list = [[0.0] * self.n_experts for _ in range(self.n_layers)]
        self._prev_error: list = [[0.0] * self.n_experts for _ in range(self.n_layers)]
        self._has_prev: list[bool] = [False] * self.n_layers
        self._acc_loads: list | None = None
        self.frozen: bool = False

    def set_progress(self, progress: float) -> float:
        """Update the effective bias rate `self.rate` for training `progress` in [0, 1]."""
        self.rate = annealed_balance_rate(self.base_rate, progress, self.anneal_frac)
        return self.rate

    def accumulate(self, micro_loads: list) -> None:
        """Accumulate per-micro-batch expert load counts across a global batch (#458).

        Call `flush_and_update(load_reduce=...)` once per global optimizer step so
        domain-skewed micro-batches combine before any router bias update occurs.
        """
        self._check_shape(micro_loads, "loads")
        if self._acc_loads is None:
            self._acc_loads = [
                list(row) if row else [0.0] * self.n_experts for row in micro_loads
            ]
            return
        for acc_row, row in zip(self._acc_loads, micro_loads):
            if not row:
                continue
            for i, val in enumerate(row):
                acc_row[i] += val

    def flush_and_update(self, load_reduce=None) -> None:
        """Optionally all-reduce accumulated global-batch counts and apply one `update()`."""
        if self._acc_loads is None:
            return
        loads = self._acc_loads
        self._acc_loads = None
        if load_reduce is not None:
            loads = load_reduce(loads)
        self.update(loads)

    def update(self, loads: list) -> None:
        """Nudge each layer's per-expert bias from that layer's per-expert token counts.

        `loads` is `[n_layers][n_experts]` (this step's global-batch routed-token counts,
        per MoE layer in layer order). Pure Python; no numpy/backend.

        Modes (#458, #491):
          - `"sign"` (default): unit step `rate * sign(mean - count)` (byte-identical to #213).
          - `"quantile"`: exact global-batch quantile margin `rate * clip((1/E - f_i) * E, -1, 1)`.
          - `"pid"`: proportional-integral-derivative feedback on normalized load error
            `(mean - count) / mean` with anti-windup integral clamp.
          - `"id"`: ID Balancing (arXiv:2609.39137) — magnitude-aware Integral + conditional
            Derivative without oscillatory proportional jumps; suppresses derivative kicks
            across zero-crossings.

        All four modes are invariant to a uniform positive scale on `loads`, keeping
        `grad_checkpoint` double-counting harmless (#213 D5).
        """
        self._check_shape(loads, "loads")
        if self.frozen or self.rate <= 0.0:
            return
        for layer_idx, (layer_bias, layer_loads) in enumerate(zip(self.bias, loads)):
            if not layer_loads:
                continue
            if self.mode == "sign":
                mean = sum(layer_loads) / len(layer_loads)
                for i, load in enumerate(layer_loads):
                    diff = mean - load
                    sign = (diff > 0) - (diff < 0)   # -1, 0, or +1 (no numpy dependency)
                    layer_bias[i] += self.rate * sign
            elif self.mode == "quantile":
                total = sum(layer_loads)
                if total <= 0:
                    continue
                n = len(layer_loads)
                target = 1.0 / n
                for i, load in enumerate(layer_loads):
                    frac = load / total
                    margin = (target - frac) * n
                    if margin > 1.0:
                        margin = 1.0
                    elif margin < -1.0:
                        margin = -1.0
                    layer_bias[i] += self.rate * margin
            elif self.mode == "id":
                total = sum(layer_loads)
                if total <= 0:
                    continue
                mean = total / len(layer_loads)
                layer_prev = self._prev_error[layer_idx]
                has_prev = self._has_prev[layer_idx]
                for i, load in enumerate(layer_loads):
                    err = (mean - load) / mean
                    if err > 1.0:
                        err = 1.0
                    elif err < -1.0:
                        err = -1.0
                    if has_prev and (err * layer_prev[i] > 0.0):
                        deriv = err - layer_prev[i]
                        raw = err + self.kd * deriv
                        if raw * err < 0.0:
                            raw = 0.0
                    else:
                        raw = err
                    layer_bias[i] += self.rate * raw
                    layer_prev[i] = err
                self._has_prev[layer_idx] = True
            else:  # "pid"
                mean = sum(layer_loads) / len(layer_loads)
                if mean <= 0:
                    continue
                layer_int = self._integral[layer_idx]
                layer_prev = self._prev_error[layer_idx]
                for i, load in enumerate(layer_loads):
                    err = (mean - load) / mean
                    integ = layer_int[i] + err
                    if integ > _PID_INTEGRAL_CLAMP:
                        integ = _PID_INTEGRAL_CLAMP
                    elif integ < -_PID_INTEGRAL_CLAMP:
                        integ = -_PID_INTEGRAL_CLAMP
                    deriv = err - layer_prev[i]
                    layer_bias[i] += self.rate * (err + self.ki * integ + self.kd * deriv)
                    layer_int[i] = integ
                    layer_prev[i] = err

    def _check_shape(self, rows: list, what: str) -> None:
        """Assert `rows` is `[n_layers][n_experts]`, allowing an EMPTY row (a layer with
        no signal yet, or a router that carries no bias). Shared by `update` and
        `load_state_dict` so both fail loudly and identically."""
        if len(rows) != self.n_layers:
            raise ValueError(
                f"{what} has {len(rows)} layers, expected n_layers={self.n_layers}."
            )
        for i, row in enumerate(rows):
            if len(row) not in (0, self.n_experts):
                raise ValueError(
                    f"{what}[{i}] has {len(row)} entries, expected "
                    f"n_experts={self.n_experts} (or 0 for no signal)."
                )

    def biases(self) -> list:
        """Current per-layer bias vectors, for the backend to push into its routers."""
        return [list(b) for b in self.bias]

    @staticmethod
    def utilization_variance(loads: list) -> list:
        """Per-layer variance of the load distribution, normalized to fractions of that
        layer's total routed tokens — the de-collapse metric (lower = more even
        utilization across experts). A layer with zero total load reports 0.0 (no
        signal yet, not "perfectly balanced")."""
        out = []
        for layer_loads in loads:
            total = sum(layer_loads)
            if total <= 0 or not layer_loads:
                out.append(0.0)
                continue
            fracs = [x / total for x in layer_loads]
            n = len(fracs)
            mean = sum(fracs) / n
            out.append(sum((f - mean) ** 2 for f in fracs) / n)
        return out

    @staticmethod
    def load_violations(loads: list) -> tuple[list[float], list[float]]:
        """Per-layer relative load violations `(max_vios, min_vios)` (#487).

        For each layer with positive total load T and mean load c_mean = T / E:
            MaxVio = (max(c) - c_mean) / c_mean >= 0
            MinVio = (c_mean - min(c)) / c_mean >= 0
        so `MaxVio + MinVio == (max(c) - min(c)) / c_mean` is the normalized load span.
        A layer with zero total load reports `(0.0, 0.0)`.
        """
        max_vios: list[float] = []
        min_vios: list[float] = []
        for layer_loads in loads:
            total = sum(layer_loads)
            if total <= 0 or not layer_loads:
                max_vios.append(0.0)
                min_vios.append(0.0)
                continue
            mean = total / len(layer_loads)
            max_vios.append((max(layer_loads) - mean) / mean)
            min_vios.append((mean - min(layer_loads)) / mean)
        return max_vios, min_vios

    def state_dict(self) -> dict:
        out: dict = {"bias": self.biases()}
        if self.mode == "pid":
            out["integral"] = [list(r) for r in self._integral]
            out["prev_error"] = [list(r) for r in self._prev_error]
        elif self.mode == "id":
            out["prev_error"] = [list(r) for r in self._prev_error]
            out["has_prev"] = list(self._has_prev)
        return out

    def load_state_dict(self, state: dict) -> None:
        """Seed the bias from a snapshot — either this object's own `state_dict()` or
        `{"bias": model.moe_biases()}` read back off a just-resumed checkpoint (D3).

        Defensive like `DynamicLossScaler.load_state_dict`: a missing/empty/None state,
        or one whose `bias` key is absent or null, is a no-op rather than a `KeyError`
        (an old checkpoint, or a resume into a config that only just turned balancing
        on). A PRESENT but wrong-shaped bias is an error, not a no-op — it means the
        checkpoint was trained under a different MoE layout, and adopting it would
        mis-steer every router.
        """
        if not state:
            return
        rows = state.get("bias") or []
        if not rows:
            return
        self._check_shape(rows, "bias")
        self.bias = [list(row) if row else [0.0] * self.n_experts for row in rows]
        if state.get("integral"):
            self._check_shape(state["integral"], "integral")
            self._integral = [
                list(row) if row else [0.0] * self.n_experts for row in state["integral"]
            ]
        else:
            self._integral = [[0.0] * self.n_experts for _ in range(self.n_layers)]
        if state.get("prev_error"):
            self._check_shape(state["prev_error"], "prev_error")
            self._prev_error = [
                list(row) if row else [0.0] * self.n_experts for row in state["prev_error"]
            ]
            if "has_prev" in state and state["has_prev"] is not None:
                hp = state["has_prev"]
                if len(hp) != self.n_layers:
                    raise ValueError(
                        f"has_prev has {len(hp)} entries, expected n_layers={self.n_layers}."
                    )
                self._has_prev = [bool(v) for v in hp]
            else:
                self._has_prev = [bool(row) for row in state["prev_error"]]
        else:
            self._prev_error = [[0.0] * self.n_experts for _ in range(self.n_layers)]
            self._has_prev = [False] * self.n_layers


def moe_routing_metrics(stats: list) -> dict:
    """Flat, JSON-serializable per-step routing metrics from `pop_moe_routing_stats()` (#217, #487).

    `stats` is one dict per MoE layer: `{"load", "entropy", "n_tokens"}`. Emits

      moe_util_var                 max over layers  (UNCHANGED key + meaning)
      moe_util_var_per_layer       list[float]
      moe_max_vio                  max MaxVio over layers
      moe_first_layer_max_vio      (max(c) - mean) / mean on the first MoE layer
      moe_first_layer_min_vio      (mean - min(c)) / mean on the first MoE layer
      moe_first_layer_load_span    (max(c) - min(c)) / mean on the first MoE layer
      moe_router_entropy           mean over layers (nats)
      moe_router_entropy_per_layer list[float]

    Each group is emitted ONLY when it was actually observed — a layer set with zero total
    routed load reports NO `moe_util_var` or violation keys (0.0 would read as "perfectly
    balanced" rather than "no signal", the BLIND failure), and layers with `entropy is None`
    (counting off, or k==E with counting off) contribute no entropy key. So an
    un-instrumented step emits exactly what it emits today: nothing.
    """
    out: dict = {}
    loads = [s["load"] for s in stats]
    if any(sum(layer_loads) > 0 for layer_loads in loads):
        var_per_layer = MoEBalancer.utilization_variance(loads)
        out["moe_util_var"] = max(var_per_layer)
        out["moe_util_var_per_layer"] = var_per_layer
        max_vios, min_vios = MoEBalancer.load_violations(loads)
        out["moe_max_vio"] = max(max_vios)
        if loads and sum(loads[0]) > 0:
            out["moe_first_layer_max_vio"] = max_vios[0]
            out["moe_first_layer_min_vio"] = min_vios[0]
            out["moe_first_layer_load_span"] = max_vios[0] + min_vios[0]
    entropies = [s["entropy"] for s in stats]
    observed = [e for e in entropies if e is not None]
    if observed:
        out["moe_router_entropy"] = sum(observed) / len(observed)
        out["moe_router_entropy_per_layer"] = entropies
    return out


def balancer_for_config(cfg) -> "MoEBalancer | None":
    """Map a `MambaConfig` to the `MoEBalancer` its training driver needs, or `None`.

    `None` when MoE is off entirely (`n_moe_layers == 0`, i.e. neither `moe_every` nor
    `block_mode="paired"` selects any MoE layer) OR when `moe_balance_rate` is unset —
    the latter is the OFF switch: balancing stays off and the router path stays
    byte-identical to pre-#213 behavior (see `MoEBlock._moe`).
    Single source of truth for the config->balancer wiring, kept here (above the seam)
    so it is unit-testable without a backend — parallels `scaler_for_precision`. See the
    training drivers (`scripts/train.py` et al.) for how it is consumed.
    """
    if cfg.n_moe_layers == 0:
        return None
    if cfg.moe_balance_rate is None:
        return None
    return MoEBalancer(
        cfg.n_moe_layers,
        cfg.n_experts,
        cfg.moe_balance_rate,
        mode=getattr(cfg, "moe_balance_mode", "sign"),
        ki=getattr(cfg, "moe_balance_ki", 0.1),
        kd=getattr(cfg, "moe_balance_kd", 0.05),
        anneal_frac=getattr(cfg, "moe_balance_anneal_frac", 0.0),
    )


def attach_balancer(balancer, model) -> None:
    """Connect a `MoEBalancer` to a backend model before the first training step.

    Three things, identical in every driver (`scripts/train.py`, `sft.py`, `dpo.py`,
    `rlvr.py`), so they live here rather than being copied four times:

      1. Adopt whatever bias arrived with the model's weights. After a resume (or an
         SFT/DPO/RLVR init from a balanced checkpoint) the bias rides in the PORTABLE
         weights (#213 D3), so the model — not a separate bundle field — is the single
         source of truth; a fresh model reports empty vectors and keeps the zero init.
      2. Push the resulting bias back into the routers, so the FIRST step already routes
         with it instead of waiting for the first post-step push.
      3. Turn on per-expert load counting (#213 D4), which is off by default.

    A no-op when `balancer` is None (the off switch), so drivers can call it
    unconditionally. `model` is duck-typed (`moe_biases` / `set_moe_biases` /
    `set_moe_load_counting`) — this module still imports no backend.
    """
    if balancer is None:
        return
    loaded = model.moe_biases()
    if loaded and all(row for row in loaded):     # every MoE layer carried a bias
        balancer.load_state_dict({"bias": loaded})
    model.set_moe_biases(balancer.biases())
    model.set_moe_load_counting(True)
