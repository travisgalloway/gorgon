"""Long-context recurrent state-norm boundedness audit (#484).

ABOVE THE SEAM — pure NumPy and Python stdlib only, zero hardware backend
(`mlx`, `torch`, `bitsandbytes`) imports (enforced by
`tests/test_import_guard.py::PORTABLE_MODULES`).

Measures per-layer recurrent state Frobenius norms `||S_t||_F` across both
Mamba-2 (`(B, H, P, N)`) and Phase-Rotated Option C GDN-2 (`(B, Hg, Dg, Dg)`)
layers over 1x -> 16x training context lengths via both parallel `prefill`
checkpoints and sequential `step` rollouts, asserting finiteness, boundedness,
and absence of exponential blow-up with anti-vacuity guards.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

VALID_MODES = ("prefill", "step")


def _prefix(context: str) -> str:
    return f"[{context}] " if context else ""


def extract_recurrent_state_norms(
    state: Any,
    config: Any,
    to_numpy: Callable[[Any], Any],
) -> dict[str, float]:
    """Extract fp64 Frobenius norm `||S_t||_F` for every recurrent layer in `state`.

    Handles both plain `layer_states` lists and Engram-wrapped
    `(layer_states, engram_hist, engram_convs)` tuples. Skips attention layers
    and stateless sequential MoE layers cleanly.
    """
    layer_states = state[0] if getattr(config, "use_engram", False) else state
    block_mode = getattr(config, "block_mode", "sequential")
    n_layers = int(config.n_layers)

    norms: dict[str, float] = {}
    for i in range(n_layers):
        if config.is_attention_layer(i):
            continue
        if block_mode != "paired" and config.is_moe_layer(i):
            continue
        layer_state = layer_states[i]
        # Both Mamba-2 (conv_s, S_s) and GDN-2 (conv_s, S_s, prev_v, pos_s)
        # store the fp32 recurrent state matrix S_t at index 1.
        s_arr = np.asarray(to_numpy(layer_state[1]), dtype=np.float64)
        norms[f"layer_{i}"] = float(np.linalg.norm(s_arr))
    return norms


def check_state_norm_trajectory(
    snapshots: Sequence[Mapping[str, Any]],
    *,
    max_norm: float = 1e4,
    max_growth_ratio: float = 50.0,
    context: str = "",
) -> dict[str, Any]:
    """Assert that a recurrent state-norm trajectory is non-vacuous, finite, and bounded.

    Args:
        snapshots: Sequence of checkpoint dicts, each containing `"layer_norms"`
            (`Mapping[str, float]`) and optional `"multiple"` / `"seq_len"`.
        max_norm: Upper ceiling on any single layer's `||S_t||_F`.
        max_growth_ratio: Upper bound on `peak_norm / max(baseline_norm, 1e-6)`
            per recurrent layer across the trajectory.
        context: Optional diagnostic label prepended to assertion messages.

    Returns:
        Summary dict with `ok`, `n_checkpoints`, `n_recurrent_layers`,
        `max_norm_seen`, `max_growth_ratio_seen`, and `per_layer_growth`.
    """
    pfx = _prefix(context)
    if not snapshots:
        raise AssertionError(f"{pfx}state-norm audit VACUOUS: empty trajectory")
    if not math.isfinite(float(max_norm)) or float(max_norm) <= 0.0:
        raise AssertionError(f"{pfx}invalid max_norm={max_norm!r}; must be finite > 0")
    if not math.isfinite(float(max_growth_ratio)) or float(max_growth_ratio) <= 0.0:
        raise AssertionError(
            f"{pfx}invalid max_growth_ratio={max_growth_ratio!r}; must be finite > 0"
        )

    ordered = sorted(
        snapshots,
        key=lambda s: (
            int(s["seq_len"]) if "seq_len" in s else int(s.get("multiple", 0))
        ),
    )

    failures: list[str] = []
    all_layers: list[str] = []
    seen_layers: set[str] = set()
    max_norm_seen = 0.0

    for idx, snap in enumerate(ordered):
        mult = snap.get("multiple", idx + 1)
        slen = snap.get("seq_len", "?")
        layer_norms = snap.get("layer_norms")
        if not layer_norms:
            raise AssertionError(
                f"{pfx}state-norm audit VACUOUS: zero recurrent layers at {mult}x (L={slen})"
            )
        for layer, raw_val in layer_norms.items():
            layer_name = str(layer)
            if layer_name not in seen_layers:
                seen_layers.add(layer_name)
                all_layers.append(layer_name)
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                failures.append(
                    f"{layer_name} at {mult}x (L={slen}): non-finite or negative norm={val!r}"
                )
            else:
                if val > max_norm_seen:
                    max_norm_seen = val
                if val > max_norm:
                    failures.append(
                        f"{layer_name} at {mult}x (L={slen}): "
                        f"norm={val:.4e} exceeds max_norm={max_norm:.1e}"
                    )

    if not all_layers:
        raise AssertionError(
            f"{pfx}state-norm audit VACUOUS: zero recurrent layers across trajectory"
        )

    per_layer_growth: dict[str, float] = {}
    max_growth_ratio_seen = 0.0

    if not failures:
        for layer_name in all_layers:
            series = [
                (snap.get("multiple", idx + 1), snap.get("seq_len", "?"), float(snap["layer_norms"][layer_name]))
                for idx, snap in enumerate(ordered)
                if layer_name in snap.get("layer_norms", {})
            ]
            baseline = series[0][2]
            peak_mult, peak_slen, peak_val = max(series, key=lambda item: item[2])
            ratio = peak_val / max(baseline, 1e-6)
            per_layer_growth[layer_name] = ratio
            if ratio > max_growth_ratio_seen:
                max_growth_ratio_seen = ratio
            if ratio > max_growth_ratio:
                failures.append(
                    f"{layer_name} at {peak_mult}x (L={peak_slen}): "
                    f"growth_ratio={ratio:.2f} (peak={peak_val:.4e}, base={baseline:.4e}) "
                    f"exceeds max_growth_ratio={max_growth_ratio:.1f}"
                )

    if failures:
        sample = "; ".join(failures[:8])
        more = f" (+{len(failures) - 8} more)" if len(failures) > 8 else ""
        raise AssertionError(
            f"{pfx}state-norm trajectory FAILED ({len(failures)} violation(s)): {sample}{more}"
        )

    return {
        "ok": True,
        "n_checkpoints": len(ordered),
        "n_recurrent_layers": len(all_layers),
        "max_norm_seen": max_norm_seen,
        "max_growth_ratio_seen": max_growth_ratio_seen,
        "per_layer_growth": per_layer_growth,
    }


def audit_model_state_norms(
    backend: Any,
    model: Any,
    *,
    train_seq_len: int,
    multiples: Sequence[int] = (1, 2, 4, 8, 16),
    mode: str = "prefill",
    batch_size: int = 2,
    seed: int = 0,
    max_norm: float = 1e4,
    max_growth_ratio: float = 50.0,
    context: str = "",
) -> dict[str, Any]:
    """Audit recurrent state norms `||S_t||_F` across `multiples * train_seq_len`.

    Args:
        backend: Concrete backend object from `get_backend(...)` providing `to_numpy`.
        model: Instantiated `ModelInterface` implementation.
        train_seq_len: Base training context length $L_{\\text{train}} \\ge 1$.
        multiples: Sequence of positive integer length multiples (default `(1, 2, 4, 8, 16)`).
        mode: `"prefill"` (parallel scan checkpoints) or `"step"` (single-token rollout).
        batch_size: Batch size for probe sequences.
        seed: Deterministic RNG seed for input token generation.
        max_norm: Upper bound on `||S_t||_F`.
        max_growth_ratio: Upper bound on `peak / max(base, 1e-6)` per recurrent layer.
        context: Optional diagnostic label.

    Returns:
        Audit summary dict including `snapshots` and trajectory check metrics.
    """
    if isinstance(train_seq_len, bool) or not isinstance(train_seq_len, int) or train_seq_len < 1:
        raise ValueError(f"train_seq_len must be an integer >= 1, got {train_seq_len!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if not multiples:
        raise ValueError("multiples must be a non-empty sequence of positive integers")

    cleaned_multiples: list[int] = []
    for m in multiples:
        if isinstance(m, bool) or not isinstance(m, int) or m < 1:
            raise ValueError(f"every multiple must be an integer >= 1, got {m!r}")
        cleaned_multiples.append(m)
    sorted_multiples = sorted(set(cleaned_multiples))

    max_len = max(sorted_multiples) * train_seq_len
    rng = np.random.default_rng(seed)
    tokens = rng.integers(
        0, int(model.config.vocab_size), size=(batch_size, max_len), dtype=np.int64
    )

    snapshots: list[dict[str, Any]] = []
    if mode == "prefill":
        for m in sorted_multiples:
            L_k = m * train_seq_len
            _, state = model.prefill(tokens[:, :L_k], last_only=True)
            norms = extract_recurrent_state_norms(state, model.config, backend.to_numpy)
            vals = list(norms.values())
            snapshots.append(
                {
                    "multiple": m,
                    "seq_len": L_k,
                    "layer_norms": norms,
                    "max_layer_norm": max(vals) if vals else float("nan"),
                    "mean_layer_norm": float(np.mean(vals)) if vals else float("nan"),
                }
            )
    else:
        state = model.init_state(batch_size)
        checkpoints = {m * train_seq_len: m for m in sorted_multiples}
        for t in range(max_len):
            _, state = model.step(tokens[:, t], state)
            pos = t + 1
            if pos in checkpoints:
                m = checkpoints[pos]
                norms = extract_recurrent_state_norms(state, model.config, backend.to_numpy)
                vals = list(norms.values())
                snapshots.append(
                    {
                        "multiple": m,
                        "seq_len": pos,
                        "layer_norms": norms,
                        "max_layer_norm": max(vals) if vals else float("nan"),
                        "mean_layer_norm": float(np.mean(vals)) if vals else float("nan"),
                    }
                )

    summary = check_state_norm_trajectory(
        snapshots,
        max_norm=max_norm,
        max_growth_ratio=max_growth_ratio,
        context=context or f"{getattr(model.config, 'recurrent_mixer', 'model')}/{mode}",
    )
    return {
        **summary,
        "mode": mode,
        "train_seq_len": train_seq_len,
        "multiples": sorted_multiples,
        "snapshots": snapshots,
    }


def format_state_norm_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format state-norm audit results into a deterministic ASCII table.

    Accepts either per-checkpoint rows (`variant`, `mode`, `multiple`, `seq_len`,
    `max_layer_norm`, `mean_layer_norm`, `status`) or full audit result dicts
    (each with `"snapshots"` and `"variant"`).
    """
    if not rows:
        return "(no state-norm rows)"

    expanded: list[tuple[str, ...]] = []
    for item in rows:
        if "snapshots" in item:
            variant = str(item.get("variant", "?"))
            mode = str(item.get("mode", "?"))
            growth = float(item.get("max_growth_ratio_seen", float("nan")))
            status = "PASS" if item.get("ok") else "FAIL"
            for snap in item["snapshots"]:
                expanded.append(
                    (
                        variant,
                        mode,
                        f"{snap['multiple']}x",
                        str(snap["seq_len"]),
                        f"{float(snap['max_layer_norm']):.4f}",
                        f"{float(snap['mean_layer_norm']):.4f}",
                        f"{growth:.2f}x",
                        status,
                    )
                )
        else:
            growth_val = item.get("growth_ratio")
            growth_str = f"{float(growth_val):.2f}x" if growth_val is not None else "-"
            expanded.append(
                (
                    str(item.get("variant", "?")),
                    str(item.get("mode", "?")),
                    f"{item.get('multiple', '?')}x",
                    str(item.get("seq_len", "?")),
                    f"{float(item.get('max_layer_norm', float('nan'))):.4f}",
                    f"{float(item.get('mean_layer_norm', float('nan'))):.4f}",
                    growth_str,
                    str(item.get("status", "PASS")),
                )
            )

    if not expanded:
        return "(no state-norm rows)"

    headers = (
        "variant",
        "mode",
        "mult",
        "seq_len",
        "max_||S||_F",
        "mean_||S||_F",
        "max_growth",
        "status",
    )
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in expanded))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    lines = [sep, header_line, sep]
    for r in expanded:
        lines.append(
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)
    return "\n".join(lines)
