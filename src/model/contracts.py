"""Portable runtime shape and dtype contracts for the ModelInterface seam (#482).

ABOVE THE SEAM — pure Python + `jaxtyping` + `beartype` only (MUST NEVER import `mlx`,
`torch`, or `bitsandbytes`; guarded by `tests/test_import_guard.py::PORTABLE_MODULES`).

Validates inputs and outputs uniformly across NumPy `ndarray`, PyTorch `Tensor`, and
MLX `mx.array` at the `ModelInterface` boundary (`forward`, `step`, `prefill`,
`forward_hidden`) outside any compiled inner module (`torch.compile`).
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

from beartype import beartype
from jaxtyping import Float, Integer, jaxtyped

# --- Portable symbolic shape/dtype aliases ---
TokenBatch = Integer[Any, "batch seq"]
SegIds = Optional[Integer[Any, "batch seq"]]
TokenStep = Integer[Any, "batch"]
Logits3D = Float[Any, "batch seq vocab"]
Logits2D = Float[Any, "batch vocab"]
HiddenStates = Float[Any, "batch seq d_model"]
HiddenStep = Float[Any, "batch d_model"]


@jaxtyped(typechecker=beartype)
def validate_forward_inputs(token_batch: TokenBatch, seg_ids: SegIds = None) -> None:
    """Validate 2D integer `token_batch` and optional shape-matched `seg_ids`."""


@jaxtyped(typechecker=beartype)
def validate_forward_output(token_batch: TokenBatch, logits: Logits3D) -> None:
    """Validate 3D floating `logits` matching `(batch, seq)` of `token_batch`."""


@jaxtyped(typechecker=beartype)
def validate_forward_hidden_output(token_batch: TokenBatch, hidden: HiddenStates) -> None:
    """Validate 3D floating `hidden` matching `(batch, seq)` of `token_batch`."""


@jaxtyped(typechecker=beartype)
def validate_step_inputs(token: TokenStep) -> None:
    """Validate 1D integer `token` of shape `(batch,)`."""


@jaxtyped(typechecker=beartype)
def validate_step_output(token: TokenStep, logits: Logits2D) -> None:
    """Validate 2D floating `logits` matching `(batch,)` of `token`."""


@jaxtyped(typechecker=beartype)
def validate_step_hidden_output(
    token: TokenStep, logits: Logits2D, hidden: HiddenStep
) -> None:
    """Validate 2D floating `(logits, hidden)` matching `(batch,)` of `token`."""


@jaxtyped(typechecker=beartype)
def validate_prefill_output_last(token_batch: TokenBatch, logits: Logits2D) -> None:
    """Validate 2D floating `logits` matching `(batch,)` of `token_batch` (`last_only=True`)."""


def _check_last_dim(arr: Any, expected: Optional[int], name: str) -> None:
    if expected is not None and arr.shape[-1] != expected:
        raise ValueError(
            f"Contract violation: {name} last dimension {arr.shape[-1]} != expected {expected}"
        )


def _config_attr(obj: Any, attr: str) -> Optional[int]:
    cfg = getattr(obj, "config", None)
    if cfg is None:
        return None
    val = getattr(cfg, attr, None)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _wrap_forward(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapped(self, token_batch, seg_ids=None, *args, **kwargs):
        validate_forward_inputs(token_batch, seg_ids)
        out = fn(self, token_batch, seg_ids, *args, **kwargs)
        logits = out[0] if kwargs.get("return_mtp", False) and isinstance(out, tuple) else out
        validate_forward_output(token_batch, logits)
        _check_last_dim(logits, _config_attr(self, "vocab_size"), "forward logits")
        return out

    wrapped._gorgon_contract_wrapped = True
    return wrapped


def _wrap_forward_hidden(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapped(self, token_batch, seg_ids=None, *args, **kwargs):
        validate_forward_inputs(token_batch, seg_ids)
        hidden = fn(self, token_batch, seg_ids, *args, **kwargs)
        validate_forward_hidden_output(token_batch, hidden)
        _check_last_dim(hidden, _config_attr(self, "d_model"), "forward_hidden output")
        return hidden

    wrapped._gorgon_contract_wrapped = True
    return wrapped


def _wrap_step(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapped(self, token, state, *args, **kwargs):
        validate_step_inputs(token)
        out = fn(self, token, state, *args, **kwargs)
        if not isinstance(out, tuple) or len(out) < 2:
            raise TypeError(f"Contract violation: step() must return a tuple, got {type(out).__name__}")
        if kwargs.get("return_hidden", False) and len(out) == 3:
            logits, _, hidden = out
            validate_step_hidden_output(token, logits, hidden)
            _check_last_dim(logits, _config_attr(self, "vocab_size"), "step logits")
            _check_last_dim(hidden, _config_attr(self, "d_model"), "step hidden")
        else:
            logits = out[0]
            validate_step_output(token, logits)
            _check_last_dim(logits, _config_attr(self, "vocab_size"), "step logits")
        return out

    wrapped._gorgon_contract_wrapped = True
    return wrapped


def _wrap_prefill(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapped(self, token_batch, seg_ids=None, *args, **kwargs):
        validate_forward_inputs(token_batch, seg_ids)
        out = fn(self, token_batch, seg_ids, *args, **kwargs)
        if not isinstance(out, tuple) or len(out) != 2:
            raise TypeError(
                f"Contract violation: prefill() must return (logits, state), got {type(out).__name__}"
            )
        logits, _ = out
        if kwargs.get("last_only", False):
            validate_prefill_output_last(token_batch, logits)
        else:
            validate_forward_output(token_batch, logits)
        _check_last_dim(logits, _config_attr(self, "vocab_size"), "prefill logits")
        return out

    wrapped._gorgon_contract_wrapped = True
    return wrapped


def _wrap_prefill_with_state(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapped(self, token_batch, state, *args, **kwargs):
        validate_forward_inputs(token_batch, None)
        if token_batch.shape[1] < 1:
            raise ValueError(
                "Contract violation: prefill_with_state() requires seq_len >= 1 (got 0)"
            )
        out = fn(self, token_batch, state, *args, **kwargs)
        if not isinstance(out, tuple) or len(out) != 2:
            raise TypeError(
                f"Contract violation: prefill_with_state() must return (logits, state), "
                f"got {type(out).__name__}"
            )
        logits, _ = out
        if kwargs.get("last_only", False):
            validate_prefill_output_last(token_batch, logits)
        else:
            validate_forward_output(token_batch, logits)
        _check_last_dim(
            logits, _config_attr(self, "vocab_size"), "prefill_with_state logits"
        )
        return out

    wrapped._gorgon_contract_wrapped = True
    return wrapped


_WRAPPERS = {
    "forward": _wrap_forward,
    "forward_hidden": _wrap_forward_hidden,
    "step": _wrap_step,
    "prefill": _wrap_prefill,
    "prefill_with_state": _wrap_prefill_with_state,
}


def apply_interface_contracts(cls: type) -> None:
    """Wrap concrete `ModelInterface` boundary methods defined directly on `cls`."""
    for name, wrapper_factory in _WRAPPERS.items():
        fn = cls.__dict__.get(name)
        if fn is None or not callable(fn):
            continue
        if getattr(fn, "__isabstractmethod__", False):
            continue
        if getattr(fn, "_gorgon_contract_wrapped", False):
            continue
        setattr(cls, name, wrapper_factory(fn))
