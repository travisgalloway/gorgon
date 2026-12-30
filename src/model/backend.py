"""Backend selection — the portable factory above the seam.

The driver scripts (`scripts/train.py`, `scripts/smoke_test.py`) must run on either
Apple Silicon (MLX) or a CUDA host (PyTorch) without code changes. The `ModelInterface`
seam already isolates the *model*; this module isolates the rest of the backend wiring
the drivers need — the optimizer, the injected `train_step`, the resume-bundle
(de)serializers, RNG seeding, and the array->numpy converter — behind one
`get_backend(name)` call.

THIS MODULE MUST NOT IMPORT A BACKEND AT MODULE LEVEL (no `mlx`, no `torch`). Every
backend import lives inside a `get_backend` branch (lazy), so the module is importable
on any host and stays in `tests/test_import_guard.py`'s portable set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class Backend:
    """Everything a driver needs to run on one hardware backend.

    `model_cls(config)` builds a `ModelInterface`; `make_optimizer(model, base_lr)`
    builds its optimizer. The remaining callables mirror the backend's `*_train_step`
    module so the drivers never import `mlx`/`torch` directly.
    """

    name: str
    model_cls: type
    make_train_step: Callable[..., Callable]
    save_optimizer: Callable[[Any, str], None]
    load_optimizer: Callable[[Any, str], None]
    make_optimizer: Callable[[Any, float], Any]
    seed: Callable[[int], None]
    to_numpy: Callable[[Any], Any]
    # Post-training (M9/#110) step factories, mirroring `make_train_step`. Implemented on
    # both the MLX and CUDA backends (the CUDA factories are torch mirrors, parity-tested).
    make_sft_train_step: Callable[..., Callable]
    make_contrastive_sft_train_step: Optional[Callable[..., Callable]] = None
    make_dpo_train_step: Optional[Callable[..., Callable]] = None
    make_grpo_train_step: Optional[Callable[..., Callable]] = None
    make_sdpo_train_step: Optional[Callable[..., Callable]] = None
    compile_cache_env: Optional[Callable[[], tuple[str, str, str]]] = None


def get_backend(name: str = "auto") -> Backend:
    """Return the `Backend` for `name` in {"auto", "mlx", "cuda"}.

    "auto" tries MLX (the Apple-Silicon dev backend) and falls back to CUDA/PyTorch.
    All backend imports happen inside the branch, so importing this module never pulls
    in a hardware library.
    """
    if name == "auto":
        # Decide by whether mlx is importable, NOT by catching SystemExit from
        # `_mlx_backend()` — that would also swallow an unrelated SystemExit raised
        # while mlx IS present and mis-route to the torch backend (a confusing
        # "torch not found" on an Apple-Silicon box).
        import importlib.util
        if importlib.util.find_spec("mlx") is not None:
            return _mlx_backend()
        return _cuda_backend()
    if name == "mlx":
        return _mlx_backend()
    if name == "cuda":
        return _cuda_backend()
    raise ValueError(f"unknown backend {name!r}; expected one of auto, mlx, cuda")


def _mlx_backend() -> Backend:
    try:
        import mlx.core as mx
        import mlx.optimizers as optim
    except ModuleNotFoundError as e:
        if e.name != "mlx":
            raise
        raise SystemExit(
            "mlx not found — run with the project venv on Apple Silicon:\n"
            "    .venv/bin/python scripts/<driver>.py ...\n"
            "(mlx installs only on Apple Silicon via the '[mlx]' extra; a bare "
            "`python` likely points at a different interpreter.)"
        ) from e
    import numpy as np

    from .mlx_backend import MLXMambaModel
    from .mlx_train_step import (make_train_step, make_sft_train_step,
                                 save_optimizer, load_optimizer)

    # Lazy so constructing the backend never requires the DPO/GRPO step to exist yet.
    def _make_contrastive_sft_train_step(*args, **kwargs):
        from .mlx_train_step import make_contrastive_sft_train_step
        return make_contrastive_sft_train_step(*args, **kwargs)

    def _make_dpo_train_step(*args, **kwargs):
        from .mlx_train_step import make_dpo_train_step
        return make_dpo_train_step(*args, **kwargs)

    def _make_grpo_train_step(*args, **kwargs):
        from .mlx_train_step import make_grpo_train_step
        return make_grpo_train_step(*args, **kwargs)

    def _make_sdpo_train_step(*args, **kwargs):
        from .mlx_train_step import make_sdpo_train_step
        return make_sdpo_train_step(*args, **kwargs)

    def _make_optimizer(model, base_lr):
        # MLX AdamW holds no parameter refs at construction (params arrive at update);
        # `model` is read only for `.config.optimizer` (a uniform signature otherwise).
        # Muon (#237) is CUDA-only for now — raise loudly rather than silently falling
        # back to AdamW on a config that asked for Muon.
        if model.config.optimizer == "muon":
            raise NotImplementedError(
                "Muon is CUDA-only (#237); the MLX Newton-Schulz port is a scoped "
                "follow-up."
            )
        if model.config.optimizer_8bit:
            # bitsandbytes ships CUDA-only wheels — there is no MLX/Metal port to fall
            # back to. Raise loudly rather than silently training in 32-bit moments: a
            # silent downgrade would make a Mac memory measurement quietly wrong (#214).
            raise NotImplementedError(
                "optimizer_8bit is CUDA-only (bitsandbytes has no MLX/Metal port)."
            )
        if model.config.use_engram:
            from .blocks import is_engram_table_param
            lr_scale = float(model.config.engram_lr_scale)
            engram_opt = optim.AdamW(learning_rate=base_lr * lr_scale, weight_decay=0.0)
            base_opt = optim.AdamW(learning_rate=base_lr)
            multi = optim.MultiOptimizer(
                [engram_opt, base_opt],
                filters=[lambda path, _w: is_engram_table_param(path)],
            )
            multi._lr_scales = [lr_scale, 1.0]
            return multi
        return optim.AdamW(learning_rate=base_lr)

    return Backend(
        name="mlx",
        model_cls=MLXMambaModel,
        make_train_step=make_train_step,
        save_optimizer=save_optimizer,
        load_optimizer=load_optimizer,
        make_optimizer=_make_optimizer,
        seed=lambda value: mx.random.seed(value),
        to_numpy=lambda a: np.array(a),
        make_sft_train_step=make_sft_train_step,
        make_contrastive_sft_train_step=_make_contrastive_sft_train_step,
        make_dpo_train_step=_make_dpo_train_step,
        make_grpo_train_step=_make_grpo_train_step,
        make_sdpo_train_step=_make_sdpo_train_step,
        compile_cache_env=lambda: (
            "mlx",
            f"mlx-{getattr(mx, '__version__', 'unknown')}",
            "none",
        ),
    )


def _cuda_backend() -> Backend:
    try:
        import torch
    except ModuleNotFoundError as e:
        if e.name != "torch":
            raise
        raise SystemExit(
            "torch not found — install the CUDA backend extra on a Linux/CUDA host:\n"
            "    pip install -e '.[cuda]'\n"
            "(torch is omitted from the default deps; mlx is the Apple-Silicon backend.)"
        ) from e
    import numpy as np

    from .cuda_backend import CUDAMambaModel

    # The train-step primitives land with the CUDA train_step issue (#37); import them
    # lazily so the `cuda` branch is usable for model construction (which raises the
    # stub's clear NotImplementedError) before they exist.
    def _make_train_step(*args, **kwargs):
        from .cuda_train_step import make_train_step
        return make_train_step(*args, **kwargs)

    def _save_optimizer(optimizer, path):
        from .cuda_train_step import save_optimizer
        return save_optimizer(optimizer, path)

    def _load_optimizer(optimizer, path):
        from .cuda_train_step import load_optimizer
        return load_optimizer(optimizer, path)

    # Post-training (#110): the SFT/DPO/GRPO step factories now exist on the CUDA backend
    # too (torch mirrors of the MLX factories), imported lazily like make_train_step.
    def _make_sft_train_step(*args, **kwargs):
        from .cuda_train_step import make_sft_train_step
        return make_sft_train_step(*args, **kwargs)

    def _make_contrastive_sft_train_step(*args, **kwargs):
        from .cuda_train_step import make_contrastive_sft_train_step
        return make_contrastive_sft_train_step(*args, **kwargs)

    def _make_dpo_train_step(*args, **kwargs):
        from .cuda_train_step import make_dpo_train_step
        return make_dpo_train_step(*args, **kwargs)

    def _make_grpo_train_step(*args, **kwargs):
        from .cuda_train_step import make_grpo_train_step
        return make_grpo_train_step(*args, **kwargs)

    def _make_sdpo_train_step(*args, **kwargs):
        from .cuda_train_step import make_sdpo_train_step
        return make_sdpo_train_step(*args, **kwargs)

    _dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    def _model_cls(cfg):
        return CUDAMambaModel(cfg, device=_dev)

    def _make_optimizer(model, base_lr):
        # Fused AdamW fuses the per-parameter update into one CUDA kernel — free throughput
        # on H100 (fewer kernel launches), no numerical change. It requires all params on a
        # CUDA device, so gate on it; on CPU (torch-CPU parity runs) fall back to the default.
        fused = _dev.startswith("cuda")
        cfg = model.config

        def _adamw(params):
            """AdamW for a non-Muon parameter group, with `optimizer_8bit` (#214) as an
            orthogonal switch — the ONE place that switch appears, shared by the `adamw`
            branch below AND the `muon` branch's AdamW remainder side. `bitsandbytes` is
            imported lazily so a missing `[cuda-8bit]` install only surfaces when 8-bit is
            actually requested, as a legible SystemExit (not an ImportError at plain module
            import, which would defeat the seam guard's lazy-import contract)."""
            params = list(params)
            if not cfg.optimizer_8bit:
                return torch.optim.AdamW(params, lr=base_lr, fused=fused)
            try:
                import bitsandbytes as bnb
            except ModuleNotFoundError as e:
                if e.name != "bitsandbytes":
                    raise
                raise SystemExit(
                    "bitsandbytes not found — optimizer_8bit requires the '[cuda-8bit]' "
                    "extra on a CUDA host:\n"
                    "    pip install -e '.[cuda-8bit]'\n"
                    "(bitsandbytes ships CUDA-only prebuilt wheels; it does not install "
                    "on macOS, so this is a GPU-pod-only path — see "
                    "docs/infrastructure.md's manual-verification section.)"
                ) from e
            # `bnb.optim.AdamW8bit` has NO `fused` kwarg — passing one is a TypeError at
            # run start on the pod (not a slow no-op), so it is deliberately omitted here.
            opt = bnb.optim.AdamW8bit(params, lr=base_lr)
            if getattr(model, "_tie_embeddings", False):
                # Force the tied embedding's optimizer state back to 32-bit: it is the
                # single largest AdamW-routed tensor (vocab_size x d_model), read/written
                # on every step regardless of batch content, so 8-bit quantization noise
                # there is the highest-leverage place it could hurt convergence.
                bnb.optim.GlobalOptimManager.get_instance().register_module_override(
                    model.embedding, "weight", {"optim_bits": 32})
            return opt

        from .blocks import is_engram_table_param

        def _adamw_groups(named_params):
            named_params = list(named_params)
            if not cfg.use_engram:
                return [p for _, p in named_params]
            engram_params, other_params = [], []
            for name, p in named_params:
                if is_engram_table_param(name):
                    engram_params.append(p)
                else:
                    other_params.append(p)
            if not engram_params:
                return other_params
            groups = []
            if other_params:
                groups.append({"params": other_params, "lr": base_lr})
            lr_scale = float(cfg.engram_lr_scale)
            groups.append({
                "params": engram_params,
                "lr": base_lr * lr_scale,
                "weight_decay": 0.0,
                "engram_lr_scale": lr_scale,
            })
            return groups

        if cfg.optimizer == "adamw":
            return _adamw(_adamw_groups(model.named_parameters()))
        if cfg.optimizer == "muon":
            # Hybrid optimizer (#237): 2D hidden weight matrices go through Newton-Schulz
            # orthogonalization (Muon); everything else stays on AdamW. `is_muon_param` is
            # portable (src.model.blocks); the Muon/HybridOptimizer classes are torch-only
            # and stay lazily imported here, matching this module's lazy-import style.
            # NOTE: `muon` + `optimizer_8bit` saves almost nothing — Muon already owns the
            # expert matrices (the memory-heavy MoE params) and the embedding is forced
            # back to 32-bit above, so the AdamW remainder 8-bit can shrink is small. The
            # real payoff of `optimizer_8bit` is on plain `adamw`, not stacked with Muon.
            from .blocks import is_muon_param
            from .cuda_muon import Muon, HybridOptimizer
            muon_params, adam_named = [], []
            for name, p in model.named_parameters():
                if is_muon_param(name, p.ndim):
                    muon_params.append(p)
                else:
                    adam_named.append((name, p))
            muon_lr = cfg.muon_lr if cfg.muon_lr is not None else base_lr
            adam = _adamw(_adamw_groups(adam_named)) if adam_named else None
            muon = Muon(
                muon_params,
                lr=base_lr,
                lr_scale=muon_lr / base_lr,
                momentum=cfg.muon_momentum,
                ns_steps=cfg.muon_ns_steps,
                weight_decay=cfg.muon_weight_decay,
                rms_scale=cfg.muon_rms_scale,
                bf16_ns=(cfg.precision == "bf16" and torch.cuda.is_available()),
            ) if muon_params else None
            return HybridOptimizer(adam, muon)
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    def _cuda_compile_cache_env() -> tuple[str, str, str]:
        gpu_arch = "cpu"
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            gpu_arch = f"sm_{major}{minor}"
        try:
            import triton as _triton  # noqa: PLC0415
            triton_ver = getattr(_triton, "__version__", "unknown")
        except ImportError:
            triton_ver = "none"
        return (gpu_arch, getattr(torch, "__version__", "unknown"), triton_ver)

    return Backend(
        name="cuda",
        model_cls=_model_cls,
        make_train_step=_make_train_step,
        save_optimizer=_save_optimizer,
        load_optimizer=_load_optimizer,
        make_optimizer=_make_optimizer,
        seed=lambda value: torch.manual_seed(value),
        to_numpy=lambda a: a.detach().to("cpu").numpy(),
        make_sft_train_step=_make_sft_train_step,
        make_contrastive_sft_train_step=_make_contrastive_sft_train_step,
        make_dpo_train_step=_make_dpo_train_step,
        make_grpo_train_step=_make_grpo_train_step,
        make_sdpo_train_step=_make_sdpo_train_step,
        compile_cache_env=_cuda_compile_cache_env,
    )
