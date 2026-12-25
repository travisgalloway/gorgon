"""Minimal training loop — pure orchestration (SKELETON).

Drives the model only through `ModelInterface.forward` + the checkpoint module.
Backend-free here; the backprop/optimizer primitive is backend-specific and is
injected as `train_step` (e.g. MLX's `nn.value_and_grad` + optimizer.update on the
Mac). This keeps the seam intact: the loop never imports MLX/CUDA.

Required "robust run" features (wired on the Mac):
  * mixed precision (precision decided on MLX in M1; toy/smoke = fp32)
  * warmup + cosine or WSD LR (schedule.make_schedule)
  * gradient accumulation
  * gradient clipping (proven necessary at toy scale)
  * checkpointing (portable weights + within-backend resume bundle)
  * logging from step 1: loss, val loss/perplexity, LR, grad norm, tokens/sec
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import islice
from typing import Any, Callable, Optional

from ..model.interface import ModelInterface
from ..data.loader import PackedLoader
from .curriculum import LengthCurriculum
from .schedule import make_schedule
from .selective_loss import SelectiveLossConfig, SelectiveLossController
from .stream import MicroBatchStream


@dataclass
class TrainConfig:
    total_steps: int
    base_lr: float = 3e-4
    warmup_steps: int = 100
    grad_accum: int = 1
    grad_clip: float = 1.0
    log_every: int = 1
    eval_every: int = 50
    ckpt_every: int = 100
    ckpt_every_minutes: Optional[float] = None
    out_dir: str = "runs/toy"
    seed: int = 0
    dp_size: int = 1  # #430: data-parallel replica count for global cluster token/sec accounting
    lr_schedule: str = "cosine"
    decay_frac: float = 0.2
    decay_shape: str = "sqrt"  # #432: "sqrt" (WSD default) or "cosine"
    freeze_router_bias_at_decay: bool = False  # #430/#223: freeze MoE bias updates during WSD decay
    moe_diag_every: int = 0  # #217: steps between MoE routing diagnostic passes, 0 = off.
                             # Like eval_every, only fires on a step that is also a
                             # log_every step — pick a multiple of log_every.
    decay_replay_ratio: float = 0.0  # #364: WSD decay-phase replay ratio (0.0 = off)
    replay_data_dir: Optional[str] = None  # #364: directory with replay shards
    # #549: portable selective token loss weighting (disabled by default: byte-identical).
    selective_loss_mode: str = "off"
    selective_loss_keep_ratio: float = 0.6
    selective_loss_min_weight: float = 0.0
    selective_loss_weighting: str = "hard"
    selective_loss_temperature: float = 1.0
    selective_loss_ema_decay: float = 0.99
    selective_loss_warmup_steps: int = 0


# A backend-provided step: (model, micro_batches, lr) -> dict(loss=, grad_norm=, ...).
# `micro_batches` is a list of `(inputs, targets)` of length `cfg.grad_accum`.
TrainStepFn = Callable[[ModelInterface, list, float], dict]


def _micro_batch_stream(train_loader: PackedLoader, seed: int, start_micro: int = 0):
    """Infinite stream of (inputs, targets), reseeding the shuffle each epoch.

    The pre-#216 fixed-shape stream, now a thin shim over a single-stage
    `MicroBatchStream` + `seek_micro`. Kept because it PINS the legacy semantics: the
    position is reconstructed from `start_micro` alone, which is only valid while
    `seq_len` — and hence `len(train_loader)` — is fixed for the whole run. A length
    curriculum breaks that assumption, which is why the real loop now carries explicit
    dataloader state instead (see `src/train/stream.py`).
    """
    curriculum = LengthCurriculum.single(train_loader.seq_len, train_loader.batch_size,
                                         steps=1, grad_accum=1)
    stream = MicroBatchStream(curriculum, lambda sl, bs: train_loader, seed)
    stream.seek_micro(start_micro)
    return stream


def train(
    model: ModelInterface,
    train_loader: PackedLoader,
    cfg: TrainConfig,
    train_step: TrainStepFn,
    *,
    val_eval: Optional[Callable[[ModelInterface], dict]] = None,
    moe_diag: Optional[Callable[[ModelInterface], dict]] = None,
    logger: Optional[Callable[[dict], None]] = None,
    on_checkpoint: Optional[Callable[[int, Any], None]] = None,
    start_step: int = 0,
    curriculum: Optional[LengthCurriculum] = None,
    loader_factory: Optional[Callable[[int, int], Any]] = None,
    replay_loader: Optional[Any] = None,
    replay_loader_factory: Optional[Callable[[int, int], Any]] = None,
    start_data_state: Optional[dict] = None,
    ignore_data_state: bool = False,
    balancer: Optional[Any] = None,
    stop_guard: Optional[Any] = None,
    ref_scorer: Optional[Callable[[Any, Any], Any]] = None,
    start_selective_loss_state: Optional[dict] = None,
) -> dict:
    """Run the training loop. `train_step` and the optimizer live in the backend.

    Pure orchestration: the backprop/optimizer primitive (`train_step`) and the
    checkpoint writer (`on_checkpoint(step, data_state)`, which persists portable weights
    + a within-backend resume bundle) are injected so this stays backend-free. Resume is
    driven by `start_step` plus, since #216, an explicit `start_data_state`.
    `val_eval(model)` returns a metrics dict (e.g. {val_loss, val_perplexity}) merged into
    the logged payload. `moe_diag(model)` (#217) is the same shape — a periodic MoE
    routing-diagnostic pass (per-domain expert histograms + the kill-criterion) — merged
    in on its own `cfg.moe_diag_every` cadence.

    Length curriculum (#216). Pass a `LengthCurriculum` plus a
    `loader_factory(seq_len, batch_size) -> loader` to ramp `seq_len` (and shrink
    `batch_size`) across the run. With `curriculum=None` the loop synthesizes the
    degenerate one-stage curriculum over `train_loader`, so there is exactly ONE code
    path and the no-curriculum behavior — including for `SFTLoader`/`DPOLoader` — is
    identical to the pre-#216 loop. `tokens_per_step` is therefore read per step rather
    than computed once, and `tokens_per_sec` accumulates real tokens instead of
    multiplying a constant.

    Returns `{"step", "data_state", "tokens_seen"}` so the caller's final out-of-loop
    checkpoint can persist a correct dataloader position instead of `None`.
    """
    if curriculum is None:
        curriculum = LengthCurriculum.single(train_loader.seq_len, train_loader.batch_size,
                                             steps=cfg.total_steps, grad_accum=cfg.grad_accum)
        loader_factory = lambda sl, bs: train_loader        # noqa: E731 — trivial shim
    elif loader_factory is None:
        raise ValueError("a curriculum needs a loader_factory(seq_len, batch_size)")
    elif curriculum.total_steps != cfg.total_steps:
        # The caller derives one from the other; a drift here means the LR schedule and
        # the stage allocation disagree about where the run ends.
        raise ValueError(
            f"curriculum.total_steps ({curriculum.total_steps}) != cfg.total_steps "
            f"({cfg.total_steps}) — derive TrainConfig.total_steps from the curriculum.")

    schedule = make_schedule(cfg)
    step = start_step
    log = logger or (lambda payload: print(payload))

    # Selective token loss (#549): validate config up-front; leave disabled path untouched.
    sl_cfg = SelectiveLossConfig(
        mode=cfg.selective_loss_mode,
        keep_ratio=cfg.selective_loss_keep_ratio,
        min_weight=cfg.selective_loss_min_weight,
        weighting=cfg.selective_loss_weighting,
        temperature=cfg.selective_loss_temperature,
        ema_decay=cfg.selective_loss_ema_decay,
        warmup_steps=cfg.selective_loss_warmup_steps,
    )
    sl_ctrl: Optional[SelectiveLossController] = None
    if sl_cfg.mode != "off":
        if sl_cfg.mode == "rho1" and ref_scorer is None:
            raise ValueError(
                "selective_loss_mode='rho1' requires ref_scorer=(inputs, targets) -> ref_ce"
            )
        sl_ctrl = SelectiveLossController(sl_cfg)
        if start_selective_loss_state is not None:
            sl_ctrl.load_state_dict(start_selective_loss_state)
        elif (
            start_data_state is not None
            and not ignore_data_state
            and isinstance(start_data_state, dict)
            and "selective_loss_state" in start_data_state
        ):
            sl_ctrl.load_state_dict(start_data_state["selective_loss_state"])

    if replay_loader is not None and replay_loader_factory is None:
        replay_loader_factory = lambda sl, bs: replay_loader
    elif replay_loader_factory is None and cfg.replay_data_dir is not None:
        from .replay import build_replay_loader_factory
        replay_loader_factory = build_replay_loader_factory(cfg.replay_data_dir, seed=cfg.seed)

    stream = MicroBatchStream(curriculum, loader_factory, cfg.seed,
                              replay_loader_factory=replay_loader_factory,
                              decay_replay_ratio=cfg.decay_replay_ratio,
                              schedule=schedule)
    if start_data_state is not None and not ignore_data_state:
        stream_state = (
            {k: v for k, v in start_data_state.items() if k != "selective_loss_state"}
            if isinstance(start_data_state, dict) and "selective_loss_state" in start_data_state
            else start_data_state
        )
        stream.load_state_dict(stream_state)
        want = curriculum.stage_index_at(start_step)
        if want != stream.stage_idx:
            raise ValueError(
                f"resume mismatch: step {start_step} belongs to curriculum stage {want}, "
                f"but the saved dataloader state is in stage {stream.stage_idx}. The "
                "stage allocation moved under the checkpoint (usually a changed "
                "--total-tokens/--total-steps). Restore the original budget, or pass "
                "--ignore-data-state to discard the saved position and reconstruct it "
                "from the step instead.")
    elif len(curriculum.stages) == 1:
        stream.seek_micro(start_step * cfg.grad_accum)     # exactly the legacy path
    else:
        stream.seek_step(start_step)

    dp_scale = max(1, int(cfg.dp_size))
    tokens_seen = curriculum.tokens_before(start_step) * dp_scale
    total_tokens = curriculum.tokens_before(cfg.total_steps) * dp_scale
    t0 = time.perf_counter()
    tokens_since_log = 0
    last_stage = None
    stopped_early = False
    stop_reason: Optional[str] = None

    def _current_data_state() -> dict:
        state = stream.state_dict()
        if sl_ctrl is not None:
            state = {**state, "selective_loss_state": sl_ctrl.state_dict()}
        return state

    while step < cfg.total_steps:
        stage = curriculum.stage_at(step)
        if stage.index != last_stage and len(curriculum.stages) > 1:
            # One visible, timestamped line per stage change. On CUDA every torch.compile
            # recompile is preceded by this, so a stall at a boundary is attributable
            # rather than mysterious (see scripts/train.py's [curriculum] banner). Only
            # emitted for a real curriculum — a single-stage run has no boundary, and the
            # extra payload would be noise in every existing pretrain/SFT/DPO log.
            log({"event": "stage", "step": step, "stage": stage.index,
                 "seq_len": stage.seq_len, "batch_size": stage.batch_size,
                 "tokens_per_step": stage.tokens_per_step(cfg.grad_accum) * dp_scale})
        last_stage = stage.index

        if balancer is not None:
            if cfg.freeze_router_bias_at_decay:
                phase = schedule.phase_at(step) if hasattr(schedule, "phase_at") else None
                balancer.frozen = (cfg.lr_schedule == "wsd" and phase == "decay")
            set_progress = getattr(balancer, "set_progress", None)
            if set_progress is not None:
                progress = (
                    tokens_seen / total_tokens
                    if total_tokens > 0
                    else step / max(cfg.total_steps, 1)
                )
                set_progress(progress)

        micro = list(islice(stream, cfg.grad_accum))
        if not micro:
            break
        sl_metrics: Optional[dict] = None
        if sl_ctrl is not None:
            weighted_micro = []
            kept_fracs = []
            mean_weights = []
            excess_means = []
            last_ema_loss = None
            for mb in micro:
                if len(mb) == 2:
                    x_mb, y_mb = mb
                    train_ce = model.eval_token_ce(x_mb, y_mb)
                    ref_ce = ref_scorer(x_mb, y_mb) if sl_cfg.mode == "rho1" else None
                    w_mb, st_mb = sl_ctrl.compute_weights(train_ce, ref_ce=ref_ce, step=step)
                    weighted_micro.append((x_mb, y_mb, w_mb))
                    kept_fracs.append(float(st_mb["selective_kept_frac"]))
                    mean_weights.append(float(st_mb["selective_mean_weight"]))
                    excess_means.append(float(st_mb["selective_excess_mean"]))
                    if "selective_ema_loss" in st_mb:
                        last_ema_loss = float(st_mb["selective_ema_loss"])
                else:
                    weighted_micro.append(mb)
            micro = weighted_micro
            if kept_fracs:
                sl_metrics = {
                    "selective_kept_frac": sum(kept_fracs) / len(kept_fracs),
                    "selective_mean_weight": sum(mean_weights) / len(mean_weights),
                    "selective_excess_mean": sum(excess_means) / len(excess_means),
                }
                if last_ema_loss is not None:
                    sl_metrics["selective_ema_loss"] = last_ema_loss
        lr = schedule.lr_at(step)
        metrics = train_step(model, micro, lr)            # backend: fwd+bwd+opt
        if sl_metrics is not None:
            metrics = {**metrics, **sl_metrics}
        tokens_per_step = stage.tokens_per_step(cfg.grad_accum) * dp_scale
        tokens_since_log += tokens_per_step
        tokens_seen += tokens_per_step

        if step % cfg.log_every == 0:
            now = time.perf_counter()
            dt = now - t0
            tps = tokens_since_log / dt if dt > 0 else 0.0
            payload = {"step": step, "lr": lr, **metrics, "tokens_per_sec": tps,
                       "seq_len": stage.seq_len, "batch_size": stage.batch_size,
                       "stage": stage.index, "tokens_per_step": tokens_per_step,
                       "tokens": tokens_seen}
            active_loader = stream._loaders.get(stage.index, train_loader)
            ldr_bytes = getattr(active_loader, "n_bytes", None)
            ldr_tokens = getattr(active_loader, "n_tokens", None)
            raw_loss = metrics.get("loss")
            if (
                isinstance(ldr_bytes, (int, float))
                and not isinstance(ldr_bytes, bool)
                and isinstance(ldr_tokens, (int, float))
                and not isinstance(ldr_tokens, bool)
                and isinstance(raw_loss, (int, float))
                and not isinstance(raw_loss, bool)
            ):
                b_val = float(ldr_bytes)
                t_val = float(ldr_tokens)
                loss_val = float(raw_loss)
                if (
                    math.isfinite(b_val)
                    and math.isfinite(t_val)
                    and b_val > 0.0
                    and t_val > 0.0
                    and math.isfinite(loss_val)
                ):
                    bpt = b_val / t_val
                    payload["train_bpb"] = loss_val / (math.log(2.0) * bpt)
            if hasattr(schedule, "phase_at"):
                payload["phase"] = schedule.phase_at(step)
            if cfg.decay_replay_ratio > 0 and replay_loader_factory is not None:
                payload["replay_micro"] = stream.replay_micro
            if val_eval and step % cfg.eval_every == 0:
                payload.update(val_eval(model))
            if moe_diag and cfg.moe_diag_every and step % cfg.moe_diag_every == 0:
                payload.update(moe_diag(model))
            log(payload)
            if stop_guard is not None:
                stop_guard.heartbeat(step=step + 1, tokens_seen=tokens_seen, status="running")
            t0 = time.perf_counter()
            tokens_since_log = 0

        step += 1
        saved_this_step = False
        time_ckpt_due = (
            stop_guard is not None
            and hasattr(stop_guard, "should_checkpoint_now")
            and stop_guard.should_checkpoint_now()
        )
        if on_checkpoint and ((cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0) or time_ckpt_due):
            # Fired after the increment, when the stream has consumed exactly
            # step*grad_accum micro-batches — i.e. it is positioned at the START of
            # step `step`, matching the `step` written into the same bundle.
            on_checkpoint(step, _current_data_state())
            saved_this_step = True
            if stop_guard is not None and hasattr(stop_guard, "mark_checkpoint_committed"):
                stop_guard.mark_checkpoint_committed()
        if stop_guard is not None and stop_guard.should_stop():
            stopped_early = True
            stop_reason = stop_guard.stop_reason
            if on_checkpoint and not saved_this_step:
                on_checkpoint(step, _current_data_state())
                if hasattr(stop_guard, "mark_checkpoint_committed"):
                    stop_guard.mark_checkpoint_committed()
            stop_guard.heartbeat(step=step, tokens_seen=tokens_seen, status="preempted")
            break
        if step >= cfg.total_steps:
            break

    if stop_guard is not None and not stopped_early:
        stop_guard.heartbeat(step=step, tokens_seen=tokens_seen, status="completed")

    return {
        "step": step,
        "data_state": _current_data_state(),
        "tokens_seen": tokens_seen,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
    }
