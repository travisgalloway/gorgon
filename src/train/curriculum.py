"""Length curriculum: ramp `seq_len` up (2k -> 4k -> 16k) as a run progresses (#216).

Why. SSMs extend gracefully, and training long *throughout* is far more expensive than
extending late — attention is O(L^2) and the activation footprint scales with L. So the
run spends its early, high-LR steps on short contexts and only pays for long context in
the second half. `batch_size` shrinks inversely so tokens/step stays roughly constant,
which keeps the LR schedule (absolute-step units, see `schedule.py`) meaningful.

**What this does and does not guarantee — read this before reasoning about epochs.**
`PackedLoader` cuts non-overlapping `seq_len + 1` windows out of one flat `train.bin`;
there is no document structure in the packed stream (see the #215 resolution note in
`docs/design/13-code-model-moe.md`). Chunking at a *different* `seq_len` is therefore a
different partition of the same corpus, so a later stage's windows necessarily re-cover
tokens an earlier stage already saw, at a different alignment. The property #216
delivers is **exact stream reproduction across a kill/resume** — not "no token is ever
seen twice". Do not claim the latter.

Portable: pure stdlib math, no numpy, no backend. The spec is a CLI string, not model
config, matching `config/poc.yaml`'s rule that run params are flags.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class Stage:
    """One curriculum stage: a shape `(seq_len, batch_size)` held for `steps` steps."""

    index: int
    until_frac: float       # CUMULATIVE fraction of the run ENDING at this stage
    seq_len: int
    batch_size: int
    steps: int

    def tokens_per_step(self, grad_accum: int) -> int:
        return self.batch_size * self.seq_len * grad_accum


@dataclass(frozen=True)
class LengthCurriculum:
    """An ordered, contiguous sequence of stages covering the whole run.

    Stage lengths are in **optimizer steps**, which is what makes a boundary always land
    on a step boundary — every micro-batch inside one optimizer step therefore has the
    same shape, and a step never mixes shapes.
    """

    stages: tuple[Stage, ...]
    grad_accum: int

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("curriculum needs at least one stage")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1 (got {self.grad_accum})")

    # -- geometry ---------------------------------------------------------------
    @property
    def total_steps(self) -> int:
        return sum(s.steps for s in self.stages)

    @property
    def first_steps(self) -> tuple[int, ...]:
        """Global step at which each stage begins (cumulative; `first_steps[0] == 0`)."""
        out, acc = [], 0
        for s in self.stages:
            out.append(acc)
            acc += s.steps
        return tuple(out)

    def stage_index_at(self, step: int) -> int:
        """Index of the stage owning `step`, clamped to the last stage past the end.

        The loop never asks past `total_steps`, but the stream can sit exactly at the end
        after its final micro-batch, and the last stage deliberately never terminates.
        """
        if step < 0:
            raise ValueError(f"step must be >= 0 (got {step})")
        idx = bisect_right(self.first_steps, step) - 1
        return min(idx, len(self.stages) - 1)

    def stage_at(self, step: int) -> Stage:
        return self.stages[self.stage_index_at(step)]

    def tokens_at(self, step: int) -> int:
        """Tokens consumed by the single optimizer step `step`."""
        return self.stage_at(step).tokens_per_step(self.grad_accum)

    def tokens_before(self, step: int) -> int:
        """Total tokens consumed by steps `[0, step)` — the resume seed for `tokens_seen`."""
        if step < 0:
            raise ValueError(f"step must be >= 0 (got {step})")
        total, seen = 0, 0
        for s in self.stages:
            take = min(s.steps, max(0, step - seen))
            total += take * s.tokens_per_step(self.grad_accum)
            seen += s.steps
        if step > seen:                       # past the end: charge the last stage's rate
            total += (step - seen) * self.stages[-1].tokens_per_step(self.grad_accum)
        return total

    # -- identity ---------------------------------------------------------------
    def fingerprint(self) -> dict:
        """The shape identity a persisted dataloader position depends on.

        `steps` is deliberately EXCLUDED: extending a run with a larger `--total-tokens`
        must stay legal, and the saved position is expressed in counters, not in steps,
        so it remains exact when the budget grows.
        """
        return {"stage_shapes": [[s.seq_len, s.batch_size] for s in self.stages]}

    def describe(self) -> list[str]:
        """One human-readable line per stage, for the startup banner."""
        firsts = self.first_steps
        return [
            f"stage {s.index}: until_frac={s.until_frac:<6g} seq_len={s.seq_len:<6d} "
            f"batch_size={s.batch_size:<4d} steps={s.steps:<8d} "
            f"tokens/step={s.tokens_per_step(self.grad_accum):<10d} first_step={firsts[i]}"
            for i, s in enumerate(self.stages)
        ]

    # -- construction -----------------------------------------------------------
    @classmethod
    def single(cls, seq_len: int, batch_size: int, steps: int,
               grad_accum: int) -> "LengthCurriculum":
        """The degenerate one-stage curriculum — exactly today's fixed-shape behavior.

        `loop.train` synthesizes this when no curriculum is passed, so there is one code
        path and the no-curriculum case stays byte-identical to the pre-#216 loop.
        """
        return cls(stages=(Stage(index=0, until_frac=1.0, seq_len=seq_len,
                                 batch_size=batch_size, steps=steps),),
                   grad_accum=grad_accum)


def parse_curriculum_spec(spec: str) -> list[tuple[float, int, Optional[int]]]:
    """Parse `"until_frac:seq_len[:batch_size],..."` into validated stage triples.

    `until_frac` is CUMULATIVE — the fraction of the run *ending* at that stage — which is
    the wording issue #216 itself uses. That is easy to confuse with "share of the run",
    so it is validated hard: fractions must be strictly increasing and the last must be
    exactly 1.0. Every failure names the offending stage and echoes the whole spec.

        >>> parse_curriculum_spec("0.25:2048,0.5:4096,1.0:16384")
        [(0.25, 2048, None), (0.5, 4096, None), (1.0, 16384, None)]
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"curriculum spec is empty (got {spec!r}); expected "
                         "'until_frac:seq_len[:batch_size],...'")

    out: list[tuple[float, int, Optional[int]]] = []
    for i, raw in enumerate(spec.split(",")):
        field = raw.strip()
        if not field:
            raise ValueError(f"curriculum stage {i} is empty in spec {spec!r}")
        parts = field.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"curriculum stage {i} ({field!r}) has {len(parts)} fields; expected "
                f"'until_frac:seq_len' or 'until_frac:seq_len:batch_size' in spec {spec!r}")
        try:
            frac = float(parts[0])
            seq_len = int(parts[1])
            batch_size = int(parts[2]) if len(parts) == 3 else None
        except ValueError as exc:
            raise ValueError(f"curriculum stage {i} ({field!r}) is malformed in spec "
                             f"{spec!r}: {exc}") from exc

        if not 0.0 < frac <= 1.0:
            raise ValueError(f"curriculum stage {i} ({field!r}): until_frac must be in "
                             f"(0, 1], got {frac} in spec {spec!r}")
        if seq_len < 1:
            raise ValueError(f"curriculum stage {i} ({field!r}): seq_len must be >= 1, "
                             f"got {seq_len} in spec {spec!r}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"curriculum stage {i} ({field!r}): batch_size must be >= 1, "
                             f"got {batch_size} in spec {spec!r}")
        if out and frac <= out[-1][0]:
            raise ValueError(
                f"curriculum stage {i} ({field!r}): until_frac must strictly increase "
                f"(previous stage ends at {out[-1][0]}); until_frac is CUMULATIVE, not a "
                f"per-stage share. Spec {spec!r}")
        out.append((frac, seq_len, batch_size))

    if abs(out[-1][0] - 1.0) > 1e-9:
        raise ValueError(f"curriculum's last stage must end at until_frac 1.0 (got "
                         f"{out[-1][0]}); until_frac is CUMULATIVE. Spec {spec!r}")
    return out


def build_curriculum(spec: str, *, base_seq_len: int, base_batch_size: int,
                     grad_accum: int, total_tokens: Optional[int] = None,
                     total_steps: Optional[int] = None) -> LengthCurriculum:
    """Turn a spec string into a `LengthCurriculum` with a concrete step allocation.

    Batch derivation (when a stage omits an explicit `batch_size`): hold tokens/step
    roughly constant at the reference `base_batch_size * base_seq_len`, using a **floor**
    rather than a round — a derived stage can then only ever be *cheaper* than the
    reference, never a surprise OOM at 16k. It will not be exactly constant, and that is
    fine; the banner reports the real per-stage figure.

    Step allocation comes from exactly one of `total_tokens` or `total_steps`. Each stage
    gets at least one step, so `total_steps` on a degenerate spec can differ from the
    requested `S` by a step or two — `LengthCurriculum.total_steps` is authoritative and
    the caller prints it.
    """
    if (total_tokens is None) == (total_steps is None):
        raise ValueError("build_curriculum needs exactly one of total_tokens/total_steps")
    if base_seq_len < 1 or base_batch_size < 1:
        raise ValueError(f"base shape must be >= 1 (got seq_len={base_seq_len}, "
                         f"batch_size={base_batch_size})")

    triples = parse_curriculum_spec(spec)
    reference_tokens = base_batch_size * base_seq_len

    stages: list[Stage] = []
    prev_frac = 0.0
    for i, (frac, seq_len, batch_size) in enumerate(triples):
        bs = batch_size if batch_size is not None else max(1, reference_tokens // seq_len)
        if total_tokens is not None:
            share = round(frac * total_tokens) - round(prev_frac * total_tokens)
            steps = max(1, share // (bs * seq_len * grad_accum))
        else:
            steps = max(1, round(frac * total_steps) - round(prev_frac * total_steps))
        stages.append(Stage(index=i, until_frac=frac, seq_len=seq_len,
                            batch_size=bs, steps=int(steps)))
        prev_frac = frac

    return LengthCurriculum(stages=tuple(stages), grad_accum=grad_accum)


# --------------------------------------------------------------------------- #
# 3-Stage WSD Pretraining Curriculum (#490)
# --------------------------------------------------------------------------- #

_VALID_LR_PHASES = ("stable", "decay")
_VALID_DECAY_SHAPES = ("linear", "sqrt", "cosine")


@dataclass(frozen=True)
class WSDStageSpec:
    """One declarative stage of a multi-stage WSD pretraining curriculum (#490, #576)."""

    name: str
    fraction: float
    seq_len: int
    rope_base: float = 10000.0
    lr_phase: str = "stable"
    decay_shape: Optional[str] = None
    min_lr_ratio: Optional[float] = None
    fim_mode: str = "ast"
    fim_rate: float = 0.50
    ast_node_rate: float = 0.70
    repo_dag_sorted: bool = False
    batch_size: Optional[int] = None
    seq_len_warmup: Optional[tuple[int, ...]] = None
    seq_len_warmup_fractions: Optional[tuple[float, ...]] = None
    snapshot_tag: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"WSD stage name must be a non-empty string, got {self.name!r}")
        if not (isinstance(self.fraction, (int, float)) and not isinstance(self.fraction, bool)):
            raise ValueError(f"WSD stage {self.name!r}: fraction must be numeric, got {self.fraction!r}")
        if not (math.isfinite(self.fraction) and 0.0 < float(self.fraction) <= 1.0):
            raise ValueError(f"WSD stage {self.name!r}: fraction must be in (0, 1], got {self.fraction!r}")
        if not (isinstance(self.seq_len, int) and not isinstance(self.seq_len, bool)) or self.seq_len < 1:
            raise ValueError(f"WSD stage {self.name!r}: seq_len must be an int >= 1, got {self.seq_len!r}")
        if not (isinstance(self.rope_base, (int, float)) and not isinstance(self.rope_base, bool)):
            raise ValueError(f"WSD stage {self.name!r}: rope_base must be numeric, got {self.rope_base!r}")
        if not (math.isfinite(self.rope_base) and float(self.rope_base) > 0.0):
            raise ValueError(f"WSD stage {self.name!r}: rope_base must be finite and > 0, got {self.rope_base!r}")
        if self.lr_phase not in _VALID_LR_PHASES:
            raise ValueError(
                f"WSD stage {self.name!r}: lr_phase must be one of {_VALID_LR_PHASES}, got {self.lr_phase!r}"
            )
        if self.decay_shape is not None and self.decay_shape not in _VALID_DECAY_SHAPES:
            raise ValueError(
                f"WSD stage {self.name!r}: decay_shape must be one of {_VALID_DECAY_SHAPES}, got {self.decay_shape!r}"
            )
        if self.min_lr_ratio is not None:
            ratio = float(self.min_lr_ratio)
            shape = self.decay_shape or "sqrt"
            if shape == "linear":
                if not (0.0 <= ratio <= 1.0):
                    raise ValueError(
                        f"WSD stage {self.name!r}: min_lr_ratio must be in [0, 1] for linear decay, got {ratio}"
                    )
            else:
                if not (0.0 < ratio <= 1.0):
                    raise ValueError(
                        f"WSD stage {self.name!r}: min_lr_ratio must be in (0, 1] for {shape} decay, got {ratio}"
                    )
        if not (0.0 <= float(self.fim_rate) <= 1.0):
            raise ValueError(f"WSD stage {self.name!r}: fim_rate must be in [0, 1], got {self.fim_rate!r}")
        if not (0.0 <= float(self.ast_node_rate) <= 1.0):
            raise ValueError(f"WSD stage {self.name!r}: ast_node_rate must be in [0, 1], got {self.ast_node_rate!r}")
        if self.batch_size is not None and (
            isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1
        ):
            raise ValueError(f"WSD stage {self.name!r}: batch_size must be an int >= 1, got {self.batch_size!r}")
        if self.seq_len_warmup is not None:
            if not isinstance(self.seq_len_warmup, tuple) or len(self.seq_len_warmup) == 0:
                raise ValueError(
                    f"WSD stage {self.name!r}: seq_len_warmup must be a non-empty tuple of ints"
                )
            prev_w = 0
            for w in self.seq_len_warmup:
                if isinstance(w, bool) or not isinstance(w, int) or w < 1:
                    raise ValueError(
                        f"WSD stage {self.name!r}: seq_len_warmup entries must be ints >= 1, got {w!r}"
                    )
                if w <= prev_w:
                    raise ValueError(
                        f"WSD stage {self.name!r}: seq_len_warmup must be strictly increasing, "
                        f"got {self.seq_len_warmup!r}"
                    )
                prev_w = w
            if self.seq_len_warmup[-1] != self.seq_len:
                raise ValueError(
                    f"WSD stage {self.name!r}: seq_len_warmup must end at stage seq_len={self.seq_len}, "
                    f"got {self.seq_len_warmup[-1]}"
                )
        if self.seq_len_warmup_fractions is not None:
            if self.seq_len_warmup is None:
                raise ValueError(
                    f"WSD stage {self.name!r}: seq_len_warmup_fractions requires seq_len_warmup"
                )
            if len(self.seq_len_warmup_fractions) != len(self.seq_len_warmup):
                raise ValueError(
                    f"WSD stage {self.name!r}: seq_len_warmup_fractions length "
                    f"({len(self.seq_len_warmup_fractions)}) must match seq_len_warmup ({len(self.seq_len_warmup)})"
                )
            frac_sum = 0.0
            for wf in self.seq_len_warmup_fractions:
                if isinstance(wf, bool) or not isinstance(wf, (int, float)) or not math.isfinite(wf) or wf <= 0.0:
                    raise ValueError(
                        f"WSD stage {self.name!r}: seq_len_warmup_fractions must be finite > 0, got {wf!r}"
                    )
                frac_sum += float(wf)
            if abs(frac_sum - 1.0) > 1e-6:
                raise ValueError(
                    f"WSD stage {self.name!r}: seq_len_warmup_fractions must sum to 1.0 (got {frac_sum:.6f})"
                )

    def expanded_sub_stages(self) -> tuple[tuple[float, int, Optional[int]], ...]:
        """Return `(sub_fraction_of_stage, seq_len, batch_size)` pairs for this stage."""
        if not self.seq_len_warmup or len(self.seq_len_warmup) == 1:
            return ((1.0, self.seq_len, self.batch_size),)
        if self.seq_len_warmup_fractions is not None:
            fracs = tuple(float(f) for f in self.seq_len_warmup_fractions)
        else:
            k = len(self.seq_len_warmup)
            if k == 3:
                fracs = (0.05, 0.10, 0.85)
            else:
                warmup_share = 0.15 / (k - 1)
                fracs = tuple([warmup_share] * (k - 1) + [1.0 - warmup_share * (k - 1)])
        return tuple(
            (frac, seq_len, self.batch_size)
            for frac, seq_len in zip(fracs, self.seq_len_warmup)
        )


@dataclass(frozen=True)
class WSDCurriculumConfig:
    """Validated multi-stage WSD pretraining curriculum (#490, #576)."""

    stages: tuple[WSDStageSpec, ...]
    total_tokens: Optional[int] = None
    pre_decay_snapshot_tag: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("wsd_curriculum requires at least one stage")
        if self.total_tokens is not None and (
            isinstance(self.total_tokens, bool)
            or not isinstance(self.total_tokens, int)
            or self.total_tokens < 1
        ):
            raise ValueError(f"wsd_curriculum total_tokens must be an int >= 1, got {self.total_tokens!r}")
        seen_names: set[str] = set()
        total_frac = 0.0
        prev_seq = 0
        prev_rope = 0.0
        seen_decay = False
        for i, stage in enumerate(self.stages):
            if stage.name in seen_names:
                raise ValueError(f"wsd_curriculum stage {i} ({stage.name!r}): duplicate stage name")
            seen_names.add(stage.name)
            total_frac += float(stage.fraction)
            if stage.seq_len < prev_seq:
                raise ValueError(
                    f"wsd_curriculum stage {i} ({stage.name!r}): seq_len={stage.seq_len} "
                    f"must be monotonically non-decreasing (previous={prev_seq})"
                )
            if float(stage.rope_base) < prev_rope:
                raise ValueError(
                    f"wsd_curriculum stage {i} ({stage.name!r}): rope_base={stage.rope_base} "
                    f"must be monotonically non-decreasing (previous={prev_rope})"
                )
            if stage.lr_phase == "decay":
                seen_decay = True
            elif seen_decay:
                raise ValueError(
                    f"wsd_curriculum stage {i} ({stage.name!r}): lr_phase='stable' cannot follow a 'decay' stage"
                )
            prev_seq = stage.seq_len
            prev_rope = float(stage.rope_base)

        if abs(total_frac - 1.0) > 1e-6:
            raise ValueError(
                f"wsd_curriculum stage fractions must sum to 1.0 (got {total_frac:.6f})"
            )

    def stage_by_name(self, name: str) -> WSDStageSpec:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(f"unknown WSD curriculum stage {name!r}")

    def pre_decay_snapshot_tokens(self, total_tokens: Optional[int] = None) -> Optional[int]:
        """Return token count at the pre-decay snapshot boundary, if defined."""
        budget = total_tokens if total_tokens is not None else self.total_tokens
        if budget is None:
            return None
        cum_frac = 0.0
        snap_frac: Optional[float] = None
        for stage in self.stages:
            cum_frac += float(stage.fraction)
            if self.pre_decay_snapshot_tag and stage.snapshot_tag == self.pre_decay_snapshot_tag:
                snap_frac = cum_frac
            elif stage.lr_phase == "stable":
                snap_frac = cum_frac
        if snap_frac is None:
            return None
        return int(round(snap_frac * budget))

    def to_curriculum_spec(self) -> str:
        """Render this WSD curriculum (including Stage 1 seq_len_warmup) as a `--curriculum` string."""
        expanded: list[tuple[float, int, Optional[int]]] = []
        for stage in self.stages:
            for sub_frac, seq_len, batch_size in stage.expanded_sub_stages():
                expanded.append((float(stage.fraction) * float(sub_frac), seq_len, batch_size))

        parts: list[str] = []
        cum_frac = 0.0
        n_items = len(expanded)
        for i, (share, seq_len, batch_size) in enumerate(expanded):
            cum_frac = 1.0 if i == n_items - 1 else round(cum_frac + share, 12)
            if batch_size is not None:
                parts.append(f"{cum_frac}:{seq_len}:{batch_size}")
            else:
                parts.append(f"{cum_frac}:{seq_len}")
        return ",".join(parts)

    def to_length_curriculum(
        self,
        *,
        base_seq_len: Optional[int] = None,
        base_batch_size: int = 1,
        grad_accum: int = 1,
        total_tokens: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> LengthCurriculum:
        """Convert this WSD curriculum into a concrete `LengthCurriculum`."""
        return to_length_curriculum(
            self,
            base_seq_len=base_seq_len,
            base_batch_size=base_batch_size,
            grad_accum=grad_accum,
            total_tokens=total_tokens,
            total_steps=total_steps,
        )


def parse_wsd_curriculum(raw: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> WSDCurriculumConfig:
    """Parse and validate a declarative `wsd_curriculum` dict or list of stage dicts."""
    total_tokens: Optional[int] = None
    pre_decay_snapshot_tag: Optional[str] = None
    if isinstance(raw, Mapping):
        raw_stages = raw.get("stages")
        if raw.get("total_tokens") is not None:
            raw_tt = raw["total_tokens"]
            if isinstance(raw_tt, bool) or not isinstance(raw_tt, int):
                raise ValueError(f"wsd_curriculum total_tokens must be an int, got {raw_tt!r}")
            total_tokens = raw_tt
        if raw.get("pre_decay_snapshot_tag") is not None:
            pre_decay_snapshot_tag = str(raw["pre_decay_snapshot_tag"])
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        raw_stages = raw
    else:
        raise ValueError(f"wsd_curriculum must be a mapping with 'stages' or a sequence, got {type(raw).__name__}")

    if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)) or len(raw_stages) == 0:
        raise ValueError("wsd_curriculum['stages'] must be a non-empty list of stage mappings")

    specs: list[WSDStageSpec] = []
    for idx, entry in enumerate(raw_stages):
        if not isinstance(entry, Mapping):
            raise ValueError(f"wsd_curriculum stage {idx} must be a mapping, got {type(entry).__name__}")
        if "name" not in entry or "fraction" not in entry or "seq_len" not in entry:
            raise ValueError(
                f"wsd_curriculum stage {idx} must define 'name', 'fraction', and 'seq_len'"
            )
        raw_fraction = entry["fraction"]
        if isinstance(raw_fraction, bool) or not isinstance(raw_fraction, (int, float)):
            raise ValueError(
                f"wsd_curriculum stage {idx}: fraction must be numeric, got {raw_fraction!r}"
            )
        raw_rope_base = entry.get("rope_base", 10000.0)
        if isinstance(raw_rope_base, bool) or not isinstance(raw_rope_base, (int, float)):
            raise ValueError(
                f"wsd_curriculum stage {idx}: rope_base must be numeric, got {raw_rope_base!r}"
            )
        raw_warmup = entry.get("seq_len_warmup")
        warmup_tuple: Optional[tuple[int, ...]] = None
        if raw_warmup is not None:
            if not isinstance(raw_warmup, Sequence) or isinstance(raw_warmup, (str, bytes)):
                raise ValueError(
                    f"wsd_curriculum stage {idx}: seq_len_warmup must be a list of ints, got {raw_warmup!r}"
                )
            warmup_tuple = tuple(raw_warmup)
        raw_warmup_fracs = entry.get("seq_len_warmup_fractions")
        warmup_fracs_tuple: Optional[tuple[float, ...]] = None
        if raw_warmup_fracs is not None:
            if not isinstance(raw_warmup_fracs, Sequence) or isinstance(raw_warmup_fracs, (str, bytes)):
                raise ValueError(
                    f"wsd_curriculum stage {idx}: seq_len_warmup_fractions must be a list of floats, "
                    f"got {raw_warmup_fracs!r}"
                )
            warmup_fracs_tuple = tuple(raw_warmup_fracs)
        snapshot_tag = str(entry["snapshot_tag"]) if entry.get("snapshot_tag") is not None else None
        specs.append(
            WSDStageSpec(
                name=str(entry["name"]),
                fraction=float(raw_fraction),
                seq_len=entry["seq_len"],
                rope_base=float(raw_rope_base),
                lr_phase=str(entry.get("lr_phase", "stable")),
                decay_shape=entry.get("decay_shape"),
                min_lr_ratio=float(entry["min_lr_ratio"]) if entry.get("min_lr_ratio") is not None else None,
                fim_mode=str(entry.get("fim_mode", "ast")),
                fim_rate=float(entry.get("fim_rate", 0.50)),
                ast_node_rate=float(entry.get("ast_node_rate", 0.70)),
                repo_dag_sorted=bool(entry.get("repo_dag_sorted", False)),
                batch_size=entry.get("batch_size"),
                seq_len_warmup=warmup_tuple,
                seq_len_warmup_fractions=warmup_fracs_tuple,
                snapshot_tag=snapshot_tag,
            )
        )

    return WSDCurriculumConfig(
        stages=tuple(specs),
        total_tokens=total_tokens,
        pre_decay_snapshot_tag=pre_decay_snapshot_tag,
    )


def to_length_curriculum(
    wsd_cfg: WSDCurriculumConfig | Mapping[str, Any],
    *,
    base_seq_len: Optional[int] = None,
    base_batch_size: int = 1,
    grad_accum: int = 1,
    total_tokens: Optional[int] = None,
    total_steps: Optional[int] = None,
) -> LengthCurriculum:
    """Bridge a `WSDCurriculumConfig` to `LengthCurriculum` via cumulative `until_frac`."""
    parsed = wsd_cfg if isinstance(wsd_cfg, WSDCurriculumConfig) else parse_wsd_curriculum(wsd_cfg)
    ref_seq_len = base_seq_len if base_seq_len is not None else parsed.stages[0].seq_len
    spec = parsed.to_curriculum_spec()
    return build_curriculum(
        spec,
        base_seq_len=ref_seq_len,
        base_batch_size=base_batch_size,
        grad_accum=grad_accum,
        total_tokens=total_tokens,
        total_steps=total_steps,
    )
