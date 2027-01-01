"""RULER-over-code: a needle-in-a-haystack retrieval probe in TypeScript space (#221).

ABOVE THE SEAM. Pure numpy + stdlib — never imports `mlx` or `torch`.

What it measures
----------------
A syntactically valid TS declaration carrying an opaque random value —

    export const GORGON_NEEDLE_<KEY> = "<VALUE>";

— is planted at a controlled depth inside a haystack of ordinary code, and the value is
queried at the very end. Scoring is teacher-forced over the value's token span: exact match
is the headline, with token accuracy and CE alongside. Nothing generates, so there is no
pass@1 gate.

The grid, not the scalar, is the point. Results are reported over
`context_len x depth` (RULER's grid), because a fixed-width recurrent state fails as a
*shape* — degrading with context length, and asymmetrically in depth — and a single
averaged retrieval number hides exactly that. Beyond `single` and `multikey` (plant N
needles, query one), the probe supports `multivalue` (one key, N distinct values queried
in planted order), `var_tracking` (chained TypeScript alias assignments `v0 -> ... -> v_{n-1}`
across distractor code), and `anchor_copy` (`#596` Hashline `{line}:{hash}| {text}` haystack
scoring exact `{line}:{hash}` anchor reproduction across `8K-64K` contexts, #599).

Relation to `src/eval/probes.py`
--------------------------------
`probes.make_needle_batch` plants its needle in a **synthetic disjoint id space**, which is
the right design for an architecture unit-probe and the wrong one for a code model: it
cannot tell you whether recall survives when the needle looks like the surrounding code.
Only `retrieval_probe.recall_accuracy` is genuinely shared (argmax accuracy over a masked
span); the rest is precedent, not reuse.

Tokenization
------------
Like `src/eval/code_recall.py`, this module takes an injected
`encode: Callable[[str], Sequence[int]]` (Python has no code tokenizer since #245) and
encodes segments separately so the scored value span is exactly the value's own tokens. The
haystack is truncated at a **token** boundary to hit `context_len` exactly, so its final
filler file may be cut mid-statement — harmless, since the filler is a distractor by
construction and is never scored.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .code_suite import ScoreRow, make_record, score_rows, summarize_bucketed

Encode = Callable[[str], Sequence[int]]

#: Supported needle retrieval variants (#221, #599).
SUPPORTED_VARIANTS: Tuple[str, ...] = (
    "single",
    "multikey",
    "multivalue",
    "var_tracking",
    "anchor_copy",
)

#: RULER's classic depth grid: the needle's fractional position in the haystack.
DEFAULT_DEPTHS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

#: Context lengths in tokens. Small by default so the fixture-only offline run is quick;
#: a real evaluation passes the model's actual context ladder.
DEFAULT_CONTEXT_LENS: Tuple[int, ...] = (512, 1024, 2048)

#: Hashline anchor-copy context ladder (8K-64K tokens, #599).
ANCHOR_COPY_CONTEXT_LENS: Tuple[int, ...] = (8192, 16384, 32768, 65536)

#: Production long-context state-drift verification ladder (32k-128k tokens, #462).
LONG_CONTEXT_DRIFT_LENS: Tuple[int, ...] = (32768, 65536, 131072)

_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_VALUE_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"


def _validate_hash_len(hash_len: int) -> int:
    if isinstance(hash_len, bool) or not isinstance(hash_len, int) or not (2 <= hash_len <= 4):
        raise ValueError(f"hash_len must be an int in [2, 4], got {hash_len!r}")
    return hash_len


def normalize_line_for_hash(line: str, is_first_line: bool = False) -> str:
    """Normalize a single line prior to Hashline hashing (#596 `gorgon-tools::read.rs`).

    - Strips a leading UTF-8 BOM (`\\uFEFF`) on line 1 (`is_first_line=True`)
    - Strips trailing `\\r` (`CRLF -> LF`) and trailing horizontal whitespace (`' '`, `'\\t'`)
    """
    without_bom = line[1:] if (is_first_line and line.startswith("\ufeff")) else line
    return without_bom.rstrip(" \t\r")


def _display_line_text(line: str, is_first_line: bool = False) -> str:
    """Strip a leading UTF-8 BOM on line 1 and a single trailing `\\r` for display."""
    without_bom = line[1:] if (is_first_line and line.startswith("\ufeff")) else line
    return without_bom[:-1] if without_bom.endswith("\r") else without_bom


def _split_lines_lf(text: str) -> List[str]:
    """Split text on `\\n` (stripping a single trailing `\\r` per line), matching `gorgon-tools::read.rs`."""
    if not text:
        return []
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def hashline_hash(line: str, is_first_line: bool = False, *, hash_len: int = 4) -> str:
    """Deterministic lowercase SHA-256 hex prefix matching `gorgon-tools::read::line_hash`.

    Blank lines normalize to `""` and hash the empty byte slice (`e3b0` for `hash_len=4`).
    """
    length = _validate_hash_len(hash_len)
    normalized = normalize_line_for_hash(line, is_first_line=is_first_line)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:length]


def format_hashline_line(
    line_number: int,
    line: str,
    *,
    hash_len: int = 4,
) -> Tuple[str, str]:
    """Format a 1-based line as `{line_number}:{hash}| {display}`, returning `(hash, formatted)`."""
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 1:
        raise ValueError(f"line_number must be an int >= 1, got {line_number!r}")
    is_first = line_number == 1
    display = _display_line_text(line, is_first_line=is_first)
    digest = hashline_hash(line, is_first_line=is_first, hash_len=hash_len)
    return digest, f"{line_number}:{digest}| {display}"


def bucket_name(context_len: int, depth: float) -> str:
    """Grid-cell name. Fixed formatting so two runs produce identical bucket keys."""
    return f"ctx{int(context_len)}_d{float(depth):.2f}"


@dataclass(frozen=True)
class NeedleInstance:
    """One planted-needle instance; `span_start`/`span_len` locate the value's tokens."""

    id: str
    tokens: np.ndarray
    span_start: int
    span_len: int
    bucket: str
    distance: int
    context_len: int
    depth: float
    variant: str
    key: str
    value: str
    n_needles: int


def _encode_array(encode: Encode, text: str) -> np.ndarray:
    return np.asarray(list(encode(text)), dtype=np.int64).reshape(-1)


def _draw(rng: np.random.Generator, alphabet: str, n: int) -> str:
    return "".join(alphabet[i] for i in rng.integers(0, len(alphabet), size=n))


def needle_text(key: str, value: str) -> str:
    """The planted declaration. Valid TS, and shaped like the surrounding code so the model
    cannot find it by format alone."""
    return f'\nexport const GORGON_NEEDLE_{key} = "{value}";\n'


def query_text(key: str) -> str:
    """The trailing use site. The scored span is what follows the open quote."""
    return f'\nconst check = GORGON_NEEDLE_{key};\n// value: "'


def multivalue_needle_text(key: str, value: str) -> str:
    """One planted value registration for the `multivalue` needle variant."""
    return f'\nGORGON_NEEDLE_{key}.push("{value}");\n'


def multivalue_query_text(key: str) -> str:
    """Trailing query for `multivalue`: expects all bound values comma-separated in order."""
    return f"\n// all values for GORGON_NEEDLE_{key}: "


def var_tracking_root_text(var_name: str, value: str) -> str:
    """Root binding in a `var_tracking` alias chain."""
    return f'\nconst {var_name} = "{value}";\n'


def var_tracking_hop_text(dst_var: str, src_var: str) -> str:
    """Intermediate alias hop in a `var_tracking` chain."""
    return f"\nconst {dst_var} = {src_var};\n"


def var_tracking_query_text(terminal_var: str) -> str:
    """Trailing query for `var_tracking`: resolves `terminal_var` back to the root value."""
    return f'\nconst check = {terminal_var};\n// value: "'


def anchor_copy_needle_line(key: str, value: str) -> str:
    """Un-anchored target declaration line for the `anchor_copy` Hashline variant."""
    return f'export const GORGON_ANCHOR_{key} = "{value}";'


def anchor_copy_query_text(key: str) -> str:
    """Trailing query for `anchor_copy`: expects the exact `{line}:{hash}` anchor."""
    return f"\n// edit anchor for GORGON_ANCHOR_{key}: "


def _draw_distinct(
    rng: np.random.Generator,
    alphabet: str,
    length: int,
    count: int,
) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    while len(out) < count:
        item = _draw(rng, alphabet, length)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _tile_to(blocks: Sequence[np.ndarray], budget: int) -> np.ndarray:
    """Concatenate `blocks` cyclically to exactly `budget` tokens (truncating the last)."""
    if budget <= 0:
        return np.zeros((0,), dtype=np.int64)
    if not blocks:
        raise ValueError("_tile_to(): no filler blocks — the haystack fixture is empty")
    out: List[np.ndarray] = []
    total = 0
    i = 0
    while total < budget:
        block = blocks[i % len(blocks)]
        if block.size == 0:
            i += 1
            if i > len(blocks) * 2:
                raise ValueError("_tile_to(): every filler block is empty")
            continue
        take = min(int(block.size), budget - total)
        out.append(block[:take])
        total += take
        i += 1
    return np.concatenate(out)


def build_needle_instances(fillers: Sequence[dict], encode: Encode, rng: np.random.Generator,
                           *, context_lens: Sequence[int] = DEFAULT_CONTEXT_LENS,
                           depths: Sequence[float] = DEFAULT_DEPTHS,
                           variants: Sequence[str] = ("single",),
                           n_needles: int = 4,
                           n_per_cell: int = 1,
                           hash_len: int = 4) -> List[NeedleInstance]:
    """Build the `context_len x depth x variant` grid of instances.

    A cell whose `context_len` is too small to hold the needles plus the query simply
    produces **no instance** — it is then reported as an empty bucket (`None`), never as a
    zero score. `rng` is explicit, so a seed reproduces the whole grid exactly.
    """
    _validate_hash_len(hash_len)
    for variant in variants:
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"unknown needle variant {variant!r} (want one of {SUPPORTED_VARIANTS})"
            )
    if n_needles < 1:
        raise ValueError(f"n_needles must be >= 1, got {n_needles}")
    if any(v in ("multivalue", "var_tracking") for v in variants) and n_needles < 2:
        raise ValueError(
            f"n_needles must be >= 2 for multivalue/var_tracking, got {n_needles}"
        )

    blocks = [_encode_array(encode, f["text"]) for f in fillers]
    filler_lines = [line for f in fillers for line in _split_lines_lf(f["text"])]
    instances: List[NeedleInstance] = []

    for context_len in context_lens:
        for depth in depths:
            for variant in variants:
                eff_needles = n_needles if variant in ("multikey", "multivalue", "var_tracking") else 1
                for rep in range(n_per_cell):
                    if variant == "anchor_copy":
                        inst = _build_anchor_copy(
                            filler_lines,
                            encode,
                            rng,
                            context_len=int(context_len),
                            depth=float(depth),
                            rep=rep,
                            hash_len=hash_len,
                        )
                    elif variant == "multivalue":
                        inst = _build_multivalue(
                            blocks,
                            encode,
                            rng,
                            context_len=int(context_len),
                            depth=float(depth),
                            n_needles=eff_needles,
                            rep=rep,
                        )
                    elif variant == "var_tracking":
                        inst = _build_var_tracking(
                            blocks,
                            encode,
                            rng,
                            context_len=int(context_len),
                            depth=float(depth),
                            n_needles=eff_needles,
                            rep=rep,
                        )
                    else:
                        inst = _build_one(
                            blocks,
                            encode,
                            rng,
                            context_len=int(context_len),
                            depth=float(depth),
                            variant=variant,
                            n_needles=eff_needles,
                            rep=rep,
                        )
                    if inst is not None:
                        instances.append(inst)
    return instances


def _build_multivalue(
    blocks: Sequence[np.ndarray],
    encode: Encode,
    rng: np.random.Generator,
    *,
    context_len: int,
    depth: float,
    n_needles: int,
    rep: int,
) -> Optional[NeedleInstance]:
    key = _draw(rng, _KEY_ALPHABET, 8)
    values = _draw_distinct(rng, _VALUE_ALPHABET, 12, n_needles)
    needles = [_encode_array(encode, multivalue_needle_text(key, v)) for v in values]
    target_value = ", ".join(values)
    query = _encode_array(encode, multivalue_query_text(key))
    value_tokens = _encode_array(encode, target_value)

    overhead = int(sum(int(n.size) for n in needles) + query.size + value_tokens.size)
    budget = context_len - overhead
    if budget < 1 or value_tokens.size < 1:
        return None

    haystack = _tile_to(blocks, budget)

    # Compute positions (first anchored at `depth`, rest spread across haystack), sort them,
    # then assign `values[0..n-1]` in that exact sorted order so `", ".join(values)` always
    # matches the planted sequence in the haystack.
    raw_positions: List[Tuple[int, int]] = [(int(round(depth * budget)), 0)]
    for i in range(1, n_needles):
        raw_positions.append((int(round(budget * i / (n_needles + 1))), i))
    raw_positions.sort(key=lambda p: (p[0], p[1]))

    parts: List[np.ndarray] = []
    total = 0
    prev = 0
    anchor_needle_end: Optional[int] = None
    for idx, (pos, orig_order) in enumerate(raw_positions):
        chunk = haystack[prev:pos]
        parts.append(chunk)
        total += int(chunk.size)
        prev = pos
        toks = needles[idx]
        parts.append(toks)
        total += int(toks.size)
        if orig_order == 0:
            anchor_needle_end = total
    tail = haystack[prev:]
    parts.append(tail)
    total += int(tail.size)

    context = np.concatenate(parts + [query, value_tokens])
    span_start = total + int(query.size)
    assert anchor_needle_end is not None
    distance = span_start - anchor_needle_end

    return NeedleInstance(
        id=f"{bucket_name(context_len, depth)}_multivalue_{rep:02d}",
        tokens=context,
        span_start=span_start,
        span_len=int(value_tokens.size),
        bucket=bucket_name(context_len, depth),
        distance=int(distance),
        context_len=int(context_len),
        depth=float(depth),
        variant="multivalue",
        key=key,
        value=target_value,
        n_needles=n_needles,
    )


def _build_var_tracking(
    blocks: Sequence[np.ndarray],
    encode: Encode,
    rng: np.random.Generator,
    *,
    context_len: int,
    depth: float,
    n_needles: int,
    rep: int,
) -> Optional[NeedleInstance]:
    var_names = [f"gorgonVar_{tok}" for tok in _draw_distinct(rng, _KEY_ALPHABET, 6, n_needles)]
    root_value = _draw(rng, _VALUE_ALPHABET, 12)
    decls = [_encode_array(encode, var_tracking_root_text(var_names[0], root_value))]
    for i in range(1, n_needles):
        decls.append(_encode_array(encode, var_tracking_hop_text(var_names[i], var_names[i - 1])))
    query = _encode_array(encode, var_tracking_query_text(var_names[-1]))
    value_tokens = _encode_array(encode, root_value)

    overhead = int(sum(int(d.size) for d in decls) + query.size + value_tokens.size)
    budget = context_len - overhead
    if budget < 1 or value_tokens.size < 1:
        return None

    haystack = _tile_to(blocks, budget)
    start_pos = int(round(depth * budget))

    # Monotonically non-decreasing positions in [start_pos, budget] preserve causal TS order.
    positions = [
        start_pos + int(round((budget - start_pos) * i / n_needles))
        for i in range(n_needles)
    ]

    parts: List[np.ndarray] = []
    total = 0
    prev = 0
    root_end: Optional[int] = None
    for i, (pos, toks) in enumerate(zip(positions, decls)):
        chunk = haystack[prev:pos]
        parts.append(chunk)
        total += int(chunk.size)
        prev = pos
        parts.append(toks)
        total += int(toks.size)
        if i == 0:
            root_end = total
    tail = haystack[prev:]
    parts.append(tail)
    total += int(tail.size)

    context = np.concatenate(parts + [query, value_tokens])
    span_start = total + int(query.size)
    assert root_end is not None
    distance = span_start - root_end

    return NeedleInstance(
        id=f"{bucket_name(context_len, depth)}_var_tracking_{rep:02d}",
        tokens=context,
        span_start=span_start,
        span_len=int(value_tokens.size),
        bucket=bucket_name(context_len, depth),
        distance=int(distance),
        context_len=int(context_len),
        depth=float(depth),
        variant="var_tracking",
        key=var_names[-1],
        value=root_value,
        n_needles=n_needles,
    )


def _build_anchor_copy(
    filler_lines: Sequence[str],
    encode: Encode,
    rng: np.random.Generator,
    *,
    context_len: int,
    depth: float,
    rep: int,
    hash_len: int,
) -> Optional[NeedleInstance]:
    if not filler_lines:
        raise ValueError("_build_anchor_copy(): no filler lines — the haystack fixture is empty")

    key = _draw(rng, _KEY_ALPHABET, 8)
    raw_value = _draw(rng, _VALUE_ALPHABET, 12)
    target_raw = anchor_copy_needle_line(key, raw_value)
    query_tokens = _encode_array(encode, anchor_copy_query_text(key))

    # Minimum possible size: target at line 1 with zero filler lines.
    h1, fmt1 = format_hashline_line(1, target_raw, hash_len=hash_len)
    t1 = _encode_array(encode, fmt1 + "\n")
    a1 = _encode_array(encode, f"1:{h1}")
    min_overhead = int(t1.size + query_tokens.size + a1.size)
    if context_len - min_overhead < 1 or a1.size < 1:
        return None

    target_prefix_budget = int(round(depth * (context_len - min_overhead)))
    prefix_parts: List[np.ndarray] = []
    prefix_tok_count = 0
    n_fill = len(filler_lines)

    while True:
        ln = len(prefix_parts) + 1
        _, fmt_line = format_hashline_line(ln, filler_lines[(ln - 1) % n_fill], hash_len=hash_len)
        line_toks = _encode_array(encode, fmt_line + "\n")
        if line_toks.size == 0:
            break
        if prefix_tok_count + int(line_toks.size) > target_prefix_budget:
            break
        prefix_parts.append(line_toks)
        prefix_tok_count += int(line_toks.size)

    # Place target at `len(prefix_parts) + 1`; pop prefix lines if extra line-number digits
    # caused overhead to exceed `context_len`.
    while True:
        target_line_num = len(prefix_parts) + 1
        target_hash, target_fmt = format_hashline_line(
            target_line_num, target_raw, hash_len=hash_len
        )
        target_toks = _encode_array(encode, target_fmt + "\n")
        anchor_str = f"{target_line_num}:{target_hash}"
        anchor_toks = _encode_array(encode, anchor_str)
        suffix_budget = (
            context_len
            - prefix_tok_count
            - int(target_toks.size)
            - int(query_tokens.size)
            - int(anchor_toks.size)
        )
        if suffix_budget >= 0:
            break
        if not prefix_parts:
            return None
        popped = prefix_parts.pop()
        prefix_tok_count -= int(popped.size)

    suffix_parts: List[np.ndarray] = []
    suffix_tok_count = 0
    ln = target_line_num + 1
    zero_streak = 0
    while suffix_tok_count < suffix_budget:
        _, fmt_line = format_hashline_line(ln, filler_lines[(ln - 1) % n_fill], hash_len=hash_len)
        line_toks = _encode_array(encode, fmt_line + "\n")
        if line_toks.size == 0:
            zero_streak += 1
            if zero_streak > n_fill * 2:
                raise ValueError("_build_anchor_copy(): every filler line encodes to zero tokens")
            ln += 1
            continue
        zero_streak = 0
        take = min(int(line_toks.size), suffix_budget - suffix_tok_count)
        suffix_parts.append(line_toks[:take])
        suffix_tok_count += take
        ln += 1

    context = np.concatenate(
        prefix_parts + [target_toks] + suffix_parts + [query_tokens, anchor_toks]
    )
    needle_end = prefix_tok_count + int(target_toks.size)
    span_start = int(context.size) - int(anchor_toks.size)
    distance = span_start - needle_end

    return NeedleInstance(
        id=f"{bucket_name(context_len, depth)}_anchor_copy_{rep:02d}",
        tokens=context,
        span_start=span_start,
        span_len=int(anchor_toks.size),
        bucket=bucket_name(context_len, depth),
        distance=int(distance),
        context_len=int(context_len),
        depth=float(depth),
        variant="anchor_copy",
        key=key,
        value=anchor_str,
        n_needles=1,
    )


def _build_one(blocks: Sequence[np.ndarray], encode: Encode, rng: np.random.Generator, *,
               context_len: int, depth: float, variant: str, n_needles: int,
               rep: int) -> Optional[NeedleInstance]:
    keys = [_draw(rng, _KEY_ALPHABET, 8) for _ in range(n_needles)]
    values = [_draw(rng, _VALUE_ALPHABET, 12) for _ in range(n_needles)]
    needles = [_encode_array(encode, needle_text(k, v)) for k, v in zip(keys, values)]
    query = _encode_array(encode, query_text(keys[0]))
    value_tokens = _encode_array(encode, values[0])

    overhead = int(sum(int(n.size) for n in needles) + query.size + value_tokens.size)
    budget = context_len - overhead
    if budget < 1 or value_tokens.size < 1:
        return None                       # cell too small — no instance, no fake score

    haystack = _tile_to(blocks, budget)

    # Position each needle in haystack coordinates. The queried needle sits at `depth`;
    # the rest are spread evenly so `multikey` adds capacity pressure, not extra distance.
    placements: List[Tuple[int, int, np.ndarray]] = [
        (int(round(depth * budget)), 0, needles[0])]
    for i in range(1, n_needles):
        placements.append((int(round(budget * i / (n_needles + 1))), i, needles[i]))
    placements.sort(key=lambda p: (p[0], p[1]))

    parts: List[np.ndarray] = []
    total = 0
    prev = 0
    query_needle_end: Optional[int] = None
    for pos, order, toks in placements:
        chunk = haystack[prev:pos]
        parts.append(chunk)
        total += int(chunk.size)
        prev = pos
        parts.append(toks)
        total += int(toks.size)
        if order == 0:
            query_needle_end = total
    tail = haystack[prev:]
    parts.append(tail)
    total += int(tail.size)

    context = np.concatenate(parts + [query, value_tokens])
    span_start = total + int(query.size)
    assert query_needle_end is not None
    distance = span_start - query_needle_end

    return NeedleInstance(
        id=f"{bucket_name(context_len, depth)}_{variant}_{rep:02d}",
        tokens=context, span_start=span_start, span_len=int(value_tokens.size),
        bucket=bucket_name(context_len, depth), distance=int(distance),
        context_len=int(context_len), depth=float(depth), variant=variant,
        key=keys[0], value=values[0], n_needles=n_needles)


def evaluate_code_needle(model, instances: Sequence[NeedleInstance], *, batch_size: int = 4,
                         pad_id: int = 0, to_numpy=np.asarray,
                         context_lens: Sequence[int] = DEFAULT_CONTEXT_LENS,
                         depths: Sequence[float] = DEFAULT_DEPTHS) -> dict:
    """Score the grid. Returns `{"records", "by_bucket", "overall"}`.

    `by_bucket` is keyed by `ctx<N>_d<D>` and always lists every requested grid cell, so a
    cell that produced no instance shows up as `None` rather than vanishing from the table —
    a missing cell and a measured-zero cell must not look alike.
    """
    rows = [ScoreRow(tokens=i.tokens, span_start=i.span_start, span_len=i.span_len)
            for i in instances]
    scored = score_rows(model, rows, pad_id=pad_id, batch_size=batch_size, to_numpy=to_numpy)

    records = [
        make_record(suite="code_needle", id=inst.id, bucket=inst.bucket,
                    distance=inst.distance, n_scored_tokens=s["n_scored_tokens"],
                    ce_nats=s["ce_nats"], token_accuracy=s["token_accuracy"],
                    exact_match=s["exact_match"],
                    meta={"context_len": inst.context_len, "depth": inst.depth,
                          "variant": inst.variant, "n_needles": inst.n_needles,
                          "key": inst.key})
        for inst, s in zip(instances, scored)
    ]
    grid = [bucket_name(c, d) for c in context_lens for d in depths]
    return {"records": records, **summarize_bucketed(records, grid)}


def _extract_recurrent_states(
    state: Any,
    config: Any,
    to_numpy: Callable[[Any], Any],
) -> Dict[str, np.ndarray]:
    """Extract fp64 recurrent state tensors `S_t` for every recurrent layer in `state`.

    Handles both plain `layer_states` lists and Engram-wrapped
    `(layer_states, engram_hist, engram_convs)` tuples, as well as sequential and
    paired block modes. Skips attention layers and stateless sequential MoE layers.
    """
    layer_states = state[0] if getattr(config, "use_engram", False) else state
    block_mode = getattr(config, "block_mode", "sequential")
    n_layers = int(config.n_layers)

    out: Dict[str, np.ndarray] = {}
    for i in range(n_layers):
        if config.is_attention_layer(i):
            continue
        if block_mode != "paired" and config.is_moe_layer(i):
            continue
        layer_state = layer_states[i]
        # Both Mamba-2 (conv_s, S_s) and GDN-2 (conv_s, S_s, prev_v, pos_s) store S_t at index 1.
        out[f"layer_{i}"] = np.asarray(to_numpy(layer_state[1]), dtype=np.float64)
    return out


def evaluate_code_needle_state_drift(
    fp_model: Any,
    q_model: Any,
    instances: Sequence[NeedleInstance],
    *,
    max_rel_state_drift: float = 0.25,
    max_ce_delta: Optional[float] = None,
    pad_id: int = 0,
    to_numpy: Callable[[Any], Any] = np.asarray,
    context_lens: Sequence[int] = LONG_CONTEXT_DRIFT_LENS,
    depths: Sequence[float] = DEFAULT_DEPTHS,
) -> Dict[str, Any]:
    """Compare W4+KV8 vs FP16 needle retrieval and recurrent state drift (#462).

    Evaluates `code_needle` retrieval metrics on both `fp_model` and `q_model`, and
    computes per-instance, per-layer relative Frobenius recurrent state drift
    `||S_q - S_fp||_F / max(||S_fp||_F, 1e-6)` across every recurrent SSM/GDN layer.

    Anti-vacuous: returns `ok=False` with `"error"` when `instances` is empty, when
    no recurrent layers are observed, when any state/CE value is non-finite, or when
    `max_rel_state_drift` is exceeded.
    """
    if (
        isinstance(max_rel_state_drift, bool)
        or not isinstance(max_rel_state_drift, (int, float))
        or not math.isfinite(float(max_rel_state_drift))
        or float(max_rel_state_drift) < 0.0
    ):
        return {
            "fp_summary": None,
            "q_summary": None,
            "per_instance_drift": [],
            "max_rel_state_drift": float("nan"),
            "per_layer_max_drift": {},
            "ok": False,
            "error": f"invalid max_rel_state_drift={max_rel_state_drift!r}",
        }

    if max_ce_delta is not None and (
        isinstance(max_ce_delta, bool)
        or not isinstance(max_ce_delta, (int, float))
        or not math.isfinite(float(max_ce_delta))
        or float(max_ce_delta) < 0.0
    ):
        return {
            "fp_summary": None,
            "q_summary": None,
            "per_instance_drift": [],
            "max_rel_state_drift": float("nan"),
            "per_layer_max_drift": {},
            "ok": False,
            "error": f"invalid max_ce_delta={max_ce_delta!r}",
        }

    if not instances:
        return {
            "fp_summary": None,
            "q_summary": None,
            "per_instance_drift": [],
            "max_rel_state_drift": float("nan"),
            "per_layer_max_drift": {},
            "ok": False,
            "error": "empty instances (anti-vacuous state-drift gate)",
        }

    fp_summary = evaluate_code_needle(
        fp_model,
        instances,
        batch_size=1,
        pad_id=pad_id,
        to_numpy=to_numpy,
        context_lens=context_lens,
        depths=depths,
    )
    q_summary = evaluate_code_needle(
        q_model,
        instances,
        batch_size=1,
        pad_id=pad_id,
        to_numpy=to_numpy,
        context_lens=context_lens,
        depths=depths,
    )

    per_instance_drift: List[Dict[str, Any]] = []
    per_layer_max_drift: Dict[str, float] = {}
    max_drift_seen = 0.0
    errors: List[str] = []

    for inst in instances:
        toks = np.asarray(inst.tokens, dtype=np.int64)[None, :]
        _, fp_state = fp_model.prefill(toks, last_only=True)
        _, q_state = q_model.prefill(toks, last_only=True)

        fp_states = _extract_recurrent_states(fp_state, fp_model.config, to_numpy)
        q_states = _extract_recurrent_states(q_state, q_model.config, to_numpy)
        if not fp_states:
            errors.append(f"{inst.id}: no recurrent layers found in state")
            continue

        layer_drifts: Dict[str, float] = {}
        for layer_name, s_fp in fp_states.items():
            if layer_name not in q_states:
                errors.append(f"{inst.id}: missing {layer_name} in quantized state")
                continue
            s_q = q_states[layer_name]
            if s_fp.shape != s_q.shape:
                errors.append(
                    f"{inst.id}/{layer_name}: state shape mismatch {s_fp.shape} vs {s_q.shape}"
                )
                continue
            if not (np.all(np.isfinite(s_fp)) and np.all(np.isfinite(s_q))):
                layer_drifts[layer_name] = float("nan")
                per_layer_max_drift[layer_name] = float("nan")
                errors.append(f"{inst.id}/{layer_name}: non-finite recurrent state")
                continue

            fp_norm = float(np.linalg.norm(s_fp))
            diff_norm = float(np.linalg.norm(s_q - s_fp))
            rel_drift = diff_norm / max(fp_norm, 1e-6)
            layer_drifts[layer_name] = rel_drift
            prev = per_layer_max_drift.get(layer_name, 0.0)
            if math.isfinite(prev):
                per_layer_max_drift[layer_name] = max(prev, rel_drift)
            if math.isfinite(max_drift_seen):
                max_drift_seen = max(max_drift_seen, rel_drift)

        per_instance_drift.append({
            "id": inst.id,
            "bucket": inst.bucket,
            "context_len": inst.context_len,
            "depth": inst.depth,
            "layer_rel_drift": layer_drifts,
            "max_rel_drift": (
                max(layer_drifts.values()) if layer_drifts else float("nan")
            ),
        })

    if not per_layer_max_drift and not errors:
        errors.append("no recurrent layers measured across instances")

    fp_ce = float(fp_summary["overall"]["ce"]) if fp_summary.get("overall") else float("nan")
    q_ce = float(q_summary["overall"]["ce"]) if q_summary.get("overall") else float("nan")
    if not (math.isfinite(fp_ce) and math.isfinite(q_ce)):
        errors.append(f"non-finite retrieval CE: fp={fp_ce!r}, q={q_ce!r}")
    elif max_ce_delta is not None and (q_ce - fp_ce) > float(max_ce_delta):
        errors.append(
            f"retrieval CE delta {q_ce - fp_ce:.4f} exceeds max_ce_delta={max_ce_delta}"
        )

    if (
        per_layer_max_drift
        and math.isfinite(max_drift_seen)
        and max_drift_seen > float(max_rel_state_drift)
    ):
        errors.append(
            f"max_rel_state_drift {max_drift_seen:.4f} exceeds ceiling {max_rel_state_drift}"
        )

    result: Dict[str, Any] = {
        "fp_summary": fp_summary,
        "q_summary": q_summary,
        "per_instance_drift": per_instance_drift,
        "max_rel_state_drift": float("nan") if any("non-finite" in e for e in errors) else float(max_drift_seen),
        "per_layer_max_drift": per_layer_max_drift,
        "ok": len(errors) == 0,
    }
    if errors:
        result["error"] = "; ".join(errors)
    return result
