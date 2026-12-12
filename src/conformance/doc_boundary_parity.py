"""Packing-aware document-boundary parity (#68).

When several documents are packed into one training sequence, recurrent SSM state (and
attention) must not bleed across the boundaries — a packed multi-document forward has to
equal running each document on its own. This is the conformance gate for the `seg_ids`
path added to `ModelInterface.forward`: a silent leak across a boundary corrupts training
in a way ordinary losses don't surface (mirrors `forward_step_parity` for the SSD scan).

Document boundaries must be **chunk-aligned** (each doc starts at a multiple of
`chunk_size`); this helper pads each doc up to a chunk multiple, packs them with `seg_ids`,
and checks each document's logit slice against its standalone forward. Run in fp32 at
~1e-4 relative tolerance — bf16's epsilon is too coarse.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from ..model.interface import ModelInterface


def check_doc_boundary_parity(model: ModelInterface, docs: Sequence[Sequence[int]],
                              chunk_size: int, *, to_numpy=np.asarray, pad_id: int = 0,
                              pad_last: bool = True, chunk_align: bool = True,
                              rtol: float = 1e-4, atol: float = 1e-5) -> dict:
    """Pack `docs` into one sequence with `seg_ids` and check each document's logits
    match its standalone forward. Returns `{max_abs_diff, ok, failed_doc}`.

    When `chunk_align=True` (default), each doc is padded up to a multiple of `chunk_size`
    (except the last doc when `pad_last=False`, exercising `L % chunk_size != 0`).
    When `chunk_align=False`, docs are packed back-to-back with arbitrary mid-chunk
    boundaries (and optional tail padding only when `pad_last=True`).
    """
    packed: List[int] = []
    seg: List[int] = []
    spans: List[tuple] = []
    off = 0
    for d, doc in enumerate(docs):
        doc = [int(t) for t in doc]
        n = len(doc)
        is_last = (d == len(docs) - 1)
        if chunk_align:
            if is_last and not pad_last:
                plen = n
            else:
                plen = ((n + chunk_size - 1) // chunk_size) * chunk_size
        else:
            plen = n
        packed.extend(doc + [pad_id] * (plen - n))
        seg.extend([d] * plen)
        spans.append((off, off + n))
        off += plen
    if not chunk_align and pad_last and off % chunk_size != 0:
        tail_pad = chunk_size - (off % chunk_size)
        last_doc_id = len(docs) - 1
        packed.extend([pad_id] * tail_pad)
        seg.extend([last_doc_id] * tail_pad)
        off += tail_pad

    packed_arr = np.asarray(packed, dtype=np.int64)[None]      # (1, Lp)
    seg_arr = np.asarray(seg, dtype=np.int64)[None]            # (1, Lp)
    packed_logits = to_numpy(model.forward(packed_arr, seg_arr))   # (1, Lp, V)

    max_abs = 0.0
    ok = True
    failed_doc = None
    for d, doc in enumerate(docs):
        solo = to_numpy(model.forward(np.asarray([list(doc)], dtype=np.int64)))  # (1, n, V)
        s, e = spans[d]
        sub = packed_logits[:, s:e]
        diff = np.abs(sub.astype(np.float64) - solo.astype(np.float64))
        max_abs = max(max_abs, float(diff.max()))
        if not np.allclose(sub, solo, rtol=rtol, atol=atol):
            # State leaked across a packed boundary for this document.
            ok = False
            if failed_doc is None:
                failed_doc = d
    return {"max_abs_diff": max_abs, "ok": ok, "failed_doc": failed_doc}
