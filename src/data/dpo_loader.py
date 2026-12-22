"""Stream right-padded DPO preference batches from a JSONL record file (portable).

Records hold a chosen and a rejected sequence, each with a response mask (see
`src/data/dpo_data.py`). Each side is padded independently to that side's longest example
in the batch; padding positions get `mask = 0` so they never contribute to the
sequence log-prob. Yields the 6-tuple

    (chosen_inputs, chosen_targets, chosen_mask,
     rejected_inputs, rejected_targets, rejected_mask)

which the injected DPO `train_step` unpacks. Mirrors `SFTLoader`'s surface
(`.epoch(reseed)`, `.batch_size`, `.seq_len`, `__len__`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np


_CHOSEN_KEYS = ("chosen_input_ids", "chosen_target_ids", "chosen_mask")
_REJECTED_KEYS = ("rejected_input_ids", "rejected_target_ids", "rejected_mask")
_ID_KEYS = ("chosen_input_ids", "chosen_target_ids", "rejected_input_ids", "rejected_target_ids")
_MASK_KEYS = ("chosen_mask", "rejected_mask")
_REQUIRED_KEYS = _CHOSEN_KEYS + _REJECTED_KEYS


def load_dpo_records(jsonl_path: Path) -> List[dict]:
    """Read and structurally validate a DPO JSONL record file with `path:line` context (#571).

    Rejects malformed JSON, missing `chosen_*`/`rejected_*` keys, non-list values, non-int
    token IDs, non-binary mask values (outside `{0, 1}`), empty sequences, and length
    mismatches across `(input_ids, target_ids, mask)` on either side so a short response
    mask can never silently shift off its tokens during batch padding.
    """
    path = Path(jsonl_path)
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: malformed DPO record: {exc}") from exc
            if not isinstance(rec, dict) or any(k not in rec for k in _REQUIRED_KEYS):
                missing = [k for k in _REQUIRED_KEYS
                           if not isinstance(rec, dict) or k not in rec]
                raise ValueError(
                    f"{path}:{lineno}: DPO record is missing {missing} "
                    f"(expected {list(_REQUIRED_KEYS)})"
                )
            not_list = [k for k in _REQUIRED_KEYS if not isinstance(rec[k], list)]
            if not_list:
                got = {k: type(rec[k]).__name__ for k in not_list}
                raise ValueError(
                    f"{path}:{lineno}: DPO record field(s) {not_list} must be lists, got {got}"
                )
            non_int_ids = [
                k for k in _ID_KEYS
                if any(isinstance(x, bool) or not isinstance(x, int) for x in rec[k])
            ]
            if non_int_ids:
                raise ValueError(
                    f"{path}:{lineno}: DPO record id field(s) {non_int_ids} contain a "
                    "non-numeric / non-int element — token ids must be integers."
                )
            invalid_mask = [
                k for k in _MASK_KEYS
                if any(
                    isinstance(x, bool)
                    or not isinstance(x, (int, float))
                    or not math.isfinite(x)
                    or x not in (0, 1)
                    for x in rec[k]
                )
            ]
            if invalid_mask:
                raise ValueError(
                    f"{path}:{lineno}: DPO record mask field(s) {invalid_mask} contain an "
                    "invalid element — response masks must be binary (0 or 1)."
                )
            for side, keys in (("chosen", _CHOSEN_KEYS), ("rejected", _REJECTED_KEYS)):
                lengths = {k: len(rec[k]) for k in keys}
                if len(set(lengths.values())) != 1:
                    raise ValueError(
                        f"{path}:{lineno}: DPO record {side} field lengths disagree ({lengths}) — "
                        "the response mask would not line up with its tokens."
                    )
                if next(iter(lengths.values())) == 0:
                    raise ValueError(
                        f"{path}:{lineno}: DPO record {side} sequence is empty — "
                        "chosen and rejected sequences must be non-empty."
                    )
            records.append(rec)
    if not records:
        raise ValueError(f"no DPO records in {path}")
    return records


class DPOLoader:
    def __init__(self, jsonl_path: Path, seq_len: int, batch_size: int, *,
                 pad_id: int = 0, shuffle: bool = True, seed: int = 0,
                 drop_last: bool = True, vocab_size: Optional[int] = None,
                 records: Optional[List[dict]] = None):
        self.path = Path(jsonl_path)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.pad_id = pad_id
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        if records is not None:
            self.records = list(records)
            if not self.records:
                raise ValueError(f"no DPO records supplied for {self.path}")
        else:
            self.records = load_dpo_records(self.path)

    def __len__(self) -> int:
        n = len(self.records)
        full = n // self.batch_size
        return full if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def epoch(self, reseed: Optional[int] = None,
              skip_batches: int = 0) -> Iterator[tuple[np.ndarray, ...]]:
        """Yield one pass; `skip_batches` fast-forwards on resume (shuffle runs first)."""
        if reseed is not None:
            self.rng = np.random.default_rng(reseed)
        order = np.arange(len(self.records))
        if self.shuffle:
            self.rng.shuffle(order)
        if skip_batches:
            order = order[skip_batches * self.batch_size:]

        batch: List[dict] = []
        for idx in order:
            batch.append(self.records[int(idx)])
            if len(batch) == self.batch_size:
                yield self._collate(batch)
                batch = []
        if batch and not self.drop_last:
            yield self._collate(batch)

    def _pad_side(self, batch: List[dict], prefix: str
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lmax = max(len(r[f"{prefix}_input_ids"]) for r in batch)
        b = len(batch)
        inputs = np.full((b, lmax), self.pad_id, dtype=np.int64)
        targets = np.full((b, lmax), self.pad_id, dtype=np.int64)
        mask = np.zeros((b, lmax), dtype=np.float32)
        for i, r in enumerate(batch):
            n = len(r[f"{prefix}_input_ids"])
            inputs[i, :n] = r[f"{prefix}_input_ids"]
            targets[i, :n] = r[f"{prefix}_target_ids"]
            mask[i, :n] = r[f"{prefix}_mask"]
        if self.vocab_size is not None:
            bot = int(min(inputs.min(), targets.min()))
            if bot < 0:
                raise ValueError(
                    f"negative token id {bot} in {self.path}. "
                    "DPO token ids must be >= 0."
                )
            top = int(max(inputs.max(), targets.max()))
            if top >= self.vocab_size:
                raise ValueError(
                    f"token id {top} >= vocab_size {self.vocab_size} in {self.path}. "
                    "DPO data does not match the model config — stale or wrong-tokenizer "
                    "records.")
        return inputs, targets, mask

    def _collate(self, batch: List[dict]) -> tuple[np.ndarray, ...]:
        return (*self._pad_side(batch, "chosen"), *self._pad_side(batch, "rejected"))
