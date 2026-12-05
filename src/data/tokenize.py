"""Tokenize raw text to token-id streams using a configured HF tokenizer.

The packed token dtype follows the tokenizer vocab (`pack.packing_dtype_for`):
- **OLMo** (``allenai/OLMo-7B-hf``, vocab 50280 < 65536) — the original POC tokenizer,
  packs as uint16. (``allenai/OLMo-2-1124-7B`` at 100278 was rejected at POC scale.)
- **Qwen3** (vocab ~151,669) — fixed by the distillation conversion teacher
  (Qwen/Qwen3-4B-Thinking-2507); the unified Qwen3 BPE, token-aligned with Qwen2.5 plus
  a few added control tokens (incl. <think>/</think>). Exceeds uint16, so it packs as
  **uint32** (#90, see docs/reserve/10-distillation.md). M10/Qwen distillation is retired;
  kept for back-compat.
- **Qwen2.5** (vocab 151,646) — the prior teacher's tokenizer; uint32. Kept for back-compat
  (the DeepSeek-R1-Distill-Qwen variants share it).
- **StarCoder2** (vocab ~49,152) — a legacy code-corpus tokenizer (the old uint16 scale
  pick, now superseded by Qwen2.5).

The **code tokenizer (#191) is now native Swift** — trained/encoded/packed by the
`swift/` `monica-tokenize` toolchain (own format, cross-platform), which emits the same
`shard.py` `.bin`/`.bounds`/`manifest.json` shards this pipeline's training loop reads.
It is no longer loadable here; the Python `code` path was retired with the Swift port.

A byte-level fallback tokenizer is provided ONLY for offline pipeline testing; it is not
vocab-compatible with any real tokenizer and must not be used for a real run.
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Iterable, Iterator, List

# OLMo — the POC tokenizer (uint16-compatible, vocab < 65536).
OLMO_TOKENIZER_CANDIDATES = ("allenai/OLMo-7B-hf",)
# Qwen3 (#65) — fixed by the conversion teacher (Qwen3-4B-Thinking-2507); vocab ~151,669 ->
# uint32 packing. Token-aligned with Qwen2.5 plus the added <think>/</think> control tokens.
QWEN3_TOKENIZER_CANDIDATES = ("Qwen/Qwen3-4B-Thinking-2507", "Qwen/Qwen3-4B")
# Qwen2.5 (#90) — the prior teacher's tokenizer; vocab 151,646 -> uint32. The
# DeepSeek-R1-Distill-Qwen variants share this exact tokenizer.
QWEN25_TOKENIZER_CANDIDATES = ("Qwen/Qwen2.5-1.5B",
                               "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
# StarCoder2 — legacy code-corpus tokenizer (~49,152, uint16); superseded by Qwen2.5.
STARCODER2_TOKENIZER_CANDIDATES = ("bigcode/starcoder2-3b", "bigcode/starcoder2-15b")

#: M12 49,152-vocab code+prose byte-level BPE tokenizer (#469, packs as uint16).
M12_VOCAB_SIZE = 49152
M12_TOKENIZER_CANDIDATES = (
    Path("data/tokenizer/vocab-49152.json"),
    Path("configs/tokenizer/vocab-49152.json"),
    Path.home() / "monica-data" / "vocab-sweep-251-half" / "tok" / "vocab-49152.json",
)

#: Largest vocab we can pack (uint32 ceiling). uint16 vs uint32 is chosen per-vocab.
_MAX_PACKABLE_VOCAB = 1 << 32


def _load_hf_tokenizer(candidates, model_id, label, max_vocab: int = _MAX_PACKABLE_VOCAB):
    """Load an HF tokenizer, confirming its vocab fits the packed token dtype (uint32
    ceiling by default; uint16 vs uint32 is then chosen per-vocab by `pack`)."""
    from transformers import AutoTokenizer  # imported lazily

    ids = (model_id,) if model_id else candidates
    last_err = None
    for mid in ids:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            if tok.vocab_size > max_vocab:   # max id = vocab-1 must fit (uint32: 2**32-1)
                raise ValueError(f"{mid} vocab {tok.vocab_size} too large to pack "
                                 f"(> {max_vocab})")
            return tok
        except Exception as e:  # pragma: no cover - network/availability dependent
            last_err = e
    raise RuntimeError(f"No {label} tokenizer reachable from {ids}: {last_err}")


def load_olmo_tokenizer(model_id: str | None = None):
    """Load the OLMo tokenizer (POC path, uint16). Raises if unavailable."""
    return _load_hf_tokenizer(OLMO_TOKENIZER_CANDIDATES, model_id, "OLMo")


def load_qwen3_tokenizer(model_id: str | None = None):
    """Load the Qwen3 tokenizer — the distillation-student default (vocab ~151,669 ->
    uint32 packing, #65), shared with the Qwen3-4B-Thinking-2507 teacher. Raises if
    unavailable."""
    return _load_hf_tokenizer(QWEN3_TOKENIZER_CANDIDATES, model_id, "Qwen3")


def load_qwen25_tokenizer(model_id: str | None = None):
    """Load the Qwen2.5 tokenizer — the prior teacher's tokenizer (vocab 151,646 ->
    uint32 packing, #90). Kept for back-compat. Raises if unavailable."""
    return _load_hf_tokenizer(QWEN25_TOKENIZER_CANDIDATES, model_id, "Qwen2.5")


def load_starcoder2_tokenizer(model_id: str | None = None):
    """Load the StarCoder2 tokenizer (legacy code-corpus, uint16). Raises if unavailable."""
    return _load_hf_tokenizer(STARCODER2_TOKENIZER_CANDIDATES, model_id, "StarCoder2")


class M12Tokenizer:
    """Portable wrapper for the M12 49,152-vocab tokenizer (#469, uint16-packable).

    Loads a JSON vocabulary / HF `tokenizers` file when provided, falling back to a
    deterministic byte+special-token encoder strictly bounded within `[0, vocab_size)`
    when only a raw vocab JSON is present without the optional `tokenizers` wheel.
    """

    def __init__(
        self,
        *,
        vocab_path: str | Path | None = None,
        vocab_size: int = M12_VOCAB_SIZE,
        eos_token_id: int = 0,
        _hf_tok=None,
    ):
        self.vocab_path = Path(vocab_path) if vocab_path is not None else None
        self.name_or_path = str(self.vocab_path) if self.vocab_path is not None else "m12-49152"
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)
        self._hf_tok = _hf_tok
        self._special_tokens: dict[str, int] = {}
        self._id_to_special: dict[int, str] = {}

        if self._hf_tok is not None:
            for eos_tok in ("<|im_end|>", "<|endoftext|>"):
                tid = self._hf_tok.token_to_id(eos_tok)
                if tid is not None:
                    self.eos_token_id = int(tid)
                    break

        if self._hf_tok is None and self.vocab_path is not None and self.vocab_path.exists():
            import json
            raw = json.loads(self.vocab_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                vocab_map = raw.get("vocab") or (raw.get("model") or {}).get("vocab")
                if isinstance(vocab_map, dict) and vocab_map:
                    max_id = max(int(v) for v in vocab_map.values() if isinstance(v, int))
                    self.vocab_size = max(self.vocab_size, max_id + 1)
                    for tok_str in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
                        if tok_str in vocab_map and isinstance(vocab_map[tok_str], int):
                            tid = int(vocab_map[tok_str])
                            self._special_tokens[tok_str] = tid
                            self._id_to_special[tid] = tok_str
                    if "<|im_end|>" in self._special_tokens:
                        self.eos_token_id = self._special_tokens["<|im_end|>"]
                    elif "<|endoftext|>" in self._special_tokens:
                        self.eos_token_id = self._special_tokens["<|endoftext|>"]

        if self.vocab_size > M12_VOCAB_SIZE:
            raise ValueError(
                f"M12 tokenizer vocab_size {self.vocab_size} exceeds uint16 M12 ceiling {M12_VOCAB_SIZE}"
            )

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text, add_special_tokens=add_special_tokens).ids)
        if not self._special_tokens:
            return list(text.encode("utf-8"))
        # Preserve registered special tokens as single IDs; UTF-8 bytes for remaining spans.
        out: List[int] = []
        i = 0
        n = len(text)
        ordered = sorted(self._special_tokens.items(), key=lambda kv: -len(kv[0]))
        while i < n:
            matched = False
            for tok_str, tid in ordered:
                if text.startswith(tok_str, i):
                    out.append(tid)
                    i += len(tok_str)
                    matched = True
                    break
            if not matched:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids: Iterable[int]) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode(list(ids))
        chunks: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tid_i = int(tid)
            if tid_i in self._id_to_special:
                if byte_buf:
                    chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
                    byte_buf.clear()
                chunks.append(self._id_to_special[tid_i])
            else:
                byte_buf.append(tid_i & 0xFF)
        if byte_buf:
            chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
        return "".join(chunks)


def load_m12_tokenizer(model_id: str | None = None) -> M12Tokenizer:
    """Load the M12 49,152-vocab tokenizer from a vocab JSON path or default location (#469)."""
    candidates = (Path(model_id),) if model_id else M12_TOKENIZER_CANDIDATES
    chosen: Path | None = None
    for cand in candidates:
        if cand.exists():
            chosen = cand
            break
    if chosen is None:
        if model_id is not None:
            raise FileNotFoundError(f"M12 tokenizer file not found: {model_id}")
        raise FileNotFoundError(
            f"No M12 49,152-vocab tokenizer found in {[str(c) for c in candidates]}; "
            "pass --model-id / path to vocab-49152.json"
        )
    hf_tok = None
    try:
        from tokenizers import Tokenizer as _HFTokenizer  # optional fast backend
        loaded = _HFTokenizer.from_file(str(chosen))
    except Exception:
        loaded = None
    if loaded is not None:
        if loaded.get_vocab_size() > M12_VOCAB_SIZE:
            raise ValueError(
                f"M12 tokenizer {chosen} vocab_size {loaded.get_vocab_size()} exceeds uint16 M12 ceiling {M12_VOCAB_SIZE}"
            )
        hf_tok = loaded
    return M12Tokenizer(
        vocab_path=chosen,
        vocab_size=hf_tok.get_vocab_size() if hf_tok is not None else M12_VOCAB_SIZE,
        _hf_tok=hf_tok,
    )


class ByteTokenizer:
    """Offline-only fallback. vocab_size=256, one id per byte."""

    vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> str:
        """Inverse of `encode` (lossy on invalid byte sequences). For offline serving."""
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "replace")


def _encode_batch_docs(batch: List[str], tokenizer, eos: int | None, stats: dict | None = None) -> List[List[int]]:
    """Encode a batch of documents using tokenizer's fast batched interface."""
    if stats is not None:
        stats["n_bytes"] += sum(len(t.encode("utf-8")) for t in batch)
    encoded = tokenizer(batch, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    out: List[List[int]] = []
    for ids in encoded:
        doc_ids = list(ids)
        if eos is not None:
            doc_ids.append(eos)
        if doc_ids:
            out.append(doc_ids)
    return out


def tokenize_texts(texts: Iterable[str], tokenizer, stats: dict | None = None, batch_size: int = 1000) -> Iterable[int]:
    """Yield a flat stream of token ids across all documents (with EOS if available).
    When `stats` is given, accumulate the total UTF-8 byte count of the consumed docs
    into stats['n_bytes'] (used for the tokenizer-invariant bits-per-byte metric, #192).
    Batches texts to unlock multi-threaded fast tokenization when supported."""
    eos = getattr(tokenizer, "eos_token_id", None)
    has_batch = hasattr(tokenizer, "batch_encode_plus") and not isinstance(tokenizer, ByteTokenizer)

    if not has_batch:
        for text in texts:
            if stats is not None:
                stats["n_bytes"] += len(text.encode("utf-8"))
            for tid in tokenizer.encode(text):
                yield tid
            if eos is not None:
                yield eos
        return

    batch: List[str] = []
    for text in texts:
        batch.append(text)
        if len(batch) >= batch_size:
            for ids in _encode_batch_docs(batch, tokenizer, eos, stats):
                yield from ids
            batch.clear()
    if batch:
        for ids in _encode_batch_docs(batch, tokenizer, eos, stats):
            yield from ids


def tokenize_docs(texts: Iterable[str], tokenizer, batch_size: int = 1000) -> Iterator[List[int]]:
    """Yield one token-id list PER document (EOS appended if available). Unlike
    `tokenize_texts` this preserves document boundaries — `shard.pack_sequences` needs
    them to mark doc-starts so the SSM state can be reset across packed docs (#68/#74).
    Batches texts to unlock multi-threaded fast tokenization when supported."""
    eos = getattr(tokenizer, "eos_token_id", None)
    has_batch = hasattr(tokenizer, "batch_encode_plus") and not isinstance(tokenizer, ByteTokenizer)

    if not has_batch:
        for text in texts:
            ids = list(tokenizer.encode(text))
            if eos is not None:
                ids.append(eos)
            if ids:
                yield ids
        return

    batch: List[str] = []
    for text in texts:
        batch.append(text)
        if len(batch) >= batch_size:
            yield from _encode_batch_docs(batch, tokenizer, eos, None)
            batch.clear()
    if batch:
        yield from _encode_batch_docs(batch, tokenizer, eos, None)


def _capped(stream: Iterable[int], max_tokens: int | None) -> Iterator[int]:
    """Truncate an id stream at `max_tokens` (pass-through when None)."""
    if max_tokens is None:
        yield from stream
        return
    for n, tid in enumerate(stream):
        if n >= max_tokens:
            break
        yield tid


@contextlib.contextmanager
def _open_texts(inp: Path):
    """Yield an iterator of doc texts from `inp`, transparently handling both inputs:
    a one-doc-per-line text file (the download.py output), or a directory / `.parquet`
    file of corpus Parquet shards (the corpus.py output) — so the cleaned shards feed
    this stage with no extra step. Parquet text is already normalized one-line-per-doc."""
    if inp.is_dir() or inp.suffix == ".parquet":
        from .corpus import iter_shard_texts
        yield iter_shard_texts(inp)
    else:
        # Explicit UTF-8 (corpus is UTF-8; avoids locale-dependent decoding) and strip
        # any trailing \r so \r\n-terminated input doesn't leak a carriage return.
        with open(inp, encoding="utf-8") as f:
            yield (line.rstrip("\r\n") for line in f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="uint16/uint32 ids; .bin streams "
                    "straight into the packed format, .npy goes through `pack` separately")
    ap.add_argument("--byte-fallback", action="store_true", help="offline testing only")
    ap.add_argument("--tokenizer", choices=("olmo", "qwen3", "qwen25", "starcoder2"),
                    default="olmo",
                    help="HF tokenizer; the packed dtype is uint16/uint32 per its vocab. "
                    "(The code tokenizer #191 is now native Swift — see swift/monica-tokenize.)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="stop after this many tokens (caps the scale run)")
    args = ap.parse_args()
    if args.max_tokens is not None and args.max_tokens <= 0:
        ap.error("--max-tokens must be positive (a value <= 0 silently yields 0 tokens)")

    from .pack import packing_dtype_for
    _loaders = {"olmo": load_olmo_tokenizer, "qwen3": load_qwen3_tokenizer,
                "qwen25": load_qwen25_tokenizer, "starcoder2": load_starcoder2_tokenizer}
    if args.byte_fallback:
        tok = ByteTokenizer()
    else:
        tok = _loaders[args.tokenizer](args.model_id)
    dtype = packing_dtype_for(tok.vocab_size)   # uint16 (POC) / uint32 (Qwen3)
    # Input is either a one-doc-per-line text file or corpus Parquet shards (dir/.parquet).
    with _open_texts(args.inp) as texts:
        stats = {"n_bytes": 0}
        stream = _capped(tokenize_texts(texts, tok, stats=stats), args.max_tokens)
        if args.out.suffix == ".bin":
            # Stream straight into the packed format (chunked, bounded memory) — this
            # folds the `pack` stage in for the scale run and writes the .meta.json
            # sidecar, so `split` can consume the output directly.
            from .pack import pack_ids, set_packed_n_bytes

            # n_bytes can't be passed as a pack_ids(..., n_bytes=...) kwarg here: `stats`
            # is only fully populated once pack_ids's internal loop has drained `stream`
            # (a lazy generator), which happens *after* call-time argument evaluation.
            # Patch it into the sidecar once pack_ids returns instead (#192).
            n = pack_ids(stream, args.out, dtype=dtype)
            set_packed_n_bytes(args.out, stats["n_bytes"])
            print(f"tokenized+packed {n} ids ({dtype.name}, vocab {tok.vocab_size}, "
                  f"{stats['n_bytes']} bytes) -> {args.out}")
        else:
            import numpy as np

            ids = np.fromiter(stream, dtype=dtype)
            np.save(args.out, ids)
            print(f"tokenized {ids.size} ids ({dtype.name}, vocab {tok.vocab_size}) -> {args.out}")


if __name__ == "__main__":
    main()
