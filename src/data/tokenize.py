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
`swift/` `gorgon-tokenize` toolchain (own format, cross-platform), which emits the same
`shard.py` `.bin`/`.bounds`/`manifest.json` shards this pipeline's training loop reads.
It is no longer loadable here; the Python `code` path was retired with the Swift port.

A byte-level fallback tokenizer is provided ONLY for offline pipeline testing; it is not
vocab-compatible with any real tokenizer and must not be used for a real run.
"""

from __future__ import annotations

import argparse
import contextlib
import tempfile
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

#: M12 49,152-vocab code+prose byte-level BPE tokenizer (#469/#543, packs as uint16).
M12_VOCAB_SIZE = 49152
M12_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<mask|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)
M12_TOKENIZER_CANDIDATES = (
    Path("data/tokenizer/tokenizer.json"),
    Path("configs/tokenizer/tokenizer.json"),
    Path("data/tokenizer/vocab-49152.json"),
    Path("configs/tokenizer/vocab-49152.json"),
    Path.home() / "gorgon-data" / "vocab-sweep-251-half" / "tok" / "vocab-49152.json",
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


def _resolve_tokenizer_json_path(path: str | Path) -> Path:
    """Resolve either a `tokenizer.json` file or a directory containing `tokenizer.json`."""
    p = Path(path)
    if p.is_dir():
        cand = p / "tokenizer.json"
        if cand.exists():
            return cand
    return p


def inspect_tokenizer_vocab_size(path: str | Path) -> int:
    """Return the vocabulary size of a HuggingFace `tokenizer.json` (or legacy vocab JSON)
    using stdlib JSON only (no hardware/ML imports)."""
    import json

    tok_file = _resolve_tokenizer_json_path(path)
    if not tok_file.exists():
        raise FileNotFoundError(f"tokenizer file not found: {tok_file}")
    try:
        raw = json.loads(tok_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse tokenizer JSON {tok_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"tokenizer JSON {tok_file} must be a JSON object")

    model = raw.get("model")
    if isinstance(model, dict) and isinstance(model.get("vocab"), dict):
        vocab = model["vocab"]
        ids = {int(v) for v in vocab.values() if isinstance(v, int)}
        for entry in raw.get("added_tokens") or ():
            if isinstance(entry, dict) and isinstance(entry.get("id"), int):
                ids.add(int(entry["id"]))
        return len(ids)

    vocab_map = raw.get("vocab")
    if isinstance(vocab_map, dict):
        return len(vocab_map)

    if isinstance(raw.get("special_tokens"), list) and isinstance(raw.get("merges"), list):
        return len(raw["special_tokens"]) + 256 + len(raw["merges"])

    return 0


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Canonical GPT-2 ByteLevel bijection from bytes 0..255 to printable Unicode chars."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_GPT2_B2U: dict[int, str] | None = None
_GPT2_U2B: dict[str, int] | None = None


def _get_gpt2_tables() -> tuple[dict[int, str], dict[str, int]]:
    global _GPT2_B2U, _GPT2_U2B
    if _GPT2_B2U is None or _GPT2_U2B is None:
        _GPT2_B2U = _gpt2_bytes_to_unicode()
        _GPT2_U2B = {v: k for k, v in _GPT2_B2U.items()}
    return _GPT2_B2U, _GPT2_U2B


def _pretokenize_option_a(text: str, digit_group: int = 1) -> List[str]:
    """Pure-Python Option A non-lookahead pretokenizer matching `gorgon-tok` (`#543`)."""
    if digit_group <= 0:
        raise ValueError(f"digit_group must be positive, got {digit_group}")
    import unicodedata

    def _is_letter_or_mark(c: str) -> bool:
        o = ord(c)
        if o < 128:
            return (65 <= o <= 90) or (97 <= o <= 122)
        cat = unicodedata.category(c)
        return cat[0] in ("L", "M")

    def _is_digit(c: str) -> bool:
        o = ord(c)
        if o < 128:
            return 48 <= o <= 57
        return unicodedata.category(c)[0] == "N"

    def _is_ws(c: str) -> bool:
        return c.isspace()

    def _is_nl(c: str) -> bool:
        return c in ("\n", "\r")

    def _is_other(c: str) -> bool:
        return not _is_ws(c) and not _is_letter_or_mark(c) and not _is_digit(c)

    n = len(text)
    i = 0
    out: List[str] = []
    while i < n:
        start = i
        c0 = text[i]
        has_space = 1 if c0 == " " else 0
        j = i + has_space

        if j < n and _is_letter_or_mark(text[j]):
            i = j
            while i < n and _is_letter_or_mark(text[i]):
                i += 1
            out.append(text[start:i])
            continue
        if _is_digit(c0):
            cnt = 0
            while i < n and _is_digit(text[i]) and cnt < digit_group:
                i += 1
                cnt += 1
            out.append(text[start:i])
            continue
        if j < n and _is_other(text[j]):
            i = j
            while i < n and _is_other(text[i]):
                i += 1
            out.append(text[start:i])
            continue
        if _is_nl(c0):
            i += 1
            out.append(text[start:i])
            continue
        while i < n and _is_ws(text[i]) and not _is_nl(text[i]):
            i += 1
        out.append(text[start:i])
    return out


class M12Tokenizer:
    """Portable wrapper for the M12 49,152-vocab HuggingFace `tokenizer.json` (#469/#543).

    Uses HuggingFace `tokenizers.Tokenizer.from_file` when installed (identical Rust core
    to `gorgon-tok`), and falls back to an exact pure-Python GPT-2 ByteLevel BPE engine
    reading the same HF `tokenizer.json` when the optional `tokenizers` wheel is absent.
    """

    def __init__(
        self,
        *,
        vocab_path: str | Path | None = None,
        vocab_size: int = M12_VOCAB_SIZE,
        eos_token_id: int = 0,
        _hf_tok=None,
    ):
        self.vocab_path = _resolve_tokenizer_json_path(vocab_path) if vocab_path is not None else None
        self.name_or_path = str(self.vocab_path) if self.vocab_path is not None else "m12-49152"
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)
        self._hf_tok = _hf_tok
        self._special_tokens: dict[str, int] = {}
        self._id_to_special: dict[int, str] = {}
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._merge_ranks: dict[tuple[str, str], int] = {}
        self._digit_group: int = 1
        self._is_bytelevel_bpe: bool = False
        eos_from_config = False

        if self.vocab_path is not None and self.vocab_path.exists():
            import json
            raw = json.loads(self.vocab_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for entry in raw.get("added_tokens") or ():
                    if isinstance(entry, dict) and isinstance(entry.get("content"), str) and isinstance(entry.get("id"), int):
                        tok_str = entry["content"]
                        tid = int(entry["id"])
                        self._special_tokens[tok_str] = tid
                        self._id_to_special[tid] = tok_str

                model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
                hf_vocab = model.get("vocab")
                flat_vocab = raw.get("vocab")
                vocab_map = hf_vocab or flat_vocab
                if isinstance(vocab_map, dict) and vocab_map:
                    self._vocab = {str(k): int(v) for k, v in vocab_map.items() if isinstance(v, int)}
                    self._id_to_token = {v: k for k, v in self._vocab.items()}
                    if isinstance(hf_vocab, dict) and hf_vocab:
                        all_ids = set(self._vocab.values()) | set(self._id_to_special.keys())
                        self.vocab_size = max(len(all_ids), max(all_ids) + 1) if all_ids else 0
                    else:
                        all_ids = set(self._vocab.values()) | set(self._id_to_special.keys())
                        max_id = max(all_ids)
                        self.vocab_size = max(self.vocab_size, max_id + 1)
                    for tok_str in M12_SPECIAL_TOKENS:
                        if tok_str in self._vocab and tok_str not in self._special_tokens:
                            tid = self._vocab[tok_str]
                            self._special_tokens[tok_str] = tid
                            self._id_to_special[tid] = tok_str

                merges = model.get("merges")
                if isinstance(merges, list) and self._vocab:
                    self._is_bytelevel_bpe = True
                    for rank, pair in enumerate(merges):
                        if isinstance(pair, str):
                            parts = pair.split(" ")
                            if len(parts) == 2:
                                self._merge_ranks[(parts[0], parts[1])] = rank
                        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
                            self._merge_ranks[(str(pair[0]), str(pair[1]))] = rank

                # Infer digit_group from Split regex if customized.
                pre = raw.get("pre_tokenizer")
                if isinstance(pre, dict):
                    for item in pre.get("pretokenizers") or ():
                        if isinstance(item, dict) and item.get("type") == "Split":
                            pat = (item.get("pattern") or {}).get("Regex", "")
                            marker = r"\p{N}{1,"
                            idx = pat.find(marker)
                            if idx != -1:
                                end = pat.find("}", idx + len(marker))
                                if end != -1:
                                    try:
                                        self._digit_group = max(1, int(pat[idx + len(marker):end]))
                                    except ValueError:
                                        pass

                # Read companion tokenizer_config.json for eos_token when present.
                cfg_path = self.vocab_path.parent / "tokenizer_config.json"
                if cfg_path.exists():
                    try:
                        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                        eos_name = cfg.get("eos_token")
                        if isinstance(eos_name, str):
                            if eos_name in self._special_tokens:
                                self.eos_token_id = self._special_tokens[eos_name]
                                eos_from_config = True
                            elif eos_name in self._vocab:
                                self.eos_token_id = self._vocab[eos_name]
                                eos_from_config = True
                    except Exception:
                        pass

        if self._hf_tok is not None:
            hf_size = int(self._hf_tok.get_vocab_size())
            self.vocab_size = max(self.vocab_size, hf_size) if self._vocab else hf_size
            for tok_str in M12_SPECIAL_TOKENS:
                tid = self._hf_tok.token_to_id(tok_str)
                if tid is not None:
                    self._special_tokens[tok_str] = int(tid)
                    self._id_to_special[int(tid)] = tok_str

        if not eos_from_config:
            if "<|im_end|>" in self._special_tokens:
                self.eos_token_id = self._special_tokens["<|im_end|>"]
            elif "<|endoftext|>" in self._special_tokens:
                self.eos_token_id = self._special_tokens["<|endoftext|>"]

        if self.vocab_size > M12_VOCAB_SIZE:
            raise ValueError(
                f"M12 tokenizer vocab_size {self.vocab_size} exceeds uint16 M12 ceiling {M12_VOCAB_SIZE}"
            )

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def __len__(self) -> int:
        return self.vocab_size

    def _bpe_encode_pretoken(self, pretoken: str) -> List[int]:
        b2u, _ = _get_gpt2_tables()
        word = [b2u[b] for b in pretoken.encode("utf-8")]
        if not word:
            return []
        ranks = self._merge_ranks
        while len(word) >= 2:
            best_rank = None
            best_pos = -1
            for idx in range(len(word) - 1):
                r = ranks.get((word[idx], word[idx + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = idx
            if best_pos < 0:
                break
            merged = word[best_pos] + word[best_pos + 1]
            word[best_pos:best_pos + 2] = [merged]
        return [self._vocab[t] for t in word if t in self._vocab]

    def _encode_segment(self, segment: str) -> List[int]:
        if not segment:
            return []
        if self._is_bytelevel_bpe:
            out: List[int] = []
            for pt in _pretokenize_option_a(segment, self._digit_group):
                out.extend(self._bpe_encode_pretoken(pt))
            return out
        return list(segment.encode("utf-8"))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text, add_special_tokens=add_special_tokens).ids)
        if not self._special_tokens:
            return self._encode_segment(text)
        out: List[int] = []
        i = 0
        seg_start = 0
        n = len(text)
        ordered = sorted(self._special_tokens.items(), key=lambda kv: (-len(kv[0]), kv[1]))
        while i < n:
            matched = False
            for tok_str, tid in ordered:
                if text.startswith(tok_str, i):
                    if seg_start < i:
                        out.extend(self._encode_segment(text[seg_start:i]))
                    out.append(tid)
                    i += len(tok_str)
                    seg_start = i
                    matched = True
                    break
            if not matched:
                i += 1
        if seg_start < n:
            out.extend(self._encode_segment(text[seg_start:n]))
        return out

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        id_list = [int(i) for i in ids]
        if not id_list:
            return ""
        if self._hf_tok is not None:
            valid = [i for i in id_list if 0 <= i < self.vocab_size]
            return self._hf_tok.decode(valid, skip_special_tokens=skip_special_tokens)
        if self._is_bytelevel_bpe:
            _, u2b = _get_gpt2_tables()
            chunks: List[str] = []
            byte_buf = bytearray()
            for tid in id_list:
                if tid in self._id_to_special:
                    if byte_buf:
                        chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
                        byte_buf.clear()
                    if not skip_special_tokens:
                        chunks.append(self._id_to_special[tid])
                    continue
                tok = self._id_to_token.get(tid)
                if tok is None:
                    continue
                for ch in tok:
                    b = u2b.get(ch)
                    if b is not None:
                        byte_buf.append(b)
            if byte_buf:
                chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
            return "".join(chunks)
        chunks = []
        byte_buf = bytearray()
        for tid in id_list:
            if tid in self._id_to_special:
                if byte_buf:
                    chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    chunks.append(self._id_to_special[tid])
            else:
                byte_buf.append(tid & 0xFF)
        if byte_buf:
            chunks.append(bytes(byte_buf).decode("utf-8", "replace"))
        return "".join(chunks)


def _load_local_m12_tokenizer(chosen: Path, *, source_label: str | None = None) -> M12Tokenizer:
    """Load an `M12Tokenizer` from an already-materialized local `tokenizer.json` path."""
    import json

    label = source_label or str(chosen)
    try:
        raw_meta = json.loads(chosen.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid HF tokenizer {label}: {exc}") from exc
    if not isinstance(raw_meta, dict):
        raise ValueError(f"invalid HF tokenizer {label}: expected JSON object")
    is_hf_schema = "model" in raw_meta or "version" in raw_meta

    hf_tok = None
    if is_hf_schema:
        try:
            from tokenizers import Tokenizer as _HFTokenizer  # optional fast backend
        except ImportError:
            _HFTokenizer = None
        if _HFTokenizer is not None:
            try:
                loaded = _HFTokenizer.from_file(str(chosen))
            except Exception as exc:
                raise ValueError(f"invalid HF tokenizer {label}: {exc}") from exc
            if loaded.get_vocab_size() > M12_VOCAB_SIZE:
                raise ValueError(
                    f"M12 tokenizer {label} vocab_size {loaded.get_vocab_size()} exceeds uint16 M12 ceiling {M12_VOCAB_SIZE}"
                )
            hf_tok = loaded
        else:
            model = raw_meta.get("model")
            vocab = model.get("vocab") if isinstance(model, dict) else None
            if (
                not isinstance(model, dict)
                or not isinstance(vocab, dict)
                or not vocab
                or not all(
                    isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for k, v in vocab.items()
                )
            ):
                raise ValueError(
                    f"invalid HF tokenizer {label}: missing valid non-empty model.vocab"
                )
    else:
        flat_vocab = raw_meta.get("vocab")
        if (
            not isinstance(flat_vocab, dict)
            or not flat_vocab
            or not all(
                isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for k, v in flat_vocab.items()
            )
        ):
            raise ValueError(
                f"invalid HF tokenizer {label}: missing valid non-empty vocab"
            )
    tok = M12Tokenizer(
        vocab_path=chosen,
        vocab_size=hf_tok.get_vocab_size() if hf_tok is not None else M12_VOCAB_SIZE,
        _hf_tok=hf_tok,
    )
    if tok._hf_tok is None and tok._is_bytelevel_bpe:
        _get_gpt2_tables()
    return tok


def load_m12_tokenizer(model_id: str | Path | None = None) -> M12Tokenizer:
    """Load the M12 49,152-vocab HuggingFace `tokenizer.json` from a local file/directory,
    remote fsspec/R2 URI (`s3://`, `memory://`, `file://`), or default search location (#469/#543/#571)."""
    if isinstance(model_id, str) and "://" in model_id:
        from .r2_sync import _fs_for

        fs, remote = _fs_for(model_id)
        remote_clean = remote.rstrip("/")
        is_dir = False
        try:
            is_dir = bool(fs.isdir(remote_clean))
        except Exception:
            is_dir = False
        if is_dir or (not remote_clean.endswith(".json") and fs.exists(f"{remote_clean}/tokenizer.json")):
            remote_tok = f"{remote_clean}/tokenizer.json"
            remote_dir = remote_clean
        else:
            remote_tok = remote_clean
            remote_dir = remote_clean.rsplit("/", 1)[0] if "/" in remote_clean else ""
        remote_tok_is_dir = False
        try:
            remote_tok_is_dir = bool(fs.isdir(remote_tok))
        except Exception:
            remote_tok_is_dir = False
        if not fs.exists(remote_tok) or remote_tok_is_dir:
            raise FileNotFoundError(f"M12 tokenizer file not found: {model_id}")

        with tempfile.TemporaryDirectory(prefix="gorgon-m12-tok-") as tmp_dir:
            local_dir = Path(tmp_dir)
            local_tok = local_dir / "tokenizer.json"
            fs.get_file(remote_tok, str(local_tok))
            if remote_dir:
                remote_cfg = f"{remote_dir}/tokenizer_config.json"
                if fs.exists(remote_cfg):
                    fs.get_file(remote_cfg, str(local_dir / "tokenizer_config.json"))
            tok = _load_local_m12_tokenizer(local_tok, source_label=model_id)
            tok.vocab_path = None
            tok.name_or_path = model_id
            return tok

    candidates = (_resolve_tokenizer_json_path(model_id),) if model_id else M12_TOKENIZER_CANDIDATES
    chosen: Path | None = None
    for cand in candidates:
        resolved = _resolve_tokenizer_json_path(cand)
        if resolved.exists():
            chosen = resolved
            break
    if chosen is None:
        if model_id is not None:
            raise FileNotFoundError(f"M12 tokenizer file not found: {model_id}")
        raise FileNotFoundError(
            f"No M12 49,152-vocab tokenizer found in {[str(c) for c in candidates]}; "
            "pass --model-id / path to tokenizer.json"
        )
    return _load_local_m12_tokenizer(chosen)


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
                    "(The code tokenizer #191 is now native Swift — see swift/gorgon-tokenize.)")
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
