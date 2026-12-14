"""MVP 32k Scaled Multi-Turn Instruction & Repository Reasoning SFT orchestrator (#433).

Coordinates:
1. `MVPSFTPlan`: validates MVP SFT plans targeting `config/code-large-v2.yaml` at 32k context
   (`seq_len=32768`, `rope_base=1_000_000.0`, `init_checkpoint=runs/mvp-pretrain/weights.safetensors`)
   and emits exact reproducible `scripts/sft.py --seq-len 32768 --rope-base 1000000.0` launch
   commands without duplicating SFT trainers or YAML config files.
2. `build_held_out_dialogue_battery()` & `evaluate_chatml_and_tool_battery()`:
   deterministic 1,000-dialogue held-out acceptance battery spanning code refactoring, test
   synthesis, multi-file architecture Q&A, tool-calling/abstention, and direct/FIM modes under
   `AdaptiveReasoningGate` (#362), enforcing:
   - 100% ChatML adherence (`chatml_adherence_rate == 1.0`)
   - 100% tool-calling schema adherence (`tool_schema_adherence_rate == 1.0`)
   - 100% balanced `<think>...</think>` reasoning activation (`reasoning_activation_rate == 1.0`)
   - Zero `<think>`/`</think>` leakage on direct/FIM prompts (`direct_think_leakage_count == 0`)
3. `build_multifile_context_probes()` & `evaluate_multifile_context_retention()`:
   multi-file repository context retention probes scaling up to `32,768` tokens across beginning,
   middle, and end files verifying cross-file symbol/fact recall and ChatML compliance.
4. `MVPSFTStubModel`: deterministic portable NumPy stub with fault-injection toggles for hermetic
   offline CI verification.

ABOVE THE SEAM — strictly portable (pure Python + numpy + stdlib; zero `mlx`/`torch`/`bitsandbytes`
and zero `src.lsp` imports).
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import chat_template
from ..data.chat_template import (
    CHAT_EOS,
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    IM_END,
    IM_START,
    MODE_DIRECT,
    MODE_REASONING,
    SYSTEM_PROMPT_DIRECT,
    SYSTEM_PROMPT_REASONING,
    THINK_END,
    THINK_START,
    _encode,
)
from ..data.dual_mode_sft import (
    MODE_DIRECT_CHAT,
    MODE_DIRECT_FIM,
    MODE_REASONING_CHAT,
    VALID_DUAL_MODES,
    validate_chatml_text,
    validate_reasoning_trace,
    validate_tool_calls_in_turn,
)
from ..data.sft_corpus import AUTO, FORMS, GENERIC, PACKED_FORMS, TEMPLATE
from ..data.tool_sources import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from ..model.blocks import MambaConfig, load_config
from ..serve.generate import generate, resolve_chat_eos_id
from ..serve.sampling import sample
from ..serve.sessions import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MVP_CONFIG = REPO_ROOT / "config" / "code-large-v2.yaml"
DEFAULT_MVP_SEQ_LEN = 32768
DEFAULT_MVP_ROPE_BASE = 1_000_000.0
DEFAULT_CONTEXT_TIERS: Tuple[int, ...] = (4096, 8192, 16384, 32768)

_BATTERY_TOOLS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "read_file",
        "description": "Read a repository file by relative path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to file"},
                "start_line": {"type": "integer", "description": "Optional 1-based start line"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search workspace files for a symbol or literal string.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Search pattern"},
                "path": {"type": "string", "description": "Optional directory scope"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_tests",
        "description": "Execute a targeted unit test suite.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Test file or filter expression"},
            },
            "required": ["target"],
        },
    },
)

_FACT_ALPHA_RE = re.compile(r'ALPHA_TOKEN_KEY\s*=\s*"([^"]+)"')
_FACT_MIDDLE_RE = re.compile(r'MIDDLE_ROUTE_KEY\s*=\s*"([^"]+)"')
_FACT_OMEGA_RE = re.compile(r'OMEGA_SINK_KEY\s*=\s*"([^"]+)"')
_TOOL_TARGET_RE = re.compile(r"`([^`]+)`")


def _resolve_config_path(path: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


def _resolve_single_token_id(tokenizer: Any, token_str: str) -> Optional[int]:
    """Return the integer token ID if `token_str` maps to a single token, else None."""
    if tokenizer is None:
        return None
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if hasattr(inner, "convert_tokens_to_ids"):
        try:
            tid = inner.convert_tokens_to_ids(token_str)
            unk = getattr(inner, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        except Exception:
            pass
    try:
        ids = _encode(tokenizer, token_str)
        if len(ids) == 1:
            return int(ids[0])
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# 1. MVP SFT Launch Plan (Single SFT Driver @ 32k Context)
# --------------------------------------------------------------------------- #

def apply_sft_config_overrides(
    cfg: MambaConfig,
    *,
    seq_len: Optional[int] = None,
    rope_base: Optional[float] = None,
    max_len: Optional[int] = None,
) -> MambaConfig:
    """Apply optional CLI `--seq-len` / `--rope-base` overrides to a loaded `MambaConfig`.

    Allows scaling a base YAML config (e.g. `config/code-large-v2.yaml` at 2k / RoPE 10k) to
    Stage 2 32k long-context SFT (`seq_len=32768`, `rope_base=1_000_000.0`) without duplicating
    YAML files or trainers. Fails fast on non-positive/non-finite overrides or `--max-len`
    exceeding the effective `seq_len`.
    """
    updates: Dict[str, Any] = {}
    if seq_len is not None:
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
            raise ValueError(f"--seq-len must be a positive integer, got {seq_len!r}")
        updates["seq_len"] = seq_len
    if rope_base is not None:
        if (
            isinstance(rope_base, bool)
            or not isinstance(rope_base, (int, float))
            or not math.isfinite(float(rope_base))
            or float(rope_base) <= 0.0
        ):
            raise ValueError(f"--rope-base must be a positive finite float, got {rope_base!r}")
        updates["rope_base"] = float(rope_base)
    eff_cfg = dataclasses.replace(cfg, **updates) if updates else cfg
    if max_len is not None:
        if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 0:
            raise ValueError(f"--max-len must be a non-negative integer, got {max_len!r}")
        if seq_len is not None and max_len > eff_cfg.seq_len:
            raise ValueError(
                f"--max-len ({max_len}) exceeds explicit --seq-len ({eff_cfg.seq_len})"
            )
    return eff_cfg


@dataclass
class MVPSFTPlan:
    """Validated launch plan for MVP 32k scaled SFT via `scripts/sft.py` (#433)."""

    config_path: Path = Path("config/code-large-v2.yaml")
    init_checkpoint: Path = Path("runs/mvp-pretrain/weights.safetensors")
    data_dir: Path = Path("data/shared/sft/tokenized/m12-32k")
    out_dir: Path = Path("runs/mvp_sft_scaled_reasoning")
    corpus_forms: Tuple[str, ...] = ("dual_mode",)
    seq_len: int = DEFAULT_MVP_SEQ_LEN
    rope_base: float = DEFAULT_MVP_ROPE_BASE
    epochs: int = 2
    batch_size: int = 2
    grad_accum: int = 16
    base_lr: float = 1.5e-5
    grad_clip: float = 1.0
    val_frac: float = 0.05
    seed: int = 42
    max_len: Optional[int] = None
    max_reasoning_tokens: int = 1024
    max_fim_latency_ms: float = 1000.0
    backend: str = "auto"
    allow_short_context: bool = False

    def validate(self) -> MambaConfig:
        """Validate MVP SFT plan, apply 32k overrides, and return effective `MambaConfig`."""
        cfg_path = _resolve_config_path(Path(self.config_path))
        if not cfg_path.exists():
            raise ValueError(f"config_path does not exist: {self.config_path}")
        cfg = load_config(str(cfg_path))

        if isinstance(self.seq_len, bool) or not isinstance(self.seq_len, int) or self.seq_len <= 0:
            raise ValueError(f"seq_len must be a positive integer, got {self.seq_len!r}")
        if not self.allow_short_context and self.seq_len < DEFAULT_MVP_SEQ_LEN:
            raise ValueError(
                f"MVP SFT requires seq_len >= {DEFAULT_MVP_SEQ_LEN}, got {self.seq_len} "
                "(pass allow_short_context=True for short-context smoke tests)"
            )
        if (
            isinstance(self.rope_base, bool)
            or not isinstance(self.rope_base, (int, float))
            or not math.isfinite(float(self.rope_base))
            or float(self.rope_base) <= 0.0
        ):
            raise ValueError(f"rope_base must be a positive finite float, got {self.rope_base!r}")

        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if not math.isfinite(self.base_lr) or self.base_lr <= 0.0:
            raise ValueError(f"base_lr must be finite and > 0, got {self.base_lr}")
        if not math.isfinite(self.grad_clip) or self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be finite and > 0, got {self.grad_clip}")
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError(f"val_frac must be in (0, 1), got {self.val_frac}")
        if self.max_reasoning_tokens < 1:
            raise ValueError(
                f"max_reasoning_tokens must be >= 1, got {self.max_reasoning_tokens}"
            )
        if not math.isfinite(self.max_fim_latency_ms) or self.max_fim_latency_ms <= 0.0:
            raise ValueError(
                f"max_fim_latency_ms must be finite and > 0, got {self.max_fim_latency_ms}"
            )
        if self.backend not in ("auto", "mlx", "cuda"):
            raise ValueError(f"unsupported backend {self.backend!r}")

        eff_cfg = dataclasses.replace(
            cfg,
            seq_len=int(self.seq_len),
            rope_base=float(self.rope_base),
        )

        if self.max_len is not None:
            if self.max_len <= 0:
                raise ValueError(f"max_len must be positive when set, got {self.max_len}")
            if self.max_len > eff_cfg.seq_len:
                raise ValueError(
                    f"max_len ({self.max_len}) exceeds effective seq_len ({eff_cfg.seq_len})"
                )

        if not self.corpus_forms:
            raise ValueError("corpus_forms must be non-empty")
        valid_forms = set(FORMS) | {AUTO, GENERIC}
        for form in self.corpus_forms:
            if form in PACKED_FORMS:
                raise ValueError(
                    f"corpus form {form!r} is a pretraining-only packed artifact, not an SFT form"
                )
            if form not in valid_forms:
                raise ValueError(
                    f"unknown corpus form {form!r}; expected one of {sorted(valid_forms)}"
                )

        return eff_cfg

    def build_sft_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the exact deterministic `scripts/sft.py` invocation for this plan."""
        self.validate()
        cmd = [
            python_executable,
            "scripts/sft.py",
            "--config",
            str(self.config_path),
            "--seq-len",
            str(self.seq_len),
            "--rope-base",
            str(float(self.rope_base)),
            "--data",
            str(self.data_dir),
            "--corpus-form",
            *self.corpus_forms,
            "--init",
            str(self.init_checkpoint),
            "--out",
            str(self.out_dir),
            "--backend",
            self.backend,
            "--epochs",
            str(self.epochs),
            "--batch-size",
            str(self.batch_size),
            "--grad-accum",
            str(self.grad_accum),
            "--base-lr",
            str(self.base_lr),
            "--grad-clip",
            str(self.grad_clip),
            "--val-frac",
            str(self.val_frac),
            "--seed",
            str(self.seed),
        ]
        if self.max_len is not None:
            cmd.extend(["--max-len", str(self.max_len)])
        return cmd

    def to_dict(self) -> Dict[str, Any]:
        cfg = self.validate()
        return {
            "config_path": str(self.config_path),
            "init_checkpoint": str(self.init_checkpoint),
            "data_dir": str(self.data_dir),
            "out_dir": str(self.out_dir),
            "corpus_forms": list(self.corpus_forms),
            "template": TEMPLATE,
            "chat_eos": CHAT_EOS,
            "seq_len": self.seq_len,
            "rope_base": float(self.rope_base),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "grad_accum": self.grad_accum,
            "base_lr": self.base_lr,
            "grad_clip": self.grad_clip,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "max_len": self.max_len if self.max_len is not None else cfg.seq_len,
            "max_reasoning_tokens": self.max_reasoning_tokens,
            "max_fim_latency_ms": self.max_fim_latency_ms,
            "backend": self.backend,
            "allow_short_context": self.allow_short_context,
            "model": {
                "block_mode": cfg.block_mode,
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_experts": cfg.n_experts,
                "top_k": cfg.top_k,
                "n_shared_experts": cfg.n_shared_experts,
                "use_engram": cfg.use_engram,
                "moe_balance_rate": cfg.moe_balance_rate,
                "seq_len": cfg.seq_len,
                "rope_base": cfg.rope_base,
                "vocab_size": cfg.vocab_size,
            },
            "command": self.build_sft_command(),
        }


# --------------------------------------------------------------------------- #
# 2. 1,000-Dialogue Held-Out Battery (ChatML + Tool Schema + Dual-Mode Gate)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class HeldOutDialogueCase:
    """One deterministic held-out dialogue in the #433 1,000-dialogue evaluation battery."""

    id: str
    category: str
    mode: str
    language: str
    prompt: str = ""
    messages: Tuple[Dict[str, str], ...] = ()
    declared_tools: Tuple[Dict[str, Any], ...] = ()
    expect_tool_call: bool = False
    description: str = ""


def build_held_out_dialogue_battery(
    n_dialogues: int = 1000,
    *,
    seed: int = 42,
) -> List[HeldOutDialogueCase]:
    """Deterministically build `n_dialogues` (default 1,000) held-out evaluation dialogues.

    Balanced across 5 categories:
      1. `refactoring` (multi-turn `reasoning`, Py/TS/Rust/Go)
      2. `test_synthesis` (multi-turn `reasoning`, pytest/vitest/cargo/go test)
      3. `architecture_qa` (multi-file `reasoning`)
      4. `tool_calling` (`reasoning` with `<tools>` — mix of active call, `<tool_response>` follow-up, and abstention)
      5. `direct_and_fim` (50% `direct_chat`, 50% `direct_fim` — zero `<think>` leakage)
    """
    if isinstance(n_dialogues, bool) or not isinstance(n_dialogues, int) or n_dialogues < 1:
        raise ValueError(f"n_dialogues must be >= 1, got {n_dialogues!r}")

    rng = random.Random(seed)
    langs = ("python", "typescript", "rust", "go")
    modules = ("cache", "router", "worker", "ledger", "parser", "index", "store", "queue")
    tools_json = json.dumps(list(_BATTERY_TOOLS))
    sys_with_tools = f"{SYSTEM_PROMPT_REASONING}\n{TOOLS_OPEN}\n{tools_json}\n{TOOLS_CLOSE}"

    categories = (
        "refactoring",
        "test_synthesis",
        "architecture_qa",
        "tool_calling",
        "direct_and_fim",
    )

    cases: List[HeldOutDialogueCase] = []
    for i in range(n_dialogues):
        cat = categories[i % len(categories)]
        lang = langs[(i // len(categories) + rng.randrange(len(langs))) % len(langs)]
        mod = modules[(i + rng.randrange(len(modules))) % len(modules)]
        tag = f"{mod}_{i:04d}"

        if cat == "refactoring":
            cases.append(
                HeldOutDialogueCase(
                    id=f"refactor_{i:04d}_{lang}",
                    category=cat,
                    mode=MODE_REASONING_CHAT,
                    language=lang,
                    messages=(
                        {"role": "system", "content": SYSTEM_PROMPT_REASONING},
                        {
                            "role": "user",
                            "content": f"Fix mutable state aliasing in `{tag}` ({lang}) and validate bounds.",
                        },
                        {
                            "role": "assistant",
                            "content": (
                                f"{THINK_START}\nCopy input state and guard empty bounds in {tag}.\n{THINK_END}\n"
                                f"Refactored `{tag}` with defensive copy."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Make `{tag}` return an immutable snapshot without mutating caller data.",
                        },
                    ),
                    description=f"Multi-turn {lang} refactoring for {tag}",
                )
            )

        elif cat == "test_synthesis":
            cases.append(
                HeldOutDialogueCase(
                    id=f"testsyn_{i:04d}_{lang}",
                    category=cat,
                    mode=MODE_REASONING_CHAT,
                    language=lang,
                    messages=(
                        {"role": "system", "content": SYSTEM_PROMPT_REASONING},
                        {
                            "role": "user",
                            "content": (
                                f"Synthesize boundary unit tests for `{tag}_validate(limit)` in {lang} "
                                "covering zero, negative, and max-cap inputs."
                            ),
                        },
                    ),
                    description=f"{lang} unit test synthesis for {tag}",
                )
            )

        elif cat == "architecture_qa":
            cases.append(
                HeldOutDialogueCase(
                    id=f"archqa_{i:04d}_{lang}",
                    category=cat,
                    mode=MODE_REASONING_CHAT,
                    language=lang,
                    messages=(
                        {"role": "system", "content": SYSTEM_PROMPT_REASONING},
                        {
                            "role": "user",
                            "content": (
                                f"# --- file: pkg/{tag}_api.py ---\n"
                                f"API_VERSION = {i + 1}\n"
                                f"# --- file: pkg/{tag}_store.py ---\n"
                                f"from .{tag}_api import API_VERSION\n"
                                f"Explain how `{tag}_store` stays decoupled from hardware backends."
                            ),
                        },
                    ),
                    description=f"Multi-file architecture Q&A for {tag}",
                )
            )

        elif cat == "tool_calling":
            sub_kind = (i // len(categories)) % 3
            if sub_kind == 0:
                # Active tool call expected
                cases.append(
                    HeldOutDialogueCase(
                        id=f"toolcall_{i:04d}_{lang}",
                        category=cat,
                        mode=MODE_REASONING_CHAT,
                        language=lang,
                        messages=(
                            {"role": "system", "content": sys_with_tools},
                            {
                                "role": "user",
                                "content": f"Search workspace `src/{mod}` for symbol `{tag}_limit` using a tool.",
                            },
                        ),
                        declared_tools=_BATTERY_TOOLS,
                        expect_tool_call=True,
                        description=f"Tool-calling grep_search for {tag}",
                    )
                )
            elif sub_kind == 1:
                # Multi-turn tool_response follow-up (final answer, no extra call required)
                cases.append(
                    HeldOutDialogueCase(
                        id=f"toolfollowup_{i:04d}_{lang}",
                        category=cat,
                        mode=MODE_REASONING_CHAT,
                        language=lang,
                        messages=(
                            {"role": "system", "content": sys_with_tools},
                            {
                                "role": "user",
                                "content": f"Inspect `src/{tag}.py` to find `TIMEOUT_S`.",
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    f"{THINK_START}\nRead `src/{tag}.py` via read_file.\n{THINK_END}\n"
                                    f"{TOOL_CALL_OPEN}"
                                    + json.dumps({"name": "read_file", "arguments": {"path": f"src/{tag}.py"}})
                                    + f"{TOOL_CALL_CLOSE}"
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"{TOOL_RESPONSE_OPEN}"
                                    + json.dumps({"content": f"TIMEOUT_S = {10 + (i % 50)}"})
                                    + f"{TOOL_RESPONSE_CLOSE}"
                                ),
                            },
                        ),
                        declared_tools=_BATTERY_TOOLS,
                        expect_tool_call=False,
                        description=f"Multi-turn tool_response follow-up for {tag}",
                    )
                )
            else:
                # Tool abstention: pure conceptual question with tools declared
                cases.append(
                    HeldOutDialogueCase(
                        id=f"toolabstain_{i:04d}_{lang}",
                        category=cat,
                        mode=MODE_REASONING_CHAT,
                        language=lang,
                        messages=(
                            {"role": "system", "content": sys_with_tools},
                            {
                                "role": "user",
                                "content": (
                                    f"Conceptually, why does `{tag}` drop over-length SFT rows "
                                    "instead of truncating them? No workspace tools needed."
                                ),
                            },
                        ),
                        declared_tools=_BATTERY_TOOLS,
                        expect_tool_call=False,
                        description=f"Tool abstention dialogue for {tag}",
                    )
                )

        else:
            # direct_and_fim: alternating direct_chat and direct_fim
            is_fim = ((i // len(categories)) % 2) == 1
            if is_fim:
                cases.append(
                    HeldOutDialogueCase(
                        id=f"directfim_{i:04d}_{lang}",
                        category=cat,
                        mode=MODE_DIRECT_FIM,
                        language=lang,
                        prompt=(
                            f"{FIM_PREFIX}def {tag}(x: int) -> int:\n    "
                            f"{FIM_SUFFIX}\n{FIM_MIDDLE}"
                        ),
                        description=f"Direct FIM completion for {tag}",
                    )
                )
            else:
                cases.append(
                    HeldOutDialogueCase(
                        id=f"directchat_{i:04d}_{lang}",
                        category=cat,
                        mode=MODE_DIRECT_CHAT,
                        language=lang,
                        messages=(
                            {"role": "system", "content": SYSTEM_PROMPT_DIRECT},
                            {
                                "role": "user",
                                "content": f"Write a one-line {lang} helper `{tag}(n)` returning `n + 1`.",
                            },
                        ),
                        description=f"Direct chat codegen for {tag}",
                    )
                )

    return cases


def evaluate_chatml_and_tool_battery(
    model: Any,
    tokenizer: Any,
    *,
    battery: Optional[Sequence[HeldOutDialogueCase]] = None,
    n_dialogues: int = 1000,
    seed: int = 42,
    max_new_tokens: int = 256,
    max_reasoning_tokens: int = 1024,
    max_fim_latency_ms: float = 1000.0,
    temperature: float = 0.0,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
) -> Dict[str, Any]:
    """Evaluate 1,000 held-out dialogues under `AdaptiveReasoningGate` (#362) for #433.

    Enforces:
      - `chatml_adherence_rate == 1.0`
      - `tool_schema_adherence_rate == 1.0`
      - `reasoning_activation_rate == 1.0`
      - `direct_think_leakage_count == 0`
      - `fim_p95_latency_ms <= max_fim_latency_ms` (when FIM cases are present)
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if max_reasoning_tokens < 1:
        raise ValueError(f"max_reasoning_tokens must be >= 1, got {max_reasoning_tokens}")
    if not math.isfinite(max_fim_latency_ms) or max_fim_latency_ms <= 0.0:
        raise ValueError(f"max_fim_latency_ms must be > 0.0, got {max_fim_latency_ms}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    cases = (
        list(battery)
        if battery is not None
        else build_held_out_dialogue_battery(n_dialogues=n_dialogues, seed=seed)
    )
    if not cases:
        raise ValueError("held-out dialogue battery must be non-empty")

    fim_prefix_id = _resolve_single_token_id(tokenizer, FIM_PREFIX)
    think_token_id = _resolve_single_token_id(tokenizer, THINK_START)
    think_close_id = _resolve_single_token_id(tokenizer, THINK_END)
    im_end_id = resolve_chat_eos_id(tokenizer, CHAT_EOS)

    store = SessionStore(model)
    rng = np.random.default_rng(seed)
    sampler_fn = partial(sample, temperature=temperature, rng=rng)

    def _decode(ids: Sequence[int]) -> str:
        return tokenizer.decode([int(i) for i in ids])

    n_chatml_ok = 0
    tool_total = 0
    tool_ok = 0
    reasoning_total = 0
    reasoning_activated = 0
    direct_think_leakage_count = 0
    n_passed = 0
    fim_latencies_ms: List[float] = []
    category_breakdown: Dict[str, Dict[str, int]] = {}
    sample_failures: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases):
        if case.mode not in VALID_DUAL_MODES:
            raise ValueError(f"case {case.id!r} has invalid mode {case.mode!r}")

        cat_stats = category_breakdown.setdefault(case.category, {"total": 0, "passed": 0})
        cat_stats["total"] += 1

        if case.mode == MODE_DIRECT_FIM:
            prompt_text = case.prompt
            req_mode: Optional[str] = None
        elif case.mode == MODE_DIRECT_CHAT:
            prompt_text = chat_template.render(
                [dict(m) for m in case.messages],
                mode=MODE_DIRECT,
                add_generation_prompt=True,
            )
            req_mode = MODE_DIRECT
        else:
            prompt_text = chat_template.render(
                [dict(m) for m in case.messages],
                mode=MODE_REASONING,
                add_generation_prompt=True,
            )
            req_mode = None

        prompt_ids = _encode(tokenizer, prompt_text)
        sid = f"mvp_sft_battery_{idx}"
        store.create(sid)

        def _stop_on_chat_eos(gen_ids: List[int]) -> bool:
            if im_end_id is not None:
                return False
            return _decode(gen_ids).endswith(CHAT_EOS)

        t0 = time.perf_counter()
        try:
            gen_ids = generate(
                store,
                sid,
                prompt_ids,
                sampler=sampler_fn,
                to_numpy=to_numpy,
                max_new_tokens=max_new_tokens,
                eos_id=im_end_id,
                stop_fn=_stop_on_chat_eos if im_end_id is None else None,
                reasoning_mode=req_mode,
                fim_prefix_id=fim_prefix_id,
                think_token_id=think_token_id,
                think_close_id=think_close_id,
                max_reasoning_tokens=max_reasoning_tokens,
                adaptive_reasoning=True,
                decode_fn=_decode,
            )
        finally:
            store.remove(sid)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = _decode(gen_ids)
        completion_text = raw_text[: -len(CHAT_EOS)] if raw_text.endswith(CHAT_EOS) else raw_text
        terminated_on_eos = (
            raw_text.endswith(CHAT_EOS)
            if im_end_id is None
            else (len(gen_ids) < max_new_tokens or raw_text.endswith(CHAT_EOS))
        )

        violations: List[str] = []
        chatml_violations: List[str] = []
        if not completion_text.strip():
            violations.append("empty completion")
            chatml_violations.append("empty completion")

        if case.mode == MODE_DIRECT_FIM:
            fim_latencies_ms.append(latency_ms)
            leaked = (
                (think_token_id is not None and think_token_id in gen_ids)
                or (think_close_id is not None and think_close_id in gen_ids)
                or THINK_START in completion_text
                or THINK_END in completion_text
            )
            if leaked:
                direct_think_leakage_count += 1
                violations.append("direct_fim completion leaked <think> or </think>")
            if not terminated_on_eos:
                msg = f"FIM completion did not terminate cleanly on {CHAT_EOS}"
                violations.append(msg)
                chatml_violations.append(msg)
            if any(
                tok in completion_text
                for tok in (IM_START, IM_END, FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE)
            ):
                msg = "FIM completion echoed ChatML or FIM prompt framing"
                violations.append(msg)
                chatml_violations.append(msg)

        elif case.mode == MODE_DIRECT_CHAT:
            leaked = (
                (think_token_id is not None and think_token_id in gen_ids)
                or (think_close_id is not None and think_close_id in gen_ids)
                or THINK_START in completion_text
                or THINK_END in completion_text
            )
            if leaked:
                direct_think_leakage_count += 1
                violations.append("direct_chat completion leaked <think> or </think>")
            if not terminated_on_eos:
                msg = f"completion did not terminate cleanly on {CHAT_EOS}"
                violations.append(msg)
                chatml_violations.append(msg)
            full_chat = (
                f"{prompt_text}{completion_text.strip()}{CHAT_EOS}"
                if terminated_on_eos
                else f"{prompt_text}{completion_text.strip()}"
            )
            c_errs = validate_chatml_text(full_chat)
            chatml_violations.extend(c_errs)
            violations.extend(c_errs)

        elif case.mode == MODE_REASONING_CHAT:
            reasoning_total += 1
            if not terminated_on_eos:
                msg = f"completion did not terminate cleanly on {CHAT_EOS}"
                violations.append(msg)
                chatml_violations.append(msg)
            full_chat = (
                f"{prompt_text}{completion_text.strip()}{CHAT_EOS}"
                if terminated_on_eos
                else f"{prompt_text}{completion_text.strip()}"
            )
            c_errs = validate_chatml_text(full_chat)
            chatml_violations.extend(c_errs)
            violations.extend(c_errs)

            trace_errs = validate_reasoning_trace(completion_text)
            violations.extend(trace_errs)
            if not trace_errs:
                open_idx = completion_text.find(THINK_START)
                close_idx = completion_text.find(THINK_END)
                thought_body = completion_text[open_idx + len(THINK_START) : close_idx]
                if (
                    think_token_id is not None
                    and think_close_id is not None
                    and think_token_id in gen_ids
                    and think_close_id in gen_ids
                ):
                    n_reas_toks = gen_ids.index(think_close_id) - gen_ids.index(think_token_id) - 1
                else:
                    n_reas_toks = len(_encode(tokenizer, thought_body))
                if n_reas_toks > max_reasoning_tokens:
                    violations.append(
                        f"reasoning trace length {n_reas_toks} exceeds max_reasoning_tokens={max_reasoning_tokens}"
                    )
                else:
                    reasoning_activated += 1

        # Tool-calling schema validation whenever tools are declared or tool tags appear (any mode)
        if (
            case.declared_tools
            or TOOL_CALL_OPEN in completion_text
            or TOOL_CALL_CLOSE in completion_text
        ):
            tool_total += 1
            t_errs = validate_tool_calls_in_turn(completion_text, case.declared_tools)
            if case.expect_tool_call and TOOL_CALL_OPEN not in completion_text:
                t_errs.append("expected valid <tool_call> block for tool-calling prompt")
            if not t_errs:
                tool_ok += 1
            else:
                violations.extend(t_errs)

        if not chatml_violations:
            n_chatml_ok += 1

        if not violations:
            n_passed += 1
            cat_stats["passed"] += 1
        elif len(sample_failures) < 20:
            sample_failures.append(
                {
                    "id": case.id,
                    "category": case.category,
                    "mode": case.mode,
                    "language": case.language,
                    "violations": violations,
                }
            )

    total = len(cases)
    chatml_adherence_rate = n_chatml_ok / total if total > 0 else 0.0
    tool_schema_adherence_rate = tool_ok / tool_total if tool_total > 0 else 1.0
    reasoning_activation_rate = (
        reasoning_activated / reasoning_total if reasoning_total > 0 else 1.0
    )
    fim_p95_ms = float(np.percentile(fim_latencies_ms, 95)) if fim_latencies_ms else 0.0
    fim_latency_passed = (not fim_latencies_ms) or (fim_p95_ms <= max_fim_latency_ms)

    passed = (
        n_passed == total
        and chatml_adherence_rate == 1.0
        and tool_schema_adherence_rate == 1.0
        and reasoning_activation_rate == 1.0
        and direct_think_leakage_count == 0
        and fim_latency_passed
    )

    return {
        "n_dialogues": total,
        "n_passed": n_passed,
        "n_failed": total - n_passed,
        "chatml_adherence_rate": round(chatml_adherence_rate, 6),
        "tool_cases": tool_total,
        "tool_schema_adherence_rate": round(tool_schema_adherence_rate, 6),
        "reasoning_cases": reasoning_total,
        "reasoning_activation_rate": round(reasoning_activation_rate, 6),
        "direct_think_leakage_count": direct_think_leakage_count,
        "fim_p95_latency_ms": round(fim_p95_ms, 3),
        "max_fim_latency_ms": float(max_fim_latency_ms),
        "fim_latency_passed": fim_latency_passed,
        "category_breakdown": category_breakdown,
        "sample_failures": sample_failures,
        "passed": passed,
    }


# --------------------------------------------------------------------------- #
# 3. Multi-File 32k Repository Context Retention Probes
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MultiFileContextProbe:
    """One multi-file repository context retention probe at a target token tier."""

    id: str
    target_context_tokens: int
    actual_prompt_tokens: int
    messages: Tuple[Dict[str, str], ...]
    expected_facts: Tuple[str, ...]
    file_count: int


def _filler_file_block(index: int) -> str:
    return (
        f"# --- file: pkg/module_{index:04d}.py ---\n"
        f"def transform_{index:04d}(x: int) -> int:\n"
        f"    return (x + {index}) * 2\n\n"
    )


def build_multifile_context_probes(
    tokenizer: Any,
    *,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_TIERS,
    seed: int = 42,
) -> List[MultiFileContextProbe]:
    """Build deterministic multi-file repository probes scaling up to `32,768` tokens.

    Places cross-file anchor constants at beginning (~10%), middle (~50%), and end (~90%)
    files and asks the model to recall all three exact values in a ChatML reasoning turn.
    """
    if not context_lengths:
        raise ValueError("context_lengths must be non-empty")
    for cl in context_lengths:
        if isinstance(cl, bool) or not isinstance(cl, int) or cl < 256:
            raise ValueError(f"context_length must be an int >= 256, got {cl!r}")

    rng = random.Random(seed)
    probes: List[MultiFileContextProbe] = []

    sample_filler_toks = max(1, len(_encode(tokenizer, _filler_file_block(0))))

    for tier_idx, target_len in enumerate(context_lengths):
        alpha_val = f"GORGON_ALPHA_{tier_idx}_{rng.randrange(10000, 99999)}"
        mid_val = f"GORGON_MID_{tier_idx}_{rng.randrange(10000, 99999)}"
        omega_val = f"GORGON_OMEGA_{tier_idx}_{rng.randrange(10000, 99999)}"

        alpha_file = (
            "# --- file: pkg/alpha_cfg.py ---\n"
            f'ALPHA_TOKEN_KEY = "{alpha_val}"\n\n'
        )
        mid_file = (
            "# --- file: pkg/mid_router.py ---\n"
            f'MIDDLE_ROUTE_KEY = "{mid_val}"\n\n'
        )
        omega_file = (
            "# --- file: pkg/omega_sink.py ---\n"
            f'OMEGA_SINK_KEY = "{omega_val}"\n\n'
        )
        question = (
            "Across the repository files above, report the exact values of "
            "ALPHA_TOKEN_KEY, MIDDLE_ROUTE_KEY, and OMEGA_SINK_KEY."
        )

        # Measure base overhead (system prompt + 3 anchor files + question + ChatML framing)
        def _compose(n_before: int, n_mid1: int, n_mid2: int, n_after: int) -> Tuple[Tuple[Dict[str, str], ...], int]:
            parts: List[str] = []
            idx = 0
            for _ in range(n_before):
                parts.append(_filler_file_block(idx))
                idx += 1
            parts.append(alpha_file)
            for _ in range(n_mid1):
                parts.append(_filler_file_block(idx))
                idx += 1
            parts.append(mid_file)
            for _ in range(n_mid2):
                parts.append(_filler_file_block(idx))
                idx += 1
            parts.append(omega_file)
            for _ in range(n_after):
                parts.append(_filler_file_block(idx))
                idx += 1
            parts.append(question)
            msgs = (
                {"role": "system", "content": SYSTEM_PROMPT_REASONING},
                {"role": "user", "content": "".join(parts)},
            )
            rendered = chat_template.render(
                [dict(m) for m in msgs],
                mode=MODE_REASONING,
                add_generation_prompt=True,
            )
            return msgs, len(_encode(tokenizer, rendered))

        _, base_toks = _compose(0, 0, 0, 0)
        remaining = max(0, target_len - base_toks)
        est_fillers = max(4, int(math.ceil(remaining / sample_filler_toks)))

        # Distribute fillers: ~10% before alpha, ~40% between alpha & mid, ~40% between mid & omega, ~10% after omega
        n_before = max(1, int(est_fillers * 0.10))
        n_mid1 = max(1, int(est_fillers * 0.40))
        n_mid2 = max(1, int(est_fillers * 0.40))
        n_after = max(1, est_fillers - n_before - n_mid1 - n_mid2)

        msgs, actual_toks = _compose(n_before, n_mid1, n_mid2, n_after)
        # Ensure actual_toks >= target_len (add fillers if slightly short)
        while actual_toks < target_len:
            deficit = target_len - actual_toks
            add_n = max(1, deficit // sample_filler_toks)
            n_mid1 += max(1, add_n // 2)
            n_mid2 += max(0, add_n - max(1, add_n // 2))
            msgs, actual_toks = _compose(n_before, n_mid1, n_mid2, n_after)

        file_count = n_before + n_mid1 + n_mid2 + n_after + 3
        probes.append(
            MultiFileContextProbe(
                id=f"multifile_ctx_{target_len}",
                target_context_tokens=target_len,
                actual_prompt_tokens=actual_toks,
                messages=msgs,
                expected_facts=(alpha_val, mid_val, omega_val),
                file_count=file_count,
            )
        )

    return probes


def evaluate_multifile_context_retention(
    model: Any,
    tokenizer: Any,
    *,
    probes: Optional[Sequence[MultiFileContextProbe]] = None,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_TIERS,
    min_retention_rate: float = 1.0,
    max_new_tokens: int = 256,
    max_reasoning_tokens: int = 1024,
    temperature: float = 0.0,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate multi-file repository context retention across token tiers up to 32k."""
    if not (0.0 < min_retention_rate <= 1.0):
        raise ValueError(f"min_retention_rate must be in (0, 1], got {min_retention_rate}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if max_reasoning_tokens < 1:
        raise ValueError(f"max_reasoning_tokens must be >= 1, got {max_reasoning_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    active_probes = (
        list(probes)
        if probes is not None
        else build_multifile_context_probes(
            tokenizer,
            context_lengths=context_lengths,
            seed=seed,
        )
    )
    if not active_probes:
        raise ValueError("probes must be non-empty")

    fim_prefix_id = _resolve_single_token_id(tokenizer, FIM_PREFIX)
    think_token_id = _resolve_single_token_id(tokenizer, THINK_START)
    think_close_id = _resolve_single_token_id(tokenizer, THINK_END)
    im_end_id = resolve_chat_eos_id(tokenizer, CHAT_EOS)

    store = SessionStore(model)
    rng = np.random.default_rng(seed)
    sampler_fn = partial(sample, temperature=temperature, rng=rng)

    def _decode(ids: Sequence[int]) -> str:
        return tokenizer.decode([int(i) for i in ids])

    probe_reports: List[Dict[str, Any]] = []
    total_facts = 0
    recalled_facts = 0
    chatml_ok = 0
    max_verified_context_tokens = 0

    for idx, probe in enumerate(active_probes):
        prompt_text = chat_template.render(
            [dict(m) for m in probe.messages],
            mode=MODE_REASONING,
            add_generation_prompt=True,
        )
        prompt_ids = _encode(tokenizer, prompt_text)
        sid = f"mvp_sft_ctx_{idx}_{probe.target_context_tokens}"
        store.create(sid)

        def _stop_on_chat_eos(gen_ids: List[int]) -> bool:
            if im_end_id is not None:
                return False
            return _decode(gen_ids).endswith(CHAT_EOS)

        try:
            gen_ids = generate(
                store,
                sid,
                prompt_ids,
                sampler=sampler_fn,
                to_numpy=to_numpy,
                max_new_tokens=max_new_tokens,
                eos_id=im_end_id,
                stop_fn=_stop_on_chat_eos if im_end_id is None else None,
                reasoning_mode=None,
                fim_prefix_id=fim_prefix_id,
                think_token_id=think_token_id,
                think_close_id=think_close_id,
                max_reasoning_tokens=max_reasoning_tokens,
                adaptive_reasoning=True,
                decode_fn=_decode,
            )
        finally:
            store.remove(sid)

        raw_text = _decode(gen_ids)
        completion_text = raw_text[: -len(CHAT_EOS)] if raw_text.endswith(CHAT_EOS) else raw_text
        terminated_on_eos = (
            raw_text.endswith(CHAT_EOS)
            if im_end_id is None
            else (len(gen_ids) < max_new_tokens or raw_text.endswith(CHAT_EOS))
        )

        violations: List[str] = []
        if not terminated_on_eos:
            violations.append(f"completion did not terminate cleanly on {CHAT_EOS}")
        full_chat = (
            f"{prompt_text}{completion_text.strip()}{CHAT_EOS}"
            if terminated_on_eos
            else f"{prompt_text}{completion_text.strip()}"
        )
        chatml_errs = validate_chatml_text(full_chat)
        violations.extend(chatml_errs)
        trace_errs = validate_reasoning_trace(completion_text)
        violations.extend(trace_errs)

        if not chatml_errs and terminated_on_eos:
            chatml_ok += 1

        # Evaluate fact recall in the final answer after </think>
        answer_text = completion_text
        if THINK_END in completion_text:
            answer_text = completion_text[completion_text.find(THINK_END) + len(THINK_END) :]

        missing_facts = [fact for fact in probe.expected_facts if fact not in answer_text]
        n_expected = len(probe.expected_facts)
        n_recalled = n_expected - len(missing_facts)
        total_facts += n_expected
        recalled_facts += n_recalled
        retention_rate = n_recalled / n_expected if n_expected > 0 else 1.0

        if missing_facts and retention_rate < min_retention_rate:
            violations.append(f"missing cross-file facts: {missing_facts}")

        probe_passed = len(violations) == 0 and retention_rate >= min_retention_rate
        if probe_passed and len(prompt_ids) > max_verified_context_tokens:
            max_verified_context_tokens = len(prompt_ids)

        probe_reports.append(
            {
                "id": probe.id,
                "target_context_tokens": probe.target_context_tokens,
                "actual_prompt_tokens": len(prompt_ids),
                "file_count": probe.file_count,
                "expected_facts": n_expected,
                "recalled_facts": n_recalled,
                "missing_facts": missing_facts,
                "retention_rate": round(retention_rate, 6),
                "passed": probe_passed,
                "violations": violations,
            }
        )

    n_probes = len(probe_reports)
    n_passed = sum(1 for p in probe_reports if p["passed"])
    overall_retention_rate = recalled_facts / total_facts if total_facts > 0 else 0.0
    chatml_adherence_rate = chatml_ok / n_probes if n_probes > 0 else 0.0
    required_context_tokens = max(p.target_context_tokens for p in active_probes)

    passed = (
        overall_retention_rate >= min_retention_rate
        and chatml_adherence_rate == 1.0
        and max_verified_context_tokens >= required_context_tokens
        and n_passed == n_probes
    )

    return {
        "n_probes": n_probes,
        "n_passed": n_passed,
        "overall_retention_rate": round(overall_retention_rate, 6),
        "min_retention_rate": float(min_retention_rate),
        "chatml_adherence_rate": round(chatml_adherence_rate, 6),
        "max_verified_context_tokens": max_verified_context_tokens,
        "required_context_tokens": required_context_tokens,
        "passed": passed,
        "probes": probe_reports,
    }


# --------------------------------------------------------------------------- #
# 4. Deterministic Portable Stub Model (Hermetic CI + Fault Injection)
# --------------------------------------------------------------------------- #

class MVPSFTStubModel:
    """Deterministic portable `SessionStore` stub for #433 offline verification & fault injection.

    Supports:
      - `corrupt_chatml_every`: omit `<|im_end|>` on every N-th call (0 = disabled).
      - `corrupt_tool_schema`: emit a tool call missing its required argument.
      - `unclosed_think`: omit `</think>` on reasoning prompts.
      - `leak_think_on_direct`: emit `<think>...</think>` on direct_chat / direct_fim prompts.
      - `context_retention_limit`: drop early/middle cross-file facts when `len(prompt_ids)` exceeds limit.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        vocab_size: Optional[int] = None,
        corrupt_chatml_every: int = 0,
        corrupt_tool_schema: bool = False,
        unclosed_think: bool = False,
        leak_think_on_direct: bool = False,
        context_retention_limit: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        inferred_vocab = vocab_size
        if inferred_vocab is None:
            try:
                inferred_vocab = len(tokenizer)
            except TypeError:
                inferred_vocab = getattr(tokenizer, "vocab_size", 256)
        self.vocab_size = int(inferred_vocab)
        self.corrupt_chatml_every = int(corrupt_chatml_every)
        self.corrupt_tool_schema = bool(corrupt_tool_schema)
        self.unclosed_think = bool(unclosed_think)
        self.leak_think_on_direct = bool(leak_think_on_direct)
        self.context_retention_limit = context_retention_limit
        self._call_count = 0
        self._base_logits = np.full((1, self.vocab_size), -10.0, dtype=np.float32)
        self._fallback_id = 32 if self.vocab_size > 32 else 0
        self.config = SimpleNamespace(
            n_layers=2,
            d_conv=4,
            d_inner=128,
            n_heads=8,
            head_dim=16,
            d_state=16,
            precision="fp32",
            vocab_size=self.vocab_size,
        )

    def _plan_response_ids(self, prompt_ids: Sequence[int]) -> List[int]:
        self._call_count += 1
        prompt_len = len(prompt_ids)
        text = self.tokenizer.decode([int(t) for t in prompt_ids])
        corrupt_eos = (
            self.corrupt_chatml_every > 0
            and (self._call_count % self.corrupt_chatml_every) == 0
        )

        # 1. Direct FIM completion
        if FIM_PREFIX in text:
            if self.leak_think_on_direct:
                reply = f"{THINK_START}fim{THINK_END}\nreturn x + 1"
            else:
                reply = "return x + 1"
            suffix = "" if corrupt_eos else CHAT_EOS
            if corrupt_eos:
                reply = f"{IM_START}corrupt {reply}"
            return _encode(self.tokenizer, f"{reply}{suffix}")

        # 2. Direct Chat completion
        if SYSTEM_PROMPT_DIRECT in text:
            if self.leak_think_on_direct:
                reply = f"{THINK_START}direct{THINK_END}\nreturn n + 1"
            else:
                reply = "return n + 1"
            if corrupt_eos:
                return _encode(self.tokenizer, f"{reply} {IM_START}broken")
            return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

        # 3. Multi-file 32k context retention probe
        if "ALPHA_TOKEN_KEY" in text and "OMEGA_SINK_KEY" in text:
            alpha_m = _FACT_ALPHA_RE.search(text)
            mid_m = _FACT_MIDDLE_RE.search(text)
            omega_m = _FACT_OMEGA_RE.search(text)
            alpha_v = alpha_m.group(1) if alpha_m else "UNKNOWN_ALPHA"
            mid_v = mid_m.group(1) if mid_m else "UNKNOWN_MID"
            omega_v = omega_m.group(1) if omega_m else "UNKNOWN_OMEGA"

            if (
                self.context_retention_limit is not None
                and prompt_len > self.context_retention_limit
            ):
                # Simulate long-context degradation: lose early & middle facts
                body = f"OMEGA_SINK_KEY={omega_v}"
            else:
                body = f"ALPHA={alpha_v}; MID={mid_v}; OMEGA={omega_v}"

            if self.unclosed_think:
                reply = f"{THINK_START}\nCheck files.\n{body}"
            else:
                reply = f"{THINK_START}\nLocate keys across files.\n{THINK_END}\n{body}"
            if corrupt_eos:
                return _encode(self.tokenizer, f"{reply} {IM_START}broken")
            return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

        # 4. Tool-calling dialogue (tools declared in system turn)
        if TOOLS_OPEN in text:
            # Active tool-call request (not a tool_response follow-up and not abstention)
            if TOOL_RESPONSE_OPEN not in text and "No workspace tools needed" not in text:
                if self.corrupt_tool_schema:
                    # Missing required "pattern" argument for grep_search
                    call_json = json.dumps({"name": "grep_search", "arguments": {"path": "src"}})
                else:
                    matches = _TOOL_TARGET_RE.findall(text)
                    sym = matches[-1] if matches else "target_symbol"
                    call_json = json.dumps({"name": "grep_search", "arguments": {"pattern": sym}})
                if self.unclosed_think:
                    reply = f"{THINK_START}\nSearch symbol.\n{TOOL_CALL_OPEN}{call_json}{TOOL_CALL_CLOSE}"
                else:
                    reply = (
                        f"{THINK_START}\nSearch symbol.\n{THINK_END}\n"
                        f"{TOOL_CALL_OPEN}{call_json}{TOOL_CALL_CLOSE}"
                    )
            else:
                if self.unclosed_think:
                    reply = f"{THINK_START}\nDone.\nVerified."
                else:
                    reply = f"{THINK_START}\nDone.\n{THINK_END}\nVerified without extra tool calls."
            if corrupt_eos:
                return _encode(self.tokenizer, f"{reply} {IM_START}broken")
            return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

        # 5. General reasoning (refactoring, test synthesis, architecture Q&A)
        if self.unclosed_think:
            reply = f"{THINK_START}\nAnalyze carefully.\nCompleted."
        else:
            reply = f"{THINK_START}\nCheck invariants.\n{THINK_END}\nCompleted cleanly."
        if corrupt_eos:
            return _encode(self.tokenizer, f"{reply} {IM_START}broken")
        return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

    def _logits_for(self, target_id: int) -> np.ndarray:
        logits = self._base_logits.copy()
        if 0 <= target_id < self.vocab_size:
            logits[0, target_id] = 20.0
        if self._fallback_id != target_id and self._fallback_id < self.vocab_size:
            logits[0, self._fallback_id] = 1.0
        return logits

    def init_state(self, batch_size: int):
        return {"plan": [], "pos": 0}

    def prefill(self, token_batch, seg_ids=None, *, last_only=False):
        arr = np.asarray(token_batch)
        plan = self._plan_response_ids(arr[0].tolist())
        state = {"plan": plan, "pos": 0}
        first = plan[0] if plan else 0
        logits = self._logits_for(first)
        if last_only:
            return logits, state
        seq_len = arr.shape[1]
        out = np.zeros((arr.shape[0], seq_len, self.vocab_size), dtype=np.float32)
        out[:, -1, :] = logits
        return out, state

    def step(self, token, state):
        plan = state["plan"]
        next_pos = state["pos"] + 1
        new_state = {"plan": plan, "pos": next_pos}
        nxt = plan[next_pos] if next_pos < len(plan) else (plan[-1] if plan else 0)
        return self._logits_for(nxt), new_state

    def clone_state(self, state):
        return {"plan": list(state["plan"]), "pos": int(state["pos"])}
