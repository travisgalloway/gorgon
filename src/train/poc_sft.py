"""POC Small MoE Instruction & Code SFT orchestrator and dual-mode verification battery (#424).

Coordinates:
1. `POCSFTPlan`: validates Small MoE SFT plans targeting `config/code-small-moe.yaml` (or any
   valid hybrid/MoE YAML config), enforces ChatML `<|im_end|>` and dual-mode corpus settings,
   and emits reproducible `scripts/sft.py --corpus-form dual_mode` launch commands without
   introducing a duplicate SFT trainer.
2. `DEFAULT_PROMPT_BATTERY`: deterministic curated prompt battery spanning inline FIM completions
   (Python, TypeScript, Rust, Go), complex multi-turn refactors & bugfixes (`reasoning`), and
   direct code generation (`direct_chat`).
3. `evaluate_dual_mode_battery()`: drives `src/serve/generate.py::generate()` with
   `AdaptiveReasoningGate` (#362) enabled, verifying:
   - 100% strict ChatML & dual-mode format compliance (`format_compliance_rate == 1.0`)
   - Zero `<think>`/`</think>` leakage in FIM completions (`fim_think_leakage_count == 0`)
   - 100% balanced `<think>...</think>` reasoning activation on complex prompts
   - Sub-second FIM completion latency (`fim_p95_latency_ms < max_fim_latency_ms`, default `1000.0 ms`)

ABOVE THE SEAM — strictly portable (pure Python + numpy + stdlib; zero `mlx`/`torch` imports).
"""

from __future__ import annotations

import math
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
)
from ..data.sft_corpus import AUTO, FORMS, GENERIC, PACKED_FORMS, TEMPLATE
from ..model.blocks import MambaConfig, load_config
from ..serve.generate import generate, resolve_chat_eos_id
from ..serve.sampling import sample
from ..serve.sessions import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMALL_MOE_CONFIG = REPO_ROOT / "config" / "code-small-moe.yaml"


def _resolve_config_path(path: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


@dataclass
class POCSFTPlan:
    """Validated launch plan for POC Small MoE dual-mode SFT via `scripts/sft.py` (#424)."""

    config_path: Path = Path("config/code-small-moe.yaml")
    init_checkpoint: Path = Path("runs/small_moe_poc/weights.safetensors")
    data_dir: Path = Path("data/shared/sft/tokenized/m12-2k")
    out_dir: Path = Path("runs/poc_sft_dual_mode")
    corpus_forms: Tuple[str, ...] = ("dual_mode",)
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 8
    base_lr: float = 2e-5
    grad_clip: float = 1.0
    val_frac: float = 0.05
    seed: int = 0
    max_len: Optional[int] = None
    max_fim_latency_ms: float = 1000.0
    max_reasoning_tokens: int = 256
    backend: str = "auto"

    def validate(self) -> MambaConfig:
        """Validate hyperparameters, corpus forms, and config compatibility; return `MambaConfig`."""
        cfg_path = _resolve_config_path(Path(self.config_path))
        if not cfg_path.exists():
            raise ValueError(f"config_path does not exist: {self.config_path}")
        cfg = load_config(str(cfg_path))

        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.base_lr <= 0.0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}")
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError(f"val_frac must be in (0, 1), got {self.val_frac}")
        if self.max_fim_latency_ms <= 0.0:
            raise ValueError(f"max_fim_latency_ms must be > 0, got {self.max_fim_latency_ms}")
        if self.max_reasoning_tokens < 1:
            raise ValueError(
                f"max_reasoning_tokens must be >= 1, got {self.max_reasoning_tokens}"
            )
        if self.backend not in ("auto", "mlx", "cuda"):
            raise ValueError(f"unsupported backend {self.backend!r}")

        if self.max_len is not None:
            if self.max_len <= 0:
                raise ValueError(f"max_len must be positive when set, got {self.max_len}")
            if self.max_len > cfg.seq_len:
                raise ValueError(
                    f"max_len ({self.max_len}) exceeds model config seq_len ({cfg.seq_len})"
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

        return cfg

    def build_sft_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the exact deterministic `scripts/sft.py` invocation for this plan."""
        self.validate()
        cmd = [
            python_executable,
            "scripts/sft.py",
            "--config",
            str(self.config_path),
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
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "grad_accum": self.grad_accum,
            "base_lr": self.base_lr,
            "grad_clip": self.grad_clip,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "max_len": self.max_len if self.max_len is not None else cfg.seq_len,
            "max_fim_latency_ms": self.max_fim_latency_ms,
            "max_reasoning_tokens": self.max_reasoning_tokens,
            "backend": self.backend,
            "model": {
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_experts": cfg.n_experts,
                "top_k": cfg.top_k,
                "n_shared_experts": cfg.n_shared_experts,
                "moe_balance_rate": cfg.moe_balance_rate,
                "seq_len": cfg.seq_len,
                "vocab_size": cfg.vocab_size,
            },
            "command": self.build_sft_command(),
        }


# --------------------------------------------------------------------------- #
# Curated Dual-Mode Prompt Battery
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PromptBatteryCase:
    """One deterministic prompt case in the #424 dual-mode acceptance battery."""

    id: str
    mode: str
    language: str
    prompt: str = ""
    messages: Tuple[Dict[str, str], ...] = ()
    description: str = ""


DEFAULT_PROMPT_BATTERY: Tuple[PromptBatteryCase, ...] = (
    # --- FIM inline completions (direct_fim) ---
    PromptBatteryCase(
        id="fim_python_clamp",
        mode=MODE_DIRECT_FIM,
        language="python",
        prompt=(
            f"{FIM_PREFIX}def clamp(x: float, lo: float, hi: float) -> float:\n    "
            f"{FIM_SUFFIX}\n{FIM_MIDDLE}"
        ),
        description="Inline Python clamp completion",
    ),
    PromptBatteryCase(
        id="fim_typescript_unique",
        mode=MODE_DIRECT_FIM,
        language="typescript",
        prompt=(
            f"{FIM_PREFIX}export function uniqueNums(xs: number[]): number[] {{\n  "
            f"{FIM_SUFFIX}\n}}\n{FIM_MIDDLE}"
        ),
        description="Inline TypeScript deduplication completion",
    ),
    PromptBatteryCase(
        id="fim_rust_sum_even",
        mode=MODE_DIRECT_FIM,
        language="rust",
        prompt=(
            f"{FIM_PREFIX}pub fn sum_even(xs: &[i64]) -> i64 {{\n    "
            f"{FIM_SUFFIX}\n}}\n{FIM_MIDDLE}"
        ),
        description="Inline Rust iterator completion",
    ),
    PromptBatteryCase(
        id="fim_go_min_int",
        mode=MODE_DIRECT_FIM,
        language="go",
        prompt=(
            f"{FIM_PREFIX}func MinInt(a, b int) int {{\n\t"
            f"{FIM_SUFFIX}\n}}\n{FIM_MIDDLE}"
        ),
        description="Inline Go conditional completion",
    ),
    # --- Complex multi-turn refactoring & bugfixing (reasoning) ---
    PromptBatteryCase(
        id="reasoning_python_mutable_default_multiturn",
        mode=MODE_REASONING_CHAT,
        language="python",
        messages=(
            {
                "role": "user",
                "content": "Fix the mutable default bug in `def append_item(x, items=[]): items.append(x); return items`.",
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n"
                    "Default list literals are shared across calls; default to None and allocate inside.\n"
                    "</think>\n"
                    "```python\n"
                    "def append_item(x: int, items: list[int] | None = None) -> list[int]:\n"
                    "    out = [] if items is None else items\n"
                    "    out.append(x)\n"
                    "    return out\n"
                    "```"
                ),
            },
            {
                "role": "user",
                "content": "Refactor it to never mutate the caller's list.",
            },
        ),
        description="Multi-turn Python bugfix + immutability refactor",
    ),
    PromptBatteryCase(
        id="reasoning_typescript_retry_bugfix",
        mode=MODE_REASONING_CHAT,
        language="typescript",
        messages=(
            {
                "role": "user",
                "content": "Fix `retry(fn, n)` so n <= 0 throws RangeError and the final failure error is rethrown.",
            },
        ),
        description="TypeScript error-handling bugfix with reasoning trace",
    ),
    PromptBatteryCase(
        id="reasoning_rust_checked_div_refactor",
        mode=MODE_REASONING_CHAT,
        language="rust",
        messages=(
            {
                "role": "user",
                "content": "Refactor `fn div(a: i64, b: i64) -> i64 { a / b }` to avoid zero-division and overflow panics.",
            },
        ),
        description="Rust safe-arithmetic refactor with reasoning trace",
    ),
    # --- Direct code generation (direct_chat) ---
    PromptBatteryCase(
        id="direct_python_palindrome",
        mode=MODE_DIRECT_CHAT,
        language="python",
        messages=(
            {
                "role": "user",
                "content": "Write a concise Python function `is_even(n: int) -> bool`.",
            },
        ),
        description="Direct Python codegen without reasoning trace",
    ),
    PromptBatteryCase(
        id="direct_go_reverse",
        mode=MODE_DIRECT_CHAT,
        language="go",
        messages=(
            {
                "role": "user",
                "content": "Write a concise Go function `IsPositive(n int) bool`.",
            },
        ),
        description="Direct Go codegen without reasoning trace",
    ),
)


# --------------------------------------------------------------------------- #
# Deterministic Portable Stub Model (for hermetic tests & --stub-model CLI)
# --------------------------------------------------------------------------- #

class DualModeStubModel:
    """Deterministic portable model implementing the `SessionStore` interface for verification.

    Routes completions based on decoded prompt framing (FIM vs direct ChatML vs reasoning ChatML)
    and supports fault injection (`leak_think_on_fim`, `unclosed_think`, `fim_delay_ms`) to verify
    that the acceptance battery catches every failure mode.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        vocab_size: Optional[int] = None,
        leak_think_on_fim: bool = False,
        unclosed_think: bool = False,
        fim_delay_ms: float = 0.0,
    ):
        self.tokenizer = tokenizer
        inferred_vocab = vocab_size
        if inferred_vocab is None:
            try:
                inferred_vocab = len(tokenizer)
            except TypeError:
                inferred_vocab = getattr(tokenizer, "vocab_size", 256)
        self.vocab_size = int(inferred_vocab)
        self.leak_think_on_fim = leak_think_on_fim
        self.unclosed_think = unclosed_think
        self.fim_delay_ms = float(fim_delay_ms)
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
        text = self.tokenizer.decode([int(t) for t in prompt_ids])
        if FIM_PREFIX in text:
            if self.fim_delay_ms > 0.0:
                time.sleep(self.fim_delay_ms / 1000.0)
            if self.leak_think_on_fim:
                reply = f"{THINK_START}need clamp{THINK_END}\nreturn max(lo, min(x, hi))"
            elif "clamp" in text:
                reply = "return max(lo, min(x, hi))"
            elif "uniqueNums" in text:
                reply = "return Array.from(new Set(xs));"
            elif "sum_even" in text:
                reply = "xs.iter().copied().filter(|v| v % 2 == 0).sum()"
            else:
                reply = "if a < b { return a }; return b"
        elif SYSTEM_PROMPT_DIRECT in text:
            if "IsPositive" in text:
                reply = "```go\nfunc IsPositive(n int) bool { return n > 0 }\n```"
            else:
                reply = "```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```"
        else:
            if self.unclosed_think:
                reply = f"{THINK_START}\nCheck edge cases carefully without closing tag.\nreturn out"
            elif "append_item" in text:
                reply = (
                    f"{THINK_START}\n"
                    "Copy the caller's list before appending so the input is never mutated.\n"
                    f"{THINK_END}\n"
                    "```python\n"
                    "def append_item(x: int, items: list[int] | None = None) -> list[int]:\n"
                    "    return [*(items or ()), x]\n"
                    "```"
                )
            elif "retry" in text:
                reply = (
                    f"{THINK_START}\n"
                    "Validate attempts >= 1 and rethrow the last caught error after retries finish.\n"
                    f"{THINK_END}\n"
                    "```typescript\n"
                    "export function retry<T>(fn: () => T, n: number): T {\n"
                    "  if (n < 1) throw new RangeError('n must be >= 1');\n"
                    "  let err: unknown;\n"
                    "  for (let i = 0; i < n; i++) { try { return fn(); } catch (e) { err = e; } }\n"
                    "  throw err;\n"
                    "}\n"
                    "```"
                )
            else:
                reply = (
                    f"{THINK_START}\n"
                    "Use checked_div so division by zero and i64::MIN / -1 return None instead of panicking.\n"
                    f"{THINK_END}\n"
                    "```rust\n"
                    "pub fn safe_div(a: i64, b: i64) -> Option<i64> { a.checked_div(b) }\n"
                    "```"
                )
        return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

    def _logits_for(self, target_id: int) -> np.ndarray:
        logits = np.full((1, self.vocab_size), -10.0, dtype=np.float32)
        if 0 <= target_id < self.vocab_size:
            logits[0, target_id] = 20.0
        # Secondary fallback token so masked logits still have a finite candidate
        fallback = 32 if self.vocab_size > 32 else 0
        if fallback != target_id and fallback < self.vocab_size:
            logits[0, fallback] = 1.0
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
        # Full sequence logits shape (B, L, V)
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


# --------------------------------------------------------------------------- #
# Dual-Mode Acceptance Battery Evaluator
# --------------------------------------------------------------------------- #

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


def evaluate_dual_mode_battery(
    model: Any,
    tokenizer: Any,
    *,
    battery: Optional[Sequence[PromptBatteryCase]] = None,
    max_new_tokens: int = 512,
    max_reasoning_tokens: int = 256,
    max_fim_latency_ms: float = 1000.0,
    temperature: float = 0.0,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run the #424 dual-mode prompt battery under `AdaptiveReasoningGate` and return a verdict report.

    Enforces:
      - `format_compliance_rate == 1.0` (strict ChatML framing + valid FIM completions)
      - `fim_think_leakage_count == 0` (zero `<think>` or `</think>` in FIM completions)
      - `complex_reasoning_activation_rate == 1.0` (balanced `<think>...</think>` + non-empty answer)
      - `fim_p95_latency_ms < max_fim_latency_ms` (default `< 1000.0 ms`)
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if max_reasoning_tokens < 1:
        raise ValueError(f"max_reasoning_tokens must be >= 1, got {max_reasoning_tokens}")
    if not math.isfinite(max_fim_latency_ms) or max_fim_latency_ms <= 0.0:
        raise ValueError(f"max_fim_latency_ms must be > 0.0, got {max_fim_latency_ms}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    cases = list(battery) if battery is not None else list(DEFAULT_PROMPT_BATTERY)
    if not cases:
        raise ValueError("prompt battery must be non-empty")

    fim_prefix_id = _resolve_single_token_id(tokenizer, FIM_PREFIX)
    think_token_id = _resolve_single_token_id(tokenizer, THINK_START)
    think_close_id = _resolve_single_token_id(tokenizer, THINK_END)
    im_end_id = resolve_chat_eos_id(tokenizer, CHAT_EOS)

    store = SessionStore(model)
    rng = np.random.default_rng(seed)
    sampler_fn = partial(sample, temperature=temperature, rng=rng)

    def _decode(ids: Sequence[int]) -> str:
        return tokenizer.decode([int(i) for i in ids])

    case_reports: List[Dict[str, Any]] = []
    fim_latencies_ms: List[float] = []
    fim_think_leakage_count = 0
    reasoning_total = 0
    reasoning_activated = 0

    for idx, case in enumerate(cases):
        if case.mode not in VALID_DUAL_MODES:
            raise ValueError(f"case {case.id!r} has invalid mode {case.mode!r}")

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
        sid = f"poc_sft_battery_{idx}_{case.id}"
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
        if raw_text.endswith(CHAT_EOS):
            completion_text = raw_text[: -len(CHAT_EOS)]
        else:
            completion_text = raw_text
        terminated_on_eos = (
            raw_text.endswith(CHAT_EOS)
            if im_end_id is None
            else (len(gen_ids) < max_new_tokens or raw_text.endswith(CHAT_EOS))
        )

        violations: List[str] = []
        if not completion_text.strip():
            violations.append("empty completion")

        if case.mode == MODE_DIRECT_FIM:
            fim_latencies_ms.append(latency_ms)
            leaked = False
            if think_token_id is not None and think_token_id in gen_ids:
                leaked = True
            if think_close_id is not None and think_close_id in gen_ids:
                leaked = True
            if THINK_START in completion_text or THINK_END in completion_text:
                leaked = True
            if leaked:
                fim_think_leakage_count += 1
                violations.append("FIM completion leaked <think> or </think> token")
            if any(
                tok in completion_text
                for tok in (IM_START, IM_END, FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE)
            ):
                violations.append("FIM completion echoed ChatML or FIM prompt framing")

        elif case.mode == MODE_DIRECT_CHAT:
            if (
                (think_token_id is not None and think_token_id in gen_ids)
                or (think_close_id is not None and think_close_id in gen_ids)
                or THINK_START in completion_text
                or THINK_END in completion_text
            ):
                violations.append("direct_chat completion leaked <think> or </think> token")
            if not terminated_on_eos:
                violations.append(f"completion did not terminate cleanly on {CHAT_EOS}")
            full_chat = (
                f"{prompt_text}{completion_text.strip()}{CHAT_EOS}"
                if terminated_on_eos
                else f"{prompt_text}{completion_text.strip()}"
            )
            violations.extend(validate_chatml_text(full_chat))

        elif case.mode == MODE_REASONING_CHAT:
            reasoning_total += 1
            if not terminated_on_eos:
                violations.append(f"completion did not terminate cleanly on {CHAT_EOS}")
            full_chat = (
                f"{prompt_text}{completion_text.strip()}{CHAT_EOS}"
                if terminated_on_eos
                else f"{prompt_text}{completion_text.strip()}"
            )
            violations.extend(validate_chatml_text(full_chat))
            trace_errs = validate_reasoning_trace(completion_text)
            violations.extend(trace_errs)
            if not trace_errs:
                # Check reasoning token budget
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

        case_passed = len(violations) == 0
        case_reports.append(
            {
                "id": case.id,
                "mode": case.mode,
                "language": case.language,
                "passed": case_passed,
                "latency_ms": round(latency_ms, 3),
                "n_tokens": len(gen_ids),
                "violations": violations,
            }
        )

    n_cases = len(case_reports)
    n_passed = sum(1 for c in case_reports if c["passed"])
    format_compliance_rate = n_passed / n_cases if n_cases > 0 else 0.0

    if fim_latencies_ms:
        fim_mean_ms = float(np.mean(fim_latencies_ms))
        fim_p95_ms = float(np.percentile(fim_latencies_ms, 95))
        fim_max_ms = float(np.max(fim_latencies_ms))
        fim_latency_passed = fim_p95_ms < max_fim_latency_ms
    else:
        fim_mean_ms = 0.0
        fim_p95_ms = 0.0
        fim_max_ms = 0.0
        fim_latency_passed = True

    complex_reasoning_activation_rate = (
        reasoning_activated / reasoning_total if reasoning_total > 0 else 1.0
    )

    passed = (
        format_compliance_rate == 1.0
        and fim_think_leakage_count == 0
        and complex_reasoning_activation_rate == 1.0
        and fim_latency_passed
    )

    return {
        "n_cases": n_cases,
        "n_passed": n_passed,
        "format_compliance_rate": round(format_compliance_rate, 6),
        "fim_cases": len(fim_latencies_ms),
        "fim_think_leakage_count": fim_think_leakage_count,
        "fim_mean_latency_ms": round(fim_mean_ms, 3),
        "fim_p95_latency_ms": round(fim_p95_ms, 3),
        "fim_max_latency_ms": round(fim_max_ms, 3),
        "max_fim_latency_ms": float(max_fim_latency_ms),
        "fim_latency_passed": fim_latency_passed,
        "reasoning_cases": reasoning_total,
        "complex_reasoning_activation_rate": round(complex_reasoning_activation_rate, 6),
        "passed": passed,
        "cases": case_reports,
    }
