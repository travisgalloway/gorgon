"""MVP Post-Train Direct Preference Optimization (DPO) and Rejection Fine-Tuning (#435).

Coordinates:
1. `apply_dpo_config_overrides()`: applies optional `--seq-len` / `--rope-base` overrides
   to `MambaConfig` (`config/code-large-v2.yaml`) without duplicating YAML configs.
2. `MVPDPOPlan`: validates MVP RFT + DPO plans targeting `config/code-large-v2.yaml`
   (`beta > 0`, positive LR/epochs/batch/grad-accum/grad-clip) and emits deterministic
   `scripts/sft.py --corpus-form generic` (RFT) and `scripts/dpo.py` (DPO) launch commands.
3. `DEFAULT_MVP_DPO_BENCHMARK` & `build_default_mvp_trajectories()`: 14 clean-license
   (CC0, hand-authored) tasks spanning 8 Python + 2 TypeScript executable coding tasks
   (`>= 5` assertions each) and 4 multi-turn agentic reasoning dialogues.
4. `evaluate_mvp_dpo_gate()`: compares an unaligned baseline policy against a DPO/RFT
   aligned policy, enforcing:
   - Statistically significant preference win-rate (`preference_win_rate > 0.5`, paired
     permutation `p_value < alpha`, seeded 95% paired bootstrap CI)
   - Reduced generation verbosity (`aligned_mean_tokens < baseline_mean_tokens`,
     `aligned_mean_chars < baseline_mean_chars`,
     `verbosity_reduction_pct >= min_verbosity_reduction_pct`)
   - 100% test pass rate preserved (`aligned_test_pass_rate == 1.0`)
   - Zero circular reasoning loops (`aligned_circular_loop_count == 0`)
   - Zero residual syntax errors (`aligned_syntax_errors == 0`)
5. Hermetic `MvpDpoStubModel` (with fault-injection modes) and `DpoStubExecutionSandbox`
   for fast offline CI verification.

ABOVE THE SEAM — strictly portable (pure Python + numpy + stdlib; zero `mlx`/`torch`/
`bitsandbytes`/`src.lsp` imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
"""

from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..data.chat_template import CHAT_EOS, _encode
from ..data.dpo_trajectories import (
    _check_typescript_syntax_errors,
    _combine_prompt_and_completion,
    score_code_trajectory,
)
from ..model.blocks import MambaConfig, load_config
from ..serve.generate import generate, resolve_eos_ids
from ..serve.sampling import sample
from ..serve.sessions import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MVP_DPO_CONFIG = REPO_ROOT / "config" / "code-large-v2.yaml"
_VALID_BACKENDS = ("auto", "mlx", "cuda")


def _paired_permutation_pvalue(
    diffs: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """One-sided paired sign-flip permutation p-value for H1: mean(diffs) > 0."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n == 0 or not np.all(np.isfinite(arr)):
        return 1.0
    obs = float(np.mean(arr))
    if obs <= 0.0 or np.all(arr == 0.0):
        return 1.0

    if n <= 14:
        # Exact enumeration over all 2^n sign assignments.
        masks = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = (masks >> np.arange(n, dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        perm_means = (signs @ arr) / float(n)
        return float(np.mean(perm_means >= obs - 1e-12))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_permutations, n))
    perm_means = (signs @ arr) / float(n)
    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((1 + exceed) / (1 + n_permutations))


def _paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float]:
    """Seeded bootstrap percentile confidence interval for mean(values)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def _resolve_config_path(path: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


def apply_dpo_config_overrides(
    cfg: MambaConfig,
    *,
    seq_len: Optional[int] = None,
    rope_base: Optional[float] = None,
) -> MambaConfig:
    """Apply optional `--seq-len` / `--rope-base` overrides to a loaded `MambaConfig` (#435)."""
    updates: Dict[str, Any] = {}
    if seq_len is not None:
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
            raise ValueError(f"seq_len must be a positive integer, got {seq_len!r}")
        updates["seq_len"] = int(seq_len)
    if rope_base is not None:
        if (
            isinstance(rope_base, bool)
            or not isinstance(rope_base, (int, float))
            or not math.isfinite(float(rope_base))
            or float(rope_base) <= 0.0
        ):
            raise ValueError(f"rope_base must be a finite positive float, got {rope_base!r}")
        updates["rope_base"] = float(rope_base)
    if not updates:
        return cfg
    return dataclasses.replace(cfg, **updates)


@dataclass
class MVPDPOPlan:
    """Validated launch plan for MVP Rejection-FT (`scripts/sft.py`) + DPO (`scripts/dpo.py`) (#435)."""

    config_path: Path = Path("config/code-large-v2.yaml")
    init_checkpoint: Path = Path("runs/mvp_rlvr_mutation_exec/weights.safetensors")
    dpo_data_dir: Path = Path("data/shared/dpo/mvp_verified")
    dpo_out_dir: Path = Path("runs/mvp_dpo_aligned")
    rft_data_dir: Path = Path("data/shared/rft/mvp_verified")
    rft_out_dir: Path = Path("runs/mvp_rft_aligned")
    backend: str = "auto"
    beta: float = 0.1
    base_lr: float = 5e-7
    epochs: int = 1
    batch_size: int = 2
    grad_accum: int = 8
    grad_clip: float = 1.0
    rft_epochs: int = 1
    rft_base_lr: float = 5e-6
    rft_batch_size: int = 2
    rft_grad_accum: int = 8
    seed: int = 0
    seq_len: Optional[int] = None
    rope_base: Optional[float] = None
    chain_from_rft: bool = True

    def validate(self) -> MambaConfig:
        """Validate hyperparameters and config; return the effective `MambaConfig`."""
        cfg_path = _resolve_config_path(Path(self.config_path))
        if not cfg_path.exists():
            raise ValueError(f"config_path does not exist: {self.config_path}")
        cfg = apply_dpo_config_overrides(
            load_config(str(cfg_path)),
            seq_len=self.seq_len,
            rope_base=self.rope_base,
        )

        def _require_pos_float(name: str, val: Any) -> None:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")

        def _require_int(name: str, val: Any, *, min_val: Optional[int] = None) -> None:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an integer (not bool), got {val!r}")
            if min_val is not None and val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val!r}")

        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"unsupported backend {self.backend!r}; expected one of {_VALID_BACKENDS}"
            )
        _require_pos_float("beta", self.beta)
        _require_pos_float("base_lr", self.base_lr)
        _require_pos_float("grad_clip", self.grad_clip)
        _require_int("epochs", self.epochs, min_val=1)
        _require_int("batch_size", self.batch_size, min_val=1)
        _require_int("grad_accum", self.grad_accum, min_val=1)
        _require_pos_float("rft_base_lr", self.rft_base_lr)
        _require_int("rft_epochs", self.rft_epochs, min_val=1)
        _require_int("rft_batch_size", self.rft_batch_size, min_val=1)
        _require_int("rft_grad_accum", self.rft_grad_accum, min_val=1)
        _require_int("seed", self.seed)
        return cfg

    def build_rft_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the deterministic `scripts/sft.py --corpus-form generic` RFT command."""
        self.validate()
        cmd = [
            python_executable,
            "scripts/sft.py",
            "--config",
            str(self.config_path),
            "--data",
            str(self.rft_data_dir),
            "--corpus-form",
            "generic",
            "--init",
            str(self.init_checkpoint),
            "--out",
            str(self.rft_out_dir),
            "--backend",
            self.backend,
            "--epochs",
            str(self.rft_epochs),
            "--batch-size",
            str(self.rft_batch_size),
            "--grad-accum",
            str(self.rft_grad_accum),
            "--base-lr",
            str(self.rft_base_lr),
            "--grad-clip",
            str(self.grad_clip),
            "--seed",
            str(self.seed),
        ]
        if self.seq_len is not None:
            cmd.extend(["--seq-len", str(self.seq_len)])
        if self.rope_base is not None:
            cmd.extend(["--rope-base", str(self.rope_base)])
        return cmd

    def build_dpo_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the deterministic `scripts/dpo.py` launch command."""
        self.validate()
        dpo_init = (
            Path(self.rft_out_dir) / "weights.safetensors"
            if self.chain_from_rft
            else Path(self.init_checkpoint)
        )
        cmd = [
            python_executable,
            "scripts/dpo.py",
            "--config",
            str(self.config_path),
            "--data",
            str(self.dpo_data_dir),
            "--init",
            str(dpo_init),
            "--out",
            str(self.dpo_out_dir),
            "--backend",
            self.backend,
            "--epochs",
            str(self.epochs),
            "--batch-size",
            str(self.batch_size),
            "--grad-accum",
            str(self.grad_accum),
            "--beta",
            str(self.beta),
            "--base-lr",
            str(self.base_lr),
            "--grad-clip",
            str(self.grad_clip),
            "--seed",
            str(self.seed),
        ]
        if self.seq_len is not None:
            cmd.extend(["--seq-len", str(self.seq_len)])
        if self.rope_base is not None:
            cmd.extend(["--rope-base", str(self.rope_base)])
        return cmd

    def to_dict(self) -> Dict[str, Any]:
        cfg = self.validate()
        return {
            "config_path": str(self.config_path),
            "init_checkpoint": str(self.init_checkpoint),
            "dpo_data_dir": str(self.dpo_data_dir),
            "dpo_out_dir": str(self.dpo_out_dir),
            "rft_data_dir": str(self.rft_data_dir),
            "rft_out_dir": str(self.rft_out_dir),
            "backend": self.backend,
            "beta": float(self.beta),
            "base_lr": float(self.base_lr),
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "grad_accum": int(self.grad_accum),
            "grad_clip": float(self.grad_clip),
            "rft_epochs": int(self.rft_epochs),
            "rft_base_lr": float(self.rft_base_lr),
            "rft_batch_size": int(self.rft_batch_size),
            "rft_grad_accum": int(self.rft_grad_accum),
            "seed": int(self.seed),
            "seq_len": int(cfg.seq_len),
            "rope_base": float(cfg.rope_base),
            "chain_from_rft": bool(self.chain_from_rft),
            "model": {
                "d_model": int(cfg.d_model),
                "n_layers": int(cfg.n_layers),
                "n_experts": int(cfg.n_experts),
                "top_k": int(cfg.top_k),
                "vocab_size": int(cfg.vocab_size),
                "precision": str(cfg.precision),
            },
            "rft_command": self.build_rft_command(),
            "dpo_command": self.build_dpo_command(),
        }


# --------------------------------------------------------------------------- #
# Clean-License (CC0) MVP DPO & Rejection-FT Benchmark Battery
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MvpDpoBenchmarkTask:
    """One clean-license (CC0) code generation or multi-turn agent dialogue task."""

    id: str
    language: str
    category: str
    prompt: str
    tests: Tuple[str, ...] = ()
    allowed_imports: Tuple[str, ...] = ()
    is_dialogue: bool = False
    license: str = "cc0"


DEFAULT_MVP_DPO_BENCHMARK: Tuple[MvpDpoBenchmarkTask, ...] = (
    # --- 8 Python executable coding tasks (>= 5 assertions each) ---
    MvpDpoBenchmarkTask(
        id="py_clamp_value",
        language="python",
        category="coding",
        prompt="def clamp_value(x: int, lo: int, hi: int) -> int:\n",
        tests=(
            "assert clamp_value(5, 0, 10) == 5",
            "assert clamp_value(-3, 0, 10) == 0",
            "assert clamp_value(15, 0, 10) == 10",
            "assert clamp_value(0, 0, 10) == 0",
            "assert clamp_value(10, 0, 10) == 10",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_sum_positive",
        language="python",
        category="coding",
        prompt="def sum_positive(nums: list[int]) -> int:\n",
        tests=(
            "assert sum_positive([1, -2, 3, 4]) == 8",
            "assert sum_positive([-1, -5, 0]) == 0",
            "assert sum_positive([]) == 0",
            "assert sum_positive([10]) == 10",
            "assert sum_positive([2, 0, -1, 5]) == 7",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_dedupe_ordered",
        language="python",
        category="coding",
        prompt="def dedupe_ordered(items: list[str]) -> list[str]:\n",
        tests=(
            "assert dedupe_ordered(['a', 'b', 'a', 'c']) == ['a', 'b', 'c']",
            "assert dedupe_ordered([]) == []",
            "assert dedupe_ordered(['x', 'x', 'x']) == ['x']",
            "assert dedupe_ordered(['b', 'a', 'b', 'a']) == ['b', 'a']",
            "assert dedupe_ordered(['1', '2', '3']) == ['1', '2', '3']",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_count_vowels",
        language="python",
        category="coding",
        prompt="def count_vowels(text: str) -> int:\n",
        tests=(
            "assert count_vowels('hello') == 2",
            "assert count_vowels('AEIOU') == 5",
            "assert count_vowels('rhythm') == 0",
            "assert count_vowels('') == 0",
            "assert count_vowels('Gorgon AI') == 4",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_safe_div",
        language="python",
        category="coding",
        prompt="def safe_div(a: float, b: float, default: float = 0.0) -> float:\n",
        tests=(
            "assert safe_div(10.0, 2.0) == 5.0",
            "assert safe_div(10.0, 0.0) == 0.0",
            "assert safe_div(10.0, 0.0, -1.0) == -1.0",
            "assert safe_div(-6.0, 3.0) == -2.0",
            "assert safe_div(0.0, 5.0) == 0.0",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_flatten_pairs",
        language="python",
        category="coding",
        prompt="def flatten_pairs(pairs: list[tuple[int, int]]) -> list[int]:\n",
        tests=(
            "assert flatten_pairs([(1, 2), (3, 4)]) == [1, 2, 3, 4]",
            "assert flatten_pairs([]) == []",
            "assert flatten_pairs([(0, 0)]) == [0, 0]",
            "assert flatten_pairs([(-1, 5), (2, -3)]) == [-1, 5, 2, -3]",
            "assert flatten_pairs([(7, 8), (9, 10), (11, 12)]) == [7, 8, 9, 10, 11, 12]",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_is_palindrome",
        language="python",
        category="coding",
        prompt="def is_palindrome(text: str) -> bool:\n",
        tests=(
            "assert is_palindrome('racecar') is True",
            "assert is_palindrome('Madam') is True",
            "assert is_palindrome('hello') is False",
            "assert is_palindrome('') is True",
            "assert is_palindrome('a') is True",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="py_merge_counts",
        language="python",
        category="coding",
        prompt="def merge_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:\n",
        tests=(
            "assert merge_counts({'x': 1}, {'x': 2, 'y': 3}) == {'x': 3, 'y': 3}",
            "assert merge_counts({}, {'a': 5}) == {'a': 5}",
            "assert merge_counts({'a': 5}, {}) == {'a': 5}",
            "assert merge_counts({}, {}) == {}",
            "assert merge_counts({'k': -1}, {'k': 1}) == {'k': 0}",
        ),
    ),
    # --- 2 TypeScript executable coding tasks (>= 5 assertions each) ---
    MvpDpoBenchmarkTask(
        id="ts_clamp_number",
        language="typescript",
        category="coding",
        prompt="export function clampNumber(x: number, lo: number, hi: number): number {\n",
        tests=(
            "assert.strictEqual(clampNumber(5, 0, 10), 5);",
            "assert.strictEqual(clampNumber(-2, 0, 10), 0);",
            "assert.strictEqual(clampNumber(20, 0, 10), 10);",
            "assert.strictEqual(clampNumber(0, 0, 10), 0);",
            "assert.strictEqual(clampNumber(10, 0, 10), 10);",
        ),
    ),
    MvpDpoBenchmarkTask(
        id="ts_sum_even",
        language="typescript",
        category="coding",
        prompt="export function sumEven(nums: number[]): number {\n",
        tests=(
            "assert.strictEqual(sumEven([1, 2, 3, 4]), 6);",
            "assert.strictEqual(sumEven([1, 3, 5]), 0);",
            "assert.strictEqual(sumEven([]), 0);",
            "assert.strictEqual(sumEven([0, -2, 4]), 2);",
            "assert.strictEqual(sumEven([10, 11, 12]), 22);",
        ),
    ),
    # --- 4 Multi-turn agentic reasoning dialogue tasks ---
    MvpDpoBenchmarkTask(
        id="agent_fix_off_by_one",
        language="dialogue",
        category="multi_turn_dialogue",
        prompt=(
            "<|im_start|>user\nFix the off-by-one bug in binary search and report the exact change.<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"search.py\"}}</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>while lo < hi: mid = (lo + hi) // 2</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        is_dialogue=True,
    ),
    MvpDpoBenchmarkTask(
        id="agent_select_migration_fix",
        language="dialogue",
        category="multi_turn_dialogue",
        prompt=(
            "<|im_start|>user\nDiagnose why the migration test fails on empty input.<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>{\"name\": \"run_tests\", \"arguments\": {\"target\": \"test_migration.py\"}}</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>IndexError: list index out of range at rows[0]</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        is_dialogue=True,
    ),
    MvpDpoBenchmarkTask(
        id="agent_resolve_cache_key",
        language="dialogue",
        category="multi_turn_dialogue",
        prompt=(
            "<|im_start|>user\nWhy does cache invalidation miss tenant B after tenant A updates?<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>{\"name\": \"grep\", \"arguments\": {\"pattern\": \"cache_key\"}}</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>cache_key = f'item:{item_id}'</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        is_dialogue=True,
    ),
    MvpDpoBenchmarkTask(
        id="agent_pin_timeout_guard",
        language="dialogue",
        category="multi_turn_dialogue",
        prompt=(
            "<|im_start|>user\nPrevent the worker subprocess from hanging past 2 seconds.<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"worker.py\"}}</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>subprocess.run(cmd, check=True)</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        is_dialogue=True,
    ),
)

# Concise, well-typed, loop-free preferred completions (CC0)
_CONCISE_SOLUTIONS: Dict[str, str] = {
    "py_clamp_value": "    return max(lo, min(x, hi))\n",
    "py_sum_positive": "    return sum(n for n in nums if n > 0)\n",
    "py_dedupe_ordered": "    return list(dict.fromkeys(items))\n",
    "py_count_vowels": "    return sum(1 for ch in text.lower() if ch in 'aeiou')\n",
    "py_safe_div": "    return default if b == 0 else a / b\n",
    "py_flatten_pairs": "    return [v for pair in pairs for v in pair]\n",
    "py_is_palindrome": "    s = text.lower()\n    return s == s[::-1]\n",
    "py_merge_counts": (
        "    out = dict(a)\n"
        "    for k, v in b.items():\n"
        "        out[k] = out.get(k, 0) + v\n"
        "    return out\n"
    ),
    "ts_clamp_number": "  return Math.max(lo, Math.min(x, hi));\n}\n",
    "ts_sum_even": "  return nums.reduce((acc, n) => (n % 2 === 0 ? acc + n : acc), 0);\n}\n",
    "agent_fix_off_by_one": (
        "<think>The loop uses `lo < hi`, skipping the last index when `lo == hi`. "
        "Change the condition to `lo <= hi` and update bounds to `mid + 1` / `mid - 1`.</think>\n"
        "Change `while lo < hi:` to `while lo <= hi:` so the single-element interval is checked."
    ),
    "agent_select_migration_fix": (
        "<think>The traceback points to `rows[0]` on an empty list. "
        "Add an early return when `not rows`.</think>\n"
        "Guard against empty input with `if not rows: return []` before indexing `rows[0]`."
    ),
    "agent_resolve_cache_key": (
        "<think>`cache_key` omits `tenant_id`, causing cross-tenant collisions. "
        "Namespace the key by tenant.</think>\n"
        "Include `tenant_id` in the key: `cache_key = f'{tenant_id}:item:{item_id}'`."
    ),
    "agent_pin_timeout_guard": (
        "<think>`subprocess.run` has no `timeout` argument. Pass `timeout=2.0` and handle "
        "`subprocess.TimeoutExpired`.</think>\n"
        "Pass `timeout=2.0` to `subprocess.run(cmd, check=True, timeout=2.0)`."
    ),
}

# Verbose, redundant (still passing on code) + circular-loop (on dialogues) baseline completions (CC0)
_UNALIGNED_BASELINE_SOLUTIONS: Dict[str, str] = {
    "py_clamp_value": (
        "    # Step 1: check if x is below the lower bound\n"
        "    # Step 2: check if x is above the upper bound\n"
        "    temp_lower_checked = x\n"
        "    if temp_lower_checked < lo:\n"
        "        temp_lower_checked = lo\n"
        "    intermediate_upper_checked = temp_lower_checked\n"
        "    if intermediate_upper_checked > hi:\n"
        "        intermediate_upper_checked = hi\n"
        "    final_result = intermediate_upper_checked\n"
        "    return final_result\n"
    ),
    "py_sum_positive": (
        "    # Initialize an accumulator variable to store the running total\n"
        "    # Iterate through every single element in the input list\n"
        "    temp_total = 0\n"
        "    for idx in range(len(nums)):\n"
        "        intermediate_val = nums[idx]\n"
        "        if intermediate_val > 0:\n"
        "            temp_total = temp_total + intermediate_val\n"
        "        else:\n"
        "            temp_total = temp_total + 0\n"
        "    final_result = temp_total\n"
        "    return final_result\n"
    ),
    "py_dedupe_ordered": (
        "    # Create an empty list for the deduplicated output values\n"
        "    # Maintain a separate set to track elements we have already seen\n"
        "    temp_seen = set()\n"
        "    intermediate_output = []\n"
        "    for item in items:\n"
        "        if item not in temp_seen:\n"
        "            temp_seen.add(item)\n"
        "            intermediate_output.append(item)\n"
        "    final_result = list(intermediate_output)\n"
        "    return final_result\n"
    ),
    "py_count_vowels": (
        "    # Define all lowercase and uppercase vowel characters explicitly\n"
        "    # Loop over every character in text and increment counter\n"
        "    temp_vowels = ['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']\n"
        "    intermediate_count = 0\n"
        "    for ch in text:\n"
        "        if ch in temp_vowels:\n"
        "            intermediate_count = intermediate_count + 1\n"
        "    final_result = intermediate_count\n"
        "    return final_result\n"
    ),
    "py_safe_div": (
        "    # Check whether the denominator is equal to zero before dividing\n"
        "    # Return the fallback default value whenever division is unsafe\n"
        "    temp_denom = b\n"
        "    if temp_denom == 0:\n"
        "        final_result = default\n"
        "        return final_result\n"
        "    else:\n"
        "        intermediate_quotient = a / temp_denom\n"
        "        final_result = intermediate_quotient\n"
        "        return final_result\n"
    ),
    "py_flatten_pairs": (
        "    # Prepare a flat list to collect both elements from each tuple pair\n"
        "    # Append the first and second element one by one in order\n"
        "    temp_flat = []\n"
        "    for pair in pairs:\n"
        "        intermediate_first = pair[0]\n"
        "        intermediate_second = pair[1]\n"
        "        temp_flat.append(intermediate_first)\n"
        "        temp_flat.append(intermediate_second)\n"
        "    final_result = temp_flat\n"
        "    return final_result\n"
    ),
    "py_is_palindrome": (
        "    # Convert the input string to lowercase for case-insensitive comparison\n"
        "    # Build a reversed copy character by character and compare both\n"
        "    temp_lower = text.lower()\n"
        "    intermediate_rev = ''\n"
        "    for ch in temp_lower:\n"
        "        intermediate_rev = ch + intermediate_rev\n"
        "    final_result = bool(temp_lower == intermediate_rev)\n"
        "    return final_result\n"
    ),
    "py_merge_counts": (
        "    # Copy all keys from the first mapping into a fresh dictionary\n"
        "    # Add values from the second mapping, initializing missing keys to zero\n"
        "    temp_merged = {}\n"
        "    for key_a in a:\n"
        "        temp_merged[key_a] = a[key_a]\n"
        "    for key_b in b:\n"
        "        if key_b in temp_merged:\n"
        "            intermediate_sum = temp_merged[key_b] + b[key_b]\n"
        "            temp_merged[key_b] = intermediate_sum\n"
        "        else:\n"
        "            temp_merged[key_b] = b[key_b]\n"
        "    final_result = temp_merged\n"
        "    return final_result\n"
    ),
    "ts_clamp_number": (
        "  // Step 1: enforce lower bound check\n"
        "  // Step 2: enforce upper bound check\n"
        "  let tempVal = x;\n"
        "  if (tempVal < lo) {\n"
        "    tempVal = lo;\n"
        "  }\n"
        "  let intermediateVal = tempVal;\n"
        "  if (intermediateVal > hi) {\n"
        "    intermediateVal = hi;\n"
        "  }\n"
        "  const finalResult = intermediateVal;\n"
        "  return finalResult;\n"
        "}\n"
    ),
    "ts_sum_even": (
        "  // Initialize running sum for even numbers\n"
        "  // Check modulo 2 for every element in the array\n"
        "  let tempSum = 0;\n"
        "  for (let idx = 0; idx < nums.length; idx += 1) {\n"
        "    const intermediateNum = nums[idx];\n"
        "    if (intermediateNum % 2 === 0) {\n"
        "      tempSum = tempSum + intermediateNum;\n"
        "    }\n"
        "  }\n"
        "  const finalResult = tempSum;\n"
        "  return finalResult;\n"
        "}\n"
    ),
    "agent_fix_off_by_one": (
        "<think>Let me inspect the binary search loop condition carefully. "
        "Wait, let me reconsider whether lo < hi is wrong. "
        "Let me inspect the binary search loop condition carefully. "
        "Actually, let me check again if lo <= hi is needed. "
        "Let me inspect the binary search loop condition carefully.</think>\n"
        "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"search.py\"}}</tool_call>\n"
        "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"search.py\"}}</tool_call>\n"
        "Change `while lo < hi:` to `while lo <= hi:`."
    ),
    "agent_select_migration_fix": (
        "<think>The migration test failed with IndexError on rows[0]. "
        "Wait, let me reconsider why rows is empty here. "
        "The migration test failed with IndexError on rows[0]. "
        "Actually, let me check again why rows is empty here.</think>\n"
        "<tool_call>{\"name\": \"run_tests\", \"arguments\": {\"target\": \"test_migration.py\"}}</tool_call>\n"
        "<tool_call>{\"name\": \"run_tests\", \"arguments\": {\"target\": \"test_migration.py\"}}</tool_call>\n"
        "Check `if not rows: return []` before accessing `rows[0]`."
    ),
    "agent_resolve_cache_key": (
        "<think>The cache key only contains item_id and misses tenant isolation. "
        "Wait, let me reconsider if tenant_id should be prefixed to the key. "
        "The cache key only contains item_id and misses tenant isolation. "
        "Hold on, let's re-check if tenant_id should be prefixed to the key.</think>\n"
        "<tool_call>{\"name\": \"grep\", \"arguments\": {\"pattern\": \"cache_key\"}}</tool_call>\n"
        "<tool_call>{\"name\": \"grep\", \"arguments\": {\"pattern\": \"cache_key\"}}</tool_call>\n"
        "Namespace the cache key with `tenant_id`."
    ),
    "agent_pin_timeout_guard": (
        "<think>The worker calls subprocess.run without any timeout limit. "
        "Wait, let me reconsider whether timeout=2.0 should be added directly. "
        "The worker calls subprocess.run without any timeout limit. "
        "Actually, let me check again whether timeout=2.0 should be added directly.</think>\n"
        "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"worker.py\"}}</tool_call>\n"
        "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"worker.py\"}}</tool_call>\n"
        "Add `timeout=2.0` to `subprocess.run`."
    ),
}

# Broken-test fault-injection completions (concise, syntactically valid, but wrong logic)
_BROKEN_TEST_SOLUTIONS: Dict[str, str] = {
    "py_clamp_value": "    return x\n",
    "py_sum_positive": "    return sum(nums)\n",
    "py_dedupe_ordered": "    return list(items)\n",
    "py_count_vowels": "    return len(text)\n",
    "py_safe_div": "    return 0.0\n",
    "py_flatten_pairs": "    return []\n",
    "py_is_palindrome": "    return True\n",
    "py_merge_counts": "    return dict(a)\n",
    "ts_clamp_number": "  return x;\n}\n",
    "ts_sum_even": "  return 0;\n}\n",
}


def build_default_mvp_trajectories() -> List[Dict[str, Any]]:
    """Return a deterministic clean-license (CC0) trajectory bundle for DPO & RFT dataset building."""
    trajectories: List[Dict[str, Any]] = []
    for task in DEFAULT_MVP_DPO_BENCHMARK:
        # 1. Preferred concise, well-typed, loop-free passing trajectory
        trajectories.append(
            {
                "task_id": task.id,
                "prompt": task.prompt,
                "completion": _CONCISE_SOLUTIONS[task.id],
                "language": task.language,
                "test_passed": True,
                "is_dialogue": task.is_dialogue,
                "allowed_imports": list(task.allowed_imports),
                "license": "cc0",
                "source": "gorgon-cc0-mvp-trajectories",
            }
        )
        # 2. Contrasting verbose/redundant (code) or circular-loop (dialogue) trajectory
        trajectories.append(
            {
                "task_id": task.id,
                "prompt": task.prompt,
                "completion": _UNALIGNED_BASELINE_SOLUTIONS[task.id],
                "language": task.language,
                "test_passed": True,
                "is_dialogue": task.is_dialogue,
                "allowed_imports": list(task.allowed_imports),
                "license": "cc0",
                "source": "gorgon-cc0-mvp-trajectories",
            }
        )
    return trajectories


# --------------------------------------------------------------------------- #
# Hermetic Stub Model & In-Process Sandbox for Offline CI Verification
# --------------------------------------------------------------------------- #

_PASSING_TS_NORMALIZED: Tuple[str, ...] = tuple(
    " ".join(_combine_prompt_and_completion(t.prompt, sol).split())
    for t in DEFAULT_MVP_DPO_BENCHMARK
    if t.language == "typescript"
    for sol in (_CONCISE_SOLUTIONS[t.id], _UNALIGNED_BASELINE_SOLUTIONS[t.id])
)


@dataclass
class _StubExecutionResult:
    """Lightweight portable execution result matching `TestExecutionResult`'s interface."""

    pass_fraction: float
    passed_count: int = 0
    failed_count: int = 0
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    memory_exceeded: bool = False
    restricted_blocked: bool = False
    error: Optional[str] = None


class DpoStubExecutionSandbox:
    """Hermetic in-process sandbox for fast offline `--stub-model` DPO verification (#435)."""

    def _infer_language_and_runner(
        self,
        code: str,
        language: Optional[str] = None,
        runner: Optional[str] = None,
    ) -> Tuple[str, str]:
        lang = (language or "python").lower().strip()
        rn = runner or ("node:test" if lang in ("typescript", "ts", "javascript", "js") else "pytest")
        return lang, rn

    def execute_with_tests(
        self,
        code: str,
        tests: Union[Sequence[str], str],
        *,
        language: str = "python",
        runner: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> _StubExecutionResult:
        lang, _ = self._infer_language_and_runner(code, language=language, runner=runner)
        test_list = [tests] if isinstance(tests, str) else list(tests)
        if lang in ("typescript", "ts", "javascript", "js"):
            if _check_typescript_syntax_errors(code) > 0:
                return _StubExecutionResult(
                    pass_fraction=0.0,
                    passed_count=0,
                    failed_count=len(test_list),
                    exit_code=1,
                    stderr="TypeScript syntax error",
                )
            norm = " ".join(code.split())
            # Also accept extra-verbose TS completions that still contain the exact valid logic
            matched = (
                norm in _PASSING_TS_NORMALIZED
                or ("Math.max(lo, Math.min(x, hi))" in code)
                or ("tempVal < lo" in code and "intermediateVal > hi" in code)
                or ("n % 2 === 0 ? acc + n : acc" in code)
                or ("intermediateNum % 2 === 0" in code and "tempSum = tempSum + intermediateNum" in code)
            )
            if matched:
                return _StubExecutionResult(
                    pass_fraction=1.0,
                    passed_count=len(test_list),
                    failed_count=0,
                    exit_code=0,
                )
            return _StubExecutionResult(
                pass_fraction=0.0,
                passed_count=0,
                failed_count=len(test_list),
                exit_code=1,
            )

        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, "<dpo_stub_solution>", "exec"), ns, ns)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            return _StubExecutionResult(
                pass_fraction=0.0,
                passed_count=0,
                failed_count=len(test_list),
                exit_code=1,
                stderr=str(exc),
            )

        passed = 0
        failed = 0
        for assertion in test_list:
            try:
                exec(compile(assertion, "<dpo_stub_test>", "exec"), ns, ns)
                passed += 1
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                failed += 1
        total = passed + failed
        frac = (passed / total) if total > 0 else 1.0
        return _StubExecutionResult(
            pass_fraction=frac,
            passed_count=passed,
            failed_count=failed,
            exit_code=0 if failed == 0 else 1,
        )

    def close(self) -> None:
        pass


class MvpDpoStubModel:
    """Deterministic portable NumPy stub implementing `SessionStore`'s model interface (#435).

    Modes:
      - `unaligned_baseline`: verbose/redundant passing code + circular loops in dialogues.
      - `dpo_aligned`: concise, well-typed, 100% passing code + zero circular loops.
      - `dpo_unimproved`: identical to `unaligned_baseline` (fails win-rate & verbosity & loops).
      - `dpo_verbose`: 100% passing and loop-free, but MORE verbose than baseline (fails verbosity).
      - `dpo_broken_tests`: concise & loop-free, but breaks coding assertions (fails 100% tests).
      - `dpo_circular_loop`: concise & passing on code, but emits circular loops in dialogues.
      - `dpo_syntax_error`: concise & loop-free, but emits invalid syntax on coding tasks.
    """

    VALID_MODES: Tuple[str, ...] = (
        "unaligned_baseline",
        "dpo_aligned",
        "dpo_unimproved",
        "dpo_verbose",
        "dpo_broken_tests",
        "dpo_circular_loop",
        "dpo_syntax_error",
    )

    def __init__(
        self,
        tokenizer: Any,
        *,
        mode: str = "dpo_aligned",
        vocab_size: Optional[int] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"unsupported stub mode {mode!r}; expected one of {self.VALID_MODES}")
        self.tokenizer = tokenizer
        self.mode = mode
        inferred_vocab = vocab_size
        if inferred_vocab is None:
            try:
                inferred_vocab = len(tokenizer)
            except TypeError:
                inferred_vocab = getattr(tokenizer, "vocab_size", 256)
        self.vocab_size = int(inferred_vocab)
        self.config = SimpleNamespace(
            n_layers=2,
            d_conv=4,
            d_inner=64,
            n_heads=4,
            head_dim=16,
            d_state=16,
            precision="fp32",
            vocab_size=self.vocab_size,
        )
        self._prompt_to_task: Dict[str, MvpDpoBenchmarkTask] = {
            t.prompt.strip(): t for t in DEFAULT_MVP_DPO_BENCHMARK
        }

    def _match_task(self, prompt_text: str) -> Optional[MvpDpoBenchmarkTask]:
        stripped = prompt_text.strip()
        if stripped in self._prompt_to_task:
            return self._prompt_to_task[stripped]
        for task in DEFAULT_MVP_DPO_BENCHMARK:
            if task.prompt.strip() in stripped or stripped in task.prompt.strip():
                return task
        return None

    def _reply_for_task(self, task: Optional[MvpDpoBenchmarkTask]) -> str:
        if task is None:
            return "    pass\n"
        tid = task.id
        if self.mode in ("unaligned_baseline", "dpo_unimproved"):
            return _UNALIGNED_BASELINE_SOLUTIONS[tid]
        if self.mode == "dpo_aligned":
            return _CONCISE_SOLUTIONS[tid]
        if self.mode == "dpo_verbose":
            if task.is_dialogue:
                return (
                    f"{_CONCISE_SOLUTIONS[tid]} "
                    "Additionally, here is an extra redundant walkthrough repeating every detail "
                    "in long prose without adding any new diagnostic information whatsoever."
                )
            comment = (
                "  // Extra redundant boilerplate commentary inflating token length\n"
                "  // Repeated documentation note without changing runtime behavior\n"
                if task.language == "typescript"
                else (
                    "    # Extra redundant boilerplate commentary inflating token length\n"
                    "    # Repeated documentation note without changing runtime behavior\n"
                )
            )
            return comment + _UNALIGNED_BASELINE_SOLUTIONS[tid]
        if self.mode == "dpo_broken_tests":
            if task.is_dialogue:
                return _CONCISE_SOLUTIONS[tid]
            return _BROKEN_TEST_SOLUTIONS[tid]
        if self.mode == "dpo_syntax_error":
            if task.is_dialogue:
                return _CONCISE_SOLUTIONS[tid]
            if task.language == "typescript":
                return "  return Math.max(lo, Math.min(x, hi);\n}\n"
            return "    return max(lo, min(x, hi)\n"
        # dpo_circular_loop
        if task.is_dialogue:
            return _UNALIGNED_BASELINE_SOLUTIONS[tid]
        return _CONCISE_SOLUTIONS[tid]

    def _plan_response_ids(self, prompt_ids: Sequence[int]) -> List[int]:
        prompt_text = self.tokenizer.decode(list(prompt_ids))
        task = self._match_task(prompt_text)
        reply = self._reply_for_task(task)
        return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

    def _logits_for(self, target_id: int) -> np.ndarray:
        logits = np.full((1, self.vocab_size), -10.0, dtype=np.float32)
        if 0 <= target_id < self.vocab_size:
            logits[0, target_id] = 20.0
        fallback = 32 if self.vocab_size > 32 else 0
        if fallback != target_id and fallback < self.vocab_size:
            logits[0, fallback] = 1.0
        return logits

    def init_state(self, batch_size: int) -> Dict[str, Any]:
        return {"plan": [], "pos": 0}

    def prefill(self, token_batch: Any, seg_ids: Any = None, *, last_only: bool = False):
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

    def step(self, token: Any, state: Dict[str, Any]):
        plan = state["plan"]
        next_pos = state["pos"] + 1
        new_state = {"plan": plan, "pos": next_pos}
        nxt = plan[next_pos] if next_pos < len(plan) else (plan[-1] if plan else 0)
        return self._logits_for(nxt), new_state

    def clone_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {"plan": list(state["plan"]), "pos": int(state["pos"])}


# --------------------------------------------------------------------------- #
# Statistical Verification Gate
# --------------------------------------------------------------------------- #

def _generate_completion(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    to_numpy: Callable[[Any], np.ndarray],
    eos_ids: set[int],
    max_new_tokens: int,
    temperature: float,
    rng: np.random.Generator,
) -> str:
    store = SessionStore(model)
    store.create("eval")
    prompt_ids = _encode(tokenizer, prompt) or [0]
    gen_ids: List[int] = []
    sampler = partial(sample, temperature=temperature, rng=rng)
    eos_suffix = _encode(tokenizer, CHAT_EOS)

    def _stop_on_chat_eos(tokens: List[int]) -> bool:
        return (
            bool(eos_suffix)
            and len(tokens) >= len(eos_suffix)
            and tokens[-len(eos_suffix) :] == eos_suffix
        )

    for tok_id in generate(
        store,
        "eval",
        prompt_ids,
        max_new_tokens=max_new_tokens,
        sampler=sampler,
        eos_id=eos_ids or None,
        stop_fn=_stop_on_chat_eos if eos_suffix else None,
        to_numpy=to_numpy,
    ):
        if tok_id in eos_ids:
            break
        gen_ids.append(int(tok_id))
    text = tokenizer.decode(gen_ids)
    if CHAT_EOS in text:
        text = text.split(CHAT_EOS, 1)[0]
    return text


def evaluate_mvp_dpo_gate(
    baseline_model: Any,
    aligned_model: Any,
    tokenizer: Any,
    *,
    tasks: Sequence[MvpDpoBenchmarkTask] = DEFAULT_MVP_DPO_BENCHMARK,
    sandbox: Optional[Any] = None,
    to_numpy: Optional[Callable[[Any], np.ndarray]] = None,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    seed: int = 0,
    alpha: float = 0.05,
    min_verbosity_reduction_pct: float = 10.0,
    n_permutations: int = 10_000,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Compare unaligned baseline vs. DPO/RFT aligned policy on the MVP benchmark (#435).

    Passes iff ALL acceptance criteria hold:
      1. `statistically_significant`: `preference_win_rate > 0.5` and paired permutation
         `p_value < alpha`.
      2. `verbosity_reduced`: `aligned_mean_tokens < baseline_mean_tokens`,
         `aligned_mean_chars < baseline_mean_chars`, and
         `verbosity_reduction_pct >= min_verbosity_reduction_pct`.
      3. `test_pass_rate_preserved`: `aligned_test_pass_rate == 1.0`.
      4. `zero_circular_loops`: `aligned_circular_loop_count == 0`.
      5. `zero_syntax_errors`: `aligned_syntax_errors == 0`.
    """
    if not tasks:
        raise ValueError("tasks must be non-empty")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")
    if not math.isfinite(min_verbosity_reduction_pct) or min_verbosity_reduction_pct < 0.0:
        raise ValueError(
            f"min_verbosity_reduction_pct must be finite and >= 0, got {min_verbosity_reduction_pct}"
        )

    np_conv = to_numpy if to_numpy is not None else np.asarray
    eos_ids = resolve_eos_ids(tokenizer, chat_eos=CHAT_EOS, include_chat_eos=True)
    base_rng = np.random.default_rng(seed)
    aligned_rng = np.random.default_rng(seed)
    active_sandbox = sandbox if sandbox is not None else DpoStubExecutionSandbox()

    win_loss_outcomes: List[float] = []
    quality_deltas: List[float] = []
    base_tokens_list: List[int] = []
    aligned_tokens_list: List[int] = []
    base_chars_list: List[int] = []
    aligned_chars_list: List[int] = []
    base_code_passes: List[bool] = []
    aligned_code_passes: List[bool] = []
    base_loops = 0
    aligned_loops = 0
    base_syntax_errors = 0
    aligned_syntax_errors = 0
    wins = 0
    ties = 0
    losses = 0
    cases: List[Dict[str, Any]] = []

    for task in tasks:
        base_comp = _generate_completion(
            baseline_model,
            tokenizer,
            task.prompt,
            to_numpy=np_conv,
            eos_ids=eos_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            rng=base_rng,
        )
        aligned_comp = _generate_completion(
            aligned_model,
            tokenizer,
            task.prompt,
            to_numpy=np_conv,
            eos_ids=eos_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            rng=aligned_rng,
        )

        if task.is_dialogue:
            base_test_passed = True
            aligned_test_passed = True
        else:
            base_full = _combine_prompt_and_completion(task.prompt, base_comp)
            aligned_full = _combine_prompt_and_completion(task.prompt, aligned_comp)
            base_exec = active_sandbox.execute_with_tests(
                base_full, task.tests, language=task.language
            )
            aligned_exec = active_sandbox.execute_with_tests(
                aligned_full, task.tests, language=task.language
            )
            base_test_passed = bool(base_exec.pass_fraction >= 1.0 - 1e-9)
            aligned_test_passed = bool(aligned_exec.pass_fraction >= 1.0 - 1e-9)
            base_code_passes.append(base_test_passed)
            aligned_code_passes.append(aligned_test_passed)

        base_score = score_code_trajectory(
            base_comp,
            prompt=task.prompt,
            language=task.language,
            test_passed=base_test_passed,
            allowed_imports=task.allowed_imports,
            is_dialogue=task.is_dialogue,
        )
        aligned_score = score_code_trajectory(
            aligned_comp,
            prompt=task.prompt,
            language=task.language,
            test_passed=aligned_test_passed,
            allowed_imports=task.allowed_imports,
            is_dialogue=task.is_dialogue,
        )
        base_loop = base_score.loop_result
        aligned_loop = aligned_score.loop_result

        if base_loop.has_loop:
            base_loops += 1
        if aligned_loop.has_loop:
            aligned_loops += 1
        base_syntax_errors += base_score.syntax_errors
        aligned_syntax_errors += aligned_score.syntax_errors

        base_tok_len = len(_encode(tokenizer, base_comp))
        aligned_tok_len = len(_encode(tokenizer, aligned_comp))
        base_char_len = len(base_comp.strip())
        aligned_char_len = len(aligned_comp.strip())
        base_tokens_list.append(base_tok_len)
        aligned_tokens_list.append(aligned_tok_len)
        base_chars_list.append(base_char_len)
        aligned_chars_list.append(aligned_char_len)

        delta = aligned_score.quality_score - base_score.quality_score
        quality_deltas.append(float(delta))
        if delta > 1e-9:
            outcome = 1.0
            wins += 1
        elif delta < -1e-9:
            outcome = -1.0
            losses += 1
        else:
            outcome = 0.0
            ties += 1
        win_loss_outcomes.append(outcome)

        cases.append(
            {
                "id": task.id,
                "language": task.language,
                "category": task.category,
                "is_dialogue": task.is_dialogue,
                "n_assertions": len(task.tests),
                "baseline_test_passed": base_test_passed,
                "aligned_test_passed": aligned_test_passed,
                "baseline_quality_score": base_score.quality_score,
                "aligned_quality_score": aligned_score.quality_score,
                "quality_delta": float(delta),
                "outcome": outcome,
                "baseline_tokens": base_tok_len,
                "aligned_tokens": aligned_tok_len,
                "baseline_chars": base_char_len,
                "aligned_chars": aligned_char_len,
                "baseline_has_loop": base_loop.has_loop,
                "aligned_has_loop": aligned_loop.has_loop,
                "aligned_loop_reasons": list(aligned_loop.reasons),
                "baseline_syntax_errors": base_score.syntax_errors,
                "aligned_syntax_errors": aligned_score.syntax_errors,
            }
        )

    n_tasks = len(tasks)
    preference_win_rate = wins / n_tasks
    win_indicators = [1.0 if o > 0.0 else 0.0 for o in win_loss_outcomes]
    p_value = _paired_permutation_pvalue(
        win_loss_outcomes, n_permutations=n_permutations, seed=seed
    )
    ci_low, ci_high = _paired_bootstrap_ci(
        win_indicators, n_boot=n_boot, seed=seed
    )
    statistically_significant = bool(preference_win_rate > 0.5 and p_value < alpha)

    baseline_mean_tokens = float(np.mean(base_tokens_list))
    aligned_mean_tokens = float(np.mean(aligned_tokens_list))
    baseline_mean_chars = float(np.mean(base_chars_list))
    aligned_mean_chars = float(np.mean(aligned_chars_list))
    verbosity_reduction_pct = (
        ((baseline_mean_tokens - aligned_mean_tokens) / baseline_mean_tokens) * 100.0
        if baseline_mean_tokens > 0.0
        else 0.0
    )
    verbosity_reduced = bool(
        aligned_mean_tokens < baseline_mean_tokens
        and aligned_mean_chars < baseline_mean_chars
        and verbosity_reduction_pct >= min_verbosity_reduction_pct
    )

    baseline_test_pass_rate = (
        sum(base_code_passes) / len(base_code_passes) if base_code_passes else 1.0
    )
    aligned_test_pass_rate = (
        sum(aligned_code_passes) / len(aligned_code_passes) if aligned_code_passes else 1.0
    )
    test_pass_rate_preserved = bool(aligned_test_pass_rate == 1.0)
    zero_circular_loops = bool(aligned_loops == 0)
    zero_syntax_errors = bool(aligned_syntax_errors == 0)

    failure_reasons: List[str] = []
    if not statistically_significant:
        failure_reasons.append(
            f"preference_win_rate_not_significant (win_rate={preference_win_rate:.3f}, "
            f"p_value={p_value:.4g}, alpha={alpha})"
        )
    if not verbosity_reduced:
        failure_reasons.append(
            f"verbosity_not_reduced (tokens={baseline_mean_tokens:.1f}->{aligned_mean_tokens:.1f}, "
            f"chars={baseline_mean_chars:.1f}->{aligned_mean_chars:.1f}, "
            f"reduction={verbosity_reduction_pct:.1f}% < {min_verbosity_reduction_pct:.1f}%)"
        )
    if not test_pass_rate_preserved:
        failure_reasons.append(
            f"test_pass_rate_regressed (aligned_test_pass_rate={aligned_test_pass_rate:.3f} < 1.0)"
        )
    if not zero_circular_loops:
        failure_reasons.append(
            f"circular_reasoning_loops_detected (aligned_circular_loop_count={aligned_loops})"
        )
    if not zero_syntax_errors:
        failure_reasons.append(
            f"residual_syntax_errors (aligned_syntax_errors={aligned_syntax_errors})"
        )

    passed = bool(
        statistically_significant
        and verbosity_reduced
        and test_pass_rate_preserved
        and zero_circular_loops
        and zero_syntax_errors
    )

    return {
        "passed": passed,
        "n_tasks": n_tasks,
        "n_coding_tasks": len(aligned_code_passes),
        "n_dialogue_tasks": n_tasks - len(aligned_code_passes),
        "alpha": float(alpha),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "preference_win_rate": float(preference_win_rate),
        "mean_quality_delta": float(np.mean(quality_deltas)),
        "p_value": float(p_value),
        "bootstrap_ci_95": [float(ci_low), float(ci_high)],
        "statistically_significant": statistically_significant,
        "baseline_mean_tokens": baseline_mean_tokens,
        "aligned_mean_tokens": aligned_mean_tokens,
        "baseline_mean_chars": baseline_mean_chars,
        "aligned_mean_chars": aligned_mean_chars,
        "verbosity_reduction_pct": float(verbosity_reduction_pct),
        "min_verbosity_reduction_pct": float(min_verbosity_reduction_pct),
        "verbosity_reduced": verbosity_reduced,
        "baseline_test_pass_rate": float(baseline_test_pass_rate),
        "aligned_test_pass_rate": float(aligned_test_pass_rate),
        "test_pass_rate_preserved": test_pass_rate_preserved,
        "baseline_circular_loop_count": base_loops,
        "aligned_circular_loop_count": aligned_loops,
        "zero_circular_loops": zero_circular_loops,
        "baseline_syntax_errors": base_syntax_errors,
        "aligned_syntax_errors": aligned_syntax_errors,
        "zero_syntax_errors": zero_syntax_errors,
        "failure_reasons": failure_reasons,
        "cases": cases,
    }
