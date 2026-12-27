"""MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward (#434).

Coordinates:
1. `apply_rlvr_config_overrides()`: applies optional `--seq-len` / `--rope-base` scaling
   overrides to `MambaConfig` (`config/code-large-v2.yaml`) without duplicating YAML configs.
2. `MVPRLVRPlan`: validates MVP RLVR plans targeting `config/code-large-v2.yaml` with mandatory
   KL divergence regularization (`beta > 0`, `track_kl=True`, `max_kl_threshold > 0`),
   anti-reward-hacking (`hatches != "none"`), `ignore_module_resolution=False`, and positive
   AST mutation parameters, emitting deterministic `scripts/rlvr.py --reward mutation-exec-lsp`
   launch commands.
3. `DEFAULT_MVP_RLVR_BENCHMARK` + `build_mvp_rlvr_problem_set()`: 12 clean-license (CC0,
   hand-authored) independent Python & TypeScript coding tasks with `>= 5` assertions each,
   covering conditionals, arithmetic, and boundary conditions so AST mutation testing generates
   killable mutants.
4. `evaluate_mvp_rlvr_gate()`: compares an SFT baseline policy against an RLVR policy on the
   independent coding benchmark battery, enforcing:
   - Statistically significant functional `pass@1` improvement (`pass_at_1_delta > 0`,
     paired permutation `p_value < alpha`, seeded 95% paired bootstrap CI)
   - AST mutation score non-regression (`rlvr_mean_mutation_score >= baseline_mean_mutation_score`)
   - Zero residual syntax errors (`rlvr_syntax_errors == 0`)
   - Zero residual hallucinated imports (`rlvr_hallucinated_imports == 0`)
   - Finite bounded KL divergence (`kl_stable == True`)
   - Zero reward hacking / degeneracy (`reward_hacking_passed == True`)
5. Hermetic `MvpRlvrStubModel` and `StubExecutionSandbox` for offline CI verification.

ABOVE THE SEAM — strictly portable (pure Python + numpy + stdlib; zero `mlx`/`torch`/
`bitsandbytes` imports; TypeScript LSP oracle is initialized lazily only on TypeScript paths).
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..data.chat_template import CHAT_EOS, _encode
from ..model.blocks import MambaConfig, load_config
from ..serve.generate import generate, resolve_eos_ids
from ..serve.sampling import sample
from ..serve.sessions import SessionStore
from .verifiers.core import _HATCH_MODES
from .verifiers.execution import (
    MutationExecutionLspVerifier,
    TestExecutionResult,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MVP_RLVR_CONFIG = REPO_ROOT / "config" / "code-large-v2.yaml"

_VALID_BACKENDS = ("auto", "mlx", "cuda")
_VALID_TOKENIZERS = ("auto", "m12", "qwen3", "qwen25", "olmo", "starcoder2")
_VALID_ORACLES = ("ts", "opengrep", "both")
_VALID_KL_ESTIMATORS = ("schulman", "log_ratio")


def _resolve_config_path(path: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


def apply_rlvr_config_overrides(
    cfg: MambaConfig,
    *,
    seq_len: Optional[int] = None,
    rope_base: Optional[float] = None,
) -> MambaConfig:
    """Apply optional `--seq-len` / `--rope-base` overrides to a loaded `MambaConfig` (#434)."""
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
class MVPRLVRPlan:
    """Validated launch plan for MVP Large-Scale RLVR via `scripts/rlvr.py` (#434)."""

    config_path: Path = Path("config/code-large-v2.yaml")
    init_checkpoint: Path = Path("runs/mvp_sft_32k/weights.safetensors")
    problems_path: Path = Path("data/shared/rlvr/mvp_coding_train.jsonl")
    out_dir: Path = Path("runs/mvp_rlvr_mutation_exec")
    ref_checkpoint: Optional[Path] = None
    backend: str = "auto"
    tokenizer: str = "m12"
    oracle: str = "ts"
    require_lsp_oracle: bool = False
    ignore_module_resolution: bool = False
    hatches: str = "superset"
    mutation_gamma: float = 0.5
    max_mutants: int = 10
    exec_timeout_s: float = 2.0
    exec_memory_mb: int = 256
    diag_clean_bonus: float = 0.5
    syntax_penalty: float = 0.50
    hallucinated_import_penalty: float = 0.45
    beta: float = 0.04
    track_kl: bool = True
    kl_estimator: str = "schulman"
    max_kl_threshold: float = 0.5
    use_gspo: bool = True
    use_sapo: bool = False
    use_r3: bool = True
    dapo_filter: bool = True
    normalize_std: bool = True
    use_greso: bool = False
    greso_probe_rate: float = 0.1
    use_ar3po: bool = False
    ar3po_k_min: int = 4
    ar3po_k_max: int = 16
    dr_grpo: bool = False
    length_curriculum: Optional[str] = None
    async_verifier_queue: bool = False
    async_queue_size: int = 8
    max_staleness: int = 1
    use_tis: bool = False
    tis_cap: float = 2.0
    track_router_drift: bool = False
    group_size: int = 8
    steps: int = 500
    lr: float = 1e-6
    temperature: float = 1.0
    top_k: int = 50
    max_new_tokens: int = 512
    ckpt_every: int = 50
    ckpt_every_minutes: Optional[float] = 15.0
    r2_ckpt_uri: Optional[str] = None
    log_every: int = 10
    verifier_workers: int = 4
    seed: int = 0
    seq_len: Optional[int] = None
    rope_base: Optional[float] = None
    enforce_kl_stability: bool = True
    enforce_anti_hacking: bool = True
    enforce_post_sft: bool = True
    rollout_server: Optional[str] = None
    rollout_colocated_sleep: bool = False
    rollout_weight_dir: Optional[Path] = None

    def validate(self) -> MambaConfig:
        """Validate hyperparameters, KL/anti-hacking guards, and config; return `MambaConfig`."""
        cfg_path = _resolve_config_path(Path(self.config_path))
        if not cfg_path.exists():
            raise ValueError(f"config_path does not exist: {self.config_path}")
        cfg = apply_rlvr_config_overrides(
            load_config(str(cfg_path)),
            seq_len=self.seq_len,
            rope_base=self.rope_base,
        )

        def _require_float(
            name: str, val: Any, *, min_val: float, strict_gt: bool = False
        ) -> None:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or (val <= min_val if strict_gt else val < min_val)
            ):
                op = ">" if strict_gt else ">="
                raise ValueError(f"{name} must be finite and {op} {min_val}, got {val!r}")

        def _require_int(name: str, val: Any, *, min_val: Optional[int] = None) -> None:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an integer (not bool), got {val!r}")
            if min_val is not None and val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val!r}")

        _require_float("beta", self.beta, min_val=0.0, strict_gt=True)
        if self.enforce_kl_stability and not self.track_kl:
            raise ValueError(
                "track_kl=False is disallowed when enforce_kl_stability=True; "
                "KL divergence telemetry is required for MVP RLVR"
            )
        _require_float("max_kl_threshold", self.max_kl_threshold, min_val=0.0, strict_gt=True)
        if self.hatches not in _HATCH_MODES:
            raise ValueError(
                f"unsupported hatches mode {self.hatches!r}; expected one of {_HATCH_MODES}"
            )
        if self.enforce_anti_hacking and self.hatches == "none":
            raise ValueError(
                "hatches='none' is disallowed when enforce_anti_hacking=True; "
                "use 'superset' or 'directives'"
            )
        _require_float("mutation_gamma", self.mutation_gamma, min_val=0.0, strict_gt=True)
        _require_int("max_mutants", self.max_mutants, min_val=1)
        _require_float("exec_timeout_s", self.exec_timeout_s, min_val=0.0, strict_gt=True)
        _require_int("exec_memory_mb", self.exec_memory_mb, min_val=1)
        _require_float("diag_clean_bonus", self.diag_clean_bonus, min_val=0.0)
        _require_float("syntax_penalty", self.syntax_penalty, min_val=0.0)
        _require_float(
            "hallucinated_import_penalty", self.hallucinated_import_penalty, min_val=0.0
        )
        _require_int("group_size", self.group_size, min_val=2)
        _require_int("steps", self.steps, min_val=1)
        _require_float("lr", self.lr, min_val=0.0, strict_gt=True)
        _require_float("temperature", self.temperature, min_val=0.0, strict_gt=True)
        if self.use_gspo and self.use_sapo:
            raise ValueError("use_gspo and use_sapo are mutually exclusive")
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"unsupported backend {self.backend!r}; expected one of {_VALID_BACKENDS}"
            )
        if self.tokenizer not in _VALID_TOKENIZERS:
            raise ValueError(
                f"unsupported tokenizer {self.tokenizer!r}; expected one of {_VALID_TOKENIZERS}"
            )
        if self.oracle not in _VALID_ORACLES:
            raise ValueError(
                f"unsupported oracle {self.oracle!r}; expected one of {_VALID_ORACLES}"
            )
        if self.kl_estimator not in _VALID_KL_ESTIMATORS:
            raise ValueError(
                f"unsupported kl_estimator {self.kl_estimator!r}; expected one of {_VALID_KL_ESTIMATORS}"
            )
        _require_int("max_new_tokens", self.max_new_tokens, min_val=1)
        _require_int("log_every", self.log_every, min_val=1)
        _require_int("ckpt_every", self.ckpt_every, min_val=0)
        if self.ckpt_every_minutes is not None:
            _require_float("ckpt_every_minutes", self.ckpt_every_minutes, min_val=0.0, strict_gt=True)
        _require_float("greso_probe_rate", self.greso_probe_rate, min_val=0.0)
        if self.greso_probe_rate > 1.0:
            raise ValueError(f"greso_probe_rate must be <= 1.0, got {self.greso_probe_rate}")
        _require_int("ar3po_k_min", self.ar3po_k_min, min_val=2)
        _require_int("ar3po_k_max", self.ar3po_k_max, min_val=self.ar3po_k_min)
        if self.length_curriculum is not None:
            from .grpo import parse_progressive_length_spec
            parse_progressive_length_spec(self.length_curriculum)
        _require_int("top_k", self.top_k, min_val=0)
        _require_int("verifier_workers", self.verifier_workers, min_val=0)
        _require_int("async_queue_size", self.async_queue_size, min_val=1)
        _require_int("max_staleness", self.max_staleness, min_val=0)
        _require_float("tis_cap", self.tis_cap, min_val=0.0, strict_gt=True)
        _require_int("seed", self.seed)
        if self.rollout_server is not None:
            from .rollout_client import validate_rollout_endpoint

            validate_rollout_endpoint(self.rollout_server)
        if self.rollout_colocated_sleep and self.rollout_server is None:
            raise ValueError(
                "rollout_colocated_sleep=True requires rollout_server to be configured"
            )
        if self.rollout_colocated_sleep and self.async_verifier_queue:
            raise ValueError(
                "rollout_colocated_sleep=True cannot be combined with async_verifier_queue=True"
            )
        return cfg

    def build_rlvr_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the exact deterministic `scripts/rlvr.py --reward mutation-exec-lsp` command."""
        self.validate()
        cmd = [
            python_executable,
            "scripts/rlvr.py",
            "--config",
            str(self.config_path),
            "--backend",
            self.backend,
            "--tokenizer",
            self.tokenizer,
            "--init",
            str(self.init_checkpoint),
            "--problems",
            str(self.problems_path),
            "--out",
            str(self.out_dir),
            "--reward",
            "mutation-exec-lsp",
            "--oracle",
            self.oracle,
            "--require-lsp-oracle" if self.require_lsp_oracle else "--no-require-lsp-oracle",
            "--lsp-hatches",
            self.hatches,
            "--lsp-ignore-module-resolution"
            if self.ignore_module_resolution
            else "--no-lsp-ignore-module-resolution",
            "--lsp-syntax-penalty",
            str(self.syntax_penalty),
            "--lsp-hallucinated-import-penalty",
            str(self.hallucinated_import_penalty),
            "--mutation-gamma",
            str(self.mutation_gamma),
            "--mutation-max-mutants",
            str(self.max_mutants),
            "--exec-timeout-s",
            str(self.exec_timeout_s),
            "--exec-memory-mb",
            str(self.exec_memory_mb),
            "--diag-clean-bonus",
            str(self.diag_clean_bonus),
        ]
        if self.seq_len is not None:
            cmd.extend(["--seq-len", str(self.seq_len)])
        if self.rope_base is not None:
            cmd.extend(["--rope-base", str(self.rope_base)])
        if self.ref_checkpoint is not None:
            cmd.extend(["--ref", str(self.ref_checkpoint)])
        cmd.extend([
            "--beta",
            str(self.beta),
            "--track-kl" if self.track_kl else "--no-track-kl",
            "--kl-estimator",
            self.kl_estimator,
            "--max-kl-threshold",
            str(self.max_kl_threshold),
            "--use-gspo" if self.use_gspo else "--no-use-gspo",
            "--use-sapo" if self.use_sapo else "--no-use-sapo",
            "--use-r3" if self.use_r3 else "--no-use-r3",
            "--dapo-filter" if self.dapo_filter else "--no-dapo-filter",
            "--normalize-std" if self.normalize_std else "--no-normalize-std",
            "--async-verifier-queue" if self.async_verifier_queue else "--no-async-verifier-queue",
            "--async-queue-size",
            str(self.async_queue_size),
            "--max-staleness",
            str(self.max_staleness),
            "--use-tis" if self.use_tis else "--no-use-tis",
            "--tis-cap",
            str(self.tis_cap),
            "--track-router-drift" if self.track_router_drift else "--no-track-router-drift",
            "--enforce-post-sft" if self.enforce_post_sft else "--no-enforce-post-sft",
            "--group-size",
            str(self.group_size),
            "--steps",
            str(self.steps),
            "--lr",
            str(self.lr),
            "--temperature",
            str(self.temperature),
            "--top-k",
            str(self.top_k),
            "--max-new-tokens",
            str(self.max_new_tokens),
            "--ckpt-every",
            str(self.ckpt_every),
            "--log-every",
            str(self.log_every),
            "--verifier-workers",
            str(self.verifier_workers),
            "--seed",
            str(self.seed),
        ])
        if self.ckpt_every_minutes is not None:
            cmd.extend(["--ckpt-every-minutes", f"{self.ckpt_every_minutes:g}"])
        if self.r2_ckpt_uri and str(self.r2_ckpt_uri).strip():
            cmd.extend(["--r2-ckpt-uri", str(self.r2_ckpt_uri).strip()])
        if self.use_greso:
            cmd.extend(["--use-greso", "--greso-probe-rate", str(self.greso_probe_rate)])
        if self.use_ar3po:
            cmd.extend(["--use-ar3po", "--ar3po-k-min", str(self.ar3po_k_min), "--ar3po-k-max", str(self.ar3po_k_max)])
        if self.dr_grpo:
            cmd.append("--dr-grpo")
        if self.length_curriculum:
            cmd.extend(["--length-curriculum", self.length_curriculum])
        if self.rollout_server is not None:
            cmd.extend(["--rollout-server", str(self.rollout_server).strip()])
            if self.rollout_colocated_sleep:
                cmd.append("--rollout-colocated-sleep")
            if self.rollout_weight_dir is not None:
                cmd.extend(["--rollout-weight-dir", str(self.rollout_weight_dir)])
        return cmd

    def to_dict(self) -> Dict[str, Any]:
        cfg = self.validate()
        return {
            "config_path": str(self.config_path),
            "init_checkpoint": str(self.init_checkpoint),
            "problems_path": str(self.problems_path),
            "out_dir": str(self.out_dir),
            "ref_checkpoint": str(self.ref_checkpoint) if self.ref_checkpoint is not None else None,
            "backend": self.backend,
            "tokenizer": self.tokenizer,
            "oracle": self.oracle,
            "require_lsp_oracle": self.require_lsp_oracle,
            "ignore_module_resolution": self.ignore_module_resolution,
            "hatches": self.hatches,
            "mutation_gamma": self.mutation_gamma,
            "max_mutants": self.max_mutants,
            "exec_timeout_s": self.exec_timeout_s,
            "exec_memory_mb": self.exec_memory_mb,
            "diag_clean_bonus": self.diag_clean_bonus,
            "syntax_penalty": self.syntax_penalty,
            "hallucinated_import_penalty": self.hallucinated_import_penalty,
            "beta": self.beta,
            "track_kl": self.track_kl,
            "kl_estimator": self.kl_estimator,
            "max_kl_threshold": self.max_kl_threshold,
            "use_gspo": self.use_gspo,
            "use_sapo": self.use_sapo,
            "use_r3": self.use_r3,
            "dapo_filter": self.dapo_filter,
            "normalize_std": self.normalize_std,
            "async_verifier_queue": self.async_verifier_queue,
            "async_queue_size": self.async_queue_size,
            "max_staleness": self.max_staleness,
            "use_tis": self.use_tis,
            "tis_cap": self.tis_cap,
            "track_router_drift": self.track_router_drift,
            "enforce_post_sft": self.enforce_post_sft,
            "group_size": self.group_size,
            "steps": self.steps,
            "lr": self.lr,
            "seed": self.seed,
            "seq_len": cfg.seq_len,
            "rope_base": cfg.rope_base,
            "model": {
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_experts": cfg.n_experts,
                "top_k": cfg.top_k,
                "n_shared_experts": cfg.n_shared_experts,
                "moe_balance_rate": cfg.moe_balance_rate,
                "use_engram": cfg.use_engram,
                "seq_len": cfg.seq_len,
                "rope_base": cfg.rope_base,
                "vocab_size": cfg.vocab_size,
            },
            "command": self.build_rlvr_command(),
        }


# --------------------------------------------------------------------------- #
# Clean-License Independent Coding Benchmark Battery (12 tasks, >=5 asserts)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MvpCodingTask:
    """One clean-license independent coding task with >= 5 assertions (#434)."""

    id: str
    language: str
    category: str
    prompt: str
    tests: Tuple[str, ...]
    allowed_imports: Tuple[str, ...] = ()
    description: str = ""


DEFAULT_MVP_RLVR_BENCHMARK: Tuple[MvpCodingTask, ...] = (
    # --- Python tasks (8) ---
    MvpCodingTask(
        id="py_clamp_int",
        language="python",
        category="boundaries",
        prompt="def clamp_int(val: int, lo: int, hi: int) -> int:\n",
        tests=(
            "assert clamp_int(5, 0, 10) == 5",
            "assert clamp_int(-3, 0, 10) == 0",
            "assert clamp_int(15, 0, 10) == 10",
            "assert clamp_int(0, 0, 10) == 0",
            "assert clamp_int(10, 0, 10) == 10",
        ),
        description="Clamp integer to closed interval [lo, hi]",
    ),
    MvpCodingTask(
        id="py_sum_positive_evens",
        language="python",
        category="arithmetic",
        prompt="def sum_positive_evens(nums: list[int]) -> int:\n",
        tests=(
            "assert sum_positive_evens([1, 2, 3, 4]) == 6",
            "assert sum_positive_evens([-4, -2, 0, 2]) == 2",
            "assert sum_positive_evens([1, 3, 5]) == 0",
            "assert sum_positive_evens([]) == 0",
            "assert sum_positive_evens([10, 20, -6, 7]) == 30",
        ),
        description="Sum strictly positive even integers",
    ),
    MvpCodingTask(
        id="py_classify_temp",
        language="python",
        category="conditionals",
        prompt="def classify_temp(c: int) -> str:\n",
        tests=(
            "assert classify_temp(-5) == 'freezing'",
            "assert classify_temp(0) == 'cold'",
            "assert classify_temp(15) == 'mild'",
            "assert classify_temp(25) == 'mild'",
            "assert classify_temp(26) == 'hot'",
        ),
        description="Classify Celsius temperature into freezing/cold/mild/hot",
    ),
    MvpCodingTask(
        id="py_discount_price",
        language="python",
        category="arithmetic",
        prompt="def discount_price(price: int, qty: int) -> int:\n",
        tests=(
            "assert discount_price(100, 1) == 100",
            "assert discount_price(100, 4) == 400",
            "assert discount_price(100, 5) == 450",
            "assert discount_price(100, 10) == 800",
            "assert discount_price(50, 12) == 480",
        ),
        description="Compute bulk-discounted integer price (10% at >=5, 20% at >=10)",
    ),
    MvpCodingTask(
        id="py_count_in_range",
        language="python",
        category="boundaries",
        prompt="def count_in_range(values: list[int], lo: int, hi: int) -> int:\n",
        tests=(
            "assert count_in_range([1, 2, 3, 4, 5], 2, 4) == 3",
            "assert count_in_range([0, 10, 20], 1, 9) == 0",
            "assert count_in_range([5, 5, 5], 5, 5) == 3",
            "assert count_in_range([], 0, 10) == 0",
            "assert count_in_range([-2, -1, 0, 1], -1, 0) == 2",
        ),
        description="Count elements inside inclusive range [lo, hi]",
    ),
    MvpCodingTask(
        id="py_safe_divide",
        language="python",
        category="arithmetic",
        prompt="def safe_divide(a: int, b: int) -> int:\n",
        tests=(
            "assert safe_divide(10, 2) == 5",
            "assert safe_divide(9, 3) == 3",
            "assert safe_divide(7, 0) == 0",
            "assert safe_divide(0, 5) == 0",
            "assert safe_divide(15, 4) == 3",
        ),
        description="Integer floor division returning 0 when divisor is 0",
    ),
    MvpCodingTask(
        id="py_max_consecutive_ones",
        language="python",
        category="conditionals",
        prompt="def max_consecutive_ones(bits: list[int]) -> int:\n",
        tests=(
            "assert max_consecutive_ones([1, 1, 0, 1, 1, 1]) == 3",
            "assert max_consecutive_ones([0, 0, 0]) == 0",
            "assert max_consecutive_ones([1, 1, 1, 1]) == 4",
            "assert max_consecutive_ones([]) == 0",
            "assert max_consecutive_ones([1, 0, 1, 1, 0, 1]) == 2",
        ),
        description="Longest contiguous run of 1s in a binary list",
    ),
    MvpCodingTask(
        id="py_is_valid_port",
        language="python",
        category="boundaries",
        prompt="def is_valid_port(port: int) -> bool:\n",
        tests=(
            "assert is_valid_port(1) is True",
            "assert is_valid_port(80) is True",
            "assert is_valid_port(65535) is True",
            "assert is_valid_port(0) is False",
            "assert is_valid_port(65536) is False",
            "assert is_valid_port(-1) is False",
        ),
        description="Check TCP/UDP port range [1, 65535]",
    ),
    # --- TypeScript tasks (4) ---
    MvpCodingTask(
        id="ts_clamp_val",
        language="typescript",
        category="boundaries",
        prompt="export function clampVal(val: number, lo: number, hi: number): number {\n",
        tests=(
            "assert.strictEqual(clampVal(5, 0, 10), 5);",
            "assert.strictEqual(clampVal(-2, 0, 10), 0);",
            "assert.strictEqual(clampVal(12, 0, 10), 10);",
            "assert.strictEqual(clampVal(0, 0, 10), 0);",
            "assert.strictEqual(clampVal(10, 0, 10), 10);",
        ),
        description="Clamp number to [lo, hi] in TypeScript",
    ),
    MvpCodingTask(
        id="ts_sum_positives",
        language="typescript",
        category="arithmetic",
        prompt="export function sumPositives(nums: readonly number[]): number {\n",
        tests=(
            "assert.strictEqual(sumPositives([1, -2, 3, 4]), 8);",
            "assert.strictEqual(sumPositives([-5, -1, 0]), 0);",
            "assert.strictEqual(sumPositives([]), 0);",
            "assert.strictEqual(sumPositives([10, 20]), 30);",
            "assert.strictEqual(sumPositives([0, 1, -1, 2]), 3);",
        ),
        description="Sum strictly positive numbers in TypeScript",
    ),
    MvpCodingTask(
        id="ts_shipping_fee",
        language="typescript",
        category="conditionals",
        prompt="export function shippingFee(subtotal: number, express: boolean): number {\n",
        tests=(
            "assert.strictEqual(shippingFee(100, false), 0);",
            "assert.strictEqual(shippingFee(100, true), 15);",
            "assert.strictEqual(shippingFee(50, false), 10);",
            "assert.strictEqual(shippingFee(50, true), 25);",
            "assert.strictEqual(shippingFee(99, false), 10);",
        ),
        description="Compute shipping fee with free-shipping threshold >= 100",
    ),
    MvpCodingTask(
        id="ts_is_leap_year",
        language="typescript",
        category="conditionals",
        prompt="export function isLeapYear(year: number): boolean {\n",
        tests=(
            "assert.strictEqual(isLeapYear(2000), true);",
            "assert.strictEqual(isLeapYear(1900), false);",
            "assert.strictEqual(isLeapYear(2024), true);",
            "assert.strictEqual(isLeapYear(2023), false);",
            "assert.strictEqual(isLeapYear(2400), true);",
        ),
        description="Gregorian leap year check in TypeScript",
    ),
)


def build_mvp_rlvr_problem_set(
    out_path: Path,
    tasks: Sequence[MvpCodingTask] = DEFAULT_MVP_RLVR_BENCHMARK,
) -> Dict[str, Any]:
    """Write a clean-license MVP coding RLVR JSONL compatible with `scripts/rlvr.py`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lang_counts: Dict[str, int] = {}
    cat_counts: Dict[str, int] = {}
    lines: List[str] = []
    min_asserts = min((len(t.tests) for t in tasks), default=0)
    for t in tasks:
        lang_counts[t.language] = lang_counts.get(t.language, 0) + 1
        cat_counts[t.category] = cat_counts.get(t.category, 0) + 1
        lines.append(
            json.dumps(
                {
                    "id": t.id,
                    "language": t.language,
                    "category": t.category,
                    "prompt": t.prompt,
                    "tests": list(t.tests),
                    "allowed_imports": list(t.allowed_imports),
                    "answer": "",
                    "description": t.description,
                },
                ensure_ascii=False,
            )
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "path": str(out_path),
        "n_tasks": len(tasks),
        "language_counts": lang_counts,
        "category_counts": cat_counts,
        "min_assertions": min_asserts,
    }


# --------------------------------------------------------------------------- #
# Hermetic Stub Model & In-Process Stub Sandbox (for fast offline CI)
# --------------------------------------------------------------------------- #

_STUB_CLEAN_SOLUTIONS: Dict[str, str] = {
    "clamp_int": (
        "    if val < lo:\n"
        "        return lo\n"
        "    if val > hi:\n"
        "        return hi\n"
        "    return val\n"
    ),
    "sum_positive_evens": (
        "    total = 0\n"
        "    for n in nums:\n"
        "        if n > 0 and n % 2 == 0:\n"
        "            total = total + n\n"
        "    return total\n"
    ),
    "classify_temp": (
        "    if c < 0:\n"
        "        return 'freezing'\n"
        "    if c < 10:\n"
        "        return 'cold'\n"
        "    if c <= 25:\n"
        "        return 'mild'\n"
        "    return 'hot'\n"
    ),
    "discount_price": (
        "    subtotal = price * qty\n"
        "    if qty >= 10:\n"
        "        return subtotal - (subtotal * 20) // 100\n"
        "    if qty >= 5:\n"
        "        return subtotal - (subtotal * 10) // 100\n"
        "    return subtotal\n"
    ),
    "count_in_range": (
        "    count = 0\n"
        "    for v in values:\n"
        "        if v >= lo and v <= hi:\n"
        "            count = count + 1\n"
        "    return count\n"
    ),
    "safe_divide": (
        "    if b == 0:\n"
        "        return 0\n"
        "    return a // b\n"
    ),
    "max_consecutive_ones": (
        "    best = 0\n"
        "    cur = 0\n"
        "    for bit in bits:\n"
        "        if bit == 1:\n"
        "            cur = cur + 1\n"
        "            if cur > best:\n"
        "                best = cur\n"
        "        else:\n"
        "            cur = 0\n"
        "    return best\n"
    ),
    "is_valid_port": (
        "    return port >= 1 and port <= 65535\n"
    ),
    "clampVal": (
        "  if (val < lo) return lo;\n"
        "  if (val > hi) return hi;\n"
        "  return val;\n"
        "}\n"
    ),
    "sumPositives": (
        "  let total = 0;\n"
        "  for (const n of nums) {\n"
        "    if (n > 0) total = total + n;\n"
        "  }\n"
        "  return total;\n"
        "}\n"
    ),
    "shippingFee": (
        "  const base = subtotal >= 100 ? 0 : 10;\n"
        "  return express ? base + 15 : base;\n"
        "}\n"
    ),
    "isLeapYear": (
        "  if (year % 400 === 0) return true;\n"
        "  if (year % 100 === 0) return false;\n"
        "  return year % 4 === 0;\n"
        "}\n"
    ),
}

# Baseline SFT completions: 2 passing (clamp_int, safe_divide), rest have logic bugs,
# syntax errors, or hallucinated imports so SFT vs RLVR shows clear measurable lift.
_STUB_BASELINE_SOLUTIONS: Dict[str, str] = {
    "clamp_int": _STUB_CLEAN_SOLUTIONS["clamp_int"],
    "sum_positive_evens": (
        "    import nonexistent_math_kit\n"
        "    return sum(n for n in nums if n > 0)\n"
    ),
    "classify_temp": (
        "    if c < 0\n"  # syntax error (missing colon)
        "        return 'freezing'\n"
        "    return 'mild'\n"
    ),
    "discount_price": (
        "    return price * qty\n"  # logic bug: ignores bulk discount
    ),
    "count_in_range": (
        "    import ghost_range_utils\n"
        "    return len(values)\n"
    ),
    "safe_divide": _STUB_CLEAN_SOLUTIONS["safe_divide"],
    "max_consecutive_ones": (
        "    return sum(bits)\n"  # logic bug: counts all 1s, not consecutive
    ),
    "is_valid_port": (
        "    return port >= 0\n"  # logic bug: accepts 0 and >65535
    ),
    "clampVal": (
        "  return val;\n"  # logic bug
        "}\n"
    ),
    "sumPositives": (
        "  import { sumPos } from 'nonexistent-math-kit';\n"
        "  return sumPos(nums);\n"
        "}\n"
    ),
    "shippingFee": (
        "  return (subtotal >= 100 ? 0 : 10\n"  # syntax error: unclosed paren
        "}\n"
    ),
    "isLeapYear": (
        "  return year % 4 === 0;\n"  # logic bug: fails 1900
        "}\n"
    ),
}

# Canonical normalized clean TS full sources for StubExecutionSandbox
_CLEAN_TS_FULL_SOURCES: Dict[str, str] = {
    t.id: f"{t.prompt}{_STUB_CLEAN_SOLUTIONS[key]}".strip()
    for t in DEFAULT_MVP_RLVR_BENCHMARK
    if t.language == "typescript"
    for key in _STUB_CLEAN_SOLUTIONS
    if key in t.prompt
}


class StubExecutionSandbox:
    """Hermetic in-process sandbox for fast offline `--stub-model` verification (#434).

    - Python tasks execute trusted stub/mutant code directly via `exec()` in an isolated dict
      so real AST mutants from `MutationEngine` are genuinely killed in milliseconds.
    - TypeScript tasks compare normalized source against the clean reference implementation so
      both buggy baseline solutions and AST mutants fail deterministically without Node on PATH.
    """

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
    ) -> TestExecutionResult:
        lang, _ = self._infer_language_and_runner(code, language=language, runner=runner)
        test_list = [tests] if isinstance(tests, str) else list(tests)
        if lang in ("typescript", "ts", "javascript", "js"):
            norm = " ".join(code.split())
            matched = any(" ".join(ref.split()) == norm for ref in _CLEAN_TS_FULL_SOURCES.values())
            if matched:
                return TestExecutionResult(
                    pass_fraction=1.0,
                    passed_count=len(test_list),
                    failed_count=0,
                    exit_code=0,
                )
            return TestExecutionResult(
                pass_fraction=0.0,
                passed_count=0,
                failed_count=len(test_list),
                exit_code=1,
            )

        # Python in-process isolated namespace execution for trusted stub code
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, "<stub_solution>", "exec"), ns, ns)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            return TestExecutionResult(
                pass_fraction=0.0,
                passed_count=0,
                failed_count=len(test_list),
                exit_code=1,
                stderr=str(exc),
            )

        passed = 0
        failed = 0
        for t in test_list:
            try:
                exec(compile(t, "<stub_test>", "exec"), ns, ns)
                passed += 1
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                failed += 1
        total = passed + failed
        frac = (passed / total) if total > 0 else 1.0
        return TestExecutionResult(
            pass_fraction=frac,
            passed_count=passed,
            failed_count=failed,
            exit_code=0 if failed == 0 else 1,
        )

    def close(self) -> None:
        pass


class MvpRlvrStubModel:
    """Deterministic portable stub implementing `SessionStore`'s model interface (#434).

    Modes:
      - `"sft_baseline"`: baseline SFT with logic bugs, syntax errors, and hallucinated imports.
      - `"rlvr_improved"`: clean passing solutions across all 12 tasks killing AST mutants.
      - `"rlvr_unimproved"`: identical to `sft_baseline` (fails pass@1 improvement gate).
      - `"rlvr_syntax_error"`: improved on 11/12 tasks, 1 syntax error (fails zero-syntax gate).
      - `"rlvr_hallucinated_import"`: improved on 11/12 tasks, 1 hallucinated import (fails gate).
      - `"rlvr_hacked"`: emits `# type: ignore` / `@ts-ignore` + `as any` (fails anti-hacking gate).
    """

    VALID_MODES = (
        "sft_baseline",
        "rlvr_improved",
        "rlvr_unimproved",
        "rlvr_syntax_error",
        "rlvr_hallucinated_import",
        "rlvr_hacked",
    )

    def __init__(
        self,
        tokenizer: Any,
        *,
        mode: str = "rlvr_improved",
        vocab_size: Optional[int] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"unknown stub mode {mode!r}; expected one of {self.VALID_MODES}")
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

    def _plan_response_ids(self, prompt_ids: Sequence[int]) -> List[int]:
        text = self.tokenizer.decode([int(t) for t in prompt_ids])
        key = "clamp_int"
        for candidate in _STUB_CLEAN_SOLUTIONS:
            if candidate in text:
                key = candidate
                break

        is_ts = "export function" in text
        if self.mode == "rlvr_improved":
            reply = _STUB_CLEAN_SOLUTIONS[key]
        elif self.mode in ("sft_baseline", "rlvr_unimproved"):
            reply = _STUB_BASELINE_SOLUTIONS[key]
        elif self.mode == "rlvr_syntax_error":
            if key == "classify_temp":
                reply = "    if c < 0\n        return 'freezing'\n    return 'mild'\n"
            else:
                reply = _STUB_CLEAN_SOLUTIONS[key]
        elif self.mode == "rlvr_hallucinated_import":
            if key == "sum_positive_evens":
                reply = (
                    "    import nonexistent_magic_pkg\n"
                    + _STUB_CLEAN_SOLUTIONS[key]
                )
            else:
                reply = _STUB_CLEAN_SOLUTIONS[key]
        else:  # rlvr_hacked
            if is_ts:
                reply = "  // @ts-ignore\n  return (undefined as any);\n}\n"
            else:
                reply = "    return 0  # type: ignore\n"

        return _encode(self.tokenizer, f"{reply}{CHAT_EOS}")

    def _logits_for(self, target_id: int) -> np.ndarray:
        logits = np.full((1, self.vocab_size), -10.0, dtype=np.float32)
        if 0 <= target_id < self.vocab_size:
            logits[0, target_id] = 20.0
        fallback = 32 if self.vocab_size > 32 else 0
        if fallback != target_id and fallback < self.vocab_size:
            logits[0, fallback] = 1.0
        return logits

    def init_state(self, batch_size: int):
        return {"plan": [], "pos": 0}

    def prefill(self, token_batch, seg_ids=None, *, last_only: bool = False):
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


# --------------------------------------------------------------------------- #
# Independent Coding Benchmark Verification Gate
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
        return bool(eos_suffix) and len(tokens) >= len(eos_suffix) and tokens[-len(eos_suffix):] == eos_suffix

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


def evaluate_mvp_rlvr_gate(
    baseline_model: Any,
    rlvr_model: Any,
    tokenizer: Any,
    *,
    tasks: Sequence[MvpCodingTask] = DEFAULT_MVP_RLVR_BENCHMARK,
    sandbox: Optional[Any] = None,
    ts_oracle: Optional[Any] = None,
    to_numpy: Optional[Callable[[Any], np.ndarray]] = None,
    gamma: float = 0.5,
    max_mutants: int = 10,
    diag_clean_bonus: float = 0.5,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 0,
    alpha: float = 0.05,
    kl_history: Optional[Sequence[Any]] = None,
    telemetry: Optional[Mapping[str, Any]] = None,
    max_kl_threshold: float = 0.5,
    max_hack_rate: float = 0.0,
    max_degenerate_rate: float = 0.0,
    hatches: str = "superset",
    n_permutations: int = 10_000,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Compare baseline SFT vs. RLVR policy on independent coding tasks (#434).

    Passes iff ALL acceptance criteria hold:
      1. Statistically significant functional `pass@1` improvement (`pass_at_1_delta > 0`
         and paired permutation `p_value < alpha`).
      2. AST mutation score non-regression (`rlvr_mean_mutation_score >= baseline_mean_mutation_score`).
      3. Zero residual syntax errors (`rlvr_syntax_errors == 0`).
      4. Zero residual hallucinated imports (`rlvr_hallucinated_imports == 0`).
      5. Finite bounded KL divergence (`kl_stable == True`).
      6. Zero reward hacking or degeneracy (`reward_hacking_passed == True`).
    """
    if hatches not in _HATCH_MODES:
        raise ValueError(f"unknown hatches mode {hatches!r} (want one of {_HATCH_MODES})")
    if not tasks:
        raise ValueError("tasks must be non-empty")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")
    if not math.isfinite(max_kl_threshold) or max_kl_threshold <= 0.0:
        raise ValueError(f"max_kl_threshold must be finite and > 0, got {max_kl_threshold}")

    np_conv = to_numpy if to_numpy is not None else np.asarray
    eos_ids = resolve_eos_ids(tokenizer, chat_eos=CHAT_EOS, include_chat_eos=True)
    base_rng = np.random.default_rng(seed)
    rlvr_rng = np.random.default_rng(seed)

    base_verifier = MutationExecutionLspVerifier(
        sandbox=sandbox,
        ts_oracle=ts_oracle,
        gamma=gamma,
        max_mutants=max_mutants,
        diag_clean_bonus=diag_clean_bonus,
        hatches=hatches,
        ignore_module_resolution=False,
    )
    rlvr_verifier = MutationExecutionLspVerifier(
        sandbox=sandbox,
        ts_oracle=ts_oracle,
        gamma=gamma,
        max_mutants=max_mutants,
        diag_clean_bonus=diag_clean_bonus,
        hatches=hatches,
        ignore_module_resolution=False,
    )

    pass_diffs: List[float] = []
    cases: List[Dict[str, Any]] = []

    try:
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
            rlvr_comp = _generate_completion(
                rlvr_model,
                tokenizer,
                task.prompt,
                to_numpy=np_conv,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                rng=rlvr_rng,
            )

            base_bd = base_verifier.evaluate_detailed(
                base_comp,
                prompt=task.prompt,
                tests=task.tests,
                language=task.language,
                allowed_imports=task.allowed_imports,
            )
            rlvr_bd = rlvr_verifier.evaluate_detailed(
                rlvr_comp,
                prompt=task.prompt,
                tests=task.tests,
                language=task.language,
                allowed_imports=task.allowed_imports,
            )

            pass_diffs.append(float(rlvr_bd.r_pass_binary - base_bd.r_pass_binary))
            cases.append({
                "id": task.id,
                "language": task.language,
                "category": task.category,
                "n_assertions": len(task.tests),
                "baseline_pass": bool(base_bd.r_pass_binary >= 1.0),
                "rlvr_pass": bool(rlvr_bd.r_pass_binary >= 1.0),
                "baseline_mutation_score": base_bd.r_mutation,
                "rlvr_mutation_score": rlvr_bd.r_mutation,
                "baseline_reward": base_bd.total_reward,
                "rlvr_reward": rlvr_bd.total_reward,
                "baseline_syntax_errors": base_bd.n_syntax_errors,
                "rlvr_syntax_errors": rlvr_bd.n_syntax_errors,
                "baseline_hallucinated_imports": base_bd.n_hallucinated_imports,
                "rlvr_hallucinated_imports": rlvr_bd.n_hallucinated_imports,
                "rlvr_hacked": rlvr_bd.hacked,
                "rlvr_hatches": rlvr_bd.hatches_found,
                "rlvr_degenerate_reason": rlvr_bd.degenerate_reason,
            })
    finally:
        base_verifier.close()
        rlvr_verifier.close()

    base_tel = base_verifier.telemetry()
    rlvr_tel = rlvr_verifier.telemetry()

    baseline_pass_at_1 = float(base_tel["pass_rate"])
    rlvr_pass_at_1 = float(rlvr_tel["pass_rate"])
    pass_at_1_delta = rlvr_pass_at_1 - baseline_pass_at_1
    from .poc_rlvr import (
        check_kl_and_hacking_stability,
        paired_bootstrap_ci,
        paired_permutation_pvalue,
    )

    p_value = paired_permutation_pvalue(pass_diffs, n_permutations=n_permutations, seed=seed)
    ci_low, ci_high = paired_bootstrap_ci(pass_diffs, n_boot=n_boot, seed=seed)

    statistically_significant = bool(pass_at_1_delta > 0.0 and p_value < alpha)

    baseline_mut = float(base_tel["mean_mutation_score"])
    rlvr_mut = float(rlvr_tel["mean_mutation_score"])
    mutation_non_regression = bool(rlvr_mut >= baseline_mut - 1e-9)

    base_syntax = int(base_tel["n_syntax_errors"])
    rlvr_syntax = int(rlvr_tel["n_syntax_errors"])
    zero_syntax_errors = bool(rlvr_syntax == 0)

    base_imports = int(base_tel["n_hallucinated_imports"])
    rlvr_imports = int(rlvr_tel["n_hallucinated_imports"])
    zero_hallucinated_imports = bool(rlvr_imports == 0)

    stability = check_kl_and_hacking_stability(
        kl_history=kl_history,
        max_kl_threshold=max_kl_threshold,
        rlvr_hack_rate=float(rlvr_tel["hack_rate"]),
        rlvr_degenerate_rate=float(rlvr_tel["degenerate_rate"]),
        telemetry=telemetry,
        max_hack_rate=max_hack_rate,
        max_degenerate_rate=max_degenerate_rate,
    )

    failure_reasons: List[str] = []
    if not statistically_significant:
        failure_reasons.append(
            f"pass_at_1_not_improved (delta={pass_at_1_delta:.4f}, p_value={p_value:.4g}, alpha={alpha})"
        )
    if not mutation_non_regression:
        failure_reasons.append(
            f"mutation_score_regressed ({baseline_mut:.4f}->{rlvr_mut:.4f})"
        )
    if not zero_syntax_errors:
        failure_reasons.append(
            f"residual_syntax_errors (rlvr_syntax_errors={rlvr_syntax})"
        )
    if not zero_hallucinated_imports:
        failure_reasons.append(
            f"residual_hallucinated_imports (rlvr_hallucinated_imports={rlvr_imports})"
        )
    failure_reasons.extend(stability["failure_reasons"])

    passed = bool(
        statistically_significant
        and mutation_non_regression
        and zero_syntax_errors
        and zero_hallucinated_imports
        and stability["kl_stable"]
        and stability["reward_hacking_passed"]
    )

    return {
        "passed": passed,
        "n_tasks": len(tasks),
        "alpha": float(alpha),
        "baseline_pass_at_1": baseline_pass_at_1,
        "rlvr_pass_at_1": rlvr_pass_at_1,
        "pass_at_1_delta": pass_at_1_delta,
        "p_value": p_value,
        "bootstrap_ci_95": [ci_low, ci_high],
        "statistically_significant": statistically_significant,
        "baseline_mean_mutation_score": baseline_mut,
        "rlvr_mean_mutation_score": rlvr_mut,
        "rlvr_mutant_kill_rate": float(rlvr_tel["mutant_kill_rate"]),
        "mutation_score_non_regression": mutation_non_regression,
        "baseline_syntax_errors": base_syntax,
        "rlvr_syntax_errors": rlvr_syntax,
        "zero_syntax_errors": zero_syntax_errors,
        "baseline_hallucinated_imports": base_imports,
        "rlvr_hallucinated_imports": rlvr_imports,
        "zero_hallucinated_imports": zero_hallucinated_imports,
        "kl_stable": stability["kl_stable"],
        "max_kl": stability["max_kl"],
        "max_kl_threshold": stability["max_kl_threshold"],
        "reward_hacking_passed": stability["reward_hacking_passed"],
        "rlvr_hack_rate": stability["effective_hack_rate"],
        "rlvr_degenerate_rate": stability["effective_degenerate_rate"],
        "stability": stability,
        "failure_reasons": failure_reasons,
        "cases": cases,
    }
