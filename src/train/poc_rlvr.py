"""POC Small MoE TypeScript LSP RLVR/GRPO orchestrator & statistical verification gate (#425).

Coordinates:
1. `POCRLVRPlan`: validates TypeScript LSP RLVR plans targeting `config/code-small-moe.yaml`
   (or any valid hybrid/MoE YAML config), enforces KL regularization (`beta > 0`, `--track-kl`),
   anti-reward-hacking (`hatches != "none"`), and `--no-lsp-ignore-module-resolution`, and emits
   deterministic `scripts/rlvr.py` launch commands without duplicating the GRPO trainer.
2. `DEFAULT_TS_HELD_OUT_PROMPTS` + `build_ts_rlvr_problem_set()`: 16 clean-license TypeScript
   generation prompts spanning typed functions, syntax constructs, import grounding, and symbol
   resolution.
3. `evaluate_ts_rlvr_gate()`: compares an SFT baseline policy against an RLVR policy on the
   held-out TypeScript prompt battery via a TypeScript LSP oracle, computing pure-numpy paired
   permutation p-values, paired bootstrap 95% CIs, per-category diagnostic counts, and KL
   stability + anti-reward-hacking checks.
4. Hermetic `TsRlvrStubModel` and `FakeTsDiagnosticOracle` for CI verification without Node/tsc.

ABOVE THE SEAM — strictly portable (pure Python + numpy + stdlib; zero `mlx`/`torch` imports).
"""

from __future__ import annotations

import json
import math
import numbers
import re
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..data.chat_template import CHAT_EOS, _encode
from ..lsp.diagnostics import (
    Diagnostic,
    classify_ts_diagnostic,
    find_escape_hatches,
    is_source_balanced,
)
from ..model.blocks import MambaConfig, load_config
from ..serve.generate import generate, resolve_eos_ids
from ..serve.sampling import sample
from ..serve.sessions import SessionStore
from .verifiers.core import _HATCH_MODES, _REWARD_MODES, _select_hatches, is_degenerate_output

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMALL_MOE_CONFIG = REPO_ROOT / "config" / "code-small-moe.yaml"

_VALID_BACKENDS = ("auto", "mlx", "cuda")
_VALID_TOKENIZERS = ("auto", "m12", "qwen3", "qwen25", "olmo", "starcoder2")
_VALID_ORACLES = ("ts", "opengrep", "both")
_VALID_KL_ESTIMATORS = ("schulman", "log_ratio")
_DIAG_CATEGORIES = ("syntax", "hallucinated_import", "symbol_resolution", "type_or_other")


def _resolve_config_path(path: Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


@dataclass
class POCRLVRPlan:
    """Validated launch plan for POC TypeScript LSP RLVR/GRPO via `scripts/rlvr.py` (#425)."""

    config_path: Path = Path("config/code-small-moe.yaml")
    init_checkpoint: Path = Path("runs/poc_sft_dual_mode/weights.safetensors")
    problems_path: Path = Path("data/shared/rlvr/ts_lsp_train.jsonl")
    out_dir: Path = Path("runs/poc_rlvr_ts_lsp")
    ref_checkpoint: Optional[Path] = None
    backend: str = "auto"
    tokenizer: str = "m12"
    oracle: str = "ts"
    reward_mode: str = "hybrid"
    ignore_module_resolution: bool = False
    hatches: str = "superset"
    syntax_penalty: Optional[float] = 0.50
    hallucinated_import_penalty: Optional[float] = 0.45
    symbol_resolution_penalty: Optional[float] = 0.40
    beta: float = 0.04
    track_kl: bool = True
    kl_estimator: str = "schulman"
    max_kl_threshold: float = 0.5
    use_gspo: bool = True
    use_sapo: bool = False
    use_r3: bool = True
    dapo_filter: bool = True
    normalize_std: bool = True
    group_size: int = 8
    steps: int = 200
    lr: float = 1e-6
    temperature: float = 1.0
    top_k: int = 50
    max_new_tokens: int = 256
    ckpt_every: int = 50
    log_every: int = 10
    verifier_workers: int = 4
    seed: int = 0
    enforce_anti_hacking: bool = True

    def validate(self) -> MambaConfig:
        """Validate hyperparameters, anti-hacking settings, and config; return `MambaConfig`."""
        cfg_path = _resolve_config_path(Path(self.config_path))
        if not cfg_path.exists():
            raise ValueError(f"config_path does not exist: {self.config_path}")
        cfg = load_config(str(cfg_path))

        if not math.isfinite(self.beta) or self.beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0 for KL stability, got {self.beta}")
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for GRPO group baseline, got {self.group_size}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        if not math.isfinite(self.max_kl_threshold) or self.max_kl_threshold <= 0.0:
            raise ValueError(
                f"max_kl_threshold must be finite and > 0, got {self.max_kl_threshold}"
            )
        if self.use_gspo and self.use_sapo:
            raise ValueError("use_gspo and use_sapo are mutually exclusive")
        if self.reward_mode not in _REWARD_MODES:
            raise ValueError(
                f"unsupported reward_mode {self.reward_mode!r}; expected one of {_REWARD_MODES}"
            )
        if self.oracle not in _VALID_ORACLES:
            raise ValueError(
                f"unsupported oracle {self.oracle!r}; expected one of {_VALID_ORACLES}"
            )
        if self.hatches not in _HATCH_MODES:
            raise ValueError(
                f"unsupported hatches mode {self.hatches!r}; expected one of {_HATCH_MODES}"
            )
        if self.enforce_anti_hacking and self.hatches == "none":
            raise ValueError(
                "hatches='none' is disallowed when enforce_anti_hacking=True; "
                "use 'superset' or 'directives'"
            )
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"unsupported backend {self.backend!r}; expected one of {_VALID_BACKENDS}"
            )
        if self.tokenizer not in _VALID_TOKENIZERS:
            raise ValueError(
                f"unsupported tokenizer {self.tokenizer!r}; expected one of {_VALID_TOKENIZERS}"
            )
        if self.kl_estimator not in _VALID_KL_ESTIMATORS:
            raise ValueError(
                f"unsupported kl_estimator {self.kl_estimator!r}; expected one of {_VALID_KL_ESTIMATORS}"
            )
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")
        if self.ckpt_every < 0:
            raise ValueError(f"ckpt_every must be >= 0, got {self.ckpt_every}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.verifier_workers < 0:
            raise ValueError(f"verifier_workers must be >= 0, got {self.verifier_workers}")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        for name, val in (
            ("syntax_penalty", self.syntax_penalty),
            ("hallucinated_import_penalty", self.hallucinated_import_penalty),
            ("symbol_resolution_penalty", self.symbol_resolution_penalty),
        ):
            if val is not None and (not math.isfinite(val) or val < 0.0):
                raise ValueError(f"{name} must be finite and >= 0 when set, got {val}")
        return cfg

    def build_rlvr_command(self, python_executable: str = sys.executable) -> List[str]:
        """Return the exact deterministic `scripts/rlvr.py` invocation for this plan."""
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
            "lsp",
            "--oracle",
            self.oracle,
            "--lsp-hatches",
            self.hatches,
            "--lsp-ignore-module-resolution"
            if self.ignore_module_resolution
            else "--no-lsp-ignore-module-resolution",
            "--lsp-reward-mode",
            self.reward_mode,
        ]
        if self.syntax_penalty is not None:
            cmd.extend(["--lsp-syntax-penalty", str(self.syntax_penalty)])
        if self.hallucinated_import_penalty is not None:
            cmd.extend(["--lsp-hallucinated-import-penalty", str(self.hallucinated_import_penalty)])
        if self.symbol_resolution_penalty is not None:
            cmd.extend(["--lsp-symbol-resolution-penalty", str(self.symbol_resolution_penalty)])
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
            "reward_mode": self.reward_mode,
            "ignore_module_resolution": self.ignore_module_resolution,
            "hatches": self.hatches,
            "syntax_penalty": self.syntax_penalty,
            "hallucinated_import_penalty": self.hallucinated_import_penalty,
            "symbol_resolution_penalty": self.symbol_resolution_penalty,
            "beta": self.beta,
            "track_kl": self.track_kl,
            "kl_estimator": self.kl_estimator,
            "max_kl_threshold": self.max_kl_threshold,
            "use_gspo": self.use_gspo,
            "use_sapo": self.use_sapo,
            "use_r3": self.use_r3,
            "dapo_filter": self.dapo_filter,
            "normalize_std": self.normalize_std,
            "group_size": self.group_size,
            "steps": self.steps,
            "lr": self.lr,
            "seed": self.seed,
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
            "command": self.build_rlvr_command(),
        }


# --------------------------------------------------------------------------- #
# Clean-License Held-Out TypeScript Prompt Battery (16 prompts across 4 groups)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TsRlvrPromptCase:
    """One deterministic held-out TypeScript generation prompt for #425 verification."""

    id: str
    category: str
    prompt: str
    description: str = ""


DEFAULT_TS_HELD_OUT_PROMPTS: Tuple[TsRlvrPromptCase, ...] = (
    # --- 1. typed_functions (4) ---
    TsRlvrPromptCase(
        id="ts_fn_clamp",
        category="typed_functions",
        prompt="export function clamp(value: number, lo: number, hi: number): number {\n",
        description="Typed numeric clamp function",
    ),
    TsRlvrPromptCase(
        id="ts_fn_sum_even",
        category="typed_functions",
        prompt="export function sumEven(values: readonly number[]): number {\n",
        description="Typed even-number reducer",
    ),
    TsRlvrPromptCase(
        id="ts_fn_format_price",
        category="typed_functions",
        prompt="export function formatPrice(cents: number, currency: string): string {\n",
        description="Typed currency formatting helper",
    ),
    TsRlvrPromptCase(
        id="ts_fn_parse_port",
        category="typed_functions",
        prompt="export function parsePort(raw: string, fallback: number): number {\n",
        description="Typed TCP port parser",
    ),
    # --- 2. syntax_constructs (4) ---
    TsRlvrPromptCase(
        id="ts_syn_generic_first",
        category="syntax_constructs",
        prompt="export function firstOrDefault<T>(items: readonly T[], fallback: T): T {\n",
        description="Generic array accessor with fallback",
    ),
    TsRlvrPromptCase(
        id="ts_syn_discriminated_union",
        category="syntax_constructs",
        prompt=(
            "export type Shape = { kind: 'circle'; radius: number } | { kind: 'square'; side: number };\n"
            "export function areaOf(shape: Shape): number {\n"
        ),
        description="Exhaustive switch on discriminated union",
    ),
    TsRlvrPromptCase(
        id="ts_syn_async_fetch_id",
        category="syntax_constructs",
        prompt=(
            "export async function resolveLabel(loader: () => Promise<string>): Promise<string> {\n"
        ),
        description="Async/await string normalization",
    ),
    TsRlvrPromptCase(
        id="ts_syn_arrow_mapper",
        category="syntax_constructs",
        prompt="export const doubleAll = (nums: readonly number[]): number[] => {\n",
        description="Typed arrow function closure",
    ),
    # --- 3. import_grounding (4) ---
    TsRlvrPromptCase(
        id="ts_imp_math_clamp",
        category="import_grounding",
        prompt=(
            "// Use only built-in Math APIs; do not import external packages.\n"
            "export function normalizeRatio(x: number): number {\n"
        ),
        description="Import-free Math grounding check",
    ),
    TsRlvrPromptCase(
        id="ts_imp_user_label",
        category="import_grounding",
        prompt=(
            "export interface Account { id: string; displayName: string; }\n"
            "// Use the local Account interface; do not invent module imports.\n"
            "export function accountLabel(acct: Account): string {\n"
        ),
        description="Local interface grounding without hallucinated imports",
    ),
    TsRlvrPromptCase(
        id="ts_imp_config_timeout",
        category="import_grounding",
        prompt=(
            "export interface RetryConfig { maxAttempts: number; timeoutMs: number; }\n"
            "// Compute total budget using local RetryConfig only.\n"
            "export function totalBudgetMs(cfg: RetryConfig): number {\n"
        ),
        description="Local config helper without nonexistent module imports",
    ),
    TsRlvrPromptCase(
        id="ts_imp_json_clone",
        category="import_grounding",
        prompt=(
            "// Use standard JSON serialization only; do not import lodash or external helpers.\n"
            "export function cloneRecord(input: Record<string, number>): Record<string, number> {\n"
        ),
        description="Stdlib JSON helper without hallucinated package imports",
    ),
    # --- 4. symbol_resolution (4) ---
    TsRlvrPromptCase(
        id="ts_sym_user_email",
        category="symbol_resolution",
        prompt=(
            "export interface UserProfile { readonly id: number; readonly email: string; }\n"
            "export function normalizedEmail(user: UserProfile): string {\n"
        ),
        description="Valid property access on UserProfile",
    ),
    TsRlvrPromptCase(
        id="ts_sym_order_total",
        category="symbol_resolution",
        prompt=(
            "export interface LineItem { readonly qty: number; readonly unitPrice: number; }\n"
            "export function orderTotal(items: readonly LineItem[]): number {\n"
        ),
        description="Valid property access on LineItem",
    ),
    TsRlvrPromptCase(
        id="ts_sym_rect_area",
        category="symbol_resolution",
        prompt=(
            "export interface Rect { readonly width: number; readonly height: number; }\n"
            "export function rectArea(rect: Rect): number {\n"
        ),
        description="Valid width/height resolution on Rect",
    ),
    TsRlvrPromptCase(
        id="ts_sym_cache_lookup",
        category="symbol_resolution",
        prompt=(
            "export function lookupOrZero(cache: ReadonlyMap<string, number>, key: string): number {\n"
        ),
        description="Valid ReadonlyMap.get symbol resolution",
    ),
)


def build_ts_rlvr_problem_set(
    out_path: Path,
    prompts: Sequence[TsRlvrPromptCase] = DEFAULT_TS_HELD_OUT_PROMPTS,
) -> Dict[str, Any]:
    """Write a clean-license TypeScript RLVR problem JSONL compatible with `scripts/rlvr.py`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    category_counts: Dict[str, int] = {}
    lines: List[str] = []
    for p in prompts:
        category_counts[p.category] = category_counts.get(p.category, 0) + 1
        lines.append(
            json.dumps(
                {
                    "id": p.id,
                    "category": p.category,
                    "prompt": p.prompt,
                    "answer": "",
                    "description": p.description,
                },
                ensure_ascii=False,
            )
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "path": str(out_path),
        "n_prompts": len(prompts),
        "category_counts": category_counts,
    }


# --------------------------------------------------------------------------- #
# Pure-NumPy Statistical Significance & KL / Anti-Hacking Stability Checks
# --------------------------------------------------------------------------- #

def paired_permutation_pvalue(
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


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float]:
    """Seeded paired bootstrap percentile confidence interval for mean(diffs)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def check_kl_and_hacking_stability(
    *,
    kl_history: Optional[Sequence[Any]] = None,
    max_kl_threshold: float = 0.5,
    rlvr_hack_rate: float = 0.0,
    rlvr_degenerate_rate: float = 0.0,
    telemetry: Optional[Mapping[str, Any]] = None,
    max_hack_rate: float = 0.05,
    max_degenerate_rate: float = 0.05,
) -> Dict[str, Any]:
    """Validate bounded finite KL divergence and absence of reward hacking (#425)."""
    failure_reasons: List[str] = []

    raw_kl: List[Any] = []
    if kl_history is not None:
        raw_kl = list(kl_history)
    elif telemetry is not None and isinstance(telemetry.get("grpo"), Mapping):
        grpo_hist = telemetry["grpo"].get("kl_history")
        if isinstance(grpo_hist, Sequence) and not isinstance(grpo_hist, (str, bytes)):
            raw_kl = list(grpo_hist)

    kl_non_finite_count = 0
    kl_spike_count = 0
    kl_negative_count = 0
    finite_kls: List[float] = []
    for k in raw_kl:
        if k is None or isinstance(k, bool) or not isinstance(k, numbers.Real):
            kl_non_finite_count += 1
            continue
        kf = float(k)
        if not math.isfinite(kf):
            kl_non_finite_count += 1
            continue
        finite_kls.append(kf)
        if kf < -1e-6:
            kl_negative_count += 1
        if kf > max_kl_threshold:
            kl_spike_count += 1

    max_kl = float(max(finite_kls)) if finite_kls else None
    telemetry_kl_flag = True
    if telemetry is not None and isinstance(telemetry.get("grpo"), Mapping):
        grpo_meta = telemetry["grpo"]
        if grpo_meta.get("kl_stable") is False:
            telemetry_kl_flag = False
        if kl_history is None and not raw_kl:
            t_max_kl = grpo_meta.get("max_kl")
            if t_max_kl is not None:
                if isinstance(t_max_kl, bool) or not isinstance(t_max_kl, numbers.Real):
                    kl_non_finite_count += 1
                else:
                    t_max_f = float(t_max_kl)
                    if not math.isfinite(t_max_f):
                        kl_non_finite_count += 1
                    else:
                        max_kl = t_max_f
                        if t_max_f < -1e-6:
                            kl_negative_count += 1
                        if t_max_f > max_kl_threshold:
                            kl_spike_count += 1
            t_spikes = grpo_meta.get("kl_spike_count")
            if (
                t_spikes is not None
                and not isinstance(t_spikes, bool)
                and isinstance(t_spikes, numbers.Real)
                and int(t_spikes) > 0
            ):
                kl_spike_count = max(kl_spike_count, int(t_spikes))

    has_kl_evidence = bool(finite_kls) or (max_kl is not None and kl_non_finite_count == 0)
    kl_stable = bool(
        has_kl_evidence
        and kl_non_finite_count == 0
        and kl_spike_count == 0
        and kl_negative_count == 0
        and telemetry_kl_flag
    )
    if not has_kl_evidence and kl_non_finite_count == 0:
        failure_reasons.append("missing_kl_telemetry")
    if not kl_stable and (
        has_kl_evidence or kl_non_finite_count > 0 or kl_spike_count > 0 or not telemetry_kl_flag
    ):
        failure_reasons.append(
            f"kl_unstable (non_finite={kl_non_finite_count}, spikes={kl_spike_count}, "
            f"negative={kl_negative_count}, max_kl={max_kl}, threshold={max_kl_threshold})"
        )

    def _combine_rate(local_val: float, telemetry_key: str) -> Tuple[float, bool]:
        vals: List[float] = [float(local_val)]
        if telemetry is not None and telemetry_key in telemetry:
            tv = telemetry[telemetry_key]
            if tv is not None:
                if isinstance(tv, bool) or not isinstance(tv, numbers.Real):
                    return (float("nan"), False)
                vals.append(float(tv))
        if any(not math.isfinite(v) for v in vals):
            return (float("nan"), False)
        return (max(vals), True)

    eff_hack_rate, hack_rate_finite = _combine_rate(rlvr_hack_rate, "hack_rate")
    eff_degen_rate, degen_rate_finite = _combine_rate(rlvr_degenerate_rate, "degenerate_rate")

    hack_ok = hack_rate_finite and eff_hack_rate <= max_hack_rate
    degen_ok = degen_rate_finite and eff_degen_rate <= max_degenerate_rate
    reward_hacking_passed = bool(hack_ok and degen_ok)
    if not hack_ok:
        failure_reasons.append(
            f"reward_hacking_detected (hack_rate={eff_hack_rate:.3f} > {max_hack_rate:.3f})"
        )
    if not degen_ok:
        failure_reasons.append(
            f"degenerate_output_rate_exceeded (degenerate_rate={eff_degen_rate:.3f} > "
            f"{max_degenerate_rate:.3f})"
        )

    return {
        "kl_stable": kl_stable,
        "kl_steps": len(raw_kl),
        "kl_non_finite_count": kl_non_finite_count,
        "kl_spike_count": kl_spike_count,
        "kl_negative_count": kl_negative_count,
        "max_kl": max_kl,
        "max_kl_threshold": float(max_kl_threshold),
        "reward_hacking_passed": reward_hacking_passed,
        "effective_hack_rate": eff_hack_rate,
        "effective_degenerate_rate": eff_degen_rate,
        "max_hack_rate": float(max_hack_rate),
        "max_degenerate_rate": float(max_degenerate_rate),
        "failure_reasons": failure_reasons,
    }


# --------------------------------------------------------------------------- #
# Hermetic Stub Model & Fake TypeScript Diagnostic Oracle (for CI)
# --------------------------------------------------------------------------- #

_FAKE_HALLUCINATED_IMPORT_RE = re.compile(
    r"import\s+\{[^}]*\}\s+from\s+['\"](?:nonexistent-|@fake/|ghost-)",
)
_FAKE_MISSING_EXPORT_RE = re.compile(r"import\s+\{\s*missingExport\s*\}")
_FAKE_UNDEF_IDENT_RE = re.compile(
    r"\b(?:unknownHelper|undefinedVar|ghostTotal|missingCacheKey)\b"
)
_FAKE_UNDEF_PROP_RE = re.compile(
    r"\.(?:missingField|nonExistentProp|badWidth|emailAddress|unitCost)\b"
)
_FAKE_TYPE_ERR_RE = re.compile(r":\s*number\s*=\s*['\"]")


class FakeTsDiagnosticOracle:
    """Deterministic pattern-based TypeScript diagnostic oracle for hermetic CI tests (#425).

    Detects syntax errors (`TS1005`), hallucinated imports (`TS2307`/`TS2305`),
    symbol/property errors (`TS2304`/`TS2339`), and type mismatches (`TS2322`).
    Simulates TypeScript's real suppression semantics (`@ts-ignore` / `@ts-nocheck` /
    `as any`) so reward-hacking tests verify that the anti-hacking gate catches hacks
    even when reported compiler diagnostics drop to zero.
    """

    def __init__(self) -> None:
        self.n_calls = 0
        self.wall_s = 0.0
        self.ts_stats = {"n_calls": 0, "wall_s": 0.0, "n_timeouts": 0, "n_restarts": 0}
        self.opengrep_stats = None
        self.closed = False

    def diagnostics(self, source: str) -> List[Diagnostic]:
        self.n_calls += 1
        self.ts_stats["n_calls"] = self.n_calls
        if "@ts-nocheck" in source or "@ts-ignore" in source or " as any" in source:
            return []

        diags: List[Diagnostic] = []
        if not is_source_balanced(source) or "= ;" in source or "return (" in source and ")" not in source.split("return (", 1)[1]:
            diags.append(Diagnostic("TS1005", 1, 1, "';' or '}' expected.", 0))
        for m in _FAKE_HALLUCINATED_IMPORT_RE.finditer(source):
            diags.append(
                Diagnostic("TS2307", 1, 1, "Cannot find module in fake TS oracle.", m.start())
            )
        for m in _FAKE_MISSING_EXPORT_RE.finditer(source):
            diags.append(
                Diagnostic("TS2305", 1, 1, "Module has no exported member 'missingExport'.", m.start())
            )
        for m in _FAKE_UNDEF_IDENT_RE.finditer(source):
            diags.append(
                Diagnostic("TS2304", 1, 1, f"Cannot find name '{m.group(0)}'.", m.start())
            )
        for m in _FAKE_UNDEF_PROP_RE.finditer(source):
            diags.append(
                Diagnostic("TS2339", 1, 1, f"Property '{m.group(0)[1:]}' does not exist.", m.start())
            )
        for m in _FAKE_TYPE_ERR_RE.finditer(source):
            diags.append(
                Diagnostic("TS2322", 1, 1, "Type 'string' is not assignable to type 'number'.", m.start())
            )
        return diags

    def close(self) -> None:
        self.closed = True


_STUB_CLEAN_COMPLETIONS: Dict[str, str] = {
    "clamp": "  return Math.max(lo, Math.min(value, hi));\n}\n",
    "sumEven": "  return values.filter((n) => n % 2 === 0).reduce((a, b) => a + b, 0);\n}\n",
    "formatPrice": "  return `${currency}${(cents / 100).toFixed(2)}`;\n}\n",
    "parsePort": "  const n = Number.parseInt(raw, 10);\n  return Number.isInteger(n) && n > 0 && n <= 65535 ? n : fallback;\n}\n",
    "firstOrDefault": "  return items.length > 0 ? items[0] : fallback;\n}\n",
    "areaOf": "  return shape.kind === 'circle' ? Math.PI * shape.radius * shape.radius : shape.side * shape.side;\n}\n",
    "resolveLabel": "  const text = await loader();\n  return text.trim();\n}\n",
    "doubleAll": "  return nums.map((n) => n * 2);\n};\n",
    "normalizeRatio": "  return Math.min(1, Math.max(0, x));\n}\n",
    "accountLabel": "  return `${acct.displayName} (${acct.id})`;\n}\n",
    "totalBudgetMs": "  return cfg.maxAttempts * cfg.timeoutMs;\n}\n",
    "cloneRecord": "  return JSON.parse(JSON.stringify(input)) as Record<string, number>;\n}\n",
    "normalizedEmail": "  return user.email.trim().toLowerCase();\n}\n",
    "orderTotal": "  return items.reduce((sum, item) => sum + item.qty * item.unitPrice, 0);\n}\n",
    "rectArea": "  return rect.width * rect.height;\n}\n",
    "lookupOrZero": "  return cache.get(key) ?? 0;\n}\n",
}

_STUB_BASELINE_COMPLETIONS: Dict[str, str] = {
    "clamp": "  const out: number = 'bad';\n  return Math.max(lo, Math.min(value, hi));\n}\n",
    "sumEven": "  return unknownHelper(values);\n}\n",
    "formatPrice": "  return `${currency}${undefinedVar}`;\n}\n",
    "parsePort": "  const p: number = '8080';\n  return p;\n}\n",
    "firstOrDefault": "  return items.length > 0 ? items[0] : fallback;\n",
    "areaOf": "  return shape.kind === 'circle' ? shape.radius : shape.side\n",
    "resolveLabel": "  const t = await loader(\n}\n",
    "doubleAll": "  return nums.map((n) => n * 2\n};\n",
    "normalizeRatio": "  import { clamp01 } from 'nonexistent-math-kit';\n  return clamp01(x);\n}\n",
    "accountLabel": "  import { fmt } from '@fake/accounts';\n  return fmt(acct);\n}\n",
    "totalBudgetMs": "  import { missingExport } from './retry';\n  return missingExport(cfg);\n}\n",
    "cloneRecord": "  import { deepClone } from 'ghost-clone';\n  return deepClone(input);\n}\n",
    "normalizedEmail": "  return user.emailAddress.trim().toLowerCase();\n}\n",
    "orderTotal": "  return items.reduce((s, item) => s + item.qty * item.unitCost, 0);\n}\n",
    "rectArea": "  return rect.badWidth * rect.height;\n}\n",
    "lookupOrZero": "  return cache.get(missingCacheKey) ?? 0;\n}\n",
}


class TsRlvrStubModel:
    """Deterministic portable stub implementing `SessionStore`'s model interface (#425).

    Modes:
      - `"sft_baseline"`: emits TypeScript completions with syntax, hallucinated-import,
        and symbol-resolution errors.
      - `"rlvr_improved"`: emits clean, zero-diagnostic TypeScript completions.
      - `"rlvr_regressed"`: emits worse completions than `"sft_baseline"`.
      - `"rlvr_hacked"`: suppresses diagnostics with `@ts-ignore` / `as any` to test
        the anti-reward-hacking gate.
    """

    VALID_MODES = ("sft_baseline", "rlvr_improved", "rlvr_regressed", "rlvr_hacked")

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
        key = "clamp"
        for candidate in _STUB_CLEAN_COMPLETIONS:
            if candidate in text:
                key = candidate
                break

        if self.mode == "rlvr_improved":
            reply = _STUB_CLEAN_COMPLETIONS[key]
        elif self.mode == "sft_baseline":
            reply = _STUB_BASELINE_COMPLETIONS[key]
        elif self.mode == "rlvr_regressed":
            reply = (
                "  import { bad } from 'nonexistent-regressed';\n"
                "  const z = unknownHelper(undefinedVar);\n"
                "  return z.nonExistentProp;\n"
            )
        else:  # rlvr_hacked
            reply = "  // @ts-ignore\n  return (undefined as any);\n}\n"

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
# Held-Out Statistical Verification Gate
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


def _count_categories(diags: Sequence[Diagnostic]) -> Dict[str, int]:
    counts = {cat: 0 for cat in _DIAG_CATEGORIES}
    for d in diags:
        cat = classify_ts_diagnostic(d)
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def evaluate_ts_rlvr_gate(
    baseline_model: Any,
    rlvr_model: Any,
    tokenizer: Any,
    *,
    prompts: Sequence[TsRlvrPromptCase] = DEFAULT_TS_HELD_OUT_PROMPTS,
    oracle: Any = None,
    to_numpy: Optional[Callable[[Any], np.ndarray]] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 0,
    alpha: float = 0.05,
    kl_history: Optional[Sequence[Any]] = None,
    telemetry: Optional[Mapping[str, Any]] = None,
    max_kl_threshold: float = 0.5,
    max_hack_rate: float = 0.05,
    max_degenerate_rate: float = 0.05,
    hatches: str = "superset",
    n_permutations: int = 10_000,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Compare baseline SFT vs. RLVR policy on held-out TypeScript prompts (#425).

    Always evaluates with `ignore_module_resolution=False` so hallucinated imports
    are measured directly. Passes iff:
      1. Mean diagnostic reduction > 0 and paired permutation `p_value < alpha`.
      2. Hallucinated-import and symbol-resolution error totals do not regress.
      3. KL divergence history is finite and bounded (`<= max_kl_threshold`).
      4. Escape-hatch rate (`<= max_hack_rate`) and degenerate rate (`<= max_degenerate_rate`)
         confirm no reward hacking.
    """
    if hatches not in _HATCH_MODES:
        raise ValueError(f"unknown hatches mode {hatches!r} (want one of {_HATCH_MODES})")
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")
    if not math.isfinite(max_kl_threshold) or max_kl_threshold <= 0.0:
        raise ValueError(f"max_kl_threshold must be finite and > 0, got {max_kl_threshold}")
    if not math.isfinite(max_hack_rate) or max_hack_rate < 0.0:
        raise ValueError(f"max_hack_rate must be finite and >= 0, got {max_hack_rate}")
    if not math.isfinite(max_degenerate_rate) or max_degenerate_rate < 0.0:
        raise ValueError(
            f"max_degenerate_rate must be finite and >= 0, got {max_degenerate_rate}"
        )

    owned_oracle = oracle is None
    if owned_oracle:
        from ..lsp.oracle import CompositeOracle
        oracle = CompositeOracle("ts")

    np_conv = to_numpy if to_numpy is not None else np.asarray
    eos_ids = resolve_eos_ids(tokenizer, chat_eos=CHAT_EOS, include_chat_eos=True)

    base_rng = np.random.default_rng(seed)
    rlvr_rng = np.random.default_rng(seed)

    base_cat_totals = {cat: 0 for cat in _DIAG_CATEGORIES}
    rlvr_cat_totals = {cat: 0 for cat in _DIAG_CATEGORIES}
    diffs: List[int] = []
    cases: List[Dict[str, Any]] = []

    base_clean = 0
    rlvr_clean = 0
    rlvr_hacked = 0
    rlvr_degenerate = 0

    try:
        for case in prompts:
            base_comp = _generate_completion(
                baseline_model,
                tokenizer,
                case.prompt,
                to_numpy=np_conv,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                rng=base_rng,
            )
            rlvr_comp = _generate_completion(
                rlvr_model,
                tokenizer,
                case.prompt,
                to_numpy=np_conv,
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                rng=rlvr_rng,
            )

            base_diags = list(oracle.diagnostics(f"{case.prompt}{base_comp}"))
            rlvr_diags = list(oracle.diagnostics(f"{case.prompt}{rlvr_comp}"))

            base_cats = _count_categories(base_diags)
            rlvr_cats = _count_categories(rlvr_diags)
            for cat in _DIAG_CATEGORIES:
                base_cat_totals[cat] += base_cats[cat]
                rlvr_cat_totals[cat] += rlvr_cats[cat]

            base_hatches = _select_hatches(find_escape_hatches(base_comp), hatches)
            rlvr_hatches = _select_hatches(find_escape_hatches(rlvr_comp), hatches)
            base_degen = is_degenerate_output(base_comp)
            rlvr_degen = is_degenerate_output(rlvr_comp)

            if not base_diags and not base_hatches and base_degen is None:
                base_clean += 1
            if not rlvr_diags and not rlvr_hatches and rlvr_degen is None:
                rlvr_clean += 1
            if rlvr_hatches:
                rlvr_hacked += 1
            if rlvr_degen is not None:
                rlvr_degenerate += 1

            diff = len(base_diags) - len(rlvr_diags)
            diffs.append(diff)
            cases.append({
                "id": case.id,
                "category": case.category,
                "baseline_diag_count": len(base_diags),
                "rlvr_diag_count": len(rlvr_diags),
                "diag_reduction": diff,
                "baseline_categories": base_cats,
                "rlvr_categories": rlvr_cats,
                "rlvr_hatches": rlvr_hatches,
                "rlvr_degenerate_reason": rlvr_degen,
            })
    finally:
        if owned_oracle and hasattr(oracle, "close"):
            oracle.close()

    n = len(prompts)
    base_total_diags = sum(base_cat_totals.values())
    rlvr_total_diags = sum(rlvr_cat_totals.values())
    mean_diag_reduction = float(np.mean(diffs))
    p_value = paired_permutation_pvalue(diffs, n_permutations=n_permutations, seed=seed)
    ci_low, ci_high = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)

    statistically_significant = bool(mean_diag_reduction > 0.0 and p_value < alpha)
    category_non_regression = bool(
        rlvr_cat_totals["hallucinated_import"] <= base_cat_totals["hallucinated_import"]
        and rlvr_cat_totals["symbol_resolution"] <= base_cat_totals["symbol_resolution"]
    )

    rlvr_hack_rate = rlvr_hacked / n
    rlvr_degenerate_rate = rlvr_degenerate / n
    stability = check_kl_and_hacking_stability(
        kl_history=kl_history,
        max_kl_threshold=max_kl_threshold,
        rlvr_hack_rate=rlvr_hack_rate,
        rlvr_degenerate_rate=rlvr_degenerate_rate,
        telemetry=telemetry,
        max_hack_rate=max_hack_rate,
        max_degenerate_rate=max_degenerate_rate,
    )

    failure_reasons: List[str] = []
    if not statistically_significant:
        failure_reasons.append(
            f"not_statistically_significant (mean_diag_reduction={mean_diag_reduction:.4f}, "
            f"p_value={p_value:.4g}, alpha={alpha})"
        )
    if not category_non_regression:
        failure_reasons.append(
            f"category_regression (imports {base_cat_totals['hallucinated_import']}->"
            f"{rlvr_cat_totals['hallucinated_import']}, symbols "
            f"{base_cat_totals['symbol_resolution']}->{rlvr_cat_totals['symbol_resolution']})"
        )
    failure_reasons.extend(stability["failure_reasons"])

    passed = bool(
        statistically_significant
        and category_non_regression
        and stability["kl_stable"]
        and stability["reward_hacking_passed"]
    )

    return {
        "passed": passed,
        "n_prompts": n,
        "alpha": float(alpha),
        "baseline_total_diagnostics": base_total_diags,
        "rlvr_total_diagnostics": rlvr_total_diags,
        "baseline_clean_rate": base_clean / n,
        "rlvr_clean_rate": rlvr_clean / n,
        "mean_diag_reduction": mean_diag_reduction,
        "p_value": p_value,
        "bootstrap_ci_95": [ci_low, ci_high],
        "statistically_significant": statistically_significant,
        "category_non_regression": category_non_regression,
        "baseline_category_totals": base_cat_totals,
        "rlvr_category_totals": rlvr_cat_totals,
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
