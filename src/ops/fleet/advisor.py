"""Bounded Gemini escalation advisor with secret redaction and invariant guards (#623).

Invoked ONLY on unclassified errors, repeated crash loops, or loss-NaN/divergence
(never on deterministic failure classes such as `PREFLIGHT_*`, `BUDGET_EXHAUSTED`,
or single-occurrence preemption). Uses the official `google-genai` SDK imported
lazily so portable imports and mocked tests work without `google-genai` installed.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
import re
import time
import urllib.parse
from typing import Any, Callable, Mapping, Optional, Sequence

from .state import AdvisorAuditEntry

DEFAULT_ADVISOR_MODEL = "gemini-2.5-flash"
ADVISOR_MODEL_ENV = "GORGON_ADVISOR_MODEL"

WHITELISTED_LAUNCH_FLAGS: frozenset[str] = frozenset(
    {
        "micro_batch_size",
        "grad_accum_steps",
        "activation_checkpointing",
        "nccl_timeout_sec",
        "dataloader_num_workers",
    }
)

_COMMIT_ID_RE = re.compile(r"^commit-\d+-\d+$")

# Secret redaction patterns applied recursively before any diagnostic leaves the process.
_SENSITIVE_KEY_RE = re.compile(
    r"^(?:R2_.*|AWS_.*|HF_TOKEN|.*_API_KEY|.*_SECRET|.*_TOKEN|.*_PASSWORD|AUTHORIZATION|X-API-KEY)$",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"((?:Bearer|Basic)\s+)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_HEADER_API_KEY_RE = re.compile(r"(X-API-KEY\s*[:=]\s*)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s@]+)@")
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_key|key|token|access_token|secret)=)[^&\s]+",
    re.IGNORECASE,
)
_INLINE_ENV_SECRET_RE = re.compile(
    r"(\b(?:R2_[A-Z0-9_]+|AWS_[A-Z0-9_]+|HF_TOKEN|[A-Z0-9_]+_(?:API_KEY|SECRET|TOKEN|PASSWORD))[\"']?\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;\"']+)",
    re.IGNORECASE,
)

# Deterministic failure classes that MUST bypass the escalation advisor.
_DETERMINISTIC_BYPASS_CODES: frozenset[str] = frozenset(
    {
        "BUDGET_EXHAUSTED",
        "PREEMPTED",
        "SPOT_PREEMPTION",
        "HEARTBEAT_STALE",
        "COMPLETED",
        "DRAINED",
    }
)

_LOSS_DIVERGENCE_CODES: frozenset[str] = frozenset(
    {
        "LOSS_NAN",
        "LOSS_NAN_DIVERGENCE",
        "LOSS_DIVERGENCE",
    }
)


class AdvisorTrigger(str, Enum):
    """Allowed escalation triggers for the bounded advisor."""

    UNCLASSIFIED_ERROR = "UNCLASSIFIED_ERROR"
    REPEATED_CRASH_LOOP = "REPEATED_CRASH_LOOP"
    LOSS_NAN_DIVERGENCE = "LOSS_NAN_DIVERGENCE"


class AdvisorAction(str, Enum):
    """Closed action allowlist returned by the bounded advisor."""

    QUARANTINE_HOST_AND_RETRY = "QUARANTINE_HOST_AND_RETRY"
    ADJUST_LAUNCH_FLAGS = "ADJUST_LAUNCH_FLAGS"
    ROLLBACK_CHECKPOINT = "ROLLBACK_CHECKPOINT"
    HALT_AND_ALERT = "HALT_AND_ALERT"


ADVISOR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [a.value for a in AdvisorAction],
        },
        "rationale": {"type": "string"},
        "adjusted_flags": {
            "type": "object",
            "properties": {
                "micro_batch_size": {"type": "integer"},
                "grad_accum_steps": {"type": "integer"},
                "activation_checkpointing": {"type": "boolean"},
                "nccl_timeout_sec": {"type": "number"},
                "dataloader_num_workers": {"type": "integer"},
            },
        },
        "target_commit_id": {"type": "string", "nullable": True},
    },
    "required": ["action", "rationale"],
}


def should_escalate(
    failure_code: Optional[str],
    *,
    crash_streak: int = 0,
    crash_loop_threshold: int = 3,
    loss_diverged: bool = False,
) -> Optional[AdvisorTrigger]:
    """Determine whether a failure should invoke the escalation advisor.

    Deterministic failure classes (`PREFLIGHT_*`, `BUDGET_EXHAUSTED`, and single
    preemption / single stale heartbeat) ALWAYS return `None` so deterministic
    state-machine rules handle them without LLM calls.
    """
    code = (failure_code or "").strip().upper()
    if code.startswith("PREFLIGHT_") or code == "BUDGET_EXHAUSTED":
        return None
    if loss_diverged or code in _LOSS_DIVERGENCE_CODES:
        return AdvisorTrigger.LOSS_NAN_DIVERGENCE
    if code in _DETERMINISTIC_BYPASS_CODES:
        if crash_streak >= crash_loop_threshold and code not in ("BUDGET_EXHAUSTED", "COMPLETED", "DRAINED"):
            return AdvisorTrigger.REPEATED_CRASH_LOOP
        return None
    if crash_streak >= crash_loop_threshold:
        return AdvisorTrigger.REPEATED_CRASH_LOOP
    if code:
        return AdvisorTrigger.UNCLASSIFIED_ERROR
    return None


def _scrub_string(text: str, extra_secrets: Sequence[str] = ()) -> str:
    out = str(text)
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED]")
            encoded = urllib.parse.quote(secret, safe="")
            if encoded != secret:
                out = out.replace(encoded, "[REDACTED]")
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _HEADER_API_KEY_RE.sub(r"\1[REDACTED]", out)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    out = _INLINE_ENV_SECRET_RE.sub(r"\1[REDACTED]", out)
    return out


def scrub_secrets(value: Any, *, extra_secrets: Sequence[str] = ()) -> Any:
    """Recursively redact secrets from strings, mappings, and sequences."""
    if isinstance(value, str):
        return _scrub_string(value, extra_secrets)
    if isinstance(value, Mapping):
        scrubbed: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key = str(raw_k)
            if _SENSITIVE_KEY_RE.match(key):
                scrubbed[key] = "[REDACTED]"
            else:
                scrubbed[key] = scrub_secrets(raw_v, extra_secrets=extra_secrets)
        return scrubbed
    if isinstance(value, list):
        return [scrub_secrets(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [scrub_secrets(item, extra_secrets=extra_secrets) for item in value]
    return value


def validate_launch_flag_adjustment(
    current_flags: Mapping[str, Any],
    proposed_flags: Any,
    *,
    global_tokens_per_step: Optional[int],
    seq_len: Optional[int] = None,
    dp_size: int = 1,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate `ADJUST_LAUNCH_FLAGS` against the flag whitelist and `global_tokens_per_step`.

    Returns `(is_valid, reason, merged_flags)`.
    """
    if not isinstance(proposed_flags, Mapping) or not proposed_flags:
        return False, "adjusted_flags must be a non-empty object", {}

    unknown_keys = sorted(str(k) for k in proposed_flags if str(k) not in WHITELISTED_LAUNCH_FLAGS)
    if unknown_keys:
        return False, f"non-whitelisted launch flags: {', '.join(unknown_keys)}", {}

    validated_patch: dict[str, Any] = {}
    for key, val in proposed_flags.items():
        if key in ("micro_batch_size", "grad_accum_steps"):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                return False, f"{key} must be an integer >= 1, got {val!r}", {}
            validated_patch[key] = int(val)
        elif key == "activation_checkpointing":
            if not isinstance(val, bool):
                return False, f"activation_checkpointing must be a boolean, got {val!r}", {}
            validated_patch[key] = val
        elif key == "nccl_timeout_sec":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return False, f"nccl_timeout_sec must be finite, got {val!r}", {}
            fval = float(val)
            if fval < 30.0 or fval > 7200.0:
                return False, f"nccl_timeout_sec must be in [30, 7200], got {fval}", {}
            validated_patch[key] = fval
        elif key == "dataloader_num_workers":
            if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 64):
                return False, f"dataloader_num_workers must be in [0, 64], got {val!r}", {}
            validated_patch[key] = int(val)

    merged = dict(current_flags)
    merged.update(validated_patch)

    touches_batch_math = "micro_batch_size" in validated_patch or "grad_accum_steps" in validated_patch
    if global_tokens_per_step is not None and (
        touches_batch_math or ("micro_batch_size" in merged and "grad_accum_steps" in merged)
    ):
        if isinstance(global_tokens_per_step, bool) or global_tokens_per_step < 1:
            return False, f"invalid global_tokens_per_step: {global_tokens_per_step!r}", {}
        mbs = merged.get("micro_batch_size")
        ga = merged.get("grad_accum_steps")
        eff_seq = seq_len if seq_len is not None else merged.get("seq_len")
        if (
            isinstance(mbs, bool)
            or not isinstance(mbs, int)
            or mbs < 1
            or isinstance(ga, bool)
            or not isinstance(ga, int)
            or ga < 1
            or isinstance(eff_seq, bool)
            or not isinstance(eff_seq, int)
            or eff_seq < 1
            or isinstance(dp_size, bool)
            or not isinstance(dp_size, int)
            or dp_size < 1
        ):
            return (
                False,
                "cannot verify global_tokens_per_step invariant: missing positive micro_batch_size, grad_accum_steps, seq_len, or dp_size",
                {},
            )
        computed = mbs * ga * eff_seq * dp_size
        if computed != global_tokens_per_step:
            return (
                False,
                f"global_tokens_per_step invariant violated: {mbs}*{ga}*{eff_seq}*{dp_size}={computed} != {global_tokens_per_step}",
                {},
            )
    elif touches_batch_math:
        old_mbs = current_flags.get("micro_batch_size")
        old_ga = current_flags.get("grad_accum_steps")
        new_mbs = merged.get("micro_batch_size")
        new_ga = merged.get("grad_accum_steps")
        if (
            isinstance(old_mbs, bool)
            or not isinstance(old_mbs, int)
            or old_mbs < 1
            or isinstance(old_ga, bool)
            or not isinstance(old_ga, int)
            or old_ga < 1
            or isinstance(new_mbs, bool)
            or not isinstance(new_mbs, int)
            or new_mbs < 1
            or isinstance(new_ga, bool)
            or not isinstance(new_ga, int)
            or new_ga < 1
        ):
            return (
                False,
                "cannot verify global_tokens_per_step invariant: missing baseline micro_batch_size/grad_accum_steps",
                {},
            )
        if (new_mbs * new_ga) != (old_mbs * old_ga):
            return (
                False,
                f"global_tokens_per_step invariant violated: {new_mbs}*{new_ga}={new_mbs * new_ga} != {old_mbs}*{old_ga}={old_mbs * old_ga}",
                {},
            )

    return True, "ok", merged


@dataclass(frozen=True)
class AdvisorConfig:
    """Configuration for the bounded Gemini escalation advisor."""

    model: str = field(
        default_factory=lambda: os.environ.get(ADVISOR_MODEL_ENV, "").strip() or DEFAULT_ADVISOR_MODEL
    )
    max_advisor_calls: int = 3
    cooldown_seconds: float = 900.0
    timeout_seconds: float = 30.0
    crash_loop_threshold: int = 3
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"advisor model must be non-empty, got {self.model!r}")
        if isinstance(self.max_advisor_calls, bool) or self.max_advisor_calls < 0:
            raise ValueError(f"max_advisor_calls must be >= 0, got {self.max_advisor_calls!r}")
        if (
            isinstance(self.cooldown_seconds, bool)
            or not math.isfinite(float(self.cooldown_seconds))
            or float(self.cooldown_seconds) < 0.0
        ):
            raise ValueError(f"cooldown_seconds must be finite and >= 0, got {self.cooldown_seconds!r}")
        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(float(self.timeout_seconds))
            or float(self.timeout_seconds) <= 0.0
        ):
            raise ValueError(f"timeout_seconds must be finite and > 0, got {self.timeout_seconds!r}")
        if isinstance(self.crash_loop_threshold, bool) or self.crash_loop_threshold < 1:
            raise ValueError(
                f"crash_loop_threshold must be >= 1, got {self.crash_loop_threshold!r}"
            )


@dataclass(frozen=True)
class AdvisorDecision:
    """Validated escalation decision produced by `EscalationAdvisor`."""

    action: AdvisorAction
    trigger: AdvisorTrigger
    rationale: str
    adjusted_flags: dict[str, Any] = field(default_factory=dict)
    target_commit_id: Optional[str] = None
    invoked_model: Optional[str] = None
    fallback: bool = False
    fallback_reason: Optional[str] = None

    def to_audit_entry(self, timestamp: float) -> AdvisorAuditEntry:
        payload: dict[str, Any] = {}
        if self.adjusted_flags:
            payload["adjusted_flags"] = dict(self.adjusted_flags)
        if self.target_commit_id is not None:
            payload["target_commit_id"] = self.target_commit_id
        return AdvisorAuditEntry(
            timestamp=float(timestamp),
            trigger=self.trigger.value,
            action=self.action.value,
            rationale=self.rationale,
            invoked_model=self.invoked_model,
            payload=payload,
            fallback=self.fallback,
            fallback_reason=self.fallback_reason,
        )


AdvisorClientFn = Callable[[dict[str, Any], AdvisorConfig], Any]


class _MissingApiKeyError(RuntimeError):
    """Raised internally when no Gemini API key is configured."""


class _SdkNotInstalledError(RuntimeError):
    """Raised internally when `google-genai` is not installed."""


class EscalationAdvisor:
    """Bounded, secret-scrubbing Gemini escalation advisor with fail-safe defaults."""

    def __init__(
        self,
        config: Optional[AdvisorConfig] = None,
        *,
        client_fn: Optional[AdvisorClientFn] = None,
        api_key_envs: Sequence[str] = ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or AdvisorConfig()
        self._client_fn = client_fn
        self._api_key_envs = tuple(api_key_envs)
        self._clock = clock

    def _resolve_api_key(self) -> Optional[str]:
        for env_name in self._api_key_envs:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return None

    def _call_gemini(self, payload: dict[str, Any], config: AdvisorConfig) -> Any:
        """Invoke the official `google-genai` SDK lazily with strict JSON schema."""
        api_key = self._resolve_api_key()
        if not api_key:
            raise _MissingApiKeyError("GEMINI_API_KEY / GOOGLE_API_KEY is not set")

        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise _SdkNotInstalledError("google-genai is not installed") from exc

        http_options = types.HttpOptions(timeout=int(max(1, round(config.timeout_seconds * 1000))))
        client = genai.Client(api_key=api_key, http_options=http_options)
        prompt = (
            "You are a bounded ML training fleet recovery advisor. "
            "Choose exactly one action from the schema enum based on the sanitized diagnostics. "
            "Never invent non-whitelisted flags or alter global_tokens_per_step.\n\n"
            f"DIAGNOSTICS_JSON:\n{json.dumps(payload, allow_nan=False)}"
        )
        response = client.models.generate_content(
            model=config.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ADVISOR_RESPONSE_SCHEMA,
                temperature=0.0,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("empty response text from Gemini advisor")
        return text

    @staticmethod
    def _fallback_halt(
        trigger: AdvisorTrigger,
        reason: str,
        *,
        invoked_model: Optional[str] = None,
    ) -> AdvisorDecision:
        return AdvisorDecision(
            action=AdvisorAction.HALT_AND_ALERT,
            trigger=trigger,
            rationale=f"Deterministic fail-safe halt ({reason}).",
            invoked_model=invoked_model,
            fallback=True,
            fallback_reason=reason,
        )

    def consult(
        self,
        *,
        trigger: AdvisorTrigger,
        diagnostics: Mapping[str, Any],
        current_flags: Mapping[str, Any] = (),  # type: ignore[assignment]
        global_tokens_per_step: Optional[int] = None,
        seq_len: Optional[int] = None,
        dp_size: int = 1,
        audit_log: Sequence[AdvisorAuditEntry] = (),
        now: Optional[float] = None,
        extra_secrets: Sequence[str] = (),
    ) -> AdvisorDecision:
        """Consult the bounded advisor and return a validated `AdvisorDecision`."""
        ts = float(self._clock() if now is None else now)
        if not isinstance(trigger, AdvisorTrigger):
            trigger = AdvisorTrigger(str(trigger))
        flags_map = dict(current_flags) if isinstance(current_flags, Mapping) else {}

        if not self.config.enabled:
            return self._fallback_halt(trigger, "advisor_disabled")

        counted_calls = [
            entry
            for entry in audit_log
            if entry.fallback_reason not in ("advisor_disabled", "max_advisor_calls_reached", "cooldown_active")
        ]
        if len(counted_calls) >= self.config.max_advisor_calls:
            return self._fallback_halt(trigger, "max_advisor_calls_reached")

        if counted_calls:
            last_call_ts = max(entry.timestamp for entry in counted_calls)
            if (ts - last_call_ts) < self.config.cooldown_seconds:
                return self._fallback_halt(trigger, "cooldown_active")

        # Always collect known env secrets so raw values are scrubbed even if embedded in logs.
        env_secrets = list(extra_secrets)
        for env_k, env_v in os.environ.items():
            if env_v and len(env_v) >= 4 and _SENSITIVE_KEY_RE.match(env_k):
                env_secrets.append(env_v)

        sanitized_diagnostics = scrub_secrets(dict(diagnostics), extra_secrets=env_secrets)
        sanitized_flags = scrub_secrets(flags_map, extra_secrets=env_secrets)
        request_payload: dict[str, Any] = {
            "trigger": trigger.value,
            "diagnostics": sanitized_diagnostics,
            "current_flags": sanitized_flags,
            "global_tokens_per_step": global_tokens_per_step,
            "seq_len": seq_len,
            "dp_size": dp_size,
            "allowed_actions": [a.value for a in AdvisorAction],
            "whitelisted_launch_flags": sorted(WHITELISTED_LAUNCH_FLAGS),
        }

        invoker = self._client_fn if self._client_fn is not None else self._call_gemini
        try:
            raw_resp = invoker(request_payload, self.config)
        except _MissingApiKeyError:
            return self._fallback_halt(trigger, "missing_api_key")
        except _SdkNotInstalledError:
            return self._fallback_halt(trigger, "sdk_not_installed")
        except TimeoutError:
            return self._fallback_halt(trigger, "advisor_timeout", invoked_model=self.config.model)
        except Exception as exc:  # noqa: BLE001
            return self._fallback_halt(
                trigger,
                f"advisor_error:{type(exc).__name__}",
                invoked_model=self.config.model,
            )

        if isinstance(raw_resp, str):
            try:
                parsed = json.loads(raw_resp)
            except json.JSONDecodeError:
                return self._fallback_halt(trigger, "invalid_json", invoked_model=self.config.model)
        elif isinstance(raw_resp, Mapping):
            parsed = dict(raw_resp)
        else:
            return self._fallback_halt(trigger, "invalid_response_type", invoked_model=self.config.model)

        if not isinstance(parsed, dict):
            return self._fallback_halt(trigger, "invalid_response_object", invoked_model=self.config.model)

        raw_action = parsed.get("action")
        try:
            action = AdvisorAction(str(raw_action))
        except ValueError:
            return self._fallback_halt(
                trigger,
                f"invalid_action:{raw_action!r}",
                invoked_model=self.config.model,
            )

        rationale = str(parsed.get("rationale") or "").strip() or f"Advisor selected {action.value}."

        if action == AdvisorAction.ADJUST_LAUNCH_FLAGS:
            proposed = parsed.get("adjusted_flags")
            ok, reason, merged = validate_launch_flag_adjustment(
                flags_map,
                proposed,
                global_tokens_per_step=global_tokens_per_step,
                seq_len=seq_len,
                dp_size=dp_size,
            )
            if not ok:
                return self._fallback_halt(
                    trigger,
                    f"invalid_launch_flags:{reason}",
                    invoked_model=self.config.model,
                )
            return AdvisorDecision(
                action=action,
                trigger=trigger,
                rationale=rationale,
                adjusted_flags=merged,
                invoked_model=self.config.model,
                fallback=False,
            )

        if action == AdvisorAction.ROLLBACK_CHECKPOINT:
            target_commit = parsed.get("target_commit_id")
            if target_commit is not None:
                if not isinstance(target_commit, str) or not _COMMIT_ID_RE.match(target_commit.strip()):
                    return self._fallback_halt(
                        trigger,
                        f"invalid_commit_id:{target_commit!r}",
                        invoked_model=self.config.model,
                    )
                target_commit = target_commit.strip()
            return AdvisorDecision(
                action=action,
                trigger=trigger,
                rationale=rationale,
                target_commit_id=target_commit,
                invoked_model=self.config.model,
                fallback=False,
            )

        return AdvisorDecision(
            action=action,
            trigger=trigger,
            rationale=rationale,
            invoked_model=self.config.model,
            fallback=False,
        )
