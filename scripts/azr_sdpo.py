"""Stage 4 driver: Post-SFT AZR Proposer-Solver Self-Play + On-Policy SDPO/GKD (#551).

Orchestrates Gorgon's Stage 4 post-SFT reasoning loop behind `get_backend()`:
1. Enforces mandatory post-SFT provenance (`src/train/post_sft_guard.py`) before any
   model load or rollout step (explicitly rejecting zero-SFT / `pretrain` checkpoints).
2. Runs zero-external-data AZR proposer-solver self-play (`src/train/azr.py`) over
   deduction, abduction, and induction coding tasks in Python & TypeScript, verified
   through isolated read-only test harness sandboxes (`src/runtime/sandbox.py`) and
   `AsyncVerifierQueue` (`src/train/async_rlvr.py`), updating policy weights via
   GSPO + R3 + DAPO (`src/train/grpo.py`).
3. Distills verified passing rollouts on-policy via token-level SDPO/GKD
   (`make_sdpo_train_step`) from a frozen Gorgon policy snapshot (zero external teacher).
4. Emits unbiased `pass@k` coverage and token-level entropy / collapse telemetry to
   `<out>/metrics.jsonl` and `<out>/telemetry.json`.

Usage (real backend):
    .venv/bin/python scripts/azr_sdpo.py --config config/code-large-v2.yaml \\
        --init runs/sft/weights.safetensors --out runs/stage4_azr_sdpo \\
        --steps 100 --group-size 4 --kl-mode reverse_kl

Hermetic offline dry-run (CI / no-backend verification):
    .venv/bin/python scripts/azr_sdpo.py --init runs/sft/weights.safetensors \\
        --out runs/stage4_dry --steps 4 --group-size 4 --stub-model
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.runtime.sandbox import ExecutionResult, SandboxProvider
from src.train.azr import (
    AZR_LANGUAGES,
    AZR_TASK_TYPES,
    CC0_SEED_TASKS,
    AZRConfig,
    AZRSelfPlayOrchestrator,
    AZRTask,
    AZRVerifier,
)
from src.train.checkpoint import save_stage_provenance
from src.train.grpo import (
    DEFAULT_GSPO_EPS_HIGH,
    DEFAULT_GSPO_EPS_LOW,
    DEFAULT_TIS_CAP,
    align_rollout_routing_for_training,
)
from src.train.post_sft_guard import build_stage_provenance
from src.train.sdpo import (
    SDPOConfig,
    evaluate_coverage_and_entropy,
    sdpo_token_kl,
    verify_sdpo_post_sft,
)


class _StubHermeticSandbox(SandboxProvider):
    """In-process sandbox used strictly for `--stub-model` offline CI smoke runs."""

    def __init__(self, workspace_dir: Path, test_harness_dir: Path) -> None:
        self.workspace_dir = workspace_dir
        self.test_harness_dir = test_harness_dir

    def run_command(self, cmd, *, cwd=None, timeout=None, env=None) -> ExecutionResult:
        sol_py = self.workspace_dir / "solution.py"
        if sol_py.exists():
            code = sol_py.read_text(encoding="utf-8")
            harness = (self.test_harness_dir / "test_solution.py").read_text(encoding="utf-8")
            ns: Dict[str, Any] = {}
            try:
                exec(compile(code, "solution.py", "exec"), ns)
                test_lines = [
                    ln for ln in harness.splitlines()
                    if not ln.startswith(("import sys", "sys.path", "from solution"))
                ]
                exec(compile("\n".join(test_lines), "test_solution.py", "exec"), ns)
                return ExecutionResult(exit_code=0, stdout="AZR_OK\n")
            except Exception as exc:
                return ExecutionResult(exit_code=1, stderr=str(exc))

        sol_ts = self.workspace_dir / "solution.mts"
        if sol_ts.exists():
            code = sol_ts.read_text(encoding="utf-8")
            if "return" in code and "FAIL_STUB" not in code:
                return ExecutionResult(exit_code=0, stdout="AZR_OK\n")
            return ExecutionResult(exit_code=1, stderr="stub ts fail")
        return ExecutionResult(exit_code=1, stderr="missing solution")


class _VocabBoundedByteTokenizer:
    """Byte-level tokenizer bounded to `vocab_size` (offline `--stub-model` / tiny configs)."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = max(1, int(vocab_size))
        self.eos_token_id: Optional[int] = None

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        if self.vocab_size >= 256:
            return list(raw)
        return [b % self.vocab_size for b in raw]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "replace")


class _HFTokenizerJsonWrapper:
    """Thin adapter around `tokenizers.Tokenizer.from_file` exposing `.encode`/`.decode`."""

    def __init__(self, tok) -> None:
        self._tok = tok
        self.vocab_size = int(tok.get_vocab_size())
        self.eos_token_id = tok.token_to_id("<|im_end|>")
        if self.eos_token_id is None:
            self.eos_token_id = tok.token_to_id("<|endoftext|>")

    def encode(self, text: str) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tok.decode([int(i) for i in ids], skip_special_tokens=False))


def _resolve_tokenizer(args: argparse.Namespace, vocab_size: int):
    """Load a real tokenizer for real-backend runs, with clean fallback for tiny synthetic configs."""
    if args.stub_model or args.byte_fallback or args.tokenizer == "byte":
        return _VocabBoundedByteTokenizer(vocab_size)

    from src.data.tokenize import (
        M12_VOCAB_SIZE,
        inspect_tokenizer_vocab_size,
        load_m12_tokenizer,
        load_olmo_tokenizer,
        load_qwen3_tokenizer,
        load_qwen25_tokenizer,
        load_starcoder2_tokenizer,
    )

    choice = str(args.tokenizer).strip()
    if choice == "m12":
        return load_m12_tokenizer(args.model_id)
    if choice == "qwen3":
        return load_qwen3_tokenizer(args.model_id)
    if choice == "qwen25":
        return load_qwen25_tokenizer(args.model_id)
    if choice == "olmo":
        return load_olmo_tokenizer(args.model_id)
    if choice == "starcoder2":
        return load_starcoder2_tokenizer(args.model_id)

    if choice != "auto":
        tok_path = Path(choice)
        if not tok_path.exists():
            raise FileNotFoundError(f"--tokenizer path not found: {tok_path}")
        resolved = tok_path / "tokenizer.json" if tok_path.is_dir() else tok_path
        if inspect_tokenizer_vocab_size(resolved) <= M12_VOCAB_SIZE:
            return load_m12_tokenizer(str(resolved))
        from tokenizers import Tokenizer as _HFTokenizer

        return _HFTokenizerJsonWrapper(_HFTokenizer.from_file(str(resolved)))

    # auto: tiny synthetic configs (vocab_size <= 256) cleanly use bounded byte encoding.
    if vocab_size <= 256:
        return _VocabBoundedByteTokenizer(vocab_size)
    try:
        return load_m12_tokenizer(args.model_id)
    except FileNotFoundError:
        pass
    if vocab_size > 65536:
        return load_qwen25_tokenizer(args.model_id)
    return load_olmo_tokenizer(args.model_id)


def _make_token_batch(backend_name: str, arr_np: np.ndarray):
    if backend_name == "mlx":
        import mlx.core as mx

        return mx.array(arr_np)
    if backend_name != "cuda":
        raise ValueError(f"unsupported backend {backend_name!r}; expected 'mlx' or 'cuda'")
    return np.asarray(arr_np, dtype=np.int64)


def _forward_no_grad(backend, model, inputs_np: np.ndarray) -> np.ndarray:
    ctx = contextlib.nullcontext()
    if backend.name == "cuda":
        import torch

        ctx = torch.no_grad()
    with ctx:
        return np.asarray(backend.to_numpy(model.forward(inputs_np)), dtype=np.float32)


def _collate_rollouts(
    rollouts: Sequence[Tuple[Sequence[int], Sequence[int]]],
    advantages: np.ndarray,
    *,
    ref_logp: Optional[np.ndarray] = None,
    old_logp: Optional[np.ndarray] = None,
    replay_routing: Optional[List[np.ndarray]] = None,
    pad_id: int = 0,
):
    """Collate (prompt_ids, gen_ids) rollouts into a GRPO/GSPO/R3/TIS micro-batch tuple."""
    fulls = [list(p) + list(g) for p, g in rollouts]
    glens = [len(g) for _, g in rollouts]
    max_len = max(len(f) for f in fulls)
    B = len(fulls)
    full = np.full((B, max_len), pad_id, dtype=np.int64)
    gen_mask = np.zeros((B, max_len), dtype=np.float32)
    for i, (f, gl) in enumerate(zip(fulls, glens)):
        full[i, :len(f)] = f
        gen_mask[i, len(f) - gl:len(f)] = 1.0
    inputs, targets, mask = full[:, :-1], full[:, 1:], gen_mask[:, 1:]
    adv_arr = np.asarray(advantages, dtype=np.float32)
    if replay_routing is not None:
        ref_arr = np.asarray(ref_logp, dtype=np.float32) if ref_logp is not None else None
        old_arr = np.asarray(old_logp, dtype=np.float32) if old_logp is not None else None
        return inputs, targets, mask, adv_arr, ref_arr, old_arr, replay_routing
    if old_logp is not None:
        ref_arr = np.asarray(ref_logp, dtype=np.float32) if ref_logp is not None else None
        return inputs, targets, mask, adv_arr, ref_arr, np.asarray(old_logp, dtype=np.float32)
    if ref_logp is not None:
        return inputs, targets, mask, adv_arr, np.asarray(ref_logp, dtype=np.float32)
    return inputs, targets, mask, adv_arr


def _sample_from_model(
    backend,
    model,
    tok,
    prompt_text: str,
    k: int,
    *,
    vocab_size: int,
    seq_len: int,
    rng: np.random.Generator,
    temperature: float,
    top_k: int,
    max_new_tokens: int,
    eos: Optional[int],
    eos_set: set[int],
    record_routing: bool,
) -> Tuple[List[Tuple[List[int], List[int]]], List[str], np.ndarray, Optional[List[Any]]]:
    """Sample `k` completions from `model`, recording rollout log-probs and optional MoE R3 routing."""
    from src.serve.sampling import sample

    raw_prompt_ids = [int(t) % vocab_size for t in tok.encode(prompt_text)]
    max_gen = max(1, min(int(max_new_tokens), max(1, seq_len - 1)))
    max_prompt = max(1, seq_len - max_gen)
    prompt_ids = raw_prompt_ids[-max_prompt:] if raw_prompt_ids else [eos or 0]

    p_np = np.repeat(np.asarray(prompt_ids, dtype=np.int64)[None, :], k, axis=0)
    p_batch = _make_token_batch(backend.name, p_np)
    recorded_routing = None
    if record_routing:
        model.pop_moe_recorded_routing()
        model.set_moe_routing_record(True)

    rollout_ctx = contextlib.nullcontext()
    if backend.name == "cuda":
        import torch

        rollout_ctx = torch.no_grad()

    np_to = backend.to_numpy
    batched_gens: List[List[int]] = [[] for _ in range(k)]
    rollout_logp = np.zeros(k, dtype=np.float64)
    finished = [False] * k
    rngs = [np.random.default_rng(int(rng.integers(1 << 30))) for _ in range(k)]

    try:
        with rollout_ctx:
            logits, state = model.prefill(p_batch, last_only=True)
            logits_np = np_to(logits)
            for _ in range(max_gen):
                next_tokens: List[int] = []
                all_done = True
                for j in range(k):
                    if finished[j]:
                        next_tokens.append(eos or 0)
                        continue
                    row = np.asarray(logits_np[j], dtype=np.float64).reshape(-1)
                    tk = int(sample(logits_np[j], temperature=temperature, top_k=top_k, rng=rngs[j]))
                    row_max = float(row.max())
                    lse = row_max + float(np.log(np.exp(row - row_max).sum()))
                    rollout_logp[j] += float(row[tk] - lse)
                    batched_gens[j].append(tk)
                    if (eos is not None and tk == eos) or (eos_set and tk in eos_set):
                        finished[j] = True
                        next_tokens.append(tk)
                    else:
                        all_done = False
                        next_tokens.append(tk)
                if all_done:
                    break
                step_batch = _make_token_batch(backend.name, np.asarray(next_tokens, dtype=np.int64))
                logits, state = model.step(step_batch, state)
                logits_np = np_to(logits)
    finally:
        if record_routing:
            model.set_moe_routing_record(False)
            recorded_routing = model.pop_moe_recorded_routing()

    rollouts = [(prompt_ids, g or [eos or 0]) for g in batched_gens]
    decoded = [tok.decode(g) for g in batched_gens]
    return rollouts, decoded, rollout_logp, recorded_routing


def _encode_bytes_batch(
    prompts: Sequence[str],
    completions: Sequence[str],
    *,
    vocab_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode (prompt, completion) pairs into byte-level (inputs, targets, mask)."""
    fulls: List[List[int]] = []
    clens: List[int] = []
    for p, c in zip(prompts, completions):
        p_ids = [b % vocab_size for b in p.encode("utf-8")][:64] or [1]
        c_ids = [b % vocab_size for b in c.encode("utf-8")][:64] or [2]
        fulls.append(p_ids + c_ids)
        clens.append(len(c_ids))
    max_len = max(len(f) for f in fulls)
    B = len(fulls)
    full = np.zeros((B, max_len), dtype=np.int64)
    gen_mask = np.zeros((B, max_len), dtype=np.float32)
    for i, (f, cl) in enumerate(zip(fulls, clens)):
        full[i, :len(f)] = f
        gen_mask[i, len(f) - cl:len(f)] = 1.0
    return full[:, :-1], full[:, 1:], gen_mask[:, 1:]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", type=Path, default=Path("config/poc.yaml"))
    ap.add_argument("--init", type=Path, required=True, help="verified post-SFT checkpoint")
    ap.add_argument("--teacher", type=Path, default=None,
                    help="frozen Gorgon teacher snapshot (default: --init)")
    ap.add_argument("--out", type=Path, default=Path("runs/stage4_azr_sdpo"))
    ap.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    ap.add_argument("--tokenizer", default="auto",
                    help="tokenizer preset (auto|m12|qwen3|qwen25|olmo|starcoder2|byte) or path to tokenizer.json")
    ap.add_argument("--model-id", default=None, help="optional HF model_id or tokenizer path override")
    ap.add_argument("--byte-fallback", action="store_true",
                    help="explicit offline byte-level tokenizer fallback")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--group-size", type=int, default=4, help="solver completions K per task (>=2)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--propose-from-model", action=argparse.BooleanOptionalAction, default=True,
                    help="sample AZR task proposals from the policy model in real-backend mode")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--proposer-reward-mode", choices=("balanced", "azr_learnability"), default="balanced")
    ap.add_argument("--invalid-task-penalty", type=float, default=-1.0)
    ap.add_argument("--kl-mode", choices=("reverse_kl", "forward_kl", "jsd"), default="reverse_kl")
    ap.add_argument("--sdpo-temperature", type=float, default=1.0)
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--min-entropy-threshold", type=float, default=0.05)
    ap.add_argument("--use-sdpo", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-lsp-oracle", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--use-gspo", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gspo-eps-low", type=float, default=DEFAULT_GSPO_EPS_LOW)
    ap.add_argument("--gspo-eps-high", type=float, default=DEFAULT_GSPO_EPS_HIGH)
    ap.add_argument("--use-r3", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dapo-filter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-tis", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--tis-cap", type=float, default=DEFAULT_TIS_CAP)
    ap.add_argument("--async-queue-size", type=int, default=8)
    ap.add_argument("--verifier-workers", type=int, default=2)
    ap.add_argument("--max-staleness", type=int, default=1)
    ap.add_argument("--require-multi-turn-sft", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--stub-model", action="store_true",
                    help="hermetic offline dry-run without loading MLX/CUDA backends or containers")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    sandbox_factory: Optional[Callable[[Path, Path], SandboxProvider]] = None,
) -> Dict[str, Any]:
    args = _parse_args(argv)
    if args.steps < 1:
        raise SystemExit(f"--steps must be >= 1, got {args.steps}")

    # 1. Unconditional post-SFT ordering guard BEFORE any model load or rollout.
    teacher_path = args.teacher or args.init
    sft_prov = verify_sdpo_post_sft(
        args.init,
        teacher_checkpoint=teacher_path,
        require_multi_turn=args.require_multi_turn_sft,
    )

    azr_cfg = AZRConfig(
        solver_group_size=args.group_size,
        proposer_reward_mode=args.proposer_reward_mode,
        invalid_task_penalty=args.invalid_task_penalty,
        use_lsp_oracle=args.use_lsp_oracle,
        async_queue_size=args.async_queue_size,
        async_num_workers=max(1, args.verifier_workers),
        max_staleness=args.max_staleness,
        use_gspo=args.use_gspo,
        gspo_eps_low=args.gspo_eps_low,
        gspo_eps_high=args.gspo_eps_high,
        use_r3=args.use_r3,
        dapo_filter=args.dapo_filter,
        use_tis=args.use_tis,
        tis_cap=args.tis_cap,
        require_multi_turn_sft=args.require_multi_turn_sft,
        seed=args.seed,
    )
    sdpo_cfg = SDPOConfig(
        kl_mode=args.kl_mode,
        temperature=args.sdpo_temperature,
        jsd_beta=args.jsd_beta,
        ce_weight=args.ce_weight,
        min_entropy_threshold=args.min_entropy_threshold,
        require_multi_turn_sft=args.require_multi_turn_sft,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    telemetry_path = out_dir / "telemetry.json"
    weights_path = out_dir / "weights.safetensors"

    rng = np.random.default_rng(args.seed)
    backend = None
    cfg = None
    model = None
    teacher_model = None
    grpo_step = None
    sdpo_step = None
    tok = None
    eos: Optional[int] = None
    eos_set: set[int] = set()
    vocab_size = 64
    r3_active = False

    if not args.stub_model:
        from src.data import chat_template
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.serve.generate import resolve_eos_ids
        from src.train.checkpoint import check_weight_keys, load_weights_dict
        from src.train.moe_balance import attach_balancer, balancer_for_config

        backend = get_backend(args.backend)
        backend.seed(args.seed)
        cfg = load_config(str(args.config))
        vocab_size = int(cfg.vocab_size)
        tok = _resolve_tokenizer(args, vocab_size)
        eos_set = set(resolve_eos_ids(tok, chat_eos=chat_template.CHAT_EOS, include_chat_eos=True))
        eos = getattr(tok, "eos_token_id", None)
        if eos is None and eos_set:
            eos = next(iter(eos_set))

        model = backend.model_cls(cfg)
        init_w = load_weights_dict(str(args.init))
        check_weight_keys(init_w, model._portable_state_dict(), where=f"--init {args.init}")
        model._load_portable(init_w)

        teacher_model = backend.model_cls(cfg)
        teacher_w = init_w if teacher_path == args.init else load_weights_dict(str(teacher_path))
        check_weight_keys(teacher_w, teacher_model._portable_state_dict(), where=f"--teacher {teacher_path}")
        teacher_model._load_portable(teacher_w)

        opt = backend.make_optimizer(model, args.lr)
        balancer = balancer_for_config(cfg)
        attach_balancer(balancer, model)
        has_moe_routing = bool(
            hasattr(model, "moe_blocks")
            and model.moe_blocks()
            and cfg.top_k < cfg.n_experts
        )
        r3_active = bool(azr_cfg.use_r3 and has_moe_routing)
        grpo_step = backend.make_grpo_train_step(
            model,
            opt,
            balancer=balancer,
            use_gspo=azr_cfg.use_gspo,
            eps_low=azr_cfg.gspo_eps_low,
            eps_high=azr_cfg.gspo_eps_high,
            use_tis=azr_cfg.use_tis,
            tis_cap=azr_cfg.tis_cap,
        )
        if args.use_sdpo:
            sdpo_step = backend.make_sdpo_train_step(
                model,
                teacher_model,
                opt,
                balancer=balancer,
                kl_mode=sdpo_cfg.kl_mode,
                temperature=sdpo_cfg.temperature,
                jsd_beta=sdpo_cfg.jsd_beta,
                ce_weight=sdpo_cfg.ce_weight,
            )

    resolved_sandbox_factory = (
        sandbox_factory
        if sandbox_factory is not None
        else (_StubHermeticSandbox if args.stub_model else None)
    )
    verifier = AZRVerifier(
        sandbox_factory=resolved_sandbox_factory,
        timeout_s=azr_cfg.sandbox_timeout_s,
        memory_limit=azr_cfg.sandbox_memory_limit,
        pids_limit=azr_cfg.sandbox_pids_limit,
        use_lsp_oracle=azr_cfg.use_lsp_oracle,
        lsp_static_weight=azr_cfg.lsp_static_weight,
    )

    problem_outcomes: List[Tuple[int, int]] = []
    step_records: List[Dict[str, Any]] = []
    last_logits: Optional[np.ndarray] = None
    last_mask: Optional[np.ndarray] = None
    step_rollout_cache: Dict[str, Any] = {}

    def _stub_solver(task: AZRTask, k: int) -> List[str]:
        # Produce mixed pass/fail completions (half correct, half failing) so DAPO + SDPO
        # both exercise real non-zero-variance updates in offline dry-runs.
        n_pass = max(1, k // 2)
        fail_code = (
            "def solve(*args, **kwargs):\n    return None\n"
            if task.language == "python"
            else "export function solve() { return null; } // FAIL_STUB\n"
        )
        return [task.program] * n_pass + [fail_code] * (k - n_pass)

    def _model_solver(task: AZRTask, k: int) -> List[str]:
        assert backend is not None and model is not None and cfg is not None and tok is not None
        rollouts, decoded, rollout_logp, recorded_routing = _sample_from_model(
            backend,
            model,
            tok,
            task.prompt,
            k,
            vocab_size=vocab_size,
            seq_len=int(cfg.seq_len),
            rng=rng,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            eos=eos,
            eos_set=eos_set,
            record_routing=r3_active,
        )
        step_rollout_cache["rollouts"] = rollouts
        step_rollout_cache["rollout_logp"] = rollout_logp
        step_rollout_cache["recorded_routing"] = recorded_routing
        return decoded

    mode_lang_pairs = [
        (tt, lang)
        for tt in sorted(AZR_TASK_TYPES)
        for lang in sorted(AZR_LANGUAGES)
    ]

    with AZRSelfPlayOrchestrator(
        args.init,
        config=azr_cfg,
        verifier=verifier,
        explicit_provenance=sft_prov,
    ) as orch:
        with metrics_path.open("w", encoding="utf-8") as mf:
            for step_idx in range(args.steps):
                step_rollout_cache.clear()
                proposed_task: Optional[AZRTask] = None
                raw_proposal: Optional[str] = None
                if args.stub_model:
                    proposed_task = CC0_SEED_TASKS[step_idx % len(CC0_SEED_TASKS)]
                elif args.propose_from_model:
                    assert backend is not None and model is not None and cfg is not None and tok is not None
                    tt, lang = mode_lang_pairs[step_idx % len(mode_lang_pairs)]
                    proposer_prompt = orch.buffer.build_proposer_prompt(tt, lang, rng)
                    _, prop_texts, _, _ = _sample_from_model(
                        backend,
                        model,
                        tok,
                        proposer_prompt,
                        1,
                        vocab_size=vocab_size,
                        seq_len=int(cfg.seq_len),
                        rng=rng,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        max_new_tokens=args.max_new_tokens,
                        eos=eos,
                        eos_set=eos_set,
                        record_routing=False,
                    )
                    raw_proposal = prop_texts[0]

                def _on_verified(
                    verified_task: AZRTask,
                    completions: List[str],
                    rewards_arr: np.ndarray,
                    adv_arr: np.ndarray,
                ) -> Dict[str, Any]:
                    nonlocal last_logits, last_mask
                    metrics_out: Dict[str, Any] = {}
                    if args.stub_model:
                        inputs, targets, mask = _encode_bytes_batch(
                            [verified_task.prompt] * len(completions),
                            completions,
                            vocab_size=vocab_size,
                        )
                        s_logits = rng.standard_normal(
                            (inputs.shape[0], inputs.shape[1], vocab_size)
                        ).astype(np.float32)
                        t_logits = (
                            s_logits
                            + 0.1 * rng.standard_normal(s_logits.shape).astype(np.float32)
                        )
                        last_logits = s_logits
                        last_mask = mask
                        if args.use_sdpo:
                            sdpo_loss, sdpo_stats = sdpo_token_kl(
                                s_logits,
                                t_logits,
                                mask,
                                kl_mode=sdpo_cfg.kl_mode,
                                temperature=sdpo_cfg.temperature,
                                jsd_beta=sdpo_cfg.jsd_beta,
                                targets=targets,
                                ce_weight=sdpo_cfg.ce_weight,
                            )
                            metrics_out["sdpo_loss"] = sdpo_loss
                            metrics_out["sdpo_kl_loss"] = sdpo_stats["kl_loss"]
                        return metrics_out

                    # Real backend GSPO/R3/TIS update on full solver group
                    assert grpo_step is not None and model is not None and backend is not None and cfg is not None
                    rollouts = step_rollout_cache.get("rollouts")
                    rollout_logp = step_rollout_cache.get("rollout_logp")
                    recorded_routing = step_rollout_cache.get("recorded_routing")

                    if rollouts is not None:
                        base_in, base_tgt, base_mask, _ = _collate_rollouts(rollouts, adv_arr)
                    else:
                        base_in, base_tgt, base_mask = _encode_bytes_batch(
                            [verified_task.prompt] * len(completions),
                            completions,
                            vocab_size=vocab_size,
                        )
                        rollouts = [
                            (base_in[i].tolist(), base_tgt[i].tolist())
                            for i in range(base_in.shape[0])
                        ]

                    replay_routing = None
                    if r3_active and recorded_routing:
                        replay_routing = align_rollout_routing_for_training(
                            recorded_routing, seq_len=base_in.shape[1], top_k=int(cfg.top_k)
                        )
                    old_lp = (
                        np.asarray(rollout_logp, dtype=np.float32)
                        if (
                            rollout_logp is not None
                            and (azr_cfg.use_gspo or azr_cfg.use_r3 or azr_cfg.use_tis)
                        )
                        else None
                    )
                    mb = _collate_rollouts(
                        rollouts,
                        adv_arr,
                        ref_logp=None,
                        old_logp=old_lp,
                        replay_routing=replay_routing,
                    )
                    g_out = grpo_step(model, [mb], args.lr)
                    metrics_out["grpo_loss"] = float(g_out.get("loss", 0.0))
                    for k_metric in ("train_rollout_kl", "tis_mean_weight", "tis_trunc_frac", "tis_ess"):
                        if k_metric in g_out:
                            metrics_out[k_metric] = float(g_out[k_metric])

                    # On-policy SDPO self-distillation strictly over verified passing rollouts
                    pass_idx = [i for i, r in enumerate(rewards_arr) if r >= 1.0]
                    if args.use_sdpo and sdpo_step is not None and pass_idx:
                        p_in = base_in[pass_idx]
                        p_tgt = base_tgt[pass_idx]
                        p_mask = base_mask[pass_idx]
                        s_out = sdpo_step(model, [(p_in, p_tgt, p_mask)], args.lr)
                        metrics_out["sdpo_loss"] = float(s_out.get("loss", 0.0))

                    # Always update entropy telemetry from the solver batch (even when --no-use-sdpo or pass_idx is empty)
                    last_logits = _forward_no_grad(backend, model, base_in)
                    last_mask = base_mask
                    return metrics_out

                res = orch.run_step(
                    step_idx,
                    proposed_task=proposed_task,
                    raw_proposal=raw_proposal,
                    solver_fn=(_stub_solver if args.stub_model else _model_solver),
                    on_verified_batch=_on_verified,
                )
                if not args.stub_model and res.dapo_skipped and step_rollout_cache.get("rollouts"):
                    assert backend is not None and model is not None
                    s_in, _, s_mask, _ = _collate_rollouts(
                        step_rollout_cache["rollouts"],
                        np.zeros((len(step_rollout_cache["rollouts"]),), dtype=np.float32),
                    )
                    last_logits = _forward_no_grad(backend, model, s_in)
                    last_mask = s_mask
                n_total = len(res.solver_rewards)
                n_correct = sum(1 for r in res.solver_rewards if r >= 1.0)
                if n_total > 0:
                    problem_outcomes.append((n_total, n_correct))

                cov = evaluate_coverage_and_entropy(
                    problem_outcomes,
                    logits=last_logits,
                    mask=last_mask,
                    k_values=tuple(k for k in sdpo_cfg.pass_k_values if k <= max(1, args.group_size)),
                    min_entropy_threshold=sdpo_cfg.min_entropy_threshold,
                )
                rec = {
                    "step": step_idx,
                    "policy_version": res.policy_version,
                    "task_id": res.task_id,
                    "proposer_reward": res.proposer_reward,
                    "solver_pass_rate": res.solver_pass_rate,
                    "dapo_skipped": res.dapo_skipped,
                    "buffer_size": res.buffer_size,
                    "train_metrics": res.train_metrics,
                    "pass_at_k": cov["pass_at_k"],
                    "mean_token_entropy": cov["mean_token_entropy"],
                    "entropy_collapsed": cov["entropy_collapsed"],
                }
                step_records.append(rec)
                mf.write(json.dumps(rec) + "\n")

    final_cov = evaluate_coverage_and_entropy(
        problem_outcomes,
        logits=last_logits,
        mask=last_mask,
        k_values=tuple(k for k in sdpo_cfg.pass_k_values if k <= max(1, args.group_size)),
        min_entropy_threshold=sdpo_cfg.min_entropy_threshold,
    )
    summary = {
        "steps": args.steps,
        "stub_model": bool(args.stub_model),
        "backend": "stub" if args.stub_model else (backend.name if backend is not None else "unknown"),
        "kl_mode": sdpo_cfg.kl_mode,
        "use_sdpo": bool(args.use_sdpo),
        "init_provenance": sft_prov,
        "coverage_and_entropy": final_cov,
        "n_step_records": len(step_records),
    }
    telemetry_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not args.stub_model and model is not None:
        model.save(str(weights_path))
        save_stage_provenance(
            str(weights_path),
            build_stage_provenance(
                "sdpo" if args.use_sdpo else "azr",
                sft_completed=True,
                sft_steps=sft_prov.get("sft_steps"),
                multi_turn=bool(sft_prov.get("multi_turn", False)),
                source_checkpoint=str(args.init),
            ),
        )

    return summary


if __name__ == "__main__":
    main()
