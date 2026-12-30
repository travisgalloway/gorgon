"""Seam guard: nothing portable may import a hardware backend.

If importing the interface or any above-the-seam package pulls in `mlx` or torch's
CUDA stack, the migration plan is broken. The check runs in a FRESH subprocess,
not in-process, for two reasons:

  * pytest imports every test module at collection, and the test files already
    import nearly all the portable modules — an in-process re-import is a
    sys.modules cache hit that re-triggers nothing, so a real module-level
    backend import would be invisible (a false pass).
  * the old design deleted mlx/torch from sys.modules to compensate, which made
    any later fresh import of a native backend inside a test body abort the
    interpreter.

A fresh interpreter makes every import genuinely fresh and leaves this process's
sys.modules untouched.
"""

import subprocess
import sys
from pathlib import Path

try:
    import mlx.core  # noqa: F401 — presence probe for the mechanism self-test
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

import pytest


PORTABLE_MODULES = [
    "src.model.interface",
    "src.model.contracts",
    "src.model.blocks",
    "src.model.engram",
    "src.model.backend",
    "src.model.critic",
    "src.model.sizing",
    "src.model.train_time",
    "src.data.loader",
    "src.data.corpus",
    "src.data.corpus_registry",
    "src.data.storage",
    "src.data.r2_sync",
    "src.data.compile_cache",
    "src.data.r2_shard_stream",
    "src.data.datatrove_pipeline",
    "src.data.official_docs_stager",
    "src.data.filters",
    "src.data.dedup",
    "src.data.shard",
    "src.data.pack",
    "src.data.ast_fim",
    "src.data.repo_graph",
    "src.data.stack_v2",
    "src.data.vocab_sample",
    "src.data.ts_clean",
    "src.data.split",
    "src.data.download",
    "src.data.tokenize",
    "src.data.instruct_format",
    "src.data.chat_template",
    "src.data.instruct_sft",
    "src.data.reasoning_traces",
    "src.data.reasoning_sft",
    "src.data.tool_sources",
    "src.data.tool_sft",
    "src.data.dual_mode_sft",
    "src.data.synthetic_sft",
    "src.runtime.sandbox",
    "src.runtime.sandbox_preflight",
    "src.data.sft_data",
    "src.data.sft_loader",
    "src.data.sft_corpus",
    "src.data.sft_sources",
    "src.data.dpo_data",
    "src.data.dpo_loader",
    "src.data.dpo_sources",
    "src.data.dpo_trajectories",
    "src.data.posttrain_delta",
    "src.data.rlvr_sources",
    "src.data.rlvr_569",
    "src.train.dpo_math",
    "src.train.grpo",
    "src.train.async_rlvr",
    "src.train.rollout_client",
    "src.train.mtp_distill",
    "src.train.post_sft_guard",
    "src.train.azr",
    "src.train.sdpo",
    "src.train.verifiers",
    "src.train.verifiers.core",
    "src.train.verifiers.architecture",
    "src.train.verifiers.cloud_infra",
    "src.train.verifiers.data_contracts",
    "src.train.verifiers.execution",
    "src.train.verifiers.mutations",
    "src.train.verifiers.refactoring",
    "src.train.verifiers.repository_context",
    "src.train.verifiers.schema_evolution",
    "src.train.verifiers.systems_mobile",
    "src.train.verifiers.web_backend",
    "src.train.diagnostic_supervision",
    "src.train.critic_train",
    "src.train.schedule",
    "src.train.checkpoint",
    "src.train.checkpoint_soup",
    "src.train.cuda_bench_gates",
    "src.train.consolidate",
    "src.train.preemption",
    "src.train.loss_scale",
    "src.train.moe_balance",
    "src.train.parallel",
    "src.train.upcycle",
    "src.train.dense_poc_run",
    "src.train.small_moe_run",
    "src.train.small_moe_poc_run",
    "src.train.poc_sft",
    "src.train.mvp_sft",
    "src.train.poc_rlvr",
    "src.train.mvp_rlvr",
    "src.train.mvp_dpo",
    "src.train.large_moe_run",
    "src.train.mvp_pretrain",
    "src.train.loop",
    "src.train.selective_loss",
    "src.train.curriculum",
    "src.train.stream",
    "src.train.replay",
    "src.train.logging",
    "src.eval.val_loss",
    "src.eval.quantize",
    "src.eval.quant_rotations",
    "src.eval.long_context",
    "src.eval.fim_eval",
    "src.eval.code_suite",
    "src.eval.poc_post_train_eval",
    "src.eval.mtp_code_bench",
    "src.eval.code_recall",
    "src.eval.prose_recall",
    "src.eval.code_needle",
    "src.eval.domain_bpb",
    "src.eval.moe_routing",
    "src.eval.routing_poc_run",
    "src.eval.external_sets",
    "src.eval.olmes_adapter",
    "src.eval.bfcl_adapter",
    "src.eval.mcp_eval",
    "src.eval.skillsbench_eval",
    "src.eval.web_extract_eval",
    "src.eval.agentic_suite",
    "src.eval.retrieval_probe",
    "src.eval.state_tracking",
    "src.eval.ablation_sweep",
    "src.eval.probes",
    "src.eval.ts_error_eval",
    "src.eval.lsp_eval",
    "src.eval.ssi_contract",
    "src.eval.cross_path",
    "src.lsp.tsc",
    "src.lsp.prettier",
    "src.lsp.diagnostics",
    "src.lsp.lm",
    "src.lsp.harness",
    "src.lsp.chat",
    "src.lsp.diffusion",
    "src.lsp.execute",
    "src.lsp.jsonrpc",
    "src.lsp.ts_lsp",
    "src.lsp.ts_service",
    "src.lsp.ts_server_direct",
    "src.lsp.opengrep",
    "src.serve.constrained",
    "src.lsp.completion_mask",
    "src.lsp.masked_decode",
    "src.lsp.oracle",
    "src.lsp.ts_boundaries",
    "src.lsp.process_reward",
    "src.lsp.cli_diagnostics",
    "src.conformance.forward_step_parity",
    "src.conformance.backend_parity",
    "src.conformance.doc_boundary_parity",
    "src.conformance.prefill_decode_parity",
    "src.conformance.quant_parity",
    "src.conformance.grad_parity",
    "src.conformance.init_health",
    "src.conformance.state_norm_audit",
    "src.conformance.scalar_stability",
    "src.conformance.tolerances",
    "src.conformance.fixture_digest",
    "src.serve.sessions",
    "src.serve.rewind",
    "src.serve.sampling",
    "src.serve.generate",
    "src.serve.server",
    "src.serve.spec_decode",
    "src.serve.grammar",
    "src.ops",
    "src.ops.cloud",
    "src.ops.cloud.models",
    "src.ops.cloud.protocol",
    "src.ops.cloud.http",
    "src.ops.cloud.runpod",
    "src.ops.cloud.shadeform",
    "src.ops.cloud.vast",
    "src.ops.cloud.skypilot",
    "src.ops.cloud.colab",
    "src.ops.cloud.registry",
    "src.ops.fleet",
    "src.ops.fleet.lease",
    "src.ops.fleet.preflight",
    "src.ops.fleet.state",
    "src.ops.fleet.scheduler",
    "src.ops.fleet.advisor",
    "src.ops.fleet.runner",
]

FORBIDDEN_ROOTS = ("mlx", "torch", "bitsandbytes", "fla", "triton")


def _run_guard(modules):
    """Import `modules` in a fresh interpreter; fail if a backend lands in sys.modules."""
    code = (
        "import sys, importlib\n"
        f"for mod in {modules!r}:\n"
        "    importlib.import_module(mod)\n"
        # Match by top-level package so submodules (mlx.core, torch._C, ...) also fail.
        f"leaked = sorted({{m for m in sys.modules if m.split('.')[0] in {FORBIDDEN_ROOTS!r}}})\n"
        "assert not leaked, f'backend leaked above the seam: {leaked}'\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, "-c", code],
                          cwd=repo_root, capture_output=True, text=True)


def test_portable_modules_do_not_import_backends():
    res = _run_guard(PORTABLE_MODULES)
    assert res.returncode == 0, f"seam guard failed:\n{res.stderr}"


LSP_ISOLATED_MODULES = [
    m for m in PORTABLE_MODULES
    if m.startswith(("src.serve.", "src.runtime."))
]


def _run_lsp_isolation_guard(modules):
    """Import `modules` in a fresh interpreter; fail if `src.lsp` lands in sys.modules."""
    code = (
        "import sys, importlib\n"
        f"for mod in {modules!r}:\n"
        "    importlib.import_module(mod)\n"
        "leaked = sorted(m for m in sys.modules if m == 'src.lsp' or m.startswith('src.lsp.'))\n"
        "assert not leaked, f'src.lsp leaked into inference/agent/runtime modules: {leaked}'\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, "-c", code],
                          cwd=repo_root, capture_output=True, text=True)


def test_inference_and_agent_modules_do_not_import_lsp():
    assert LSP_ISOLATED_MODULES, "LSP_ISOLATED_MODULES must not be empty"
    res = _run_lsp_isolation_guard(LSP_ISOLATED_MODULES)
    assert res.returncode == 0, f"LSP isolation guard failed:\n{res.stderr}"


@pytest.mark.skipif(not HAVE_MLX, reason="mlx unavailable")
def test_guard_mechanism_detects_leaks():
    # The MLX backend legitimately imports mlx; the guard must flag it, proving
    # the check is not vacuously green.
    res = _run_guard(["src.model.mlx_backend"])
    assert res.returncode != 0, "guard failed to detect a known backend import"
    assert "backend leaked above the seam" in res.stderr
