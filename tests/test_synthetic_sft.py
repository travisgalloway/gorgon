"""Tests for clean-license multi-lab OpenRouter synthetic SFT trajectory pipeline (#495).

Covers:
- OpenRouter OSI-permissive allowlist & mandatory `provider.enforce_distillable_text: true`
- Eval-only dataset isolation (`assert_dataset_allowed`) & canary/holdout decontamination
- Agent Skills (`SKILL.md` progressive disclosure, `update_plan`, ~20% abstention) track
- Firecrawl / web-search / noisy-HTML / MCP-chained research-to-code track
- Automated rejection sampling & pluggable `SandboxProvider` execution verification
- Hard `--max-budget-usd` cap, token/cost telemetry, provenance preservation, and
  50-trajectory offline smoke parity with `tool_sources.py`, `tool_sft.py`, and `chat_template.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.data import chat_template
from src.data.synthetic_sft import (
    ALLOWED_OPENROUTER_MODELS,
    DEFAULT_TEACHER_ROTATION,
    BudgetExhaustedError,
    BudgetTracker,
    OpenRouterClient,
    TeacherRotator,
    _apply_workspace_edits,
    build_system_prompt,
    generate_noisy_html_fixture,
    generate_synthetic_dataset,
    is_public_http_url,
    load_holdout_decontaminator,
    load_skillmd_seeds,
    load_synthetic_jsonl,
    load_web_seeds,
    make_offline_mock_transport,
    synthesize_trajectory,
    validate_openrouter_payload,
    validate_teacher_model,
    verify_trajectory,
)
from src.data.tool_sft import _row_schema_valid, _valid_rows, build_tool_sft
from src.data.tool_sources import (
    _LOADERS,
    SOURCE_LICENSES,
    format_tool_call,
    format_tool_response,
    iter_tool_sft,
    load_synthetic_sft,
)
from src.runtime.sandbox import (
    ContainerSandbox,
    ExecutionResult,
    LocalSandboxProvider,
    SandboxProvider,
)


# --------------------------------------------------------------------------- #
# 1. OpenRouter OSI-Permissive Allowlist, Distillable Routing & Budget Cap
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "model_id,expected_license",
    [
        ("qwen/qwen3-32b", "apache-2.0"),
        ("qwen/qwen3-235b-a22b", "apache-2.0"),
        ("qwen/qwen3-coder-480b-a35b", "apache-2.0"),
        ("deepseek/deepseek-chat-v3-0324", "mit"),
        ("deepseek/deepseek-v3.2", "mit"),
        ("deepseek/deepseek-r1", "mit"),
        ("deepseek/deepseek-r1-0528", "mit"),
        ("openai/gpt-oss-120b", "apache-2.0"),
        ("mistralai/devstral-small", "apache-2.0"),
        ("mistralai/devstral-small-2505", "apache-2.0"),
        ("mistralai/mistral-small-3.1-24b-instruct", "apache-2.0"),
    ],
)
def test_allowlisted_osi_models_pass_and_emit_distillable_payload(model_id: str, expected_license: str):
    spec = validate_teacher_model(model_id)
    assert spec.license == expected_license
    client = OpenRouterClient()
    payload = client.build_request_payload(
        model_id, [{"role": "user", "content": "hello"}]
    )
    assert payload["model"] == model_id
    assert payload["provider"] == {"enforce_distillable_text": True}
    validate_openrouter_payload(payload)


@pytest.mark.parametrize(
    "forbidden_model",
    [
        # Proprietary APIs
        "anthropic/claude-3.7-sonnet",
        "anthropic/claude-sonnet-4",
        "google/gemini-2.5-pro",
        "openai/gpt-4o",
        "openai/o3",
        # Community-license traps
        "meta-llama/llama-3.3-70b-instruct",
        "google/gemma-3-27b-it",
        # Mistral Research License (MRL)
        "mistralai/mistral-large-2411",
        "mistralai/codestral-2501",
        "mistralai/pixtral-large-2411",
        # Unlisted / empty
        "unknown-org/mystery-model-70b",
        "",
    ],
)
def test_forbidden_models_rejected_before_network_call(forbidden_model: str):
    called = []

    def _boom_transport(payload: dict, headers: dict) -> dict:
        called.append(payload)
        return {}

    client = OpenRouterClient(transport=_boom_transport)
    with pytest.raises(ValueError):
        validate_teacher_model(forbidden_model)
    with pytest.raises(ValueError):
        client.complete(forbidden_model, [{"role": "user", "content": "hi"}])
    assert called == []


def test_disabling_or_omitting_enforce_distillable_text_is_rejected():
    client = OpenRouterClient()
    with pytest.raises(ValueError, match="enforce_distillable_text"):
        client.build_request_payload(
            "qwen/qwen3-32b",
            [{"role": "user", "content": "hi"}],
            provider_overrides={"enforce_distillable_text": False},
        )
    with pytest.raises(ValueError, match="enforce_distillable_text"):
        client.build_request_payload(
            "qwen/qwen3-32b",
            [{"role": "user", "content": "hi"}],
            provider_overrides={"sort": "price"},  # omitted enforce_distillable_text
        )
    with pytest.raises(ValueError, match="enforce_distillable_text"):
        client.build_request_payload(
            "qwen/qwen3-32b",
            [{"role": "user", "content": "hi"}],
            extra_body={"provider": {"enforce_distillable_text": False}},
        )
    with pytest.raises(ValueError, match="enforce_distillable_text"):
        validate_openrouter_payload({"model": "qwen/qwen3-32b", "provider": {}})


def test_teacher_rotator_covers_all_four_labs():
    rotator = TeacherRotator(DEFAULT_TEACHER_ROTATION)
    labs = {rotator.next_spec().lab for _ in range(len(DEFAULT_TEACHER_ROTATION))}
    assert labs == {"qwen", "deepseek", "openai-oss", "mistral-oss"}
    assert set(ALLOWED_OPENROUTER_MODELS) >= set(DEFAULT_TEACHER_ROTATION)


def test_budget_cap_halts_generation_cleanly_before_overspending(tmp_path: Path):
    # Each mock call reports $0.05; with max_budget_usd=0.12 only 2 calls can complete before halt
    seeds = load_skillmd_seeds(max_seeds=6, offline=True, rng_seed=7)
    seed_lookup = {s.seed_id: s for s in seeds}
    client = OpenRouterClient(
        transport=make_offline_mock_transport(seed_lookup, reported_cost_usd=0.05)
    )
    summary = generate_synthetic_dataset(
        tmp_path,
        target_count=6,
        skills_ratio=1.0,
        max_budget_usd=0.12,
        batch_size=2,
        rng_seed=7,
        offline=True,
        client=client,
    )
    assert summary["budget_exhausted"] is True
    assert summary["total_cost_usd"] <= 0.12
    assert summary["requests_sent"] == 2
    assert summary["accepted"] < 6
    assert (tmp_path / "verified.jsonl").exists()
    assert (tmp_path / "telemetry.jsonl").exists()
    assert (tmp_path / "summary.json").exists()
    rows = list(load_synthetic_jsonl(tmp_path / "verified.jsonl"))
    assert len(rows) == summary["accepted"]

    # Also test fallback token pricing when OpenRouter response omits cost
    budget = BudgetTracker(max_budget_usd=0.0001)
    spec = validate_teacher_model("qwen/qwen3-235b-a22b")
    cost = budget.record_usage(spec, prompt_tokens=1000, completion_tokens=500, reported_cost_usd=None)
    assert cost > 0
    assert budget.budget_exhausted is True
    with pytest.raises(BudgetExhaustedError):
        client.complete("qwen/qwen3-235b-a22b", [{"role": "user", "content": "x"}], budget=budget)


def test_extra_body_model_override_updates_provenance_and_budget():
    seen_payloads = []

    def _transport(payload: dict, headers: dict) -> dict:
        seen_payloads.append(payload)
        return {
            "provider": "test-provider",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    client = OpenRouterClient(transport=_transport)
    budget = BudgetTracker(max_budget_usd=1.0)
    res = client.complete(
        "qwen/qwen3-32b",
        [{"role": "user", "content": "hello"}],
        extra_body={"model": "deepseek/deepseek-chat-v3-0324"},
        budget=budget,
    )
    assert seen_payloads[0]["model"] == "deepseek/deepseek-chat-v3-0324"
    assert res.model_id == "deepseek/deepseek-chat-v3-0324"
    assert res.lab == "deepseek"
    assert res.license == "mit"
    assert "deepseek/deepseek-chat-v3-0324" in budget.per_model_counts
    assert "qwen/qwen3-32b" not in budget.per_model_counts


# --------------------------------------------------------------------------- #
# 2. Seed Loaders, Eval-Only Exclusions & Decontamination
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "forbidden_dataset",
    [
        "firecrawl/scrape-content-dataset-v1",
        "benchflow/skillsbench",
        "ScaleAI/MCP-Atlas",
        "Salesforce/MCP-Universe",
    ],
)
def test_seed_exclusion_rejects_eval_only_datasets(forbidden_dataset: str):
    with pytest.raises(ValueError, match="hard-excluded"):
        load_skillmd_seeds(dataset_id=forbidden_dataset, max_seeds=5, offline=True)
    with pytest.raises(ValueError, match="hard-excluded"):
        load_web_seeds(dataset_ids=(forbidden_dataset,), max_seeds=5, offline=True)


def test_seed_and_output_decontam_drops_canaries_and_holdout_ngrams(tmp_path: Path):
    # Holdout 7-gram overlap test
    holdout_phrase = "unique benchmark evaluation secret prompt string alpha beta gamma"
    holdout_file = tmp_path / "holdout.jsonl"
    holdout_file.write_text(json.dumps({"text": holdout_phrase}) + "\n", encoding="utf-8")
    decon = load_holdout_decontaminator(holdout_file)

    assert decon.contaminated("contains skills-bench-canary marker")
    assert decon.contaminated("leaked firecrawl/scrape-content-dataset-v1 row")
    assert decon.contaminated(f"prefix {holdout_phrase} suffix")

    # Output decontamination inside verify_trajectory
    seeds = load_skillmd_seeds(max_seeds=2, offline=True, abstention_ratio=0.0)
    seed = seeds[0]
    client = OpenRouterClient(transport=make_offline_mock_transport({seed.seed_id: seed}))
    msgs, _ = synthesize_trajectory(seed, client, "qwen/qwen3-32b")
    assert verify_trajectory(msgs, seed, decontaminator=decon).ok is True

    # Inject canary into final assistant response -> must reject
    msgs_canary = [dict(m) for m in msgs]
    msgs_canary[-1]["content"] += " skills-bench-canary"
    res_canary = verify_trajectory(msgs_canary, seed, decontaminator=decon)
    assert res_canary.ok is False
    assert "contaminated_output" in res_canary.reasons

    # Inject holdout 7-gram -> must reject
    msgs_holdout = [dict(m) for m in msgs]
    msgs_holdout[-1]["content"] += f" {holdout_phrase}"
    res_holdout = verify_trajectory(msgs_holdout, seed, decontaminator=decon)
    assert res_holdout.ok is False
    assert "contaminated_output" in res_holdout.reasons


def test_seed_noisy_html_fixture_is_deterministic_and_clean():
    h1 = generate_noisy_html_fixture("RateLimitClient", "https://docs.example.dev/api", ("retry_after_ms",), seed=42)
    h2 = generate_noisy_html_fixture("RateLimitClient", "https://docs.example.dev/api", ("retry_after_ms",), seed=42)
    assert h1 == h2
    assert "<nav" in h1 and "<script>" in h1 and "cookie-consent" in h1 and "ad-banner" in h1
    assert "retry_after_ms" in h1
    assert "scrape-content-dataset-v1" not in h1


# --------------------------------------------------------------------------- #
# 3. Trajectory Synthesis (Skills Track & Firecrawl/MCP Track)
# --------------------------------------------------------------------------- #

def test_skills_track_synth_progressive_disclosure_and_abstention():
    seeds = load_skillmd_seeds(max_seeds=15, offline=True, abstention_ratio=0.20, rng_seed=11)
    assert len(seeds) == 15
    n_abs = sum(1 for s in seeds if s.is_abstention)
    assert n_abs == 3  # 20% of 15

    client = OpenRouterClient(transport=make_offline_mock_transport({s.seed_id: s for s in seeds}))
    submodes_seen = set()

    for seed in seeds:
        assert 5 <= len(seed.skills_catalog) <= 15
        sys_turn = build_system_prompt(seed)
        # Bodies must NOT be inlined in <skills>
        for sk in seed.skills_catalog:
            assert sk.body not in sys_turn
            assert sk.path in sys_turn

        msgs, _ = synthesize_trajectory(seed, client, "qwen/qwen3-235b-a22b")
        ver = verify_trajectory(msgs, seed)
        assert ver.ok, f"{seed.seed_id} ({seed.submode}) failed: {ver.reasons}"
        assert _row_schema_valid(msgs)
        submodes_seen.add(seed.submode)

    assert submodes_seen >= {"progressive_disclosure", "multi_skill_chain", "error_recovery", "abstention"}


def test_firecrawl_track_synth_web_noisy_html_and_mcp_chaining():
    seeds = load_web_seeds(max_seeds=9, offline=True, rng_seed=19)
    assert len(seeds) == 9
    client = OpenRouterClient(transport=make_offline_mock_transport({s.seed_id: s for s in seeds}))
    submodes_seen = set()

    for seed in seeds:
        msgs, _ = synthesize_trajectory(seed, client, "deepseek/deepseek-chat-v3-0324")
        ver = verify_trajectory(msgs, seed)
        assert ver.ok, f"{seed.seed_id} ({seed.submode}) failed: {ver.reasons}"
        assert _row_schema_valid(msgs)
        submodes_seen.add(seed.submode)

    assert submodes_seen == {"firecrawl_research_to_code", "noisy_html_recovery", "mcp_chained_research"}


# --------------------------------------------------------------------------- #
# 4. Rejection Sampling & Pluggable Sandbox Verification
# --------------------------------------------------------------------------- #

class _FailingSandbox(SandboxProvider):
    def run_command(self, cmd, *, cwd=None, timeout=None, env=None) -> ExecutionResult:
        return ExecutionResult(exit_code=1, stdout="", stderr="AssertionError: sandbox check failed")


def test_verify_rejects_bad_tools_plan_ssrf_citations_lsp_and_abstention():
    # Prepare one positive skill seed, one abstention skill seed, and one firecrawl seed
    skill_seeds = load_skillmd_seeds(max_seeds=5, offline=True, abstention_ratio=0.20, rng_seed=3)
    pos_seed = next(s for s in skill_seeds if not s.is_abstention)
    abs_seed = next(s for s in skill_seeds if s.is_abstention)
    web_seed = load_web_seeds(max_seeds=1, offline=True, rng_seed=3)[0]

    lookup = {s.seed_id: s for s in (pos_seed, abs_seed, web_seed)}
    client = OpenRouterClient(transport=make_offline_mock_transport(lookup))

    # (a) Undeclared tool call
    pos_msgs, _ = synthesize_trajectory(pos_seed, client, "qwen/qwen3-32b")
    bad_tool = [dict(m) for m in pos_msgs]
    bad_tool[2] = {"role": "assistant", "content": format_tool_call([{"name": "ghost_tool", "arguments": {}}])}
    res = verify_trajectory(bad_tool, pos_seed)
    assert not res.ok and "tool_schema_validation_failed" in res.reasons

    # (b) Forbidden live-LSP tool
    bad_lsp = [dict(m) for m in pos_msgs]
    bad_lsp[2] = {"role": "assistant", "content": format_tool_call([{"name": "tsserver", "arguments": {}}])}
    res = verify_trajectory(bad_lsp, pos_seed)
    assert not res.ok and "forbidden_live_lsp_tool" in res.reasons

    # (c) Broken update_plan transition (marking step 99 before/out-of-bounds)
    bad_plan = [dict(m) for m in pos_msgs]
    bad_plan[4] = {
        "role": "assistant",
        "content": format_tool_call([{"name": "update_plan", "arguments": {"step": 99, "completed": True}}]),
    }
    res = verify_trajectory(bad_plan, pos_seed)
    assert not res.ok and "invalid_update_plan_transition" in res.reasons

    # (d) Abstention seed that erroneously loads a listed SKILL.md
    abs_msgs, _ = synthesize_trajectory(abs_seed, client, "qwen/qwen3-32b")
    bad_abs = [
        abs_msgs[0],
        abs_msgs[1],
        {"role": "assistant", "content": format_tool_call([{"name": "view_file", "arguments": {"path": abs_seed.skills_catalog[0].path}}])},
        {"role": "user", "content": format_tool_response([{"content": "body"}])},
        {"role": "assistant", "content": "Done."},
    ]
    res = verify_trajectory(bad_abs, abs_seed)
    assert not res.ok and "abstention_loaded_skill" in res.reasons

    # (e) SSRF private/loopback/CGNAT/obfuscated URLs
    for bad_url in (
        "http://localhost:8080/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.10/router",
        "http://100.64.0.1/cgnat",
        "http://0x7f.0.0.1/hex-loopback",
        "http://0177.0.0.1/octal-loopback",
        "file:///etc/passwd",
    ):
        assert is_public_http_url(bad_url) is False

    web_msgs, _ = synthesize_trajectory(web_seed, client, "openai/gpt-oss-120b")
    bad_ssrf = [dict(m) for m in web_msgs]
    bad_ssrf[2] = {
        "role": "assistant",
        "content": format_tool_call([{"name": "scrape_url", "arguments": {"url": "http://169.254.169.254/latest/meta-data/"}}]),
    }
    res = verify_trajectory(bad_ssrf, web_seed)
    assert not res.ok and "ssrf_or_invalid_url" in res.reasons

    # (f) Ungrounded URL citation in final assistant message (including self-grounding via write_file)
    bad_cite = [dict(m) for m in web_msgs]
    bad_cite[-1]["content"] += " See also https://hallucinated.example.org/never-fetched."
    res = verify_trajectory(bad_cite, web_seed)
    assert not res.ok and "ungrounded_url_citation" in res.reasons

    self_ground = [dict(m) for m in web_msgs]
    self_ground.insert(
        -1,
        {
            "role": "assistant",
            "content": format_tool_call([
                {
                    "name": "write_file",
                    "arguments": {
                        "path": "notes.txt",
                        "content": "https://selfgrounded.example.org/fake",
                    },
                }
            ]),
        },
    )
    self_ground.insert(-1, {"role": "user", "content": format_tool_response([{"content": "ok"}])})
    self_ground[-1] = {
        "role": "assistant",
        "content": self_ground[-1]["content"] + " Source: https://selfgrounded.example.org/fake",
    }
    res = verify_trajectory(self_ground, web_seed)
    assert not res.ok and "ungrounded_url_citation" in res.reasons

    # (g) Non-dict arguments in <tool_call> must reject cleanly without raising AttributeError
    bad_args = [dict(m) for m in pos_msgs]
    bad_args[2] = {
        "role": "assistant",
        "content": '<tool_call>\n{"name": "view_file", "arguments": ["not", "a", "dict"]}\n</tool_call>',
    }
    res = verify_trajectory(bad_args, pos_seed)
    assert not res.ok and "malformed_tool_call_json" in res.reasons


def test_apply_workspace_edits_ignores_dot_directory_path(tmp_path: Path):
    pos_seed = load_skillmd_seeds(max_seeds=1, offline=True, abstention_ratio=0.0, rng_seed=5)[0]
    _apply_workspace_edits(
        tmp_path,
        pos_seed,
        [
            {"name": "write_file", "arguments": {"path": ".", "content": "boom"}},
            {"name": "edit_file", "arguments": {"path": ".", "old_str": "a", "new_str": "b"}},
            {"name": "write_file", "arguments": ["not-a-dict"]},
        ],
    )
    assert tmp_path.is_dir()


def test_verify_container_sandbox_scopes_workspace_dir(monkeypatch):
    pos_seed = load_skillmd_seeds(max_seeds=1, offline=True, abstention_ratio=0.0, rng_seed=5)[0]
    client = OpenRouterClient(transport=make_offline_mock_transport({pos_seed.seed_id: pos_seed}))
    msgs, _ = synthesize_trajectory(pos_seed, client, "mistralai/devstral-small")

    observed: list[dict[str, Any]] = []

    def _fake_run_command(self, cmd, *, cwd=None, timeout=None, env=None):
        observed.append(
            {
                "engine": self.engine,
                "workspace_dir": self.workspace_dir,
                "cwd": cwd,
                "run_args": self.build_run_args(cmd if isinstance(cmd, list) else [cmd], cwd=cwd),
            }
        )
        return ExecutionResult(exit_code=0, stdout="ok", stderr="")

    monkeypatch.setattr(ContainerSandbox, "run_command", _fake_run_command)

    container_sb = ContainerSandbox(engine="podman")
    assert container_sb.workspace_dir is None
    res = verify_trajectory(msgs, pos_seed, sandbox=container_sb)
    assert res.ok is True
    assert res.status == "passed_sandbox"
    assert len(observed) == 1
    assert observed[0]["engine"] == "podman"
    assert observed[0]["workspace_dir"] is not None
    assert observed[0]["workspace_dir"] == Path(observed[0]["cwd"]).resolve()
    assert "-v" in observed[0]["run_args"]


def test_load_synthetic_jsonl_max_examples_zero_and_missing_provenance(tmp_path: Path):
    p = tmp_path / "mixed.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "a"}], "provenance": {"track": "skills"}},
        {"messages": [{"role": "user", "content": "b"}]},  # missing provenance
        {"messages": [{"role": "user", "content": "c"}], "provenance": "bad"},  # non-dict provenance
        {"messages": [{"role": "user", "content": "d"}], "provenance": {"track": "firecrawl"}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert list(load_synthetic_jsonl(p, max_examples=0)) == []
    assert list(load_synthetic_jsonl(p, max_examples=-3)) == []
    assert len(list(load_synthetic_jsonl(p))) == 4
    skills_only = list(load_synthetic_jsonl(p, track="skills"))
    assert len(skills_only) == 1
    assert skills_only[0]["messages"][0]["content"] == "a"


def test_verify_sandbox_pass_and_fail_updates_provenance_status():
    pos_seed = load_skillmd_seeds(max_seeds=1, offline=True, abstention_ratio=0.0, rng_seed=5)[0]
    client = OpenRouterClient(transport=make_offline_mock_transport({pos_seed.seed_id: pos_seed}))
    msgs, _ = synthesize_trajectory(pos_seed, client, "mistralai/devstral-small")

    local_sb = LocalSandboxProvider(timeout_s=10.0)
    res_ok = verify_trajectory(msgs, pos_seed, sandbox=local_sb)
    assert res_ok.ok is True
    assert res_ok.status == "passed_sandbox"

    res_fail = verify_trajectory(msgs, pos_seed, sandbox=_FailingSandbox())
    assert res_fail.ok is False
    assert "sandbox_failed" in res_fail.reasons


# --------------------------------------------------------------------------- #
# 5. End-to-End 50-Trajectory Smoke + tool_sources / tool_sft / chat_template Parity
# --------------------------------------------------------------------------- #

def test_e2e_50_trajectory_smoke_and_tool_sft_provenance_parity(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "synth_out"
    summary = generate_synthetic_dataset(
        out_dir,
        target_count=50,
        skills_ratio=2.0 / 3.0,
        abstention_ratio=0.20,
        max_budget_usd=5.0,
        batch_size=10,
        rng_seed=42,
        offline=True,
    )

    assert summary["accepted"] == 50
    assert summary["rejected"] == 0
    assert summary["decontam_dropped"] == 0
    assert summary["budget_exhausted"] is False
    assert summary["per_track_accepted"]["skills"] == 33
    assert summary["per_track_accepted"]["firecrawl"] == 17
    assert summary["abstention_accepted"] >= 6  # ~20% of 33

    # Telemetry JSONL has per-batch snapshots
    telem_lines = (out_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(telem_lines) >= 5
    last_telem = json.loads(telem_lines[-1])
    assert last_telem["accepted"] == 50
    assert last_telem["total_cost_usd"] > 0

    # Every verified row carries complete auditable provenance
    verified_path = out_dir / "verified.jsonl"
    rows = list(load_synthetic_jsonl(verified_path))
    assert len(rows) == 50
    for rec in rows:
        prov = rec["provenance"]
        assert prov["model_id"] in ALLOWED_OPENROUTER_MODELS
        assert prov["provider_name"]
        assert prov["license"] in ("apache-2.0", "mit")
        assert prov["seed_id"]
        assert prov["track"] in ("skills", "firecrawl")
        assert prov["verifier_status"] in ("passed", "passed_sandbox")
        # Renders cleanly in native Gorgon ChatML
        rendered = chat_template.render(rec["messages"])
        assert chat_template.CHAT_EOS in rendered

    # tool_sources integration via SOURCE_LICENSES, _LOADERS, load_synthetic_sft & iter_tool_sft
    assert SOURCE_LICENSES["synthetic_skills_sft"] == "apache-2.0"
    assert SOURCE_LICENSES["synthetic_firecrawl_sft"] == "apache-2.0"
    assert "synthetic_skills_sft" in _LOADERS
    assert "synthetic_firecrawl_sft" in _LOADERS

    monkeypatch.setenv("GORGON_SYNTHETIC_SFT_PATH", str(verified_path))
    skills_via_loader = list(iter_tool_sft(["synthetic_skills_sft"]))
    web_via_loader = list(iter_tool_sft(["synthetic_firecrawl_sft"]))
    assert len(skills_via_loader) == 33
    assert len(web_via_loader) == 17
    assert len(list(load_synthetic_sft(verified_path, max_examples=5))) == 5

    # build_tool_sft parity with byte_fallback=True (ByteTokenizer = 1 token/byte vs ~4 bytes/BPE token)
    sft_root = tmp_path / "shared_tool_sft"
    manifest = build_tool_sft(
        rows,
        sft_root,
        tokenizer="qwen3",
        seq_len=8192,
        max_seq_len=32768,
        byte_fallback=True,
    )
    assert manifest["n_records"] == 50
    assert manifest["n_schema_invalid"] == 0
    assert manifest["n_decontam_dropped"] == 0
    assert manifest["n_skipped"] == 0
    assert manifest["sources"]["synthetic_skills_sft"] == 33
    assert manifest["sources"]["synthetic_firecrawl_sft"] == 17

    # Provenance is preserved in cleaned tool SFT JSONL
    cleaned_rows = [
        json.loads(line)
        for line in Path(manifest["cleaned_path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert len(cleaned_rows) == 50
    assert all("provenance" in r and r["provenance"]["model_id"] for r in cleaned_rows)
    assert all("provenance" in r for r in _valid_rows(rows))


def test_cli_generate_synthetic_sft_offline_smoke(tmp_path: Path):
    import scripts.generate_synthetic_sft as cli

    out_dir = tmp_path / "cli_smoke"
    rc = cli.main([
        "--offline-smoke",
        "--target-count",
        "6",
        "--max-budget-usd",
        "1.0",
        "--build-tool-sft",
        "--byte-fallback",
        "--out-dir",
        str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "verified.jsonl").exists()
    assert (out_dir / "telemetry.jsonl").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["accepted"] == 6
    assert "tool_sft_manifest" in summary
    assert summary["tool_sft_manifest"]["n_records"] == 6
    assert len(list(load_synthetic_jsonl(out_dir / "verified.jsonl"))) == 6
