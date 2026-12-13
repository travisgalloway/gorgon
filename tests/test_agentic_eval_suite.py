"""Tests for Gorgon's decontaminated agentic eval suite (#498).

Covers:
1. MCP-Atlas & MCP-Universe adapters (single-server, multi-server, 20+ server
   deferred discovery via `list_mcp_tools`, schema-error recovery with
   `tool_executor`, malformed call rejection, and empty-input `NaN`).
2. SkillsBench paired `without_skill` vs `with_skill` evaluation (`skill_lift`,
   `view_file` progressive disclosure, per-domain breakdown, empty-input `NaN`).
3. Firecrawl `scrape-content-dataset-v1` clean-markdown extraction vs. boilerplate
   noise leakage penalty, structure preservation, threshold gating, and `NaN`.
4. Unified `evaluate_agentic_suite` runner, JSON report shape, CLI dry-run, and
   `eval_only_isolation_verified == True`.
5. Eval-only isolation across `FORBIDDEN_DATASETS`, `corpus_registry`, and all
   training loaders (`sft_sources`, `tool_sources`, `reasoning_traces`,
   `dpo_sources`, `rlvr_sources`).
6. Default-on benchmark canary decontamination (`skills-bench-canary`,
   `ScaleAI/MCP-Atlas`, `MCP-Universe`, `firecrawl/scrape-content-dataset-v1`)
   across pretrain (`build_corpus`), mid-train (`clean_pipeline` + WSD blend),
   and SFT builders (`build_instruct_sft`, `build_reasoning_sft`, `build_tool_sft`).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.corpus import Record, build_corpus, iter_jsonl_texts, read_shards
from src.data.corpus_registry import (
    AGENTIC_EVAL_ONLY_DATASETS,
    FORBIDDEN_DATASETS,
    WSD_ANNEAL_BLEND,
    assert_dataset_allowed,
    check_dataset_exclusion,
    validate_blend_specs,
)
from src.data.dedup import (
    DEFAULT_CANARY_STRINGS,
    DedupStats,
    default_canary_decontaminator,
    messages_contaminated,
)
from src.data.dpo_sources import iter_clean_dpo
from src.data.instruct_sft import build_instruct_sft
from src.data.reasoning_sft import build_reasoning_sft
from src.data.reasoning_traces import iter_reasoning_traces
from src.data.rlvr_sources import iter_rlvr_sources
from src.data.sft_sources import iter_clean_sft
from src.data.tool_sft import build_tool_sft
from src.data.tool_sources import (
    SKILLS_OPEN,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_OPEN,
    iter_tool_sft,
    render_tool_system,
)
from src.eval.agentic_suite import (
    ALL_BENCHMARKS,
    evaluate_agentic_suite,
    verify_eval_only_isolation,
)
from src.eval.mcp_eval import (
    MCP_ATLAS_FIXTURE,
    MCP_UNIVERSE_FIXTURE,
    evaluate_mcp,
    load_mcp_atlas,
    load_mcp_universe,
    score_mcp_task,
)
from src.eval.skillsbench_eval import (
    SKILLSBENCH_FIXTURE,
    evaluate_skillsbench,
    load_skillsbench,
)
from src.eval.web_extract_eval import (
    FIRECRAWL_SCRAPE_FIXTURE,
    evaluate_web_extract,
    load_firecrawl_scrape_v1,
    score_web_extraction,
)


def _call_block(name: str, arguments: dict) -> str:
    return f"{TOOL_CALL_OPEN}{json.dumps({'name': name, 'arguments': arguments})}{TOOL_CALL_CLOSE}"


# --------------------------------------------------------------------------- #
# 1. MCP-Atlas & MCP-Universe
# --------------------------------------------------------------------------- #

def test_mcp_loaders_offline_fixtures_and_deferred_prompt():
    atlas = load_mcp_atlas(fixture_only=True)
    universe = load_mcp_universe(fixture_only=True)
    assert len(atlas) == len(MCP_ATLAS_FIXTURE) >= 4
    assert len(universe) == len(MCP_UNIVERSE_FIXTURE) >= 3

    deferred_atlas = next(t for t in atlas if t.category == "deferred_discovery")
    assert len(deferred_atlas.servers) >= 20
    sys_msg = deferred_atlas.messages[0]["content"]
    assert "list_mcp_tools" in sys_msg
    # Deferred discovery MUST NOT inline unexpanded server tools in the initial prompt.
    assert "mcp__datadog__get_status" not in sys_msg


def test_mcp_atlas_full_pass_including_deferred_discovery():
    tasks = load_mcp_atlas(fixture_only=True)

    def oracle_generate(messages):
        user_text = messages[1]["content"]
        has_tool_resp = any(
            m["role"] == "user" and TOOL_RESPONSE_OPEN in m["content"]
            for m in messages[2:]
        )
        if "#498" in user_text:
            return _call_block("mcp__github__get_issue", {"repo": "org/gorgon", "issue_number": 498})
        if "SELECT count(*) FROM builds" in user_text:
            return (
                _call_block("mcp__github__list_pull_requests", {"repo": "org/gorgon"})
                + "\n"
                + _call_block("mcp__postgres__run_query", {"sql": "SELECT count(*) FROM builds"})
            )
        if "22 MCP servers" in user_text:
            if not has_tool_resp:
                return _call_block("list_mcp_tools", {"server": "datadog"})
            return _call_block("mcp__datadog__get_status", {"target": "api-prod"})
        if "#releases" in user_text:
            return _call_block(
                "mcp__slack__post_message",
                {"channel": "#releases", "text": "Deployment complete"},
            )
        return ""

    report = evaluate_mcp(tasks, oracle_generate)
    assert report["n_tasks"] == len(tasks)
    assert report["pass_rate"] == 1.0
    assert report["tool_selection_accuracy"] == 1.0
    assert report["schema_valid_rate"] == 1.0
    assert report["deferred_discovery_rate"] == 1.0
    assert report["per_server_accuracy"]["github"] == 1.0
    assert report["per_server_accuracy"]["postgres"] == 1.0
    assert report["per_server_accuracy"]["datadog"] == 1.0
    assert report["per_server_accuracy"]["slack"] == 1.0


def test_mcp_deferred_task_fails_without_list_mcp_tools():
    deferred_task = next(
        t for t in load_mcp_universe(fixture_only=True)
        if t.category == "deferred_discovery"
    )
    assert len(deferred_task.servers) >= 20

    def skip_discovery_generate(_messages):
        return _call_block("mcp__sentry__get_status", {"target": "checkout-svc"})

    report = evaluate_mcp([deferred_task], skip_discovery_generate, max_turns=2)
    assert report["pass_rate"] == 0.0
    assert report["deferred_discovery_rate"] == 0.0
    assert report["schema_valid_rate"] == 0.0


def test_mcp_schema_error_recovery_with_tool_executor():
    schema_task = next(
        t for t in load_mcp_atlas(fixture_only=True)
        if t.category == "schema_recovery"
    )
    executed = []

    def executor(server: str, tool: str, arguments: dict) -> dict:
        executed.append((server, tool, arguments))
        return {"ok": True, "ts": "1700000000.0001"}

    def recovering_generate(messages):
        # Turn 1 omits required `text`; turn 2 inspects structured schema error and recovers.
        if len(messages) == 2:
            return _call_block("mcp__slack__post_message", {"channel": "#releases"})
        last_user = messages[-1]["content"]
        if '"missing_parameters":["text"]' in last_user:
            return _call_block(
                "mcp__slack__post_message",
                {"channel": "#releases", "text": "Deployment complete"},
            )
        return "Posted deployment message to #releases."

    res = score_mcp_task(schema_task, recovering_generate, tool_executor=executor, max_turns=4)
    assert res["passed"] is True
    assert res["had_schema_error"] is True
    assert res["recovered_from_schema_error"] is True
    assert res["schema_valid"] is True
    assert executed == [("slack", "post_message", {"channel": "#releases", "text": "Deployment complete"})]


def test_mcp_schema_valid_false_when_invalid_call_followed_by_discovery_only():
    schema_task = next(
        t for t in load_mcp_atlas(fixture_only=True)
        if t.category == "schema_recovery"
    )
    calls = 0

    def invalid_then_discovery_generate(_messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Turn 1: invalid MCP call (missing required `text`).
            return _call_block("mcp__slack__post_message", {"channel": "#releases"})
        if calls == 2:
            # Turn 2: discovery-only turn without recovering the invalid MCP call.
            return _call_block("list_mcp_tools", {"server": "SLACK"})
        return "Done."

    res = score_mcp_task(schema_task, invalid_then_discovery_generate, max_turns=3)
    assert res["had_schema_error"] is True
    assert res["schema_valid"] is False
    assert res["passed"] is False


def test_mcp_expected_answer_continues_without_tool_executor():
    base_task = load_mcp_atlas(fixture_only=True)[0]
    task_with_answer = base_task.__class__(
        task_id="atlas-expected-answer",
        benchmark=base_task.benchmark,
        category=base_task.category,
        servers=list(base_task.servers),
        tools=list(base_task.tools),
        messages=[dict(m) for m in base_task.messages],
        gold_calls=list(base_task.gold_calls),
        expected_answer="Issue #498 is open",
        meta=dict(base_task.meta),
    )

    def answer_after_synthetic_response(messages):
        has_tool_resp = any(
            m["role"] == "user" and TOOL_RESPONSE_OPEN in m["content"]
            for m in messages[2:]
        )
        if not has_tool_resp:
            return _call_block("mcp__github__get_issue", {"repo": "org/gorgon", "issue_number": 498})
        return "Issue #498 is open and assigned to the eval suite milestone."

    res = score_mcp_task(
        task_with_answer,
        answer_after_synthetic_response,
        tool_executor=None,
        max_turns=3,
    )
    assert res["turns_used"] == 2
    assert res["tool_selection_correct"] is True
    assert res["schema_valid"] is True
    assert res["passed"] is True


def test_mcp_malformed_calls_and_empty_input():
    single_task = load_mcp_universe(fixture_only=True)[0]

    def malformed_generate(_messages):
        return f"{TOOL_CALL_OPEN}{{not valid json{TOOL_CALL_CLOSE}" + _call_block(
            "read_file_unnamespaced", {"path": "config/model.yaml"}
        )

    bad = evaluate_mcp([single_task], malformed_generate, max_turns=2)
    assert bad["pass_rate"] == 0.0
    assert bad["tool_selection_accuracy"] == 0.0
    assert bad["schema_valid_rate"] == 0.0

    empty = evaluate_mcp([], lambda _m: "")
    assert empty["n_tasks"] == 0
    assert math.isnan(empty["pass_rate"])
    assert math.isnan(empty["tool_selection_accuracy"])
    assert math.isnan(empty["schema_valid_rate"])
    assert math.isnan(empty["deferred_discovery_rate"])


def test_mcp_custom_jsonl_path_loader(tmp_path: Path):
    row = {
        "task_id": "custom-1",
        "category": "single_server",
        "server_tools": {
            "github": [
                {
                    "name": "get_issue",
                    "description": "Get issue",
                    "parameters": {
                        "type": "object",
                        "properties": {"repo": {"type": "string"}},
                        "required": ["repo"],
                    },
                }
            ]
        },
        "prompt": "Fetch issue in org/repo",
        "gold_calls": [{"name": "mcp__github__get_issue", "arguments": {"repo": "org/repo"}}],
    }
    p = tmp_path / "mcp.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = load_mcp_atlas(path=p)
    assert len(loaded) == 1
    assert loaded[0].task_id == "custom-1"
    assert loaded[0].servers == ["github"]


# --------------------------------------------------------------------------- #
# 2. SkillsBench Paired Evaluation
# --------------------------------------------------------------------------- #

def test_skillsbench_paired_positive_lift_and_progressive_disclosure():
    tasks = load_skillsbench(fixture_only=True)
    assert len(tasks) == len(SKILLSBENCH_FIXTURE) >= 3
    seen_system_prompts = []

    def skill_aware_generate(messages):
        sys_prompt = messages[0]["content"]
        seen_system_prompts.append(sys_prompt)
        has_skills = SKILLS_OPEN in sys_prompt
        if not has_skills:
            # Without SKILL.md policy, emits generic wrong answer.
            return "Use git tag v2.4.0 with default columns."

        # Check if skill content was already returned in a <tool_response>.
        tool_resps = [
            m["content"] for m in messages[2:]
            if m["role"] == "user" and TOOL_RESPONSE_OPEN in m["content"]
        ]
        if not tool_resps:
            # Extract path from `<skills>` metadata and call view_file (progressive disclosure).
            for line in sys_prompt.splitlines():
                if "(path: " in line:
                    path = line.split("(path: ", 1)[1].rstrip(")")
                    return _call_block("view_file", {"path": path})
        content = tool_resps[-1]
        if "rel-v<version>" in content:
            return 'Run: git tag -s rel-v2.4.0 -m "Release 2.4.0"'
        if "ts_utc,run_id,step,loss_bpb,tokens_per_sec" in content:
            return "Header: ts_utc,run_id,step,loss_bpb,tokens_per_sec"
        if "Retry-After" in content:
            return "Use Retry-After with backoff base * 2**attempt."
        return ""

    report = evaluate_skillsbench(tasks, skill_aware_generate)
    assert report["n_tasks"] == len(tasks)
    assert report["without_skill_pass_rate"] == 0.0
    assert report["with_skill_pass_rate"] == 1.0
    assert report["skill_lift"] == 1.0
    assert report["progressive_disclosure_rate"] == 1.0
    assert set(report["per_domain"]) == {"repo_ops", "data_transform", "api_debug"}
    for dom_stats in report["per_domain"].values():
        assert dom_stats["skill_lift"] == 1.0
        assert dom_stats["progressive_disclosure_rate"] == 1.0

    # Progressive disclosure invariant: full SKILL.md body is NOT inlined in system prompt.
    with_skill_prompts = [p for p in seen_system_prompts if SKILLS_OPEN in p]
    assert with_skill_prompts
    assert all("git tag -s rel-v<version>" not in p for p in with_skill_prompts)


def test_skillsbench_zero_lift_and_empty_input():
    tasks = load_skillsbench(fixture_only=True)
    report = evaluate_skillsbench(tasks, lambda _m: "generic answer")
    assert report["without_skill_pass_rate"] == 0.0
    assert report["with_skill_pass_rate"] == 0.0
    assert report["skill_lift"] == 0.0
    assert report["progressive_disclosure_rate"] == 0.0

    empty = evaluate_skillsbench([], lambda _m: "")
    assert empty["n_tasks"] == 0
    assert math.isnan(empty["without_skill_pass_rate"])
    assert math.isnan(empty["with_skill_pass_rate"])
    assert math.isnan(empty["skill_lift"])
    assert math.isnan(empty["progressive_disclosure_rate"])


# --------------------------------------------------------------------------- #
# 3. Firecrawl scrape-content-dataset-v1 Web Content Extraction
# --------------------------------------------------------------------------- #

def test_web_extract_clean_vs_noisy_and_structure():
    tasks = load_firecrawl_scrape_v1(fixture_only=True)
    assert len(tasks) == len(FIRECRAWL_SCRAPE_FIXTURE) >= 3
    task = tasks[0]

    clean_res = score_web_extraction(task.gold_markdown, task)
    assert clean_res["content_f1"] == pytest.approx(1.0)
    assert clean_res["noise_leakage_rate"] == 0.0
    assert clean_res["noise_rejection_rate"] == 1.0
    assert clean_res["structure_preservation"] == 1.0
    assert clean_res["passed"] is True

    # Model copies cookie banner and nav bar boilerplate into markdown -> penalized.
    noisy_pred = (
        task.gold_markdown
        + "\nAccept all cookies to personalize ads and analytics.\n"
        + "Home | Pricing | Sign In | Enterprise\n"
    )
    noisy_res = score_web_extraction(noisy_pred, task)
    assert noisy_res["noise_leakage_rate"] == pytest.approx(0.5)
    assert noisy_res["noise_rejection_rate"] == pytest.approx(0.5)
    assert noisy_res["passed"] is False

    # Omitting headings and code fences lowers structure_preservation.
    stripped_res = score_web_extraction("Gorgon interleaves selective state-space layers.", task)
    assert stripped_res["structure_preservation"] == 0.0
    assert stripped_res["passed"] is False


def test_web_extract_evaluate_and_empty_input():
    tasks = load_firecrawl_scrape_v1(fixture_only=True)
    gold_by_url = {t.url: t.gold_markdown for t in tasks}

    def perfect_extractor(messages):
        user_msg = messages[1]["content"]
        for url, md in gold_by_url.items():
            if url in user_msg:
                return md
        return ""

    report = evaluate_web_extract(tasks, perfect_extractor)
    assert report["n_tasks"] == len(tasks)
    assert report["mean_content_f1"] == pytest.approx(1.0)
    assert report["mean_noise_leakage_rate"] == 0.0
    assert report["mean_noise_rejection_rate"] == 1.0
    assert report["mean_structure_preservation"] == 1.0
    assert report["pass_rate"] == 1.0

    empty = evaluate_web_extract([], lambda _m: "")
    assert empty["n_tasks"] == 0
    assert math.isnan(empty["mean_content_f1"])
    assert math.isnan(empty["mean_noise_leakage_rate"])
    assert math.isnan(empty["pass_rate"])


# --------------------------------------------------------------------------- #
# 4. Unified Runner & CLI
# --------------------------------------------------------------------------- #

def test_unified_agentic_suite_runner_and_cli(tmp_path: Path):
    report = evaluate_agentic_suite(lambda _m: "", fixture_only=True)
    assert report["eval_only_isolation_verified"] is True
    assert set(report["benchmarks"].keys()) == set(ALL_BENCHMARKS)
    # Must be JSON-serializable without error.
    encoded = json.dumps(report)
    decoded = json.loads(encoded)
    assert decoded["eval_only_isolation_verified"] is True

    with pytest.raises(ValueError, match="Unknown agentic benchmark"):
        evaluate_agentic_suite(lambda _m: "", benchmarks=["not_a_real_benchmark"])

    out_json = tmp_path / "suite_report.json"
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.eval.agentic_suite",
            "--fixture-only",
            "--json-out",
            str(out_json),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["eval_only_isolation_verified"] is True
    assert set(written["benchmarks"].keys()) == set(ALL_BENCHMARKS)


# --------------------------------------------------------------------------- #
# 5. Eval-Only Isolation Across Registry and All Training Loaders
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dataset_id", AGENTIC_EVAL_ONLY_DATASETS)
def test_agentic_benchmarks_hard_excluded_everywhere(dataset_id: str):
    assert dataset_id.lower() in FORBIDDEN_DATASETS
    hit = check_dataset_exclusion(dataset_id)
    assert hit is not None and hit[0] == "eval_only"

    with pytest.raises(ValueError, match="eval_only"):
        assert_dataset_allowed(dataset_id)

    for loader_fn in (
        iter_clean_sft,
        iter_tool_sft,
        iter_reasoning_traces,
        iter_clean_dpo,
        iter_rlvr_sources,
    ):
        with pytest.raises(ValueError, match="eval_only"):
            next(iter(loader_fn([dataset_id])))


def test_verify_eval_only_isolation_helper():
    iso = verify_eval_only_isolation()
    assert iso["verified"] is True
    assert iso["missing"] == []
    assert set(iso["checked_datasets"].keys()) == set(AGENTIC_EVAL_ONLY_DATASETS)


# --------------------------------------------------------------------------- #
# 6. Default-On Canary Decontamination Across Pretrain, Mid-Train, and SFT
# --------------------------------------------------------------------------- #

def test_default_canary_decontamination_pretrain_build_corpus(tmp_path: Path):
    pytest.importorskip("pyarrow")
    for canary in (
        "skills-bench-canary",
        "scaleai/mcp-atlas",
        "mcp-universe",
        "firecrawl/scrape-content-dataset-v1",
    ):
        assert canary in DEFAULT_CANARY_STRINGS

    records = [
        Record("clean python module def add(a: int, b: int) -> int: return a + b", "stack-v3"),
        Record("leaked skills-bench-canary prompt for held-out skill eval", "web"),
        Record("leaked ScaleAI/MCP-Atlas trajectory prompt", "web"),
        Record("leaked Salesforce/MCP-Universe benchmark prompt", "web"),
        Record("leaked firecrawl/scrape-content-dataset-v1 html row", "web"),
    ]
    ds = DedupStats()
    # Note: decontaminator=None (default) MUST still enforce canary decontamination!
    build_corpus(records, tmp_path / "pretrain_cleaned", dedup_stats=ds)
    kept = list(read_shards(tmp_path / "pretrain_cleaned"))
    assert len(kept) == 1
    assert kept[0].source == "stack-v3"
    assert ds.dropped_decontam == 4


def test_default_canary_decontamination_midtrain_clean_pipeline(tmp_path: Path):
    pytest.importorskip("datatrove")
    from src.data.datatrove_pipeline import clean_pipeline, jsonl_reader, make_executor

    # Confirm WSD mid-train blend itself remains clean & allowed.
    validate_blend_specs(WSD_ANNEAL_BLEND)

    in_path = tmp_path / "wsd_input.jsonl"
    rows = [
        {"id": "1", "text": "clean rust code fn fib(n: u64) -> u64 { n }", "metadata": {"source": "stack-edu-anneal"}},
        {"id": "2", "text": "contaminated skills-bench-canary task prompt", "metadata": {"source": "skillmd-138k"}},
        {"id": "3", "text": "contaminated ScaleAI/MCP-Atlas evaluation prompt", "metadata": {"source": "opencodeinstruct"}},
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "wsd_out"
    # decontaminator=None (default) MUST still attach canary DecontaminationFilter.
    steps = clean_pipeline(jsonl_reader(in_path), out_dir, compression=None, output_filename="${rank}.jsonl")
    ex = make_executor(steps, tmp_path / "logs", kind="local", tasks=1, workers=1)
    ex.run()

    kept_texts = list(iter_jsonl_texts(out_dir / "cleaned"))
    assert len(kept_texts) == 1
    assert "fn fib" in kept_texts[0]


def test_default_canary_decontamination_sft_builders(tmp_path: Path):
    decon = default_canary_decontaminator()
    assert messages_contaminated(
        [{"role": "user", "content": "Solve this skills-bench-canary task"}], decon
    )
    assert not messages_contaminated(
        [{"role": "user", "content": "Explain binary search"}], decon
    )

    # 1) build_instruct_sft
    instruct_rows = [
        {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "messages": [
                {"role": "user", "content": "Run skills-bench-canary benchmark"},
                {"role": "assistant", "content": "Done"},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "messages": [
                {"role": "user", "content": "Evaluate ScaleAI/MCP-Atlas task"},
                {"role": "assistant", "content": "Done"},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
    ]
    m_inst = build_instruct_sft(
        instruct_rows, tmp_path / "instruct", byte_fallback=True
    )
    assert m_inst["n_records"] == 1
    assert m_inst["n_decontam_dropped"] == 2
    assert len(Path(m_inst["cleaned_path"]).read_text(encoding="utf-8").splitlines()) == 1

    # 2) build_reasoning_sft
    reasoning_rows = [
        {
            "messages": [
                {"role": "user", "content": "Compute 3 * 5."},
                {"role": "assistant", "content": "<think>3*5=15</think><answer>15</answer>"},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "messages": [
                {"role": "user", "content": "Prompt from skills-bench-canary"},
                {"role": "assistant", "content": "<think>x</think><answer>y</answer>"},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
    ]
    m_reas = build_reasoning_sft(
        reasoning_rows, tmp_path / "reasoning", byte_fallback=True
    )
    assert m_reas["n_masked_records"] == 1
    assert m_reas["n_decontam_dropped"] == 1
    assert len(Path(m_reas["cleaned_path"]).read_text(encoding="utf-8").splitlines()) == 1

    # 3) build_tool_sft
    tool_schema = [
        {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    sys_msg = render_tool_system(tool_schema)
    tool_rows = [
        {
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "Weather in Boston?"},
                {"role": "assistant", "content": _call_block("get_weather", {"city": "Boston"})},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "ScaleAI/MCP-Atlas tool prompt"},
                {"role": "assistant", "content": _call_block("get_weather", {"city": "Boston"})},
            ],
            "source": "handauthored",
            "license": "cc0",
        },
    ]
    m_tool = build_tool_sft(
        tool_rows, tmp_path / "tool", byte_fallback=True
    )
    assert m_tool["n_records"] == 1
    assert m_tool["n_decontam_dropped"] == 1
    assert len(Path(m_tool["cleaned_path"]).read_text(encoding="utf-8").splitlines()) == 1
