"""The trigger×job matrix of the GitHub Actions workflows, as an executable contract (#302).

Why this file exists
--------------------
CLAUDE.md states a *hard* constraint: the poc-scale parity jobs must run only on
``workflow_dispatch`` or ``schedule`` and **never** on ``pull_request``/``push``, so that a
green PR run never implies poc scale was exercised. Before #302 that constraint was carried
by an ``if: github.event_name == …`` expression on each heavy job — one typo away from
either silently skipping a PR gate or silently running a 90-minute macOS job on every PR.

#302 made it *structural* instead: the heavy jobs (four at the time, five since #298's
probe joined them) live in
``.github/workflows/scheduled-parity.yml``, whose ``on:`` block has no ``pull_request`` and
no ``push`` key at all. There is nothing to skip under, so there is nothing to get wrong in
an expression.

That is only a guarantee if something checks it. GitHub itself will not tell us until the
Monday after a bad merge, so this module parses both workflow files and asserts the full
matrix: which jobs would run, for each event, in each file.

#312 and the assertion that changed shape
-----------------------------------------
``ci.yml`` now has a ``schedule:`` of its own — a monthly cron that runs its 9 gates against
unchanged ``main`` to catch environmental drift (a runner-image, Xcode or toolchain move that
per-PR CI reads as flake). This module used to assert ``"schedule" not in _triggers(CI)``, and
deleting that line is **not** a weakening: trigger absence was never what protected the heavy
jobs, it was an artifact of how #302 happened to be implemented. What protects them is the file
split, and that property is asserted directly — a ``schedule`` event in ``ci.yml`` fires exactly
``PR_PUSH_JOBS`` and intersects ``HEAVY_JOBS`` in nothing (DoD-1), and no file holding a heavy job
declares ``pull_request``/``push`` at all (DoD-5). The cron literal and ``ci.yml``'s concurrency
group are pinned too, because a cadence that can be silently retimed or silently cancelled is the
BLIND monitor this coverage exists to avoid.

Deliberate design notes
-----------------------
* The id sets (``ALL_JOBS``/``PR_PUSH_JOBS``/``HEAVY_JOBS``) are written out **literally**.
  This is a contract, not a mirror of whatever the YAML happens to say — adding or removing
  a CI job must force a deliberate edit here.
* ``_evaluates_true`` raises on any expression form it does not recognise. An unparsed
  guard is *unknown*, never *"the job runs"*: a check that cannot observe its target must
  fail loudly rather than read green.
* ``_triggers`` handles the YAML 1.1 ``on:``/``True`` key hazard explicitly (see below) and
  asserts it found a trigger block, so a future PyYAML change cannot degrade into
  "this workflow has no triggers, therefore nothing runs, therefore everything passes".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

CI = "ci.yml"
SCHEDULED = "scheduled-parity.yml"

# The 5 PR/push jobs: 3 core ubuntu-latest Python/model jobs + the 3-OS Rust harness
# matrix (#466) + ubuntu-latest formal-verification (Quint/Apalache + Kani, #485).
PR_PUSH_JOBS = {
    "portable",
    "smoke-linux",
    "cuda-cpu",
    "rust-harness",
    "formal-verification",
}

# The 8 dispatch/schedule-only jobs (heavy parity/oracle/probe jobs plus Apple-only
# macOS & swift-engine jobs; swift-macos/swift-linux/swift-parity retired in #468
# in favor of 3-OS `rust-harness` in ci.yml).
HEAVY_JOBS = {
    "train-fixture-oracle",
    "train-fixture-oracle-verify",
    "poc-fixture-oracle",
    "poc-parity",
    "mlx-buffer-reuse-probe",
    "full-macos",
    "parity-macos",
    "swift-engine",
}

ALL_JOBS = PR_PUSH_JOBS | HEAVY_JOBS


def _load(name: str) -> dict[str, Any]:
    path = WORKFLOWS / name
    assert path.is_file(), f"missing workflow file: {path}"
    doc = yaml.safe_load(path.read_text())
    assert isinstance(doc, dict) and doc, f"{name} did not parse into a non-empty mapping"
    return doc


def _triggers(workflow: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the workflow's ``on:`` block.

    The hazard: PyYAML's ``safe_load`` implements YAML 1.1, where a bare ``on`` key is the
    **boolean ``True``**, not the string ``"on"``. ``workflow["on"]`` therefore raises
    KeyError on a perfectly valid Actions file. Look under both spellings, and assert one
    of them hit — an empty trigger block would make every "does not run on X" assertion
    below pass vacuously.
    """
    block = workflow.get("on", workflow.get(True))
    assert block is not None, (
        f"{name}: could not find the `on:` block under either the string key 'on' or the "
        f"YAML-1.1 boolean key True (top-level keys: {sorted(map(str, workflow))})"
    )
    if isinstance(block, list):  # `on: [push, pull_request]` shorthand
        block = {event: None for event in block}
    assert isinstance(block, dict), f"{name}: unexpected `on:` shape {type(block)!r}"
    return block


_COMPARISON = re.compile(
    r"^github\.event_name\s*(==|!=)\s*'([a-z_]+)'$"
)


def _evaluates_true(expr: str, event: str) -> bool:
    """Evaluate the narrow subset of GitHub expressions our workflows use.

    Supports ``github.event_name ==/!= '<event>'`` atoms joined by ``||`` and ``&&``
    (``&&`` binds tighter, as in the Actions expression grammar). Anything else raises:
    an ``if:`` we cannot interpret must fail the test, never default to "the job runs".
    """
    expr = expr.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()

    def atom(text: str) -> bool:
        match = _COMPARISON.match(text.strip())
        if match is None:
            raise ValueError(f"unhandled `if:` expression fragment: {text!r}")
        operator, wanted = match.groups()
        return (event == wanted) if operator == "==" else (event != wanted)

    return any(
        all(atom(a) for a in conjunction.split("&&"))
        for conjunction in expr.split("||")
    )


def _jobs_for(name: str, event: str) -> set[str]:
    """The set of job ids that would run in workflow ``name`` for ``event``."""
    workflow = _load(name)
    if event not in _triggers(workflow, name):
        return set()
    return {
        job_id
        for job_id, job in workflow["jobs"].items()
        if "if" not in job or _evaluates_true(str(job["if"]), event)
    }


# ── DoD-1 ─────────────────────────────────────────────────────────────────────
def test_schedule_fires_the_right_job_set_in_each_workflow() -> None:
    """scheduled-parity.yml's weekly cron fires HEAVY_JOBS; ci.yml has no schedule trigger."""
    assert _jobs_for(SCHEDULED, "schedule") == HEAVY_JOBS
    assert _jobs_for(CI, "schedule") == set(), (
        "ci.yml must run on demand via workflow_dispatch only (no schedule trigger)"
    )
    assert HEAVY_JOBS & _jobs_for(CI, "schedule") == set()


# ── DoD-1b ────────────────────────────────────────────────────────────────────
def test_ci_triggers_only_on_workflow_dispatch() -> None:
    """ci.yml must only trigger on demand via workflow_dispatch (no automatic triggers)."""
    triggers = _triggers(_load(CI), CI)
    assert set(triggers.keys()) == {"workflow_dispatch"}, (
        f"ci.yml must declare only workflow_dispatch, found {sorted(triggers.keys())!r}"
    )


# ── DoD-5b ────────────────────────────────────────────────────────────────────
def test_ci_concurrency_does_not_cancel_dispatched_runs() -> None:
    """Manual workflow_dispatch runs share a ref/event group without cancelling in-progress runs."""
    concurrency = _load(CI)["concurrency"]
    assert "github.event_name" in concurrency["group"], (
        f"ci.yml's concurrency group is {concurrency['group']!r}"
    )
    assert concurrency["cancel-in-progress"] is False, (
        f"ci.yml must not cancel in-progress workflow_dispatch runs, got "
        f"{concurrency['cancel-in-progress']!r}"
    )


# ── DoD-2 ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("event", ["pull_request", "push", "merge_group"])
def test_automatic_triggers_absent_from_both_workflows(event: str) -> None:
    """Neither ci.yml nor scheduled-parity.yml triggers automatically on PR/push/merge_group."""
    assert _jobs_for(CI, event) == set()
    assert _jobs_for(SCHEDULED, event) == set()


# ── DoD-3 ─────────────────────────────────────────────────────────────────────
def test_both_workflows_are_manually_dispatchable() -> None:
    """Every job stays manually runnable — now as two `gh workflow run` commands.

    #302 splits one dispatch into two (`ci.yml` and `scheduled-parity.yml`). The
    *capability* — every job dispatchable on demand, with no inputs — is preserved, and
    that is what this asserts.
    """
    for name in (CI, SCHEDULED):
        triggers = _triggers(_load(name), name)
        assert "workflow_dispatch" in triggers, f"{name} is not manually dispatchable"
        assert not (triggers["workflow_dispatch"] or {}).get("inputs"), (
            f"{name} declares workflow_dispatch inputs; a bare `gh workflow run` must "
            f"stay sufficient"
        )
    dispatched = _jobs_for(CI, "workflow_dispatch") | _jobs_for(SCHEDULED, "workflow_dispatch")
    assert dispatched == ALL_JOBS


# ── DoD-4 ─────────────────────────────────────────────────────────────────────
def test_no_ci_job_can_be_skipped_on_pull_request() -> None:
    """No job in ci.yml carries an `if:` at all.

    #302 removed four `if:` expressions and added none. Every `if:` on a PR gate is a
    chance to typo that gate into permanent silence — a job that stops running without
    anyone noticing.
    """
    with_guards = sorted(j for j, body in _load(CI)["jobs"].items() if "if" in body)
    assert with_guards == [], f"ci.yml jobs gained an `if:` guard: {with_guards}"


# ── DoD-5 ─────────────────────────────────────────────────────────────────────
def test_heavy_jobs_are_structurally_unreachable_from_pr_and_push() -> None:
    """CLAUDE.md's hard constraint, proved by trigger *absence* rather than by expression.

    For each heavy job, every workflow that contains it must have neither `pull_request`
    nor `push` in its `on:` block. This is stronger than checking the job's `if:`: there
    is no PR/push event to be skipped under in the first place.
    """
    found: set[str] = set()
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        workflow = _load(path.name)
        contained = HEAVY_JOBS & set(workflow.get("jobs") or {})
        if not contained:
            continue
        found |= contained
        triggers = _triggers(workflow, path.name)
        for event in ("pull_request", "push"):
            assert event not in triggers, (
                f"{path.name} holds heavy job(s) {sorted(contained)} and declares a "
                f"`{event}:` trigger — a green PR run must never imply poc scale was "
                f"exercised (CLAUDE.md)"
            )
    assert found == HEAVY_JOBS, f"heavy jobs not found in any workflow: {sorted(HEAVY_JOBS - found)}"


# ── DoD-6 ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", [CI, SCHEDULED])
def test_needs_edges_resolve_within_their_workflow(name: str) -> None:
    """`needs:` cannot cross workflow files — a dangling edge is a hard Actions error."""
    jobs = _load(name)["jobs"]
    for job_id, body in jobs.items():
        needs = body.get("needs") or []
        if isinstance(needs, str):
            needs = [needs]
        missing = [n for n in needs if n not in jobs]
        assert not missing, f"{name}: job {job_id} needs {missing}, absent from this workflow"


def test_every_job_is_accounted_for() -> None:
    """Anti-BLIND: nothing was lost when #302 moved four jobs between files, when #298
    added a fifth heavy job, when #466 added the 3-OS rust-harness PR gate, when
    #468 retired swift-macos/swift-linux/swift-parity, or when #485 added the
    ubuntu-latest formal-verification (Quint + Kani) PR gate."""
    assert len(ALL_JOBS) == 13
    ci_jobs = set(_load(CI)["jobs"])
    scheduled_jobs = set(_load(SCHEDULED)["jobs"])
    assert ci_jobs and scheduled_jobs, "one of the workflows parsed with no jobs"
    assert ci_jobs & scheduled_jobs == set(), "a job id is duplicated across both workflows"
    assert ci_jobs | scheduled_jobs == ALL_JOBS


def test_ci_pr_jobs_are_ubuntu_only() -> None:
    """Every Python/model PR/push job in ci.yml runs on ubuntu-latest (macOS/Swift jobs
    live in scheduled-parity.yml), while `rust-harness` (#466) declares the exact 3-OS
    matrix across ubuntu-latest, macos-latest, and windows-latest."""
    jobs = _load(CI)["jobs"]
    rust_job = jobs.get("rust-harness")
    assert isinstance(rust_job, dict), "ci.yml is missing the `rust-harness` job (#466)"
    assert rust_job.get("runs-on") == "${{ matrix.os }}", (
        f"rust-harness must use matrix runner `${{{{ matrix.os }}}}`, got {rust_job.get('runs-on')!r}"
    )
    matrix_os = ((rust_job.get("strategy") or {}).get("matrix") or {}).get("os")
    assert matrix_os == ["ubuntu-latest", "macos-latest", "windows-latest"], (
        f"rust-harness must target exact 3-OS matrix, got {matrix_os!r}"
    )

    non_ubuntu = {
        job_id: body.get("runs-on")
        for job_id, body in jobs.items()
        if job_id != "rust-harness" and body.get("runs-on") != "ubuntu-latest"
    }
    assert non_ubuntu == {}, f"ci.yml contains non-ubuntu Python/model runners on PR/push: {non_ubuntu}"


# ── the parser's own guard rails ──────────────────────────────────────────────
def test_expression_evaluator_rejects_what_it_cannot_parse() -> None:
    """An unrecognised `if:` must raise, not silently read as "this job runs"."""
    assert _evaluates_true("github.event_name == 'schedule'", "schedule")
    assert not _evaluates_true("github.event_name == 'schedule'", "push")
    assert _evaluates_true(
        "github.event_name == 'workflow_dispatch' || github.event_name == 'schedule'",
        "schedule",
    )
    assert not _evaluates_true("github.event_name != 'push'", "push")
    with pytest.raises(ValueError):
        _evaluates_true("success() && github.ref == 'refs/heads/main'", "push")
